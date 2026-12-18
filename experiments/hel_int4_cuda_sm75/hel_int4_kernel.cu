#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

// Decode path: one CTA computes one output row for one token.
template <typename scalar_t>
__global__ void hel_int4_linear_decode_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    const float* __restrict__ scales,
    scalar_t* __restrict__ output,
    int in_features,
    int out_features,
    int group_size) {

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    const int64_t row_offset = static_cast<int64_t>(row) * in_features;
    float accumulator = 0.0f;

    for (int k = tid; k < in_features; k += blockDim.x) {
        const int64_t flat_index = row_offset + k;
        const uint8_t packed = qweight[flat_index >> 1];
        const int nibble = (flat_index & 1)
            ? static_cast<int>(packed >> 4)
            : static_cast<int>(packed & 0x0f);
        const int signed_value = nibble >= 8 ? nibble - 16 : nibble;

        const float scale = scales[flat_index / group_size];
        const float weight = static_cast<float>(signed_value) * scale;
        accumulator += static_cast<float>(x[k]) * weight;
    }

    __shared__ float warp_sums[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        accumulator += __shfl_down_sync(0xffffffff, accumulator, offset);
    }

    if (lane == 0) {
        warp_sums[warp] = accumulator;
    }
    __syncthreads();

    if (warp == 0) {
        accumulator = lane < 8 ? warp_sums[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            accumulator += __shfl_down_sync(0xffffffff, accumulator, offset);
        }
        if (lane == 0) {
            output[row] = static_cast<scalar_t>(accumulator);
        }
    }
}


// Vectorized single-token decode path for the model's group_size=128 matrices.
// Each thread consumes eight consecutive INT4 weights from one uint32 load,
// one scale value, and one 16-byte vector load containing eight FP16 inputs.
// This reduces packed-weight and scale load instructions in the token-by-token
// path. The original decode kernel remains the safe fallback for other shapes
// and dtypes.
template <typename scalar_t>
__global__ void hel_int4_linear_decode_vec8_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    const float* __restrict__ scales,
    scalar_t* __restrict__ output,
    int in_features,
    int out_features,
    int group_size) {

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t row_offset = static_cast<int64_t>(row) * in_features;
    float accumulator = 0.0f;

    // Eight logical weights are packed into one aligned uint32.
    // 256 threads * 8 weights = 2048 input features per loop iteration.
    for (int k = tid * 8; k < in_features; k += blockDim.x * 8) {
        const int64_t flat_index = row_offset + k;
        const uint32_t packed =
            reinterpret_cast<const uint32_t*>(qweight)[flat_index >> 3];
        const float scale = scales[flat_index / group_size];

        // k is 8-element aligned; for FP16 this is a 16-byte aligned vector.
        const uint4 input_vector =
            *reinterpret_cast<const uint4*>(x + k);
        const __half* input_half =
            reinterpret_cast<const __half*>(&input_vector);

        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int shift = pair * 8;
            int q0 = static_cast<int>((packed >> shift) & 0x0f);
            int q1 = static_cast<int>((packed >> (shift + 4)) & 0x0f);
            q0 = (q0 >= 8) ? q0 - 16 : q0;
            q1 = (q1 >= 8) ? q1 - 16 : q1;

            const float x0 = __half2float(input_half[pair * 2]);
            const float x1 = __half2float(input_half[pair * 2 + 1]);

            accumulator += x0 * (static_cast<float>(q0) * scale);
            accumulator += x1 * (static_cast<float>(q1) * scale);
        }
    }

    __shared__ float warp_sums[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        accumulator += __shfl_down_sync(0xffffffff, accumulator, offset);
    }

    if (lane == 0) {
        warp_sums[warp] = accumulator;
    }
    __syncthreads();

    if (warp == 0) {
        accumulator = lane < 8 ? warp_sums[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            accumulator += __shfl_down_sync(0xffffffff, accumulator, offset);
        }
        if (lane == 0) {
            output[row] = static_cast<scalar_t>(accumulator);
        }
    }
}

// Prefill path: each CTA computes one output row for several tokens.
// Each packed INT4 value and its scale are loaded once, then reused across
// TOKEN_TILE input rows. This reduces repeated weight traffic for prompt
// batches while preserving the exact flat RFS2 group indexing.
template <typename scalar_t, int TOKEN_TILE>
__global__ void hel_int4_linear_prefill_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    const float* __restrict__ scales,
    scalar_t* __restrict__ output,
    int tokens,
    int in_features,
    int out_features,
    int group_size) {

    const int row = static_cast<int>(blockIdx.x);
    const int token_base = static_cast<int>(blockIdx.y) * TOKEN_TILE;
    const int tid = static_cast<int>(threadIdx.x);

    const int64_t row_offset = static_cast<int64_t>(row) * in_features;
    float accumulators[TOKEN_TILE];

    #pragma unroll
    for (int t = 0; t < TOKEN_TILE; ++t) {
        accumulators[t] = 0.0f;
    }

    for (int k = tid; k < in_features; k += blockDim.x) {
        const int64_t flat_index = row_offset + k;
        const uint8_t packed = qweight[flat_index >> 1];
        const int nibble = (flat_index & 1)
            ? static_cast<int>(packed >> 4)
            : static_cast<int>(packed & 0x0f);
        const int signed_value = nibble >= 8 ? nibble - 16 : nibble;

        const float scale = scales[flat_index / group_size];
        const float weight = static_cast<float>(signed_value) * scale;

        #pragma unroll
        for (int t = 0; t < TOKEN_TILE; ++t) {
            const int token = token_base + t;
            if (token < tokens) {
                const int64_t x_index =
                    static_cast<int64_t>(token) * in_features + k;
                accumulators[t] +=
                    static_cast<float>(x[x_index]) * weight;
            }
        }
    }

    __shared__ float warp_sums[TOKEN_TILE][8];
    const int lane = tid & 31;
    const int warp = tid >> 5;

    #pragma unroll
    for (int t = 0; t < TOKEN_TILE; ++t) {
        float value = accumulators[t];

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            value += __shfl_down_sync(0xffffffff, value, offset);
        }

        if (lane == 0) {
            warp_sums[t][warp] = value;
        }
    }

    __syncthreads();

    if (warp == 0) {
        #pragma unroll
        for (int t = 0; t < TOKEN_TILE; ++t) {
            float value = lane < 8 ? warp_sums[t][lane] : 0.0f;

            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                value += __shfl_down_sync(0xffffffff, value, offset);
            }

            const int token = token_base + t;
            if (lane == 0 && token < tokens) {
                output[static_cast<int64_t>(token) * out_features + row] =
                    static_cast<scalar_t>(value);
            }
        }
    }
}


// Experimental vectorized prefill kernel. Each thread consumes eight adjacent
// INT4 weights through one aligned uint32 load and reuses them across
// TOKEN_TILE FP16 input rows. The legacy four-token kernel remains available
// through a separate benchmark entry point as the A/B control.
template <typename scalar_t, int TOKEN_TILE>
__global__ void hel_int4_linear_prefill_vec8_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    const float* __restrict__ scales,
    scalar_t* __restrict__ output,
    int tokens,
    int in_features,
    int out_features,
    int group_size) {

    const int row = static_cast<int>(blockIdx.x);
    const int token_base = static_cast<int>(blockIdx.y) * TOKEN_TILE;
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t row_offset = static_cast<int64_t>(row) * in_features;

    float accumulators[TOKEN_TILE];
    uint4 input_vectors[TOKEN_TILE];

    #pragma unroll
    for (int t = 0; t < TOKEN_TILE; ++t) {
        accumulators[t] = 0.0f;
        input_vectors[t] = make_uint4(0, 0, 0, 0);
    }

    // 256 threads * 8 values = 2048 input features per iteration.
    // Model projection widths (4096 and 14336) are divisible by 2048.
    for (int k = tid * 8; k < in_features; k += blockDim.x * 8) {
        const int64_t flat_index = row_offset + k;
        const uint32_t packed =
            reinterpret_cast<const uint32_t*>(qweight)[flat_index >> 3];
        const float scale = scales[flat_index / group_size];

        // Each token row is contiguous; k is 8-half (16-byte) aligned.
        #pragma unroll
        for (int t = 0; t < TOKEN_TILE; ++t) {
            const int token = token_base + t;
            if (token < tokens) {
                const int64_t x_index =
                    static_cast<int64_t>(token) * in_features + k;
                input_vectors[t] =
                    *reinterpret_cast<const uint4*>(x + x_index);
            } else {
                input_vectors[t] = make_uint4(0, 0, 0, 0);
            }
        }

        // Decode two signed INT4 values per byte. One scale covers all eight
        // values because group_size=128 and the vector width is eight.
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int shift = pair * 8;
            int q0 = static_cast<int>((packed >> shift) & 0x0f);
            int q1 = static_cast<int>((packed >> (shift + 4)) & 0x0f);
            q0 = (q0 >= 8) ? q0 - 16 : q0;
            q1 = (q1 >= 8) ? q1 - 16 : q1;

            const float w0 = static_cast<float>(q0) * scale;
            const float w1 = static_cast<float>(q1) * scale;

            #pragma unroll
            for (int t = 0; t < TOKEN_TILE; ++t) {
                const __half* values =
                    reinterpret_cast<const __half*>(&input_vectors[t]);
                const float x0 = __half2float(values[pair * 2]);
                const float x1 = __half2float(values[pair * 2 + 1]);
                accumulators[t] += x0 * w0;
                accumulators[t] += x1 * w1;
            }
        }
    }

    __shared__ float warp_sums[TOKEN_TILE][8];
    const int lane = tid & 31;
    const int warp = tid >> 5;

    #pragma unroll
    for (int t = 0; t < TOKEN_TILE; ++t) {
        float value = accumulators[t];

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            value += __shfl_down_sync(0xffffffff, value, offset);
        }

        if (lane == 0) {
            warp_sums[t][warp] = value;
        }
    }

    __syncthreads();

    if (warp == 0) {
        #pragma unroll
        for (int t = 0; t < TOKEN_TILE; ++t) {
            float value = lane < 8 ? warp_sums[t][lane] : 0.0f;

            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                value += __shfl_down_sync(0xffffffff, value, offset);
            }

            const int token = token_base + t;
            if (lane == 0 && token < tokens) {
                output[static_cast<int64_t>(token) * out_features + row] =
                    static_cast<scalar_t>(value);
            }
        }
    }
}

static at::Tensor hel_int4_linear_prefill_launch(
    const at::Tensor& x,
    const at::Tensor& qweight,
    const at::Tensor& scales,
    int64_t out_features,
    int64_t in_features,
    int64_t group_size,
    int token_tile,
    bool use_vec8) {

    const c10::cuda::CUDAGuard device_guard(x.device());
    const int tokens = static_cast<int>(x.size(0));
    const int in_width = static_cast<int>(in_features);
    const int out_width = static_cast<int>(out_features);

    auto output = at::empty({tokens, out_width}, x.options());
    constexpr int threads = 256;
    const int token_tiles = (tokens + token_tile - 1) / token_tile;
    const dim3 grid(
        static_cast<unsigned int>(out_width),
        static_cast<unsigned int>(token_tiles));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(
        x.scalar_type(), "hel_int4_linear_prefill_benchmark", [&] {
            if (use_vec8) {
                if (token_tile == 4) {
                    hel_int4_linear_prefill_vec8_kernel<scalar_t, 4>
                        <<<grid, threads, 0, stream>>>(
                            x.data_ptr<scalar_t>(),
                            qweight.data_ptr<uint8_t>(),
                            scales.data_ptr<float>(),
                            output.data_ptr<scalar_t>(),
                            tokens,
                            in_width,
                            out_width,
                            static_cast<int>(group_size));
                } else if (token_tile == 8) {
                    hel_int4_linear_prefill_vec8_kernel<scalar_t, 8>
                        <<<grid, threads, 0, stream>>>(
                            x.data_ptr<scalar_t>(),
                            qweight.data_ptr<uint8_t>(),
                            scales.data_ptr<float>(),
                            output.data_ptr<scalar_t>(),
                            tokens,
                            in_width,
                            out_width,
                            static_cast<int>(group_size));
                } else {
                    hel_int4_linear_prefill_vec8_kernel<scalar_t, 16>
                        <<<grid, threads, 0, stream>>>(
                            x.data_ptr<scalar_t>(),
                            qweight.data_ptr<uint8_t>(),
                            scales.data_ptr<float>(),
                            output.data_ptr<scalar_t>(),
                            tokens,
                            in_width,
                            out_width,
                            static_cast<int>(group_size));
                }
            } else {
                hel_int4_linear_prefill_kernel<scalar_t, 4>
                    <<<grid, threads, 0, stream>>>(
                        x.data_ptr<scalar_t>(),
                        qweight.data_ptr<uint8_t>(),
                        scales.data_ptr<float>(),
                        output.data_ptr<scalar_t>(),
                        tokens,
                        in_width,
                        out_width,
                        static_cast<int>(group_size));
            }
        });

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

at::Tensor hel_int4_linear_prefill_legacy_cuda(
    const at::Tensor& x,
    const at::Tensor& qweight,
    const at::Tensor& scales,
    int64_t out_features,
    int64_t in_features,
    int64_t group_size) {
    return hel_int4_linear_prefill_launch(
        x, qweight, scales, out_features, in_features, group_size, 4, false);
}

at::Tensor hel_int4_linear_prefill_vec8_cuda(
    const at::Tensor& x,
    const at::Tensor& qweight,
    const at::Tensor& scales,
    int64_t out_features,
    int64_t in_features,
    int64_t group_size,
    int token_tile) {
    return hel_int4_linear_prefill_launch(
        x, qweight, scales, out_features, in_features, group_size, token_tile, true);
}

at::Tensor hel_int4_linear_cuda(
    const at::Tensor& x,
    const at::Tensor& qweight,
    const at::Tensor& scales,
    int64_t out_features,
    int64_t in_features,
    int64_t group_size) {

    const c10::cuda::CUDAGuard device_guard(x.device());

    const int tokens = static_cast<int>(x.size(0));
    const int in_width = static_cast<int>(in_features);
    const int out_width = static_cast<int>(out_features);

    auto output = at::empty({tokens, out_width}, x.options());

    constexpr int threads = 256;
    constexpr int fallback_prefill_token_tile = 4;
    constexpr int vec8_prefill_token_tile = 8;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(
        x.scalar_type(), "hel_int4_linear_cuda", [&] {
            if (tokens == 1) {
                const dim3 grid(static_cast<unsigned int>(out_width));
                const bool can_use_vec8 =
                    x.scalar_type() == at::kHalf
                    && group_size == 128
                    && in_width % (threads * 8) == 0;

                if (can_use_vec8) {
                    hel_int4_linear_decode_vec8_kernel<scalar_t>
                        <<<grid, threads, 0, stream>>>(
                            x.data_ptr<scalar_t>(),
                            qweight.data_ptr<uint8_t>(),
                            scales.data_ptr<float>(),
                            output.data_ptr<scalar_t>(),
                            in_width,
                            out_width,
                            static_cast<int>(group_size));
                } else {
                    hel_int4_linear_decode_kernel<scalar_t>
                        <<<grid, threads, 0, stream>>>(
                            x.data_ptr<scalar_t>(),
                            qweight.data_ptr<uint8_t>(),
                            scales.data_ptr<float>(),
                            output.data_ptr<scalar_t>(),
                            in_width,
                            out_width,
                            static_cast<int>(group_size));
                }
            } else {
                // Use the measured Vec8/Tile8 prefill candidate only for the
                // supported RFS2 FP16 shape contract. All other cases retain
                // the established four-token scalar prefill fallback.
                const bool can_use_vec8_prefill =
                    x.scalar_type() == at::kHalf
                    && group_size == 128
                    && in_width % (threads * 8) == 0;

                if (can_use_vec8_prefill) {
                    const int token_tiles =
                        (tokens + vec8_prefill_token_tile - 1)
                        / vec8_prefill_token_tile;
                    const dim3 grid(
                        static_cast<unsigned int>(out_width),
                        static_cast<unsigned int>(token_tiles));

                    hel_int4_linear_prefill_vec8_kernel<
                        scalar_t, vec8_prefill_token_tile>
                        <<<grid, threads, 0, stream>>>(
                            x.data_ptr<scalar_t>(),
                            qweight.data_ptr<uint8_t>(),
                            scales.data_ptr<float>(),
                            output.data_ptr<scalar_t>(),
                            tokens,
                            in_width,
                            out_width,
                            static_cast<int>(group_size));
                } else {
                    const int token_tiles =
                        (tokens + fallback_prefill_token_tile - 1)
                        / fallback_prefill_token_tile;
                    const dim3 grid(
                        static_cast<unsigned int>(out_width),
                        static_cast<unsigned int>(token_tiles));

                    hel_int4_linear_prefill_kernel<
                        scalar_t, fallback_prefill_token_tile>
                        <<<grid, threads, 0, stream>>>(
                            x.data_ptr<scalar_t>(),
                            qweight.data_ptr<uint8_t>(),
                            scales.data_ptr<float>(),
                            output.data_ptr<scalar_t>(),
                            tokens,
                            in_width,
                            out_width,
                            static_cast<int>(group_size));
                }
            }
        });

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
