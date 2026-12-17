#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>

template <typename scalar_t>
__global__ void hel_int4_linear_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    const float* __restrict__ scales,
    scalar_t* __restrict__ output,
    int tokens,
    int in_features,
    int out_features,
    int group_size) {

    const int row = static_cast<int>(blockIdx.x);
    const int token = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);

    if (row >= out_features || token >= tokens) {
        return;
    }

    const int64_t row_offset = static_cast<int64_t>(row) * in_features;
    const int64_t x_offset = static_cast<int64_t>(token) * in_features;
    float accumulator = 0.0f;

    // RFS2 stores the matrix as one flat row-major stream. Group boundaries
    // are based on the flat element index, not on a separately padded row.
    for (int k = tid; k < in_features; k += blockDim.x) {
        const int64_t flat_index = row_offset + k;
        const uint8_t packed = qweight[flat_index >> 1];
        const int nibble = (flat_index & 1)
            ? static_cast<int>(packed >> 4)
            : static_cast<int>(packed & 0x0f);
        const int signed_value = nibble >= 8 ? nibble - 16 : nibble;

        const float scale = scales[flat_index / group_size];
        const float weight = static_cast<float>(signed_value) * scale;
        accumulator += static_cast<float>(x[x_offset + k]) * weight;
    }

    __shared__ float warp_sums[8]; // 256 threads = 8 warps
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
            output[static_cast<int64_t>(token) * out_features + row] =
                static_cast<scalar_t>(accumulator);
        }
    }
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
    const dim3 grid(
        static_cast<unsigned int>(out_width),
        static_cast<unsigned int>(tokens));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(
        x.scalar_type(), "hel_int4_linear_cuda", [&] {
            hel_int4_linear_kernel<scalar_t><<<grid, threads, 0, stream>>>(
                x.data_ptr<scalar_t>(),
                qweight.data_ptr<uint8_t>(),
                scales.data_ptr<float>(),
                output.data_ptr<scalar_t>(),
                tokens,
                in_width,
                out_width,
                static_cast<int>(group_size));
        });

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
