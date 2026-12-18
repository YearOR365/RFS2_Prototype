#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>
#include <limits>

namespace {

__device__ __constant__ uint32_t K256[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

__device__ __forceinline__ uint32_t rotr32(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32 - n));
}

__device__ __forceinline__ uint32_t load_be32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8)  |
            static_cast<uint32_t>(p[3]);
}

__device__ __forceinline__ void store_be32(uint8_t* p, uint32_t x) {
    p[0] = static_cast<uint8_t>(x >> 24);
    p[1] = static_cast<uint8_t>(x >> 16);
    p[2] = static_cast<uint8_t>(x >> 8);
    p[3] = static_cast<uint8_t>(x);
}

__device__ __forceinline__ void sha256_compress(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) w[i] = load_be32(block + 4 * i);

    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];

    #pragma unroll 1
    for (int t = 0; t < 64; ++t) {
        uint32_t wt;
        if (t < 16) {
            wt = w[t];
        } else {
            const int i = t & 15;
            const uint32_t x = w[(t - 15) & 15];
            const uint32_t y = w[(t - 2) & 15];
            const uint32_t z = w[i];
            const uint32_t u = w[(t - 7) & 15];
            const uint32_t s0 = rotr32(x, 7) ^ rotr32(x, 18) ^ (x >> 3);
            const uint32_t s1 = rotr32(y, 17) ^ rotr32(y, 19) ^ (y >> 10);
            wt = z + s0 + u + s1;
            w[i] = wt;
        }
        const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + S1 + ch + K256[t] + wt;
        const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }

    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

__device__ void sha256_one_chunk(const uint8_t* data, uint64_t length, uint8_t* output) {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t block[64];
    const uint64_t full_blocks = length / 64;
    const uint64_t rem = length % 64;

    for (uint64_t b = 0; b < full_blocks; ++b) {
        const uint8_t* src = data + b * 64;
        #pragma unroll
        for (int j = 0; j < 64; ++j) block[j] = src[j];
        sha256_compress(state, block);
    }

    uint8_t tail[128];
    #pragma unroll
    for (int j = 0; j < 128; ++j) tail[j] = 0;
    for (uint64_t j = 0; j < rem; ++j) tail[j] = data[full_blocks * 64 + j];
    tail[rem] = 0x80u;
    const int tail_blocks = (rem <= 55) ? 1 : 2;
    const uint64_t bit_length = length * 8ull;
    const int length_offset = tail_blocks * 64 - 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        tail[length_offset + j] = static_cast<uint8_t>(bit_length >> (56 - 8 * j));
    }
    sha256_compress(state, tail);
    if (tail_blocks == 2) sha256_compress(state, tail + 64);

    #pragma unroll
    for (int i = 0; i < 8; ++i) store_be32(output + 4 * i, state[i]);
}

__global__ void sha256_chunks_kernel(
    const uint8_t* input, uint64_t total_bytes, uint64_t chunk_bytes,
    uint8_t* output, uint64_t chunk_count
) {
    const uint64_t first_chunk =
        static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t grid_stride =
        static_cast<uint64_t>(gridDim.x) * blockDim.x;

    // Grid-stride iteration avoids narrowing the required grid size to int.
    // It also keeps the launch valid when a tensor contains more chunks than
    // the device permits in gridDim.x.
    for (uint64_t chunk_index = first_chunk;
         chunk_index < chunk_count;
         chunk_index += grid_stride) {
        const uint64_t offset = chunk_index * chunk_bytes;
        const uint64_t remaining = total_bytes - offset;
        const uint64_t length = (chunk_bytes < remaining) ? chunk_bytes : remaining;
        sha256_one_chunk(input + offset, length, output + chunk_index * 32ull);
    }
}

} // namespace

torch::Tensor sha256_chunks_cuda(torch::Tensor input, int64_t chunk_bytes) {
    TORCH_CHECK(input.is_cuda(), "sha256_chunks requires a CUDA tensor");
    TORCH_CHECK(input.scalar_type() == torch::kUInt8, "sha256_chunks requires uint8 input");
    TORCH_CHECK(input.is_contiguous(), "sha256_chunks requires contiguous input");
    TORCH_CHECK(chunk_bytes >= 64 && (chunk_bytes % 64) == 0,
                "chunk_bytes must be >=64 and a multiple of 64");
    TORCH_CHECK(
        static_cast<uint64_t>(chunk_bytes) <=
            (std::numeric_limits<uint64_t>::max() / 8ull),
        "chunk_bytes exceeds the SHA-256 64-bit message-length limit"
    );
    const int64_t total_bytes = input.numel();
    TORCH_CHECK(total_bytes > 0, "sha256_chunks does not accept an empty tensor");

    // Avoid total_bytes + chunk_bytes - 1, which can overflow int64_t.
    const int64_t chunk_count = 1 + ((total_bytes - 1) / chunk_bytes);
    c10::cuda::CUDAGuard guard(input.device());
    auto output = torch::empty({chunk_count, 32}, input.options());

    constexpr int threads = 128;
    const uint64_t required_blocks =
        1ull + ((static_cast<uint64_t>(chunk_count) - 1ull) / threads);
    cudaDeviceProp properties{};
    C10_CUDA_CHECK(cudaGetDeviceProperties(&properties, input.get_device()));
    TORCH_CHECK(properties.maxGridSize[0] > 0, "CUDA device reports an invalid gridDim.x limit");
    const uint64_t max_grid_x = static_cast<uint64_t>(properties.maxGridSize[0]);
    const uint64_t launch_blocks = std::min(required_blocks, max_grid_x);
    TORCH_CHECK(launch_blocks > 0, "CUDA SHA-256 launch has no blocks");

    auto stream = at::cuda::getCurrentCUDAStream(input.get_device()).stream();
    sha256_chunks_kernel<<<static_cast<unsigned int>(launch_blocks), threads, 0, stream>>>(
        input.data_ptr<uint8_t>(), static_cast<uint64_t>(total_bytes),
        static_cast<uint64_t>(chunk_bytes), output.data_ptr<uint8_t>(),
        static_cast<uint64_t>(chunk_count)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
