#include <torch/extension.h>
#include <cstdint>

// Implemented in sha256_chunks.cu. Each output row is the standard SHA-256
// digest of one independent byte chunk from the input tensor.
torch::Tensor sha256_chunks_cuda(torch::Tensor input, int64_t chunk_bytes);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("sha256_chunks", &sha256_chunks_cuda,
          "Compute standard SHA-256 for each independent chunk of a CUDA uint8 tensor");
}
