#include <torch/extension.h>
#include <cstdint>

at::Tensor hel_int4_linear_cuda(
    const at::Tensor& x,
    const at::Tensor& qweight,
    const at::Tensor& scales,
    int64_t out_features,
    int64_t in_features,
    int64_t group_size);

at::Tensor hel_int4_linear(
    const at::Tensor& x,
    const at::Tensor& qweight,
    const at::Tensor& scales,
    int64_t out_features,
    int64_t in_features,
    int64_t group_size) {

    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(qweight.is_cuda(), "qweight must be a CUDA tensor");
    TORCH_CHECK(scales.is_cuda(), "scales must be a CUDA tensor");
    TORCH_CHECK(x.device() == qweight.device() && x.device() == scales.device(),
                "x, qweight and scales must be on the same CUDA device");
    TORCH_CHECK(x.dim() == 2, "x must have shape [tokens, in_features]");
    TORCH_CHECK(qweight.dim() == 1, "qweight must be the flat RFS2 uint8 buffer");
    TORCH_CHECK(scales.dim() == 1, "scales must be the flat RFS2 float32 buffer");
    TORCH_CHECK(qweight.scalar_type() == at::kByte, "qweight must use uint8");
    TORCH_CHECK(scales.scalar_type() == at::kFloat, "scales must use float32");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kFloat,
                "x must use float16 or float32");
    TORCH_CHECK(out_features > 0 && in_features > 0, "matrix dimensions must be positive");
    TORCH_CHECK(group_size > 0 && group_size % 2 == 0,
                "group_size must be a positive even number");
    TORCH_CHECK(x.size(1) == in_features,
                "input width does not match in_features");

    const int64_t numel = out_features * in_features;
    const int64_t group_count = (numel + group_size - 1) / group_size;
    const int64_t expected_qbytes = group_count * group_size / 2;

    TORCH_CHECK(qweight.numel() == expected_qbytes,
                "qweight length mismatch: got ", qweight.numel(),
                ", expected ", expected_qbytes);
    TORCH_CHECK(scales.numel() == group_count,
                "scales length mismatch: got ", scales.numel(),
                ", expected ", group_count);

    auto x_c = x.contiguous();
    auto q_c = qweight.contiguous();
    auto s_c = scales.contiguous();

    return hel_int4_linear_cuda(
        x_c, q_c, s_c, out_features, in_features, group_size);
}


at::Tensor hel_int4_linear_prefill_legacy_cuda(
    const at::Tensor& x, const at::Tensor& qweight, const at::Tensor& scales,
    int64_t out_features, int64_t in_features, int64_t group_size);

at::Tensor hel_int4_linear_prefill_vec8_cuda(
    const at::Tensor& x, const at::Tensor& qweight, const at::Tensor& scales,
    int64_t out_features, int64_t in_features, int64_t group_size,
    int token_tile);

static void check_prefill_benchmark_inputs(
    const at::Tensor& x,
    const at::Tensor& qweight,
    const at::Tensor& scales,
    int64_t out_features,
    int64_t in_features,
    int64_t group_size,
    int token_tile) {

    TORCH_CHECK(x.is_cuda() && qweight.is_cuda() && scales.is_cuda(),
                "all inputs must be CUDA tensors");
    TORCH_CHECK(x.device() == qweight.device() && x.device() == scales.device(),
                "all tensors must be on the same CUDA device");
    TORCH_CHECK(x.dim() == 2, "x must have shape [tokens, in_features]");
    TORCH_CHECK(x.size(0) > 1, "prefill benchmark requires more than one token");
    TORCH_CHECK(x.size(1) == in_features, "input width mismatch");
    TORCH_CHECK(qweight.dim() == 1 && qweight.scalar_type() == at::kByte,
                "qweight must be a flat uint8 tensor");
    TORCH_CHECK(scales.dim() == 1 && scales.scalar_type() == at::kFloat,
                "scales must be a flat float32 tensor");
    TORCH_CHECK(x.scalar_type() == at::kHalf,
                "experimental vectorized prefill currently requires FP16");
    TORCH_CHECK(group_size == 128,
                "experimental vectorized prefill requires group_size=128");
    TORCH_CHECK(in_features > 0 && in_features % 2048 == 0,
                "in_features must be divisible by 2048");
    TORCH_CHECK(token_tile == 4 || token_tile == 8 || token_tile == 16,
                "token_tile must be 4, 8 or 16");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 0x0f) == 0,
                "x must be 16-byte aligned for vector loads");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(qweight.data_ptr()) & 0x03) == 0,
                "qweight must be 4-byte aligned for vector loads");

    const int64_t numel = out_features * in_features;
    const int64_t group_count = (numel + group_size - 1) / group_size;
    const int64_t expected_qbytes = group_count * group_size / 2;
    TORCH_CHECK(qweight.numel() == expected_qbytes,
                "qweight length mismatch");
    TORCH_CHECK(scales.numel() == group_count, "scales length mismatch");
}

at::Tensor hel_int4_linear_prefill_legacy(
    const at::Tensor& x, const at::Tensor& qweight, const at::Tensor& scales,
    int64_t out_features, int64_t in_features, int64_t group_size) {
    check_prefill_benchmark_inputs(
        x, qweight, scales, out_features, in_features, group_size, 4);
    auto x_c = x.contiguous();
    auto q_c = qweight.contiguous();
    auto s_c = scales.contiguous();
    return hel_int4_linear_prefill_legacy_cuda(
        x_c, q_c, s_c, out_features, in_features, group_size);
}

at::Tensor hel_int4_linear_prefill_vec8(
    const at::Tensor& x, const at::Tensor& qweight, const at::Tensor& scales,
    int64_t out_features, int64_t in_features, int64_t group_size,
    int token_tile) {
    check_prefill_benchmark_inputs(
        x, qweight, scales, out_features, in_features, group_size, token_tile);
    auto x_c = x.contiguous();
    auto q_c = qweight.contiguous();
    auto s_c = scales.contiguous();
    TORCH_CHECK((reinterpret_cast<uintptr_t>(x_c.data_ptr()) & 0x0f) == 0,
                "contiguous x is not 16-byte aligned");
    return hel_int4_linear_prefill_vec8_cuda(
        x_c, q_c, s_c, out_features, in_features, group_size, token_tile);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("linear", &hel_int4_linear,
          "RFS2 groupwise signed INT4 linear (CUDA prototype)");
    m.def("linear_prefill_legacy", &hel_int4_linear_prefill_legacy,
          "Legacy scalar INT4 prefill kernel (A/B benchmark only)");
    m.def("linear_prefill_vec8", &hel_int4_linear_prefill_vec8,
          "Experimental vec8 INT4 prefill; token_tile must be 4, 8 or 16");
}
