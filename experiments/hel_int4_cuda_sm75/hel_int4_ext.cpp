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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("linear", &hel_int4_linear,
          "RFS2 groupwise signed INT4 linear (CUDA prototype)");
}
