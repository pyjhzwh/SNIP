import torch
import os
import sys
import triton

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quant_framework.fpx.fpx_fake_quantization import cast_to_fpx_repre_dynamic_scale

M, N, K = 1024, 1024, 1024
x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
w = torch.randn(K, N, dtype=torch.bfloat16, device="cuda")
# Sample tensor

# Profile the x=>fpx_x
fpx_x = cast_to_fpx_repre_dynamic_scale(x, "fp8_e4m3", True, False, False)
fake_quantization_time = triton.testing.do_bench(
    lambda: cast_to_fpx_repre_dynamic_scale(x, "fp8_e4m3", True, False, False)
)

x.data.copy_(fpx_x.data)
data_cpy_time = triton.testing.do_bench(lambda: x.data.copy_(fpx_x.data))


fpx_w = cast_to_fpx_repre_dynamic_scale(w, "fp8_e4m3", True)
w.data.copy_(fpx_w.data)

y = x @ w
matmul_time = triton.testing.do_bench(lambda: x @ w)

print(
    f"fake_quantization_time: {fake_quantization_time:.4f}, data_cpy_time: {data_cpy_time:.4f}, matmul_time: {matmul_time:.4f}"
)
