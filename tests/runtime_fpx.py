import torch
import os
import sys
from torch.profiler import profile, ProfilerActivity

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quant_framework.fpx.fpx_fake_quantization import cast_to_fpx_repre_dynamic_scale

M, N, K = 1024, 1024, 1024
x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
w = torch.randn(K, N, dtype=torch.bfloat16, device="cuda")
# Sample tensor

# Profile the x=>fpx_x
torch.cuda.synchronize()
with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=True,
    with_stack=True,
    profile_memory=True,
) as prof1:
    fpx_x = cast_to_fpx_repre_dynamic_scale(x, "fp8_e4m3", True)
torch.cuda.synchronize()

# Print profiler results for the first line
print("Profiling results for cast_to_fpx_repre_dynamic_scale:")
print(prof1.key_averages().table(sort_by="cuda_time_total", row_limit=10))

# Profile x.data.copy_(fpx_x.data)
torch.cuda.synchronize()
with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=True,
    with_stack=True,
    profile_memory=True,
) as prof2:
    x.data.copy_(fpx_x.data)
torch.cuda.synchronize()

# Print profiler results for the second line
print("Profiling results for x.data.copy_:")
print(prof2.key_averages().table(sort_by="cuda_time_total", row_limit=10))


fpx_w = cast_to_fpx_repre_dynamic_scale(w, "fp8_e4m3", True)
w.data.copy_(fpx_w.data)

torch.cuda.synchronize()
# Print profiler results for x @ w
with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=True,
    with_stack=True,
    profile_memory=True,
) as prof3:
    y = x @ w
print("Profiling results for x @ w:")
print(prof3.key_averages().table(sort_by="cuda_time_total", row_limit=10))

torch.cuda.synchronize()
