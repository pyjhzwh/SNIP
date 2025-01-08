import struct

import torch
import sys
import os
import triton

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from quant_framework.fpx.fpx_fake_quantization import (
    FPX_TYPE,
    fp32_to_fpx_fake_quant,
    fpx_to_fp32_fake_quant,
    bf16_to_fpx_fake_quant,
    fpx_to_bf16_fake_quant,
    fp32_to_fpx_fake_quant_triton,
    fpx_to_fp32_fake_quant_triton,
    cast_to_fpx_repre_dynamic_scale,
)
from quant_framework.fpx.fpx_config import QGran


def binary(num):
    return "".join("{:0>8b}".format(c) for c in struct.pack("!f", num))


torch.manual_seed(1)
x = torch.randn(10240, dtype=torch.float32, device="cuda")
for key, value in FPX_TYPE.items():
    ebits, mbits = value[0], value[1]
    amax = torch.max(torch.abs(x))
    exp_bias = 1 << (ebits - 1) - 1
    max_fpx = (2 - 2 ** (-mbits + 1)) * 2 ** (exp_bias + 1)
    scale = max_fpx / amax
    x_fpx = fp32_to_fpx_fake_quant(x * scale, ebits, mbits)
    x_fpx_triton = fp32_to_fpx_fake_quant_triton(x * scale, ebits, mbits)
    assert torch.eq(x_fpx, x_fpx_triton).all()

    # torch_mean_runtime = triton.testing.do_bench(
    #     lambda: fp32_to_fpx_fake_quant(x * scale, ebits, mbits),
    # )
    # triton_mean_runtime = triton.testing.do_bench(
    #     lambda: fp32_to_fpx_fake_quant_triton(x * scale, ebits, mbits),
    # )
    # print(
    #     f"torch_mean_runtime: {torch_mean_runtime}, triton_mean_runtime: {triton_mean_runtime}"
    # )

    x_fpx_fp32 = fpx_to_fp32_fake_quant(x_fpx, ebits, mbits) / scale
    x_fpx_fp32_triton = (
        fpx_to_fp32_fake_quant_triton(x_fpx_triton, ebits, mbits) / scale
    )
    assert torch.eq(x_fpx_fp32, x_fpx_fp32_triton).all()

    # torch_mean_runtime = triton.testing.do_bench(
    #     lambda: fpx_to_fp32_fake_quant(x_fpx, ebits, mbits) / scale,
    # )
    # triton_mean_runtime = triton.testing.do_bench(
    #     lambda: fpx_to_fp32_fake_quant_triton(x_fpx_triton, ebits, mbits) / scale,
    # )
    # print(
    #     f"torch_mean_runtime: {torch_mean_runtime}, triton_mean_runtime: {triton_mean_runtime}"
    # )

    if "fp4" in key:
        x_fpx_sr = fp32_to_fpx_fake_quant(x * scale, ebits, mbits, True)
        x_fpx_fp32_sr = fpx_to_fp32_fake_quant(x_fpx_sr, ebits, mbits) / scale
        assert not torch.eq(x_fpx, x_fpx_sr).all()
        assert not torch.eq(x_fpx_fp32, x_fpx_fp32_sr).all()

        x_fpx_sr_triton = fp32_to_fpx_fake_quant_triton(x * scale, ebits, mbits, True)
        x_fpx_fp32_sr_triton = (
            fpx_to_fp32_fake_quant_triton(x_fpx_sr_triton, ebits, mbits) / scale
        )
        assert not torch.eq(x_fpx, x_fpx_sr_triton).all()
        assert not torch.eq(x_fpx_fp32, x_fpx_fp32_sr_triton).all()

    exp_bias = 2 ** (ebits - 1) - 1
    atol = pow(2, exp_bias - mbits - 1)  # subnormal / 2.0
    rtol = pow(2, -mbits - 1)  # machine epsilon
    torch.testing.assert_close(x_fpx_fp32, x, atol=atol, rtol=rtol)
    if "fp4" in key:
        torch.testing.assert_close(x_fpx_fp32_sr, x, atol=atol, rtol=rtol)
        torch.testing.assert_close(x_fpx_fp32_sr_triton, x, atol=atol, rtol=rtol)
print(f"fp32 passed test of {list(FPX_TYPE.keys())}")

x = torch.randn(1024, dtype=torch.bfloat16, device="cuda")
# x = torch.tensor([1.1875], dtype=torch.bfloat16, device="cuda")
for key, value in FPX_TYPE.items():
    ebits, mbits = value[0], value[1]
    amax = torch.max(torch.abs(x))
    exp_bias = 1 << (ebits - 1) - 1
    max_fpx = (2 - 2 ** (-mbits + 1)) * 2 ** (exp_bias + 1)
    scale = (max_fpx / amax).to(torch.float32)
    x_fpx = bf16_to_fpx_fake_quant(x * scale, ebits, mbits)
    x_fpx_bf16 = fpx_to_bf16_fake_quant(x_fpx, ebits, mbits) / scale

    x_fpx_triton = fp32_to_fpx_fake_quant_triton(
        (x * scale).to(torch.float), ebits, mbits
    )
    x_fpx_bf16_triton = (
        fpx_to_fp32_fake_quant_triton(x_fpx_triton, ebits, mbits) / scale
    )
    x_fpx_bf16_triton = x_fpx_bf16_triton.to(torch.bfloat16)
    # torch_mean_runtime = triton.testing.do_bench(
    #     lambda: bf16_to_fpx_fake_quant(x * scale, ebits, mbits),
    # )
    # triton_mean_runtime = triton.testing.do_bench(
    #     lambda: fp32_to_fpx_fake_quant_triton(
    #         (x * scale).to(torch.float), ebits, mbits
    #     ),
    # )
    # print(
    #     f"torch_mean_runtime: {torch_mean_runtime}, triton_mean_runtime: {triton_mean_runtime}"
    # )

    if "fp4" in key:
        x_fpx_sr = bf16_to_fpx_fake_quant(x * scale, ebits, mbits, True)
        x_fpx_bf16_sr = fpx_to_bf16_fake_quant(x_fpx_sr, ebits, mbits) / scale
        assert not torch.eq(x_fpx, x_fpx_sr).all()
        assert not torch.eq(x_fpx_bf16, x_fpx_bf16_sr).all()
        x_fpx_sr_triton = fp32_to_fpx_fake_quant_triton(
            (x * scale).to(torch.float), ebits, mbits, True
        )
        x_fpx_bf16_sr_triton = (
            fpx_to_fp32_fake_quant_triton(x_fpx_sr_triton, ebits, mbits) / scale
        )
        x_fpx_bf16_sr_triton = x_fpx_bf16_sr_triton.to(torch.bfloat16)
        assert not torch.eq(x_fpx, x_fpx_sr_triton).all()
        assert not torch.eq(x_fpx_bf16, x_fpx_bf16_sr_triton).all()
        x_fpx_bf16_sr_dynamic_scale = cast_to_fpx_repre_dynamic_scale(
            x,
            key,
            QGran.tensorwise,
            sr_rounding=True,
            use_triton=False,
        )

    exp_bias = 2 ** (ebits - 1) - 1
    atol = pow(2, exp_bias - mbits - 1)  # subnormal / 2.0
    rtol = pow(2, -mbits - 1)  # machine epsilon
    torch.testing.assert_close(x_fpx_bf16, x, atol=atol, rtol=rtol)
    torch.testing.assert_close(x_fpx_bf16_triton, x, atol=atol, rtol=rtol)
    if "fp4" in key:
        torch.testing.assert_close(x_fpx_bf16_sr, x, atol=atol, rtol=rtol)
        torch.testing.assert_close(x_fpx_bf16_sr_triton, x, atol=atol, rtol=rtol)
        torch.testing.assert_close(x_fpx_bf16_sr_dynamic_scale, x, atol=atol, rtol=rtol)
print(f"bf16 passed test of {list(FPX_TYPE.keys())}")

torch.manual_seed(1)
x = torch.randn((256, 256), dtype=torch.bfloat16, device="cuda")
for key, value in FPX_TYPE.items():
    key, value = "fp4_e2m1", [2, 1]
    ebits, mbits = value[0], value[1]
    exp_bias = 2 ** (ebits - 1) - 1
    atol = pow(2, exp_bias - mbits - 1)  # subnormal / 2.0
    rtol = pow(2, -mbits - 1)  # machine epsilon
    for quant_granularity in [
        QGran.tensorwise,
        QGran.rowwise,
        QGran.blockwise,
        QGran.tilewise,
    ]:
        for sr_rounding in [False, True]:
            for use_triton in [False, True]:

                x_fpx_repre = cast_to_fpx_repre_dynamic_scale(
                    x,
                    key,
                    quant_granularity,
                    sr_rounding=sr_rounding,
                    use_triton=use_triton,
                )
                torch.testing.assert_close(
                    x_fpx_repre,
                    x,
                    rtol=rtol * 2 if sr_rounding else rtol,
                    atol=atol * 2 if sr_rounding else atol,
                )

print(f"cast_to_fpx_repre_dynamic_scale passed test of {list(FPX_TYPE.keys())}")
