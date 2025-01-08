# Description: This file implements the fake quantization between (FP8, FP4) and (FP32, BF16)
import torch
from typing import Union
import triton
import triton.language as tl
from triton.language.extra import libdevice
from quant_framework.fpx.fpx_config import QGran, FPX_TYPE


def _n_ones(n: int) -> int:
    return (1 << n) - 1


EBITS_FP32, MBITS_FP32 = 8, 23
EXP_BIAS_FP32 = _n_ones(EBITS_FP32 - 1)

EBITS_BF16, MBITS_BF16 = 8, 7
EXP_BIAS_BF16 = _n_ones(EBITS_BF16 - 1)


def cast_to_fpx_repre_dynamic_scale(
    x: torch.Tensor,
    fpx_scheme: str,
    quant_granularity: QGran,
    sr_rounding: bool = False,
    use_triton: bool = True,
    BLOCK_SIZE: int = 128,
) -> torch.Tensor:
    with torch.no_grad():
        x_in_dtype = x.dtype
        if fpx_scheme == "bf16":
            return x.to(torch.bfloat16).to(x_in_dtype)
        # fpx
        # fpx dynamic scale
        if quant_granularity == QGran.tensorwise:
            local_amax = x.abs().max()
        elif quant_granularity == QGran.rowwise:
            local_amax = x.abs().amax(dim=-1, keepdim=True)  # rowwise max
        elif quant_granularity == QGran.blockwise:
            assert x.dim() == 2, "Blockwise quantization only supports 2D tensor"
            # BLOCK_SIZE * BLOCK_SIZE blockwise max
            orig_h, orig_w = x.shape
            pad_h = BLOCK_SIZE - orig_h % BLOCK_SIZE
            pad_w = BLOCK_SIZE - orig_w % BLOCK_SIZE
            if (pad_h > 0) or (pad_w > 0):
                x = torch.nn.functional.pad(
                    x, (0, pad_w, 0, pad_h), mode="constant", value=0
                )
            h, w = x.shape
            x = x.view(h // BLOCK_SIZE, BLOCK_SIZE, w // BLOCK_SIZE, BLOCK_SIZE)
            local_amax = x.abs().amax(dim=(1, 3), keepdim=True)
        elif quant_granularity == QGran.tilewise:
            assert x.dim() == 2, "Tilewise quantization only supports 2D tensor"
            # 1 * BLOCK_SIZE tilewise max
            orig_h, orig_w = x.shape
            pad_w = BLOCK_SIZE - orig_w % BLOCK_SIZE
            if pad_w > 0:
                x = torch.nn.functional.pad(x, (0, pad_w), mode="constant", value=0)
            h, w = x.shape
            x = x.view(h, w // BLOCK_SIZE, BLOCK_SIZE)
            local_amax = x.abs().amax(dim=-1, keepdim=True)

        ebits, mbits = FPX_TYPE[fpx_scheme]
        exp_bias = _n_ones(ebits - 1)
        max_fpx = (2 - 2 ** (-mbits + 1)) * 2 ** (exp_bias + 1)
        scale = max_fpx / local_amax
        scale_inv = 1.0 / scale

        # cast to fpx, then cast back to original dtype
        x = x * scale
        # print(f"x_scaled: {x[28, 61]}")
        # reshape to original shape
        ebits, mbits = FPX_TYPE[fpx_scheme]
        if use_triton:
            x = x.to(torch.float32)
            x_fpx = fp32_to_fpx_fake_quant_triton(x, ebits, mbits, sr_rounding)
            x_fpx_fp32 = fpx_to_fp32_fake_quant_triton(x_fpx, ebits, mbits)
            x_fpx_fp32 = x_fpx_fp32 * scale_inv
            x_fpx_repre = x_fpx_fp32.to(x_in_dtype)
            if (
                quant_granularity == QGran.blockwise
                or quant_granularity == QGran.tilewise
            ):
                x_fpx_repre = x_fpx_repre.view(h, w)
                x_fpx_repre = x_fpx_repre[:orig_h, :orig_w]
            del x_fpx, x_fpx_fp32
        else:
            if x.dtype == torch.float32:
                x_fpx = fp32_to_fpx_fake_quant(x, ebits, mbits, sr_rounding)
                x_fpx_fp32 = fpx_to_fp32_fake_quant(x_fpx, ebits, mbits)
                x_fpx_fp32 = x_fpx_fp32 * scale_inv
                x_fpx_repre = x_fpx_fp32.to(x_in_dtype)
                if (
                    quant_granularity == QGran.blockwise
                    or quant_granularity == QGran.tilewise
                ):
                    x_fpx_repre = x_fpx_repre.view(h, w)
                    x_fpx_repre = x_fpx_repre[:orig_h, :orig_w]
                del x_fpx, x_fpx_fp32
            elif x.dtype == torch.bfloat16:
                x_fpx = bf16_to_fpx_fake_quant(x, ebits, mbits, sr_rounding)
                x_fpx_bf16 = fpx_to_bf16_fake_quant(x_fpx, ebits, mbits)
                x_fpx_bf16 = x_fpx_bf16 * scale_inv
                x_fpx_repre = x_fpx_bf16.to(x_in_dtype)
                if (
                    quant_granularity == QGran.blockwise
                    or quant_granularity == QGran.tilewise
                ):
                    x_fpx_repre = x_fpx_repre.view(h, w)
                    x_fpx_repre = x_fpx_repre[:orig_h, :orig_w]
                del x_fpx, x_fpx_bf16
            else:
                raise ValueError(f"Unsupported dtype {x.dtype}")

        return x_fpx_repre


def cast_to_fpx_repre(
    x: torch.Tensor,
    fp8_meta_tensor,
    fp8_tensor,
    fpx_scheme: str,
    rowwise_quant: bool = False,
    sr_rounding: bool = False,
) -> torch.Tensor:
    x_in_dtype = x.dtype
    if not rowwise_quant:
        scale = fp8_meta_tensor.scale[fp8_tensor]
        scale_inv = fp8_meta_tensor.scale_inv[fp8_tensor]
    else:
        scale = fp8_meta_tensor.rw_scale[fp8_tensor]
        scale_inv = fp8_meta_tensor.rw_scale_inv[fp8_tensor]
    x = x * scale
    ebits, mbits = FPX_TYPE[fpx_scheme]
    if x.dtype == torch.float32:
        x_fpx = fp32_to_fpx_fake_quant(x, ebits, mbits, sr_rounding)
        x_fpx_fp32 = fpx_to_fp32_fake_quant(x_fpx, ebits, mbits)
        x_fpx_fp32 = x_fpx_fp32 * scale_inv
        x_fpx_repre = x_fpx_fp32.to(x_in_dtype)
        del x_fpx, x_fpx_fp32
    elif x.dtype == torch.bfloat16:
        x_fpx = bf16_to_fpx_fake_quant(x, ebits, mbits, sr_rounding)
        x_fpx_bf16 = fpx_to_bf16_fake_quant(x_fpx, ebits, mbits)
        x_fpx_bf16 = x_fpx_bf16 * scale_inv
        x_fpx_repre = x_fpx_bf16.to(x_in_dtype)
        del x_fpx, x_fpx_bf16
    else:
        raise ValueError(f"Unsupported dtype {x.dtype}")

    return x_fpx_repre


def fp32_to_fpx_fake_quant(
    x: torch.Tensor,
    ebits: int,
    mbits: int,
    sr_rounding: bool = False,  # stochastic rounding
) -> torch.Tensor:
    """
    Casts a tensor from Fp32 to FPx using fake quantization. Make sure x is already scaled.
    store in uint8 if ebits + mbits + 1 <= 8
    store in int16 if 8 < ebits + mbits + 1 <= 16
    refer to https://github.com/pytorch/ao/blob/main/torchao/prototype/custom_fp_utils.py
    """
    if ebits == 5 and mbits == 2:
        return fp32_to_fp8_e5m2_fake_quant(x)
    assert x.dtype == torch.float32, "Input must be float32"
    if 1 + ebits + mbits <= 8:
        out_type = torch.uint8
    else:
        assert 1 + ebits + mbits <= 16, "ebits + mbits + signbit must be <= 16"
        out_type = torch.int16

    # calculate constants
    exp_bias = _n_ones(ebits - 1)
    # all E bits and M bits are 1, sign bit is 0, e.g. S.1111.111
    naninf_int = _n_ones(ebits + mbits)
    # all E bits and M bits are 1 except the last mantissa bit, e.g. S.1111.110
    max_normal = (2 - 2 ** (-mbits + 1)) * 2 ** (exp_bias + 1)
    max_normal_int = naninf_int - 0x1
    # all E bits and M bits are 0 except the last exponent bit, e.g. S.0001.000
    min_normal = 2 ** (-exp_bias + 1)
    # round offset to add to mantissa, -1 because we round-to-nearest even
    round_offset_int32 = _n_ones(MBITS_FP32 - mbits - 1)

    # to conversion to denormal as well as rounding up to normal
    # equivelent to mantissa bit shift to right
    subnormal_exp = (
        # exp bias difference
        (EXP_BIAS_FP32 - exp_bias)
        # mantissa bits difference, we only use the least significant x bits
        + (MBITS_FP32 - mbits)
        # 1 bit for hidden mantissa bit for normal values
        + 1
    )
    subnormal_int = subnormal_exp << MBITS_FP32
    subnormal_float = torch.tensor(
        subnormal_int, dtype=torch.uint32, device=x.device
    ).view(torch.float32)

    # sign_mask = 0x1 << (ebits + mbits)

    # for bit manipulation
    # Note that we have torch.uint32, but some ops like cpu bit shifts
    # do not work on it. So, we stay in int32.
    x = x.view(torch.int32)
    # get fp32 sign
    sign_mask = x & 0x80000000
    # remove sign for now
    x = x ^ sign_mask
    # back to float32
    x = x.view(torch.float32)

    # set masks to handle different range of data
    naninf_mask = torch.logical_or((x == float("nan")), (x == float("inf")))
    saturate_mask = torch.logical_and(x >= max_normal, torch.logical_not(naninf_mask))
    subnormal_mask = torch.logical_and(x < min_normal, torch.logical_not(naninf_mask))
    normal_mask = torch.logical_not(torch.logical_or(saturate_mask, subnormal_mask))

    # https://github.com/pytorch/ao/blob/cfa53300c974b01f24d27aceb5678b3ea06e436f/torchao/prototype/custom_fp_utils.py
    if sr_rounding:
        # generate a shifting tensor for subnormal values
        shifting_tensor = torch.zeros_like(x, device=x.device)
        shifting_tensor = torch.where(subnormal_mask, min_normal, shifting_tensor)

        # shift the subnormal values to normal range
        x += shifting_tensor

        # view x as int32
        x = x.view(torch.int32)

        # generate a 32-bit integer
        rand_values = torch.randint(
            low=0, high=2**32 - 1, size=x.size(), device=x.device
        )
        # zero out the leading (1 + 8 + mbits) bits
        rand_mask = (1 << (MBITS_FP32 - mbits)) - 1
        # add the random bits
        x += rand_values & rand_mask

        # take the leading (1 + 8 + mbits) bits
        x = x & (~rand_mask)
        x = x.view(torch.float32)

        # shift the subnormal values back
        x -= shifting_tensor

    # handle subnormals, shift the mantissa and rounds
    x_subnormal = x + subnormal_float
    x_subnormal = x_subnormal.view(torch.int32)
    x_subnormal = x_subnormal - subnormal_int
    x_subnormal = x_subnormal.to(out_type)

    # normal range, adjust the exponent and round
    x_normal = x.view(torch.int32)
    # if the next bit right to the leat mantissa bit is odd
    mant_odd = (x_normal >> (MBITS_FP32 - mbits)) & 0x1
    # update exponent, round bias
    val_to_add = (EXP_BIAS_FP32 - exp_bias) << MBITS_FP32
    # round-to-nearest even
    x_normal += mant_odd + round_offset_int32
    x_normal -= val_to_add
    # truncate the extra mantissa bits
    x_normal = x_normal >> (MBITS_FP32 - mbits)
    x_normal = x_normal.to(out_type)

    x = torch.full_like(x, naninf_int, dtype=out_type, device=x.device)
    x = torch.where(subnormal_mask, x_subnormal, x)
    x = torch.where(normal_mask, x_normal, x)
    x = torch.where(saturate_mask, max_normal_int, x)

    # add sign back
    sign_lp = sign_mask >> (EBITS_FP32 + MBITS_FP32 - ebits - mbits)
    sign_lp = sign_lp.to(out_type)
    sign_0s = 0x1 << (ebits + mbits)
    # because of signed shift, we need to mask out the possible 1s
    sign_lp = sign_lp & sign_0s
    x = x | sign_lp

    return x.to(out_type)


def fpx_to_fp32_fake_quant(
    x: torch.Tensor,
    ebits: int,
    mbits: int,
) -> torch.Tensor:
    """
    Casts a tensor from FPx to Fp32 using fake quantization.
    Should scale back x outside this function.
    """
    if ebits == 5 and mbits == 2:
        return fp8_e5m2_to_fp32_fake_quant(x)
    assert x.dtype in [
        torch.uint8,
        torch.int8,
        torch.uint16,
        torch.int16,
    ], "Input must be uint8 or int16"
    assert ebits + mbits <= 16, "ebits + mbits + signbit must be <= 16"

    sign_mask = 0x1 << (ebits + mbits)
    exp_bias = _n_ones(ebits - 1)
    mantissa_mask = _n_ones(mbits)

    # save the sign
    sign_lp = x & sign_mask
    # remove sign
    x = x ^ sign_lp

    # zero mask
    zero_mask = x == 0
    # naninf mask
    naninf_mask = x == _n_ones(ebits + mbits)

    # subnormal mask, < min_normal e.g. S.0001.000
    subnormal_mask = x < (1 << mbits)
    # all E bits and M bits are 0 except the last exponent bit, e.g. S.0001.000
    min_normal = 2 ** (-exp_bias + 1)

    # subnormal values
    # a trick to adjust to normal region, then substract
    # set exp_bit to 1
    x_subnormal = x
    x_subnormal = x_subnormal | (0x1 << mbits)
    x = torch.where(subnormal_mask, x_subnormal, x)

    # normal values

    # 1. adjust exponent bits, and shift to 1:9
    exp_bits_lp = (x >> mbits).to(torch.int32)
    exp_bits_fp32 = exp_bits_lp - exp_bias + EXP_BIAS_FP32
    exp_bits_fp32 = exp_bits_fp32 << MBITS_FP32

    # 2. shift mantissa bits to 10:32
    mantissa_lp_int32 = (x & mantissa_mask).to(torch.int32)
    mantissa_bits_fp32 = mantissa_lp_int32 << (MBITS_FP32 - mbits)

    # 3.pack exp and mantissa
    result = exp_bits_fp32 | mantissa_bits_fp32

    result = result.view(torch.float32)
    # adjust subnormal values back
    result = torch.where(subnormal_mask, result - min_normal, result)
    result = torch.where(naninf_mask, float("inf"), result)

    # add sign back
    sign_fp32 = sign_lp.to(torch.int32)
    sign_fp32 = sign_fp32 << (EBITS_FP32 + MBITS_FP32 - ebits - mbits)

    result = result.view(torch.int32)
    result = result | sign_fp32
    result = result.view(torch.float32)

    return result


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 128}),
        triton.Config({"BLOCK_SIZE": 256}),
        triton.Config({"BLOCK_SIZE": 512}),
        triton.Config({"BLOCK_SIZE": 1024}),
    ],
    key=["N"],
)
@triton.jit
def fp32_to_fpx_fake_quant_triton_kernel(
    x_ptr,
    out_ptr,
    ebits,
    mbits,
    exp_bias,
    naninf_int,
    max_normal,
    max_normal_int,
    min_normal,
    subnormal_uint,
    subnormal_float,
    round_offset,
    seed,
    N,
    sr_rounding,
    EBITS_FP32: tl.constexpr,
    MBITS_FP32: tl.constexpr,
    EXP_BIAS_FP32: tl.constexpr,
    out_type: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
) -> tl.tensor:
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)

    # load x
    x = tl.load(x_ptr + offsets, mask=offsets < N, other=0.0)

    # bit manipulation to extract sign and process mantissa
    x_uint32 = libdevice.float_as_uint(x)
    sign_mask = x_uint32 & 0x80000000
    x = libdevice.uint_as_float(x_uint32 ^ sign_mask)  # remove sign

    # Masks for ranges
    naninf_mask = (x == float("nan")) & (x == float("inf"))
    saturate_mask = (x >= max_normal) & (~naninf_mask)
    subnormal_mask = (x < min_normal) & (~naninf_mask)
    normal_mask = ~(saturate_mask | subnormal_mask)

    # stochastic rounding
    shifting_tensor = tl.zeros_like(x)
    shifting_tensor = tl.where(subnormal_mask, min_normal, shifting_tensor)

    # shift the subnormal values to normal range
    x_sr = x + shifting_tensor
    x_sr = libdevice.float_as_uint(x_sr)
    # generate a 32-bit random integer
    rand_values = tl.randint(seed, offsets).to(tl.uint32)
    # zero out the leading (1 + 8 + mbits) bits
    rand_mask = (0x1 << (MBITS_FP32 - mbits)) - 1
    # add the random bits
    x_sr = x_sr + (rand_values & rand_mask)
    # take the leading (1 + 8 + mbits) bits
    x_sr = x_sr & (~rand_mask)
    x_sr = libdevice.uint_as_float(x_sr)
    # shift the subnormal values back
    x_sr = x_sr - shifting_tensor

    # use where to control the if logic of stochastic rounding
    x = tl.where(sr_rounding, x_sr, x)

    # handle subnormals, shift the mantissa and rounds
    x_subnormal = libdevice.float_as_uint(x + subnormal_float)
    x_subnormal = (x_subnormal - subnormal_uint).to(out_type)

    # handle normal values
    x_normal = libdevice.float_as_uint(x)
    mant_odd = (x_normal >> (MBITS_FP32 - mbits)) & 0x1
    val_to_add = (EXP_BIAS_FP32 - exp_bias) << MBITS_FP32
    # round-to-nearest even
    x_normal += mant_odd + round_offset
    x_normal -= val_to_add
    # truncate the extra mantissa bits
    x_normal = x_normal >> (MBITS_FP32 - mbits)
    x_normal = x_normal.to(out_type)

    # combine the results
    x = tl.where(subnormal_mask, x_subnormal, naninf_int)
    x = tl.where(saturate_mask, max_normal_int, x)
    x = tl.where(normal_mask, x_normal, x)

    # add sign back
    sign_lp = sign_mask >> (EBITS_FP32 + MBITS_FP32 - ebits - mbits)
    sign_lp = sign_lp.to(out_type)
    x = x | sign_lp

    # store the result
    tl.store(out_ptr + offsets, x, mask=offsets < N)


def fp32_to_fpx_fake_quant_triton(
    x: torch.Tensor,
    ebits: int,
    mbits: int,
    sr_rounding: bool = False,  # stochastic rounding
) -> torch.Tensor:
    assert x.dtype == torch.float32, "Input must be float32"

    if ebits == 5 and mbits == 2:
        return fp32_to_fp8_e5m2_fake_quant(x)
    assert x.dtype == torch.float32, "Input must be float32"
    if 1 + ebits + mbits <= 8:
        out_torch_type = torch.uint8
        out_triton_type = tl.uint8
    else:
        assert 1 + ebits + mbits <= 16, "ebits + mbits + signbit must be <= 16"
        out_torch_type = torch.int16
        out_triton_type = tl.uint16

    # calculate constants
    exp_bias = _n_ones(ebits - 1)
    # all E bits and M bits are 1, sign bit is 0, e.g. S.1111.111
    naninf_int = _n_ones(ebits + mbits)
    # all E bits and M bits are 1 except the last mantissa bit, e.g. S.1111.110
    max_normal = (2 - 2 ** (-mbits + 1)) * 2 ** (exp_bias + 1)
    max_normal_int = naninf_int - 0x1
    # all E bits and M bits are 0 except the last exponent bit, e.g. S.0001.000
    min_normal = 2 ** (-exp_bias + 1)
    # round offset to add to mantissa, -1 because we round-to-nearest even
    round_offset_int32 = _n_ones(MBITS_FP32 - mbits - 1)

    # to conversion to denormal as well as rounding up to normal
    # equivelent to mantissa bit shift to right
    subnormal_exp = (
        # exp bias difference
        (EXP_BIAS_FP32 - exp_bias)
        # mantissa bits difference, we only use the least significant x bits
        + (MBITS_FP32 - mbits)
        # 1 bit for hidden mantissa bit for normal values
        + 1
    )
    subnormal_uint = subnormal_exp << MBITS_FP32
    subnormal_float = torch.tensor(
        subnormal_uint, dtype=torch.uint32, device=x.device
    ).view(torch.float32)
    subnormal_float = subnormal_float.item()

    out = torch.empty_like(x, dtype=out_torch_type)

    seed = torch.randint(0, 2**32 - 1, (1,), device=x.device)

    # lancuh the triton kernel
    grid = lambda meta: (triton.cdiv(x.numel(), meta["BLOCK_SIZE"]),)
    fp32_to_fpx_fake_quant_triton_kernel[grid](
        x,
        out,
        ebits,
        mbits,
        exp_bias,
        naninf_int,
        max_normal,
        max_normal_int,
        min_normal,
        subnormal_uint,
        subnormal_float,
        round_offset_int32,
        seed,
        x.numel(),
        sr_rounding,
        EBITS_FP32=EBITS_FP32,
        MBITS_FP32=MBITS_FP32,
        EXP_BIAS_FP32=EXP_BIAS_FP32,
        out_type=out_triton_type,
    )

    return out


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 128}),
        triton.Config({"BLOCK_SIZE": 256}),
        triton.Config({"BLOCK_SIZE": 512}),
        triton.Config({"BLOCK_SIZE": 1024}),
    ],
    key=["N"],
)
@triton.jit
def fpx_to_fp32_triton_kernel(
    x_ptr,
    out_ptr,
    ebits,
    mbits,
    exp_bias,
    naninf_int,
    min_normal,
    mantissa_mask,
    sign_mask,
    N,
    EBITS_FP32: tl.constexpr,
    MBITS_FP32: tl.constexpr,
    EXP_BIAS_FP32: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # Get program ID and start index for this block
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)

    # Load input tensor
    x = tl.load(x_ptr + offsets, mask=offsets < N, other=0).to(tl.uint32)

    # Extract sign bit
    sign_lp = x & sign_mask
    x = x ^ sign_lp  # Remove sign bit

    # Masks
    zero_mask = x == 0
    naninf_mask = x == naninf_int
    subnormal_mask = x < (1 << mbits)

    # Subnormal values
    x_subnormal = x
    x_subnormal = x_subnormal | (0x1 << mbits)
    x = tl.where(subnormal_mask, x_subnormal, x)

    # Normal values
    # 1. adjust exponent bits, and shift to 1:9
    exp_bits_lp = (x >> mbits).to(tl.uint32)
    exp_bits_fp32 = exp_bits_lp - exp_bias + EXP_BIAS_FP32
    exp_bits_fp32 = exp_bits_fp32 << MBITS_FP32

    # 2. shift mantissa bits to 10:32
    mantissa_lp_int32 = (x & mantissa_mask).to(tl.uint32)
    mantissa_bits_fp32 = mantissa_lp_int32 << (MBITS_FP32 - mbits)

    # 3.pack exp and mantissa
    result = exp_bits_fp32 | mantissa_bits_fp32
    result = libdevice.uint_as_float(result)

    # adjust subnormal values back
    result = tl.where(subnormal_mask, result - min_normal, result)
    result = tl.where(naninf_mask, float("inf"), result)

    # Add sign back
    sign_fp32 = sign_lp.to(tl.uint32)
    sign_fp32 = sign_fp32 << (EBITS_FP32 + MBITS_FP32 - ebits - mbits)

    result = libdevice.float_as_uint(result)
    result = result | sign_fp32
    result = libdevice.uint_as_float(result)

    # Store the result
    tl.store(out_ptr + offsets, result, mask=offsets < N)


def fpx_to_fp32_fake_quant_triton(
    x: torch.Tensor,
    ebits: int,
    mbits: int,
) -> torch.Tensor:
    """
    Casts a tensor from FPx to Fp32 using fake quantization.
    Should scale back x outside this function.
    """
    if ebits == 5 and mbits == 2:
        return fp8_e5m2_to_fp32_fake_quant(x)
    assert x.dtype in [
        torch.uint8,
        torch.int8,
        torch.uint16,
        torch.int16,
    ], "Input must be uint8 or int16"
    assert ebits + mbits <= 16, "ebits + mbits + signbit must be <= 16"

    sign_mask = 0x1 << (ebits + mbits)
    exp_bias = _n_ones(ebits - 1)
    mantissa_mask = _n_ones(mbits)
    naninf_int = _n_ones(ebits + mbits)
    min_normal = 2 ** (-exp_bias + 1)

    out = torch.empty_like(x, dtype=torch.float32)
    grid = lambda meta: (triton.cdiv(x.numel(), meta["BLOCK_SIZE"]),)
    fpx_to_fp32_triton_kernel[grid](
        x,
        out,
        ebits,
        mbits,
        exp_bias,
        naninf_int,
        min_normal,
        mantissa_mask,
        sign_mask,
        x.numel(),
        EBITS_FP32=EBITS_FP32,
        MBITS_FP32=MBITS_FP32,
        EXP_BIAS_FP32=EXP_BIAS_FP32,
    )

    return out


import struct


def binary(num, dtype):
    if dtype == torch.float16 or dtype == torch.bfloat16:
        packed = struct.pack("!e", num)  # Pack as 16-bit signed integer
    if dtype == torch.int16 or dtype == torch.uint16:
        packed = struct.pack("!h", num)
    return "".join(f"{byte:08b}" for byte in packed)


def bf16_to_fpx_fake_quant(
    x: torch.Tensor,
    ebits: int,
    mbits: int,
    sr_rounding: bool = False,  # stochastic rounding
) -> torch.Tensor:
    """
    Casts a tensor from bf16 to FPx using fake quantization. Make sure x is already scaled.
    store in uint8 if ebits + mbits + 1 <= 8
    store in int16 if 8 < ebits + mbits + 1 <= 16
    refer to https://github.com/pytorch/ao/blob/main/torchao/prototype/custom_fp_utils.py
    """
    if ebits == 5 and mbits == 2:
        return bf16_to_fp8_e5m2_fake_quant(x)
    assert x.dtype == torch.bfloat16, "Input must be bfloat16"
    if 1 + ebits + mbits <= 8:
        out_type = torch.uint8
    else:
        assert 1 + ebits + mbits <= 16, "ebits + mbits + signbit must be <= 16"
        out_type = torch.int16

    # calculate constants
    exp_bias = _n_ones(ebits - 1)
    # all E bits and M bits are 1, sign bit is 0, e.g. S.1111.111
    naninf_int = _n_ones(ebits + mbits)
    # all E bits and M bits are 1 except the last mantissa bit, e.g. S.1111.110
    max_normal = (2 - 2 ** (-mbits + 1)) * 2 ** (exp_bias + 1)
    max_normal_int = naninf_int - 0x1
    # all E bits and M bits are 0 except the last exponent bit, e.g. S.0001.000
    min_normal = 2 ** (-exp_bias + 1)
    # round offset to add to mantissa, -1 because we round-to-nearest even
    round_offset_int16 = _n_ones(MBITS_BF16 - mbits - 1)

    # to conversion to denormal as well as rounding up to normal
    # equivelent to mantissa bit shift to right
    subnormal_exp = (
        # exp bias difference
        (EXP_BIAS_BF16 - exp_bias)
        # mantissa bits difference, we only use the least significant x bits
        + (MBITS_BF16 - mbits)
        # 1 bit for hidden mantissa bit for normal values
        + 1
    )
    subnormal_int = subnormal_exp << MBITS_BF16
    subnormal_float = torch.tensor(
        subnormal_int, dtype=torch.uint16, device=x.device
    ).view(torch.bfloat16)

    # sign_mask = 0x1 << (ebits + mbits)

    # for bit manipulation
    # Note that we have torch.uint16, but some ops like cpu bit shifts
    # do not work on it. So, we stay in int16.
    x = x.view(torch.int16)
    # get bf16 sign
    sign_mask = x & 0x8000
    # remove sign for now
    x = x ^ sign_mask
    # back to bfloat16
    x = x.view(torch.bfloat16)

    # set masks to handle different range of data
    naninf_mask = torch.logical_or((x == float("nan")), (x == float("inf")))
    saturate_mask = torch.logical_and(x >= max_normal, torch.logical_not(naninf_mask))
    subnormal_mask = torch.logical_and(x < min_normal, torch.logical_not(naninf_mask))
    normal_mask = torch.logical_not(torch.logical_or(saturate_mask, subnormal_mask))

    # https://github.com/pytorch/ao/blob/cfa53300c974b01f24d27aceb5678b3ea06e436f/torchao/prototype/custom_fp_utils.py
    if sr_rounding:
        # generate a shifting tensor for subnormal values
        shifting_tensor = torch.zeros_like(x, device=x.device)
        shifting_tensor = torch.where(subnormal_mask, min_normal, shifting_tensor)

        # shift the subnormal values to normal range
        x += shifting_tensor

        # view x as int16
        x = x.view(torch.int16)

        # generate a 16-bit integer
        rand_values = torch.randint(
            low=0, high=2**16 - 1, size=x.size(), device=x.device
        )
        # zero out the leading (1 + 8 + mbits) bits
        rand_mask = (1 << (MBITS_BF16 - mbits)) - 1
        # add the random bits
        x += rand_values & rand_mask

        # take the leading (1 + 8 + mbits) bits
        x = x & (~rand_mask)
        x = x.view(torch.bfloat16)

        # shift the subnormal values back
        x -= shifting_tensor

    # handle subnormals, shift the mantissa and rounds
    x_subnormal = x + subnormal_float
    x_subnormal = x_subnormal.view(torch.int16)
    x_subnormal = x_subnormal - subnormal_int
    x_subnormal = x_subnormal.to(out_type)

    # normal range, adjust the exponent and round
    x_normal = x.view(torch.int16)
    # if the next bit right to the leat mantissa bit is odd
    mant_odd = (x_normal >> (MBITS_BF16 - mbits)) & 0x1
    # update exponent, round bias
    val_to_add = (EXP_BIAS_BF16 - exp_bias) << MBITS_BF16
    x_normal -= val_to_add
    # round-to-nearest even
    x_normal += mant_odd + round_offset_int16
    # truncate the extra mantissa bits
    x_normal = x_normal >> (MBITS_BF16 - mbits)
    x_normal = x_normal.to(out_type)

    x = torch.full_like(x, naninf_int, dtype=out_type, device=x.device)
    x = torch.where(subnormal_mask, x_subnormal, x)
    x = torch.where(normal_mask, x_normal, x)
    x = torch.where(saturate_mask, max_normal_int, x)

    # add sign back
    sign_lp = sign_mask >> (EBITS_BF16 + MBITS_BF16 - ebits - mbits)
    sign_lp = sign_lp.to(out_type)
    sign_0s = 0x1 << (ebits + mbits)
    # because of signed shift, we need to mask out the possible 1s
    sign_lp = sign_lp & sign_0s
    x = x | sign_lp

    return x.to(out_type)


def fpx_to_bf16_fake_quant(
    x: torch.Tensor,
    ebits: int,
    mbits: int,
) -> torch.Tensor:
    """
    Casts a tensor from FPx to bf16 using fake quantization.
    Should scale back x outside this function.
    """
    if ebits == 5 and mbits == 2:
        return fp8_e5m2_to_bf16_fake_quant(x)
    assert x.dtype in [
        torch.uint8,
        torch.int8,
        torch.uint16,
        torch.int16,
    ], "Input must be uint8 or int16"
    assert ebits + mbits <= 16, "ebits + mbits + signbit must be <= 16"

    sign_mask = 0x1 << (ebits + mbits)
    exp_bias = _n_ones(ebits - 1)
    mantissa_mask = _n_ones(mbits)

    # save the sign
    sign_lp = x & sign_mask
    # remove sign
    x = x ^ sign_lp

    # zero mask
    zero_mask = x == 0
    # naninf mask
    naninf_mask = x == _n_ones(ebits + mbits)

    # subnormal mask, < min_normal e.g. S.0001.000
    subnormal_mask = x < (1 << mbits)
    # all E bits and M bits are 0 except the last exponent bit, e.g. S.0001.000
    min_normal = 2 ** (-exp_bias + 1)

    # subnormal values
    # a trick to adjust to normal region, then substract
    # set exp_bit to 1
    x_subnormal = x
    x_subnormal = x_subnormal | (0x1 << mbits)
    x = torch.where(subnormal_mask, x_subnormal, x)

    # normal values

    # 1. adjust exponent bits, and shift to 1:9
    exp_bits_lp = (x >> mbits).to(torch.int16)
    exp_bits_bf16 = exp_bits_lp - exp_bias + EXP_BIAS_BF16
    exp_bits_bf16 = exp_bits_bf16 << MBITS_BF16

    # 2. shift mantissa bits to 10:16
    mantissa_lp_int16 = (x & mantissa_mask).to(torch.int16)
    mantissa_bits_bf16 = mantissa_lp_int16 << (MBITS_BF16 - mbits)

    # 3.pack exp and mantissa
    result = exp_bits_bf16 | mantissa_bits_bf16

    result = result.view(torch.bfloat16)
    # adjust subnormal values back
    result = torch.where(subnormal_mask, result - min_normal, result)
    result = torch.where(naninf_mask, float("inf"), result)

    # add sign back
    sign_bf16 = sign_lp.to(torch.int16)
    sign_bf16 = sign_bf16 << (EBITS_BF16 + MBITS_BF16 - ebits - mbits)

    result = result.view(torch.int16)
    result = result | sign_bf16
    result = result.view(torch.bfloat16)

    return result


def fp32_to_fp8_e5m2_fake_quant(
    x: torch.Tensor,
) -> torch.Tensor:
    """
    Casts a tensor from Fp32 to FPx using fake quantization. Make sure x is already scaled.
    store in uint8
    ebits = 5, mbits = 2
    refer to https://github.com/pytorch/ao/blob/main/torchao/prototype/custom_fp_utils.py
    """
    ebits = 5
    mbits = 2
    assert x.dtype == torch.float32, "Input must be float32"
    out_type = torch.uint8
    # calculate constants
    exp_bias = _n_ones(ebits - 1)
    # all E bits and M bits are 1. e.g. S.11111.00
    inf_int = _n_ones(ebits + mbits) - _n_ones(mbits)
    # all E bits are 1, M bits are {01, 10, 11}. Just select one for simplicity. S.11111.11
    nan_int = _n_ones(ebits + mbits)
    # all E bits and M bits are 1 except the last E bit, e.g. S.11110.11
    # max_normal = (2 - 0.25) * 2 ** 15
    max_normal = (2 - 2 ** (-mbits)) * 2 ** (exp_bias)
    assert max_normal == 57344.0, "max_normal must be 57344.0"
    # S.11110.11 = S.11111.00 - 1
    max_normal_int = inf_int - 0x1
    # all E bits and M bits are 0 except the last exponent bit, e.g. S.00001.00
    min_normal = 2 ** (-exp_bias + 1)
    # round offset to add to mantissa, -1 because we round-to-nearest even
    round_offset_int32 = _n_ones(MBITS_FP32 - mbits - 1)
    # to conversion to denormal as well as rounding up to normal
    # equivelent to mantissa bit shift to right
    subnormal_exp = (
        # exp bias difference
        (EXP_BIAS_FP32 - exp_bias)
        # mantissa bits difference, we only use the least significant x bits
        + (MBITS_FP32 - mbits)
        # 1 bit for hidden mantissa bit for normal values
        + 1
    )
    subnormal_int = subnormal_exp << MBITS_FP32
    subnormal_float = torch.tensor(
        subnormal_int, dtype=torch.uint32, device=x.device
    ).view(torch.float32)
    # sign_mask = 0x1 << (ebits + mbits)
    # for bit manipulation
    # Note that we have torch.uint32, but some ops like cpu bit shifts
    # do not work on it. So, we stay in int32.
    x = x.view(torch.int32)
    # get fp32 sign
    sign_mask = x & 0x80000000
    # remove sign for now
    x = x ^ sign_mask
    # back to float32
    x = x.view(torch.float32)
    # set masks to handle different range of data
    nan_mask = x == float("nan")
    inf_mask = x == float("inf")
    naninf_mask = torch.logical_or(nan_mask, inf_mask)
    saturate_mask = torch.logical_and(x >= max_normal, torch.logical_not(naninf_mask))
    subnormal_mask = torch.logical_and(x < min_normal, torch.logical_not(naninf_mask))
    normal_mask = torch.logical_not(torch.logical_or(saturate_mask, subnormal_mask))
    # handle subnormals, shift the mantissa and rounds
    x_subnormal = x + subnormal_float
    x_subnormal = x_subnormal.view(torch.int32)
    x_subnormal = x_subnormal - subnormal_int
    x_subnormal = x_subnormal.to(out_type)
    # normal range, adjust the exponent and round
    x_normal = x.view(torch.int32)
    # if the next bit right to the leat mantissa bit is odd
    mant_odd = (x_normal >> (MBITS_FP32 - mbits)) & 0x1
    # update exponent, round bias
    val_to_add = (EXP_BIAS_FP32 - exp_bias) << MBITS_FP32
    # round-to-nearest even
    x_normal += mant_odd + round_offset_int32
    x_normal -= val_to_add
    # truncate the extra mantissa bits
    x_normal = x_normal >> (MBITS_FP32 - mbits)
    x_normal = x_normal.to(out_type)
    x = torch.full_like(x, nan_int, dtype=out_type, device=x.device)
    x = torch.where(inf_mask, inf_int, x)
    x = torch.where(subnormal_mask, x_subnormal, x)
    x = torch.where(normal_mask, x_normal, x)
    x = torch.where(saturate_mask, max_normal_int, x)
    # add sign back
    sign_lp = sign_mask >> (EBITS_FP32 + MBITS_FP32 - ebits - mbits)
    sign_lp = sign_lp.to(out_type)
    sign_0s = 0x1 << (ebits + mbits)
    # because of signed shift, we need to mask out the possible 1s
    sign_lp = sign_lp & sign_0s
    x = x | sign_lp
    return x.to(out_type)


def fp8_e5m2_to_fp32_fake_quant(
    x: torch.Tensor,
) -> torch.Tensor:
    """
    Casts a tensor from FP8_E5M2 to Fp32 using fake quantization.
    Should scale back x outside this function.
    """
    ebits = 5
    mbits = 2
    assert x.dtype in [
        torch.uint8,
        torch.int8,
    ], "Input must be uint8 or int8"
    sign_mask = 0x1 << (ebits + mbits)
    exp_bias = _n_ones(ebits - 1)
    mantissa_mask = _n_ones(mbits)
    # save the sign
    sign_lp = x & sign_mask
    # remove sign
    x = x ^ sign_lp
    # zero mask
    zero_mask = x == 0
    # naninf mask
    # all E bits and M bits are 1. e.g. S.11111.00
    inf_int = _n_ones(ebits + mbits) - _n_ones(mbits)
    # all E bits are 1, M bits are {01, 10, 11}.
    nan_int = _n_ones(ebits + mbits)
    inf_mask = x == inf_int
    nan_mask = torch.logical_and(
        (x >> mbits) == _n_ones(ebits), torch.logical_not(inf_mask)
    )
    # subnormal mask, < min_normal e.g. S.00001.00
    subnormal_mask = x < (1 << mbits)
    # all E bits and M bits are 0 except the last exponent bit, e.g. S.00001.00
    min_normal = 2 ** (-exp_bias + 1)
    # subnormal values
    # a trick to adjust to normal region, then substract
    # set exp_bit to 1
    x_subnormal = x
    x_subnormal = x_subnormal | (0x1 << mbits)
    x = torch.where(subnormal_mask, x_subnormal, x)
    # normal values
    # 1. adjust exponent bits, and shift to 1:9
    exp_bits_lp = (x >> mbits).to(torch.int32)
    exp_bits_fp32 = exp_bits_lp - exp_bias + EXP_BIAS_FP32
    exp_bits_fp32 = exp_bits_fp32 << MBITS_FP32
    # 2. shift mantissa bits to 10:32
    mantissa_lp_int32 = (x & mantissa_mask).to(torch.int32)
    mantissa_bits_fp32 = mantissa_lp_int32 << (MBITS_FP32 - mbits)
    # 3.pack exp and mantissa
    result = exp_bits_fp32 | mantissa_bits_fp32
    result = result.view(torch.float32)
    # adjust subnormal values back
    result = torch.where(subnormal_mask, result - min_normal, result)
    result = torch.where(inf_mask, float("inf"), result)
    result = torch.where(nan_mask, float("nan"), result)
    # add sign back
    sign_fp32 = sign_lp.to(torch.int32)
    sign_fp32 = sign_fp32 << (EBITS_FP32 + MBITS_FP32 - ebits - mbits)
    result = result.view(torch.int32)
    result = result | sign_fp32
    result = result.view(torch.float32)
    return result


def bf16_to_fp8_e5m2_fake_quant(
    x: torch.Tensor,
) -> torch.Tensor:
    """
    Casts a tensor from bf16 to FPx using fake quantization. Make sure x is already scaled.
    store in uint8
    ebits = 5, mbits = 2
    refer to https://github.com/pytorch/ao/blob/main/torchao/prototype/custom_fp_utils.py
    """
    assert x.dtype == torch.bfloat16, "Input must be bfloat16"
    ebits = 5
    mbits = 2
    out_type = torch.uint8
    # calculate constants
    exp_bias = _n_ones(ebits - 1)
    # all E bits and M bits are 1. e.g. S.11111.00
    inf_int = _n_ones(ebits + mbits) - _n_ones(mbits)
    # all E bits are 1, M bits are {01, 10, 11}. Just select one for simplicity. S.11111.11
    nan_int = _n_ones(ebits + mbits)
    # all E bits and M bits are 1 except the last E bit, e.g. S.11110.11
    # max_normal = (2 - 0.25) * 2 ** 15
    max_normal = (2 - 2 ** (-mbits)) * 2 ** (exp_bias)
    assert max_normal == 57344.0, "max_normal must be 57344.0"
    max_normal_int = inf_int - 0x1
    # all E bits and M bits are 0 except the last exponent bit, e.g. S.0001.000
    min_normal = 2 ** (-exp_bias + 1)
    # round offset to add to mantissa, -1 because we round-to-nearest even
    round_offset_int16 = _n_ones(MBITS_BF16 - mbits - 1)
    # to conversion to denormal as well as rounding up to normal
    # equivelent to mantissa bit shift to right
    subnormal_exp = (
        # exp bias difference
        (EXP_BIAS_BF16 - exp_bias)
        # mantissa bits difference, we only use the least significant x bits
        + (MBITS_BF16 - mbits)
        # 1 bit for hidden mantissa bit for normal values
        + 1
    )
    subnormal_int = subnormal_exp << MBITS_BF16
    subnormal_float = torch.tensor(
        subnormal_int, dtype=torch.uint16, device=x.device
    ).view(torch.bfloat16)
    # sign_mask = 0x1 << (ebits + mbits)
    # for bit manipulation
    # Note that we have torch.uint16, but some ops like cpu bit shifts
    # do not work on it. So, we stay in int16.
    x = x.view(torch.int16)
    # get bf16 sign
    sign_mask = x & 0x8000
    # remove sign for now
    x = x ^ sign_mask
    # back to bfloat16
    x = x.view(torch.bfloat16)
    # set masks to handle different range of data
    nan_mask = x == float("nan")
    inf_mask = x == float("inf")
    naninf_mask = torch.logical_or(nan_mask, inf_mask)
    saturate_mask = torch.logical_and(x >= max_normal, torch.logical_not(naninf_mask))
    subnormal_mask = torch.logical_and(x < min_normal, torch.logical_not(naninf_mask))
    normal_mask = torch.logical_not(torch.logical_or(saturate_mask, subnormal_mask))
    # handle subnormals, shift the mantissa and rounds
    x_subnormal = x + subnormal_float
    x_subnormal = x_subnormal.view(torch.int16)
    x_subnormal = x_subnormal - subnormal_int
    x_subnormal = x_subnormal.to(out_type)
    # normal range, adjust the exponent and round
    x_normal = x.view(torch.int16)
    # if the next bit right to the leat mantissa bit is odd
    mant_odd = (x_normal >> (MBITS_BF16 - mbits)) & 0x1
    # update exponent, round bias
    val_to_add = (EXP_BIAS_BF16 - exp_bias) << MBITS_BF16
    x_normal -= val_to_add
    # round-to-nearest even
    x_normal += mant_odd + round_offset_int16
    # truncate the extra mantissa bits
    x_normal = x_normal >> (MBITS_BF16 - mbits)
    x_normal = x_normal.to(out_type)
    x = torch.full_like(x, nan_int, dtype=out_type, device=x.device)
    x = torch.where(inf_mask, inf_int, x)
    x = torch.where(subnormal_mask, x_subnormal, x)
    x = torch.where(normal_mask, x_normal, x)
    x = torch.where(saturate_mask, max_normal_int, x)
    # add sign back
    sign_lp = sign_mask >> (EBITS_BF16 + MBITS_BF16 - ebits - mbits)
    sign_lp = sign_lp.to(out_type)
    sign_0s = 0x1 << (ebits + mbits)
    # because of signed shift, we need to mask out the possible 1s
    sign_lp = sign_lp & sign_0s
    x = x | sign_lp
    return x.to(out_type)


def fp8_e5m2_to_bf16_fake_quant(
    x: torch.Tensor,
) -> torch.Tensor:
    """
    Casts a tensor from FPx to bf16 using fake quantization.
    Should scale back x outside this function.
    """
    ebits = 5
    mbits = 2
    assert x.dtype in [
        torch.uint8,
        torch.int8,
    ], "Input must be uint8 or int8"
    assert ebits + mbits <= 16, "ebits + mbits + signbit must be <= 16"
    sign_mask = 0x1 << (ebits + mbits)
    exp_bias = _n_ones(ebits - 1)
    mantissa_mask = _n_ones(mbits)
    # save the sign
    sign_lp = x & sign_mask
    # remove sign
    x = x ^ sign_lp
    # zero mask
    zero_mask = x == 0
    # naninf mask
    # all E bits and M bits are 1. e.g. S.11111.00
    inf_int = _n_ones(ebits + mbits) - _n_ones(mbits)
    # all E bits are 1, M bits are {01, 10, 11}.
    nan_int = _n_ones(ebits + mbits)
    inf_mask = x == inf_int
    nan_mask = torch.logical_and(
        (x >> mbits) == _n_ones(ebits), torch.logical_not(inf_mask)
    )
    # subnormal mask, < min_normal e.g. S.0001.000
    subnormal_mask = x < (1 << mbits)
    # all E bits and M bits are 0 except the last exponent bit, e.g. S.0001.000
    min_normal = 2 ** (-exp_bias + 1)
    # subnormal values
    # a trick to adjust to normal region, then substract
    # set exp_bit to 1
    x_subnormal = x
    x_subnormal = x_subnormal | (0x1 << mbits)
    x = torch.where(subnormal_mask, x_subnormal, x)
    # normal values
    # 1. adjust exponent bits, and shift to 1:9
    exp_bits_lp = (x >> mbits).to(torch.int16)
    exp_bits_bf16 = exp_bits_lp - exp_bias + EXP_BIAS_BF16
    exp_bits_bf16 = exp_bits_bf16 << MBITS_BF16
    # 2. shift mantissa bits to 10:16
    mantissa_lp_int16 = (x & mantissa_mask).to(torch.int16)
    mantissa_bits_bf16 = mantissa_lp_int16 << (MBITS_BF16 - mbits)
    # 3.pack exp and mantissa
    result = exp_bits_bf16 | mantissa_bits_bf16
    result = result.view(torch.bfloat16)
    # adjust subnormal values back
    result = torch.where(subnormal_mask, result - min_normal, result)
    result = torch.where(inf_mask, float("inf"), result)
    result = torch.where(nan_mask, float("nan"), result)
    # add sign back
    sign_bf16 = sign_lp.to(torch.int16)
    sign_bf16 = sign_bf16 << (EBITS_BF16 + MBITS_BF16 - ebits - mbits)
    result = result.view(torch.int16)
    result = result | sign_bf16
    result = result.view(torch.bfloat16)
    return result
