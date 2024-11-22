import torch
from torch import nn
from functools import partial
import transformers
from transformers import GPT2LMHeadModel

from quant_framework.fpx.fpx_config import FPXConfig
from quant_framework.fpx.fpx_fake_quantization import (
    cast_to_fpx_repre_dynamic_scale,
    FPX_TYPE,
)


def frob_norm(x, **kwargs):
    return x.pow(2).sum(**kwargs).sqrt()


def cast_if_needed(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Cast tensor to dtype"""
    if tensor is None:
        return None
    if tensor.dtype == dtype:
        return tensor
    with torch.enable_grad():
        return tensor.to(dtype=dtype)


def fpx_hook(module, input, fpx_configs):
    # fpx both input and weights
    with torch.no_grad():
        # original_input = input[0].data.detach().clone()
        input[0].data.copy_(
            cast_to_fpx_repre_dynamic_scale(
                input[0].data, fpx_configs[0].fpx_format, fpx_configs[0].rowwise_quant
            )
        )
        # new_input = input[0].data
        # quant_err = frob_norm(new_input - original_input)
        # if torch.distributed.get_rank() == 0:
        #     print(f"### quant_err: {quant_err}, original_input: {original_input.dtype}, min: {original_input.abs().min()}, max: {original_input.abs().max()}")
        # module.weight.data.copy_(
        #     cast_to_fpx_repre_dynamic_scale(module.weight.data, fpx_configs[1].fpx_format, fpx_configs[1].rowwise_quant)
        # )
        # module.bias.data.copy_(
        #     cast_to_fpx_repre_dynamic_scale(module.bias.data, fpx_configs[1].fpx_format, fpx_configs[1].rowwise_quant)
        # )

    return input


def add_quantization_hook_to_model(model, fpx_configs=None) -> None:
    if isinstance(model, GPT2LMHeadModel):
        model_roi = model.transformer.h
    else:
        model_roi = model
    for name, module in model_roi.named_modules():
        if isinstance(module, nn.Linear) or isinstance(
            module, transformers.pytorch_utils.Conv1D
        ):  # and name == "0.attn.c_attn"
            # if torch.distributed.get_rank() == 0:
            #     print(f"### {name}")
            # register forward pre-hook to the quantize the input and weights
            if fpx_configs is None:
                # default fp8_e4m3 tensorwise
                # fpx_config = [FPXConfig(8, "fp8_e4m3", True) for _ in range(2)]
                fpx_config = [FPXConfig(16, "bf16", False) for _ in range(2)]
            else:
                fpx_config = fpx_configs[name]
            hook_with_config = partial(fpx_hook, fpx_configs=fpx_config)
            module.register_forward_pre_hook(hook_with_config)

    return
