import math
import torch
from typing import List, Optional, Union, Dict, Any
from quant_framework.fpx.fpx_config import FPXConfig
from quant_framework.fpx.fpx_fake_quantization import cast_to_fpx_repre_dynamic_scale


def frob_norm(x, **kwargs):
    return x.pow(2).sum(**kwargs).sqrt()


def get_quant_error(
    x: torch.Tensor,
    fpx_configs: List[FPXConfig],
    dim: int = -1,
) -> torch.Tensor:
    quant_errors = []
    for fpx_config in fpx_configs:
        x_fpx_repre = cast_to_fpx_repre_dynamic_scale(
            x, fpx_config.fpx_format, fpx_config.rowwise_quant
        )
        quant_error = frob_norm(x - x_fpx_repre, dim=dim)
        quant_errors.append(quant_error)
        del x_fpx_repre
    # concat all quant errors into a single tensor on dim=0, [len(fpx_configs), x.shape[-1]]
    quant_errors = torch.stack(quant_errors, dim=0)
    return quant_errors


def get_estimate_error(
    quant_error: torch.Tensor, grad_norm: torch.Tensor, numel: int, dim: int = -1
) -> torch.Tensor:

    # each element in the output tensor represents the estimated loss error
    # when applying the i-th fpx config
    return frob_norm(quant_error * grad_norm, dim=dim) / math.sqrt(numel)
