from ast import Dict
import torch
from typing import List, Tuple, Union, Optional, Dict, Any
from quant_framework.module.utils import cast_if_needed, clear_tensor_data
from quant_framework.fpx.fpx_config import (
    FPXConfig,
    prepare_fpx_configs,
)
from quant_framework.fpx.fpx_fake_quantization import cast_to_fpx_repre_dynamic_scale
from quant_framework.fpx.estimate_error_utils import (
    frob_norm,
    get_quant_error,
    get_estimate_error,
)
from quant_framework.module.base import FPXBaseModule


class _FPXLinear(torch.autograd.Function):
    """
    Fake quantization linear function
    store quantized weights and bias for backward
    """

    @staticmethod
    def forward(
        ctx,
        inp: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        use_bias: bool,
        activation_dtype: torch.dtype,
        name: str,
        fpx: bool,
        fpx_configs: List[List[FPXConfig]],
        estimate_quant_error: bool,
        loss_error_meta: Dict[str, Any],
        candidate_fpx_configs: Optional[List[FPXConfig]],
    ):
        out_features, in_features = weight.shape
        inp_shape = inp.shape
        assert inp_shape[-1] == in_features, "GEMM not possible"
        inp = inp.view((-1, in_features))

        # Cast for native AMP
        inp = cast_if_needed(inp, activation_dtype)
        weight = cast_if_needed(weight, activation_dtype)

        if fpx:
            # fpx both input and weights
            inp = cast_to_fpx_repre_dynamic_scale(
                inp, fpx_configs[0][0].fpx_format, fpx_configs[0][0].rowwise_quant
            )
            weight = cast_to_fpx_repre_dynamic_scale(
                weight, fpx_configs[0][1].fpx_format, fpx_configs[0][1].rowwise_quant
            )
            if use_bias:
                bias = cast_to_fpx_repre_dynamic_scale(
                    bias, fpx_configs[0][2].fpx_format, fpx_configs[0][2].rowwise_quant
                )

        if estimate_quant_error:
            loss_error_meta[name] = {}
            loss_error_meta[name]["M"] = inp.shape[0]
            loss_error_meta[name]["N"] = out_features
            loss_error_meta[name]["K"] = in_features
            loss_error_meta[name]["x_fpx_configs"] = candidate_fpx_configs[0][0]
            loss_error_meta[name]["w_fpx_configs"] = candidate_fpx_configs[0][1]
            if use_bias:
                loss_error_meta[name]["b_fpx_configs"] = candidate_fpx_configs[0][2]

            # [0] for input, [1] for weight, [3] for bias
            fwd_quant_error = [0, 0, 0]
            fwd_quant_error[0] = get_quant_error(
                inp,
                candidate_fpx_configs[0][0],
            )
            fwd_quant_error[1] = get_quant_error(
                weight,
                candidate_fpx_configs[0][1],
            )
            if use_bias:
                fwd_quant_error[2] = get_quant_error(
                    bias,
                    candidate_fpx_configs[0][2],
                )

        # perform linear operation
        output = torch.nn.functional.linear(inp, weight, bias)
        output = output.view(-1, *inp_shape[1:-1], out_features)

        # store for backward
        ctx.save_for_backward(inp, weight)
        ctx.inp_shape = inp_shape
        ctx.activation_dtype = activation_dtype
        ctx.use_bias = use_bias
        ctx.fpx = fpx
        ctx.fpx_configs = fpx_configs
        ctx.name = name
        ctx.estimate_quant_error = estimate_quant_error
        ctx.loss_error_meta = loss_error_meta
        ctx.candidate_fpx_configs = candidate_fpx_configs
        ctx.fwd_quant_error = fwd_quant_error if estimate_quant_error else None

        return output

    @staticmethod
    def backward(
        ctx, *grad_outputs: Tuple[torch.Tensor, ...]
    ) -> Tuple[Union[torch.Tensor, None], ...]:
        inp, weight = ctx.saved_tensors

        # TODO: fpx grad_output
        grad_output = grad_outputs[0]
        grad_output_shape = grad_output.shape
        grad_output = grad_output.view((-1, grad_output_shape[-1]))

        # Compute gradients
        xgrad = wgrad = bgrad = None
        xgrad = grad_output.matmul(weight)
        wgrad = grad_output.transpose(0, 1).matmul(inp)
        if ctx.use_bias:
            bgrad = grad_output.sum(0)

        if ctx.estimate_quant_error:
            # rowwise estimation for xgrad and wgrad
            xgrad_norm = frob_norm(xgrad, dim=-1)
            xgrad_numel = xgrad.shape[-1]
            wgrad_norm = frob_norm(wgrad, dim=-1)
            wgrad_numel = wgrad.shape[-1]
            err_x = get_estimate_error(ctx.fwd_quant_error[0], xgrad_norm, xgrad_numel)
            err_w = get_estimate_error(ctx.fwd_quant_error[1], wgrad_norm, wgrad_numel)
            err_b = 0.0
            if ctx.use_bias:
                bgrad_norm = frob_norm(bgrad)
                bgrad_numel = bgrad.numel()
                err_b = get_estimate_error(
                    ctx.fwd_quant_error[2], bgrad_norm, bgrad_numel
                )
            ctx.loss_error_meta[ctx.name]["fwd_loss_err_x"] = err_x
            ctx.loss_error_meta[ctx.name]["fwd_loss_err_x"] = err_w
            ctx.loss_error_meta[ctx.name]["fwd_loss_err_x"] = err_b

            clear_tensor_data(
                *ctx.fwd_quant_error,
            )

        return (
            xgrad.view(ctx.inp_shape),
            wgrad,
            bgrad,
            None,  # use_bias
            None,  # activation_dtype
            None,  # name
            None,  # fpx
            None,  # fpx_configs
            None,  # estimate_quant_error
            None,  # loss_error_meta
            None,  # candidate_fpx_configs
        )


class FPXLinear(torch.nn.Linear, FPXBaseModule):
    """
    Fake quantization linear module
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device: Union[torch.device, str] = "cuda",
        dtype=None,
        name: str = None,
        fpx: bool = False,
        fpx_configs: Optional[List[FPXConfig]] = None,
        estimate_quant_error: bool = False,
        loss_error_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            in_features,
            out_features,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        self.name = name
        self.fpx = fpx
        self.fpx_configs = fpx_configs
        self.estimate_quant_error = estimate_quant_error
        self.loss_error_meta = loss_error_meta
        self.candidate_fpx_configs = None
        if self.estimate_quant_error:
            self.candidate_fpx_configs = prepare_fpx_configs(True)

    def forward(
        self,
        inp: torch.Tensor,
    ):
        with self.prepare_forward(inp):
            return _FPXLinear.apply(
                inp,
                self.weight,
                self.bias,
                self.bias is not None,
                self.activation_dtype,
                self.name,
                self.fpx,
                self.fpx_configs,
                self.estimate_quant_error,
                self.loss_error_meta,
                self.candidate_fpx_configs,
            )
