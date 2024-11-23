import torch
from typing import List, Tuple, Union, Optional
from quant_framework.module.utils import cast_if_needed
from quant_framework.fpx.fpx_config import FPXConfig
from quant_framework.fpx.fpx_fake_quantization import cast_to_fpx_repre_dynamic_scale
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
        fpx: bool,
        fpx_configs: List[List[FPXConfig]],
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
                inp, fpx_configs[0].fpx_format, fpx_configs[0].rowwise_quant
            )
            weight = cast_to_fpx_repre_dynamic_scale(
                weight, fpx_configs[1].fpx_format, fpx_configs[1].rowwise_quant
            )
            if use_bias:
                bias = cast_to_fpx_repre_dynamic_scale(
                    bias, fpx_configs[1].fpx_format, fpx_configs[1].rowwise_quant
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
        return (
            xgrad.view(ctx.inp_shape),
            wgrad,
            bgrad,
            None,  # use_bias
            None,  # activation_dtype
            None,  # fpx
            None,  # fpx_configs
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
        fpx: bool = False,
        fpx_configs: Optional[List[FPXConfig]] = None,
    ) -> None:
        super().__init__(
            in_features,
            out_features,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        self.fpx = fpx
        self.fpx_configs = fpx_configs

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
                self.fpx,
                self.fpx_configs,
            )
