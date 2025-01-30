import math
import os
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
    deoutlier,
)
from quant_framework.module.base import FPXBaseModule

save_grad_dir = os.environ.get(
    "SAVE_GRAD_DIR", "/data3/panyj/llm_output/stats/gradient"
)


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
        fpx_configs: List[FPXConfig],
        estimate_quant_error: bool,
        loss_error_meta: Dict[str, Any],
        candidate_fpx_configs: Optional[List[FPXConfig]],
        save_grad: bool,
        add_noise: int,
        add_noise_fwd_layer_name: str,
        add_noise_bwd_layer_name: str,
    ):
        out_features, in_features = weight.shape
        inp_shape = inp.shape
        assert inp_shape[-1] == in_features, "GEMM not possible"
        inp = inp.view((-1, in_features))

        # Cast for native AMP
        inp = cast_if_needed(inp, activation_dtype)
        weight = cast_if_needed(weight, activation_dtype)
        if use_bias:
            bias = cast_if_needed(bias, activation_dtype)

        if fpx:
            # fpx both input and weights
            fpx_inp = cast_to_fpx_repre_dynamic_scale(
                inp,
                fpx_configs[0].fpx_format,
                fpx_configs[0].quant_granularity,
            )
            fpx_weight = cast_to_fpx_repre_dynamic_scale(
                weight,
                fpx_configs[1].fpx_format,
                fpx_configs[1].quant_granularity,
            )
            inp.data.copy_(fpx_inp.data)
            weight.data.copy_(fpx_weight.data)

        # perform linear operation
        output = torch.nn.functional.linear(inp, weight, bias)
        output = output.view(-1, *inp_shape[1:-1], out_features)

        if estimate_quant_error:
            loss_error_meta[name] = {}
            loss_error_meta[name]["M"] = inp.shape[0]
            loss_error_meta[name]["N"] = out_features
            loss_error_meta[name]["K"] = in_features
            loss_error_meta[name]["fpx_configs"] = candidate_fpx_configs

            # [0] for input, [1] for weight
            fwd_quant_error = [0, 0]
            fwd_relative_quant_error = [0, 0]
            fwd_quant_error[0], fwd_relative_quant_error[0] = get_quant_error(
                inp,
                candidate_fpx_configs[0],
                # use_deoutlier=True,
                return_relative_error=True,
            )
            fwd_quant_error[1], fwd_relative_quant_error[1] = get_quant_error(
                weight,
                candidate_fpx_configs[1],
                # use_deoutlier=True,
                return_relative_error=True,
            )

            # frob_norm of input and weight
            loss_error_meta[name]["frob_norm"] = [
                frob_norm(inp, dim=-1),
                frob_norm(weight),
                frob_norm(output),
            ]
            # fwd_quant_error of input and weight
            loss_error_meta[name]["fwd_quant_error"] = [
                frob_norm(fwd_quant_error[0], dim=-1),
                frob_norm(fwd_quant_error[1], dim=-1),
            ]
            # fwd_relative_quant_error of input and weight
            loss_error_meta[name]["relative_quant_error"] = [
                fwd_relative_quant_error[0],
                fwd_relative_quant_error[1],
            ]

        if add_noise > 0 and name == add_noise_fwd_layer_name:
            # add noise to output to see the impact to loss, and the impact to grad_output of the last layer
            generator = torch.Generator(device=output.device)
            generator.manual_seed(add_noise)
            noise = torch.normal(
                1,
                0.05,
                generator=generator,
                size=output.shape,
                device=output.device,
            )
            output.data.copy_(output * noise)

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
        ctx.save_grad = save_grad
        ctx.add_noise = add_noise
        ctx.add_noise_fwd_layer_name = add_noise_fwd_layer_name
        ctx.add_noise_bwd_layer_name = add_noise_bwd_layer_name

        return output

    @staticmethod
    def backward(
        ctx, *grad_outputs: Tuple[torch.Tensor, ...]
    ) -> Tuple[Union[torch.Tensor, None], ...]:
        inp, weight = ctx.saved_tensors

        grad_output = grad_outputs[0]
        grad_output_shape = grad_output.shape
        grad_output = grad_output.view((-1, grad_output_shape[-1]))
        if ctx.fpx and len(ctx.fpx_configs) > 2:
            fpx_grad_output = cast_to_fpx_repre_dynamic_scale(
                grad_output,
                ctx.fpx_configs[2].fpx_format,
                ctx.fpx_configs[2].quant_granularity,
                ctx.fpx_configs[2].bits < 8,  # gradient fp4 needs schochastic rouding
            )
            grad_output.data.copy_(fpx_grad_output.data)

        if ctx.estimate_quant_error:
            bwd_quant_error, relative_bwd_quant_error = get_quant_error(
                grad_output,
                ctx.candidate_fpx_configs[2],
                use_deoutlier=True,
                sr_rounding=True,
                return_relative_error=True,
            )
            bwd_quant_error_colwise = get_quant_error(
                grad_output,
                ctx.candidate_fpx_configs[2],
                dim=0,
                use_deoutlier=True,
                sr_rounding=True,
            )

        if ctx.add_noise > 0 and ctx.name == ctx.add_noise_bwd_layer_name:
            generator = torch.Generator(device=grad_output.device)
            generator.manual_seed(ctx.add_noise)
            # add noise to the ygrad of add_noise_layer_name
            noise = torch.normal(
                1,
                0.05,
                generator=generator,
                size=grad_output.shape,
                device=grad_output.device,
            )
            grad_output.data.copy_(grad_output * noise)

        # Compute gradients
        xgrad = wgrad = bgrad = None
        xgrad = grad_output.matmul(weight)
        wgrad = grad_output.transpose(0, 1).matmul(inp)
        if ctx.use_bias:
            bgrad = grad_output.sum(0)

        if ctx.save_grad:
            rank = (
                torch.distributed.get_rank()
                if torch.distributed.is_initialized()
                else 0
            )
            os.makedirs(f"{save_grad_dir}/{ctx.add_noise}", exist_ok=True)
            if not (
                ctx.add_noise_fwd_layer_name is not None
                and ctx.name != ctx.add_noise_fwd_layer_name
            ):  # only save the last layer when adding noise to fwd layer
                xgrad_file_path = (
                    f"{save_grad_dir}/{ctx.add_noise}/{ctx.name}.xgrad.r_{rank}.pt"
                )
                torch.save(xgrad, xgrad_file_path)
                wgrad_file_path = (
                    f"{save_grad_dir}/{ctx.add_noise}/{ctx.name}.wgrad.r_{rank}.pt"
                )
                torch.save(wgrad, wgrad_file_path)
                grad_output_file_path = (
                    f"{save_grad_dir}/{ctx.add_noise}/{ctx.name}.ygrad.r_{rank}.pt"
                )
                torch.save(grad_output, grad_output_file_path)
                print(f"### Save {ctx.name} xgrad, wgrad and ygrad")

            # if (
            #     ctx.name == ctx.add_noise_bwd_layer_name
            #     or ctx.name == ctx.add_noise_fwd_layer_name
            # ):
            #     w_file_path = (
            #         f"{save_grad_dir}/{ctx.add_noise}/{ctx.name}.w.r_{rank}.pt"
            #     )
            #     torch.save(weight, w_file_path)
            #     x_file_path = (
            #         f"{save_grad_dir}/{ctx.add_noise}/{ctx.name}.x.r_{rank}.pt"
            #     )
            #     torch.save(inp, x_file_path)
            #     print(f"### Save {ctx.name} input and weight")

        if ctx.estimate_quant_error:
            # rowwise estimation for xgrad and wgrad
            # xgrad_deoutlier = deoutlier(xgrad)
            # wgrad_deoutlier = deoutlier(wgrad)
            grad_output_deoutlier = deoutlier(grad_output)
            xgrad_norm = frob_norm(xgrad, dim=-1)
            xgrad_numel = xgrad.shape[-1]
            wgrad_norm = frob_norm(wgrad, dim=-1)
            wgrad_numel = wgrad.shape[-1]
            loss_err_x = get_estimate_error(
                ctx.fwd_quant_error[0], xgrad_norm, xgrad_numel
            )
            loss_err_w = get_estimate_error(
                ctx.fwd_quant_error[1], wgrad_norm, wgrad_numel
            )
            ctx.loss_error_meta[ctx.name]["fwd_loss_err"] = [loss_err_x, loss_err_w]
            ctx.loss_error_meta[ctx.name]["bwd_quant_err"] = frob_norm(
                bwd_quant_error, dim=-1
            )
            ctx.loss_error_meta[ctx.name]["relative_quant_error"].append(
                relative_bwd_quant_error
            )
            ctx.loss_error_meta[ctx.name]["frob_norm"].extend(
                [
                    frob_norm(grad_output_deoutlier),
                    frob_norm(xgrad_norm),
                    frob_norm(wgrad_norm),
                ]
            )
            # reduction dimension better estimation for xgrad error
            frob_norm_grad_output_colwise = frob_norm(grad_output_deoutlier, dim=0)
            frob_norm_grad_output_rowwise = frob_norm(grad_output_deoutlier, dim=1)
            xgrad_err_due_to_w = get_estimate_error(
                frob_norm_grad_output_colwise,
                ctx.fwd_quant_error[1],  # frob_norm(w_err, dim=1)
                1,
            )
            xgrad_err_due_to_ygrad = get_estimate_error(
                bwd_quant_error_colwise,
                frob_norm(weight, dim=1),
                1,
            )
            ctx.loss_error_meta[ctx.name]["xgrad_err"] = [
                xgrad_err_due_to_w,
                xgrad_err_due_to_ygrad,
            ]
            # reduction dimension better estimation for wgrad error
            wgrad_err_due_to_x = get_estimate_error(
                frob_norm_grad_output_rowwise,
                ctx.fwd_quant_error[0],  # frob_norm(x_err, dim=1)
                1,
            )
            inp_deoutlier = deoutlier(inp)
            wgrad_err_due_to_ygrad = get_estimate_error(
                bwd_quant_error,
                frob_norm(inp_deoutlier, dim=1),
                1,
            )
            ctx.loss_error_meta[ctx.name]["wgrad_err"] = [
                wgrad_err_due_to_x,
                wgrad_err_due_to_ygrad,
            ]

            clear_tensor_data(
                *ctx.fwd_quant_error,
                bwd_quant_error,
                bwd_quant_error_colwise,
                frob_norm_grad_output_colwise,
                frob_norm_grad_output_rowwise,
                # xgrad_deoutlier,
                # wgrad_deoutlier,
                inp_deoutlier,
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
            None,  # save_grad
            None,  # add_noise
            None,  # add_noise_fwd_layer_name
            None,  # add_noise_bwd_layer_name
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
        save_grad: bool = False,
        add_noise: int = 0,
        add_noise_fwd_layer_name: str = None,
        add_noise_bwd_layer_name: str = None,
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
            self.candidate_fpx_configs = prepare_fpx_configs()
        # whether to save the gradient of xgrad and wgrad
        self.save_grad = save_grad
        # whether to add noise to the ygrad of add_noise_fwd_layer_name or add_noise_bwd_layer_name
        self.add_noise = add_noise
        # only add noise to layer with add_noise_fwd/bwd_layer_name (usually the last layer)
        self.add_noise_fwd_layer_name = add_noise_fwd_layer_name
        self.add_noise_bwd_layer_name = add_noise_bwd_layer_name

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
                self.save_grad,
                self.add_noise,
                self.add_noise_fwd_layer_name,
                self.add_noise_bwd_layer_name,
            )
