import torch
from torch import Tensor
from torch.optim import AdamW
from torch.optim.optimizer import ParamsT, _use_grad_for_differentiable
from torch.optim.adamw import adamw
import math
from quant_framework.fpx.estimate_error_utils import frob_norm, deoutlier

from typing import cast, List, Optional, Tuple, Union, Dict, Any


# We want to collect additional stats for AdamW optimizer
class AdamWCollectStats(AdamW):
    def __init__(
        self,
        params: ParamsT,
        lr: Union[float, Tensor] = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        amsgrad: bool = False,
        *,
        maximize: bool = False,
        foreach: Optional[bool] = None,
        capturable: bool = False,
        differentiable: bool = False,
        fused: Optional[bool] = None,
        collect_stats: bool = False,
        loss_error_meta: Optional[Dict[str, Any]] = None,
        shard_optimizer: bool = False,
    ):
        # Initialize the parent class (AdamW)
        super().__init__(
            params=params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
            maximize=maximize,
            foreach=foreach,
            capturable=capturable,
            differentiable=differentiable,
            fused=fused,
        )
        self.collect_stats = collect_stats
        self.loss_error_meta = loss_error_meta
        self.shard_optimizer = shard_optimizer

    @_use_grad_for_differentiable
    def step(self, closure=None):
        """Perform a single optimization step.

        Args:
            closure (Callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        self._cuda_graph_capture_health_check()

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if self.collect_stats:
            self.loss_error_meta["wgrad2weight_err_frac"] = []
        for group_i, group in enumerate(self.param_groups):
            params_with_grad: List[Tensor] = []
            grads: List[Tensor] = []
            exp_avgs: List[Tensor] = []
            exp_avg_sqs: List[Tensor] = []
            max_exp_avg_sqs: List[Tensor] = []
            state_steps: List[Tensor] = []
            amsgrad: bool = group["amsgrad"]
            beta1, beta2 = cast(Tuple[float, float], group["betas"])

            has_complex = self._init_group(
                group,
                params_with_grad,
                grads,
                amsgrad,
                exp_avgs,
                exp_avg_sqs,
                max_exp_avg_sqs,
                state_steps,
            )

            adamw(
                params_with_grad,
                grads,
                exp_avgs,
                exp_avg_sqs,
                max_exp_avg_sqs,
                state_steps,
                amsgrad=amsgrad,
                beta1=beta1,
                beta2=beta2,
                lr=group["lr"],
                weight_decay=group["weight_decay"],
                eps=group["eps"],
                maximize=group["maximize"],
                foreach=group["foreach"],
                capturable=group["capturable"],
                differentiable=group["differentiable"],
                fused=group["fused"],
                grad_scale=getattr(self, "grad_scale", None),
                found_inf=getattr(self, "found_inf", None),
                has_complex=has_complex,
            )

            if self.collect_stats:
                # get ||\frac{(1-beta1)v_t - (1-beta2)m_t g_t}{v_t^1.5}||
                # here m_t = exp_avg, v_t = exp_avg_sq
                total_err_frac = []
                for exp_avg, exp_avg_sq, grad, step in zip(
                    exp_avgs, exp_avg_sqs, grads, state_steps
                ):
                    dwdgrad = (1 - beta1) / (exp_avg_sq.sqrt() + group["eps"]) - (
                        1 - beta2
                    ) * exp_avg * grad / (
                        (exp_avg_sq.sqrt() + group["eps"]).pow(3)
                    )  # avoid division by zero
                    assert not torch.isnan(
                        dwdgrad
                    ).any(), "dwdgrad contains NaN values!"
                    # # get rid of outliers ..., like the largest 3 of the values
                    # get stats
                    mean = dwdgrad.mean()
                    std = dwdgrad.std()
                    kurtosis = (dwdgrad - mean).pow(4).mean() / std.pow(4)
                    skewness = (dwdgrad - mean).pow(3).mean() / std.pow(3)
                    # print(
                    #     f"mean: {mean:.1e}, std: {std:.1e}, kurtosis: {kurtosis:.2f}, skewness: {skewness:.2f}"
                    # )
                    # adjust for skewness
                    if skewness > 0:
                        dwdgrad = dwdgrad / (1.0 + skewness.pow(1 / 3))
                    # err_frac = (
                    #     frob_norm(dwdgrad, dim=-1).pow(2) - dwdgrad_max.pow(2)
                    # ).sqrt()
                    dwdgrad_deoutlier = deoutlier(dwdgrad)
                    err_frac = frob_norm(dwdgrad_deoutlier, dim=-1)
                    err_frac = err_frac / math.sqrt(grad.shape[-1])
                    bias_correction1 = 1 - beta1**step
                    bias_correction2 = 1 - beta2**step
                    err_frac = (
                        err_frac
                        * group["lr"]
                        * math.sqrt(bias_correction2)
                        / bias_correction1
                    )
                    assert not torch.isnan(
                        err_frac
                    ).any(), "err_frac contains NaN values!"
                    total_err_frac.append(err_frac)
                # gather stats across all ranks
                if self.shard_optimizer and torch.distributed.is_initialized():
                    # Perform all_gather only for Zero-1
                    world_size = torch.distributed.get_world_size()
                    gathered = [None] * world_size
                    torch.distributed.all_gather_object(gathered, total_err_frac)
                    global_err_frac = [t for rank_list in gathered for t in rank_list]
                else:
                    global_err_frac = total_err_frac
                self.loss_error_meta["wgrad2weight_err_frac"].append(global_err_frac)

        return loss
