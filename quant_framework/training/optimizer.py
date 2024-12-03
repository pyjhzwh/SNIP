import torch
from torch import Tensor
from torch.optim import AdamW
from torch.optim.optimizer import ParamsT, _use_grad_for_differentiable
from torch.optim.adamw import adamw
import math
from quant_framework.fpx.estimate_error_utils import frob_norm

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
        for group in self.param_groups:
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
                    err_frac = frob_norm(
                        (
                            (1 - beta1) * (1 + group["eps"]) * exp_avg_sq
                            - (1 - beta2) * exp_avg * grad
                        )
                        / (
                            (exp_avg_sq.sqrt() + group["eps"]).pow(2)
                            * exp_avg_sq.sqrt()
                        )
                    )
                    err_frac = err_frac / math.sqrt(exp_avg.numel())
                    bias_correction1 = 1 - beta1**step
                    bias_correction2 = 1 - beta2**step
                    err_frac = (
                        err_frac
                        * group["lr"]
                        * math.sqrt(bias_correction2)
                        / bias_correction1
                    )
                    total_err_frac.append(err_frac)
                total_err_frac = torch.stack(total_err_frac, dim=0)
                self.loss_error_meta["wgrad2weight_err_frac"].append(total_err_frac)

        return loss
