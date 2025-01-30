import torch
from torch import Tensor
from torch.optim import AdamW
from torch.optim.optimizer import ParamsT, _use_grad_for_differentiable
from torch.optim.adamw import adamw
from deepspeed import comm as dist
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
        self.param_numel = [
            [p.numel() for p in self.param_groups[i]["params"]]
            for i in range(len(self.param_groups))
        ]
        self.group_num = len(self.param_numel)
        self.cur_group_idx = 0
        # Compute cumulative sum
        from itertools import accumulate

        self.param_numel_presum = [
            list(accumulate(group)) for group in self.param_numel
        ]
        self.should_merge_stats_next = []
        world_size = torch.distributed.get_world_size()
        total_param_numel = [sum(group) for group in self.param_numel]
        per_rank_param_numel = [total // world_size for total in total_param_numel]
        map_rank_flatten_to_orig = []  # tuple of begin and end idx
        for group_i, group in enumerate(self.param_numel):
            cumsum = 0
            cur_group_flatten_to_orig = []
            for j in range(world_size):
                cur_group_flatten_to_orig.append([])
            self.should_merge_stats_next.append([False] * world_size)
            cur_group_flatten_idx = 0
            cur_rank_id = 0
            for orig_idx, orig_param_numel in enumerate(group):
                if cumsum + orig_param_numel <= per_rank_param_numel[group_i] * (
                    cur_rank_id + 1
                ):
                    cur_group_flatten_to_orig[cur_rank_id].append(
                        (cumsum, cumsum + orig_param_numel)
                    )
                else:
                    if cumsum < per_rank_param_numel[group_i] * (cur_rank_id + 1):
                        cur_group_flatten_to_orig[cur_rank_id].append(
                            (cumsum, per_rank_param_numel[group_i] * (cur_rank_id + 1))
                        )
                        self.should_merge_stats_next[group_i][cur_rank_id] = True
                    cur_rank_id += 1
                    cur_group_flatten_to_orig[cur_rank_id].append(
                        (
                            per_rank_param_numel[group_i] * (cur_rank_id),
                            cumsum + orig_param_numel,
                        )
                    )
                cumsum += orig_param_numel
            map_rank_flatten_to_orig.append(cur_group_flatten_to_orig)
        self.map_rank_flatten_to_orig = map_rank_flatten_to_orig

        if self.collect_stats:
            self.loss_error_meta["wgrad2weight_err_frac"] = []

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
                total_err_frac = []
                if not (self.shard_optimizer and torch.distributed.is_initialized()):
                    # get ||\frac{(1-beta1)v_t - (1-beta2)m_t g_t}{v_t^1.5}||
                    # here m_t = exp_avg, v_t = exp_avg_sq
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
                        self.loss_error_meta["wgrad2weight_err_frac"].append(
                            total_err_frac
                        )
                else:
                    assert (
                        len(exp_avgs) == 1
                    ), "Deepspeed zero should have flattened params"
                    flatten_len = exp_avgs[0].numel()
                    flatten_idx_begin = flatten_len * dist.get_rank()
                    for global_start, global_end in self.map_rank_flatten_to_orig[
                        self.cur_group_idx
                    ][dist.get_rank()]:
                        # Convert global indices to local indices
                        flatten_idx_begin_local = global_start - flatten_idx_begin
                        flatten_idx_end_local = global_end - flatten_idx_begin

                        exp_avg = exp_avgs[0][
                            flatten_idx_begin_local:flatten_idx_end_local
                        ]
                        exp_avg_sq = exp_avg_sqs[0][
                            flatten_idx_begin_local:flatten_idx_end_local
                        ]
                        grad = grads[0][flatten_idx_begin_local:flatten_idx_end_local]
                        step = state_steps[0]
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
                        # print(
                        #     f"rank: {dist.get_rank()}, idx: {idx}, err_frac: {err_frac}"
                        # )
                    total_err_frac = torch.tensor(
                        total_err_frac, device=exp_avgs[0].device
                    )
                    world_size = torch.distributed.get_world_size()
                    # Step 1: Get the size of each tensor
                    local_size = torch.tensor(
                        [total_err_frac.numel()],
                        device=total_err_frac.device,
                        dtype=torch.int,
                    )
                    all_sizes = [
                        torch.zeros(1, device=total_err_frac.device, dtype=torch.int)
                        for _ in range(world_size)
                    ]
                    dist.all_gather(all_sizes, local_size)
                    all_sizes = torch.cat(all_sizes).cpu().tolist()
                    max_size = max(all_sizes)
                    padded_tensor = torch.zeros(
                        max_size,
                        dtype=total_err_frac.dtype,
                        device=total_err_frac.device,
                    )
                    padded_tensor[:local_size] = total_err_frac
                    # gather stats across all ranks
                    gathered_tensors = [
                        torch.zeros_like(padded_tensor) for _ in range(world_size)
                    ]
                    torch.distributed.all_gather(gathered_tensors, padded_tensor)
                    # Step 4: Remove padding and concatenate
                    gathered_tensors = [
                        g[:s] for g, s in zip(gathered_tensors, all_sizes)
                    ]
                    for rank_i in range(world_size):
                        # merge stats wit the rank_i+1
                        if self.should_merge_stats_next[self.cur_group_idx][rank_i]:
                            gathered_tensors[rank_i][-1] = (
                                gathered_tensors[rank_i][-1] ** 2
                                + gathered_tensors[rank_i + 1][0] ** 2
                            ).sqrt()
                            # remove the first element of the next rank
                            gathered_tensors[rank_i + 1] = gathered_tensors[rank_i + 1][
                                1:
                            ]
                    flat_list = [
                        item for sublist in gathered_tensors for item in sublist
                    ]
                    global_err_frac = torch.tensor(flat_list)
                    self.loss_error_meta["wgrad2weight_err_frac"].append(
                        global_err_frac
                    )

        self.cur_group_idx += 1
        self.cur_group_idx %= self.group_num

        return loss
