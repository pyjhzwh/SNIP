import torch
from torch import Tensor
from torch.optim import AdamW
from torch.optim.optimizer import ParamsT, _use_grad_for_differentiable
from torch.optim.adamw import adamw
from deepspeed import comm as dist
import math
from quant_framework.fpx.estimate_error_utils import frob_norm, deoutlier

from typing import cast, List, Optional, Tuple, Union, Dict, Any

import torch
import torch.distributed as dist

def gather_1d_tensors(local_tensors: list):
    """
    Gathers a list of 1D tensors from all ranks into a global tensor ordered by rank.
    
    Args:
        local_tensors (list): List of 1D tensors on the current rank.
        group: Process group (default: None).
    
    Returns:
        torch.Tensor: Global tensor containing all tensors from all ranks, ordered by rank.
    """
    # Flatten the local tensors into a single 1D tensor
    flattened = torch.cat(local_tensors)
    device = flattened.device
    
    # Get local size and gather all sizes across ranks
    local_origin_size = torch.tensor([t.numel() for t in local_tensors], dtype=torch.int, device=device)
    local_num_tensors = torch.tensor(len(local_tensors), dtype=torch.int, device=device)
    local_size = torch.tensor(flattened.numel(), dtype=torch.int, device=device)
    world_size = dist.get_world_size()
    all_sizes = [torch.empty_like(local_size) for _ in range(world_size)]
    all_num_tensors = [torch.empty_like(local_num_tensors) for _ in range(world_size)]
    dist.all_gather(all_sizes, local_size)
    dist.all_gather(all_num_tensors, local_num_tensors)
    all_sizes = [s.item() for s in all_sizes]
    all_num_tensors = [s.item() for s in all_num_tensors]
    
    # Determine maximum size for padding
    max_size = max(all_sizes)
    max_num_tensors = max(all_num_tensors)
    
    # Pad the local tensor to match the maximum size
    padded = torch.zeros(max_size, dtype=flattened.dtype, device=device)
    padded[:flattened.numel()] = flattened
    
    padded_origin_size = torch.zeros(max_num_tensors, dtype=local_origin_size.dtype, device=device)
    padded_origin_size[:local_origin_size.numel()] = local_origin_size
    
    # Gather all padded tensors
    gathered_padded = [torch.zeros_like(padded) for _ in range(world_size)]
    dist.all_gather(gathered_padded, padded)
    gathered_padded_origin_size = [torch.zeros_like(padded_origin_size) for _ in range(world_size)]
    dist.all_gather(gathered_padded_origin_size, padded_origin_size)
    
    # Remove padding and concatenate
    global_tensor_lst = [
        t[:size] for t, size in zip(gathered_padded, all_sizes)
    ]
    global_origin_size_lst = [
        t[:size] for t, size in zip(gathered_padded_origin_size, all_num_tensors)
    ]
    reshaped_global_lst = []
    for i in range(world_size):
        reshaped_global_lst.append([])
        cur_idx = 0
        for tensor_size in global_origin_size_lst[i]:
            next_idx = cur_idx + tensor_size
            reshaped_global_lst[i].append(global_tensor_lst[i][cur_idx:next_idx])
            cur_idx = next_idx
    
    # # return global_tensor_lst
    # world_size = dist.get_world_size()
    # global_list = [None] * world_size
    # dist.all_gather_object(global_list, local_tensors)
    
    return reshaped_global_lst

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
        param_numel = [
            [p.numel() for p in self.param_groups[i]["params"]]
            for i in range(len(self.param_groups))
        ]
        self.param_shape = [
            [p.shape for p in self.param_groups[i]["params"]]
            for i in range(len(self.param_groups))
        ]
        self.group_num = len(param_numel)
        self.cur_group_idx = 0
        # Compute cumulative sum
        from itertools import accumulate

        self.param_numel_presum = [list(accumulate(group)) for group in param_numel]
        self.should_merge_stats_next = []
        world_size = torch.distributed.get_world_size()
        total_param_numel = [sum(group) for group in param_numel]
        per_rank_param_numel = [total // world_size for total in total_param_numel]
        map_rank_flatten_to_orig = []  # tuple of begin and end idx
        map_rank_to_orig_idx = []
        for group_i, group in enumerate(param_numel):
            cumsum = 0
            cur_group_flatten_to_orig = []
            cur_map_rank_to_orig_idx = []
            for j in range(world_size):
                cur_group_flatten_to_orig.append([])
                cur_map_rank_to_orig_idx.append([])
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
                    cur_map_rank_to_orig_idx[cur_rank_id].append(orig_idx)
                else:
                    if cumsum < per_rank_param_numel[group_i] * (cur_rank_id + 1):
                        cur_group_flatten_to_orig[cur_rank_id].append(
                            (cumsum, per_rank_param_numel[group_i] * (cur_rank_id + 1))
                        )
                        cur_map_rank_to_orig_idx[cur_rank_id].append(orig_idx)
                        self.should_merge_stats_next[group_i][cur_rank_id] = True
                    cur_rank_id += 1
                    cur_group_flatten_to_orig[cur_rank_id].append(
                        (
                            per_rank_param_numel[group_i] * (cur_rank_id),
                            cumsum + orig_param_numel,
                        )
                    )
                    cur_map_rank_to_orig_idx[cur_rank_id].append(orig_idx)
                cumsum += orig_param_numel
            map_rank_flatten_to_orig.append(cur_group_flatten_to_orig)
            map_rank_to_orig_idx.append(cur_map_rank_to_orig_idx)
        self.map_rank_flatten_to_orig = map_rank_flatten_to_orig
        self.map_rank_to_orig_idx = map_rank_to_orig_idx
        # print("self.should_merge_stats_next", self.should_merge_stats_next)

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
                    for idx, (global_start, global_end) in enumerate(
                        self.map_rank_flatten_to_orig[self.cur_group_idx][
                            dist.get_rank()
                        ]
                    ):
                        # Convert global indices to local indices
                        flatten_idx_begin_local = global_start - flatten_idx_begin
                        flatten_idx_end_local = global_end - flatten_idx_begin
                        # cur shape
                        orig_shape = self.param_shape[self.cur_group_idx][
                            self.map_rank_to_orig_idx[self.cur_group_idx][
                                dist.get_rank()
                            ][idx]
                        ]
                        row = (global_end - global_start) // orig_shape[-1]
                        tail_col = (global_end - global_start) % orig_shape[-1]
                        remove_tail_flatten_idx_end_local = flatten_idx_begin_local + row * orig_shape[-1]
                        exp_avg = exp_avgs[0][
                            flatten_idx_begin_local:remove_tail_flatten_idx_end_local
                        ].reshape(-1, orig_shape[-1])
                        exp_avg_sq = exp_avg_sqs[0][
                            flatten_idx_begin_local:remove_tail_flatten_idx_end_local
                        ].reshape(-1, orig_shape[-1])
                        grad = grads[0][
                            flatten_idx_begin_local:remove_tail_flatten_idx_end_local
                        ].reshape(-1, orig_shape[-1])
                        if tail_col > 0:
                            exp_avg_tail = exp_avgs[0][
                                remove_tail_flatten_idx_end_local:flatten_idx_end_local
                            ]
                            exp_avg_sq_tail = exp_avg_sqs[0][
                                remove_tail_flatten_idx_end_local:flatten_idx_end_local
                            ]
                            grad_tail = grads[0][
                                remove_tail_flatten_idx_end_local:flatten_idx_end_local
                            ]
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
                        
                        if tail_col > 0:
                            dwdgrad_tail = (1 - beta1) / (exp_avg_sq_tail.sqrt() + group["eps"]) - (
                                1 - beta2
                            ) * exp_avg_tail * grad_tail / (
                                (exp_avg_sq_tail.sqrt() + group["eps"]).pow(3)
                            )
                            assert not torch.isnan(
                                dwdgrad_tail
                            ).any(), "dwdgrad contains NaN values!"
                            # # get rid of outliers ..., like the largest 3 of the values
                            # get stats
                            mean = dwdgrad_tail.mean()
                            std = dwdgrad_tail.std()
                            kurtosis = (dwdgrad_tail - mean).pow(4).mean() / std.pow(4)
                            skewness = (dwdgrad_tail - mean).pow(3).mean() / std.pow(3)
                            # print(
                            #     f"mean: {mean:.1e}, std: {std:.1e}, kurtosis: {kurtosis:.2f}, skewness: {skewness:.2f}"
                            # )
                            # adjust for skewness
                            if skewness > 0:
                                dwdgrad_tail = dwdgrad_tail / (1.0 + skewness.pow(1 / 3))
                            # err_frac = (
                            #     frob_norm(dwdgrad, dim=-1).pow(2) - dwdgrad_max.pow(2)
                            # ).sqrt()
                            dwdgrad_deoutlier_tail = deoutlier(dwdgrad_tail)
                            err_frac_tail = frob_norm(dwdgrad_deoutlier_tail)
                            err_frac_tail = err_frac_tail / math.sqrt(tail_col)
                            bias_correction1 = 1 - beta1**step
                            bias_correction2 = 1 - beta2**step
                            err_frac_tail = (
                                err_frac_tail
                                * group["lr"]
                                * math.sqrt(bias_correction2)
                                / bias_correction1
                            )
                            assert not torch.isnan(
                                err_frac_tail
                            ).any(), "err_frac contains NaN values!"
                            err_frac = torch.cat([err_frac, err_frac_tail.view(1)])
                        
                        total_err_frac.append(err_frac)
                        # print(
                        #     f"rank: {dist.get_rank()}, idx: {idx}, err_frac: {err_frac}"
                        # )
                    gathered_tensors = gather_1d_tensors(total_err_frac)
                    world_size = torch.distributed.get_world_size()
                    for rank_i in range(world_size-1):
                        # merge stats wit the rank_i+1
                        if self.should_merge_stats_next[self.cur_group_idx][rank_i]:
                            full_tensor_shape = self.param_shape[self.cur_group_idx][self.map_rank_to_orig_idx[self.cur_group_idx][rank_i][-1]]
                            ndim = len(list(full_tensor_shape))
                            if ndim > 1:
                                full_tensor_numel = full_tensor_shape[-1]
                            else:
                                full_tensor_numel = full_tensor_shape[0]
                            if (
                                gathered_tensors[rank_i][-1].numel() + gathered_tensors[rank_i + 1][0].numel() == full_tensor_numel
                            ):
                                gathered_tensors[rank_i][-1] = torch.cat(
                                    (gathered_tensors[rank_i][-1], gathered_tensors[rank_i + 1][0])
                                )
                            else:
                                gathered_tensors[rank_i][-1][-1] = (
                                    gathered_tensors[rank_i][-1][-1]**2 +
                                    gathered_tensors[rank_i + 1][0][0]**2
                                ).sqrt()
                                gathered_tensors[rank_i][-1] = torch.cat(
                                    (gathered_tensors[rank_i][-1], gathered_tensors[rank_i + 1][0][1:])
                                )
                            # remove the first element of the next rank
                            gathered_tensors[rank_i + 1] = gathered_tensors[rank_i + 1][
                                1:
                            ]
                    # concat the list of list tensors to a list of tensor
                    gathered_tensors = [tensor for sublist in gathered_tensors for tensor in sublist]
                    # print shape of each tensor in the list
                    # if dist.get_rank() == 0:
                    #     for tensor in gathered_tensors:
                    #         print(tensor.shape)
                    
                    self.loss_error_meta["wgrad2weight_err_frac"].append(
                        gathered_tensors
                    )
                    # print(f"rank: {dist.get_rank()}, after merge: {gathered_tensors}")

        self.cur_group_idx += 1
        self.cur_group_idx %= self.group_num

        return loss
