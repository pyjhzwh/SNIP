import math
import torch
from typing import List, Optional, Union, Dict, Any
from quant_framework.fpx.fpx_config import FPXConfig, QGran
from quant_framework.fpx.fpx_fake_quantization import cast_to_fpx_repre_dynamic_scale
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
import itertools
import random


def frob_norm(x, **kwargs):
    return x.pow(2).sum(**kwargs).sqrt()


def get_relative_error(x, x_ref, **kwargs):
    x = x.to(torch.float32)
    x_ref = x_ref.to(torch.float32)
    x_relative = (x - x_ref / x_ref).abs()
    # in case x_ref == 0
    x_relative = torch.where(x_ref == 0, 0.0, x_relative)
    return frob_norm(x_relative, **kwargs)


def deoutlier(tensor: torch.Tensor, thr: float = 10.0) -> torch.Tensor:
    """
    De-outlier the input tensor by clipping the values that are larger than thr*std
    """
    mean = tensor.mean()
    std = tensor.std()
    thr_std = thr * std
    tensor = torch.where(
        torch.abs(tensor - mean) > thr_std,
        torch.sign(tensor - mean) * thr_std + mean,
        tensor,
    )
    return tensor


def get_quant_error(
    x: torch.Tensor,
    fpx_configs: List[FPXConfig],
    dim: int = -1,
    use_deoutlier: bool = False,
    sr_rounding: bool = False,
    return_relative_error: bool = False,
) -> torch.Tensor:
    quant_errors = []
    relative_quant_errors = []
    for fpx_config in fpx_configs:
        x_fpx_repre = cast_to_fpx_repre_dynamic_scale(
            x,
            fpx_config.fpx_format,
            fpx_config.quant_granularity,
            fpx_config.bits < 8 and sr_rounding,
        )
        x_diff = x - x_fpx_repre
        if use_deoutlier:
            x_diff = deoutlier(x_diff)
        quant_error = frob_norm(x_diff, dim=dim)
        quant_errors.append(quant_error)
        if return_relative_error:
            relative_quant_error = get_relative_error(x_fpx_repre, x)
            relative_quant_errors.append(relative_quant_error)
        del x_fpx_repre
    # concat all quant errors into a single tensor on dim=0, [len(fpx_configs), x.shape[-1]]
    quant_errors = torch.stack(quant_errors, dim=0)
    if return_relative_error:
        relative_quant_errors = torch.stack(relative_quant_errors, dim=0)
        return quant_errors, relative_quant_errors
    return quant_errors


def get_estimate_error(
    quant_error: torch.Tensor, grad_norm: torch.Tensor, numel: int, dim: int = -1
) -> torch.Tensor:

    # each element in the output tensor represents the estimated loss error
    # when applying the i-th fpx config
    return frob_norm(quant_error * grad_norm, dim=dim) / math.sqrt(numel)


def get_combined_fpx_configs_and_err(
    fpx_configs: List[List[FPXConfig]], errs: List[torch.Tensor]
):
    cartesian_product_list = []
    combined_errs = []
    if len(errs) < len(fpx_configs):
        errs.extend([torch.zeros_like(errs[0])] * (len(fpx_configs) - len(errs)))
    for config_combination, err_combination in zip(
        itertools.product(*fpx_configs), itertools.product(*errs)
    ):
        # make sure all config_combination has the same bits, if not, skip
        if len(set([config.bits for config in config_combination])) != 1:
            continue
        cartesian_product_list.append(config_combination)
        combined_err = torch.stack(err_combination).pow(2).sum().sqrt()
        combined_errs.append(combined_err)
    return cartesian_product_list, torch.stack(combined_errs, dim=0)


def estimate_matmul_efficiency(M: int, N: int, K: int, num_bits=8):
    matmul_flops = 2 * M * N * K
    precision_frac = num_bits / 8  # Note: we use fp8 as the efficiency baseline
    matmul_latency = matmul_flops * precision_frac
    cast_overhead = 0
    # if num_bits < 16:
    #     cast_overhead = (M * K + N * K) * 0.03 * (1 + precision_frac)
    return matmul_latency + cast_overhead


def extract_efficiency_and_loss_from_meta(meta_dict):
    layer_configs = []
    layer_efficiency_saving = []
    layer_loss_err = []
    layer_names = []
    total_baseline_efficiency = 0
    for k, v in meta_dict.items():
        layer_names.append(k)
        # efficiency_saving = [0]  # bf16
        # loss_err = [0]  # bf16
        efficiency_saving = []
        loss_err = []

        baseline_efficiency = estimate_matmul_efficiency(v["M"], v["N"], v["K"], 8)
        total_baseline_efficiency += baseline_efficiency

        fwd_loss_err = v["fwd_loss_err"]
        fpx_configs = v["fpx_configs"]
        for fpx_config, cur_loss_err in zip(fpx_configs, fwd_loss_err):
            bits = fpx_config[0].bits
            # cur_efficiency = estimate_matmul_efficiency(v["M"], v["N"], v["K"], bits)
            # cur_effi_saving = baseline_efficiency - cur_efficiency
            if bits == 8:
                cur_effi_saving = 0
            else:
                cur_effi_saving = baseline_efficiency

            # cur_effi_div_loss = cur_efficiency / cur_effi_saving
            efficiency_saving.append(cur_effi_saving)
            loss_err.append(cur_loss_err.item())

        # config_efficiency_and_loss_lst.append(
        #     [config_names, efficiency_saving, loss_err, effi_div_loss]
        # )
        # layer_configs.append(["bf16", *fpx_configs])
        layer_configs.append(fpx_configs)
        layer_efficiency_saving.append(efficiency_saving)
        layer_loss_err.append(loss_err)

    return (
        layer_names,
        layer_configs,
        layer_efficiency_saving,
        layer_loss_err,
        total_baseline_efficiency,
    )


def knapsack_multi_choice_ILP(v, w, W, n_groups=1, time_limit=None):
    if n_groups == 1:
        return knapsack_multi_choice_ILP_gs_1(v, w, W, time_limit)

    n_items, n_choices = v.shape
    original_n_items = n_items
    remainder = n_items % n_groups
    if remainder != 0:
        # Calculate the number of fake items needed
        pad_size = n_groups - remainder
        # Pad `v` and `w` with zeros for fake items
        v = np.vstack([v, np.zeros((pad_size, n_choices))])
        w = np.vstack([w, np.zeros((pad_size, n_choices))])
        n_items += pad_size
    num_vars = n_items * n_choices
    assert (
        n_items % n_groups == 0
    ), "Padding failed to make n_items divisible by n_groups"
    group_size = n_items // n_groups

    c = -v.flatten()  # maximize v requires a negative cost for milp

    # Create A_eq for the equality constraints: sum_j (x_{i,j}) = 1 for all i
    A_eq = np.zeros((n_items, num_vars))
    for i in range(n_items):
        A_eq[i, i * n_choices : (i + 1) * n_choices] = 1
    b_eq = np.ones(n_items)

    # Create A_ub for the weight constraint: sum_{i,j} (w_{i,j} * x_{i,j}) <= W
    A_ub_weight = np.zeros((1, num_vars))
    A_ub_weight[0, :] = w.flatten()
    b_ub_weight = [np.sum(W)]

    # Partition-specific constraints: sum_{i in partition, j} w[i, j] * x[i, j] <= W_partition
    A_ub_partition = np.zeros((n_groups, num_vars))
    b_ub_partition = W
    for k in range(n_groups):
        start = k * group_size
        end = (k + 1) * group_size
        indices = np.arange(start, end)[:, None] * n_choices + np.arange(n_choices)
        A_ub_partition[k, indices.flatten()] = w[start:end].flatten()
    # Combine all inequality constraints
    A_ub = np.vstack([A_ub_weight, A_ub_partition])
    b_ub = np.concatenate([b_ub_weight, b_ub_partition])

    # Bounds for variables: x[i, j] in {0, 1}
    bounds = Bounds(0, 1)

    # Set integrality: x[i, j] are integers
    integrality = np.ones(num_vars)

    # Solve the MILP
    res = milp(
        c=c,
        integrality=integrality,
        constraints=[
            LinearConstraint(A_eq, b_eq, b_eq),  # Equality constraints
            LinearConstraint(A_ub, -np.inf, b_ub),  # Inequality constraints
        ],
        bounds=bounds,
        options={"time_limit": time_limit},
    )

    if res.success:
        x = res.x[: original_n_items * n_choices].reshape((original_n_items, n_choices))
        weight_optimal = np.dot(A_ub_weight, res.x)[0]
        return x, weight_optimal, -1 * res.fun  # solution and optimal value of target
    else:
        raise RuntimeError("No feasible solution found")


def knapsack_multi_choice_ILP_gs_1(v, w, W, time_limit=None):
    """
    max sum_{i,j}(v_{i,j} x_{i,j})
    s.t. sum_{i,k}(w_{i,j} x_{i,j}) <= W
       sum_j (x_{i,j}) = 1 for all i
    """
    # rank layer i by v/w for max(x_{i,j})
    # for a given i, rank configs by v/w for every x_{i,j}

    n_items, n_choices = v.shape
    c = -v.flatten()  # maximize v requires a negative cost for milp
    w = w.flatten()

    # Create A_eq for the equality constraints: sum_j (x_{i,j}) = 1 for all i
    A_eq = np.zeros((n_items, n_items * n_choices))
    for i in range(n_items):
        A_eq[i, i * n_choices : (i + 1) * n_choices] = 1
    b_eq = np.ones(n_items)

    # Create A_ub for the weight constraint: sum_{i,j} (w_{i,j} * x_{i,j}) <= W
    A_ub = w.reshape(1, -1)
    b_ub = [W]

    # Set bounds for each variable: x_{i,j} are integers between 0 and 1
    bounds = Bounds(0, 1)

    # Solve the MILP
    integrality = np.ones(n_items * n_choices)  # All variables must be integers
    res = milp(
        c=c,
        integrality=integrality,
        constraints=[
            LinearConstraint(A_eq, b_eq, b_eq),  # Equality constraints
            LinearConstraint(A_ub, -np.inf, b_ub),  # Inequality constraint
        ],
        bounds=bounds,
        options={"time_limit": time_limit},
    )

    if res.success:
        weight_optimal = np.dot(A_ub, res.x)[0]
        x = res.x.reshape((n_items, n_choices))
        return x, weight_optimal, -1 * res.fun  # solution and optimal value of target
    else:
        raise RuntimeError("No feasible solution found")


def get_best_fwd_fpx_configs_given_loss_budget(
    loss_error_meta: Dict[str, Any],
    loss_difference_budget: float = 0.01,
):
    """
    find the optimal fpx setting given the constraint on efficiency and max loss error allowed
    """

    (
        layer_names,
        layer_configs,
        layer_efficiency_saving,
        layer_loss_err,
        baseline_efficiency,
    ) = extract_efficiency_and_loss_from_meta(loss_error_meta)

    # baseline (bf16) loss
    max_loss_diff = loss_difference_budget

    time_limit_mlip = 30.0
    layer_efficiency_saving = np.array(layer_efficiency_saving)
    layer_loss_err = np.array(layer_loss_err)
    solution, loss_error_of_sol, best_efficiency_saving = knapsack_multi_choice_ILP(
        layer_efficiency_saving,
        layer_loss_err,
        max_loss_diff,
        time_limit=time_limit_mlip,
    )
    # convert 1-hot to index
    solution_idx = np.argmax(solution, axis=1)
    # best fpx configs per layer
    best_layer_config = {}
    for sol_idx, layer_name, layer_config in zip(
        solution_idx, layer_names, layer_configs
    ):
        best_layer_config[layer_name] = layer_config[sol_idx]

    return (
        best_layer_config,
        loss_error_of_sol,
        best_efficiency_saving / baseline_efficiency,
    )


def get_best_fwd_fpx_configs_given_efficiency_budget(
    loss_error_meta: Dict[str, Any],
    efficiency_budget: float = 0.01,
):
    """
    find the optimal fpx setting that minimize loss_error given the constraint on efficiency
    efficiency_budget: the target efficiency saving, the efficiency saving is defined as the fraction of fp4 gemms over the total gemms (fp8)
    """

    (
        layer_names,
        layer_configs,
        layer_efficiency_saving,
        layer_loss_err,
        baseline_efficiency,
    ) = extract_efficiency_and_loss_from_meta(loss_error_meta)

    target_efficiency = baseline_efficiency * efficiency_budget
    time_limit_mlip = 30.0
    layer_efficiency_saving = np.array(layer_efficiency_saving)
    layer_loss_err = np.array(layer_loss_err)
    # minimize loss error while satisfying target efficiency budget
    solution, efficiency_saving_of_sol, best_loss_error = knapsack_multi_choice_ILP(
        -layer_loss_err,  # minimize loss error needs -, since milp maximizes the target
        -layer_efficiency_saving,  # sum_{i,k}(w_{i,j} x_{i,j}) >= W <=> -sum_{i,k}(w_{i,j} x_{i,j}) <= -W
        -target_efficiency,
        time_limit=time_limit_mlip,
    )
    best_loss_error = -best_loss_error
    efficiency_saving_of_sol = -efficiency_saving_of_sol
    # convert 1-hot to index
    solution_idx = np.argmax(solution, axis=1)
    # best fpx configs per layer
    best_layer_config = {}
    for sol_idx, layer_name, layer_config in zip(
        solution_idx, layer_names, layer_configs
    ):
        best_layer_config[layer_name] = layer_config[sol_idx]

    return (
        best_layer_config,
        best_loss_error,
        efficiency_saving_of_sol / baseline_efficiency,
    )


def init_fwd_layer_configs(
    len_layers: int,
    x_fpx_config: FPXConfig,
    w_fpx_config: FPXConfig,
):

    layer_configs = [(x_fpx_config, w_fpx_config) for _ in range(len_layers)]
    return layer_configs


def init_layer_configs(
    len_layers: int,
    x_fpx_config: FPXConfig,
    w_fpx_config: FPXConfig,
    ygrad_fpx_config: FPXConfig,
):

    layer_configs = [
        (x_fpx_config, w_fpx_config, ygrad_fpx_config) for _ in range(len_layers)
    ]
    return layer_configs


def get_estimate_error_for_configs(
    loss_error_meta: Dict[str, Any],
    fpx_configs: Dict[str, Any],
    baseline_loss: Optional[float] = None,
    bwd_w_err_dict: Optional[Dict[str, Any]] = None,
    len_layers: Optional[int] = None,
):
    total_error = 0
    for k, fpx_config in fpx_configs.items():
        idx = loss_error_meta[k]["fpx_configs"].index(fpx_config)
        if baseline_loss is not None and bwd_w_err_dict is not None:
            cur_error = (
                loss_error_meta[k]["fwd_loss_err"][idx] / baseline_loss
                + bwd_w_err_dict[k][idx] / len_layers
            )
        elif bwd_w_err_dict is not None:
            cur_error = (
                loss_error_meta[k]["fwd_loss_err"][idx]
                + bwd_w_err_dict[k][idx] / len_layers
            )
        else:
            cur_error = loss_error_meta[k]["fwd_loss_err"][idx]
        total_error += cur_error

    return total_error


def get_random_fwd_fpx_configs(
    loss_error_meta: Dict[str, Any],
    target_efficiency_saving=0.0,
    seed=None,
):
    """
    given the target efficiency saving, random assign fp8 and fp4 to every layer
    """
    if seed is not None:
        random.seed(seed)
    (
        layer_names,
        _,
        _,
        _,
        baseline_efficiency,
    ) = extract_efficiency_and_loss_from_meta(loss_error_meta)

    target_efficiency = baseline_efficiency * target_efficiency_saving
    cur_effi_saving = 0
    epsilon = 0.01

    layer_configs = init_fwd_layer_configs(
        len(layer_names),
        x_fpx_config=FPXConfig(8, "fp8_e3m4", QGran.tilewise),
        w_fpx_config=FPXConfig(8, "fp8_e3m4", QGran.blockwise),
    )

    layer_order = list(range(len(layer_names)))
    random.shuffle(layer_order)
    cur_order_id = 0

    while cur_effi_saving <= target_efficiency * (1 - epsilon):
        original_layer_id = layer_order[cur_order_id]
        layer_configs[original_layer_id] = (
            FPXConfig(4, "fp4_e2m1", QGran.tilewise),
            FPXConfig(4, "fp4_e2m1", QGran.blockwise),
        )
        dic = loss_error_meta[layer_names[original_layer_id]]
        cur_effi_saving += estimate_matmul_efficiency(dic["M"], dic["N"], dic["K"])
        cur_order_id += 1

    random_layer_config = {}
    for layer_name, layer_config in zip(layer_names, layer_configs):
        random_layer_config[layer_name] = layer_config

    estimate_loss_error = get_estimate_error_for_configs(
        loss_error_meta, random_layer_config
    )

    return (
        random_layer_config,
        cur_effi_saving / baseline_efficiency,
        estimate_loss_error,
    )


def get_best_fpx_configs_given_efficiency_budget(
    fwd_loss_error_meta: Dict[str, Any],
    bwd_w_err_dict: Dict[str, Any],
    layer_names,
    baseline_loss,
    num_layers,
    efficiency_budget: float = 0.01,
    pp_size: int = 1,  # pipeline parallelism
):
    """
    find the optimal fpx setting that minimize fwd loss_error and bwd_w_err
    """
    (
        _,
        _,
        layer_efficiency_saving,
        layer_loss_err,
        baseline_efficiency,
    ) = extract_efficiency_and_loss_from_meta(fwd_loss_error_meta)
    fpx_configs = bwd_w_err_dict["fpx_configs"]

    assert pp_size >= 1 and pp_size <= num_layers, "Invalid pipeline parallelism size"
    if pp_size > 1:  # in case num_layers is not divisible by pp_size
        org_baseline_efficiency = baseline_efficiency
        baseline_efficiency = (
            baseline_efficiency
            / num_layers
            * ((num_layers + pp_size - 1) // pp_size * pp_size)
        )
        target_efficiency = []
        for i in range(pp_size):
            if i == pp_size - 1:
                target_efficiency.append(
                    org_baseline_efficiency
                    - baseline_efficiency / pp_size * (pp_size - 1)
                    - baseline_efficiency * efficiency_budget / pp_size
                )
            else:
                target_efficiency.append(
                    baseline_efficiency * efficiency_budget / pp_size
                )
        target_efficiency = np.array(target_efficiency)
    else:
        target_efficiency = baseline_efficiency * efficiency_budget

    time_limit_mlip = 30.0
    layer_efficiency_saving = np.array(layer_efficiency_saving)
    # normalized loss error by baseline loss
    layer_loss_err = np.array(layer_loss_err) / baseline_loss
    # w_err already normalized by w_norm
    layer_w_err = np.array(
        [bwd_w_err_dict[layer_name] for layer_name in layer_names]
    ) / len(layer_names)
    # err due to quantization is the (weighted) sum of loss_err and w_err
    layer_err = layer_loss_err + layer_w_err
    # minimize loss_err + w_err while satisfying target efficiency budget
    # minimize loss error while satisfying target efficiency budget
    solution, efficiency_saving_of_sol, best_error = knapsack_multi_choice_ILP(
        -layer_err,  # minimize error needs -, since milp maximizes the target
        -layer_efficiency_saving,  # sum_{i,k}(w_{i,j} x_{i,j}) >= W <=> -sum_{i,k}(w_{i,j} x_{i,j}) <= -W
        -target_efficiency,
        n_groups=pp_size,
        time_limit=time_limit_mlip,
    )
    best_error = -best_error
    efficiency_saving_of_sol = -efficiency_saving_of_sol / baseline_efficiency
    # convert 1-hot to index
    solution_idx = np.argmax(solution, axis=1)
    # best fpx configs per layer
    best_layer_config = {}
    for sol_idx, layer_name in zip(solution_idx, layer_names):
        best_layer_config[layer_name] = fpx_configs[sol_idx]

    return (
        best_layer_config,
        best_error,
        efficiency_saving_of_sol,
    )


def get_random_fpx_configs(
    fwd_loss_error_meta: Dict[str, Any],
    layer_names,
    baseline_loss,
    target_efficiency_saving=0.0,
    seed=None,
    bwd_w_err_dict=None,
):
    """
    given the target efficiency saving, random assign fp8 and fp4 to every layer
    """
    if seed is not None:
        random.seed(seed)
    (
        _,
        _,
        _,
        _,
        baseline_efficiency,
    ) = extract_efficiency_and_loss_from_meta(fwd_loss_error_meta)

    target_efficiency = baseline_efficiency * target_efficiency_saving
    cur_effi_saving = 0
    epsilon = 0.01

    layer_configs = init_layer_configs(
        len(layer_names),
        x_fpx_config=FPXConfig(8, "fp8_e3m4", QGran.tilewise),
        w_fpx_config=FPXConfig(8, "fp8_e3m4", QGran.blockwise),
        ygrad_fpx_config=FPXConfig(8, "fp8_e4m3", QGran.tilewise),
    )  # this is the best fp8 configs

    layer_order = list(range(len(layer_names)))
    random.shuffle(layer_order)
    cur_order_id = 0

    while cur_effi_saving <= target_efficiency * (1 - epsilon):
        original_layer_id = layer_order[cur_order_id]
        layer_configs[original_layer_id] = (
            FPXConfig(4, "fp4_e2m1", QGran.tilewise),
            FPXConfig(4, "fp4_e2m1", QGran.blockwise),
            FPXConfig(4, "fp4_e2m1", QGran.tilewise),
        )
        dic = fwd_loss_error_meta[layer_names[original_layer_id]]
        cur_effi_saving += estimate_matmul_efficiency(dic["M"], dic["N"], dic["K"])
        cur_order_id += 1

    random_layer_config = {}
    for layer_name, layer_config in zip(layer_names, layer_configs):
        random_layer_config[layer_name] = layer_config

    estimate_loss_error = get_estimate_error_for_configs(
        fwd_loss_error_meta,
        random_layer_config,
        bwd_w_err_dict=bwd_w_err_dict,
        len_layers=len(layer_names),
        baseline_loss=baseline_loss,
    )

    return (
        random_layer_config,
        cur_effi_saving / baseline_efficiency,
        estimate_loss_error,
    )


def get_best_fpx_configs_rank_by_key_given_efficiency_budget(
    fwd_loss_error_meta: Dict[str, Any],
    bwd_w_err_dict: Dict[str, Any],
    layer_names: List[str],
    rank_by_key: str,
    baseline_loss: float,
    minimize_key: bool = True,
    efficiency_budget: float = 0.01,
):
    """
    find the optimal fpx setting that minimize (or maximize) key while meeting efficiency budget
    """
    (
        _,
        _,
        layer_efficiency_saving,
        _,
        baseline_efficiency,
    ) = extract_efficiency_and_loss_from_meta(fwd_loss_error_meta)
    fpx_configs = bwd_w_err_dict["fpx_configs"]

    target_efficiency = baseline_efficiency * efficiency_budget
    time_limit_mlip = 30.0
    layer_efficiency_saving = np.array(layer_efficiency_saving)
    layer_err = np.array(
        [
            fwd_loss_error_meta[layer_name][rank_by_key].float()
            for layer_name in layer_names
        ]
    )
    if not minimize_key:
        layer_err = -layer_err
    # minimize loss_err + w_err while satisfying target efficiency budget
    # minimize loss error while satisfying target efficiency budget
    solution, efficiency_saving_of_sol, best_error = knapsack_multi_choice_ILP(
        -layer_err,  # minimize error needs -, since milp maximizes the target
        -layer_efficiency_saving,  # sum_{i,k}(w_{i,j} x_{i,j}) >= W <=> -sum_{i,k}(w_{i,j} x_{i,j}) <= -W
        -target_efficiency,
        time_limit=time_limit_mlip,
    )
    best_error = -best_error
    efficiency_saving_of_sol = -efficiency_saving_of_sol / baseline_efficiency
    # convert 1-hot to index
    solution_idx = np.argmax(solution, axis=1)
    # best fpx configs per layer
    best_layer_config = {}
    for sol_idx, layer_name in zip(solution_idx, layer_names):
        best_layer_config[layer_name] = fpx_configs[sol_idx]

    estimate_fwd_bwd_error = get_estimate_error_for_configs(
        fwd_loss_error_meta,
        best_layer_config,
        bwd_w_err_dict=bwd_w_err_dict,
        len_layers=len(layer_names),
        baseline_loss=baseline_loss,
    )  # loss_err + w_err

    return (
        best_layer_config,
        estimate_fwd_bwd_error,
        efficiency_saving_of_sol,
    )


def fpx_configs_ids_or_types(
    fwd_loss_error_meta: Dict[str, Any],
    layer_names,
    layer_ids: Optional[List[int]] = None,
    layer_types: Optional[List[str]] = None,
):
    """
    given the target efficiency saving, random assign fp8 and fp4 to every layer
    """
    (
        _,
        _,
        _,
        _,
        baseline_efficiency,
    ) = extract_efficiency_and_loss_from_meta(fwd_loss_error_meta)

    cur_effi_saving = 0

    final_layer_configs = {}
    for layer_name in layer_names:
        layer_id = int(layer_name.split(".")[0])
        layer_type = layer_name.split(".", maxsplit=1)[1]
        if (layer_ids is not None and layer_id in layer_ids) or (
            layer_types is not None and layer_type in layer_types
        ):
            dic = fwd_loss_error_meta[layer_name]
            final_layer_configs[layer_name] = (
                FPXConfig(4, "fp4_e2m1", QGran.tilewise),
                FPXConfig(4, "fp4_e2m1", QGran.blockwise),
                FPXConfig(4, "fp4_e2m1", QGran.tilewise),
            )
            cur_effi_saving += estimate_matmul_efficiency(dic["M"], dic["N"], dic["K"])
        else:
            final_layer_configs[layer_name] = (
                FPXConfig(8, "fp8_e3m4", QGran.tilewise),
                FPXConfig(8, "fp8_e3m4", QGran.blockwise),
                FPXConfig(8, "fp8_e4m3", QGran.tilewise),
            )

    return (
        final_layer_configs,
        cur_effi_saving / baseline_efficiency,
        -1,
    )
