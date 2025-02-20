import math
import json
import os
import sys
import itertools
import torch
from tqdm import tqdm

# add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quant_framework.fpx.estimate_error_utils import frob_norm


def process_noise_diff_dict(
    noise_diff_dict_path,
    save_grad_dir_bwd,
    num_layers,
    layer_types,
    num_ranks,
    add_noise_num,
):
    if os.path.exists(noise_diff_dict_path):
        noise_diff_dict = torch.load(
            noise_diff_dict_path, map_location="cpu", weights_only=False
        )
    else:
        noise_diff_dict = {}
        for layer_idx in range(num_layers):
            for layer_type in layer_types:
                key = f"{layer_idx}.{layer_type}"
                noise_diff_dict[key] = [[] for _ in range(num_ranks)]
                for r in range(num_ranks):
                    total_frob_grad_diff = torch.tensor(
                        1.0, dtype=torch.float32, device="cpu"
                    )
                    baseline_grad = torch.load(
                        f"{save_grad_dir_bwd}/0/{key}.ygrad.r_{r}.pt",
                        map_location="cpu",
                        weights_only=False,
                    ).to(torch.float32)
                    baseline_grad_last_layer = torch.load(
                        f"{save_grad_dir_bwd}/0/{num_layers-1}.{layer_types[-1]}.ygrad.r_{r}.pt",
                        map_location="cpu",
                        weights_only=False,
                    ).to(torch.float32)
                    for add_noise in range(1, 1 + add_noise_num):
                        noised_grad = torch.load(
                            f"{save_grad_dir_bwd}/{add_noise}/{key}.ygrad.r_{r}.pt",
                            map_location="cpu",
                            weights_only=False,
                        ).to(torch.float32)
                        noised_grad_last_layer = torch.load(
                            f"{save_grad_dir_bwd}/{add_noise}/{num_layers-1}.{layer_types[-1]}.ygrad.r_{r}.pt",
                            map_location="cpu",
                            weights_only=False,
                        ).to(torch.float32)
                        frob_grad_diff = frob_norm(
                            baseline_grad - noised_grad
                        ) / frob_norm(
                            baseline_grad_last_layer - noised_grad_last_layer
                        )  # noramalize by the last layer's gradient difference
                        total_frob_grad_diff *= frob_grad_diff
                    total_ygrad_error_dict = total_frob_grad_diff.pow(1 / add_noise_num)

                    # keep track of every rank's error
                    noise_diff_dict[key][r] = total_ygrad_error_dict
        torch.save(noise_diff_dict, noise_diff_dict_path)
    return noise_diff_dict


def process_loss2ygrad_frac(
    save_grad_dir_fwd,
    num_layers,
    layer_types,
    num_ranks,
    add_noise_num,
    step,
):
    # get ygrad difference on the last layer, and get the loss difference accordingly
    last_layer_ygrad_noise_diff = 0
    last_layer_key = f"{num_layers - 1}.{layer_types[-1]}"
    for r in range(num_ranks):
        baseline_ygrad = torch.load(
            f"{save_grad_dir_fwd}/0/{last_layer_key}.ygrad.r_{r}.pt",
            map_location="cpu",
            weights_only=False,
        ).to(torch.float32)
        total_frob_ygrad_diff = 0
        total_frob_first_layer_ygrad_diff = 0
        for add_noise in range(1, 1 + add_noise_num):
            noised_ygrad = torch.load(
                f"{save_grad_dir_fwd}/{add_noise}/{last_layer_key}.ygrad.r_{r}.pt",
                map_location="cpu",
                weights_only=False,
            ).to(torch.float32)
            frob_ygrad_diff = frob_norm(baseline_ygrad - noised_ygrad)
            total_frob_ygrad_diff += frob_ygrad_diff.pow(2)
        total_frob_ygrad_diff = math.sqrt(total_frob_ygrad_diff / add_noise_num)
        total_frob_first_layer_ygrad_diff = math.sqrt(
            total_frob_first_layer_ygrad_diff / add_noise_num
        )
        last_layer_ygrad_noise_diff += total_frob_ygrad_diff
    last_layer_ygrad_noise_diff = last_layer_ygrad_noise_diff / num_ranks
    ygrad_noise_diff = last_layer_ygrad_noise_diff

    ygrad2loss_frac = []
    # get the loss difference from trainer_state.json
    with open(f"{save_grad_dir_fwd}/0/trainer_state.json", "r") as f:
        log_history = json.load(f)["log_history"]
    baseline_loss = torch.zeros(num_ranks)
    baseline_loss_all = 0
    for log in log_history:
        if log["step"] == step:
            baseline_loss = torch.tensor([log[f"loss_r{i}"] for i in range(num_ranks)])
            baseline_loss_all = log["loss"]
            break
    loss_diff = torch.zeros(num_ranks)
    for add_noise in range(1, 1 + add_noise_num):
        with open(f"{save_grad_dir_fwd}/{add_noise}/trainer_state.json", "r") as f:
            noised_log_history = json.load(f)["log_history"]
        noised_loss = torch.zeros(num_ranks)
        for log in noised_log_history:
            if log["step"] == step:
                noised_loss = torch.tensor(
                    [log[f"loss_r{i}"] for i in range(num_ranks)]
                )
                break
        loss_diff += torch.abs(noised_loss - baseline_loss)
    loss_diff = loss_diff / add_noise_num
    ygrad2loss_frac = ygrad_noise_diff / loss_diff
    return ygrad2loss_frac, baseline_loss_all


def process_grad_norm_clip_coef(
    meta_dir_path,
    max_grad_norm,
    step,
):
    # get grad_norm, compute the clip_coef
    clip_coef = 1.0
    if max_grad_norm is None:
        return clip_coef
    training_log_path = f"{meta_dir_path}/../trainer_state.json"
    total_grad_norm = 0
    with open(training_log_path, "r") as f:
        training_log = json.load(f)
        if "log_history" in training_log.keys():
            log_history = training_log["log_history"]
            for log in log_history:
                if log["step"] == step:
                    if "grad_norm" in log.keys():
                        total_grad_norm = log["grad_norm"]
                        if total_grad_norm > max_grad_norm:
                            clip_coef = max_grad_norm / (total_grad_norm + 1e-6)
                            break
    return clip_coef


def process_layer(
    layer_types,
    meta_list,
    overall_fwd_loss_err_meta,
    noise_diff_dict,
    ygrad2loss_frac,
    save_grad_dir_bwd,
    num_ranks,
    num_layers,
    clip_coef,
):
    total_wgrad_error_dict = {}
    total_w_error_dict = {}
    for layer_idx in tqdm(range(num_layers), desc="Processing layers"):
        for type_i, layer_type in enumerate(layer_types):
            key = f"{layer_idx}.{layer_type}"
            total_wgrad_error = 0
            total_w_error = 0
            # get the estimated loss error from overall_fwd_loss_err_meta
            cur_layer_loss_err = []
            x_fpx_configs, w_fpx_configs, ygrad_fpx_configs = meta_list[0][key][
                "fpx_configs"
            ]
            for x_fpx_config, w_fpx_config, ygrad_fpx_config in itertools.product(
                x_fpx_configs, w_fpx_configs, ygrad_fpx_configs
            ):
                xwygrad_fpx_config = (x_fpx_config, w_fpx_config, ygrad_fpx_config)
                # find the index of xw_fpx_config in overall_fwd_loss_err_meta[key]["fpx_configs"]
                if (
                    xwygrad_fpx_config
                    not in overall_fwd_loss_err_meta[key]["fpx_configs"]
                ):
                    loss_err = torch.tensor(
                        0.0
                    )  # we don't care about the loss error of this config, because it will be cleaned later
                else:
                    xwygrad_fpx_config_idx = overall_fwd_loss_err_meta[key][
                        "fpx_configs"
                    ].index(xwygrad_fpx_config)
                    loss_err = overall_fwd_loss_err_meta[key]["fwd_loss_err"][
                        xwygrad_fpx_config_idx
                    ]
                cur_layer_loss_err.append(loss_err)
            cur_layer_loss_err = torch.stack(cur_layer_loss_err, dim=0)
            cur_layer_loss_err = cur_layer_loss_err.reshape(
                len(x_fpx_configs), len(w_fpx_configs), len(ygrad_fpx_configs)
            )

            for r in range(num_ranks):
                cur_layer_last_ygrad_err = (
                    cur_layer_loss_err * ygrad2loss_frac[r]
                )  # last layer's ygrad error
                cur_layer_ygrad_diff = noise_diff_dict[key][r]
                # for current layer's xgrad and wgrad
                (
                    frob_norm_x_rw,
                    frob_norm_w,
                    _,  # frob_norm_y,
                    _,  # frob_norm_ygrad,
                    _,  # frob_norm_xgrad,
                    _,  # frob_norm_wgrad,
                ) = meta_list[r][key]["frob_norm"]
                x_err, _ = meta_list[r][key]["fwd_quant_error"]
                ygrad_err = meta_list[r][key]["bwd_quant_err"]
                last_layer_key = f"{num_layers-1}.{layer_types[-1]}"
                ygrad_cur_layer_div_ygrad_last_layer = (
                    cur_layer_ygrad_diff / noise_diff_dict[last_layer_key][r]
                )

                wgrad_err_due_to_x, wgrad_err_due_to_ygrad = meta_list[r][key][
                    "wgrad_err"
                ]
                # cur xgrad error due to the quantization of x, w in the forward pass, that leads to backward pass error
                cur_ygrad_err_due_to_loss_err = (
                    cur_layer_last_ygrad_err * ygrad_cur_layer_div_ygrad_last_layer
                )
                cur_ygrad_err = (
                    ygrad_err.pow(2) + cur_ygrad_err_due_to_loss_err.pow(2)
                ).sqrt()
                # cur_wgrad_error_due_to_loss_err = (
                #     frob_norm_x * cur_ygrad_err_due_to_loss_err / math.sqrt(M)
                # )
                ygrad_baseline_file_path = f"{save_grad_dir_bwd}/0/{key}.ygrad.r_{r}.pt"
                ygrad_baseline = torch.load(
                    ygrad_baseline_file_path, map_location="cpu", weights_only=False
                )
                cur_ygrad_err_due_to_loss_err_rw = (
                    cur_ygrad_err_due_to_loss_err[:, :, :, None]
                    / frob_norm(ygrad_baseline)
                    * frob_norm(ygrad_baseline, dim=-1)[None, None, None, :]
                )
                cur_wgrad_error_due_to_loss_err = frob_norm(
                    cur_ygrad_err_due_to_loss_err_rw * frob_norm_x_rw, dim=-1
                )
                cur_wgrad_error = torch.sqrt(
                    wgrad_err_due_to_x[:, None, None].pow(2)
                    + wgrad_err_due_to_ygrad[None, None, :].pow(2)
                )
                cur_wgrad_error = cur_wgrad_error + cur_wgrad_error_due_to_loss_err
                total_wgrad_error = total_wgrad_error + cur_wgrad_error
                wgrad_baseline_file_path = f"{save_grad_dir_bwd}/0/{key}.wgrad.r_{r}.pt"
                with open(wgrad_baseline_file_path, "rb") as f:
                    wgrad_baseline = torch.load(
                        f, map_location="cpu", weights_only=False
                    )
                    cur_wgrad_error_colwise = (
                        cur_wgrad_error[:, :, :, None]
                        / frob_norm(wgrad_baseline)
                        * frob_norm(wgrad_baseline, dim=-1)[None, None, None, :]
                    )
                    cur_w_error = (
                        frob_norm(
                            cur_wgrad_error_colwise
                            * meta_list[r][key]["wgrad2weight_err_frac"],
                            dim=-1,
                        )
                        * clip_coef
                        / frob_norm_w  # normalize by the frob_norm of w
                    )
                    total_w_error = total_w_error + cur_w_error
                # for previous layers, calculate the error of wgrad due to quantizing current layer's x, w and ygrad
                for prev_layer_idx in range(layer_idx + 1):
                    max_layer_type_idx = len(layer_types)
                    if prev_layer_idx == layer_idx:
                        # because q, k, v are not sequential
                        if layer_type in [
                            "self_attn.q_proj",
                            "self_attn.k_proj",
                            "self_attn.v_proj",
                        ]:
                            max_layer_type_idx = 0
                        else:
                            max_layer_type_idx = type_i
                    for prev_type_i in range(max_layer_type_idx):
                        prev_layer_type = layer_types[prev_type_i]
                        prev_key = f"{prev_layer_idx}.{prev_layer_type}"
                        prev_frob_norm_x_rw = meta_list[r][prev_key]["frob_norm"][0]
                        prev_frob_norm_w = meta_list[r][prev_key]["frob_norm"][1]
                        ygrad_err_due_to_loss_err = (
                            cur_ygrad_err
                            / noise_diff_dict[key][r]
                            * noise_diff_dict[prev_key][r]
                        )
                        ygrad_baseline_file_path = (
                            f"{save_grad_dir_bwd}/0/{prev_key}.ygrad.r_{r}.pt"
                        )
                        with open(ygrad_baseline_file_path, "rb") as f:
                            ygrad_baseline = torch.load(
                                f, map_location="cpu", weights_only=False
                            )
                            ygrad_err_due_to_loss_err_rw = (
                                ygrad_err_due_to_loss_err[:, :, :, None]
                                / frob_norm(ygrad_baseline)
                                * frob_norm(ygrad_baseline, dim=-1)[None, None, None, :]
                            )
                            prev_layer_wgrad_error = frob_norm(
                                ygrad_err_due_to_loss_err_rw * prev_frob_norm_x_rw,
                                dim=-1,
                            )
                            total_wgrad_error = (
                                total_wgrad_error
                                + prev_layer_wgrad_error.detach().cpu()
                            )
                            wgrad_baseline_file_path = (
                                f"{save_grad_dir_bwd}/0/{prev_key}.wgrad.r_{r}.pt"
                            )
                        with open(wgrad_baseline_file_path, "rb") as f:
                            wgrad_baseline = torch.load(
                                f,
                                map_location="cpu",
                                weights_only=False,
                            )
                            prev_layer_wgrad_error_colwise = (
                                prev_layer_wgrad_error[:, :, :, None]
                                / frob_norm(wgrad_baseline)
                                * frob_norm(wgrad_baseline, dim=-1)[None, None, None, :]
                            )
                            prev_layer_w_error = (
                                frob_norm(
                                    prev_layer_wgrad_error_colwise
                                    * meta_list[r][prev_key]["wgrad2weight_err_frac"],
                                    dim=-1,
                                )
                                * clip_coef
                                / prev_frob_norm_w  # normalize by the frob_norm of w
                            )
                            total_w_error = total_w_error + prev_layer_w_error

                # for following layers, we need to consider the error due to quantization in the fwd pass
                # process from last layer to the current layer
                ygrad_factor = 1.0
                for ff_layer_idx in range(num_layers - 1, layer_idx - 1, -1):
                    ff_layer_types = layer_types
                    if ff_layer_idx == layer_idx:
                        if layer_type == "self_attn.q_proj":
                            ff_layer_types = layer_types[1:]  # k, v, o, etc.
                        elif layer_type == "self_attn.k_proj":
                            ff_layer_types = layer_types[:1]  # q
                            ff_layer_types.extend(layer_types[2:])  # v, 0, etc.
                        elif layer_type == "self_attn.v_proj":
                            ff_layer_types = layer_types[:2]  # q, k
                            ff_layer_types.extend(layer_types[3:])  # o, etc.
                        else:
                            ff_layer_types = layer_types[type_i + 1 :]
                    for ff_layer_type in ff_layer_types:
                        # estimate ||dY/dX|| = ||dL/dX|| / ||dL/dY|| * sqrt(K)
                        # where K is the col size of dL/dY, X is the current layer's input, Y is the following layer's input
                        ff_key = f"{ff_layer_idx}.{ff_layer_type}"
                        (
                            ff_frob_norm_x_rw,
                            ff_frob_norm_w,
                            _,  # ff_frob_norm_y,
                            ff_frob_norm_ygrad,
                            _,  # ff_frob_norm_xgrad,
                            _,
                        ) = meta_list[r][ff_key]["frob_norm"]
                        ff_M = meta_list[r][ff_key]["M"]
                        # calculate ||Y'-Y|| / ||X-X'||
                        dYdX_frob_norm_div_sqrt_numel = frob_norm(
                            ff_frob_norm_x_rw
                        ) / frob_norm(frob_norm_x_rw)
                        # ff's input error due to quantization of cur_layer
                        x_err_due_to_fwd_err = dYdX_frob_norm_div_sqrt_numel * x_err
                        ygrad_ff_layer_div_ygrad_cur_layer = (
                            noise_diff_dict[ff_key][r] / noise_diff_dict[key][r]
                        )
                        # becasue of residual connection, there is an exponential factor for ygrads
                        # max_ygrad_factor = 3.0
                        # ff_layer_type_idx = layer_types.index(ff_layer_type)
                        # distance_frac = (
                        #     (num_layers - ff_layer_idx) * 2 + ff_layer_type_idx // 4
                        # ) / (num_layers * 2)
                        # ygrad_factor = math.pow(max_ygrad_factor, distance_frac)
                        # ff's input error due to quantization of cur_layer
                        ygrad_err_due_to_loss_err = (
                            cur_ygrad_err
                            * ygrad_ff_layer_div_ygrad_cur_layer
                            #* ygrad_factor
                        )
                        ff_ygrad_err = ygrad_err_due_to_loss_err
                        # the error of wgrad due to ff's ygrad error
                        ygrad_baseline_file_path = (
                            f"{save_grad_dir_bwd}/0/{ff_key}.ygrad.r_{r}.pt"
                        )
                        with open(ygrad_baseline_file_path, "rb") as f:
                            ygrad_baseline = torch.load(
                                f, map_location="cpu", weights_only=False
                            )
                            ff_ygrad_err_rw = (
                                ff_ygrad_err[:, :, :, None]
                                / frob_norm(ygrad_baseline)
                                * frob_norm(ygrad_baseline, dim=-1)[None, None, None, :]
                            )
                            ff_layer_wgrad_error_due_to_ygrad = frob_norm(
                                ff_ygrad_err_rw * ff_frob_norm_x_rw,
                                dim=-1,
                            )
                            # the error of wgrad due to ff's x error
                            ff_layer_wgrad_error_due_to_x = (
                                ff_frob_norm_ygrad
                                * x_err_due_to_fwd_err
                                / math.sqrt(ff_M)
                            )
                            # ff_layer_wgrad_error = ff_layer_wgrad_error_due_to_ygrad
                            ff_layer_wgrad_error = torch.sqrt(
                                ff_layer_wgrad_error_due_to_ygrad.pow(2)
                                + ff_layer_wgrad_error_due_to_x.pow(2)
                            )
                            total_wgrad_error = total_wgrad_error + ff_layer_wgrad_error
                        wgrad_baseline_file_path = (
                            f"{save_grad_dir_bwd}/0/{ff_key}.wgrad.r_{r}.pt"
                        )
                        with open(wgrad_baseline_file_path, "rb") as f:
                            wgrad_baseline = torch.load(
                                f, map_location="cpu", weights_only=False
                            )
                            ff_layer_wgrad_error_colwise = (
                                ff_layer_wgrad_error[:, :, :, None]
                                / frob_norm(wgrad_baseline)
                                * frob_norm(wgrad_baseline, dim=-1)[None, None, None, :]
                            )
                            ff_w_error = (
                                frob_norm(
                                    ff_layer_wgrad_error_colwise
                                    * meta_list[r][ff_key]["wgrad2weight_err_frac"],
                                    dim=-1,
                                )
                                * clip_coef
                                / ff_frob_norm_w  # normalize by the frob_norm of w
                            )
                            total_w_error = total_w_error + ff_w_error

            assert not torch.isnan(
                total_wgrad_error
            ).any(), "total_wgrad_error contains NaN values!"
            assert not torch.isnan(
                total_w_error
            ).any(), "total_w_error contains NaN values!"
            x_fpx_configs, w_fpx_configs, ygrad_fpx_configs = meta_list[r][key][
                "fpx_configs"
            ]
            total_wgrad_error = (
                total_wgrad_error
                + torch.zeros(
                    (len(x_fpx_configs), len(w_fpx_configs), len(ygrad_fpx_configs)),
                    device="cpu",
                )
            ).flatten()  # adjust size to match the shape of total_loss_error_dict
            total_w_error = (
                total_w_error
                + torch.zeros(
                    (len(x_fpx_configs), len(w_fpx_configs), len(ygrad_fpx_configs)),
                    device="cpu",
                )
            ).flatten()
            cleaned_total_wgrad_error = []
            cleaned_total_w_error = []
            cartesian_product_list = []
            # combined_idx = 0
            for combined_idx, config_combination in enumerate(itertools.product(
                *meta_list[r][key]["fpx_configs"]
            )):
                # make sure all config_combination has the same bits, if not, skip
                if len(set([config.bits for config in config_combination])) != 1:
                    continue
                cartesian_product_list.append(config_combination)
                cleaned_total_wgrad_error.append(total_wgrad_error[combined_idx])
                cleaned_total_w_error.append(total_w_error[combined_idx])
                # combined_idx += 1
            cleaned_total_wgrad_error = (
                torch.stack(cleaned_total_wgrad_error, dim=0) / num_ranks
            )
            cleaned_total_w_error = (
                torch.stack(cleaned_total_w_error, dim=0) / num_ranks
            )
            total_wgrad_error_dict[key] = cleaned_total_wgrad_error
            total_w_error_dict[key] = cleaned_total_w_error
            total_cartesian_product_list = cartesian_product_list

    return total_wgrad_error_dict, total_w_error_dict, total_cartesian_product_list


def preload_baselines(save_grad_dir_bwd, all_keys, num_ranks):
    # preloaded_ygrad, preloaded_wgrad = {}, {}
    preloaded_ygrad_frob_norm, preloaded_wgrad_frob_norm = {}, {}
    preloaded_ygrad_frob_norm_rw, preloaded_wgrad_frob_norm_rw = {}, {}
    for key in tqdm(all_keys, "Preloading tensors"):
        for r in range(num_ranks):
            ygrad_file = f"{save_grad_dir_bwd}/0/{key}.ygrad.r_{r}.pt"
            ygrad = torch.load(ygrad_file, map_location="cpu", weights_only=False)
            # preloaded_ygrad[(key, r)] = ygrad
            preloaded_ygrad_frob_norm[(key, r)] = frob_norm(ygrad)
            preloaded_ygrad_frob_norm_rw[(key, r)] = frob_norm(ygrad, dim=-1)

            wgrad_file = f"{save_grad_dir_bwd}/0/{key}.wgrad.r_{r}.pt"
            wgrad = torch.load(wgrad_file, map_location="cpu", weights_only=False)
            # preloaded_wgrad[(key, r)] = wgrad
            preloaded_wgrad_frob_norm[(key, r)] = frob_norm(wgrad)
            preloaded_wgrad_frob_norm_rw[(key, r)] = frob_norm(wgrad, dim=-1)

    return (
        preloaded_ygrad_frob_norm,
        preloaded_wgrad_frob_norm,
        preloaded_ygrad_frob_norm_rw,
        preloaded_wgrad_frob_norm_rw,
    )


def process_key(
    key,
    layer_types,
    meta_list,
    overall_fwd_loss_err_meta,
    noise_diff_dict,
    ygrad2loss_frac,
    num_ranks,
    num_layers,
    clip_coef,
    preloaded_ygrad_frob_norm,
    preloaded_wgrad_frob_norm,
    preloaded_ygrad_frob_norm_rw,
    preloaded_wgrad_frob_norm_rw,
    debug=False,
):
    layer_idx_str, layer_type = key.split(".", maxsplit=1)
    layer_idx = int(layer_idx_str)
    type_i = layer_types.index(layer_type)
    total_wgrad_error = 0
    total_w_error = 0
    cur_layer_loss_err = []
    detailed_w_error = {}
    detailed_wgrad_error = {}
    detailed_ygrad_error = {}

    x_fpx_configs, w_fpx_configs, ygrad_fpx_configs = meta_list[0][key]["fpx_configs"]
    for x_fpx_config, w_fpx_config, ygrad_fpx_config in itertools.product(
        x_fpx_configs, w_fpx_configs, ygrad_fpx_configs
    ):
        xwygrad_fpx_config = (x_fpx_config, w_fpx_config, ygrad_fpx_config)
        # find the index of xw_fpx_config in overall_fwd_loss_err_meta[key]["fpx_configs"]
        if xwygrad_fpx_config not in overall_fwd_loss_err_meta[key]["fpx_configs"]:
            loss_err = torch.tensor(
                0.0
            )  # we don't care about the loss error of this config, because it will be cleaned later
        else:
            xwygrad_fpx_config_idx = overall_fwd_loss_err_meta[key][
                "fpx_configs"
            ].index(xwygrad_fpx_config)
            loss_err = overall_fwd_loss_err_meta[key]["fwd_loss_err"][
                xwygrad_fpx_config_idx
            ]
        cur_layer_loss_err.append(loss_err)
    cur_layer_loss_err = torch.stack(cur_layer_loss_err, dim=0)
    cur_layer_loss_err = cur_layer_loss_err.reshape(
        len(x_fpx_configs), len(w_fpx_configs), len(ygrad_fpx_configs)
    )

    for r in range(num_ranks):
        cur_layer_last_ygrad_err = (
            cur_layer_loss_err * ygrad2loss_frac[r]
        )  # last layer's ygrad error
        cur_layer_ygrad_diff = noise_diff_dict[key][r]
        # for current layer's xgrad and wgrad
        (
            frob_norm_x_rw,
            frob_norm_w,
            _,  # frob_norm_y,
            _,  # frob_norm_ygrad,
            _,  # frob_norm_xgrad,
            _,  # frob_norm_wgrad,
        ) = meta_list[r][key]["frob_norm"]
        x_err, _ = meta_list[r][key]["fwd_quant_error"]
        ygrad_err = meta_list[r][key]["bwd_quant_err"]
        last_layer_key = f"{num_layers-1}.{layer_types[-1]}"
        ygrad_cur_layer_div_ygrad_last_layer = (
            cur_layer_ygrad_diff / noise_diff_dict[last_layer_key][r]
        )

        wgrad_err_due_to_x, wgrad_err_due_to_ygrad = meta_list[r][key]["wgrad_err"]
        # cur xgrad error due to the quantization of x, w in the forward pass, that leads to backward pass error
        cur_ygrad_err_due_to_loss_err = (
            cur_layer_last_ygrad_err * ygrad_cur_layer_div_ygrad_last_layer
        )
        cur_ygrad_err = (ygrad_err.pow(2) + cur_ygrad_err_due_to_loss_err.pow(2)).sqrt()
        # print(f"key: {key}, cur_ygrad_err: {cur_ygrad_err}")
        if debug:
            if key not in detailed_ygrad_error:
                detailed_ygrad_error[key] = cur_ygrad_err
            else:
                detailed_ygrad_error[key] += cur_ygrad_err
        ygrad_baseline_frob_norm = preloaded_ygrad_frob_norm[(key, r)]
        ygrad_baseline_frob_norm_rw = preloaded_ygrad_frob_norm_rw[(key, r)]
        cur_ygrad_err_due_to_loss_err_rw = (
            cur_ygrad_err_due_to_loss_err[:, :, :, None]
            / ygrad_baseline_frob_norm
            * ygrad_baseline_frob_norm_rw[None, None, None, :]
        )
        cur_wgrad_error_due_to_loss_err = frob_norm(
            cur_ygrad_err_due_to_loss_err_rw * frob_norm_x_rw, dim=-1
        )
        cur_wgrad_error = torch.sqrt(
            wgrad_err_due_to_x[:, None, None].pow(2)
            + wgrad_err_due_to_ygrad[None, None, :].pow(2)
        )
        cur_wgrad_error = cur_wgrad_error + cur_wgrad_error_due_to_loss_err
        total_wgrad_error = total_wgrad_error + cur_wgrad_error
        if debug:
            if key not in detailed_wgrad_error:
                detailed_wgrad_error[key] = cur_wgrad_error
            else:
                detailed_wgrad_error[key] += cur_wgrad_error
        wgrad_baseline_frob_norm = preloaded_wgrad_frob_norm[(key, r)]
        wgrad_baseline_frob_norm_rw = preloaded_wgrad_frob_norm_rw[(key, r)]
        cur_wgrad_error_colwise = (
            cur_wgrad_error[:, :, :, None]
            / wgrad_baseline_frob_norm
            * wgrad_baseline_frob_norm_rw[None, None, None, :]
        )
        cur_w_error = (
            frob_norm(
                cur_wgrad_error_colwise * meta_list[r][key]["wgrad2weight_err_frac"],
                dim=-1,
            )
            * clip_coef
            / frob_norm_w  # normalize by the frob_norm of w
        )
        total_w_error = total_w_error + cur_w_error
        if debug:
            if key not in detailed_w_error:
                detailed_w_error[key] = cur_w_error
            else:
                detailed_w_error[key] += cur_w_error
        # for previous layers, calculate the error of wgrad due to quantizing current layer's x, w and ygrad
        for prev_layer_idx in range(layer_idx + 1):
            max_layer_type_idx = len(layer_types)
            if prev_layer_idx == layer_idx:
                # because q, k, v are not sequential
                if layer_type in [
                    "self_attn.q_proj",
                    "self_attn.k_proj",
                    "self_attn.v_proj",
                ]:
                    max_layer_type_idx = 0
                else:
                    max_layer_type_idx = type_i
            for prev_type_i in range(max_layer_type_idx):
                prev_layer_type = layer_types[prev_type_i]
                prev_key = f"{prev_layer_idx}.{prev_layer_type}"
                prev_frob_norm_x_rw = meta_list[r][prev_key]["frob_norm"][0]
                prev_frob_norm_w = meta_list[r][prev_key]["frob_norm"][1]
                # max_ygrad_factor = 2.0
                # prev_layer_type_idx = layer_types.index(prev_layer_type)
                # distance_frac = (
                #     (layer_idx - prev_layer_idx) * 2 + prev_layer_type_idx // 4
                # ) / (num_layers * 2)
                # ygrad_factor = math.pow(max_ygrad_factor, distance_frac)
                ygrad_err_due_to_loss_err = (
                    cur_ygrad_err
                    / noise_diff_dict[key][r]
                    * noise_diff_dict[prev_key][r]
                )
                if debug:
                    if prev_key not in detailed_ygrad_error:
                        detailed_ygrad_error[prev_key] = ygrad_err_due_to_loss_err
                    else:
                        detailed_ygrad_error[prev_key] += ygrad_err_due_to_loss_err
                # ygrad_baseline_file_path = (
                #     f"{save_grad_dir_bwd}/0/{prev_key}.ygrad.r_{r}.pt"
                # )
                # with open(ygrad_baseline_file_path, "rb") as f:
                #     ygrad_baseline = torch.load(
                #         f, map_location="cpu", weights_only=False
                #     )
                # ygrad_baseline = preloaded_ygrad[(prev_key, r)]
                ygrad_baseline_frob_norm = preloaded_ygrad_frob_norm[(prev_key, r)]
                ygrad_baseline_frob_norm_rw = preloaded_ygrad_frob_norm_rw[
                    (prev_key, r)
                ]
                ygrad_err_due_to_loss_err_rw = (
                    ygrad_err_due_to_loss_err[:, :, :, None]
                    / ygrad_baseline_frob_norm
                    * ygrad_baseline_frob_norm_rw[None, None, None, :]
                )
                prev_layer_wgrad_error = frob_norm(
                    ygrad_err_due_to_loss_err_rw * prev_frob_norm_x_rw,
                    dim=-1,
                )
                total_wgrad_error = (
                    total_wgrad_error + prev_layer_wgrad_error.detach().cpu()
                )
                if debug:
                    if prev_key not in detailed_wgrad_error:
                        detailed_wgrad_error[prev_key] = prev_layer_wgrad_error.detach().cpu()
                    else:
                        detailed_wgrad_error[prev_key] += prev_layer_wgrad_error.detach().cpu()
                wgrad_baseline_frob_norm = preloaded_wgrad_frob_norm[(prev_key, r)]
                wgrad_baseline_frob_norm_rw = preloaded_wgrad_frob_norm_rw[
                    (prev_key, r)
                ]
                prev_layer_wgrad_error_colwise = (
                    prev_layer_wgrad_error[:, :, :, None]
                    / wgrad_baseline_frob_norm
                    * wgrad_baseline_frob_norm_rw[None, None, None, :]
                )
                prev_layer_w_error = (
                    frob_norm(
                        prev_layer_wgrad_error_colwise
                        * meta_list[r][prev_key]["wgrad2weight_err_frac"],
                        dim=-1,
                    )
                    * clip_coef
                    / prev_frob_norm_w  # normalize by the frob_norm of w
                )
                total_w_error = total_w_error + prev_layer_w_error
                if debug:
                    if prev_key not in detailed_w_error:
                        detailed_w_error[prev_key] = prev_layer_w_error
                    else:
                        detailed_w_error[prev_key] += prev_layer_w_error

        # for following layers, we need to consider the error due to quantization in the fwd pass
        # process from last layer to the current layer
        ygrad_factor = 1.0
        for ff_layer_idx in range(num_layers - 1, layer_idx - 1, -1):
            ff_layer_types = layer_types
            if ff_layer_idx == layer_idx:
                if layer_type == "self_attn.q_proj":
                    ff_layer_types = layer_types[1:]  # k, v, o, etc.
                elif layer_type == "self_attn.k_proj":
                    ff_layer_types = layer_types[:1]  # q
                    ff_layer_types.extend(layer_types[2:])  # v, 0, etc.
                elif layer_type == "self_attn.v_proj":
                    ff_layer_types = layer_types[:2]  # q, k
                    ff_layer_types.extend(layer_types[3:])  # o, etc.
                else:
                    ff_layer_types = layer_types[type_i + 1 :]
            for ff_layer_type in ff_layer_types:
                # estimate ||dY/dX|| = ||dL/dX|| / ||dL/dY|| * sqrt(K)
                # where K is the col size of dL/dY, X is the current layer's input, Y is the following layer's input
                ff_key = f"{ff_layer_idx}.{ff_layer_type}"
                (
                    ff_frob_norm_x_rw,
                    ff_frob_norm_w,
                    _,  # ff_frob_norm_y,
                    ff_frob_norm_ygrad,
                    _,  # ff_frob_norm_xgrad,
                    _,
                ) = meta_list[r][ff_key]["frob_norm"]
                ff_M = meta_list[r][ff_key]["M"]
                # calculate ||Y'-Y|| / ||X-X'||
                dYdX_frob_norm_div_sqrt_numel = frob_norm(
                    ff_frob_norm_x_rw
                ) / frob_norm(frob_norm_x_rw)
                # ff's input error due to quantization of cur_layer
                x_err_due_to_fwd_err = dYdX_frob_norm_div_sqrt_numel * x_err
                ygrad_ff_layer_div_ygrad_cur_layer = (
                    noise_diff_dict[ff_key][r] / noise_diff_dict[key][r]
                )
                # becasue of residual connection, there is an exponential factor for ygrads
                # max_ygrad_factor = 1.0
                # ff_layer_type_idx = layer_types.index(ff_layer_type)
                # distance_frac = (
                #     (num_layers - ff_layer_idx) * 2 + ff_layer_type_idx // 4
                # ) / (num_layers * 2)
                # ygrad_factor = math.pow(max_ygrad_factor, distance_frac)
                # ff's input error due to quantization of cur_layer
                ygrad_err_due_to_loss_err = (
                    cur_ygrad_err * ygrad_ff_layer_div_ygrad_cur_layer #* ygrad_factor
                )
                ff_ygrad_err = ygrad_err_due_to_loss_err
                if debug:
                    if ff_key not in detailed_ygrad_error:
                        detailed_ygrad_error[ff_key] = ff_ygrad_err
                    else:
                        detailed_ygrad_error[ff_key] += ff_ygrad_err
                # the error of wgrad due to ff's ygrad error
                ygrad_baseline_frob_norm = preloaded_ygrad_frob_norm[(ff_key, r)]
                ygrad_baseline_frob_norm_rw = preloaded_ygrad_frob_norm_rw[(ff_key, r)]
                ff_ygrad_err_rw = (
                    ff_ygrad_err[:, :, :, None]
                    / ygrad_baseline_frob_norm
                    * ygrad_baseline_frob_norm_rw[None, None, None, :]
                )
                ff_layer_wgrad_error_due_to_ygrad = frob_norm(
                    ff_ygrad_err_rw * ff_frob_norm_x_rw,
                    dim=-1,
                )
                # the error of wgrad due to ff's x error
                ff_layer_wgrad_error_due_to_x = (
                    ff_frob_norm_ygrad * x_err_due_to_fwd_err / math.sqrt(ff_M)
                )
                # ff_layer_wgrad_error = ff_layer_wgrad_error_due_to_ygrad
                ff_layer_wgrad_error = torch.sqrt(
                    ff_layer_wgrad_error_due_to_ygrad.pow(2)
                    + ff_layer_wgrad_error_due_to_x.pow(2)
                )
                total_wgrad_error = total_wgrad_error + ff_layer_wgrad_error
                if debug:
                    if ff_key not in detailed_wgrad_error:
                        detailed_wgrad_error[ff_key] = ff_layer_wgrad_error
                    else:
                        detailed_wgrad_error[ff_key] += ff_layer_wgrad_error
                wgrad_baseline_frob_norm = preloaded_wgrad_frob_norm[(ff_key, r)]
                wgrad_baseline_frob_norm_rw = preloaded_wgrad_frob_norm_rw[(ff_key, r)]
                ff_layer_wgrad_error_colwise = (
                    ff_layer_wgrad_error[:, :, :, None]
                    / wgrad_baseline_frob_norm
                    * wgrad_baseline_frob_norm_rw[None, None, None, :]
                )
                ff_w_error = (
                    frob_norm(
                        ff_layer_wgrad_error_colwise
                        * meta_list[r][ff_key]["wgrad2weight_err_frac"],
                        dim=-1,
                    )
                    * clip_coef
                    / ff_frob_norm_w  # normalize by the frob_norm of w
                )
                total_w_error = total_w_error + ff_w_error
                if debug:
                    if ff_key not in detailed_w_error:
                        detailed_w_error[ff_key] = ff_w_error
                    else:
                        detailed_w_error[ff_key] += ff_w_error
    assert not torch.isnan(
        total_wgrad_error
    ).any(), "total_wgrad_error contains NaN values!"
    assert not torch.isnan(total_w_error).any(), "total_w_error contains NaN values!"
    x_fpx_configs, w_fpx_configs, ygrad_fpx_configs = meta_list[r][key]["fpx_configs"]
    total_wgrad_error = (
        total_wgrad_error
        + torch.zeros(
            (len(x_fpx_configs), len(w_fpx_configs), len(ygrad_fpx_configs)),
            device="cpu",
        )
    ).flatten()  # adjust size to match the shape of total_loss_error_dict
    total_w_error = (
        total_w_error
        + torch.zeros(
            (len(x_fpx_configs), len(w_fpx_configs), len(ygrad_fpx_configs)),
            device="cpu",
        )
    ).flatten()
    cleaned_total_wgrad_error = []
    cleaned_total_w_error = []
    cartesian_product_list = []
    for combined_idx, config_combination in enumerate(itertools.product(*meta_list[r][key]["fpx_configs"])):
        # make sure all config_combination has the same bits, if not, skip
        if len(set([config.bits for config in config_combination])) != 1:
            continue
        cartesian_product_list.append(config_combination)
        cleaned_total_wgrad_error.append(total_wgrad_error[combined_idx])
        cleaned_total_w_error.append(total_w_error[combined_idx])
    cleaned_total_wgrad_error = (
        torch.stack(cleaned_total_wgrad_error, dim=0) / num_ranks
    )
    cleaned_total_w_error = torch.stack(cleaned_total_w_error, dim=0) / num_ranks
    
    if debug:
        for k in detailed_w_error.keys():
            cleaned_detail_w_error = []
            cleaned_detail_wgrad_error = []
            cleaned_detail_ygrad_error = []
            detailed_w_error[k] = (
                detailed_w_error[k]
                + torch.zeros(
                    (len(x_fpx_configs), len(w_fpx_configs), len(ygrad_fpx_configs)),
                    device="cpu",
                )
            ).flatten()
            detailed_wgrad_error[k] = (
                detailed_wgrad_error[k]
                + torch.zeros(
                    (len(x_fpx_configs), len(w_fpx_configs), len(ygrad_fpx_configs)),
                    device="cpu",
                )
            ).flatten()
            detailed_ygrad_error[k] = (
                detailed_ygrad_error[k]
                + torch.zeros(
                    (len(x_fpx_configs), len(w_fpx_configs), len(ygrad_fpx_configs)),
                    device="cpu",
                )
            ).flatten()
            combined_idx = 0
            for combined_idx, config_combination in enumerate(itertools.product(*meta_list[r][key]["fpx_configs"])):
                # make sure all config_combination has the same bits, if not, skip
                if len(set([config.bits for config in config_combination])) != 1:
                    continue
                cleaned_detail_w_error.append(detailed_w_error[k][combined_idx])
                cleaned_detail_wgrad_error.append(detailed_wgrad_error[k][combined_idx])
                cleaned_detail_ygrad_error.append(detailed_ygrad_error[k][combined_idx])
            detailed_w_error[k] = torch.tensor(cleaned_detail_w_error) / num_ranks
            detailed_wgrad_error[k] = torch.tensor(cleaned_detail_wgrad_error) / num_ranks
            detailed_ygrad_error[k] = torch.tensor(cleaned_detail_ygrad_error) / num_ranks
        return cleaned_total_wgrad_error, cleaned_total_w_error, cartesian_product_list, detailed_w_error, detailed_wgrad_error, detailed_ygrad_error


    return cleaned_total_wgrad_error, cleaned_total_w_error, cartesian_product_list


def process_layer_fast(
    layer_types,
    meta_list,
    overall_fwd_loss_err_meta,
    noise_diff_dict,
    ygrad2loss_frac,
    save_grad_dir_bwd,
    num_ranks,
    num_layers,
    clip_coef,
    debug=False,
):
    all_keys = [
        f"{layer_idx}.{layer_type}"
        for layer_idx in range(num_layers)
        for layer_type in layer_types
    ]

    # Preload all baseline data
    (
        preloaded_ygrad_frob_norm,
        preloaded_wgrad_frob_norm,
        preloaded_ygrad_frob_norm_rw,
        preloaded_wgrad_frob_norm_rw,
    ) = preload_baselines(save_grad_dir_bwd, all_keys, num_ranks)

    results = [None] * len(all_keys)
    for i, key in tqdm(
        enumerate(all_keys), total=len(all_keys), desc="Processing layers"
    ):
        results[i] = process_key(
            key=key,
            layer_types=layer_types,
            meta_list=meta_list,
            overall_fwd_loss_err_meta=overall_fwd_loss_err_meta,
            noise_diff_dict=noise_diff_dict,
            ygrad2loss_frac=ygrad2loss_frac,
            num_ranks=num_ranks,
            num_layers=num_layers,
            clip_coef=clip_coef,
            preloaded_ygrad_frob_norm=preloaded_ygrad_frob_norm,
            preloaded_wgrad_frob_norm=preloaded_wgrad_frob_norm,
            preloaded_ygrad_frob_norm_rw=preloaded_ygrad_frob_norm_rw,
            preloaded_wgrad_frob_norm_rw=preloaded_wgrad_frob_norm_rw,
            debug=debug,
        )
    # exit()

    # aggregate results
    total_wgrad_error_dict = {}
    total_w_error_dict = {}
    total_cartesian_product_list = []
    if debug:
        detailed_w_error_dict = {}
        detailed_wgrad_error_dict = {}
        detailed_ygrad_error_dict = {}
        for key, (total_wgrad_error, total_w_error, cartesian_product_list, detailed_w_error, detailed_wgrad_error, detailed_ygrad_error) in zip(
            all_keys, results
        ):
            total_wgrad_error_dict[key] = total_wgrad_error
            total_w_error_dict[key] = total_w_error
            total_cartesian_product_list = cartesian_product_list
            detailed_w_error_dict[key] = detailed_w_error
            detailed_wgrad_error_dict[key] = detailed_wgrad_error
            detailed_ygrad_error_dict[key] = detailed_ygrad_error

        torch.save(detailed_wgrad_error_dict, "/home/panyj/llm/QuantFramework/analysis/stats/est_detailed_wgrad_error_dict.pt")
        torch.save(detailed_ygrad_error_dict, "/home/panyj/llm/QuantFramework/analysis/stats/est_detailed_ygrad_error_dict.pt")
        torch.save(detailed_w_error_dict, "/home/panyj/llm/QuantFramework/analysis/stats/est_detailed_w_error_dict.pt")
        
    else:
        for key, (total_wgrad_error, total_w_error, cartesian_product_list) in zip(
            all_keys, results
        ):
            total_wgrad_error_dict[key] = total_wgrad_error
            total_w_error_dict[key] = total_w_error
            total_cartesian_product_list = cartesian_product_list

    return total_wgrad_error_dict, total_w_error_dict, total_cartesian_product_list


def process_bwd_err(
    num_layers,
    layer_types,
    num_ranks,
    add_noise_num,
    step,
    save_grad_dir_bwd,
    save_grad_dir_fwd,
    meta_dir_path,
    noise_diff_dict_path,
    overall_fwd_loss_err_meta,
    save_w_err_dict_path=None,
    max_grad_norm=None,
):
    if os.path.exists(save_w_err_dict_path):
        total_w_error_dict = torch.load(
            save_w_err_dict_path, map_location="cpu", weights_only=False
        )
        # get the loss difference from trainer_state.json
        with open(f"{save_grad_dir_fwd}/0/trainer_state.json", "r") as f:
            log_history = json.load(f)["log_history"]
        baseline_loss = 0
        for log in log_history:
            if log["step"] == step:
                baseline_loss = log["loss"]
                break
        return total_w_error_dict, baseline_loss
    os.makedirs(meta_dir_path, exist_ok=True)

    print("Processing process_noise_diff_dict")
    # get the difference of gradients when adding noise
    noise_diff_dict = process_noise_diff_dict(
        noise_diff_dict_path,
        save_grad_dir_bwd,
        num_layers,
        layer_types,
        num_ranks,
        add_noise_num,
    )

    print("Processing process_loss2ygrad_frac")
    ygrad2loss_frac, baseline_loss = process_loss2ygrad_frac(
        save_grad_dir_fwd,
        num_layers,
        layer_types,
        num_ranks,
        add_noise_num,
        step,
    )

    clip_coef = process_grad_norm_clip_coef(meta_dir_path, max_grad_norm, step)

    # get fwd_loss_error from meta files
    meta_list = []
    for r in range(num_ranks):
        file_path = os.path.join(meta_dir_path, f"r{r}_s{step}.pt")
        cur_meta = torch.load(file_path, weights_only=False, map_location="cpu")
        meta_list.append(cur_meta)

    print("Processing layers")
    (total_wgrad_error_dict, total_w_error_dict, total_cartesian_product_list) = (
        process_layer_fast(
            layer_types,
            meta_list,
            overall_fwd_loss_err_meta,
            noise_diff_dict,
            ygrad2loss_frac,
            save_grad_dir_bwd,
            num_ranks,
            num_layers,
            clip_coef,
        )
    )

    # for layer_idx in range(num_layers):
    #     for layer_type in layer_types:
    #         k = f"{layer_idx}.{layer_type}"
    #         print(
    #             f"{k} total_wgrad_error={total_wgrad_error_dict[k][1]:.4f}, total_w_error={total_w_error_dict[k][1]:.4e}"
    #         )
    total_w_error_dict["fpx_configs"] = total_cartesian_product_list
    torch.save(total_w_error_dict, save_w_err_dict_path)
    return total_w_error_dict, baseline_loss
