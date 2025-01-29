import argparse
import json
import os
import sys

# add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Any, Dict, List

import torch
from quant_framework.fpx.estimate_error_utils import (
    get_combined_fpx_configs_and_err,
    get_best_fpx_configs_given_efficiency_budget,
    get_random_fpx_configs,
    get_best_fpx_configs_rank_by_key_given_efficiency_budget,
    fpx_configs_ids_or_types,
)
from quant_framework.fpx.process_bwd_err_utils import process_bwd_err

# # modify the following configs if needed
# num_layers = 16
# layer_types = [
#     "self_attn.q_proj",
#     "self_attn.k_proj",
#     "self_attn.v_proj",
#     "self_attn.o_proj",
#     "mlp.gate_proj",
#     "mlp.up_proj",
#     "mlp.down_proj",
# ]
# num_ranks = 1
# add_noise_num = 3
# max_grad_norm = 1.0
# step = 1001
# save_grad_dir = os.environ.get(
#     "SAVE_GRAD_DIR", "/data3/panyj/llm_output/stats/gradient"
# )
# save_grad_dir_bwd = f"{save_grad_dir}/bwd_15.mlp.down_proj"
# save_grad_dir_fwd = f"{save_grad_dir}/fwd_15.mlp.down_proj"

# meta_parent_dir_path = "/data3/panyj/llm_output/llama3_1b_1k/est_err_1k_deoutlier"
# meta_dir_path = f"{meta_parent_dir_path}/loss_error_meta"
# # get the difference of gradients when adding noise
# noise_diff_dict_path = f"{save_grad_dir_bwd}/noise_ygrad_diff_dict_0.05.pt"
# save_w_err_dict_path = f"{meta_dir_path}/w_err_dict.pt"


def get_layer_names(num_layers: int, layer_types: List[str]) -> List[str]:
    layer_names = []
    for i in range(num_layers):
        for layer_type in layer_types:
            layer_names.append(f"{i}.{layer_type}")
    return layer_names


def combine_meta(meta_list: List[Dict[str, Any]]):
    combined_meta = {}
    k_keys_roi = [
        "fwd_loss_err",
        "fpx_configs",
        "M",
        "N",
        "K",
        "fwd_quant_error",
        "bwd_quant_err",
        "relative_quant_error",
    ]
    for meta in meta_list:
        for k, v in meta.items():
            if k not in combined_meta:
                combined_meta[k] = v
                # for k_key in v.keys(), pop out the keys that are not in k_keys_roi
                if isinstance(v, dict):
                    for k_key in list(v.keys()):
                        if k_key not in k_keys_roi:
                            v.pop(k_key)
            else:
                for k_key in v.keys():
                    if k_key in [
                        "fwd_loss_err",
                        "fwd_quant_error",
                        "bwd_quant_err",
                        "relative_quant_error",
                    ]:
                        fwd_loss_err = combined_meta[k][k_key]
                        fwd_loss_err = [
                            err + v[k_key][i] for i, err in enumerate(fwd_loss_err)
                        ]
                        combined_meta[k][k_key] = fwd_loss_err

    # finally, avrage the combined meta
    for k, v in combined_meta.items():
        for k_key in v.keys():
            if k_key in [
                "fwd_loss_err",
                "fwd_quant_error",
                "bwd_quant_err",
                "relative_quant_error",
            ]:
                fwd_loss_err = combined_meta[k][k_key]
                combined_meta[k][k_key] = [err / len(meta_list) for err in fwd_loss_err]
    # print(combined_meta)
    # get combined_fpx_configs
    final_meta = {}
    for k, v in combined_meta.items():
        final_meta[k] = {}
        final_meta[k]["fpx_configs"], final_meta[k]["fwd_loss_err"] = (
            get_combined_fpx_configs_and_err(v["fpx_configs"], v["fwd_loss_err"])
        )
        _, final_meta[k]["quant_err"] = get_combined_fpx_configs_and_err(
            v["fpx_configs"],
            [v["fwd_quant_error"][0], v["fwd_quant_error"][1], v["bwd_quant_err"]],
        )
        _, final_meta[k]["relative_quant_error"] = get_combined_fpx_configs_and_err(
            v["fpx_configs"],
            v["relative_quant_error"],
        )
        for k_key in v.keys():
            if k_key in [
                "fpx_configs",
                "fwd_loss_err",
                "fwd_quant_error",
                "bwd_quant_err",
                "relative_quant_error",
            ]:
                continue
            else:
                final_meta[k][k_key] = v[k_key]

    return final_meta


if __name__ == "__main__":

    # Create an ArgumentParser object
    parser = argparse.ArgumentParser(description="Generate fpx configs.")

    # Defining arguments
    parser.add_argument("--config_file", type=str, help="Path to the config json file")
    parser.add_argument(
        "--efficiency_saving",
        type=float,
        default=None,
        help="target efficiency saving, representing fraction of gemms using fp4 instead of fp8 (default: 0.0)",
    )
    parser.add_argument(
        "--random_seed",
        type=int,
        default=0,
        help="Optional integer representing random seed (default: 0)",
    )
    parser.add_argument(
        "--layer_ids",
        nargs="+",
        default=None,
        help="List of layer ids to use fp4_e2m1",
    )
    parser.add_argument(
        "--layer_types",
        nargs="+",
        default=None,
        help="List of layer types to use fp4_e2m1",
    )
    parser.add_argument(
        "--pp",
        type=int,
        default=1,
        help="pipeline parallelism size, only work for best_fpx_configs now (default: 1)",
    )

    # Parse the arguments
    args = parser.parse_args()

    # load json config file
    with open(args.config_file, "r") as f:
        config = json.load(f)
    num_layers = config["num_layers"]
    layer_types = config["layer_types"]
    num_ranks = config["num_ranks"]
    add_noise_num = config["add_noise_num"]
    max_grad_norm = config["max_grad_norm"]
    step = config["collect_stats_max_steps"]
    save_grad_dir = config["save_grad_dir"]
    meta_parent_dir_path = config["meta_parent_dir_path"]
    num_random = config["num_random"]

    last_layer_key = f"{num_layers - 1}.{layer_types[-1]}"
    save_grad_dir_bwd = f"{save_grad_dir}/bwd_{last_layer_key}"
    save_grad_dir_fwd = f"{save_grad_dir}/fwd_{last_layer_key}"

    meta_dir_path = f"{meta_parent_dir_path}/loss_error_meta"
    noise_diff_dict_path = f"{save_grad_dir_bwd}/noise_ygrad_diff_dict.pt"
    save_w_err_dict_path = f"{meta_dir_path}/w_err_dict.pt"

    meta_list = []
    for r in range(num_ranks):
        file_path = os.path.join(meta_dir_path, f"r{r}_s{step}.pt")
        cur_meta = torch.load(file_path, weights_only=False, map_location="cpu")
        meta_list.append(cur_meta)

    overall_fwd_loss_err_meta = combine_meta(meta_list)

    if args.efficiency_saving is not None:
        target_efficiency_saving = args.efficiency_saving
        print(f"target_efficiency_saving: {target_efficiency_saving}")
        save_dir = f"{meta_parent_dir_path}/fpx_configs/efficiency_saving/{target_efficiency_saving}"
        os.makedirs(save_dir, exist_ok=True)

        # process bwd errors (no need to process fwd errors since they are already processed)
        bwd_w_err_dict, baseline_loss = process_bwd_err(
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
            save_w_err_dict_path=save_w_err_dict_path,
            max_grad_norm=max_grad_norm,
        )
        layer_names = get_layer_names(num_layers, layer_types)
        best_fpx_config, best_err_overall, best_efficiency_saving = (
            get_best_fpx_configs_given_efficiency_budget(
                overall_fwd_loss_err_meta,
                bwd_w_err_dict,
                layer_names,
                baseline_loss,
                num_layers,
                target_efficiency_saving,
                pp_size=args.pp,
            )
        )
        best_fpx_config["efficiency_saving"] = best_efficiency_saving
        best_fpx_config["estimate_loss_error"] = best_err_overall
        if args.pp == 1:
            save_path = os.path.join(save_dir, f"best.pt")
        else:
            save_path = os.path.join(save_dir, f"best_pp_{args.pp}.pt")
        torch.save(
            best_fpx_config,
            save_path,
        )
        print(
            f"best     , efficiency_saving: {best_efficiency_saving:.4f}, estimate_error: {best_err_overall:.4f}, pp_size: {args.pp}"
        )

        # minimize quant_err given efficiency budget
        (
            best_quant_err_fpx_config,
            best_quant_err_est_err,
            best_quant_err_efficiency_saving,
        ) = get_best_fpx_configs_rank_by_key_given_efficiency_budget(
            overall_fwd_loss_err_meta,
            bwd_w_err_dict,
            layer_names,
            rank_by_key="quant_err",
            baseline_loss=baseline_loss,
            minimize_key=True,
            efficiency_budget=target_efficiency_saving,
        )
        best_quant_err_fpx_config["efficiency_saving"] = (
            best_quant_err_efficiency_saving
        )
        best_quant_err_fpx_config["estimate_loss_error"] = best_quant_err_est_err
        torch.save(
            best_quant_err_fpx_config,
            os.path.join(save_dir, f"best_quant_err.pt"),
        )
        print(
            f"quant_err, efficiency_saving: {best_quant_err_efficiency_saving:.4f}, estimate_error: {best_quant_err_est_err:.4f}"
        )

        # minimize rel_quant_err given efficiency budget
        (
            best_rel_quant_err_fpx_config,
            best_rel_quant_err_est_err,
            best_rel_quant_err_efficiency_saving,
        ) = get_best_fpx_configs_rank_by_key_given_efficiency_budget(
            overall_fwd_loss_err_meta,
            bwd_w_err_dict,
            layer_names,
            rank_by_key="relative_quant_error",
            baseline_loss=baseline_loss,
            minimize_key=True,
            efficiency_budget=target_efficiency_saving,
        )
        best_rel_quant_err_fpx_config["efficiency_saving"] = (
            best_rel_quant_err_efficiency_saving
        )
        best_rel_quant_err_fpx_config["estimate_loss_error"] = (
            best_rel_quant_err_est_err
        )
        torch.save(
            best_rel_quant_err_fpx_config,
            os.path.join(save_dir, f"best_rel_quant_err.pt"),
        )
        print(
            f"rel_q_err, efficiency_saving: {best_rel_quant_err_efficiency_saving:.4f}, estimate_error: {best_rel_quant_err_est_err:.4f}"
        )

        for i in range(num_random):
            # get 5 random configs
            random_fpx_config, random_efficiency_saving, estimate_loss_error = (
                get_random_fpx_configs(
                    overall_fwd_loss_err_meta,
                    layer_names,
                    baseline_loss=baseline_loss,
                    target_efficiency_saving=target_efficiency_saving,
                    seed=args.random_seed + i,
                    bwd_w_err_dict=bwd_w_err_dict,
                )
            )
            random_fpx_config["efficiency_saving"] = random_efficiency_saving
            random_fpx_config["estimate_loss_error"] = estimate_loss_error
            print(
                f"random {i} , efficiency_saving: {random_efficiency_saving:.4f}, estimate_error: {estimate_loss_error:.4f}"
            )
            torch.save(
                random_fpx_config,
                os.path.join(save_dir, f"random_{i}.pt"),
            )

    if args.layer_ids is not None or args.layer_types is not None:
        assert (
            args.layer_ids is not None or args.layer_types is not None
        ), "either layer_ids or layer_types should be provided"
        save_dir = f"{meta_parent_dir_path}/fpx_configs/empirical"
        os.makedirs(save_dir, exist_ok=True)
        layer_names = get_layer_names(num_layers, layer_types)
        layer_ids = (
            [int(layer_id) for layer_id in args.layer_ids] if args.layer_ids else None
        )
        layer_types = args.layer_types
        fpx_config, effi_saving, estimate_loss_error = fpx_configs_ids_or_types(
            overall_fwd_loss_err_meta,
            layer_names,
            layer_ids,
            layer_types,
        )
        fpx_config["efficiency_saving"] = effi_saving
        fpx_config["estimate_loss_error"] = estimate_loss_error
        print(
            f"layer_ids, efficiency_saving: {effi_saving:.4f}, estimate_error: {estimate_loss_error:.4f}"
        )
        layer_ids_str = ",".join(args.layer_ids) if args.layer_ids else None
        layer_types_str = ",".join(args.layer_types) if args.layer_types else None
        name = (
            f"layer_ids_{layer_ids_str}"
            if layer_ids_str is not None
            else f"layer_types_{layer_types_str}"
        )
        torch.save(
            fpx_config,
            os.path.join(
                save_dir,
                f"{name}.pt",
            ),
        )
