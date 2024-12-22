import argparse
import os
import sys

# add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Any, Dict, List

import torch
from quant_framework.fpx.estimate_error_utils import (
    get_combined_fpx_configs_and_err,
    get_best_fwd_fpx_configs_given_loss_budget,
    get_best_fwd_fpx_configs_given_efficiency_budget,
    get_random_fpx_configs,
    # get_specified_fpx_configs,
)


def combine_meta(meta_list: List[Dict[str, Any]]):
    combined_meta = {}
    for meta in meta_list:
        for k, v in meta.items():
            if k not in combined_meta:
                combined_meta[k] = v
            else:
                for k_key in v.keys():
                    if k_key == "fwd_loss_err":
                        fwd_loss_err = combined_meta[k][k_key]
                        fwd_loss_err = [
                            err + v[k_key][i] for i, err in enumerate(fwd_loss_err)
                        ]
                        combined_meta[k][k_key] = fwd_loss_err

    # finally, avrage the combined meta
    for k, v in combined_meta.items():
        for k_key in v.keys():
            if k_key == "fwd_loss_err":
                fwd_loss_err = combined_meta[k][k_key]
                combined_meta[k][k_key] = [err / len(meta_list) for err in fwd_loss_err]

    # get combined_fpx_configs
    final_meta = {}
    for k, v in combined_meta.items():
        final_meta[k] = {}
        final_meta[k]["fpx_configs"], final_meta[k]["fwd_loss_err"] = (
            get_combined_fpx_configs_and_err(
                v["fpx_configs"][:2], v["fwd_loss_err"][:2]
            )
        )
        for k_key in v.keys():
            if k_key == "fpx_configs" or k_key == "fwd_loss_err":
                continue
            else:
                final_meta[k][k_key] = v[k_key]

    return final_meta


if __name__ == "__main__":

    # Create an ArgumentParser object
    parser = argparse.ArgumentParser(description="Generate fpx configs.")

    # Defining arguments
    parser.add_argument(
        "--fp4_layer_type",
        nargs="*",
        type=str,
        default=[],
        help="List of layer types that use fp4(default: empty list)",
    )
    parser.add_argument(
        "--fp4_layer_id",
        nargs="*",
        type=int,
        default=[],
        help="List of layer ids that use fp4 (default: empty list)",
    )
    parser.add_argument(
        "--loss_budget",
        type=float,
        default=None,
        help="max (loss error / baseline loss) allowed (default: None)",
    )
    parser.add_argument(
        "--efficiency_saving",
        type=float,
        default=None,
        help="target efficiency saving, representing fraction of gemms using fp4 instead of fp8 (default: 0.0)",
    )
    parser.add_argument(
        "--num_random",
        type=int,
        default=5,
        help="Optional integer representing number of random samples (default: 5)",
    )
    parser.add_argument(
        "--random_seed",
        type=int,
        default=0,
        help="Optional integer representing random seed (default: 0)",
    )

    # Parse the arguments
    args = parser.parse_args()

    # Validating arguments based on conditions
    if args.loss_budget is not None and args.loss_budget != 0:
        if len(args.fp4_layer_type) > 0 or len(args.fp4_layer_id) > 0:
            print(
                "Error: If loss_budget is not 0, fp4_layer_type and fp4_layer_id must be empty."
            )
            sys.exit(1)

    # parent_dir_path = "/data3/panyj/llm_output/llama3_1b_est_err_1k"
    parent_dir_path = "/data3/panyj/llm_output/llama3_1b_1k/est_err_1k_deoutlier"
    meta_dir_path = os.path.join(parent_dir_path, "loss_error_meta")
    meta_list = []
    for file in os.listdir(meta_dir_path):
        if file.endswith(".pt") and file != "noise_diff_dict.pt":
            file_path = os.path.join(meta_dir_path, file)
            cur_meta = torch.load(file_path, weights_only=False, map_location="cpu")
            meta_list.append(cur_meta)

    overall_meta = combine_meta(meta_list)
    # print(overall_meta)

    if len(args.fp4_layer_type) > 0 or len(args.fp4_layer_id) > 0:
        fpx_config, effi_saving, estimate_err = get_specified_fpx_configs(
            overall_meta,
            fp4_layer_type=args.fp4_layer_type,
            fp4_layer_id=args.fp4_layer_id,
        )
        print(
            f"fp4_layer_type={args.fp4_layer_type}, fp4_layer_id={args.fp4_layer_id}, efficiency_saving: {effi_saving}, estimate_loss_error: {estimate_err}"
        )
        fpx_config["efficiency_saving"] = effi_saving
        fpx_config["estimate_loss_error"] = estimate_err
        skip_layers = ",".join(
            [*args.fp4_layer_type, *[str(i) for i in args.fp4_layer_id]]
        )
        save_dir = f"{parent_dir_path}/fpx_configs/fix/"
        os.makedirs(save_dir, exist_ok=True)
        file_name = f"fp4_{skip_layers}.pt"
        torch.save(
            fpx_config,
            os.path.join(save_dir, file_name),
        )

    if args.loss_budget is not None:
        loss_budget = args.loss_budget
        print(f"loss_budget: {loss_budget}")
        save_dir = f"{parent_dir_path}/fpx_configs/loss_budget/{loss_budget}"
        os.makedirs(save_dir, exist_ok=True)
        best_fpx_config, loss_overall, best_efficiency_saving = (
            get_best_fwd_fpx_configs_given_loss_budget(overall_meta, loss_budget)
        )
        best_fpx_config["efficiency_saving"] = best_efficiency_saving
        best_fpx_config["estimate_loss_error"] = loss_overall.item()
        torch.save(
            best_fpx_config,
            os.path.join(save_dir, f"best.pt"),
        )
        print(
            f"best    , efficiency_saving: {best_efficiency_saving:.4f}, estimate_loss_error: {loss_overall:.4f}"
        )

        for i in range(args.num_random):
            # get 5 random configs
            random_fpx_config, random_efficiency_saving, estimate_loss_error = (
                get_random_fpx_configs(
                    overall_meta,
                    target_efficiency_saving=best_efficiency_saving,
                    seed=args.random_seed + i,
                )
            )
            random_fpx_config["efficiency_saving"] = random_efficiency_saving
            random_fpx_config["estimate_loss_error"] = estimate_loss_error.item()
            # print(
            #     f"random_efficiency_saving: {random_efficiency_saving}, , estimate_loss_error: {estimate_loss_error}, random_fpx_config={random_fpx_config}"
            # )
            print(
                f"random {i}, efficiency_saving: {random_efficiency_saving}, estimate_loss_error: {estimate_loss_error:.4f}"
            )
            torch.save(
                random_fpx_config,
                os.path.join(save_dir, f"random_{i}.pt"),
            )

    if args.efficiency_saving is not None:
        target_efficiency_saving = args.efficiency_saving
        print(f"target_efficiency_saving: {target_efficiency_saving}")
        save_dir = f"{parent_dir_path}/fpx_configs/efficiency_saving/{target_efficiency_saving}"
        os.makedirs(save_dir, exist_ok=True)
        best_fpx_config, best_loss_overall, best_efficiency_saving = (
            get_best_fwd_fpx_configs_given_efficiency_budget(
                overall_meta, target_efficiency_saving
            )
        )
        best_fpx_config["efficiency_saving"] = best_efficiency_saving
        best_fpx_config["estimate_loss_error"] = best_loss_overall
        torch.save(
            best_fpx_config,
            os.path.join(save_dir, f"best.pt"),
        )
        print(
            f"best    , efficiency_saving: {best_efficiency_saving:.4f}, estimate_loss_error: {best_loss_overall:.4f}"
        )

        for i in range(args.num_random):
            # get 5 random configs
            random_fpx_config, random_efficiency_saving, estimate_loss_error = (
                get_random_fpx_configs(
                    overall_meta,
                    target_efficiency_saving=target_efficiency_saving,
                    seed=args.random_seed + i,
                )
            )
            random_fpx_config["efficiency_saving"] = random_efficiency_saving
            random_fpx_config["estimate_loss_error"] = estimate_loss_error
            print(
                f"random {i}, efficiency_saving: {random_efficiency_saving:.4f}, estimate_loss_error: {estimate_loss_error:.4f}"
            )
            torch.save(
                random_fpx_config,
                os.path.join(save_dir, f"random_{i}.pt"),
            )
