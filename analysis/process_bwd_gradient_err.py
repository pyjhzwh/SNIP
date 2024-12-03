import math
import json
import os
import sys
import itertools
import torch

# add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quant_framework.fpx.estimate_error_utils import frob_norm

save_grad_dir = os.environ.get(
    "SAVE_GRAD_DIR", "/data3/panyj/llm_output/stats/gradient"
)

num_layers = 16
layer_types = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
]
num_ranks = 1
add_noise_num = 3
max_grad_norm = 1.0
step = 1001

meta_dir_path = "/data3/panyj/llm_output/llama3_1b_1k/est_err_1k_bwd/loss_error_meta"

# get the difference of gradients when adding noise
noise_diff_dict_path = f"{meta_dir_path}/noise_diff_dict.pt"
if os.path.exists(noise_diff_dict_path):
    noise_diff_dict = torch.load(noise_diff_dict_path)
else:
    noise_diff_dict = {}
    for layer_idx in range(num_layers):
        for layer_type in layer_types:
            key = f"{layer_idx}.{layer_type}"
            noise_diff_dict[key] = [[[] for _ in range(num_ranks)] for _ in range(2)]
            for r in range(num_ranks):
                for i, grad_name in enumerate(["xgrad", "wgrad"]):
                    total_frob_grad_diff = 0
                    baseline_grad = torch.load(
                        f"{save_grad_dir}/0/{key}.{grad_name}.r_{r}.pt",
                        map_location="cpu",
                    ).to(torch.float32)
                    for add_noise in range(1, 1 + add_noise_num):
                        noised_grad = torch.load(
                            f"{save_grad_dir}/{add_noise}/{key}.{grad_name}.r_{r}.pt",
                            map_location="cpu",
                        ).to(torch.float32)
                        frob_grad_diff = frob_norm(baseline_grad - noised_grad)
                        total_frob_grad_diff += frob_grad_diff.pow(2)
                    total_wgrad_error_dict = math.sqrt(
                        total_frob_grad_diff / add_noise_num
                    )
                    # keep track of every rank's error
                    noise_diff_dict[key][i][r] = total_wgrad_error_dict
    torch.save(noise_diff_dict, noise_diff_dict_path)

# print(noise_diff_dict)
meta_list = []
for file in os.listdir(meta_dir_path):
    # and file is not "noise_diff_dict.pt":
    if file.endswith(".pt") and file != "noise_diff_dict.pt":
        file_path = os.path.join(meta_dir_path, file)
        cur_meta = torch.load(file_path, weights_only=False, map_location="cpu")
        meta_list.append(cur_meta)

# get grad_norm, compute the clip_coef
clip_coef = 1.0
training_log_path = f"{meta_dir_path}/../trainer_state.json"
total_grad_norm = 0
with open(training_log_path, "r") as f:
    training_log = json.load(f)
    if "log_history" in training_log.keys():
        log_history = training_log["log_history"]
        for log in log_history:
            if log["step"] == step:
                total_grad_norm = log["grad_norm"]
                clip_coef = max_grad_norm / (total_grad_norm + 1e-6)
                break
print(
    f"total_grad_norm: {total_grad_norm}, max_grad_norm: {max_grad_norm}, clip_coef: {clip_coef}"
)

total_wgrad_error_dict = {}
total_w_error_dict = {}
for layer_idx in range(num_layers):
    for type_i, layer_type in enumerate(layer_types):
        key = f"{layer_idx}.{layer_type}"
        total_wgrad_error = 0
        total_w_error = 0
        for r in range(num_ranks):
            # estimate the gradient of d(dL/dW_j) over dL/dX_i when j < i, and assume already divided by sqrt(numel)
            estimated_gradient_frob = []

            cur_layer_xgrad_diff = noise_diff_dict[key][0][r]
            for prev_layer_idx in range(layer_idx, -1, -1):
                layer_idx_frob_div = []
                for prev_layer_type in layer_types:
                    prev_layer_key = f"{prev_layer_idx}.{prev_layer_type}"
                    prev_layer_wgrad_diff = noise_diff_dict[prev_layer_key][1][r]
                    frob_div = prev_layer_wgrad_diff / cur_layer_xgrad_diff
                    layer_idx_frob_div.append(frob_div)
                estimated_gradient_frob.append(layer_idx_frob_div)

            M, N, K = (
                meta_list[r][key]["M"],
                meta_list[r][key]["N"],
                meta_list[r][key]["K"],
            )
            # for current layer's xgrad and wgrad
            frob_norm_x, frob_norm_w, frob_norm_ygrad, frob_norm_wgrad = meta_list[r][
                key
            ]["frob_norm"]
            x_err, w_err = meta_list[r][key]["fwd_loss_err"]
            ygrad_err = meta_list[r][key]["bwd_quant_err"]
            x_err = x_err[:, None, None].to(torch.float32)
            w_err = w_err[None, :, None].to(torch.float32)
            ygrad_err = ygrad_err[None, None, :].to(torch.float32)

            # xgrad = w * ygrad
            cur_xgrad_error_due_to_w = frob_norm_ygrad * w_err / math.sqrt(N)
            cur_xgrad_error_due_to_ygrad = frob_norm_w * ygrad_err / math.sqrt(N)
            cur_xgrad_error = torch.sqrt(
                cur_xgrad_error_due_to_w.pow(2) + cur_xgrad_error_due_to_ygrad.pow(2)
            )

            # wgrad = x * ygrad
            cur_wgrad_error_due_to_x = frob_norm_ygrad * x_err / math.sqrt(M)
            cur_wgrad_error_due_to_ygrad = frob_norm_x * ygrad_err / math.sqrt(M)
            cur_wgrad_error = torch.sqrt(
                cur_wgrad_error_due_to_x.pow(2) + cur_wgrad_error_due_to_ygrad.pow(2)
            )
            # print(f"frob_norm_ygrad:{frob_norm_ygrad} x_err: {x_err}")
            # print(f"frob_norm_x:{frob_norm_x} ygrad_err: {ygrad_err}")
            # print(f"cur_wgrad_error_due_to_x: {cur_wgrad_error_due_to_x}")
            # print(f"cur_wgrad_error_due_to_ygrad: {cur_wgrad_error_due_to_ygrad}")
            # print(cur_wgrad_error_due_to_x + cur_wgrad_error_due_to_ygrad)

            total_wgrad_error = total_wgrad_error + cur_wgrad_error
            total_w_error = (
                total_w_error
                + cur_wgrad_error
                * meta_list[r][key]["wgrad2weight_err_frac"]
                * clip_coef
            )

            # for previous layers, calculate the error of wgrad due to quantizing current layer's x, w and ygrad
            for prev_layer_idx in range(layer_idx, -1, -1):
                idx_distance = layer_idx - prev_layer_idx
                max_layer_type_idx = (
                    len(layer_types) if prev_layer_idx == layer_idx else type_i
                )
                for prev_type_i in range(max_layer_type_idx):
                    prev_layer_type = layer_types[prev_type_i]
                    prev_key = f"{prev_layer_idx}.{prev_layer_type}"
                    prev_frob_norm_wgrad = meta_list[r][prev_key]["frob_norm"][3]
                    prev_N, prev_K = (
                        meta_list[r][prev_key]["N"],
                        meta_list[r][prev_key]["K"],
                    )
                    prev_layer_wgrad_error = (
                        cur_xgrad_error
                        * estimated_gradient_frob[idx_distance][prev_type_i]
                    )
                    total_wgrad_error = (
                        total_wgrad_error + prev_layer_wgrad_error.detach().cpu()
                    )
                    total_w_error = (
                        total_w_error
                        + prev_layer_wgrad_error.detach().cpu()
                        * meta_list[r][prev_key]["wgrad2weight_err_frac"]
                        * clip_coef
                    )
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
        combined_idx = 0
        for config_combination in itertools.product(*meta_list[r][key]["fpx_configs"]):
            # make sure all config_combination has the same bits, if not, skip
            if len(set([config.bits for config in config_combination])) != 1:
                continue
            cartesian_product_list.append(config_combination)
            cleaned_total_wgrad_error.append(total_wgrad_error[combined_idx])
            cleaned_total_w_error.append(total_w_error[combined_idx])
            combined_idx += 1
        cleaned_total_wgrad_error = torch.stack(cleaned_total_wgrad_error, dim=0)
        cleaned_total_w_error = torch.stack(cleaned_total_w_error, dim=0)

        total_wgrad_error_dict[key] = cleaned_total_wgrad_error / num_ranks
        total_w_error_dict[key] = cleaned_total_w_error / num_ranks


print(cartesian_product_list[1])
for k, v in total_wgrad_error_dict.items():
    print(f"{k} total_wgrad_error={v[1]}, total_w_error={total_w_error_dict[k][1]}")
# print(total_wgrad_error_dict)
