import math
import json
import os
import sys
import itertools
import torch

# add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quant_framework.fpx.estimate_error_utils import frob_norm
from process_fwd_loss_err import combine_meta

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

meta_dir_path = (
    "/data3/panyj/llm_output/llama3_1b_1k/est_err_1k_deoutlier/loss_error_meta"
)
# meta_dir_path = "/data3/panyj/llm_output/llama3_1b_1k/est_err_1k_bwd/loss_error_meta"
os.makedirs(meta_dir_path, exist_ok=True)

save_grad_dir_bwd = f"{save_grad_dir}/bwd_15.mlp.down_proj"
# get the difference of gradients when adding noise
noise_diff_dict_path = f"{save_grad_dir_bwd}/noise_ygrad_diff_dict_0.05.pt"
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
                    frob_grad_diff = frob_norm(baseline_grad - noised_grad) / frob_norm(
                        baseline_grad_last_layer - noised_grad_last_layer
                    )  # noramalize by the last layer's gradient difference
                    total_frob_grad_diff *= frob_grad_diff
                total_ygrad_error_dict = total_frob_grad_diff.pow(1 / add_noise_num)

                # keep track of every rank's error
                noise_diff_dict[key][r] = total_ygrad_error_dict
    torch.save(noise_diff_dict, noise_diff_dict_path)
# print(noise_diff_dict)

save_grad_dir = f"{save_grad_dir}/fwd_15.mlp.down_proj"
# get ygrad difference on the last layer, and get the loss difference accordingly
last_layer_ygrad_noise_diff = 0
last_layer_key = f"{num_layers - 1}.{layer_types[-1]}"
for r in range(num_ranks):
    baseline_ygrad = torch.load(
        f"{save_grad_dir}/0/{last_layer_key}.ygrad.r_{r}.pt",
        map_location="cpu",
        weights_only=False,
    ).to(torch.float32)
    print(f"{save_grad_dir}/0/{last_layer_key}.ygrad.r_{r}.pt")
    total_frob_ygrad_diff = 0
    total_frob_first_layer_ygrad_diff = 0
    for add_noise in range(1, 1 + add_noise_num):
        noised_ygrad = torch.load(
            f"{save_grad_dir}/{add_noise}/{last_layer_key}.ygrad.r_{r}.pt",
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
exit()
ygrad2loss_frac = []
# get the loss difference from trainer_state.json
with open(f"{save_grad_dir}/0/trainer_state.json", "r") as f:
    log_history = json.load(f)["log_history"]
baseline_loss = 0
for log in log_history:
    if log["step"] == step:
        baseline_loss = log["loss"]
        break
loss_diff = 0
for add_noise in range(1, 1 + add_noise_num):
    with open(f"{save_grad_dir}/{add_noise}/trainer_state.json", "r") as f:
        noised_log_history = json.load(f)["log_history"]
    noised_loss = 0
    for log in noised_log_history:
        if log["step"] == step:
            noised_loss = log["loss"]
            break
    loss_diff += abs(noised_loss - baseline_loss)
loss_diff = loss_diff / add_noise_num
ygrad2loss_frac = ygrad_noise_diff / loss_diff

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

# get fwd_loss_error from meta files
meta_list = []
for r in range(num_ranks):
    file_path = os.path.join(meta_dir_path, f"r{r}_s{step}.pt")
    cur_meta = torch.load(file_path, weights_only=False, map_location="cpu")
    meta_list.append(cur_meta)
overall_fwd_loss_err_meta = combine_meta(meta_list)

# for debugging
fp8_e4m3_first_layer_wgrad_error = {}
fp8_e4m3_first_layer_ygrad_error = {}
fp8_e4m3_first_layer_w_error = {}

total_wgrad_error_dict = {}
total_w_error_dict = {}
for layer_idx in range(num_layers):
    for type_i, layer_type in enumerate(layer_types):
        # if type_i != 0:
        #     continue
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
            xw_fpx_config = (x_fpx_config, w_fpx_config)
            # find the index of xw_fpx_config in overall_fwd_loss_err_meta[key]["fpx_configs"]
            if xw_fpx_config not in overall_fwd_loss_err_meta[key]["fpx_configs"]:
                xw_loss_err = torch.tensor(
                    0.0
                )  # we don't care about the loss error of this config, because it will be cleaned later
            else:
                xw_fpx_config_idx = overall_fwd_loss_err_meta[key]["fpx_configs"].index(
                    xw_fpx_config
                )
                xw_loss_err = overall_fwd_loss_err_meta[key]["fwd_loss_err"][
                    xw_fpx_config_idx
                ]
            cur_layer_loss_err.append(xw_loss_err)
        cur_layer_loss_err = torch.stack(cur_layer_loss_err, dim=0)
        cur_layer_loss_err = cur_layer_loss_err.reshape(
            len(x_fpx_configs), len(w_fpx_configs), len(ygrad_fpx_configs)
        )
        cur_layer_last_ygrad_err = (
            cur_layer_loss_err * ygrad2loss_frac
        )  # last layer's ygrad error

        for r in range(num_ranks):
            cur_layer_ygrad_diff = noise_diff_dict[key][r]
            M, N, K = (
                meta_list[r][key]["M"],
                meta_list[r][key]["N"],
                meta_list[r][key]["K"],
            )
            # for current layer's xgrad and wgrad
            (
                frob_norm_x_rw,
                frob_norm_w,
                _,  # frob_norm_y,
                frob_norm_ygrad,
                frob_norm_xgrad,
                frob_norm_wgrad,
            ) = meta_list[r][key]["frob_norm"]
            x_err, w_err = meta_list[r][key]["fwd_quant_error"]
            ygrad_err = meta_list[r][key]["bwd_quant_err"]
            last_layer_key = f"{num_layers-1}.{layer_types[-1]}"
            ygrad_cur_layer_div_ygrad_last_layer = (
                cur_layer_ygrad_diff / noise_diff_dict[last_layer_key][r]
            )

            xgrad_err_due_to_w, xgrad_err_due_to_ygrad = meta_list[r][key]["xgrad_err"]
            wgrad_err_due_to_x, wgrad_err_due_to_ygrad = meta_list[r][key]["wgrad_err"]
            # # cur xgrad error due to the quantization of x, w in the forward pass, that leads to backward pass error
            # print(f"cur_layer_last_ygrad_err: {cur_layer_last_ygrad_err}")
            cur_ygrad_err_due_to_loss_err = (
                cur_layer_last_ygrad_err * ygrad_cur_layer_div_ygrad_last_layer
            )
            # cur_ygrad_err = ygrad_err[None, None, :]
            # print(
            #     f"{key} cur_layer_loss_err:{cur_layer_loss_err[0][0][1]}, ygrad_err: {ygrad_err[1]}, cur_ygrad_err_due_to_loss_err: {cur_ygrad_err_due_to_loss_err[0][0][1]}"
            # )
            cur_ygrad_err = (
                ygrad_err.pow(2) + cur_ygrad_err_due_to_loss_err.pow(2)
            ).sqrt()
            cur_xgrad_error = torch.sqrt(
                xgrad_err_due_to_w[None, :, None].pow(2)
                + xgrad_err_due_to_ygrad[None, None, :].pow(2)
            )
            # cur_wgrad_error_due_to_loss_err = (
            #     frob_norm_x * cur_ygrad_err_due_to_loss_err / math.sqrt(M)
            # )
            ygrad_baseline = torch.load(
                f"{save_grad_dir_bwd}/0/{key}.ygrad.r_{r}.pt",
                map_location="cpu",
                weights_only=False,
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
            # print(f"{key} wgrad_err_due_to_x: {wgrad_err_due_to_x[0]:.4e}, wgrad_err_due_to_ygrad: {wgrad_err_due_to_ygrad[1]:.4e}, cur_wgrad_error_due_to_loss_err: {cur_wgrad_error_due_to_loss_err[0][0][1]:.4e}")
            cur_wgrad_error = cur_wgrad_error + cur_wgrad_error_due_to_loss_err

            total_wgrad_error = total_wgrad_error + cur_wgrad_error
            wgrad_baseline = torch.load(
                f"{save_grad_dir_bwd}/0/{key}.wgrad.r_{r}.pt",
                map_location="cpu",
                weights_only=False,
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
            # print(f"{key} wgrad_err: {cur_wgrad_error[0][0][1]:.4e}, w_err: {cur_w_error[0][0][1]:.4e}")
            total_w_error = total_w_error + cur_w_error
            fp8_e4m3_first_layer_wgrad_error[key] = cur_wgrad_error
            fp8_e4m3_first_layer_w_error[key] = cur_w_error
            fp8_e4m3_first_layer_ygrad_error[key] = cur_ygrad_err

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
                    # prev_wgrad_diff / cur_xgrad_diff
                    # estimated_gradient_frob = (
                    #     noise_diff_dict[prev_key][1][r] / cur_layer_xgrad_diff
                    # )
                    # prev_frob_norm_wgrad = meta_list[r][prev_key]["frob_norm"][3]
                    # prev_layer_wgrad_error = cur_xgrad_error * estimated_gradient_frob
                    # ygrad error due to cur layer's quantization in fwd loss error
                    # ygrad_prev_layer_div_ygrad_last_layer = (
                    #     noise_diff_dict[prev_key][r] / noise_diff_dict[last_layer_key][r]
                    # )
                    # ygrad_err_due_to_loss_err = (
                    #     cur_layer_last_ygrad_err
                    #     * ygrad_prev_layer_div_ygrad_last_layer
                    # )
                    ygrad_err_due_to_loss_err = (
                        cur_ygrad_err
                        / noise_diff_dict[key][r]
                        * noise_diff_dict[prev_key][r]
                    )
                    # layer_distance = (
                    #     (layer_idx - prev_layer_idx) * len(layer_types)
                    #     + type_i
                    #     - prev_type_i
                    # )
                    # adjust_factor = math.pow(3, 1 / (num_layers * len(layer_types)))
                    # prev_layer_adjust_factor = math.pow(adjust_factor, layer_distance)
                    # ygrad_err_due_to_loss_err = (
                    #     ygrad_err_due_to_loss_err / prev_layer_adjust_factor
                    # )
                    prev_M = meta_list[r][prev_key]["M"]
                    prev_N = meta_list[r][prev_key]["N"]
                    # prev_layer_wgrad_error = (
                    #     prev_frob_norm_x * ygrad_err_due_to_loss_err / math.sqrt(prev_M)
                    # )
                    ygrad_baseline = torch.load(
                        f"{save_grad_dir_bwd}/0/{prev_key}.ygrad.r_{r}.pt",
                        map_location="cpu",
                        weights_only=False,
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
                        total_wgrad_error + prev_layer_wgrad_error.detach().cpu()
                    )
                    wgrad_baseline = torch.load(
                        f"{save_grad_dir_bwd}/0/{prev_key}.wgrad.r_{r}.pt",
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
                    fp8_e4m3_first_layer_wgrad_error[prev_key] = prev_layer_wgrad_error
                    fp8_e4m3_first_layer_w_error[prev_key] = prev_layer_w_error
                    fp8_e4m3_first_layer_ygrad_error[prev_key] = (
                        ygrad_err_due_to_loss_err
                    )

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
                        ff_frob_norm_y,
                        ff_frob_norm_ygrad,
                        ff_frob_norm_xgrad,
                        _,
                    ) = meta_list[r][ff_key]["frob_norm"]
                    ff_M = meta_list[r][ff_key]["M"]
                    ff_N = meta_list[r][ff_key]["N"]
                    ff_K = meta_list[r][ff_key]["K"]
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
                    max_ygrad_factor = 3.0
                    ff_layer_type_idx = layer_types.index(ff_layer_type)
                    distance_frac = (
                        (num_layers - ff_layer_idx) * 2 + ff_layer_type_idx // 4
                    ) / (num_layers * 2)
                    ygrad_factor = math.pow(max_ygrad_factor, distance_frac)
                    # ff's input error due to quantization of cur_layer
                    ygrad_err_due_to_loss_err = (
                        cur_ygrad_err
                        * ygrad_ff_layer_div_ygrad_cur_layer
                        * ygrad_factor
                    )
                    ff_ygrad_err = ygrad_err_due_to_loss_err
                    # the error of wgrad due to ff's ygrad error
                    # ff_layer_wgrad_error_due_to_ygrad = (
                    #     ff_frob_norm_x * ff_ygrad_err / math.sqrt(ff_M)
                    # )
                    ygrad_baseline = torch.load(
                        f"{save_grad_dir_bwd}/0/{ff_key}.ygrad.r_{r}.pt",
                        map_location="cpu",
                        weights_only=False,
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
                        ff_frob_norm_ygrad * x_err_due_to_fwd_err / math.sqrt(ff_M)
                    )
                    # print(f"{ff_key}, ff_frob_norm_x: {ff_frob_norm_x:.2e}, ff_ygrad_err: {ff_ygrad_err[0][0][1]:.4e}")
                    # ff_layer_wgrad_error = ff_layer_wgrad_error_due_to_ygrad
                    ff_layer_wgrad_error = torch.sqrt(
                        ff_layer_wgrad_error_due_to_ygrad.pow(2)
                        + ff_layer_wgrad_error_due_to_x.pow(2)
                    )
                    total_wgrad_error = total_wgrad_error + ff_layer_wgrad_error
                    wgrad_baseline = torch.load(
                        f"{save_grad_dir_bwd}/0/{ff_key}.wgrad.r_{r}.pt",
                        map_location="cpu",
                        weights_only=False,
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
                        # ff_layer_wgrad_error * frob_norm(meta_list[r][ff_key]["wgrad2weight_err_frac"], dim=-1)
                        * clip_coef
                        / ff_frob_norm_w  # normalize by the frob_norm of w
                    )
                    total_w_error = total_w_error + ff_w_error
                    # print(
                    #     f"{ff_key} w_err: {ff_w_error[0][0][1]:.4e}, wgrad_err: {ff_layer_wgrad_error[0][0][1]:.4e}"
                    # )
                    fp8_e4m3_first_layer_wgrad_error[ff_key] = ff_layer_wgrad_error
                    fp8_e4m3_first_layer_w_error[ff_key] = ff_w_error
                    fp8_e4m3_first_layer_ygrad_error[ff_key] = ff_ygrad_err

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
    print(
        f"{k} total_wgrad_error={v[1]:.4f}, total_w_error={total_w_error_dict[k][1]:.4e}"
    )
total_w_error_dict["fpx_configs"] = cartesian_product_list
torch.save(total_w_error_dict, f"{meta_dir_path}/total_w_error_dict_v2.pt")
total_wgrad_error_dict["fpx_configs"] = cartesian_product_list
torch.save(total_wgrad_error_dict, f"{meta_dir_path}/total_wgrad_error_dict_v2.pt")
# torch.save(
#     fp8_e4m3_first_layer_wgrad_error,
#     f"{meta_dir_path}/fp8_e4m3_first_layer_wgrad_error_v2.pt",
# )
# torch.save(
#     fp8_e4m3_first_layer_w_error, f"{meta_dir_path}/fp8_e4m3_first_layer_w_error_v2.pt"
# )
# torch.save(
#     fp8_e4m3_first_layer_ygrad_error,
#     f"{meta_dir_path}/fp8_e4m3_first_layer_ygrad_error_v2.pt",
# )
# sum_w_error = 0
# for k in fp8_e4m3_first_layer_w_error.keys():
#     sum_w_error += fp8_e4m3_first_layer_w_error[k][0][0][1]
#     print(
#         f"{k} wgrad_err: {fp8_e4m3_first_layer_wgrad_error[k][0][0][1]:.4e}, w_err: {fp8_e4m3_first_layer_w_error[k][0][0][1]:.4e}"
#     )
# print(f"sum_w_error: {sum_w_error:.4e}")
