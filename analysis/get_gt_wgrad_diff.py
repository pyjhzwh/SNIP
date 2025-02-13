import os
from tqdm import tqdm
import torch

import sys

sys.path.append("/home/panyj/llm/QuantFramework")

from quant_framework.fpx.estimate_error_utils import frob_norm

num_layers = 26
layer_types = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
]
num_ranks = 4

exp = "fp4_25.mlp.down_proj"

## ground truth
gt_detailed_wgrad_diff_path = f"/home/panyj/llm/QuantFramework/analysis/stats/gt_detailed_wgrad_diff_{exp}.pt"
save_grad_dir = "/home/panyj/turbo_data/llm_output/stats/openllama_100.5k/gradient/"

if os.path.exists(gt_detailed_wgrad_diff_path):
    wgrad_diff_dict = torch.load(gt_detailed_wgrad_diff_path)
else:
    wgrad_diff_dict = {}
    for layer_id in tqdm(range(num_layers), desc="Computing ground truth wgrad diff"):
        for layer_type in layer_types:
            name = f"{layer_id}.{layer_type}"
            wgrad_diff_dict[name] = 0
            for r in range(num_ranks):
                baseline_wgrad = torch.load(
                    f"{save_grad_dir}/bwd_25.mlp.down_proj/0/{name}.wgrad.r_{r}.pt",
                    map_location="cpu",
                    weights_only=False,
                ).to(torch.float32)
                fp4_wgrad = torch.load(
                    f"{save_grad_dir}/{exp}/0/{name}.wgrad.r_{r}.pt",
                    map_location="cpu",
                    weights_only=False,
                ).to(torch.float32)
                wgrad_diff = frob_norm(baseline_wgrad - fp4_wgrad)
                wgrad_diff_dict[name] += wgrad_diff
            wgrad_diff_dict[name] /= num_ranks
    torch.save(wgrad_diff_dict, gt_detailed_wgrad_diff_path)