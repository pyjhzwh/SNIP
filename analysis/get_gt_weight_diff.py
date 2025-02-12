# model_parent_dir_v1 = "/data3/panyj/llm_output/llama3_1b_1k_fp8_layers_1001"
from transformers import AutoModel
import torch
import os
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
model_parent_dir = "/home/panyj/turbo_data/llm_output/openllama/openllama_100k/debug"
# find all directories in model_parent_dir and store the name of them in a list
# exps = [d for d in os.listdir(model_parent_dir) if os.path.isdir(os.path.join(model_parent_dir, d))]
exps = [
    f"fp4_{layer_id}.{layer_type}"
    for layer_id in range(num_layers)
    for layer_type in layer_types
]

baseline = "bf16"
meta_dir_path = (
    "/home/panyj/turbo_data/llm_output/openllama/openllama_100k/100.5k_est_err/loss_error_meta"
)
save_file_path = "/home/panyj/llm/QuantFramework/analysis/gt_weight_diff_dict.pt"
detailed_weight_diff_path = "/home/panyj/llm/QuantFramework/analysis/gt_detailed_weight_diff.pt"

if not os.path.exists(save_file_path):
    total_weight_diff_dict_v1 = {}
else:
    total_weight_diff_dict_v1 = torch.load(save_file_path)
if not os.path.exists(detailed_weight_diff_path):
    detailed_weight_diff = {}
else:
    detailed_weight_diff = torch.load(detailed_weight_diff_path)

baseline_model = AutoModel.from_pretrained(f"{model_parent_dir}/{baseline}", use_safetensors=True).state_dict()


for exp in exps:
    if exp in total_weight_diff_dict_v1.keys() and exp in detailed_weight_diff.keys():
        continue
    if exp == baseline:
        continue
    # load the model.safetensors file in {model_parent_dir}/{exp}
    # exp_model_path = load_file(
    #     os.path.join(model_parent_dir, exp, "model.safetensors"), device="cpu"
    # )
    try:
        exp_model = AutoModel.from_pretrained(f"{model_parent_dir}/{exp}", use_safetensors=True)
    except:
        print(f"exp: {exp} not found")
        continue
    detailed_weight_diff[exp] = {}
    total_weight_diff = 0
    # compare the model with the baseline model
    for layer_id in range(num_layers):
        for layer_type in layer_types:
            name = f"{layer_id}.{layer_type}"
            k = f"layers.{layer_id}.{layer_type}.weight"
            v = exp_model.state_dict()[k]
            rel_diff = frob_norm(v - baseline_model[k]) / frob_norm(
                baseline_model[k]
            )
            detailed_weight_diff[exp][name] = rel_diff
            total_weight_diff += rel_diff
    del exp_model

    total_weight_diff_dict_v1[exp] = total_weight_diff.item()
    print(f"exp: {exp}, weight_diff: {total_weight_diff}")

# fig.show()
torch.save(total_weight_diff_dict_v1, save_file_path)
torch.save(detailed_weight_diff, detailed_weight_diff_path)