# QuantFramework

## Overview
QuantFramework is a research project aimed at identifying the optimal quantization configurations per layer in LLM models during training to balance efficiency and quality. 

### Efficiency Metric
We use the fraction of the number of flops that utilize fp4 instead of fp8 as the proxy metric for efficiency, as we currently do not have access to the [NVIDIA Blackwell GPU](https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/).

### Quality Metrics
We employ two types of metrics for quality evaluation:
1. **Training Quality**: Evaluated using training loss and testing benchmark scores.
2. **Proxy Metric for Heuristics**: Utilizes the forward loss error and backward weight error (weight divergence) compared to the baseline (non-quantized models, bf16) due to quantization.

## File Structures

- **quant_framework**: The main source files.
- **analysis**: Scripts to use heuristics to find the optimal quantization schemes.
- **tests**: Test files.

## Usage
### Collect the stats
1. Get the basic metadata for estimating the proxy quality metric
```bash
torchrun --nproc_per_node 1 run_clm.py \
... \
--estimate_quant_error True \
--collect_optimizer_stats True \
```
2. For the backward weight divergence estimation, we need a few more passes to add noise in the backward pass of the last layer to estimate the Frobenius Norm of some gradients.
```bash
export SAVE_GRAD_DIR=<path-to-save-dumped-gradients>
add_noise_num=1  # to add noise 3 times randomly
for add_noise in $(seq 0 add_noise_num)
do
torchrun --nproc_per_node 1 run_clm.py \
... \
--add_noise ${add_noise} \
--add_noise_bwd_layer_name "15.mlp.down_proj" \  # the last layer
--save_grad True \
done
```
3. For the backward weight divergence estimation, we need a few more passes to estimate the relationship of the foward loss error and the last layer's tensor error by adding a noise to the last layer in the forward pass.
```bash
export SAVE_GRAD_DIR=<path-to-save-dumped-gradients>  # different from the step 2's path
add_noise_num=3  # to add noise 3 times randomly
for add_noise in $(seq 0 add_noise_num)
do
torchrun --nproc_per_node 1 run_clm.py \
... \
--add_noise ${add_noise} \
--add_noise_fwd_layer_name "15.mlp.down_proj" \  # the last layer
--save_grad True \
done
```

### Run the analysis to generate the quantization schemes
```bash
python script/generate_fpx_configs.py --efficiency_saving <efficiency_saving> --num_random <num_random, default is 5> --random_seed <random_seed, default is 0>
```

- `efficiency_saving`: The fraction (floating point from 0 to 1) of the number of flops using fp4 instead of fp8.
- `num_random`: The number of random quantization schemes generated that meet the efficiency_saving budget.
- `random_seed`: For reproducibility of the random quantization schemes.

For a given efficiency_saving budget, this script will generate three different types of quantization schemes:
1. **best**: Our heuristics that minimize the forward loss error and backward weight divergence during training.
2. **random**: Randomly select some layers to apply fp4 instead of fp8 that meet the efficiency_saving budget. We generate `num_random` of such random quantization schemes.
3. **best_quant_err**: Uses the sum of quantization error for every tensor (input, weight, and gradient) as the proxy quality metric. This shows that using local information (quantization error per tensor) is far from the optimal quantization schemes.
All quantization schemes are saved in .pt files.

### Evaluate the quality of the trained model using different quantization schemes
```bash
torchrun --nproc_per_node 1 run_clm.py \
... \
--fpx True \
--fpx_config_file <path-to-fpx-config-file> \
```

## Q&A
### Why do we need a proxy quality metric? Why not try to quantize each layer and test?

Quantizing each layer and testing the model's performance would be ideal but is computationally expensive and time-consuming. Large language models have numerous layers, and evaluating every possible quantization configuration would require significant resources. For example, for a LLama3.2 1B model, we have 16 blocks, and each block has 7 layers (Wq, Wk, Wv, Wo, gate_proj, up_proj, down_proj). In total there are 112 linear layers (we do not consider lm_head), which means we need additional 112 fwd+bwd passes to evaluate the quality impact when quantizing each layer using *one* quantization scheme.

A proxy quality metric allows us to estimate the impact of quantization on model performance more efficiently. By using metrics like forward loss error and backward weight error, we can quickly identify promising quantization schemes without exhaustive testing. This approach balances the need for efficiency and quality, enabling us to find optimal configurations in a more practical manner. In our heuristics, we only need 1 + 3 + 3 = 7 additional passes to evaluate the quality impact when quantizing each layer using *all* different quantization schemes.

### Why do we care the backward weight divergence?
Backward weight divergence is crucial because it directly impacts the stability and convergence of the training process. When quantization introduces significant errors in the backward pass, it can lead to incorrect weight updates, causing the model to diverge or converge to suboptimal solutions. By minimizing backward weight divergence, we ensure that the quantized model maintains training stability and achieves performance comparable to the non-quantized baseline. This is particularly important for large language models, where even small errors can accumulate over many layers and iterations, significantly affecting the final model quality.

## Prepare Dataset
### StarCoderData
[Starcoderdata](https://huggingface.co/datasets/bigcode/starcoderdata)
It contains 250B tokens, and size of the downloaded dataset files is 311 GB. We only sample 1% of dataset, then tokenize and group with block_size=2048.
```
python script/prepare_dataset/prepare_starcoder.py --source_path /data6/panyj/dataset/llm/starcoderdata_2.5B/ --target_path /data6/panyj/dataset/llm/starcoderdata_2.5B_grouped_2048 --tokenizer_path /data6/panyj/dataset/llm/models/tinyLlama/TinyLlama-1.1B-step-50K-105b/ --tokenize_and_group --block_size 2048
```

### SlimPajama
[Slimpajama-627B](https://huggingface.co/datasets/cerebras/slimpajama-627b)
It contains 628B tokens, and size of the downloaded dataset files is 895 GB. So we use another sampled dataset [SlimPajama-6B](https://huggingface.co/datasets/DKYoon/SlimPajama-6B) that is 1% of the original dataset, resulting in 6B tokens.
```
python script/prepare_dataset/prepare_slimparjama.py --source_path /data6/panyj/dataset/llm/SlimPajama-6B/data/ --target_path /data6/panyj/dataset/llm/SlimPajama-6B_grouped_2048 --tokenizer_path /data6/panyj/dataset/llm/models/tinyLlama/TinyLlama-1.1B-step-50K-105b/ --block_size 2048
```

### Combine StarCoderData and SlimPajama
TinyLlama is trained on the mixed of SlimPajama and StarCoderData, we use the script to combine them to a single dataset
```
python script/prepare_dataset/merge_datasets.py --source_paths /data6/panyj/dataset/llm/SlimPajama-6B_grouped_2048 /data6/panyj/dataset/llm/starcoderdata_2.5B_grouped_2048 --target_path  /data6/panyj/dataset/llm/slim_star --split train
cp /data6/panyj/dataset/llm/SlimPajama-6B_grouped_2048/validation/* /data6/panyj/dataset/llm/slim_star/validation/
echo "{"splits": ["train", "validation"]}" > /data6/panyj/dataset/llm/slim_star/dataset_dict.json
```

### RedPajama
[Redpajama-1B](https://huggingface.co/datasets/togethercomputer/RedPajama-Data-1T-Sample). We use the  1B-token sample of the [RedPajama-1T](https://huggingface.co/datasets/togethercomputer/RedPajama-Data-1T) dataset.
```
python script/prepare_dataset/prepare_redparjama.py --source_path /data6/panyj/dataset/llm/RedPajama-Data-1T-Sample --target_path /data6/panyj/dataset/llm/RedPajama-1B_grouped_2048 --tokenizer_path openlm-research/open_llama_3b --block_size 2048
```

## TODO
