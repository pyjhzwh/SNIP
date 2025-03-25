#!/bin/sh

export HF_HOME=/scratch/mahlke_root/mahlke0/panyj/huggingface/
MASTER_PORT=29501
# for checkpoint in 100500 101000;
EFFI=0.75
# for exp in best best_quant_err best_rel_quant_err random_0 random_1 random_2;
for name in bf16;
do
# name=fpx_${EFFI}_${exp}
accelerate launch --main_process_port ${MASTER_PORT} -m lm_eval --model hf \
    --model_args pretrained=/home/panyj/turbo_data/llm_output/openllama/openllama_50k/${name} \
    --batch_size auto \
    --tasks hellaswag,openbookqa,winogrande,arc_challenge,arc_easy,boolq,piqa \
    --device cuda \
    --output_path /home/panyj/turbo_data/llm_output/eval/openllama/openllama_50k/${name} \
    --cache_requests true \
    --trust_remote_code 
    # --use_cache /data6/panyj/llm_output/eval/tinyllama/51k_${name} \
    # --model_args pretrained=/data6/panyj/llm_output/llama3_1b/fpx_${EFFI}_${name}/checkpoint-1500 \

accelerate launch --main_process_port ${MASTER_PORT} -m lm_eval --model hf \
    --model_args pretrained=/home/panyj/turbo_data/llm_output/openllama/openllama_50k/${name} \
    --batch_size auto \
    --tasks mmlu \
    --num_fewshot 5 \
    --device cuda \
    --output_path /home/panyj/turbo_data/llm_output/eval/openllama/openllama_50k/${name} \
    --cache_requests true \
    --trust_remote_code 
    # --use_cache /data6/panyj/llm_output/eval/tinyllama/51k_${name} \
    # --model_args pretrained=/data6/panyj/llm_output/llama3_1b/fpx_${EFFI}_${name}/checkpoint-1500 \
    # --tasks hellaswag,openbookqa,winogrande,arc_challenge,arc_easy,boolq,piqa \
done


