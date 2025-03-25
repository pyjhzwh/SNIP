#!/bin/sh

MASTER_PORT=29501
EFFI=0.75
accelerate launch --main_process_port ${MASTER_PORT} -m lm_eval --model hf \
    --model_args pretrained=path-to-trained-model-checkpoints\
    --batch_size auto \
    --tasks hellaswag,openbookqa,winogrande,arc_challenge,arc_easy,boolq,piqa \
    --device cuda \
    --output_path path-to-output-directory \
    --cache_requests true \
    --trust_remote_code 

accelerate launch --main_process_port ${MASTER_PORT} -m lm_eval --model hf \
    --model_args pretrained=path-to-trained-model-checkpoints\
    --batch_size auto \
    --tasks mmlu \
    --num_fewshot 5 \
    --device cuda \
    --output_path path-to-output-directory \
    --cache_requests true \
    --trust_remote_code 
done


