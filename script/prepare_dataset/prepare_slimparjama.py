import glob
import os
import random
import argparse
from itertools import chain
import transformers
from transformers import AutoTokenizer
from transformers.testing_utils import CaptureLogger
from datasets import load_dataset


def tokenize_and_group(
    dataset_path,
    tokenizer_path,
    target_path,
    block_size=1024,
    preprocessing_num_workers=16,
):
    raw_datasets = load_dataset(
        dataset_path,
        data_files={
            "train": glob.glob(f"{dataset_path}/train*.parquet"),
            "test": glob.glob(f"{dataset_path}/test*.parquet"),
            "validation": glob.glob(f"{dataset_path}/validation*.parquet"),
        },
    )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    column_names = list(raw_datasets["train"].features)
    text_column_name = "text"

    # since this will be pickled to avoid _LazyModule error in Hasher force logger loading before tokenize_function
    tok_logger = transformers.utils.logging.get_logger(
        "transformers.tokenization_utils_base"
    )

    def tokenize_function(examples):
        with CaptureLogger(tok_logger) as cl:
            output = tokenizer(examples[text_column_name])
        # clm input could be much much longer than block_size
        if "Token indices sequence length is longer than the" in cl.out:
            tok_logger.warning(
                "^^^^^^^^^^^^^^^^ Please ignore the warning above - this long input will be chunked into smaller bits"
                " before being passed to the model."
            )
        return output

    tokenized_datasets = raw_datasets.map(
        tokenize_function,
        batched=True,
        num_proc=preprocessing_num_workers,
        remove_columns=column_names,
        desc="Running tokenizer on dataset",
    )

    # Main data processing function that will concatenate all texts from our dataset and generate chunks of block_size.
    def group_texts(examples):
        # Concatenate all texts.
        concatenated_examples = {k: list(chain(*examples[k])) for k in examples.keys()}
        total_length = len(concatenated_examples[list(examples.keys())[0]])
        # We drop the small remainder, and if the total_length < block_size  we exclude this batch and return an empty dict.
        # We could add padding if the model supported it instead of this drop, you can customize this part to your needs.
        total_length = (total_length // block_size) * block_size
        # Split by chunks of max_len.
        result = {
            k: [t[i : i + block_size] for i in range(0, total_length, block_size)]
            for k, t in concatenated_examples.items()
        }
        result["labels"] = result["input_ids"].copy()
        return result

    lm_datasets = tokenized_datasets.map(
        group_texts,
        batched=True,
        num_proc=preprocessing_num_workers,
        desc=f"Grouping texts in chunks of {block_size}",
    )

    lm_datasets.save_to_disk(
        target_path,
        num_proc=preprocessing_num_workers,
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--source_path", type=str, required=True)
    parser.add_argument("--target_path", type=str, required=True)
    parser.add_argument("--tokenizer_path", type=str, required=True)
    parser.add_argument(
        "--block_size", type=int, default=2048
    )  # max_position_embeddings in tinyllama config.json
    args = parser.parse_args()

    tokenize_and_group(
        args.source_path, args.tokenizer_path, args.target_path, args.block_size
    )
