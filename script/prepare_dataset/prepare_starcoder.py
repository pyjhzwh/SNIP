import glob
import os
import random
import argparse
from itertools import chain
import transformers
from transformers import AutoTokenizer
from transformers.testing_utils import CaptureLogger
from datasets import load_dataset


def sample_dataset(
    source_path, target_path, split: str = "train", sample_fraction: float = 0.01
):

    assert split == "train"  # starcode only has train split
    assert 0 < sample_fraction < 1, "Sample fraction must be between 0 and 1."

    filenames = glob.glob(os.path.join(source_path, "*/*.parquet"), recursive=True)

    # Get file sizes
    file_sizes = {filename: os.path.getsize(filename) for filename in filenames}
    total_size = sum(file_sizes.values())

    # Determine the target size for the sampled files
    target_size = total_size * sample_fraction

    # Shuffle the file list
    random.shuffle(filenames)

    # Select files until the target size is reached
    sampled_files = []
    sampled_size = 0

    for file in filenames:
        if (
            abs(sampled_size - target_size) / target_size < 0.01
            or sampled_size >= target_size
        ):  # within 1%
            break
        sampled_files.append(file)
        sampled_size += file_sizes[file]

    print(f"Total files: {len(filenames)}, Sampled files: {len(sampled_files)}")
    print(
        f"Total size: {total_size / 1e9:.2f} GB, Sampled size: {sampled_size / 1e9:.2f} GB"
    )
    print(sampled_files)

    # Save the sampled files to the target path (or process them)
    os.makedirs(target_path, exist_ok=True)
    for file in sampled_files:
        #  {previous directory} name_{base name}
        file_name = file.split("/")[-2] + "_" + file.split("/")[-1]
        os.system(f"cp {file} {target_path}/{file_name}")

    print(f"Sampled files copied to {target_path}.")


def tokenize_and_group(
    dataset_path,
    tokenizer_path,
    target_path,
    block_size=1024,
    split="train",
    preprocessing_num_workers=8,
):
    raw_datasets = load_dataset(
        dataset_path,
        data_files={"train": glob.glob(f"{dataset_path}/*.parquet")},
    )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    column_names = list(raw_datasets[split].features)
    text_column_name = "content"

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

    lm_datasets.save_to_disk(target_path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--source_path", type=str, required=True)
    parser.add_argument("--target_path", type=str, required=True)
    parser.add_argument("--tokenizer_path", type=str, default=None)
    parser.add_argument("--sample_dataset", action="store_true")
    parser.add_argument("--sample_fraction", type=float, default=0.01)
    parser.add_argument("--tokenize_and_group", action="store_true")
    parser.add_argument(
        "--block_size", type=int, default=2048
    )  # max_position_embeddings in tinyllama config.json
    args = parser.parse_args()

    if args.sample_dataset:
        sample_dataset(
            args.source_path, args.target_path, sample_fraction=args.sample_fraction
        )

    if args.tokenize_and_group:
        assert args.tokenizer_path is not None, "Tokenizer path must be provided."
        tokenize_and_group(
            args.source_path, args.tokenizer_path, args.target_path, args.block_size
        )
