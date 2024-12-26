import argparse
import glob
import os
from datasets import load_dataset, interleave_datasets


def combine_datasets(
    source_paths,
    target_path,
    split="train",
    probabilities=[0.7, 0.3],
    seed=42,
    num_proc=16,
):
    os.makedirs(f"{target_path}/{split}", exist_ok=True)
    # Load datasets
    datasets = []
    for path in source_paths:
        print(f"Loading dataset from {path}...")
        dataset = load_dataset(path, split=split, num_proc=num_proc)
        datasets.append(dataset)

    # Combine datasets with interleave_datasets
    combined_dataset = interleave_datasets(
        datasets, probabilities=probabilities, seed=seed, split=split
    )

    # Save the combined dataset to the target path
    print(f"Saving combined dataset to {target_path}...")
    combined_dataset.save_to_disk(f"{target_path}/{split}", num_proc=num_proc)

    print(f"Combined dataset saved successfully to {target_path}/{split}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source_paths",
        nargs="+",
        required=True,
        help="List of datasets to be combined",
    )
    parser.add_argument(
        "--target_path", required=True, help="Destination path for the combined dataset"
    )
    parser.add_argument(
        "--split",
        default="train",
        help="Split of the dataset to be combined (default: train)",
    )
    args = parser.parse_args()

    combine_datasets(args.source_paths, args.target_path, args.split)
