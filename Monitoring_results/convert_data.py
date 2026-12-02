"""
Converts the silent/, silent_new/, noisy/, damage1/, and damage2/ CSV folders
into single-file format for drift detection.

Two output files:

1. training_data_autoencoder_old.csv (undrifted):
   - Mixed data from silent/ and damage1/ (two classes, shuffled together)

2. new_data_autoencoder_old.csv (drifted):
   - Mixed data from silent_new/, damage2/, and noisy/ (not separate classes)

Target format: semicolon-delimited, columns: index;value;drift
"""

import os
import numpy as np
import pandas as pd

DATASET_DIR = os.path.join(os.path.dirname(__file__), "dataset")
SILENT_DIR = os.path.join(DATASET_DIR, "silent")
SILENT_NEW_DIR = os.path.join(DATASET_DIR, "silent_new")
NOISY_DIR = os.path.join(DATASET_DIR, "noisy")
DAMAGE1_DIR = os.path.join(DATASET_DIR, "damage1")
DAMAGE2_DIR = os.path.join(DATASET_DIR, "damage2")


def read_folder(folder: str) -> pd.DataFrame:
    """Read all CSVs in *folder* and return a combined DataFrame with
    columns [value]."""
    files = sorted(os.listdir(folder))
    frames = []

    for fname in files:
        path = os.path.join(folder, fname)
        df = pd.read_csv(path, header=None, names=["index", "value"])
        frames.append(df[["value"]])

    combined = pd.concat(frames, ignore_index=True)
    print(f"  {os.path.basename(folder)}/: {len(files)} files, {len(combined)} rows")
    return combined


def block_shuffle(df: pd.DataFrame, block_size: int = 511,
                  random_state: int = 42) -> pd.DataFrame:
    """Shuffle *df* in contiguous blocks of *block_size* rows.

    Rows are grouped into non-overlapping segments of length *block_size*
    (the sequence length) and the *segments* are shuffled, never the
    individual samples. This keeps each 511-sample sequence intact.
    Any trailing rows that do not fill a full block are kept at the end.
    """
    n = len(df)
    n_blocks = n // block_size
    remainder = n % block_size

    blocks = [df.iloc[i * block_size:(i + 1) * block_size]
              for i in range(n_blocks)]

    rng = np.random.RandomState(random_state)
    order = rng.permutation(n_blocks)

    shuffled = pd.concat([blocks[i] for i in order], ignore_index=True)

    if remainder:
        tail = df.iloc[n_blocks * block_size:]
        shuffled = pd.concat([shuffled, tail], ignore_index=True)

    return shuffled.reset_index(drop=True)


if __name__ == "__main__":
    # --- Undrifted data: mix silent/ and damage1/ (two classes) ---
    print("Building training_data_autoencoder_old.csv (undrifted):")
    silent_df = read_folder(SILENT_DIR)
    damage1_df = read_folder(DAMAGE1_DIR)

    # Add class labels: 0 = silent, 1 = damage1
    silent_df["label"] = 0
    damage1_df["label"] = 1

    # Shuffle and combine (in 511-sample blocks, not sample by sample)
    undrifted = block_shuffle(
        pd.concat([silent_df, damage1_df], ignore_index=True),
        block_size=511, random_state=42
    )

    undrifted.index.name = "index"
    undrifted.to_csv(os.path.join(DATASET_DIR, "training_data_autoencoder_old.csv"),
                     sep=";", encoding="utf-8")
    print(f"  -> training_data_autoencoder_old.csv ({len(undrifted)} rows)\n")

    # --- Drifted data: first silent_new, then noisy + damage2 mixed ---
    print("Building new_data_autoencoder_old.csv (drifted):")
    # silent_df= read_folder(SILENT_NEW_DIR)
    damage2_df = read_folder(DAMAGE2_DIR)
    noisy_df = read_folder(NOISY_DIR)

    # Add class labels: 0 = normal (silent_new, noisy), 1 = damaged (damage2)
    silent_df["label"] = 0
    noisy_df["label"] = 0
    damage2_df["label"] = 1

    # First part: only silent_new (normal)
    silent_part = silent_df[["value", "label"]]

    # Second part: noisy + damage2 mixed together (in 511-sample blocks)
    drifted_part = block_shuffle(
        pd.concat([noisy_df, damage2_df], ignore_index=True),
        block_size=511, random_state=42
    )[["value", "label"]].reset_index(drop=True)

    # Combine: normal first, then drifted
    drifted = pd.concat([undrifted, drifted_part], ignore_index=True)

    drifted.index.name = "index"
    drifted.to_csv(os.path.join(DATASET_DIR, "new_data_autoencoder_old.csv"),
                   sep=";", encoding="utf-8")
    print(f"  -> new_data_autoencoder_old.csv ({len(drifted)} rows)\n")

    # Summary
    print("Undrifted class distribution:")
    print(undrifted["label"].value_counts().sort_index().to_string())
    print("\nDrifted class distribution:")
    print(drifted["label"].value_counts().sort_index().to_string())
    print("\nDone!")
