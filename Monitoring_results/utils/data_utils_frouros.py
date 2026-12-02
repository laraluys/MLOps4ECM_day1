"""Utility functions for preparing data for drift detection methods (e.g., DDM).

Reads training_data_autoencoder_old.csv (undrifted/normal data) or
new_data_autoencoder_old.csv (mixed normal + drifted data), normalizes them,
and returns X_train, X_test, y_train, y_test in the format expected by
frouros drift detection methods.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_and_prepare_data(drift=False, seq_len=511):
    """Load and prepare data from CSV files.

    The raw data is a single value per row. Here it is grouped into
    contiguous sequences of *seq_len* samples (the sequence length), so the
    model receives a full 511-sample window at a time instead of one sample.
    The per-sample labels are aggregated into one label per sequence using a
    majority vote.

    Args:
        drift: If True, loads new_data_autoencoder_old.csv (mixed normal + drifted).
               If False, loads training_data_autoencoder_old.csv (undrifted with both classes).
        seq_len: Number of samples per sequence given to the model (default 511).

    Returns:
        X_train: normalized sequences, shape (n_train, seq_len)
        X_test: normalized sequences, shape (n_test, seq_len)
        y_train: per-sequence labels for training (both classes when drift=False)
        y_test: per-sequence labels for test (both classes when drift=True)
    """
    if drift:
        df_new = pd.read_csv("dataset/new_data_autoencoder_old.csv", delimiter=";")
        X_raw = df_new[["value"]].values
        y = df_new["label"].values.astype(int)
    else:
        df_train = pd.read_csv("dataset/training_data_autoencoder_old.csv", delimiter=";")
        X_raw = df_train[["value"]].values
        y = df_train["label"].values.astype(int)

    # Group into contiguous sequences of seq_len samples.
    # Drop any trailing samples that do not fill a full sequence.
    n = len(X_raw)
    n_full = (n // seq_len) * seq_len
    X_raw = X_raw[:n_full]
    y = y[:n_full]

    # Reshape X into (n_sequences, seq_len) and aggregate the per-sample
    # labels into one label per sequence (majority vote).
    X_seq = X_raw.reshape(-1, seq_len)
    y_seq = np.array([
        int(np.bincount(y[i * seq_len:(i + 1) * seq_len], minlength=2).argmax())
        for i in range(len(X_seq))
    ])

    # Normalize using training data statistics
    scaler = StandardScaler()
    X_normalized = scaler.fit_transform(X_seq)

    if not drift:
        # Split into train and test (70/30)
        X_train, X_test, y_train, y_test = train_test_split(
            X_normalized, y_seq, train_size=0.9, random_state=31
        )
    else: 
        X_train, X_test, y_train, y_test = train_test_split(
                    X_normalized, y_seq, train_size=0.99, shuffle=False
                )

    return X_train, X_test, y_train, y_test

