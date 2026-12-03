"""Generate sine-wave time series data for the autoencoder drift-detection exercise.

Two CSV files are produced (semicolon-delimited, columns: index;value;drift):

1. dataset/training_data_autoencoder.csv
   - A single sine wave at one fixed mean (concept 0).
   - At least 50000 samples for training.

2. dataset/new_data_autoencoder.csv
   - The same sine wave, but the mean shifts between different concepts.
   - Concept 0 is the "original" mean (the one the model is trained on).
   - The drifted file follows the concept sequence: 0, 1, 0, 2, 0, 3,
     each concept lasting a different amount of time.
   - The `drift` column records which concept each sample belongs to.

One full sine cycle spans 100 samples.
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

CYCLE_LENGTH = 100                 # samples per full sine cycle
AMPLITUDE = 1.0                    # sine amplitude
BASE_MEAN = 0.5                    # mean of the "original" concept (concept 0)

# Mean offset applied on top of BASE_MEAN for each drifted concept.
# Concept 0 is the original mean (offset 0.0).
CONCEPT_OFFSETS = {
    0: 0.0,
    1: 0.5,
    2: -0.5,
    3: 1.0,
}

# ---------------------------------------------------------------------------
# 1. Training data: single sine wave at the original mean (concept 0)
# ---------------------------------------------------------------------------
def make_training_data(n_samples: int = 50000) -> pd.DataFrame:
    """A sine wave at the original mean (concept 0) with a little noise."""
    t = np.arange(n_samples)
    phase = 2 * np.pi * t / CYCLE_LENGTH
    values = BASE_MEAN + AMPLITUDE * np.sin(phase)
    values += np.random.normal(0, 0.01, n_samples)  # small noise

    df = pd.DataFrame({
        "index": np.arange(n_samples),
        "value": values,
        "drift": 0,
    })
    return df


# ---------------------------------------------------------------------------
# 2. Drifted data: sine wave whose mean shifts between concepts
# ---------------------------------------------------------------------------
def make_drifted_data(concept_sequence: list[tuple[int, int]]) -> pd.DataFrame:
    """Build a sine wave whose mean follows the given concept sequence.

    Parameters
    ----------
    concept_sequence:
        Ordered list of (concept, length) tuples. The order defines the
        sequence (e.g. [(0, ...), (1, ...), (0, ...), (2, ...), (0, ...),
        (3, ...)]).
    """
    values = []
    drift_labels = []

    for concept, length in concept_sequence:
        offset = CONCEPT_OFFSETS[concept]
        t = np.arange(length)
        phase = 2 * np.pi * t / CYCLE_LENGTH
        segment = (BASE_MEAN + offset) + AMPLITUDE * np.sin(phase)
        segment += np.random.normal(0, 0.01, length)  # small noise

        values.append(segment)
        drift_labels.extend([concept] * length)

    values = np.concatenate(values)
    n_samples = len(values)

    df = pd.DataFrame({
        "index": np.arange(n_samples),
        "value": values,
        "drift": drift_labels,
    })
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    # Training data: at least 50000 samples, single concept (0).
    training_df = make_training_data(n_samples=50000)
    training_df.to_csv("dataset/training_data_autoencoder.csv",
                       sep=";", index=False)
    print(f"Training data: {len(training_df)} samples "
          f"-> dataset/training_data_autoencoder.csv")

    # Drifted data: concept sequence 0, 1, 0, 2, 0, 3 with varying lengths.
    # Each concept lasts a different amount of time (multiples of the cycle
    # length so the sine stays continuous within a concept).
    concept_sequence = [
        (0, 2000),  # original mean
        (1, 3000),  # drifted concept 1
        (0, 1000),  # back to original mean
        (2, 4000),  # drifted concept 2
        (0, 1500),  # back to original mean
        (3, 2500),  # drifted concept 3
    ]
    drifted_df = make_drifted_data(concept_sequence)
    drifted_df.to_csv("dataset/new_data_autoencoder.csv",
                      sep=";", index=False)
    print(f"Drifted data: {len(drifted_df)} samples "
          f"-> dataset/new_data_autoencoder.csv")
    print("Concept sequence:", [c for c, _ in concept_sequence])
    print("Concept lengths: ", [n for _, n in concept_sequence])


if __name__ == "__main__":
    main()
