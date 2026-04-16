# AM 2026
# for WMCE.LGM

import numpy as np
import pandas as pd
from numpy.random import Generator

# Feature definitions
# Each row = one customer segment's average monthly purchases per category
FEATURE_NAMES: list[str] = [
    "groceries" ,
    "electronics" ,
    "clothing" ,
    "sports" ,
    "beauty" ,
    "books"
]

def build_random_customers_dataset():

    # Reproducibility
    rng: Generator = np.random.default_rng(
        seed=123
    )

    # Dataset shape
    N_SAMPLES_PER_CLASS: int   = 200    # samples per customer segment
    N_CLASSES:           int   = 5      # customer segments: 0=Inactive ... 4=VIP
    NOISE_STD:           float = 2.0    # how much variation around the mean

    # Shape: (N_CLASSES, n_features)
    # Row 0 = Inactive, Row 1 = Occasional, Row 2 = Regular,
    # Row 3 = Frequent,  Row 4 = VIP
    CLASS_MEANS: np.ndarray = np.array([
        [ 1,  0,  0,  0,  0,  1],   # 0 — Inactive
        [ 4,  1,  2,  1,  1,  2],   # 1 — Occasional
        [ 8,  3,  4,  3,  3,  4],   # 2 — Regular
        [14,  6,  7,  6,  6,  7],   # 3 — Frequent
        [20, 12, 13, 11, 10, 12],   # 4 — VIP
    ])

    # Sample generation
    X_parts: list[np.ndarray]  = []
    y_parts: list[np.ndarray]  = []

    iterator: enumerate = enumerate(CLASS_MEANS)
    for class_idx, means in iterator:
        """
        class_idx will iterate from 0 to 4
        means will iterate from CLASS_MEANS[0] to CLASS_MEANS[4]
        """
        class_idx: int = class_idx
        means:np.ndarray = means

        # Draw floats from a normal distribution centred on the class means
        # each samples_float is an array shaped (200, 6) because of the requested size
        """
        NOISE_STD = 2.0 means roughly:
        - ~68% of drawn values will land within ±2 of the mean
        - ~95% will land within 4 of the mean
        - ~99.7% will land within 6 of the mean
        """

        samples_float:   np.ndarray = rng.normal(
            loc   = means,
            scale = NOISE_STD,
            size  = (N_SAMPLES_PER_CLASS, len(FEATURE_NAMES))
        )

        # round up rounds to the nearest integer:
        # if the decimal part is >0.5 run up (away from zero)
        # if the decimal part is <0.5 run down (toward zero)
        # if the decimal part is exactly 0.5, round to the nearest even number (2.5 to 2 and NOT to 3!)
        samples_rounded:np.ndarray = np.round (samples_float)

        # Round to integers, clip to 0 (no negative purchases)
        # samples_int is shaped (200, 6) and its values are the samples_float after np.round
        samples_int: np.ndarray = np.clip(
            samples_rounded,
            0,
            None
        ).astype(int)

        X_parts.append(
            samples_int
        )

        an_array_with_all_ints_identical_representing_a_class: np.ndarray = np.full(
            N_SAMPLES_PER_CLASS, # if there are N_SAMPLES_PER_CLASS arrays, each will have a corresponding class
            class_idx,
            dtype=int
        )
        """
        gradually build a list of np.ndarray objects #classes x N_SAMPLES_PER_CLASS:
        [ [0, ... 0] , [1, ... 1] ... [4, ...4] ]
        """
        y_parts.append(
            an_array_with_all_ints_identical_representing_a_class
        )
    # for

    X: np.ndarray = np.vstack(X_parts)   # shape: (1000, 6)
    y: np.ndarray = np.hstack(y_parts)   # shape: (1000,)

    """
    X[0]   →  [7, 2, 5, 3, 1, 4]   ->  y[0] = 0  (Inactive)
    X[1]   →  [8, 3, 4, 2, 3, 5]   ->  y[1] = 0  (Inactive)
    ...
    X[200] →  [4, 1, 2, 0, 1, 3]   ->  y[200] = 1  (Occasional)
    ...
    X[999] →  [19, 11, 14, 10, 9, 13] -> y[999] = 4  (VIP)
    """

    # Shuffle so classes aren't in order
    shuffle_idx: np.ndarray = rng.permutation(len(y))
    X, y = X[shuffle_idx], y[shuffle_idx]

    return X, y
# def build_random_customers_dataset

if __name__ == "__main__":
    # example of a dataset
    X, y = build_random_customers_dataset()
    df: pd.DataFrame = pd.DataFrame(X, columns=FEATURE_NAMES)
    df["segment"]    = y
    print(df.head(10).to_string(index=False))
    print(f"\nClasses present: {np.unique(y)}")
    print(f"Dataset shape:   {X.shape}")