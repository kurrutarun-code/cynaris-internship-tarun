"""Week 1: NumPy fundamentals exercises for Machine Learning."""

from __future__ import annotations

import numpy as np


def z_score_normalize(values: np.ndarray) -> np.ndarray:
    """Standardize an array so it has mean 0 and standard deviation 1."""
    std = values.std()
    if std == 0:
        return np.zeros_like(values, dtype=float)
    return (values - values.mean()) / std


def main() -> None:
    """Run all nine required NumPy exercises."""
    print("=" * 65)
    print("WEEK 1 — NUMPY FUNDAMENTALS FOR MACHINE LEARNING")
    print("=" * 65)

    # 1. Create NumPy arrays
    arr = np.array([12, 25, 38, 44, 51, 67, 73, 89], dtype=float)
    matrix_a = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)
    matrix_b = np.array([[7, 8, 9], [10, 11, 12]], dtype=float)
    print("\n1. Created Arrays")
    print(f"   1D array : {arr}")
    print(f"   Matrix A :\n{matrix_a}")

    # 2. Display array shape
    print("\n2. Array Shapes")
    print(f"   arr.shape      : {arr.shape}")
    print(f"   matrix_a.shape : {matrix_a.shape}")

    # 3. Summary statistics
    print("\n3. Descriptive Statistics")
    print(f"   Mean : {arr.mean():.2f}")
    print(f"   Std  : {arr.std():.2f}")
    print(f"   Min  : {arr.min():.2f}")
    print(f"   Max  : {arr.max():.2f}")

    # 4. Boolean masking
    mask = arr > 45
    print("\n4. Boolean Masking (values > 45)")
    print(f"   Mask           : {mask}")
    print(f"   Filtered array : {arr[mask]}")

    # 5. Matrix addition
    print("\n5. Matrix Addition (A + B)")
    print(matrix_a + matrix_b)

    # 6. Matrix multiplication (A @ B.T)
    matmul_result = matrix_a @ matrix_b.T
    print("\n6. Matrix Multiplication (A @ B.T)")
    print(matmul_result)

    # 7. Matrix transpose
    print("\n7. Matrix Transpose (A.T)")
    print(matrix_a.T)

    # 8. Broadcasting (add a 1D row bias to every row of matrix A)
    bias = np.array([10.0, 20.0, 30.0])
    print("\n8. Broadcasting (Matrix A + [10, 20, 30])")
    print(matrix_a + bias)

    # 9. Z-score normalization
    z_scores = z_score_normalize(arr)
    print("\n9. Z-Score Normalization")
    print(f"   Z-scores : {np.round(z_scores, 4)}")
    print(f"   Mean     : {z_scores.mean():.6f}, Std: {z_scores.std():.6f}")
    print("=" * 65)


if __name__ == "__main__":
    main()
