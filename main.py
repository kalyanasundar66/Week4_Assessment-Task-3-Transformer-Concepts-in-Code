from src.single_head_attention import single_head_attention
from src.multi_head_attention import multi_head_attention
from src.positional_encoding import plot_positional_encoding


def main():

    print("=" * 60)
    print("TRANSFORMER CONCEPTS IN CODE")
    print("=" * 60)

    X = [
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [1, 1, 0, 0],
        [0, 0, 1, 1]
    ]

    import numpy as np

    X = np.array(X, dtype=float)

    # Task 1: Single-head attention
    print("\n\n1. SINGLE-HEAD SELF-ATTENTION")
    single_head_attention(X)

    # Task 2: Multi-head attention
    print("\n\n2. MULTI-HEAD ATTENTION")
    multi_head_attention(X)

    # Task 3: Positional encoding
    print("\n\n3. POSITIONAL ENCODING")
    plot_positional_encoding()

    print("\n\nCORE TRANSFORMER DEMONSTRATIONS COMPLETED!")


if __name__ == "__main__":
    main()