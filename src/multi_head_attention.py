import numpy as np
from src.single_head_attention import softmax


def multi_head_attention(X):
   
    # Fixed seed ensures reproducible weights for both attention heads.
    np.random.seed(100)

    sequence_length, input_dim = X.shape

    num_heads = 2
    head_dim = 4

    heads = []

    # Create two attention heads
    for head in range(num_heads):

        Wq = np.random.randn(input_dim, head_dim)
        Wk = np.random.randn(input_dim, head_dim)
        Wv = np.random.randn(input_dim, head_dim)

        Q = X @ Wq
        K = X @ Wk
        V = X @ Wv

        scores = (Q @ K.T) / np.sqrt(head_dim)

        weights = softmax(scores)
        # Verify that each query's attention weights sum to 1.
        assert np.allclose(weights.sum(axis=1), 1.0), \
            "Attention weights must sum to 1 for every row."

        head_output = weights @ V

        heads.append(head_output)

        print(f"\nHEAD {head + 1} ATTENTION WEIGHTS:")
        print(np.round(weights, 4))

    # Concatenate two heads
    concatenated = np.concatenate(heads, axis=1)

    print("\nCONCATENATED OUTPUT:")
    print(concatenated.shape)

    # Output projection
    W_output = np.random.randn(
        num_heads * head_dim, input_dim
    )

    final_output = concatenated @ W_output

    print("\nFINAL MULTI-HEAD OUTPUT:")
    print(np.round(final_output, 4))

    # Shape verification
    expected_concatenated_shape = (sequence_length, num_heads * head_dim)
    expected_final_shape = (sequence_length, input_dim)

    assert concatenated.shape == expected_concatenated_shape, (
        f"Expected concatenated shape {expected_concatenated_shape}, "
        f"got {concatenated.shape}"
    )

    assert final_output.shape == expected_final_shape, (
        f"Expected final output shape {expected_final_shape}, "
        f"got {final_output.shape}"
    )

    print("\nSHAPE VERIFICATION:")
    print("Concatenated Output:", concatenated.shape)
    print("Final Output:", final_output.shape)
    print("SUCCESS: Multi-head attention shapes verified!")

    return final_output


if __name__ == "__main__":

    X = np.array([
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [1, 1, 0, 0],
        [0, 0, 1, 1]
    ], dtype=float)

    multi_head_attention(X)