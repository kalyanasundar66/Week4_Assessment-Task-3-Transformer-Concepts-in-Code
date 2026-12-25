import numpy as np


def softmax(x):
    """Apply numerically stable row-wise softmax."""
    x = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def single_head_attention(X):
    """
    Implement scaled dot-product self-attention.

    Steps:
    1. Create Q, K and V.
    2. Calculate Q @ K.T / sqrt(d).
    3. Apply row-wise softmax.
    4. Calculate attention output.
    """
    # Fixed seed ensures reproducible random projection matrices.
    # Re-running the program produces the same Q, K and V values.
    np.random.seed(42)

    sequence_length, input_dim = X.shape
    d = 4

    Wq = np.random.randn(input_dim, d)
    Wk = np.random.randn(input_dim, d)
    Wv = np.random.randn(input_dim, d)

    # Query, Key and Value
    Q = X @ Wq
    K = X @ Wk
    V = X @ Wv

    # Scaled dot-product attention scores
    scores = (Q @ K.T) / np.sqrt(d)

    # Attention weights
    attention_weights = softmax(scores)

    # Attention output
    output = attention_weights @ V

    print("\nQUERY MATRIX:")
    print(Q)

    print("\nKEY MATRIX:")
    print(K)

    print("\nVALUE MATRIX:")
    print(V)

    print("\nATTENTION WEIGHTS (4x4):")
    print(np.round(attention_weights, 4))

    print("\nROW SUMS:")
    print(np.sum(attention_weights, axis=1))

    print("\nATTENTION OUTPUT:")
    print(np.round(output, 4))

    # Verify that every row sums to 1
    assert np.allclose(
        attention_weights.sum(axis=1), 1.0
    )

    print("\nSUCCESS: Every attention row sums to 1.0")

    return output, attention_weights


if __name__ == "__main__":

    X = np.array([
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [1, 1, 0, 0],
        [0, 0, 1, 1]
    ], dtype=float)

    single_head_attention(X)