import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def positional_encoding(position, d_model):
    if position <= 0:
        raise ValueError("Position must be greater than 0")

    if d_model <= 0:
        raise ValueError("d_model must be greater than 0")

    encoding = np.zeros((position, d_model))

    for pos in range(position):

        for i in range(d_model):

            if i % 2 == 0:

                encoding[pos, i] = np.sin(
                    pos / (10000 ** (i / d_model))
                )

            else:

                encoding[pos, i] = np.cos(
                    pos / (10000 ** ((i - 1) / d_model))
                )

    return encoding


def plot_positional_encoding():

    positions = 10
    dimensions = 8

    encoding = positional_encoding(
        positions, dimensions
    )

    print("\nPOSITIONAL ENCODING:")
    print(np.round(encoding, 4))

    plt.figure(figsize=(10, 5))

    plt.imshow(
        encoding,
        cmap="viridis",
        aspect="auto"
    )

    plt.colorbar(label="Encoding Value")

    plt.xlabel("Embedding Dimension")
    plt.ylabel("Position")

    plt.title("Sinusoidal Positional Encoding")

    plt.xticks(range(dimensions))
    plt.yticks(range(positions))

    plt.tight_layout()

    # Save visualization relative to the project root
    project_root = Path(__file__).resolve().parent.parent
    output_dir = project_root / "outputs"

    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "positional_encoding.png"

    plt.savefig(output_path, dpi=150)

    print(f"\nVisualization saved successfully: {output_path}")

    # Display the plot without blocking the remaining execution.
    plt.show(block=False)
    plt.pause(2)
    plt.close()

    return encoding


if __name__ == "__main__":
    plot_positional_encoding()