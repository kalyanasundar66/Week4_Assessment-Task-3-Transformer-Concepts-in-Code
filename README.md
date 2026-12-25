# Transformer Concepts in Code

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![NumPy](https://img.shields.io/badge/NumPy-Numerical_Computing-013243)
![Hugging%20Face](https://img.shields.io/badge/Hugging%20Face-Transformers-yellow)
![Status](https://img.shields.io/badge/Status-Completed-success)

## 1. Project Overview

This project demonstrates the fundamental concepts behind Transformer architecture through practical Python implementations.

The project explores how self-attention calculates relationships between tokens, how multi-head attention captures different relationships, and how positional encoding provides sequence-order information.

It also demonstrates pretrained language models using Hugging Face Transformers:

- BERT for masked language prediction.
- GPT-2 for autoregressive text generation.

### Scenario

A company wants to understand what Large Language Models (LLMs) can and cannot do before building AI-powered products.

This project demonstrates important Transformer concepts, implements attention mechanisms using NumPy, explores positional encoding, and evaluates pretrained language models through practical examples.

## 2. Project Objectives

1. Implement single-head self-attention using NumPy.
2. Calculate Query (Q), Key (K), and Value (V) matrices.
3. Implement scaled dot-product attention and row-wise softmax.
4. Extend single-head attention to two-head multi-head attention.
5. Concatenate attention heads and apply output projection.
6. Implement sinusoidal positional encoding for 10 positions and 8 dimensions.
7. Visualize positional encoding using Matplotlib.
8. Demonstrate BERT fill-mask using Hugging Face.
9. Demonstrate GPT-2 text generation using Hugging Face.
10. Explain encoder-only and decoder-only architectures and why Transformers replaced traditional RNN-based approaches.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| NumPy | Matrix operations and attention implementation |
| Matplotlib | Positional encoding visualization |
| Hugging Face Transformers | Pretrained language models |
| PyTorch | Deep learning framework |
| BERT | Masked language prediction |
| GPT-2 | Text generation |
| Git and GitHub | Version control and project submission |
 
## 4. Project Structure

```text
Transformer-Concepts-in-Code/
│
├── src/
│   ├── __init__.py
│   ├── single_head_attention.py
│   ├── multi_head_attention.py
│   ├── positional_encoding.py
│   └── huggingface_examples.py
│
├── outputs/
│   ├── .gitkeep
│   └── positional_encoding.png
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

### File Descriptions

| File | Description |
|---|---|
| `main.py` | Executes the core Transformer demonstrations |
| `single_head_attention.py` | Implements scaled dot-product self-attention |
| `multi_head_attention.py` | Implements two-head attention and output projection |
| `positional_encoding.py` | Generates and visualizes sinusoidal positional encoding |
| `huggingface_examples.py` | Demonstrates BERT and GPT-2 |
| `requirements.txt` | Contains project dependencies |
| `outputs/` | Stores generated visualization |

## 5. Implementation Details

### 5.1 Single-Head Self-Attention

Self-attention allows each token to calculate its relationship with other tokens in a sequence.

The implementation uses three matrices:

- **Query (Q):** Represents what information a token is looking for.
- **Key (K):** Represents the information available from each token.
- **Value (V):** Contains the information used to calculate the attention output.

#### Mathematical Formula

**Step 1: Calculate attention scores**

```text
Scores = Q × Kᵀ / √d
```

**Step 2: Apply row-wise softmax**

```text
Attention Weights = Softmax(Scores)
```

**Step 3: Calculate attention output**

```text
Output = Attention Weights × V
```

Here, `d` represents the dimension of the Query and Key vectors.

#### Implementation

The implementation uses:

- A sample input matrix containing four tokens.
- Query, Key, and Value projection matrices.
- Scaled dot-product attention.
- Numerically stable row-wise softmax.
- Attention output calculation.

#### Expected Output

```text
ATTENTION WEIGHTS (4x4):

[[0.1151 0.2454 0.0477 0.5918]
 [0.1314 0.3794 0.1446 0.3447]
 [0.0084 0.4007 0.0057 0.5852]
 [0.5030 0.0647 0.3352 0.0971]]

ROW SUMS:

[1. 1. 1. 1.]

SUCCESS: Every attention row sums to 1.0
```

The attention matrix contains four rows and four columns because the input sequence contains four tokens.

Each row sums to 1.0 because softmax converts the attention scores into probability distributions.

### 5.2 Multi-Head Attention

Multi-head attention extends single-head self-attention by calculating multiple attention representations independently.

This project implements two attention heads.

#### Implementation Steps

1. Create separate Query, Key, and Value projection matrices for each head.
2. Calculate scaled dot-product attention independently.
3. Apply softmax to each attention score matrix.
4. Calculate the output of each attention head.
5. Concatenate the two attention outputs.
6. Apply an output projection matrix.

#### Concatenation

Each attention head produces an output of shape:

```text
(4, 4)
```

After concatenating two heads:

```text
Concatenated Output: (4, 8)
```

After output projection:

```text
Final Output: (4, 4)
```

This demonstrates how multiple attention heads can learn different relationships between tokens.

### 5.3 Sinusoidal Positional Encoding

Self-attention does not inherently represent the sequential order of tokens.

Positional encoding provides information about the position of each token in a sequence.

This project implements sinusoidal positional encoding using sine and cosine functions.

#### Mathematical Formula

For even dimensions:

```text
PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
```

For odd dimensions:

```text
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

Where:

- `pos` represents the token position.
- `i` represents the embedding dimension index.
- `d_model` represents the embedding dimension.

#### Implementation Configuration

| Parameter | Value |
|---|---:|
| Number of positions | 10 |
| Embedding dimensions | 8 |
| Output matrix shape | (10, 8) |

#### Visualization

The generated heatmap displays the positional encoding values across token positions and embedding dimensions.

![Sinusoidal Positional Encoding](outputs/positional_encoding.png)

**Visualization observations:**

- X-axis represents embedding dimensions.
- Y-axis represents token positions.
- Colors represent sinusoidal encoding values.
- Different dimensions have different frequencies.
- Sine and cosine functions create distinct positional patterns.

The visualization is saved as:

```text
outputs/positional_encoding.png
```

### 5.4 Hugging Face BERT – Fill-Mask

BERT (Bidirectional Encoder Representations from Transformers) is an encoder-only Transformer model.

It uses bidirectional context to understand relationships between words.

This project demonstrates BERT using the Hugging Face `fill-mask` pipeline.

#### Model

```text
google-bert/bert-base-uncased
```

#### Input

```text
Transformers use [MASK] to understand context.
```

#### Observed Predictions

| Predicted word | Score |
|---|---:|
| language | 0.2737 |
| languages | 0.0222 |
| technology | 0.0144 |

The model predicts possible words for the masked position and assigns a probability score to each prediction.

### 5.5 Hugging Face GPT-2 – Text Generation

GPT-2 is a decoder-only Transformer model.

It uses causal self-attention to predict the next token based on previously generated tokens.

This project demonstrates GPT-2 using the Hugging Face `text-generation` pipeline.

#### Model

```text
openai-community/gpt2
```

#### Input Prompt

```text
Artificial intelligence can help businesses
```

#### Observed Generated Output

```text
Artificial intelligence can help businesses to better
understand their customers' needs and preferences.
```

The generated output demonstrates how GPT-2 continues a text sequence based on the supplied prompt.

The exact generated output may vary with generation settings and model execution.

## 6. Encoder-Only vs Decoder-Only Models

1. Encoder-only models such as BERT use bidirectional self-attention to understand context from both left and right directions.
2. They are suitable for classification, sentiment analysis, named entity recognition and fill-mask tasks.
3. Decoder-only models such as GPT-2 use causal self-attention to predict the next token based on previous tokens.
4. They are suitable for text generation, conversational AI and content completion.
5. Transformers replaced traditional RNN-based approaches in many sequence tasks because self-attention enables parallel processing of tokens during training and captures long-range relationships more directly.
6. Multi-head attention and positional encoding help Transformers understand token relationships and sequence order.

## 7. Installation and Setup

### Prerequisites

- Python 3.11 or a compatible Python version.
- pip package manager.
- Git.
- Internet connection for downloading pretrained Hugging Face models.

### Step 1: Clone the Repository

```bash
git clone https://github.com/kalyanasundar66/Week4_Assessment-Task-3-Transformer-Concepts-in-Code.git
```

### Step 2: Navigate to the Project

```bash
cd Week4_Assessment-Task-3-Transformer-Concepts-in-Code
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
python -m pip install --upgrade pip
```

```bash
pip install -r requirements.txt
```

## 8. Running the Project

### Run Core Transformer Demonstrations

```bash
python main.py
```

This executes:

1. Single-head self-attention.
2. Multi-head attention.
3. Sinusoidal positional encoding.
4. Positional encoding visualization.

### Run Hugging Face Demonstrations

```bash
python -m src.huggingface_examples
```

This executes:

1. BERT fill-mask prediction.
2. GPT-2 text generation.

The first execution downloads the pretrained model weights and tokenizer files. Subsequent executions can use the local Hugging Face cache.

## 9. Requirements File

The project dependencies are:

```text
numpy
matplotlib
transformers
torch
```

## 10. Expected Project Results

| Component | Expected result | Status |
|---|---|---|
| Single-head attention | 4 × 4 attention matrix | Completed |
| Softmax verification | Every row sums to 1.0 | Completed |
| Attention output | Calculated using attention weights and V | Completed |
| Multi-head attention | Two attention heads | Completed |
| Concatenation | Shape (4, 8) | Completed |
| Output projection | Shape (4, 4) | Completed |
| Positional encoding | Shape (10, 8) | Completed |
| Visualization | Positional encoding heatmap | Completed |
| BERT | Fill-mask predictions | Completed |
| GPT-2 | Generated text | Completed |

## 11. Limitations

- The attention implementations use randomly initialized projection matrices and are not trained neural network models.
- The NumPy implementation demonstrates fundamental attention calculations rather than a complete Transformer architecture.
- The project uses a small sample input sequence for demonstration.
- The positional encoding implementation uses fixed sequence length and embedding dimensions.
- BERT and GPT-2 are pretrained models and their predictions or generated text may not always be factually correct.
- GPT-2 generation depends on the prompt and generation configuration.
- Downloading pretrained models requires an internet connection unless the models are already cached locally.
- This project is an educational demonstration and is not intended for production deployment.

## 12. Key Learnings

Through this project, the following concepts were implemented and explored:

- Query, Key, and Value representations.
- Scaled dot-product self-attention.
- Softmax and attention probability distributions.
- Multi-head attention.
- Attention head concatenation and output projection.
- Sinusoidal positional encoding.
- Encoder-only and decoder-only architectures.
- BERT masked language modeling.
- GPT-2 autoregressive text generation.
- Practical use of Hugging Face Transformers.

## 13. Conclusion

This project demonstrates the fundamental building blocks of Transformer architecture through practical Python implementations.

Single-head and multi-head attention were implemented using NumPy, and positional encoding was generated and visualized using Matplotlib.

Pretrained BERT and GPT-2 models were also successfully executed using Hugging Face Transformers to demonstrate masked word prediction and text generation.

The project provides a practical understanding of how Transformers process token relationships, represent positional information, and support modern Natural Language Processing applications.

## 14. Author

**Kalyana Sundar**

GitHub: [@kalyanasundar66](https://github.com/kalyanasundar66)

Project Repository:

[Week4 Assessment – Task 3: Transformer Concepts in Code](https://github.com/kalyanasundar66/Week4_Assessment-Task-3-Transformer-Concepts-in-Code)

---

**Assessment:** Week 4 – Task 3: Transformer Concepts in Code
