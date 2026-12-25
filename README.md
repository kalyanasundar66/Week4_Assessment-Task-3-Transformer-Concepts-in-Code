# Transformer Concepts in Code

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![NumPy](https://img.shields.io/badge/NumPy-Numerical_Computing-013243)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-yellow)
![Status](https://img.shields.io/badge/Status-Completed-success)

## 1. Project Overview

This project demonstrates fundamental concepts behind Transformer architecture through practical Python implementations.

It explores how self-attention calculates relationships between tokens, how multi-head attention creates multiple attention representations, and how positional encoding provides sequence-order information.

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
10. Explain encoder-only and decoder-only architectures and why Transformers became widely used instead of traditional RNN-based approaches.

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
| Git and GitHub | Version control |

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
│   ├── positional_encoding.png
│   └── huggingface_output.txt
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
| `src/single_head_attention.py` | Implements scaled dot-product self-attention |
| `src/multi_head_attention.py` | Implements two-head attention and output projection |
| `src/positional_encoding.py` | Generates and visualizes sinusoidal positional encoding |
| `src/huggingface_examples.py` | Demonstrates BERT and GPT-2 |
| `requirements.txt` | Contains pinned project dependencies |
| `outputs/` | Stores generated visualization and execution evidence |

## 5. Implementation Details

### 5.1 Single-Head Self-Attention

Self-attention allows each token to calculate its relationship with other tokens in a sequence.

The implementation uses three matrices:

- **Query (Q):** Represents what information a token is looking for.
- **Key (K):** Represents the information available from each token.
- **Value (V):** Contains the information used to calculate the attention output.

#### Mathematical Formula

Step 1: Calculate attention scores.

```text
Scores = Q × Kᵀ / √d
```

Step 2: Apply row-wise softmax.

```text
Attention Weights = Softmax(Scores)
```

Step 3: Calculate attention output.

```text
Output = Attention Weights × V
```

Where:

- `Q` represents the Query matrix.
- `K` represents the Key matrix.
- `V` represents the Value matrix.
- `Kᵀ` represents the transpose of the Key matrix.
- `d` represents the dimension of the Query and Key vectors.

#### Observed Output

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

#### Understanding the Attention Matrix

- Each row represents the attention distribution of one query token.
- Each column represents a key token receiving attention.
- Higher values indicate stronger attention between the corresponding query and key.
- Lower values indicate weaker attention.
- Every row sums to 1.0 because softmax normalizes the attention scores.

For example, in the first row, the attention weight 0.5918 indicates that the first query token assigns approximately 59.18% of its attention to the fourth key token.

### 5.2 Multi-Head Attention

Multi-head attention extends single-head self-attention by calculating multiple attention representations independently.

This project implements two attention heads.

#### Implementation Steps

1. Create separate Query, Key, and Value projection matrices for each head.
2. Calculate scaled dot-product attention independently.
3. Apply softmax to each attention score matrix.
4. Verify that every row in each head's attention matrix sums to 1.0.
5. Calculate the output of each attention head.
6. Concatenate the two attention outputs.
7. Apply an output projection matrix.
8. Verify the concatenated and final output shapes.

#### Observed Output Shapes

Each attention head produces an output of shape:

```text
(4, 4)
```

After concatenating two heads:

```text
CONCATENATED OUTPUT: (4, 8)
```

After output projection:

```text
FINAL OUTPUT: (4, 4)
```

Both attention heads passed the row-sum validation using:

```python
assert np.allclose(weights.sum(axis=1), 1.0), \
    "Attention weights must sum to 1 for every row."
```

#### Shape Verification

```text
Concatenated Output: (4, 8)
Final Output: (4, 4)

SUCCESS: Multi-head attention shapes verified!
```

Multiple attention heads allow a Transformer to represent different relationships between tokens through separate attention computations.

**Note:** The projection matrices in this educational implementation are randomly initialized and are not trained.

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
- `i` represents the index of the sine/cosine dimension pair.
- `d_model` represents the embedding dimension.

#### Implementation Configuration

| Parameter | Value |
|---|---:|
| Number of positions | 10 |
| Embedding dimensions | 8 |
| Output matrix shape | (10, 8) |

#### Visualization

The generated heatmap displays positional encoding values across token positions and embedding dimensions.

![Sinusoidal Positional Encoding](outputs/positional_encoding.png)

Visualization observations:

- X-axis represents embedding dimensions.
- Y-axis represents token positions.
- Colors represent sinusoidal encoding values.
- Different dimensions have different frequencies.
- Sine and cosine functions create distinct positional patterns.

The visualization is saved as:

```text
outputs/positional_encoding.png
```

The image is saved relative to the project root, making the output path independent of the terminal's current working directory.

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

The model predicts possible words for the masked position and assigns a score to each prediction.

The highest-scoring prediction in this execution was `language`.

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
Artificial intelligence can help businesses to better understand their customers' needs and preferences.

"We're seeing a lot of companies that are looking to automate their processes," said Mark Karpeles, chief executive of the company
```

#### Important Hallucination Observation

**Note: this quote and attribution are invented by GPT-2. It is an example of hallucination, a key LLM limitation.**

GPT-2 generates text based on learned language patterns. It does not automatically verify whether a generated quotation, person, or attribution is genuine.

This demonstrates why LLM-generated information must be fact-checked before being used in business applications or published as factual information.

#### Saved Execution Evidence

The BERT and GPT-2 execution output is saved in:

```text
outputs/huggingface_output.txt
```

This file provides evidence of the model execution without requiring reviewers to download the pretrained models and execute the examples again.

The first execution downloads the pretrained model weights and tokenizer files. Subsequent executions can use the local Hugging Face cache.

## 6. Encoder-Only vs Decoder-Only Models

1. Encoder-only models such as BERT use bidirectional self-attention to understand context from both left and right directions, making them suitable for classification, sentiment analysis, and named entity recognition.
2. Decoder-only models such as GPT-2 use causal self-attention, predicting the next token based only on previously available tokens.
3. Encoder-decoder models such as the original Transformer use an encoder to process input and a decoder to generate output, making them useful for sequence-to-sequence tasks such as translation.
4. Transformers support parallel processing of input tokens during training, unlike traditional RNNs, which process sequences step by step.
5. Self-attention helps Transformers capture relationships between distant tokens more directly, while RNNs can struggle to preserve long-range information.
6. Transformers became widely used because of their parallel training and strong context modeling, but RNNs can still be useful in certain lightweight, streaming, or resource-constrained applications.

## 7. Installation and Setup

### Prerequisites

- Python 3.11 or a compatible Python version.
- pip package manager.
- Git.
- Internet connection for downloading pretrained Hugging Face models.

The project was tested in the Python virtual environment used for development.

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
3. A printed warning explaining the GPT-2 hallucination example.

## 9. Requirements File

The project uses pinned dependency versions from the working development environment.

```text
numpy==2.5.4
matplotlib==3.11.2
torch==2.15.0
transformers==5.27.1
```

Install all dependencies using:

```bash
pip install -r requirements.txt
```

## 10. Reproducibility and Validation

Fixed random seeds are used in the attention implementations to make the randomly generated projection matrices reproducible.

Validation includes:

- Single-head attention row sums.
- Independent row-sum assertions for both multi-head attention heads.
- Concatenated output shape verification.
- Final output shape verification.
- Positional encoding shape verification.
- Saved positional encoding visualization.
- Successful BERT fill-mask execution.
- Successful GPT-2 text generation execution.

## 11. Expected Project Results

| Component | Expected result | Status |
|---|---|---|
| Single-head attention | 4 × 4 attention matrix | Completed |
| Softmax verification | Every row sums to 1.0 | Completed |
| Attention output | Calculated using attention weights and V | Completed |
| Multi-head attention | Two attention heads | Completed |
| Head row-sum validation | Both heads validated | Completed |
| Concatenation | Shape (4, 8) | Completed |
| Output projection | Shape (4, 4) | Completed |
| Positional encoding | Shape (10, 8) | Completed |
| Visualization | Positional encoding heatmap | Completed |
| BERT | Fill-mask predictions | Completed |
| GPT-2 | Generated text and hallucination warning | Completed |
| Saved model output | `outputs/huggingface_output.txt` | Completed |

## 12. Limitations

- The attention implementations use randomly initialized projection matrices and are not trained neural network models.
- The NumPy implementation demonstrates fundamental attention calculations rather than a complete Transformer architecture.
- The project uses a small sample input sequence for demonstration.
- The positional encoding implementation uses fixed sequence length and embedding dimensions for the assignment.
- BERT and GPT-2 are pretrained models, and their predictions or generated text may not always be factually correct.
- GPT-2 generation depends on the prompt and generation configuration.
- Generated quotations and attributions must be independently verified.
- Downloading pretrained models requires an internet connection unless the models are already cached locally.
- Transformers do not eliminate every limitation of RNNs or replace them in every application.
- This project is an educational demonstration and is not intended for production deployment.

## 13. Key Learnings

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
- LLM hallucinations and factual verification.
- Reproducible numerical experiments.
- Practical use of Hugging Face Transformers.

## 14. Conclusion

This project demonstrates the fundamental building blocks of Transformer architecture through practical Python implementations.

Single-head and multi-head attention were implemented using NumPy, and positional encoding was generated and visualized using Matplotlib.

Pretrained BERT and GPT-2 models were also successfully executed using Hugging Face Transformers to demonstrate masked word prediction and text generation.

The GPT-2 example illustrates an important limitation of LLMs: generated content can include fabricated quotations and attributions. Therefore, human verification is necessary before treating generated content as factual.

The project provides a practical understanding of how Transformers process token relationships, represent positional information, and support modern Natural Language Processing applications.

## 15. Author

**Kalyana Sundar**

GitHub: [@kalyanasundar66](https://github.com/kalyanasundar66)

Project Repository:

[Week 4 Assessment – Task 3: Transformer Concepts in Code](https://github.com/kalyanasundar66/Week4_Assessment-Task-3-Transformer-Concepts-in-Code)

---

**Assessment:** Week 4 – Task 3: Transformer Concepts in Code