# Transformer from Scratch

A PyTorch implementation of the encoder-decoder Transformer architecture from *Attention Is All You Need* (Vaswani et al., 2017).

This project was built to understand how the Transformer works at the implementation level rather than treating the architecture as a black box. The code follows the main mathematical operations of the original architecture, including multi-head attention, masking, encoder-decoder cross-attention, residual connections, and feed-forward layers.

## What is implemented

- Token embeddings
- Sinusoidal positional encoding
- Scaled dot-product attention
- Multi-head attention
- Padding masks
- Causal masking for decoder self-attention
- Encoder self-attention
- Decoder masked self-attention
- Decoder cross-attention
- Position-wise feed-forward networks
- Residual connections and layer normalization
- Complete encoder-decoder Transformer
- Basic tests for the implementation

## Architecture

The model is organized as:

```text
Input tokens
     |
     v
Embedding + Positional Encoding
     |
     v
Encoder
  ├── Multi-Head Self-Attention
  ├── Residual Connection + LayerNorm
  ├── Feed-Forward Network
  └── Residual Connection + LayerNorm
     |
     | encoder output
     v
Decoder
  ├── Masked Multi-Head Self-Attention
  ├── Residual Connection + LayerNorm
  ├── Cross-Attention with encoder output
  ├── Residual Connection + LayerNorm
  ├── Feed-Forward Network
  └── Residual Connection + LayerNorm
     |
     v
Linear Projection
     |
     v
Output logits
```

The default model configuration uses 6 encoder blocks, 6 decoder blocks, 8 attention heads, and an embedding dimension of 512.

## The main idea: attention

The central operation is scaled dot-product attention:

$$
\mathrm{Attention}(Q,K,V)=
\mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

The implementation explicitly constructs the query, key, and value projections, splits them into multiple heads, applies the appropriate masks, computes attention weights, and combines the value vectors.

The decoder uses two different attention mechanisms:

1. **Masked self-attention** — the decoder can only attend to the current and previous tokens.
2. **Cross-attention** — the decoder uses its current representation as the query and attends to the encoder output through the keys and values.

## Repository structure

```text
src/
├── attention.py      # Multi-head attention
├── embed.py          # Embedding and positional encoding
├── encoder.py        # Encoder and encoder blocks
├── decoder.py        # Decoder and decoder blocks
├── transformer.py    # Complete Transformer model
├── utils.py          # Utility functions
└── test.py           # Tests

docs/
├── images/           # Supporting diagrams
└── Attention.pdf     # Attention reference material

requirements.txt
pyproject.toml
README.md
```

## Running the code

Clone the repository:

```bash
git clone https://github.com/PratyushRanjanJha/scratch-transformer.git
cd scratch-transformer
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the tests:

```bash
python src/test.py
```

## Example

A Transformer can be instantiated directly from `src/transformer.py`:

```python
import torch
from src.transformer import Transformer

model = Transformer(
    embed_dim=512,
    src_vocab_size=10000,
    target_vocab_size=10000,
    seq_len=100,
    num_blocks=6,
    expansion_factor=4,
    heads=8,
    dropout=0.1,
    pad_token_id=0
)

source = torch.tensor([[1, 2, 3, 4, 0, 0]])
target = torch.tensor([[5, 6, 7, 0, 0, 0]])

logits = model(source, target)
print(logits.shape)
```

The output has shape:

```text
(batch_size, target_sequence_length, target_vocab_size)
```

## What I wanted to understand

The main purpose of this project was to connect the mathematics of a Transformer to an actual PyTorch implementation.

In particular, the implementation makes it possible to trace the flow from

```text
input tokens
    ↓
embeddings
    ↓
Q, K, V projections
    ↓
attention scores
    ↓
softmax attention weights
    ↓
weighted value vectors
    ↓
encoder / decoder blocks
    ↓
output logits
```

This makes the repository useful as a reference while studying the original Transformer architecture and as a base for further experiments.

## References

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Jay Alammar, [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)
- Sasha Rush, [The Annotated Transformer](http://nlp.seas.harvard.edu/annotated-transformer/)
- Sebastian Raschka, [Understanding and Coding the Self-Attention Mechanism](https://sebastianraschka.com/blog/2023/self-attention-from-scratch.html)
