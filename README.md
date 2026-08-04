# Tiny Transformer

Maintainer: Steve (@medixsteve)

Tiny Transformer is an educational, tiny GPT-style Transformer written from scratch using PyTorch. It demonstrates the core pieces of a decoder-only language model in a compact, readable script.

The implementation includes:

- A character-level tokenizer
- Token and positional embeddings
- Causal multi-head self-attention
- Feedforward layers
- Layer normalization and residual connections
- A basic training loop
- Autoregressive text generation

This project is intended for learning and experimentation. Its small model, tiny built-in training sample, and simple greedy generation method are not designed for production use or practical language-model tasks.

## Requirements

- Python 3
- PyTorch

## Installation

Create and activate a virtual environment.

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python tiny_transformer.py
```

The script trains on a short, fictional educational passage for 500 steps and then prints generated text. Output quality will be limited and may vary with the environment.

## Possible Learning Extensions

- Plot training loss
- Experiment with a word-level or subword tokenizer
- Add optional checkpoint saving
- Train on an appropriate public or synthetic dataset
- Compare generation strategies
