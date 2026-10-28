# Tiny GPT: A Small Language Model from Scratch

## Project Overview

Tiny GPT is a small decoder-only Transformer language model implemented using PyTorch. The project demonstrates the basic concepts behind GPT-style language models, including tokenization, token embeddings, positional embeddings, causal self-attention, feed-forward layers, training, evaluation, and text generation.

The model is initialized with random weights and trained from scratch on a small Shakespeare text dataset. It does not use pretrained GPT model weights.

## Objectives

- Understand the basic architecture of a GPT-style language model.
- Prepare and tokenize text using the GPT-2 tokenizer.
- Implement causal self-attention and a feed-forward network.
- Train the model to predict the next token.
- Evaluate training and validation loss.
- Save and reload a model checkpoint.
- Generate text from a user-provided prompt.

## Technologies Used

- Python
- PyTorch
- tiktoken
- Hugging Face Datasets ecosystem
- Shakespeare text dataset

## Model Architecture

The model consists of:

1. **Token Embeddings:** Convert token IDs into vector representations.
2. **Positional Embeddings:** Represent the positions of tokens in a sequence.
3. **Causal Self-Attention:** Allow each token to attend to previous tokens without accessing future tokens.
4. **Layer Normalization and Residual Connections:** Help stabilize the model's computations.
5. **Feed-Forward Network:** Process token representations.
6. **Language Modeling Head:** Produce scores for predicting the next token.

The model uses a vocabulary size of 50,257, a context length of 64 tokens, an embedding dimension of 32, four attention heads, and a feed-forward hidden dimension of 64.

The model contains approximately 3.28 million trainable parameters.

## Dataset and Tokenization

The project uses the Tiny Shakespeare text dataset. The text is divided into training and validation portions, with approximately 90% allocated to training and 10% to validation.

Text is tokenized using the GPT-2 tokenizer through `tiktoken`. The model is trained using shifted input and target sequences so that it learns to predict the next token.

## Training

The model is trained using the AdamW optimizer and cross-entropy loss. Training starts from random initialization.

The current experiment uses 100 training steps and a learning rate of 0.0003.

### Training Results

| Metric | Result |
|---|---:|
| Train loss at step 1 | 11.0420 |
| Train loss at step 100 | 10.0599 |
| Validation loss at step 100 | 10.0147 |
| Training steps | 100 |
| Trainable parameters | 3,277,361 |

The decreasing loss indicates that the model is learning from the training data. However, the generated text is still largely incoherent, showing that the current training run is insufficient for producing reliable, meaningful language.

## Text Generation

After training, the model checkpoint is saved and reloaded for inference. Given a prompt such as `First Citizen:`, the model generates additional tokens using next-token sampling.

The current model produces experimental text rather than consistently coherent Shakespeare-style dialogue.

## Project Files

- `tiny_gpt.py` — Model architecture, training, evaluation, checkpoint saving, reloading, and text generation.
- `prepare_data.py` — Dataset preparation and tokenization.
- `input.txt` — Shakespeare text dataset.
- `tokenized_data.pt` — Tokenized training and validation data.
- `tiny_gpt_checkpoint.pt` — Saved model checkpoint.

## How to Run

### 1. Install dependencies

```bash
pip install torch tiktoken datasets
```

### 2. Prepare the dataset

Ensure `input.txt` is present in the project directory, then run:

```bash
python prepare_data.py
```

### 3. Train the model and generate a sample

```bash
python tiny_gpt.py
```

The script trains the model, reports losses, saves the checkpoint, reloads it, and generates a text sample.

## Limitations

- The model is small and trained for only 100 steps in the current experiment.
- The model has not learned to generate consistently coherent text.
- The GPT-2 tokenizer vocabulary is much larger than the amount of text the model sees during training.
- The model is trained on a limited dataset and does not have the capabilities of a large pretrained language model.
- Text generation quality depends on training duration, model capacity, and the sampling method.

## Future Improvements

- Increase training steps and monitor validation loss.
- Experiment with context length, embedding dimension, and model architecture.
- Improve text generation and sampling.
- Build a simple interactive interface using Streamlit.
- Add controls for the prompt and the number of tokens to generate.

## Conclusion

This project provides a practical introduction to building a GPT-style language model from scratch. Although the current model produces limited text quality, it demonstrates the main components of a decoder-only Transformer, the next-token prediction objective, model training, evaluation, checkpointing, and inference.
