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

The model is trained from random initialization using the Adam optimizer and cross-entropy loss. The training objective is next-token prediction.

The current experiment uses 100 training steps, a learning rate of `0.0003`, a batch size of 4, and a context length of 64 tokens.

### Training Results

| Metric | Result |
|---|---:|
| Training loss at step 1 | 11.0711 |
| Training loss at step 100 | 9.9889 |
| Validation loss at step 100 | 10.0407 |
| Training steps | 100 |
| Learning rate | 0.0003 |
| Optimizer | Adam |
| Trainable parameters | 3,277,361 |

Both training and validation loss decreased during the experiment, indicating that the model learned from the dataset. However, the generated text remains largely incoherent because the model is small and has undergone only limited training.

## Text Generation and Sample Outputs

After training, the model saves its weights and configuration to `tiny_gpt_checkpoint.pt`. The separate `generate.py` script loads this checkpoint and generates text without retraining.

The following are excerpts from actual generation runs:

**Sample 1 — Prompt: `First Citizen:`**

```text
First Citizen: tutorials excuses interfere Registrycrime025 Richmondafort Champions BoltonoreAndOnline...
```

**Sample 2 — Prompt: `To be or not to be`**

```text
To be or not to beees Italian Altern assured Row metblogspot Hind McGCF Hailifle Reward...
```

**Sample 3 — Prompt: `ROMEO:`**

```text
ROMEO:kies fuelslittle is unmrnaltPearTimes Billboard coffersouncingsaw Collins keeping pleasure...
```

These examples demonstrate that the model can generate text from different prompts. However, the outputs are not consistently coherent or grammatically meaningful. This is a limitation of the current training run rather than evidence of a production-ready language model.

## Project Files

- `prepare_data.py` — Loads the local Shakespeare text using the Hugging Face Datasets library, tokenizes the text, creates training and validation splits, and checks batch correctness.
- `tiny_gpt.py` — Defines the Transformer architecture, training and evaluation loops, checkpoint saving, and sample generation.
- `generate.py` — Loads the saved checkpoint and performs inference without retraining.
- `app.py` — Provides the Streamlit user interface.
- `input.txt` — Shakespeare text dataset.
- `tokenized_data.pt` — Saved training and validation token IDs.
- `tiny_gpt_checkpoint.pt` — Saved model weights and configuration.
- `README.md` — Project documentation.

## How to Run

### 1. Install dependencies

```bash
pip install torch tiktoken datasets streamlit
```

### 2. Prepare the dataset

Ensure `input.txt` is in the project directory, then run:

```bash
python prepare_data.py
```

This prepares the tokenized data and performs tokenizer and batch checks.

### 3. Train the model

```bash
python tiny_gpt.py
```

This trains the model, reports training and validation losses, saves the checkpoint, and generates a sample.

### 4. Generate text without retraining

```bash
python generate.py --prompt "First Citizen:" --tokens 50
```

You can change the prompt and the number of generated tokens.

### 5. Run the web interface

```bash
python -m streamlit run app.py
```

Open the local URL printed in the terminal, usually `http://localhost:8501`, to use the application.

## Limitations

- The model has only been trained for 100 steps.
- Generated text is largely incoherent and does not consistently resemble meaningful Shakespearean dialogue.
- The GPT-2 tokenizer vocabulary is large relative to the training performed in this experiment.
- The dataset is limited in size and domain.
- Text quality depends on training duration, model capacity, and the generation strategy.
- The current web application uses Streamlit with integrated Python inference logic; it does not provide a separate FastAPI, Flask, or Django API server.

## Future Improvements

- Train for more steps and monitor validation loss.
- Experiment with model dimensions and context length.
- Improve generation strategies and evaluate output quality.
- Add automated tests for tokenizer round-trips, shifted targets, vocabulary bounds, and checkpoint loading.
- If required by the assignment, implement a separate FastAPI, Flask, or Django API with a frontend that calls the API.
