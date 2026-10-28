
from pathlib import Path
import torch
import tiktoken

# Read the dataset
text = Path("input.txt").read_text(encoding="utf-8")
print("Dataset loaded:", len(text), "characters")

# Split into training and validation sets
split = int(0.9 * len(text))
train_text = text[:split]
val_text = text[split:]

# Tokenize using GPT-2 encoding
tokenizer = tiktoken.get_encoding("gpt2")

train_data = torch.tensor(
    tokenizer.encode_ordinary(train_text), dtype=torch.long
)
val_data = torch.tensor(
    tokenizer.encode_ordinary(val_text), dtype=torch.long
)

# Save tokenized data
torch.save(
    {"train": train_data, "validation": val_data},
    "tokenized_data.pt"
)

print("Data preparation complete!")
print("Training tokens:", len(train_data))
print("Validation tokens:", len(val_data))
print("Vocabulary size:", tokenizer.n_vocab)
