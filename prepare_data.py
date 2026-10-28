
import torch
import tiktoken
from datasets import load_dataset

# 1. Initialize the GPT-2 tokenizer
tokenizer = tiktoken.get_encoding("gpt2")
VOCAB_SIZE = tokenizer.n_vocab

# 2. Test five tokenizer examples
examples = [
    "Hello, world!",
    "The future of technology.",
    "To be or not to be.",
    "Machine learning is interesting.",
    "First Citizen: Before we proceed."
]

print("TOKENIZER EXAMPLES")
for sentence in examples:
    token_ids = tokenizer.encode_ordinary(sentence)
    decoded = tokenizer.decode(token_ids)

    print(f"\nOriginal: {sentence}")
    print(f"Token IDs: {token_ids}")
    print(f"Decoded: {decoded}")

    assert decoded == sentence, "Encode/decode test failed!"
    assert all(0 <= token_id < VOCAB_SIZE for token_id in token_ids)

print("\nAll tokenizer checks passed!")

# 3. Load the text dataset using Hugging Face datasets
dataset = load_dataset("text", data_files={"train": "input.txt"})
splits = dataset["train"].train_test_split(
    test_size=0.1,
    seed=42
)

train_text = "\n".join(splits["train"]["text"])
validation_text = "\n".join(splits["test"]["text"])

# 4. Convert text into token IDs
train_ids = tokenizer.encode_ordinary(train_text)
validation_ids = tokenizer.encode_ordinary(validation_text)

train_data = torch.tensor(train_ids, dtype=torch.long)
validation_data = torch.tensor(validation_ids, dtype=torch.long)

print("\nDATASET INFORMATION")
print("Training tokens:", len(train_data))
print("Validation tokens:", len(validation_data))
print("Vocabulary size:", VOCAB_SIZE)

# 5. Create a batch of shifted input and target sequences
def get_batch(data, batch_size=4, context_length=64):
    assert context_length > 0
    assert batch_size > 0
    assert len(data) > context_length

    starts = torch.randint(
        0,
        len(data) - context_length,
        (batch_size,)
    )

    inputs = torch.stack([
        data[i:i + context_length] for i in starts
    ])

    targets = torch.stack([
        data[i + 1:i + context_length + 1] for i in starts
    ])

    return inputs, targets

# 6. Verify that batching works correctly
x, y = get_batch(train_data, batch_size=4, context_length=64)

assert x.shape == (4, 64)
assert y.shape == (4, 64)
assert torch.equal(x[:, 1:], y[:, :-1])
assert torch.all(x >= 0) and torch.all(x < VOCAB_SIZE)
assert torch.all(y >= 0) and torch.all(y < VOCAB_SIZE)

print("\nBATCH CHECKS PASSED")
print("Input shape:", x.shape)
print("Target shape:", y.shape)
print("First input tokens:", x[0, :10].tolist())
print("First target tokens:", y[0, :10].tolist())

# 7. Save the prepared data for training
torch.save({
    "train": train_data,
    "validation": validation_data
}, "tokenized_data.pt")

print("\nSaved tokenized_data.pt successfully!")
