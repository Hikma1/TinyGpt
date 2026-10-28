
import torch
import torch.nn as nn
import tiktoken

# ---------------- CONFIGURATION ----------------
VOCAB_SIZE = 50257
CONTEXT_LENGTH = 64
EMBED_DIM = 32
NUM_HEADS = 4
HIDDEN_DIM = 64
BATCH_SIZE = 4
TRAIN_STEPS = 100
LEARNING_RATE = 3e-4

# ---------------- MODEL ----------------
class TinyGPT(nn.Module):
    def __init__(
        self,
        vocab_size=VOCAB_SIZE,
        context_length=CONTEXT_LENGTH,
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        hidden_dim=HIDDEN_DIM,
    ):
        super().__init__()
        self.context_length = context_length

        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(context_length, embed_dim)

        self.attention = nn.MultiheadAttention(
            embed_dim, num_heads, batch_first=True
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        self.feed_forward = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embed_dim),
        )

        self.final_norm = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size)

    def forward(self, token_ids):
        _, seq_length = token_ids.shape

        x = self.token_embedding(token_ids)
        positions = torch.arange(seq_length, device=token_ids.device)
        x = x + self.position_embedding(positions)

        # True means attention to that future position is blocked.
        mask = torch.triu(
            torch.ones(
                seq_length, seq_length,
                dtype=torch.bool, device=token_ids.device
            ),
            diagonal=1,
        )

        attention_output, _ = self.attention(
            x, x, x, attn_mask=mask, need_weights=False
        )
        x = self.norm1(x + attention_output)
        x = self.norm2(x + self.feed_forward(x))
        x = self.final_norm(x)

        return self.lm_head(x)


# ---------------- DATA ----------------
def get_batch(data, batch_size=BATCH_SIZE):
    starts = torch.randint(
        len(data) - CONTEXT_LENGTH - 1, (batch_size,)
    )
    x = torch.stack([
        data[i:i + CONTEXT_LENGTH] for i in starts
    ])
    y = torch.stack([
        data[i + 1:i + CONTEXT_LENGTH + 1] for i in starts
    ])
    return x, y


@torch.no_grad()
def evaluate(model, data, criterion):
    model.eval()
    x, y = get_batch(data)
    logits = model(x)
    loss = criterion(
        logits.reshape(-1, VOCAB_SIZE),
        y.reshape(-1),
    )
    model.train()
    return loss.item()


# ---------------- TRAINING ----------------
def main():
    torch.manual_seed(42)

    data = torch.load("tokenized_data.pt", map_location="cpu")
    train_data = data["train"]
    val_data = data["validation"]

    model = TinyGPT()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE
    )

    print("Training TinyGPT from random initialization...")
    print("Parameters:", sum(p.numel() for p in model.parameters()))

    for step in range(1, TRAIN_STEPS + 1):
        x, y = get_batch(train_data)

        logits = model(x)
        loss = criterion(
            logits.reshape(-1, VOCAB_SIZE),
            y.reshape(-1),
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step == 1 or step % 20 == 0:
            val_loss = evaluate(model, val_data, criterion)
            print(
                f"Step {step}/{TRAIN_STEPS} | "
                f"train loss: {loss.item():.4f} | "
                f"validation loss: {val_loss:.4f}"
            )

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": {
            "vocab_size": VOCAB_SIZE,
            "context_length": CONTEXT_LENGTH,
            "embed_dim": EMBED_DIM,
            "num_heads": NUM_HEADS,
            "hidden_dim": HIDDEN_DIM,
        },
    }
    torch.save(checkpoint, "tiny_gpt_checkpoint.pt")
    print("Checkpoint saved: tiny_gpt_checkpoint.pt")

    # Reload the saved checkpoint and generate a sample.
    saved = torch.load(
        "tiny_gpt_checkpoint.pt", map_location="cpu",
        weights_only=True
    )
    reloaded_model = TinyGPT(**saved["config"])
    reloaded_model.load_state_dict(saved["model_state_dict"])
    reloaded_model.eval()

    tokenizer = tiktoken.get_encoding("gpt2")
    prompt = "First Citizen:"
    ids = torch.tensor([tokenizer.encode(prompt)])

    print("\nGenerated sample:")
    with torch.no_grad():
        for _ in range(100):
            context = ids[:, -CONTEXT_LENGTH:]
            logits = reloaded_model(context)
            next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            ids = torch.cat([ids, next_id], dim=1)

    print(tokenizer.decode(ids[0].tolist()))


if __name__ == "__main__":
    main()
