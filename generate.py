
import argparse
import torch
import tiktoken
from tiny_gpt import TinyGPT, CONTEXT_LENGTH

CHECKPOINT_PATH = "tiny_gpt_checkpoint.pt"


def load_model():
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    model = TinyGPT(**checkpoint["config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model


@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=100):
    token_ids = tokenizer.encode(prompt)

    if not token_ids:
        token_ids = [tokenizer.eot_token]

    ids = torch.tensor([token_ids], dtype=torch.long)

    for _ in range(max_new_tokens):
        context = ids[:, -CONTEXT_LENGTH:]
        logits = model(context)

        # Greedy decoding: choose the token with the highest score.
        temperature = 0.8
        probabilities = torch.softmax(logits[:, -1, :] / temperature, dim=-1)
        next_id = torch.multinomial(probabilities, num_samples=1)
        ids = torch.cat([ids, next_id], dim=1)

    return tokenizer.decode(ids[0].tolist())


def main():
    parser = argparse.ArgumentParser(
        description="Generate text using a saved TinyGPT checkpoint."
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="First Citizen:",
        help="Text prompt to continue",
    )
    parser.add_argument(
        "--tokens",
        type=int,
        default=100,
        help="Number of new tokens to generate",
    )
    args = parser.parse_args()

    if args.tokens < 1:
        parser.error("--tokens must be at least 1")

    model = load_model()
    tokenizer = tiktoken.get_encoding("gpt2")

    print("Loaded saved checkpoint. No training performed.")
    print("\nGenerated text:\n")
    print(generate(model, tokenizer, args.prompt, args.tokens))


if __name__ == "__main__":
    main()
