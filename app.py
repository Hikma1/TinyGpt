
import streamlit as st
import torch
import tiktoken

from tiny_gpt import TinyGPT

st.set_page_config(
    page_title="Tiny GPT",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 Tiny GPT")
st.caption("A small GPT-style language model trained from scratch")
st.markdown("Enter a prompt and let Tiny GPT continue the text.")

@st.cache_resource
def load_model():
    checkpoint = torch.load(
        "tiny_gpt_checkpoint.pt",
        map_location="cpu",
        weights_only=True
    )

    model = TinyGPT(**checkpoint["config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    tokenizer = tiktoken.get_encoding("gpt2")
    return model, tokenizer

try:
    model, tokenizer = load_model()
    st.success("Model loaded successfully")

    prompt = st.text_area(
        "Your prompt",
        value="First Citizen:",
        height=100
    )

    max_tokens = st.slider(
        "Tokens to generate",
        min_value=20,
        max_value=150,
        value=60
    )

    if st.button("✨ Generate text", type="primary"):
        if not prompt.strip():
            st.warning("Please enter a prompt.")
        else:
            ids = tokenizer.encode(prompt)
            if not ids:
                st.warning("Please enter a prompt that produces tokens.")
            else:
                generated = torch.tensor([ids])

                with st.spinner("Generating text..."):
                    with torch.no_grad():
                        for _ in range(max_tokens):
                            context = generated[:, -model.context_length:]
                            logits = model(context)
                            next_id = torch.multinomial(
                                torch.softmax(logits[:, -1, :] / 0.8, dim=-1),
                                num_samples=1
                            )
                            generated = torch.cat(
                                [generated, next_id], dim=1
                            )

                st.subheader("Generated text")
                st.markdown("**Your prompt**")
                st.info(prompt)

                continuation = tokenizer.decode(
                       generated[0, len(ids):].tolist()
)

                st.markdown("**Generated continuation**")
                st.write(continuation)

                st.caption(
    "Tiny GPT is an experimental model trained from scratch "
    "on Shakespeare text. Generated text may be incoherent."
)

except FileNotFoundError:
    st.error(
        "Model checkpoint not found. Run `python tiny_gpt.py` first."
    )
except Exception as e:
    st.error(f"Could not load the model: {e}")
