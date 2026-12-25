
from transformers import pipeline


def bert_fill_mask():
    print("\n========== BERT FILL-MASK ==========")

    fill_mask = pipeline(
        "fill-mask",
        model="google-bert/bert-base-uncased"
    )

    sentence = "Transformers use [MASK] to understand context."

    results = fill_mask(sentence)

    print("\nInput:", sentence)

    for result in results[:3]:
        print(
            f"Prediction: {result['token_str']} | "
            f"Score: {result['score']:.4f}"
        )


def gpt2_text_generation():
    print("\n========== GPT-2 TEXT GENERATION ==========")

    generator = pipeline(
        "text-generation",
        model="openai-community/gpt2"
    )

    prompt = "Artificial intelligence can help businesses"

    results = generator(
        prompt,
        max_new_tokens=40,
        do_sample=False,
        pad_token_id=50256
    )

    print("\nPrompt:", prompt)

    print("\nGenerated Text:")
    print(results[0]["generated_text"])

    print("\nNote: This quote and attribution are invented by GPT-2. "
          "It is an example of hallucination, a key LLM limitation.")


if __name__ == "__main__":
    bert_fill_mask()

    gpt2_text_generation()
