"""
Interactive CLI Demo for English-to-French Encoder-Decoder Translation.
"""
from evaluate import load_model, translate_sentence


def main():
    model, src_vocab, tgt_vocab, device = load_model()
    print("Encoder-Decoder NMT Demo (English -> Hindi)")
    print("Type an English sentence and press Enter (or 'quit' to exit).\n")
    while True:
        text = input("EN > ").strip()
        if text.lower() in ("quit", "exit", "q"):
            break
        if not text:
            continue
        translation, latency_ms = translate_sentence(model, src_vocab, tgt_vocab, device, text)
        print(f"HI > {translation}  ({latency_ms:.1f} ms)\n")


if __name__ == "__main__":
    main()
