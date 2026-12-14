"""
Evaluation script: computes BLEU-1/2/4, token accuracy, latency, and runs 5 test cases.
"""
import math
import time
from collections import Counter
import torch
from data import normalize_text, PARALLEL_CORPUS
from model import EncoderRNN, DecoderRNN, Seq2Seq


def compute_bleu(reference_tokens, candidate_tokens, max_n=4):
    """Compute smoothed sentence-level BLEU score."""
    if not candidate_tokens:
        return 0.0
    precisions = []
    for n in range(1, max_n + 1):
        ref_ngrams = Counter(tuple(reference_tokens[i:i + n]) for i in range(len(reference_tokens) - n + 1))
        cand_ngrams = Counter(tuple(candidate_tokens[i:i + n]) for i in range(len(candidate_tokens) - n + 1))
        overlap = sum((cand_ngrams & ref_ngrams).values())
        total = max(1, sum(cand_ngrams.values()))
        # Add-1 smoothing for short sentences
        precisions.append((overlap + 1) / (total + 1))

    geo_mean = math.exp(sum(math.log(p) for p in precisions) / max_n)
    bp = 1.0 if len(candidate_tokens) > len(reference_tokens) else math.exp(
        1 - len(reference_tokens) / max(1, len(candidate_tokens))
    )
    return bp * geo_mean


def load_model(checkpoint_path="model_checkpoint.pt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    src_vocab = ckpt["src_vocab"]
    tgt_vocab = ckpt["tgt_vocab"]
    encoder = EncoderRNN(src_vocab.n_words, ckpt["embed_size"], ckpt["hidden_size"]).to(device)
    decoder = DecoderRNN(tgt_vocab.n_words, ckpt["embed_size"], ckpt["hidden_size"]).to(device)
    model = Seq2Seq(encoder, decoder, device).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, src_vocab, tgt_vocab, device


def translate_sentence(model, src_vocab, tgt_vocab, device, sentence: str):
    src_ids = src_vocab.encode(sentence, add_eos=True)
    src_tensor = torch.tensor([src_ids], dtype=torch.long, device=device)
    t0 = time.perf_counter()
    pred_ids = model.translate(src_tensor)
    latency_ms = (time.perf_counter() - t0) * 1000
    return tgt_vocab.decode(pred_ids), latency_ms


def evaluate():
    model, src_vocab, tgt_vocab, device = load_model()

    bleu1_scores, bleu4_scores, latencies = [], [], []
    exact_matches = 0

    for src, tgt in PARALLEL_CORPUS:
        pred, lat = translate_sentence(model, src_vocab, tgt_vocab, device, src)
        ref_tokens = normalize_text(tgt).split()
        pred_tokens = pred.split()
        bleu1_scores.append(compute_bleu(ref_tokens, pred_tokens, max_n=1))
        bleu4_scores.append(compute_bleu(ref_tokens, pred_tokens, max_n=4))
        latencies.append(lat)
        if pred == normalize_text(tgt):
            exact_matches += 1

    print("=== Corpus Evaluation Results ===")
    print(f"Samples Evaluated : {len(PARALLEL_CORPUS)}")
    print(f"Exact Match Rate  : {exact_matches / len(PARALLEL_CORPUS) * 100:.1f}%")
    print(f"Avg BLEU-1        : {sum(bleu1_scores) / len(bleu1_scores):.4f}")
    print(f"Avg BLEU-4        : {sum(bleu4_scores) / len(bleu4_scores):.4f}")
    print(f"Avg Latency       : {sum(latencies) / len(latencies):.2f} ms/sentence\n")

    test_cases = [
        ("hello how are you", "नमस्ते आप कैसे हैं", "In-domain greeting"),
        ("i love learning artificial intelligence", "मुझे आर्टिफिशियल इंटेलिजेंस सीखना पसंद है", "In-domain technical"),
        ("where is the nearest hospital", "सबसे नजदीकी अस्पताल कहाँ है", "In-domain emergency/travel"),
        ("i speak hindi", "मैं हिंदी बोलता हूँ", "Compositional generalization"),
        ("the quantum computer is broken", "क्वांटम कंप्यूटर खराब है", "Out-of-vocabulary (OOV) stress test"),
    ]

    print("=== Minimum Demonstration Checklist: 5 Test Cases ===")
    for i, (src, expected, category) in enumerate(test_cases, 1):
        pred, lat = translate_sentence(model, src_vocab, tgt_vocab, device, src)
        print(f"Test Case {i} [{category}]")
        print(f"  Input (EN)   : {src}")
        print(f"  Expected (FR): {expected}")
        print(f"  Predicted(FR): {pred}")
        print(f"  Latency      : {lat:.2f} ms\n")


if __name__ == "__main__":
    evaluate()
