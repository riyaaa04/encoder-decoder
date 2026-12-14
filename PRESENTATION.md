# Presentation: Encoder-Decoder Translation Demo

---

## Slide 1: Title
**Case Study 13: Encoder-Decoder Neural Machine Translation**
- **Task**: English-to-Hindi Sequence-to-Sequence Translation
- **Tech Stack**: Python, PyTorch, Bidirectional GRU + Bahdanau Attention

---

## Slide 2: Problem Statement & Objectives
- **Problem**: Bridge language barriers in real time while handling differing word orders (English SVO → Hindi SOV) and scripts (Latin → Devanagari).
- **Objectives**:
  - Build an end-to-end Encoder-Decoder NMT prototype from scratch
  - Evaluate with Exact Match, BLEU-1, BLEU-4, and Latency
  - Identify limitations and Responsible AI safeguards

---

## Slide 3: System Architecture
- **Encoder**: Embedding (`64d`) + Bidirectional GRU (`128d` × 2)
- **Attention**: Bahdanau Additive Attention aligns source & target tokens dynamically
- **Decoder**: Autoregressive GRU + Linear/Softmax output layer

---

## Slide 4: Data & Training Pipeline
- **Corpus**: 40 curated EN–HI parallel sentences (EN vocab: `115`, HI vocab: `128`)
- **Preprocessing**: Lowercasing English, NFC Unicode normalization for Devanagari matras, `<SOS>`, `<EOS>`, `<PAD>`, `<UNK>`
- **Training**: 120 epochs on CPU in **14.77s** (Loss: `4.6280` → `0.0009`)

---

## Slide 5: Evaluation & 5 Test Cases
- **Corpus Metrics**: `100.0%` Exact Match | BLEU-1: `1.0000` | BLEU-4: `0.9801` | Latency: `1.84 ms`
- **Key Observation**:
  - In-domain sentences (`hello how are you` → `नमस्ते आप कैसे हैं`) translate accurately.
  - OOV stress test (`the quantum computer is broken`) exposes `<UNK>` hallucination.

---

## Slide 6: Limitations, Future Scope & Responsible AI
- **Limitations**: Small dataset, word-level `<UNK>` tokens, greedy decoding.
- **Future Scope**: Subword tokenization (BPE/SentencePiece), pretrained Transformers (`Helsinki-NLP/opus-mt-en-hi`), Beam Search.
- **Responsible AI**: Flag low-confidence/OOV inputs, audit for gender bias, disclose AI-generated output.
