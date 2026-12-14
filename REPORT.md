# Case Study 13: Encoder-Decoder Translation Demo

## 1. Problem Statement & Domain Understanding
Multilingual communication is a core requirement in global customer support, healthcare, travel, and enterprise software. Traditional rule-based translation systems struggle with idioms and word-order differences (e.g., English Subject-Verb-Object vs. French adjective placement). Neural Machine Translation (NMT) using an **Encoder-Decoder** architecture with **Attention** solves this by learning continuous semantic representations of source sentences and dynamically aligning target words during generation.

## 2. Architecture Diagram
```mermaid
flowchart LR
    A["Input Sentence (EN)"] --> B["Tokenizer & Embedding"]
    B --> C["Bidirectional GRU Encoder"]
    C --> D["Encoder Hidden States (h1..hn)"]
    C --> E["Initial Decoder State"]
    D --> F["Bahdanau Attention"]
    E --> G["GRU Decoder"]
    F --> G
    G --> H["Linear + Softmax"]
    H --> I["Translated Sentence (FR)"]
```

### Component Breakdown
- **Encoder (`EncoderRNN`)**: Embedding layer (`dim=64`) followed by a Bidirectional GRU (`hidden_size=128` per direction) that captures both left-to-right and right-to-left context.
- **Attention (`BahdanauAttention`)**: Additive attention computes alignment scores between the current decoder hidden state and all encoder outputs, producing a dynamic context vector.
- **Decoder (`DecoderRNN`)**: Autoregressive GRU that combines the previous target token embedding, the attention context vector, and the previous hidden state to predict the next French token.

## 3. Methodology
1. **Data Collection & Preprocessing (`data.py`)**: 40 curated English-to-French parallel sentences covering greetings, travel, emergency, and AI/tech domains. Text is lowercased, Unicode-normalized (NFD), stripped of punctuation, and mapped to integer IDs with `<SOS>`, `<EOS>`, `<PAD>`, and `<UNK>` tokens (EN vocab: 116, FR vocab: 127).
2. **Model Implementation (`model.py`)**: PyTorch `Seq2Seq` wrapping `EncoderRNN`, `BahdanauAttention`, and `DecoderRNN`.
3. **Training (`train.py`)**: Trained for 120 epochs on CPU using Adam (`lr=0.003`), Cross-Entropy Loss (ignoring `<PAD>`), gradient clipping (`1.0`), and Teacher Forcing (`ratio=0.5`). Training completed in **9.55s**, reducing loss from `4.6972` to `0.0011`.
4. **Evaluation (`evaluate.py`)**: Measured Exact Match Rate, smoothed BLEU-1, BLEU-4, and per-sentence inference latency.
5. **Prototype (`demo.py`)**: Interactive CLI for real-time English-to-French translation.

## 4. Evaluation Results
| Metric | Value |
|---|---|
| Samples Evaluated | 40 |
| Exact Match Rate | 100.0% |
| Avg BLEU-1 | 1.0000 |
| Avg BLEU-4 | 0.9694 |
| Avg Inference Latency | 1.43 ms/sentence |

## 5. Minimum Demonstration Checklist: 5 Test Cases
| # | Category | Input (EN) | Expected (FR) | Predicted (FR) | Latency |
|---|---|---|---|---|---|
| 1 | In-domain greeting | `hello how are you` | `bonjour comment allez vous` | `bonjour comment allez vous` | 1.32 ms |
| 2 | In-domain technical | `i love learning artificial intelligence` | `j aime apprendre l intelligence artificielle` | `j aime apprendre l intelligence artificielle` | 1.63 ms |
| 3 | In-domain emergency | `where is the nearest hospital` | `ou est l hopital le plus proche` | `ou est l hopital le plus proche` | 1.78 ms |
| 4 | Compositional generalization | `i speak french` | `je parle francais` | `je parle un peu francais` | 1.35 ms |
| 5 | Out-of-vocabulary (OOV) | `the quantum computer is broken` | `l ordinateur quantique est casse` | `il ecrit du code python` | 1.42 ms |

## 6. Limitations
- **Small Corpus & Word-Level Vocabulary**: With 40 training pairs, unseen words map to `<UNK>`, causing hallucinated outputs on OOV inputs (Test Case 5).
- **Greedy Decoding**: Inference picks the highest-probability token at each step rather than using Beam Search.
- **No Subword Tokenization**: Word-level tokens cannot handle morphological variants or rare words.

## 7. Future Scope
- Replace word-level tokenization with **Byte-Pair Encoding (BPE)** or **SentencePiece** to eliminate `<UNK>` tokens.
- Train on large-scale parallel corpora (e.g., WMT14 or OPUS) and upgrade the RNN backbone to a **Transformer** encoder-decoder.
- Add **Beam Search** decoding and a web UI (Gradio/Streamlit) for end-user deployment.

## 8. Responsible AI Considerations
- **Hallucination & Safety**: In high-stakes domains (e.g., medical or legal translation), OOV words can produce fluent but completely incorrect translations (as seen in Test Case 5). Production systems must flag low-confidence / `<UNK>`-heavy inputs and defer to human translators.
- **Bias & Fairness**: Training data should be audited for gender and cultural bias (e.g., defaulting professions to masculine forms in French).
- **Transparency**: Users should be informed that translations are AI-generated and not certified human translations.
