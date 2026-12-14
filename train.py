"""
Training script for the Encoder-Decoder Translation model.
"""
import time
import torch
import torch.nn as nn
from data import build_data, PAD_TOKEN
from model import EncoderRNN, DecoderRNN, Seq2Seq


def train_model(epochs: int = 120, embed_size: int = 64, hidden_size: int = 128, lr: float = 0.003):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader, src_vocab, tgt_vocab, pairs = build_data(batch_size=8)

    encoder = EncoderRNN(src_vocab.n_words, embed_size, hidden_size, dropout=0.1).to(device)
    decoder = DecoderRNN(tgt_vocab.n_words, embed_size, hidden_size, dropout=0.1).to(device)
    model = Seq2Seq(encoder, decoder, device).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_TOKEN)

    print(f"Training on {device} | Corpus size: {len(pairs)} pairs | EN vocab: {src_vocab.n_words} | FR vocab: {tgt_vocab.n_words}")
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for src, tgt in loader:
            src, tgt = src.to(device), tgt.to(device)
            optimizer.zero_grad()
            output = model(src, tgt, teacher_forcing_ratio=0.5)
            loss = criterion(output.reshape(-1, tgt_vocab.n_words), tgt.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        if epoch % 20 == 0 or epoch == 1:
            avg_loss = total_loss / len(loader)
            print(f"Epoch {epoch:3d}/{epochs} | Loss: {avg_loss:.4f}")

    elapsed = time.time() - start_time
    print(f"Training completed in {elapsed:.2f}s")

    checkpoint = {
        "model_state": model.state_dict(),
        "src_vocab": src_vocab,
        "tgt_vocab": tgt_vocab,
        "embed_size": embed_size,
        "hidden_size": hidden_size,
    }
    torch.save(checkpoint, "model_checkpoint.pt")
    print("Saved checkpoint to model_checkpoint.pt")


if __name__ == "__main__":
    train_model()
