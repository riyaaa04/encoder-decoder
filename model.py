"""
Encoder-Decoder Neural Machine Translation Model with Bahdanau Attention.
"""
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from data import SOS_TOKEN, EOS_TOKEN, PAD_TOKEN


class EncoderRNN(nn.Module):
    """Bidirectional GRU Encoder."""

    def __init__(self, input_size: int, embed_size: int, hidden_size: int, dropout: float = 0.1):
        super().__init__()
        self.embedding = nn.Embedding(input_size, embed_size, padding_idx=PAD_TOKEN)
        self.gru = nn.GRU(embed_size, hidden_size, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_size * 2, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src):
        embedded = self.dropout(self.embedding(src))
        outputs, hidden = self.gru(embedded)
        # Combine forward and backward final hidden states
        hidden = torch.tanh(self.fc(torch.cat((hidden[-2, :, :], hidden[-1, :, :]), dim=1)))
        return outputs, hidden


class BahdanauAttention(nn.Module):
    """Additive (Bahdanau) Attention mechanism."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.W1 = nn.Linear(hidden_size * 2, hidden_size)
        self.W2 = nn.Linear(hidden_size, hidden_size)
        self.V = nn.Linear(hidden_size, 1)

    def forward(self, hidden, encoder_outputs, mask=None):
        # hidden: (batch, hidden_size) -> (batch, 1, hidden_size)
        hidden_with_time = hidden.unsqueeze(1)
        score = self.V(torch.tanh(self.W1(encoder_outputs) + self.W2(hidden_with_time))).squeeze(-1)
        if mask is not None:
            score = score.masked_fill(mask == 0, -1e9)
        attn_weights = F.softmax(score, dim=1)
        context = torch.bmm(attn_weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, attn_weights


class DecoderRNN(nn.Module):
    """GRU Decoder with Bahdanau Attention."""

    def __init__(self, output_size: int, embed_size: int, hidden_size: int, dropout: float = 0.1):
        super().__init__()
        self.output_size = output_size
        self.embedding = nn.Embedding(output_size, embed_size, padding_idx=PAD_TOKEN)
        self.attention = BahdanauAttention(hidden_size)
        self.gru = nn.GRU(embed_size + hidden_size * 2, hidden_size, batch_first=True)
        self.fc_out = nn.Linear(hidden_size + hidden_size * 2 + embed_size, output_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_token, hidden, encoder_outputs, mask=None):
        embedded = self.dropout(self.embedding(input_token.unsqueeze(1)))  # (batch, 1, embed)
        context, attn_weights = self.attention(hidden, encoder_outputs, mask)
        rnn_input = torch.cat((embedded, context.unsqueeze(1)), dim=2)
        output, hidden = self.gru(rnn_input, hidden.unsqueeze(0))
        hidden = hidden.squeeze(0)
        output = output.squeeze(1)
        prediction = self.fc_out(torch.cat((output, context, embedded.squeeze(1)), dim=1))
        return prediction, hidden, attn_weights


class Seq2Seq(nn.Module):
    """Full Encoder-Decoder Sequence-to-Sequence model."""

    def __init__(self, encoder: EncoderRNN, decoder: DecoderRNN, device: torch.device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, tgt, teacher_forcing_ratio: float = 0.5):
        batch_size, tgt_len = tgt.shape
        vocab_size = self.decoder.output_size
        outputs = torch.zeros(batch_size, tgt_len, vocab_size, device=self.device)

        mask = (src != PAD_TOKEN)
        encoder_outputs, hidden = self.encoder(src)
        decoder_input = torch.full((batch_size,), SOS_TOKEN, dtype=torch.long, device=self.device)

        for t in range(tgt_len):
            output, hidden, _ = self.decoder(decoder_input, hidden, encoder_outputs, mask)
            outputs[:, t, :] = output
            teacher_force = random.random() < teacher_forcing_ratio
            top1 = output.argmax(1)
            decoder_input = tgt[:, t] if teacher_force else top1

        return outputs

    @torch.no_grad()
    def translate(self, src_tensor, max_len: int = 25):
        """Greedy decoding for inference."""
        self.eval()
        mask = (src_tensor != PAD_TOKEN)
        encoder_outputs, hidden = self.encoder(src_tensor)
        decoder_input = torch.tensor([SOS_TOKEN], dtype=torch.long, device=self.device)
        translated_ids = []

        for _ in range(max_len):
            output, hidden, _ = self.decoder(decoder_input, hidden, encoder_outputs, mask)
            top1 = output.argmax(1).item()
            if top1 == EOS_TOKEN:
                break
            translated_ids.append(top1)
            decoder_input = torch.tensor([top1], dtype=torch.long, device=self.device)

        return translated_ids
