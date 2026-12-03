"""Deep learning models (Section 4.2): GRU, Bi-GRU, CNN, LSTM and Bi-LSTM.

Paper settings: 3 hidden layers, 64 hidden units, 10 epochs, batch size 64, dropout 0.001,
Adam, ReLU for the CNN. The paper lists "sigmoid" as the CNN loss; for six mutually exclusive
classes this code uses softmax cross-entropy for every model.

Not stated in the paper, so set here and exposed in configs/deep.yaml: vocabulary size,
sequence length, embedding size (trainable, randomly initialised) and learning rate.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

PAD, UNK = 0, 1


class Vocab:
    def __init__(self, texts: list[str], max_size: int = 30000, min_freq: int = 2):
        counts = Counter(t for text in texts for t in text.split())
        words = [w for w, c in counts.most_common(max_size - 2) if c >= min_freq]
        self.itos = ["<pad>", "<unk>"] + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, texts: list[str], max_len: int) -> torch.Tensor:
        out = torch.full((len(texts), max_len), PAD, dtype=torch.long)
        for i, text in enumerate(texts):
            ids = [self.stoi.get(w, UNK) for w in text.split()[:max_len]]
            if ids:
                out[i, :len(ids)] = torch.tensor(ids)
        return out


class RNNClassifier(nn.Module):
    def __init__(self, vocab_size: int, n_classes: int, cell: str = "lstm", bidirectional: bool = False,
                 emb_dim: int = 128, hidden: int = 64, layers: int = 3, dropout: float = 0.001):
        super().__init__()
        rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.rnn = rnn(emb_dim, hidden, num_layers=layers, batch_first=True,
                       bidirectional=bidirectional, dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden * (2 if bidirectional else 1), n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lengths = (x != PAD).sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(self.emb(x), lengths, batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        h = h[0] if isinstance(h, tuple) else h                 # LSTM returns (h, c)
        last = torch.cat([h[-2], h[-1]], dim=1) if self.rnn.bidirectional else h[-1]
        return self.out(self.drop(last))


class CNNClassifier(nn.Module):
    """Three stacked Conv1d + ReLU blocks, global max pooling, linear output."""

    def __init__(self, vocab_size: int, n_classes: int, emb_dim: int = 128, hidden: int = 64,
                 layers: int = 3, kernel: int = 3, dropout: float = 0.001):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        blocks, dim = [], emb_dim
        for _ in range(layers):
            blocks += [nn.Conv1d(dim, hidden, kernel, padding=kernel // 2), nn.ReLU()]
            dim = hidden
        self.conv = nn.Sequential(*blocks)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(self.emb(x).transpose(1, 2))
        h = h.masked_fill((x == PAD).unsqueeze(1), float("-inf")).max(dim=2).values
        return self.out(self.drop(torch.nan_to_num(h, neginf=0.0)))


MODELS = {
    "GRU": dict(kind="rnn", cell="gru", bidirectional=False),
    "Bi-GRU": dict(kind="rnn", cell="gru", bidirectional=True),
    "CNN": dict(kind="cnn"),
    "LSTM": dict(kind="rnn", cell="lstm", bidirectional=False),
    "Bi-LSTM": dict(kind="rnn", cell="lstm", bidirectional=True),
}


def build(name: str, vocab_size: int, n_classes: int, **hp) -> nn.Module:
    spec = dict(MODELS[name])
    kind = spec.pop("kind")
    keys = ("emb_dim", "hidden", "layers", "dropout")
    common = {k: hp[k] for k in keys if k in hp}
    if kind == "cnn":
        return CNNClassifier(vocab_size, n_classes, **common)
    return RNNClassifier(vocab_size, n_classes, **spec, **common)


@dataclass
class TrainConfig:
    epochs: int = 10
    batch_size: int = 64
    lr: float = 1e-3
    max_len: int = 256
    seed: int = 42


def train(model: nn.Module, x_train, y_train, x_dev, y_dev, cfg: TrainConfig, device: str = "cpu",
          log=print) -> nn.Module:
    """Adam + cross-entropy; keeps the epoch with the best dev accuracy."""
    torch.manual_seed(cfg.seed)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.CrossEntropyLoss()
    y_train = torch.as_tensor(np.array(y_train, dtype=np.int64))
    y_dev = torch.as_tensor(np.array(y_dev, dtype=np.int64))
    best, best_state = -1.0, None
    for epoch in range(cfg.epochs):
        model.train()
        perm = torch.randperm(len(x_train))
        for i in range(0, len(perm), cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            opt.zero_grad()
            loss = loss_fn(model(x_train[idx].to(device)), y_train[idx].to(device))
            loss.backward()
            opt.step()
        acc = (predict(model, x_dev, cfg.batch_size, device) == y_dev).float().mean().item()
        log(f"epoch {epoch + 1}/{cfg.epochs}  dev acc {acc:.4f}")
        if acc > best:
            best, best_state = acc, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict(model: nn.Module, x, batch_size: int = 256, device: str = "cpu") -> torch.Tensor:
    model.eval()
    preds = [model(x[i:i + batch_size].to(device)).argmax(1).cpu() for i in range(0, len(x), batch_size)]
    return torch.cat(preds) if preds else torch.empty(0, dtype=torch.long)
