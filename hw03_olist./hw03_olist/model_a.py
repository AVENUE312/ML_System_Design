"""Модель A: препроцессор на numpy и небольшая нейросеть на PyTorch. Работает на CPU и на GPU."""
import json

import numpy as np
import torch
from torch import nn

NUM = ["promise_days", "approve_hours", "price", "freight", "weight", "volume", "dist_km",
       "n_items", "installments", "seller_late_rate", "log_seller_done"]
LOG = ["approve_hours", "price", "freight", "weight", "volume", "dist_km"]
BIN = ["same_state", "n_sellers"]
CAT = ["customer_state", "seller_state", "cat", "pay_type", "weekday"]
INPUTS = NUM + BIN + CAT


class Prep:
    """Строка признаков → вектор float32. Параметры хранятся в JSON, sklearn не нужен."""

    def __init__(self, spec):
        self.spec = spec
        self.mean = np.array(spec["mean"], dtype=np.float32)
        self.std = np.array(spec["std"], dtype=np.float32)
        self.vocab = {c: {v: i for i, v in enumerate(spec["vocab"][c])} for c in CAT}
        self.offsets = {}
        start = len(NUM) + len(BIN)
        for c in CAT:
            self.offsets[c] = start
            start += len(spec["vocab"][c]) + 1          # +1 — «другое / неизвестное»
        self.dim = start

    @classmethod
    def fit(cls, d, min_count=50):
        num = cls._numeric(d)
        vocab = {}
        for c in CAT:
            counts = d[c].astype(str).value_counts()
            vocab[c] = sorted(counts[counts >= min_count].index.tolist())
        return cls({"inputs": INPUTS, "log": LOG, "mean": num.mean(0).tolist(),
                    "std": (num.std(0) + 1e-6).tolist(), "vocab": vocab})

    @staticmethod
    def _numeric(d):
        x = np.column_stack([np.asarray(d[c], dtype=np.float64) for c in NUM])
        x = np.nan_to_num(x, nan=0.0)
        for j, c in enumerate(NUM):
            if c in LOG:
                x[:, j] = np.log1p(np.clip(x[:, j], 0, None))
        return x.astype(np.float32)

    def transform(self, d):
        """`d` — DataFrame или словарь списков с колонками INPUTS."""
        n = len(d[NUM[0]])
        out = np.zeros((n, self.dim), dtype=np.float32)
        out[:, :len(NUM)] = (self._numeric(d) - self.mean) / self.std
        out[:, len(NUM):len(NUM) + len(BIN)] = np.nan_to_num(
            np.column_stack([np.asarray(d[c], dtype=np.float32) for c in BIN]))
        rows = np.arange(n)
        for c in CAT:
            voc, off = self.vocab[c], self.offsets[c]
            idx = np.fromiter((voc.get(str(v), len(voc)) for v in d[c]), dtype=np.int64, count=n)
            out[rows, off + idx] = 1.0
        return out

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.spec, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f))


class MLP(nn.Module):
    def __init__(self, dim, hidden=(64, 32), dropout=0.1):
        super().__init__()
        layers, prev = [], dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(x, y, epochs=12, lr=2e-3, weight_decay=1e-4, batch=256, seed=2026):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MLP(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    xt, yt = torch.from_numpy(x), torch.from_numpy(y.astype(np.float32))
    g = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(xt), generator=g)
        for i in range(0, len(xt), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss_fn(model(xt[idx]), yt[idx]).backward()
            opt.step()
    return model.eval()


@torch.inference_mode()
def predict(model, x, device="cpu", batch=4096):
    out = []
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(x[i:i + batch]).to(device)
        out.append(torch.sigmoid(model(xb)).float().cpu().numpy())
    return np.concatenate(out)
