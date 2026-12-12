__lazy_modules__ = ['math', 'dataclasses', 'torch', 'torch.nn', 'torch.nn.functional']

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Beallitas:
    szotar: int = 256
    kontextus: int = 512
    retegek: int = 8
    fejek: int = 8
    dim: int = 512
    kieses: float = 0.0


class Figyelem(nn.Module):
    def __init__(self, b: Beallitas):
        super().__init__()
        self.fejek = b.fejek
        self.qkv = nn.Linear(b.dim, 3 * b.dim, bias=False)
        self.ki = nn.Linear(b.dim, b.dim, bias=False)
        self.kieses = b.kieses

    def forward(self, x, gyorsito=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.fejek, C // self.fejek).transpose(1, 2) for t in (q, k, v))
        if gyorsito is not None:
            if gyorsito:
                k = torch.cat((gyorsito[0], k), dim=2)
                v = torch.cat((gyorsito[1], v), dim=2)
            gyorsito[:] = [k, v]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=T > 1, dropout_p=self.kieses if self.training else 0.0)
        return self.ki(y.transpose(1, 2).contiguous().view(B, T, C))


class Blokk(nn.Module):
    def __init__(self, b: Beallitas):
        super().__init__()
        self.n1 = nn.LayerNorm(b.dim)
        self.figyelem = Figyelem(b)
        self.n2 = nn.LayerNorm(b.dim)
        self.mlp = nn.Sequential(nn.Linear(b.dim, 4 * b.dim, bias=False), nn.GELU(), nn.Linear(4 * b.dim, b.dim, bias=False))

    def forward(self, x, gyorsito=None):
        x = x + self.figyelem(self.n1(x), gyorsito)
        return x + self.mlp(self.n2(x))


class GPT(nn.Module):
    def __init__(self, b: Beallitas):
        super().__init__()
        self.b = b
        self.beagyaz = nn.Embedding(b.szotar, b.dim)
        self.hely = nn.Embedding(b.kontextus, b.dim)
        self.blokkok = nn.ModuleList(Blokk(b) for _ in range(b.retegek))
        self.vegso = nn.LayerNorm(b.dim)
        self.fej = nn.Linear(b.dim, b.szotar, bias=False)
        self.fej.weight = self.beagyaz.weight
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith("ki.weight") or n.endswith("mlp.2.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * b.retegek))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def parameterek(self) -> int:
        return sum(p.numel() for p in self.parameters()) - self.hely.weight.numel()

    def forward(self, idx, cel=None, gyorsito=None, kezdo: int = 0):
        T = idx.shape[1]
        x = self.beagyaz(idx) + self.hely(torch.arange(kezdo, kezdo + T, device=idx.device))
        for i, blokk in enumerate(self.blokkok):
            x = blokk(x, None if gyorsito is None else gyorsito[i])
        logit = self.fej(self.vegso(x))
        if cel is None:
            return logit, None
        return logit, F.cross_entropy(logit.view(-1, logit.size(-1)), cel.view(-1))

    @torch.no_grad()
    def general(self, idx, uj: int, homerseklet: float = 0.8, top_k: int = 40):
        gyors = idx.size(1) + uj <= self.b.kontextus
        gy = [[] for _ in self.blokkok] if gyors else None
        hely = idx.size(1)
        logit, _ = self(idx[:, -self.b.kontextus:], gyorsito=gy)
        for _ in range(uj):
            logit = logit[:, -1, :] / max(homerseklet, 1e-5)
            if top_k:
                v, _ = torch.topk(logit, min(top_k, logit.size(-1)))
                logit[logit < v[:, [-1]]] = -float("inf")
            kov = torch.multinomial(F.softmax(logit, dim=-1), 1)
            yield int(kov)
            if gyors:
                logit, _ = self(kov, gyorsito=gy, kezdo=hely)
                hely += 1
            else:
                idx = torch.cat((idx, kov), dim=1)
                logit, _ = self(idx[:, -self.b.kontextus:])
