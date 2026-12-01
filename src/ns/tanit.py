__lazy_modules__ = ['argparse', 'math', 'time', 'dataclasses', 'pathlib', 'numpy', 'torch']

import argparse
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .modell import GPT, Beallitas


def koteg(adat, kontextus, meret, eszkoz):
    i = torch.randint(len(adat) - kontextus - 1, (meret,))
    x = torch.stack([torch.from_numpy(adat[j:j + kontextus].astype(np.int64)) for j in i])
    y = torch.stack([torch.from_numpy(adat[j + 1:j + 1 + kontextus].astype(np.int64)) for j in i])
    return x.to(eszkoz, non_blocking=True), y.to(eszkoz, non_blocking=True)


@torch.no_grad()
def ertekel(modell, adat, b, meret, eszkoz, lepes=20):
    modell.eval()
    v = []
    for _ in range(lepes):
        x, y = koteg(adat, b.kontextus, meret, eszkoz)
        with torch.autocast(eszkoz, dtype=torch.bfloat16, enabled=eszkoz == "cuda"):
            v.append(modell(x, y)[1].item())
    modell.train()
    return sum(v) / len(v)


def main():
    ap = argparse.ArgumentParser(description="A saját GPT tanítása")
    ap.add_argument("--adat", default="adat")
    ap.add_argument("--ki", default="modellek/sajat.pt")
    ap.add_argument("--perc", type=float, default=30)
    ap.add_argument("--koteg", type=int, default=24)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--retegek", type=int, default=8)
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--kontextus", type=int, default=512)
    ap.add_argument("--kieses", type=float, default=0.0)
    ap.add_argument("--folytat", action="store_true")
    ap.add_argument("--eltelt", type=float, default=0.0)
    a = ap.parse_args()

    eszkoz = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1337)
    torch.backends.cuda.matmul.allow_tf32 = True
    tanito = np.fromfile(Path(a.adat) / "tanito.bin", dtype=np.uint8)
    ellenorzo = np.fromfile(Path(a.adat) / "ellenorzo.bin", dtype=np.uint8)
    b = Beallitas(retegek=a.retegek, dim=a.dim, fejek=a.dim // 64, kontextus=a.kontextus, kieses=a.kieses)
    modell = GPT(b).to(eszkoz)
    print(f"{modell.parameterek() / 1e6:.1f} M paraméter, {len(tanito) / 1e6:.1f} MB tanítóadat, {eszkoz}")
    opt = torch.optim.AdamW(modell.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1, fused=eszkoz == "cuda")
    ki = Path(a.ki)
    ki.parent.mkdir(parents=True, exist_ok=True)
    allapot = ki.with_suffix(".allapot.pt")
    legjobb = float("inf")
    lepes = 0
    eltelt = 0.0
    if a.folytat and allapot.exists():
        d = torch.load(allapot, map_location=eszkoz, weights_only=False)
        modell.load_state_dict(d["sulyok"])
        opt.load_state_dict(d["opt"])
        lepes, eltelt, legjobb = d["lepes"], d["eltelt"], d["legjobb"]
        print(f"folytatás: {allapot}, lépés {lepes}, {eltelt / 60:.1f} perc után")
    elif a.folytat and ki.exists():
        d = torch.load(ki, map_location=eszkoz, weights_only=False)
        modell.load_state_dict(d["sulyok"])
        lepes, legjobb, eltelt = d["lepes"], d["ellenorzo"], a.eltelt * 60
        print(f"folytatás csak súlyokból: {ki}, lépés {lepes}, {a.eltelt:.1f} perc után (új optimalizáló)")
    torch.manual_seed(1337 + lepes)
    kezdet = time.time() - eltelt
    hatarido = kezdet + a.perc * 60
    futott = 0

    def ment():
        torch.save({"sulyok": modell.state_dict(), "opt": opt.state_dict(), "lepes": lepes, "eltelt": time.time() - kezdet,
                    "legjobb": legjobb}, allapot.with_suffix(".tmp"))
        allapot.with_suffix(".tmp").replace(allapot)

    while time.time() < hatarido:
        haladas = (time.time() - kezdet) / (a.perc * 60)
        lr = a.lr * min(1.0, (futott + 1) / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(haladas, 1.0))))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = koteg(tanito, b.kontextus, a.koteg, eszkoz)
        with torch.autocast(eszkoz, dtype=torch.bfloat16, enabled=eszkoz == "cuda"):
            _, veszteseg = modell(x, y)
        opt.zero_grad(set_to_none=True)
        veszteseg.backward()
        torch.nn.utils.clip_grad_norm_(modell.parameters(), 1.0)
        opt.step()
        lepes += 1
        futott += 1
        if lepes % 250 == 0:
            ell = ertekel(modell, ellenorzo, b, a.koteg, eszkoz)
            print(f"lépés {lepes:6d}  tanító {veszteseg.item():.3f}  ellenőrző {ell:.3f}  lr {lr:.2e}  {(time.time() - kezdet) / 60:.1f} perc", flush=True)
            if ell < legjobb:
                legjobb = ell
                torch.save({"beallitas": asdict(b), "sulyok": modell.state_dict(), "lepes": lepes, "ellenorzo": ell}, ki)
            if lepes % 1000 == 0:
                ment()
    ment()
    print(f"kész: {lepes} lépés, legjobb ellenőrző veszteség {legjobb:.3f} ({legjobb / math.log(2):.2f} bit/bájt), mentve: {ki}")


if __name__ == "__main__":
    main()
