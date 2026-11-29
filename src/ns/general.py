__lazy_modules__ = ['argparse', 'codecs', 'os', 'sys', 'pathlib', 'torch']

import argparse
import codecs
import os
import sys
from pathlib import Path

import torch

from .modell import GPT, Beallitas

MAPPA = Path(__file__).resolve().parents[2] / "modellek"
ALAP = Path(os.environ.get("NS_MODELL", MAPPA / "nagy.pt" if (MAPPA / "nagy.pt").exists() else MAPPA / "sajat.pt"))


def betolt(ut: Path, eszkoz: str) -> GPT:
    adat = torch.load(ut, map_location=eszkoz, weights_only=True)
    m = GPT(Beallitas(**adat["beallitas"]))
    m.load_state_dict(adat["sulyok"])
    return m.to(eszkoz).eval()


def ir(modell, szoveg: str, hossz: int, homerseklet: float, eszkoz: str):
    idx = torch.tensor([list(szoveg.encode())], dtype=torch.long, device=eszkoz)
    dek = codecs.getincrementaldecoder("utf-8")("replace")
    for b in modell.general(idx, hossz, homerseklet):
        print(dek.decode(bytes([b])), end="", flush=True)
    print(dek.decode(b"", final=True))


def main():
    ap = argparse.ArgumentParser(prog="ns", description="NS – nulláról tanított saját modell")
    ap.add_argument("eleje", nargs="*", help="a szöveg eleje, amit folytat; nélküle interaktív")
    ap.add_argument("-n", "--hossz", type=int, default=400)
    ap.add_argument("-t", "--homerseklet", type=float, default=0.7)
    ap.add_argument("-m", "--modell", default=str(ALAP))
    a = ap.parse_args()
    eszkoz = "cuda" if torch.cuda.is_available() else "cpu"
    if not Path(a.modell).exists():
        sys.exit(f"Nincs betanított modell: {a.modell}. Tanítás: uv run python -m ns.tanit")
    modell = betolt(Path(a.modell), eszkoz)
    if a.eleje:
        ir(modell, " ".join(a.eleje), a.hossz, a.homerseklet, eszkoz)
        return
    print(f"NS · {modell.parameterek() / 1e6:.1f} M paraméter · kilépés: Ctrl+D")
    while True:
        try:
            s = input("\033[1m› \033[0m")
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if s.strip():
            try:
                ir(modell, s.replace("\\n", "\n"), a.hossz, a.homerseklet, eszkoz)
            except KeyboardInterrupt:
                print()


if __name__ == "__main__":
    main()
