__lazy_modules__ = ['argparse', 're', 'pathlib', 'numpy']

import argparse
import re
from pathlib import Path

import numpy as np

KITERJESZTES = {".py", ".rs", ".c", ".h", ".sh", ".rb", ".lua", ".js", ".ino", ".toml", ".md"}
KIHAGY_MAPPA = {".venv", "venv", "node_modules", "target", "build", ".git", "__pycache__", "dist", "site-packages", "lib", "vendor", ".cache"}
TITOK_NEV = re.compile(r"(titok|titkok|secret|\.env|credential|jelszo|password|token|kulcs|key)", re.I)
TITOK_TARTALOM = re.compile(rb"(BEGIN [A-Z ]*PRIVATE KEY|ghp_[A-Za-z0-9]{20}|github_pat_|sk-[A-Za-z0-9]{20}|xox[bp]-|AKIA[0-9A-Z]{16}|tskey-)")
MAX_MERET = 200_000


def fajlok(gyoker: Path):
    for p in sorted(gyoker.rglob("*")):
        if p.suffix not in KITERJESZTES or not p.is_file() or p.is_symlink():
            continue
        if any(r in KIHAGY_MAPPA for r in p.relative_to(gyoker).parts[:-1]) or TITOK_NEV.search(p.name):
            continue
        if p.stat().st_size > MAX_MERET:
            continue
        yield p


def gyujt(gyokerek: list[Path], ki: Path, arany: float = 0.97) -> dict:
    darabok, kihagyva = [], 0
    for g in gyokerek:
        for p in fajlok(g):
            adat = p.read_bytes()
            if TITOK_TARTALOM.search(adat) or b"\0" in adat:
                kihagyva += 1
                continue
            darabok.append(f"\n<|fajl {p.name}|>\n".encode() + adat)
    osszes = b"".join(darabok)
    tomb = np.frombuffer(osszes, dtype=np.uint8)
    hatar = int(len(tomb) * arany)
    ki.mkdir(parents=True, exist_ok=True)
    tomb[:hatar].tofile(ki / "tanito.bin")
    tomb[hatar:].tofile(ki / "ellenorzo.bin")
    return {"fajl": len(darabok), "kihagyva": kihagyva, "bajt": len(tomb)}


def main():
    ap = argparse.ArgumentParser(description="Tanítóadat gyűjtése a saját kódomból")
    ap.add_argument("gyokerek", nargs="*", default=[str(Path.home() / "Dokumentumok/projectek")])
    ap.add_argument("--ki", default="adat")
    a = ap.parse_args()
    e = gyujt([Path(g).expanduser() for g in a.gyokerek], Path(a.ki))
    print(f"{e['fajl']} fájl, {e['bajt'] / 1e6:.1f} MB, titok miatt kihagyva: {e['kihagyva']}")


if __name__ == "__main__":
    main()
