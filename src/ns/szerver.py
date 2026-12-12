__lazy_modules__ = ['argparse', 'json', 'http.server', 'pathlib', 'torch']

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch

from .general import ALAP, betolt


def kiegeszit(modell, elotte: str, hossz: int, sorok: int, homerseklet: float, eszkoz: str) -> str:
    bajtok = elotte.encode()[-(modell.b.kontextus - hossz):] or b"\n"
    idx = torch.tensor([list(bajtok)], dtype=torch.long, device=eszkoz)
    ki = bytearray()
    for b in modell.general(idx, hossz, homerseklet, top_k=10):
        ki.append(b)
        if ki.endswith(b"\n\n") or ki.count(b"\n") >= sorok:
            break
    return ki.decode("utf-8", "ignore").rstrip("\n")


def main():
    ap = argparse.ArgumentParser(prog="ns-szerver", description="NS kódkiegészítő szerver (POST /kieg)")
    ap.add_argument("-m", "--modell", default=str(ALAP))
    ap.add_argument("-p", "--port", type=int, default=8799)
    a = ap.parse_args()
    eszkoz = "cuda" if torch.cuda.is_available() else "cpu"
    modell = betolt(Path(a.modell), eszkoz)

    class Kezelo(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/kieg":
                return self.send_error(404)
            try:
                hossz = int(self.headers.get("Content-Length", 0))
                if hossz > 1 << 20:
                    return self.send_error(413)
                k = json.loads(self.rfile.read(hossz))
                szoveg = kiegeszit(
                    modell,
                    str(k["elotte"]),
                    max(1, min(int(k.get("hossz", 96)), 256)),
                    max(1, min(int(k.get("sorok", 3)), 20)),
                    float(k.get("homerseklet", 0.2)),
                    eszkoz,
                )
            except (ValueError, KeyError, TypeError):
                return self.send_error(400)
            valasz = json.dumps({"szoveg": szoveg}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(valasz)))
            self.end_headers()
            self.wfile.write(valasz)

        def log_message(self, format, *args):
            pass

    print(f"NS szerver: http://127.0.0.1:{a.port}/kieg ({eszkoz})", flush=True)
    HTTPServer(("127.0.0.1", a.port), Kezelo).serve_forever()


if __name__ == "__main__":
    main()
