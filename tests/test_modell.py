__lazy_modules__ = ['pathlib', 'torch', 'ns.adat', 'ns.modell']

from pathlib import Path

import torch

from ns.adat import TITOK_TARTALOM, fajlok
from ns.modell import GPT, Beallitas


def test_kicsi_modell_megtanul_egy_mintat():
    torch.manual_seed(0)
    b = Beallitas(kontextus=32, retegek=2, fejek=2, dim=64)
    m = GPT(b)
    minta = torch.tensor([list(b"def hello():\n    return 42\n" * 2)][:1])[:, :32]
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for _ in range(150):
        _, v = m(minta[:, :-1], minta[:, 1:])
        opt.zero_grad()
        v.backward()
        opt.step()
    assert v.item() < 0.1
    m.eval()
    ki = bytes(m.general(minta[:, :5], 10, homerseklet=0.01, top_k=1))
    assert ki == bytes(minta[0, 5:15].tolist())


def test_titkok_kimaradnak(tmp_path: Path):
    (tmp_path / "jo.py").write_text("print(1)\n")
    (tmp_path / "titkok.h").write_text("#define X 1\n")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "csomag.py").write_text("x = 1\n")
    assert [p.name for p in fajlok(tmp_path)] == ["jo.py"]
    assert TITOK_TARTALOM.search(b"token = 'ghp_" + b"a" * 30 + b"'")
