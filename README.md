# NS

Saját nyelvi modell a nulláról, Pythonban (PyTorch). Nincs letöltött súly, nincs idegen tokenizáló: a modell architektúrája, a tanítás és a szöveggenerálás is ebben a repóban van, a tanítóadat a saját kódom.

- **Modell:** GPT-szerű dekóder-transzformer, bájt-szintű (256-os szótár, így bármilyen szöveget és kódot kezel), 8 réteg, 512 dimenzió, 512 bájtos kontextus, kb. 25 M paraméter (`src/ns/modell.py`)
- **Adat:** a `~/Dokumentumok/projectek` saját forrásfájljai (`.py .rs .c .sh .rb .lua .js .ino .md …`); a `.venv`, `build`, `node_modules` és társai kimaradnak, ahogy a titkot tartalmazó fájlok is (név és tartalom alapján: kulcsok, tokenek) (`src/ns/adat.py`)
- **Tanítás:** AdamW, bf16, koszinuszos tanulási ráta, időkorláttal; a legjobb ellenőrző veszteségű állapotot menti (`src/ns/tanit.py`)

Ez kicsi modell: a kódom stílusát, szerkezetét és gyakori mintáit tanulja meg, és ezek alapján folytat. Nem asszisztens, nem követ utasítást, és a kódja nem mindig fut.

## Használat

    uv sync
    uv run python -m ns.adat              # tanítóadat → adat/
    uv run python -m ns.tanit --perc 30   # tanítás → modellek/sajat.pt
    uv run ns "def main():"               # folytatja a szöveget
    uv run ns                             # interaktív (\n = új sor)

Kapcsolók: `-n` hossz bájtban, `-t` hőmérséklet (alacsonyabb = óvatosabb), `-m` modellfájl. Nagyobb modell: `--retegek 12 --dim 768` (több VRAM és idő).

Rendszerszintű parancs: `uv tool install --editable .` → `ns`.

Teszt: `uv run pytest`

## Kódkiegészítés (Neovim)

`ns-szerver` betölti a modellt, és a `127.0.0.1:8799/kieg` címen kiegészít (KV-cache-sel ~0,15 s):

```sh
curl -s --data-binary '{"elotte":"def main():\n    "}' http://127.0.0.1:8799/kieg
```

Mezők: `elotte` (a kurzor előtti szöveg), `hossz` (bájt, alap 96), `sorok` (alap 3), `homerseklet` (alap 0,2).

Neovimben a `ns_kieg.lua` szürke szövegként mutatja a javaslatot: `Alt+L` elfogad, `Alt+H` elvet, `:NSKieg` be/ki.

## Licenc

A kód Unlicense: közkincs, bárki bármire szabadon használhatja (`LICENSE`). A betanított súly (`modellek/`) nem része a repónak.
