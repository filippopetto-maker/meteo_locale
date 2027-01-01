"""
radar_sito.py: immagini del radar DPC per la scheda Radar del sito (al posto di RainViewer, 1/2027)

Gira dentro publish.yml a ogni pubblicazione. Il deploy sostituisce l'intero sito, quindi le immagini ancora utili
si riprendono dal sito live e dall'API DPC si scaricano solo le scansioni nuove: le ultime 2 ore, una ogni 10 minuti.
Ogni GeoTIFF SRI (1 km, mm/h) diventa un PNG a colori in proiezione di Mercatore, la stessa della mappa, così Leaflet
lo appoggia senza spostamenti. Scrive in docs/data/radar/:
  AAAAMMGGTHHMM.png   un'immagine per scansione, trasparente dove non piove o il radar non vede
  radar.json          fonte, licenza, confini (gradi) ed elenco delle scansioni

Un radar mancante non ferma mai la pubblicazione: restano le scansioni già online finché hanno meno di 3 ore, e la
pagina dice a che ora sono ferme. Al primo rifiuto dell'API (403 o 503) si smette di chiedere fino al giro dopo.

Dati: Dipartimento della Protezione Civile, Radar-DPC, CC BY-SA 4.0. Le immagini hanno la stessa licenza.

    python scripts/radar_sito.py [--uscita docs/data/radar] [--sito https://.../data]
"""

from __future__ import annotations

import argparse
import io
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests

API = "https://radar-api.protezionecivile.it"
ORIGIN = {"origin": "https://radar.protezionecivile.it", "Content-Type": "application/json"}
PASSO_MIN = 10
FINESTRA = timedelta(hours=2)
ETA_MAX = timedelta(hours=3)          # oltre, una scansione non si mostra più
PAUSA_S = 0.5
TETTO_S = 150                         # tempo massimo per tutte le richieste di un giro
NOME = "%Y%m%dT%H%M"

OVEST, SUD, EST, NORD = 6.0, 35.5, 19.0, 47.5
PIXEL_M = 1400                        # metri di Mercatore, circa 1 km reale alla latitudine dell'Italia

# Soglie in mm/h; i colori seguono la scala della legenda (updateLegend('radar') in docs/js/app.js)
SOGLIE = (0.2, 0.5, 1, 2, 3, 5, 10, 20, 30, 50)
SCALA = ((0.0, "6ec6e0"), (0.25, "4caf50"), (0.5, "ffd54f"), (0.75, "ff7043"), (1.0, "b71c1c"))


class Rifiuto(Exception):
    """L'API ha rifiutato la richiesta (403 o 503): inutile insistere in questo giro."""


def tavolozza() -> list[int]:
    """Palette PNG: 0 trasparente, poi un colore per soglia."""
    x = np.linspace(0, 1, len(SOGLIE))
    px = [p for p, _ in SCALA]
    rgb = np.array([[int(h[i:i + 2], 16) for i in (0, 2, 4)] for _, h in SCALA])
    colori = np.stack([np.interp(x, px, rgb[:, k]) for k in range(3)], 1).round().astype(int)
    return [0, 0, 0] + colori.ravel().tolist()


def griglia():
    """(trasformazione, forma, confini in gradi) della griglia di Mercatore sull'Italia."""
    from rasterio.transform import from_origin
    from rasterio.warp import transform, transform_bounds
    (x0, x1), (y0, y1) = transform("EPSG:4326", "EPSG:3857", [OVEST, EST], [SUD, NORD])
    nx, ny = int(np.ceil((x1 - x0) / PIXEL_M)), int(np.ceil((y1 - y0) / PIXEL_M))
    o, s, e, n = transform_bounds("EPSG:3857", "EPSG:4326", x0, y1 - ny * PIXEL_M, x0 + nx * PIXEL_M, y1)
    return from_origin(x0, y1, PIXEL_M, PIXEL_M), (ny, nx), [[round(s, 5), round(o, 5)], [round(n, 5), round(e, 5)]]


def immagine(tiff: bytes) -> bytes:
    """GeoTIFF SRI in mm/h (negativo = fuori copertura) → PNG a colori sulla griglia del sito."""
    from PIL import Image
    from rasterio.io import MemoryFile
    from rasterio.warp import Resampling, reproject
    tr, forma, _ = griglia()
    with MemoryFile(tiff) as mf, mf.open() as src:
        a = src.read(1).astype("float32")
        a[~(a >= 0)] = np.nan
        g = np.full(forma, np.nan, "float32")
        reproject(a, g, src_transform=src.transform, src_crs=src.crs, dst_transform=tr, dst_crs="EPSG:3857",
                  src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.bilinear)
    classe = np.searchsorted(SOGLIE, np.nan_to_num(g, nan=0.0), side="right").astype("uint8")
    img = Image.fromarray(classe, "P")
    img.putpalette(tavolozza())
    b = io.BytesIO()
    img.save(b, "PNG", optimize=True, transparency=0)
    return b.getvalue()


def scarica(s: requests.Session, t: datetime) -> bytes | None:
    """GeoTIFF SRI della scansione t, None se non c'è (ancora)."""
    time.sleep(PAUSA_S)
    r = s.post(f"{API}/downloadProduct", headers=ORIGIN, timeout=20,
               data=json.dumps({"productType": "SRI", "productDate": int(t.timestamp() * 1000)}))
    if r.status_code in (403, 503):
        raise Rifiuto(f"HTTP {r.status_code}")
    if not r.ok or "url" not in r.json():
        return None
    f = s.get(r.json()["url"], timeout=30)
    f.raise_for_status()
    return f.content


def riprendi(s: requests.Session, sito: str, uscita: Path, dal: datetime) -> set[datetime]:
    """Scansioni ancora utili già pubblicate, riprese dal sito live."""
    prese = set()
    try:
        r = s.get(f"{sito}/radar/radar.json", params={"t": int(time.time())}, timeout=20)
        if not r.ok:
            return prese
        if r.json().get("confini") != griglia()[2]:
            return prese                     # griglia cambiata: le immagini vecchie non combacerebbero
        for nome in r.json()["scansioni"]:
            t = datetime.strptime(nome, NOME).replace(tzinfo=timezone.utc)
            if t < dal:
                continue
            p = s.get(f"{sito}/radar/{nome}.png", timeout=20)
            if p.ok and p.content.startswith(b"\x89PNG"):
                (uscita / f"{nome}.png").write_bytes(p.content)
                prese.add(t)
    except (requests.RequestException, ValueError, KeyError) as e:
        print(f"::warning::radar: ripresa dal sito interrotta ({type(e).__name__})")
    return prese


def aggiorna(sito: str, uscita: Path, adesso: datetime) -> list[datetime]:
    uscita.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    ci_sono = riprendi(s, sito, uscita, adesso - ETA_MAX)
    print(f"radar: {len(ci_sono)} scansioni riprese dal sito")

    ultima = adesso.replace(minute=adesso.minute // PASSO_MIN * PASSO_MIN, second=0, microsecond=0)
    attese = [ultima - timedelta(minutes=PASSO_MIN * k) for k in range(int(FINESTRA.total_seconds() // 60 // PASSO_MIN) + 1)]
    inizio, nuove = time.monotonic(), 0
    for t in attese:                          # dalla più recente: se il tempo finisce, mancano le vecchie
        if t in ci_sono:
            continue
        if time.monotonic() - inizio > TETTO_S:
            print("::warning::radar: tempo scaduto, il resto al prossimo giro")
            break
        try:
            tiff = scarica(s, t)
            if tiff is None:
                continue
            (uscita / f"{t:{NOME}}.png").write_bytes(immagine(tiff))
        except Rifiuto as e:
            print(f"::warning::radar: API DPC non disponibile ({e})")
            break
        except Exception as e:                # una scansione guasta non deve togliere le altre
            print(f"::warning::radar: scansione saltata ({type(e).__name__})")
            continue
        ci_sono.add(t)
        nuove += 1
    print(f"radar: {nuove} scansioni nuove")

    # Le ultime 2 ore contate dalla scansione più recente, non da adesso: con l'API ferma restano quelle che ci sono
    tenute = sorted(t for t in ci_sono if t >= max(ci_sono) - FINESTRA) if ci_sono else []
    for f in uscita.glob("*.png"):
        if f.stem not in {f"{t:{NOME}}" for t in tenute}:
            f.unlink()
    (uscita / "radar.json").write_text(json.dumps({
        "fonte": "Dipartimento della Protezione Civile, Radar-DPC", "licenza": "CC BY-SA 4.0",
        "confini": griglia()[2], "scansioni": [f"{t:{NOME}}" for t in tenute]}))
    return tenute


def main() -> None:
    ap = argparse.ArgumentParser(description="radar DPC → docs/data/radar/")
    ap.add_argument("--uscita", type=Path, default=Path("docs/data/radar"))
    ap.add_argument("--sito", default="https://filippopetto-maker.github.io/meteo_locale/data")
    a = ap.parse_args()
    tenute = aggiorna(a.sito.rstrip("/"), a.uscita, datetime.now(timezone.utc))
    peso = sum(f.stat().st_size for f in a.uscita.glob("*.png"))
    print(f"radar: {len(tenute)} scansioni pubblicate, {peso / 1024:.0f} kB" + (f", ultima {tenute[-1]:%H:%M} UTC" if tenute else ""))


if __name__ == "__main__":
    main()
