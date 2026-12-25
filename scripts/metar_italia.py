"""
metar_italia.py — Storico dei METAR di tutti gli aeroporti italiani (Iowa Environmental Mesonet)

Tutta Italia e non solo le zone di prova: i METAR non hanno quote da dividere con la produzione, e per il vento ogni
aeroporto in più conta (il modello del Lazio ne ha 7). Un file per aeroporto, METAR e SPECI come arrivano, dal
13/04/2025 (inizio dell'archivio continuo di ICON-2I): vento, raffica, temperatura, rugiada, visibilità.
I controlli e il passo orario li fa chi legge. Uscita: <icao>.csv.gz ed elenco.json, da caricare nella release privata
m2-italia-metar. Riprendibile: salta i file già presenti in --cartella.

    python scripts/metar_italia.py --cartella metar [--al 2026-12-25]
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import requests

RETE = "https://mesonet.agron.iastate.edu/geojson/network/IT__ASOS.geojson"
DATI = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
CAMPI = ["drct", "sknt", "gust", "tmpf", "dwpf", "vsby"]
PAUSA = 6


def chiedi(url: str, par=None) -> requests.Response:
    for tentativo in range(6):
        try:
            r = requests.get(url, params=par, timeout=180)
            if r.ok:
                return r
            errore = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            errore = type(e).__name__
        time.sleep(20 * (tentativo + 1))                     # 503 sotto carico, 429 oltre il ritmo
    raise RuntimeError(f"{url}: {errore}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cartella", type=Path, required=True)
    ap.add_argument("--dal", default="2025-04-13")
    ap.add_argument("--al", default="2026-12-25", help="escluso")
    args = ap.parse_args()
    args.cartella.mkdir(parents=True, exist_ok=True)
    elenco = []
    for f in chiedi(RETE).json()["features"]:
        lon, lat = f["geometry"]["coordinates"][:2]
        p = f["properties"]
        elenco.append({"icao": p.get("sid") or f["id"], "nome": p.get("sname"), "lat": lat, "lon": lon,
                       "quota": p.get("elevation")})
    (args.cartella / "elenco.json").write_text(json.dumps(elenco, indent=1))
    pieni = vuoti = errori = 0
    for s in elenco:
        dest = args.cartella / f"{s['icao']}.csv.gz"
        if dest.exists():
            continue
        time.sleep(PAUSA)
        par = [("station", s["icao"]), *(("data", c) for c in CAMPI), ("sts", f"{args.dal}T00:00Z"),
               ("ets", f"{args.al}T00:00Z"), ("tz", "Etc/UTC"), ("format", "onlycomma"), ("missing", "empty"),
               ("report_type", 3), ("report_type", 4)]
        try:
            testo = chiedi(DATI, par).text
        except RuntimeError:
            errori += 1
            continue
        if not testo.startswith("station,valid,"):
            errori += 1
            continue
        if testo.count("\n") < 100:                           # aeroporto chiuso o senza dati nel periodo
            vuoti += 1
            continue
        dest.write_bytes(gzip.compress(testo.encode(), mtime=0))
        pieni += 1
    print(f"aeroporti in elenco {len(elenco)}, scaricati {pieni}, senza dati {vuoti}, errori {errori}")
    return 1 if errori else 0


if __name__ == "__main__":
    sys.exit(main())
