"""
netatmo_zone.py — Storico orario Netatmo (temperatura, umidità) nelle zone di prova di M2 Italia

Zone: Emilia, Adige, Puglia (confermate il 25/12/2026 dopo censimento_sensori.py). Per ognuna 60 sensori con almeno
il 70% delle ore dal 13/04/2025 (inizio dell'archivio continuo di ICON-2I) al 25/12/2026:
  1. elenco delle stazioni: dal censimento, rifatto per l'Emilia (era interrotto; riquadro allargato a Parma e Rimini);
  2. graduatoria: uno per cella di 0,1° e fascia di quota, ogni volta il più lontano da quelli già presi; posti per
     fascia proporzionali alla radice delle celle disponibili, così la pianura non copre tutto;
  3. scarico in quell'ordine; chi ha troppi buchi si scarta e tocca al successivo della stessa fascia.

Tutto nella release privata m2-italia-sensori: `<zona>_<fascia>_<id>.parquet` (ts, t, h come test_m2_griglia.netatmo:
ts è l'inizio dell'intervallo restituito da getmeasure, la conversione all'ora la fa chi legge), `sensori_zone.json`,
`scarti.json`. Riprendibile: conta i file già nella release.

Usa l'account Netatmo della produzione: una chiamata ogni 7,5 s e fermo fra i minuti 29–34 e 59–04, quando gira
l'ingestion (ogni rinnovo del token annulla quello dell'altro). Nel log solo conteggi per zona.

    python scripts/netatmo_zone.py --cartella lavoro --minuti 320
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import censimento_sensori as C  # noqa: E402
import mainMETEO as mm  # noqa: E402
from archivio_m2_italia import _gh  # noqa: E402

TAG = "m2-italia-sensori"
ZONE = {"emilia": (43.95, 45.1, 10.2, 12.7), "adige": C.ZONE["adige"], "puglia": C.ZONE["puglia"]}
PER_ZONA = 60
COPERTURA = 0.70
INIZIO = int(datetime(2025, 4, 13, tzinfo=timezone.utc).timestamp())
FINE = int(datetime(2026, 12, 25, tzinfo=timezone.utc).timestamp())
MEZZORA = 1800
PAUSA = 7.5


class FineTempo(Exception):
    pass


class Netatmo:
    """Una chiamata ogni PAUSA secondi, ferma durante l'ingestion. Un sensore che non risponde dà None."""

    def __init__(self, scadenza: float):
        self.scadenza, self.chiamate, self.token = scadenza, 0, None

    def _aspetta(self) -> None:
        time.sleep(PAUSA)
        while True:
            if time.time() > self.scadenza:
                raise FineTempo
            if 4 <= datetime.now(timezone.utc).minute % 30 < 29:
                return
            time.sleep(15)

    def get(self, url: str, par: dict) -> list | None:
        for tentativo in range(8):
            self._aspetta()
            try:
                self.token = self.token or mm._refresh_netatmo_token()
                self.chiamate += 1
                r = requests.get(url, headers={"Authorization": f"Bearer {self.token}"}, params=par, timeout=60)
            except requests.RequestException:
                time.sleep(60)
                continue
            if r.ok:
                return r.json().get("body") or []
            try:
                codice = r.json()["error"]["code"]
            except (ValueError, KeyError, TypeError):
                codice = None
            if codice in (2, 3):
                self.token = None
            elif r.status_code == 429 or codice == 26:
                time.sleep(900)
            elif r.status_code >= 500:                      # i 503 code=27 sono transitori
                time.sleep(30 * (tentativo + 1))
            else:
                return None                                  # sensore tolto o non più pubblico
        return None


def elenco(api: Netatmo, zona: str) -> list[dict]:
    """Stazioni pubbliche con temperatura nel riquadro della zona."""
    import omfiles
    import s3fs
    f = "openmeteo/data/italia_meteo_arpae_icon_2i/static/HSURF.om"
    h = np.asarray(omfiles.OmFileReader.from_fsspec(s3fs.S3FileSystem(anon=True), f)[:, :])
    lat, lon = 33.7 + 0.02 * np.arange(h.shape[0]), 3.0 + 0.025 * np.arange(h.shape[1])
    a, b, c, d = ZONE[zona]
    trovate, falliti = {}, 0
    riq = C.riquadri(ZONE[zona], h, lat, lon)
    for la, lo in riq:
        corpo = api.get(mm.NETATMO_PUBDATA_URL, {"lat_sw": la, "lat_ne": round(la + C.PASSO, 3), "lon_sw": lo,
                        "lon_ne": round(lo + C.PASSO, 3), "required_data": "temperature", "filter": "true"})
        falliti += corpo is None
        for s in map(C.stazione, corpo or []):
            if s and a <= s["lat"] <= b and c <= s["lon"] <= d:
                trovate[s["id"]] = s
    print(f"{zona}: {len(trovate)} stazioni, riquadri falliti {falliti}/{len(riq)}", flush=True)
    if falliti > 0.05 * len(riq):
        raise RuntimeError(f"{zona}: troppi riquadri falliti, elenco incompleto")
    return list(trovate.values())


def fascia(s: dict) -> int:
    return int(np.searchsorted(C.FASCE, s["quota"], side="right")) - 1


def graduatoria(stazioni: list[dict]) -> tuple[dict[int, list[dict]], dict[int, int]]:
    """({fascia: candidati in ordine}, {fascia: posti}). Deterministica: dipende solo dall'elenco."""
    celle: dict[tuple, dict] = {}
    for s in sorted(stazioni, key=lambda s: s["id"][::-1]):      # ordine per id rovesciato: di fatto casuale
        if s["quota"] is not None and C.FASCE[0] <= s["quota"] < C.FASCE[-1]:
            celle.setdefault((fascia(s), int(s["lat"] // 0.1), int(s["lon"] // 0.1)), s)
    gruppi: dict[int, list[dict]] = {}
    for (f, *_), s in celle.items():
        gruppi.setdefault(f, []).append(s)
    posti = dict.fromkeys(gruppi, 0)
    peso = {f: len(g) ** 0.5 for f, g in gruppi.items()}
    for _ in range(min(PER_ZONA, len(celle))):
        liberi = [f for f in gruppi if posti[f] < len(gruppi[f])]
        posti[max(liberi, key=lambda f: (peso[f] / (posti[f] + 1), -f))] += 1
    ordine = {}
    for f, g in gruppi.items():
        xy = np.array([(s["lat"], s["lon"] * 0.72) for s in g])
        presi = [int(np.argmin(((xy - xy.mean(0)) ** 2).sum(1)))]
        dist = ((xy - xy[presi[0]]) ** 2).sum(1)
        while len(presi) < len(g):
            dist[presi] = -1
            presi.append(int(np.argmax(dist)))
            dist = np.minimum(dist, ((xy - xy[presi[-1]]) ** 2).sum(1))
        ordine[f] = [g[i] for i in presi]
    return ordine, posti


def scarica(api: Netatmo, s: dict) -> tuple[pd.DataFrame | None, str]:
    """Serie oraria del sensore, oppure (None, motivo)."""
    valori, cursore, ore = [], INIZIO - MEZZORA, (FINE - INIZIO) // 3600
    while cursore < FINE:
        corpo = api.get(C.MISURE, {"device_id": s["id"], "module_id": s["modulo"], "scale": "1hour",
                                   "type": "temperature,humidity", "date_begin": cursore, "date_end": FINE,
                                   "limit": 1024, "optimize": "true", "real_time": "false"})
        if corpo is None:
            return None, "non risponde"
        v = [(int(b["beg_time"]) + i * int(b.get("step_time") or 0), *(list(x) + [None, None])[:2])
             for b in corpo for i, x in enumerate(b.get("value", []))]
        if not v:
            break
        valori += v
        ultimo = v[-1][0]
        if ultimo + MEZZORA <= cursore:
            break
        cursore = ultimo + MEZZORA
        mancanti = (cursore - INIZIO) / 3600 - len(valori)       # ore già perse: se bastano a scartarlo, stop
        if mancanti > (1 - COPERTURA) * ore:
            return None, "troppi buchi"
    df = pd.DataFrame(valori, columns=["ts", "t", "h"]).drop_duplicates("ts")
    if df.t.notna().sum() < COPERTURA * ore:
        return None, "troppi buchi"
    return df.astype({"t": "float32", "h": "float32"}), ""


def nome(zona: str, s: dict) -> str:
    return f"{zona}_{fascia(s)}_{s['id'].replace(':', '')}.parquet"


def prossimo(zona: str, ordine, posti, fatti: set[str], scarti: dict) -> dict | None:
    """Il prossimo sensore da scaricare, o None se la zona è completa (o i candidati sono finiti)."""
    presi = {f: sum(nome(zona, s) in fatti for s in g) for f, g in ordine.items()}
    if sum(presi.values()) >= sum(posti.values()):
        return None
    liberi = {f: [s for s in g if nome(zona, s) not in fatti and s["id"] not in scarti] for f, g in ordine.items()}
    liberi = {f: g for f, g in liberi.items() if g}
    if not liberi:
        return None
    # prima la fascia più indietro rispetto ai suoi posti; finite le riserve di una fascia, si passa alle altre
    return liberi[max(liberi, key=lambda f: ((posti[f] - presi[f]) / max(posti[f], 1), -f))][0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cartella", type=Path, required=True)
    ap.add_argument("--minuti", type=float, default=320)
    args = ap.parse_args()
    args.cartella.mkdir(parents=True, exist_ok=True)
    api = Netatmo(time.time() + args.minuti * 60)
    fatti = {a["name"] for a in json.loads(_gh("view", TAG, "--json", "assets"))["assets"] if a["state"] == "uploaded"}

    def salva(n: str) -> None:
        _gh("upload", TAG, str(args.cartella / n), "--clobber")
        fatti.add(n)

    def leggi(n: str) -> dict:
        if n not in fatti:
            return {}
        _gh("download", TAG, "-p", n, "-D", str(args.cartella), "--clobber")
        return json.loads((args.cartella / n).read_text())

    censite, scarti, finite = leggi("sensori_zone.json"), leggi("scarti.json"), 0
    try:
        for zona, riquadro in ZONE.items():
            if tuple(censite.get(zona, {}).get("riquadro", ())) != tuple(riquadro):
                censite[zona] = {**censite.get(zona, {}), "riquadro": riquadro, "stazioni": elenco(api, zona)}
                (args.cartella / "sensori_zone.json").write_text(json.dumps(censite))
                salva("sensori_zone.json")
        gare = {z: graduatoria(censite[z]["stazioni"]) for z in ZONE}
        for z, (_, posti) in gare.items():
            print(f"{z}: posti per fascia di quota {dict(sorted(posti.items()))}", flush=True)
        attive = list(ZONE)
        while attive:                                         # a turno, così le zone avanzano insieme
            for z in list(attive):
                s = prossimo(z, *gare[z], fatti, scarti)
                if s is None:
                    attive.remove(z)
                    continue
                df, motivo = scarica(api, s)
                if df is None:
                    scarti[s["id"]] = motivo
                    (args.cartella / "scarti.json").write_text(json.dumps(scarti))
                    salva("scarti.json")
                else:
                    df.to_parquet(args.cartella / nome(z, s), index=False)
                    salva(nome(z, s))
        finite = 1
    except FineTempo:
        print("tempo finito: rilanciare, riprende da qui")
    for z in ZONE:
        n = [f for f in fatti if f.startswith(z + "_")]
        print(f"{z}: {len(n)}/{PER_ZONA} sensori scaricati", flush=True)
    print(f"scartati {len(scarti)}, chiamate Netatmo {api.chiamate}, {'completo' if finite else 'da riprendere'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
