"""
censimento_sensori.py — Quanti sensori ci sono nelle zone candidate per le prove di M2 fuori dal Lazio

Per ogni zona: stazioni Netatmo pubbliche con temperatura (getpublicdata su riquadri di 0,15°, solo dove c'è terra),
divise per fascia di quota dichiarata, quante hanno l'anemometro, quanti riquadri di 0,2° coprono; su un campione,
quante hanno già dati ad aprile 2025 (inizio dell'archivio di ICON-2I); aeroporti METAR.

Usa lo stesso account Netatmo della produzione: ~400 chiamate (limite 500/ora) e un rinnovo del token, che annulla
quello di un'ingestion in corso. Per questo parte solo fra i minuti 4–12 e 34–42, lontano dai giri delle :00 e :30.

Su Actions stampa solo conteggi per zona; le stazioni vanno in --uscita (release privata, mai nel log).

    python scripts/censimento_sensori.py --uscita sensori.json [--zone emilia,adige] [--campione 20]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mainMETEO as mm  # noqa: E402

ZONE = {  # lat min, lat max, lon min, lon max
    "emilia": (44.1, 45.1, 10.3, 12.4),
    "lombardia": (45.0, 46.0, 8.8, 10.3),
    "adige": (45.75, 46.75, 10.6, 11.9),
    "puglia": (39.8, 41.4, 16.3, 18.55),
}
PASSO = 0.15
FASCE = (-50, 200, 400, 800, 1200, 5000)
MISURE = "https://api.netatmo.com/api/getmeasure"
AEROPORTI = "https://aviationweather.gov/api/data/stationinfo"
APRILE_2025 = int(datetime(2025, 4, 14, tzinfo=timezone.utc).timestamp())
PAUSA = 1.2


class Netatmo:
    def __init__(self, massimo: int):
        self.massimo, self.chiamate, self.token = massimo, 0, mm._refresh_netatmo_token()

    def get(self, url: str, par: dict) -> list | dict:
        for tentativo in range(4):
            if self.chiamate >= self.massimo:
                raise RuntimeError(f"tetto di {self.massimo} chiamate raggiunto")
            self.chiamate += 1
            time.sleep(PAUSA)
            r = requests.get(url, headers={"Authorization": f"Bearer {self.token}"}, params=par, timeout=60)
            if r.ok:
                return r.json().get("body") or []
            try:
                codice = r.json()["error"]["code"]
            except (ValueError, KeyError, TypeError):
                codice = None
            if r.status_code == 429 or codice == 26:           # quota: ci si ferma, serve alla produzione
                raise RuntimeError("limite di chiamate Netatmo raggiunto")
            if codice in (2, 3):
                self.token = mm._refresh_netatmo_token()
            else:
                time.sleep(15 * (tentativo + 1))
        raise RuntimeError(f"Netatmo HTTP {r.status_code} code={codice}")


def riquadri(zona, h, lat, lon) -> list[tuple[float, float]]:
    """Angoli sud-ovest dei riquadri con almeno un pixel di terra (HSURF di ICON-2I: in mare è molto negativo)."""
    a, b, c, d = zona
    out = []
    for la in np.arange(a, b - 1e-6, PASSO):
        for lo in np.arange(c, d - 1e-6, PASSO):
            r = h[(lat >= la) & (lat <= la + PASSO)][:, (lon >= lo) & (lon <= lo + PASSO)]
            if (r > -50).any():
                out.append((round(float(la), 3), round(float(lo), 3)))
    return out


def stazione(dev: dict) -> dict | None:
    try:
        lon, lat = dev["place"]["location"]
        modulo = next(k for k, m in dev["measures"].items() if "temperature" in m.get("type", []))
    except (KeyError, ValueError, TypeError, StopIteration):
        return None
    return {"id": dev["_id"], "modulo": modulo, "lat": lat, "lon": lon, "quota": dev["place"].get("altitude"),
            "vento": any("wind_strength" in m for m in dev["measures"].values())}


def aeroporti(zona) -> list[str] | None:
    a, b, c, d = zona
    try:
        r = requests.get(AEROPORTI, params={"bbox": f"{a},{c},{b},{d}", "format": "json"}, timeout=60)
        r.raise_for_status()
        return sorted(s["icaoId"] for s in r.json() if s.get("icaoId") and "METAR" in (s.get("siteType") or []))
    except (requests.RequestException, ValueError):
        return None


def riepilogo(nome: str, st: list[dict], n_riq: int, storia: tuple[int, int], icao) -> str:
    q = [s["quota"] for s in st if s["quota"] is not None]
    fasce = np.histogram(q, FASCE)[0]
    celle = Counter((int(s["lat"] // 0.2), int(s["lon"] // 0.2)) for s in st)
    return (f"{nome}: {len(st)} Netatmo in {n_riq} riquadri; celle 0,2° coperte {len(celle)}; con vento "
            f"{sum(s['vento'] for s in st)}\n  quota <200/200-400/400-800/800-1200/>1200 m: "
            f"{' / '.join(map(str, fasce))} (senza quota {len(st) - len(q)})\n"
            f"  dati già ad aprile 2025: {storia[0]} su {storia[1]} provate\n"
            f"  METAR: {'non letti' if icao is None else f'{len(icao)} ' + ' '.join(icao)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--uscita", type=Path, required=True)
    ap.add_argument("--zone", default=",".join(ZONE))
    ap.add_argument("--campione", type=int, default=20, help="stazioni per zona di cui provare lo storico")
    ap.add_argument("--massimo", type=int, default=430, help="tetto di chiamate Netatmo")
    args = ap.parse_args()
    import omfiles
    import s3fs
    f = "openmeteo/data/italia_meteo_arpae_icon_2i/static/HSURF.om"
    h = np.asarray(omfiles.OmFileReader.from_fsspec(s3fs.S3FileSystem(anon=True), f)[:, :])
    lat, lon = 33.7 + 0.02 * np.arange(h.shape[0]), 3.0 + 0.025 * np.arange(h.shape[1])
    lavoro = {z: riquadri(ZONE[z], h, lat, lon) for z in args.zone.split(",")}
    print("riquadri:", {z: len(r) for z, r in lavoro.items()}, flush=True)
    while not 4 <= datetime.now(timezone.utc).minute % 30 <= 12:
        time.sleep(20)
    api, out, esito = Netatmo(args.massimo), {}, 0
    caso = random.Random(7)
    for z, riq in lavoro.items():
        a, b, c, d = ZONE[z]
        trovate, provate, vecchie, fatti = {}, 0, 0, 0
        try:
            for la, lo in riq:
                par = {"lat_sw": la, "lat_ne": round(la + PASSO, 3), "lon_sw": lo, "lon_ne": round(lo + PASSO, 3),
                       "required_data": "temperature", "filter": "true"}
                for dev in api.get(mm.NETATMO_PUBDATA_URL, par):
                    s = stazione(dev)
                    if s and a <= s["lat"] <= b and c <= s["lon"] <= d:
                        trovate[s["id"]] = s
                fatti += 1
            ids = sorted(trovate)
            for i in caso.sample(ids, min(args.campione, len(ids))):
                s = trovate[i]
                m = api.get(MISURE, {"device_id": i, "module_id": s["modulo"], "scale": "1day", "type": "temperature",
                                     "date_begin": APRILE_2025, "date_end": APRILE_2025 + 7 * 86400, "limit": 7})
                s["aprile_2025"] = bool(m)
                provate, vecchie = provate + 1, vecchie + bool(m)
        except RuntimeError as e:
            esito = 1
            print(f"{z}: interrotta a {fatti}/{len(riq)} riquadri: {e}", flush=True)
        st = list(trovate.values())
        out[z] = {"riquadro": ZONE[z], "riquadri_fatti": fatti, "riquadri": len(riq), "metar": aeroporti(ZONE[z]),
                  "stazioni": st}
        print(riepilogo(z, st, fatti, (vecchie, provate), out[z]["metar"]), flush=True)
    args.uscita.write_text(json.dumps(out))
    print(f"chiamate Netatmo: {api.chiamate}")
    return esito


if __name__ == "__main__":
    sys.exit(main())
