"""
punti_italia.py — ICON-2I e IFS ora per ora nei punti di M2 Italia (sensori candidati e aeroporti)

Dalla serie continua di Open-Meteo su AWS (openmeteo/data), dal 13/04/2025: sono i campi per addestrare; per la prova
sulle corse vere fino a +48 h c'è archivio_m2_italia.py. Legge i file interi (~100 GB in transito, niente su disco) e
tiene solo i punti, con interpolazione bilineare come storico_griglia.py. Differenze volute:
  - direzione del vento dalla media vettoriale dei 4 vicini (in gradi, fra 350° e 10° la media dà 180°);
  - dove un vicino non ha dati (suolo e neve sul mare) si usano gli altri.
IFS è triorario e resta triorario: il passaggio a 1 h lo fa chi legge.

Punti: i candidati di netatmo_zone.graduatoria (uno per cella e fascia, così ci sono anche le riserve) da
sensori_zone.json e gli aeroporti da elenco.json. Uscita: punti.json, icon.npz, ifs.npz (interi a 16 bit, differenze
nel tempo; si leggono con leggi()). Nel log solo conteggi.

    python scripts/punti_italia.py --sensori sensori_zone.json --aeroporti elenco.json --cartella punti
    python scripts/punti_italia.py --reti --cartella punti     # anemometri di Bolzano e Trento → *_reti.npz
    python scripts/punti_italia.py --lista lomb/stazioni.json --cartella punti_lombardia
    python scripts/punti_italia.py --arpae --cartella punti    # stazioni di Arpae Emilia-Romagna → *_arpae.npz
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]

SRC = {
    "icon": {"path": "openmeteo/data/italia_meteo_arpae_icon_2i", "lat0": 33.7, "dlat": 0.02, "lon0": 3.0,
             "dlon": 0.025, "passo": 1, "blocco": 96,
             # variabile: unità minima salvata
             "var": {"temperature_2m": .01, "relative_humidity_2m": .1, "wind_speed_10m": .01, "wind_direction_10m": .1,
                     "temperature_850hPa": .01, "temperature_700hPa": .01, "wind_speed_850hPa": .01,
                     # profilo verticale e suolo, per l'inversione (griglia_profilo.py)
                     "temperature_1000hPa": .01, "temperature_925hPa": .01, "geopotential_height_1000hPa": .1,
                     "geopotential_height_925hPa": .1, "geopotential_height_850hPa": .1,
                     "relative_humidity_1000hPa": .1, "relative_humidity_925hPa": .1, "relative_humidity_850hPa": .1,
                     "soil_temperature_0cm": .01, "snow_depth": .001}},
    "ifs": {"path": "openmeteo/data/ecmwf_ifs025", "lat0": -90.0, "dlat": 0.25, "lon0": -180.0, "dlon": 0.25,
            "passo": 3, "blocco": 104,
            "var": {"temperature_2m": .01, "relative_humidity_2m": .1, "cloud_cover": .1, "wind_u_component_10m": .01,
                    "wind_v_component_10m": .01, "shortwave_radiation": .1}},
}
VUOTO = -32768


def leggi(f: Path, var: str) -> pd.DataFrame:
    """Tabella ore (UTC) × punti di una variabile."""
    z = np.load(f)
    a = np.cumsum(z[var], axis=1, dtype="int16")
    x = np.where(a == VUOTO, np.nan, a * z[f"{var}|passo"]).astype("float32")
    return pd.DataFrame(x.T, index=pd.to_datetime(z["ore"] * 3600, unit="s", utc=True), columns=z["id"])


def _pesi(s: dict, lat, lon):
    fi, fj = (lat - s["lat0"]) / s["dlat"], (lon - s["lon0"]) / s["dlon"]
    i, j = np.floor(fi).astype(int), np.floor(fj).astype(int)
    u, v = (fi - i).astype("float32"), (fj - j).astype("float32")
    return [(i, j, (1 - u) * (1 - v)), (i, j + 1, (1 - u) * v), (i + 1, j, u * (1 - v)), (i + 1, j + 1, u * v)]


def interpola(campo: np.ndarray, pesi, gradi: bool = False) -> np.ndarray:
    """campo (lat, lon, tempo) → (punti, tempo); vicini senza dati esclusi."""
    num = den = 0
    for i, j, w in pesi:
        x = campo[i, j]
        ok = np.isfinite(x)
        y = np.exp(1j * np.radians(np.where(ok, x, 0))) if gradi else np.where(ok, x, 0)
        num, den = num + w[:, None] * y * ok, den + w[:, None] * ok
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, np.degrees(np.angle(num)) % 360 if gradi else num / den, np.nan)


def punti(sensori: Path, aeroporti: Path) -> pd.DataFrame:
    import netatmo_zone as N
    s = json.loads(sensori.read_text())
    r = [{"id": x["id"], "tipo": "netatmo", "zona": z, "fascia": f, "lat": x["lat"], "lon": x["lon"], "quota": x["quota"]}
         for z in N.ZONE for f, g in N.graduatoria(s[z]["stazioni"])[0].items() for x in g]
    r += [{"id": x["icao"], "tipo": "metar", "zona": None, "fascia": None, "lat": x["lat"], "lon": x["lon"],
           "quota": x["quota"]} for x in json.loads(aeroporti.read_text())]
    p = pd.DataFrame(r).drop_duplicates("id").reset_index(drop=True)
    return p[p.lat.between(34, 48.5) & p.lon.between(3.5, 21.5)].reset_index(drop=True)


def punti_reti(dal: str) -> pd.DataFrame:
    """Anemometri delle province di Bolzano e Trento (elenco pubblico dell'Open Data Hub) con dati dopo `dal`."""
    import requests
    r = []
    for rete, tipo in (("SIAG", "wind-speed"), ("meteotrentino", "wind10m_speed")):
        q = requests.get(f"https://mobility.api.opendatahub.com/v2/flat/MeteoStation/{tipo}/latest", timeout=120,
                         params={"limit": -1, "where": f'sorigin.eq."{rete}"', "select": "scode,scoordinate,mvalidtime"})
        q.raise_for_status()
        r += [{"id": f"{rete}:{x['scode']}", "tipo": "rete", "zona": rete, "fascia": None, "lat": x["scoordinate"]["y"],
               "lon": x["scoordinate"]["x"], "quota": None}
              for x in q.json()["data"] if x.get("scoordinate") and x["mvalidtime"][:10] >= dal]
    return pd.DataFrame(r).drop_duplicates("id").sort_values("id").reset_index(drop=True)


ARPAE = "https://dati-simc.arpae.it/opendata/osservati/meteo/storico"


def _stazioni_arpae(mese: str) -> dict[str, tuple]:
    """{rete:lon_lat: (rete, lat, lon, quota)} di chi misura temperatura (2 m) o vento in un mese dell'archivio."""
    import gzip
    import io
    import requests
    for k in range(5):
        try:
            q = requests.get(f"{ARPAE}/{mese}.json.gz", timeout=180)
            q.raise_for_status()
            break
        except requests.RequestException:
            if k == 4:
                raise
            time.sleep(5 * (k + 1))
    r = {}
    for riga in gzip.open(io.BytesIO(q.content), "rb"):
        # una lettura ogni 6 ore basta per l'elenco
        if not any(h in riga[:260] for h in (b'T00:00:00Z"', b'T06:00:00Z"', b'T12:00:00Z"', b'T18:00:00Z"')):
            continue
        if b'"B12101"' not in riga and b'"B11002"' not in riga:
            continue
        x = json.loads(riga)
        fisse = next((d["vars"] for d in x["data"] if "timerange" not in d), {})
        r[f"{x['network']}:{x['lon']}_{x['lat']}"] = (x["network"], x["lat"] / 1e5, x["lon"] / 1e5,
                                                       fisse.get("B07030", {}).get("v"))
    return r


def punti_arpae(dal: str, al: str) -> pd.DataFrame:
    """Stazioni della rete di Arpae presenti in almeno un mese su tre del periodo (archivio pubblico)."""
    mesi = [str(m) for m in pd.period_range(dal, pd.Timestamp(al) - pd.Timedelta(days=1), freq="M")]
    r = {}
    for m in sorted({*mesi[::3], mesi[-1]}):
        r.update(_stazioni_arpae(m))
    return pd.DataFrame([{"id": k, "tipo": "rete", "zona": "arpae", "fascia": v[0], "lat": v[1], "lon": v[2], "quota": v[3]}
                         for k, v in sorted(r.items())])


def estrai(nome: str, p: pd.DataFrame, dal: str, al: str, scadenza: float, processi: int = 4) -> tuple[dict, dict]:
    """({variabile: interi (punti, tempo)} più ore e id, conteggi)."""
    import omfiles
    import s3fs
    s = SRC[nome]
    fs = s3fs.S3FileSystem(anon=True, config_kwargs={"max_pool_connections": 32})
    h0, h1 = (int(pd.Timestamp(x, tz="UTC").timestamp()) // 3600 for x in (dal, al))
    ore = np.arange(-(-h0 // s["passo"]) * s["passo"], h1, s["passo"])
    per = s["blocco"] * s["passo"]
    blocchi = range(int(ore[0]) // per, int(ore[-1]) // per + 1)
    pesi = _pesi(s, p.lat.to_numpy(float), p.lon.to_numpy(float))
    r0, r1 = min(x[0].min() for x in pesi), max(x[0].max() for x in pesi) + 1
    c0, c1 = min(x[1].min() for x in pesi), max(x[1].max() for x in pesi) + 1
    pesi = [(i - r0, j - c0, w) for i, j, w in pesi]
    out = {v: np.full((len(p), len(ore)), VUOTO, "int16") for v in s["var"]}
    conta = {"file": 0, "assenti": 0, "GB": 0.0}

    def uno(lavoro):
        v, c = lavoro
        f = f"{s['path']}/{v}/chunk_{c}.om"
        for k in range(6):
            if time.time() > scadenza:
                raise TimeoutError("tempo finito")
            try:
                dati = fs.cat_file(f)
                break
            except FileNotFoundError:
                return 0
            except Exception:                                 # rete: si aspetta e si riprova
                if k == 5:
                    raise
                time.sleep(10 * (k + 1))
        with tempfile.NamedTemporaryFile(suffix=".om") as t:
            t.write(dati)
            t.flush()
            campo = np.asarray(omfiles.OmFileReader(t.name)[r0:r1, c0:c1, :], "float32")
        x = interpola(campo, pesi, gradi=v.startswith("wind_direction"))
        if v == "snow_depth":
            x = np.minimum(x, 30.0)                           # ghiacciai: ICON supera i 32 m, fuori scala per int16
        k = c * per + np.arange(x.shape[1]) * s["passo"]
        dentro = (k >= ore[0]) & (k <= ore[-1])
        q = np.rint(x[:, dentro] / s["var"][v])
        if np.nanmax(np.abs(q), initial=0) > 32767:
            raise ValueError(f"{nome} {v}: valore fuori scala")
        out[v][:, (k[dentro] - ore[0]) // s["passo"]] = np.where(np.isfinite(q), q, VUOTO).astype("int16")
        return len(dati)

    with ThreadPoolExecutor(processi) as ex:
        for n in ex.map(uno, [(v, c) for c in blocchi for v in s["var"]]):
            conta["file"] += n > 0
            conta["assenti"] += n == 0
            conta["GB"] += n / 1e9
    vuoti = {v: float((a == VUOTO).mean()) for v, a in out.items()}
    conta["vuoti_max"] = max(vuoti, key=vuoti.get), round(max(vuoti.values()), 4)
    return {**{v: np.diff(a, axis=1, prepend=np.int16(0)) for v, a in out.items()},
            **{f"{v}|passo": q for v, q in s["var"].items()}, "ore": ore, "id": p.id.to_numpy(str)}, conta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensori", type=Path)
    ap.add_argument("--aeroporti", type=Path)
    ap.add_argument("--reti", action="store_true", help="anemometri di Bolzano e Trento al posto di sensori e aeroporti")
    ap.add_argument("--arpae", action="store_true", help="stazioni di Arpae Emilia-Romagna")
    ap.add_argument("--lista", type=Path, help="elenco qualsiasi di stazioni (json: id, lat, lon, quota): stazioni_lombardia.py")
    ap.add_argument("--cartella", type=Path, required=True)
    ap.add_argument("--dal", default="2025-04-13")
    ap.add_argument("--al", default="2026-12-25", help="escluso")
    ap.add_argument("--minuti", type=float, default=150)
    a = ap.parse_args()
    if not (a.reti or a.arpae or a.lista) and not (a.sensori and a.aeroporti):
        ap.error("servono --sensori e --aeroporti, oppure --reti, --arpae o --lista")
    coda = "_reti" if a.reti else "_arpae" if a.arpae else ""
    a.cartella.mkdir(parents=True, exist_ok=True)
    if a.lista:
        p = pd.read_json(a.lista).assign(tipo="rete", zona="lista", fascia=None).sort_values("id").reset_index(drop=True)
    else:
        p = punti_reti(a.dal) if a.reti else punti_arpae(a.dal, a.al) if a.arpae else punti(a.sensori, a.aeroporti)
    p.to_json(a.cartella / f"punti{coda}.json", orient="records")
    print(f"punti {len(p)}:", p.groupby(p.zona.fillna("aeroporti")).size().to_dict(), flush=True)
    for nome in SRC:
        t = time.time()
        dati, c = estrai(nome, p, a.dal, a.al, t + a.minuti * 60)
        f = a.cartella / f"{nome}{coda}.npz"
        np.savez_compressed(f, **dati)
        print(f"{nome}: {len(dati['ore'])} istanti, file letti {c['file']} ({c['GB']:.0f} GB), assenti {c['assenti']}, "
              f"più vuoti {c['vuoti_max']}, uscita {f.stat().st_size / 1e6:.0f} MB, {(time.time() - t) / 60:.1f} min",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
