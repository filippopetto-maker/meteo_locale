"""
archivio_m2_italia.py — Corse vere di ICON-2I e IFS sull'Italia con i campi di M2 (T, umidità, vento), da AWS

Serve alle prove di M2 su griglia fuori dal Lazio (anticipi 1–48 h). `icon2i_italia` di archivio_corse.py non
basta: ha i campi della pioggia, su celle da 5 km, senza temperatura, umidità e vento al suolo. Qui, per tutta
l'Italia (le zone di prova si scelgono dopo):
  - m2icon: ICON-2I 00 e 12 UTC, prime 60 h. Campi al suolo ai pixel nativi (0,02° × 0,025°, ~2,2 km), come li
    legge model/griglia_m2.py. Nativi anche T e umidità a 1000 e 925 hPa, che servono alle inversioni
    (scripts/griglia_profilo.py): a pixel dimezzati sopra i 200 m l'errore arriva a 1–2 °C. Gli altri livelli,
    nubi, radiazione e pressione, più lisci, un pixel ogni due per lato (~4,5 km)
  - m2ifs: IFS 0,25° 00 e 12 UTC, prime 60 h a passi di 3 h

AWS tiene solo gli ultimi ~93 giorni di corse: si parte dalla più VECCHIA, che è la prossima a sparire.
Con --carica ogni file va nella release privata m2-italia-AAAA-MM e si cancella in locale. Riprendibile: salta
i file già caricati (o già presenti in --uscita). Non sta in corse-AAAA-MM: lì si arriva a ~870 file al mese e
una release ne tiene al massimo 1000.

Formato: .npz; ogni campo è int16 (tempo, lat, lon), in unità di `passo_<campo>`, come differenza dall'ora
prima (comprime meglio dei float16). Si legge con leggi_corsa(), che restituisce float32 e NaN dove manca.

    python scripts/archivio_m2_italia.py --uscita /tmp/m2italia --carica [--dal 2026-09-23] [--al ...]
    python scripts/archivio_m2_italia.py --uscita /Volumes/CHIAVETTA/m2italia          # copia locale
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import archivio_corse  # noqa: E402
from archivio_corse import BUCKET, ITALIA, ORE_MAX, componenti, griglia_regolare, leggi  # noqa: E402

REPO = "filippopetto-maker/metek-core"
MANCA = -32768
archivio_corse.INTERO_MB = 70     # i file IFS sono di 45–62 MB: interi in 4–10 s, a pezzi molto di più
LIVELLI = (1000, 925, 850)
# campo: passo di arrotondamento. wind_* diventa u_*/v_* (m/s).
NATIVI = {"temperature_2m": 0.1, "relative_humidity_2m": 1, "wind_10m": 0.1, "soil_temperature_0cm": 0.2,
         "snow_depth": 0.01, **{f"temperature_{p}hPa": 0.1 for p in (1000, 925)},
         **{f"relative_humidity_{p}hPa": 2 for p in (1000, 925)}}
LISCI = {"temperature_850hPa": 0.1, "temperature_700hPa": 0.1, "relative_humidity_850hPa": 2, **{f"geopotential_height_{p}hPa": 1 for p in LIVELLI}, "wind_850hPa": 0.2,
         "cloud_cover": 2, "cloud_cover_low": 2, "shortwave_radiation": 5, "pressure_msl": 0.1}
IFS = {"temperature_2m": 0.1, "relative_humidity_2m": 1, "cloud_cover": 1, "shortwave_radiation": 1,
       "wind_uv_10m": 0.1}
# nome: (cartella S3, {campo: (passo, salto dei pixel)})
MODELLI = {
    "m2icon": ("italia_meteo_arpae_icon_2i",
               {**{v: (q, 1) for v, q in NATIVI.items()}, **{v: (q, 2) for v, q in LISCI.items()}}),
    "m2ifs": ("ecmwf_ifs025", {v: (q, 1) for v, q in IFS.items()}),
}
CORSE = (0, 12)

logger = logging.getLogger("archivio_m2_italia")


def codifica(a: np.ndarray, passo: float) -> np.ndarray:
    """(lat, lon, ore) float → (ore, lat, lon) int16, differenza dall'ora prima (modulo 2^16, quindi esatta)."""
    x = np.round(np.moveaxis(a, 2, 0) / passo)
    if np.nanmax(np.abs(x), initial=0) > 32767:
        raise ValueError(f"valori fuori da int16 con passo {passo}")
    x = np.where(np.isfinite(x), x, MANCA).astype("int16")
    x[1:] = x[1:] - x[:-1]
    return x


def leggi_corsa(f, campi=None) -> dict[str, np.ndarray]:
    """File → {campo: float32 (ore, lat, lon)} più tempi, corsa, lat, lon, lat2, lon2 (pixel dei campi lisci)."""
    out = {}
    with np.load(f, allow_pickle=False) as z:
        for k in z.files:
            if k.startswith("passo_") or (campi is not None and f"passo_{k}" in z.files and k not in campi):
                continue
            if f"passo_{k}" not in z.files:
                out[k] = z[k]
                continue
            x = np.cumsum(z[k], axis=0, dtype="int16")
            out[k] = np.where(x == MANCA, np.nan, x * np.float32(z[f"passo_{k}"])).astype("float32")
            if k == "shortwave_radiation":
                # media dell'ora (o delle 3 h) prima: su AWS manca l'istante della corsa e il file comincia da un passo
                # dopo (controllato con l'archivio continuo, 27/12/2026: con lo spostamento lo scarto è zero)
                out[k] = np.concatenate([np.full_like(out[k][:1], np.nan), out[k]])[:len(z["tempi"])]
    return out


def archivia(fs, nome: str, corsa: datetime, uscita: Path, lettori: int = 4) -> Path | None:
    """Una corsa in un .npz; None se su AWS non c'è o non è completa."""
    cartella_s3, campi = MODELLI[nome]
    cartella = f"{cartella_s3}/{corsa:%Y/%m/%d/%H%M}Z"
    try:
        meta = json.loads(fs.cat_file(f"{BUCKET}/{cartella}/meta.json"))
        presenti = {Path(p).stem for p in fs.ls(f"{BUCKET}/{cartella}", detail=False)}
    except FileNotFoundError:
        return None
    nomi = [w for v in campi for w in (
        [v] if not v.startswith("wind_") else [v.replace("wind_uv", f"wind_{c}_component") for c in "uv"]
        if v.startswith("wind_uv") else [v.replace("wind", f"wind_{c}") for c in ("speed", "direction")])]
    mancanti = sorted(set(nomi) - presenti)
    if "temperature_2m" in mancanti or (mancanti and datetime.now(timezone.utc) - corsa < timedelta(days=2)):
        return None                                          # forse ancora in scrittura: al prossimo giro
    corsa64 = np.datetime64(corsa.replace(tzinfo=None), "m")
    tempi = np.array([t.replace("Z", "") for t in meta["valid_times"]], dtype="datetime64[m]")
    tempi = tempi[tempi <= corsa64 + np.timedelta64(ORE_MAX, "h")]
    import omfiles
    forma = omfiles.OmFileReader.from_fsspec(fs, f"{BUCKET}/{cartella}/temperature_2m.om").shape
    lat, lon = griglia_regolare(meta, forma[:2])
    m = 0.5 if nome == "m2ifs" else 0.05
    ri = np.where((lat >= ITALIA["lat_min"] - m) & (lat <= ITALIA["lat_max"] + m))[0]
    ci = np.where((lon >= ITALIA["lon_min"] - m) & (lon <= ITALIA["lon_max"] + m))[0]
    sel = (slice(ri[0], ri[-1] + 1), slice(ci[0], ci[-1] + 1), slice(0, len(tempi)))
    la, lo = lat[ri], lon[ci]

    def campo(v):
        passo, salto = campi[v]
        if v.startswith("wind_"):
            d = componenti(fs, cartella, v, sel, presenti) or {}
        else:
            d = {v: leggi(fs, cartella, v, sel)} if v in presenti else {}
        return {k: (codifica(a[::salto, ::salto], passo), passo) for k, a in d.items()}

    out = {"tempi": tempi, "corsa": corsa64, "lat": la, "lon": lo}
    if any(salto == 2 for _, salto in campi.values()):
        out["lat2"], out["lon2"] = la[::2], lo[::2]
    if mancanti:
        logger.warning(f"{nome} {corsa:%Y-%m-%d %HZ}: mancano {', '.join(mancanti)}")
    with ThreadPoolExecutor(lettori) as pool:
        for d in pool.map(campo, campi):
            for k, (x, passo) in d.items():
                out[k], out[f"passo_{k}"] = x, passo
    f = uscita / f"{nome}_{corsa:%Y%m%d%H}.npz"
    tmp = f.with_suffix(".parziale.npz")                     # un file interrotto non deve sembrare finito
    np.savez_compressed(tmp, **out)
    tmp.rename(f)
    return f


# ── release GitHub ───────────────────────────────────────────────────────────

def _gh(*args) -> str:
    r = subprocess.run(["gh", "release", *args, "-R", REPO], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"gh release {args[0]}: {r.stderr.strip()[:300]}")
    return r.stdout


def caricati(tag: str) -> set[str]:
    """Nomi dei file già caricati per intero nella release, creata se manca."""
    try:
        return {a["name"] for a in json.loads(_gh("view", tag, "--json", "assets"))["assets"] if a["state"] == "uploaded"}
    except RuntimeError as e:
        if "release not found" not in str(e):
            raise
    _gh("create", tag, "--latest=false", "--title", f"Corse M2 Italia {tag[-7:]}", "--notes",
        "ICON-2I e IFS sull'Italia, campi di M2 (scripts/archivio_m2_italia.py). Fonte: Open-Meteo (CC-BY 4.0).")
    return set()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--uscita", type=Path, required=True)
    ap.add_argument("--dal", help="prima data (AAAA-MM-GG); senza, 95 giorni fa")
    ap.add_argument("--al", help="ultima data compresa; senza, oggi")
    ap.add_argument("--modelli", default=",".join(MODELLI))
    ap.add_argument("--carica", action="store_true", help="carica nelle release private e cancella in locale")
    ap.add_argument("--minuti", type=float, help="non comincia corse nuove dopo questi minuti")
    ap.add_argument("--parte", default="0/1", help="i/n: solo una corsa ogni n, per più processi insieme")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    import s3fs
    fs = s3fs.S3FileSystem(anon=True)
    args.uscita.mkdir(parents=True, exist_ok=True)
    adesso = datetime.now(timezone.utc)

    def data(s):
        return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)
    t = data(args.dal) if args.dal else (adesso - timedelta(days=95)).replace(hour=0, minute=0, second=0, microsecond=0)
    fine = min(data(args.al) + timedelta(days=1), adesso) if args.al else adesso
    i, n = map(int, args.parte.split("/"))
    corse = []
    while t < fine:
        corse += [t + timedelta(hours=h) for h in CORSE if t + timedelta(hours=h) < fine]
        t += timedelta(days=1)
    rel: dict[str, set[str]] = {}
    t0, fatti, saltati, assenti, errori = time.time(), 0, 0, 0, 0
    for corsa in corse[i::n]:                                              # dalla più vecchia
        for nome in args.modelli.split(","):
            if args.minuti and time.time() - t0 > args.minuti * 60:
                logger.info(f"tempo finito, il resto al prossimo giro: fatti {fatti}, errori {errori}")
                return 1 if errori else 0
            f = args.uscita / f"{nome}_{corsa:%Y%m%d%H}.npz"
            try:
                if args.carica:
                    tag = f"m2-italia-{corsa:%Y-%m}"
                    if tag not in rel:
                        rel[tag] = caricati(tag)
                    if f.name in rel[tag]:
                        saltati += 1
                        continue
                elif f.exists():
                    saltati += 1
                    continue
                tic = time.time()
                if not f.exists() and archivia(fs, nome, corsa, args.uscita) is None:
                    assenti += 1
                    logger.info(f"{f.name}: su AWS non c'è o non è ancora completa")
                    continue
                mb, t1 = f.stat().st_size / 1e6, time.time() - tic
                if args.carica:
                    _gh("upload", tag, str(f), "--clobber")
                    os.remove(f)
                fatti += 1
                logger.info(f"{f.name}: {mb:.1f} MB, lettura {t1:.0f} s, totale {time.time() - tic:.0f} s")
            except Exception as e:                                         # una corsa rotta non ferma le altre
                errori += 1
                logger.warning(f"{f.name}: {type(e).__name__}: {e}")
    logger.info(f"fatti {fatti}, già presenti {saltati}, assenti su AWS {assenti}, errori {errori}")
    return 1 if errori else 0


if __name__ == "__main__":
    sys.exit(main())
