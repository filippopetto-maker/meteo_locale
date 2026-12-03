"""
griglia_m2.py — M2 su griglia: temperatura, umidità e vento M2 su tutte le celle della mappa, ora attuale e +1…+48 h

Dal 11/2026 (temperatura; umidità e vento dal 12/11/2026). Ogni ora, nell'export:
  1. ultima corsa ICON-2I (2,2 km) e IFS 0,25° dall'archivio Open-Meteo su AWS (s3://openmeteo/data_run,
     anonimo, niente quota), letta solo sul riquadro del Lazio
  2. (fino al 15/11/2026 c'erano celle intermedie di 5 km, che toglievano il dettaglio di ICON-2I)
  3. pixel della mappa (250×220, ~1 km): ICON-2I a 2,2 km e IFS letti direttamente nel pixel (bilineare),
     come nello storico di addestramento, temperatura riportata dalla quota del modello (HSURF nel pixel)
     a quella del pixel (−0,65 °C/100 m), variabili di terreno del pixel (DEM Copernicus 90 m, WorldCover), correzioni LightGBM
     (spente fra 1.600 e 2.100 m; nessuna correzione in mare):
       temperatura  175 stazioni, 19 mesi, più le corse vere a 48 h
       umidità      ICON-2I portata alla quota del pixel per punto di rugiada + correzione (181 stazioni)
       vento 10 m   taratura del vento di ICON-2I sui 7 aeroporti METAR (senza terreno: 7 punti in pianura
                    non bastano) più le corse vere; la direzione è quella di ICON-2I, ruotata entro ~6 km
                    verso l'M2 delle stazioni (dal 12/11/2026, in griglia_vento_48h.json a passi di 2°)
  4. aggancio alle stazioni (dal 3/12/2026): nel pixel della stazione la mappa vale esattamente quanto la
     stazione; intorno lo scarto stazione − griglia si attenua entro ~6 km e a quote simili (±300 m; vento
     15 km e ±500 m), e fra più stazioni vicine pesa quasi solo la più vicina, senza medie. Le ore di
     previsione si agganciano sempre (prima si saltavano le stazioni a più di 2,5 °C, proprio nelle
     inversioni notturne, e le stazioni vicine si diluivano a vicenda); le misure dell'ora attuale no se
     lontane sia dalla griglia sia da ICON (> 5 °C, 30 punti %, fattore 4 nel vento: sensore guasto).
     Ore di previsione: M2 delle stazioni (forecast_48h). Ora attuale: misure delle stazioni (meno di
     90 minuti) per temperatura e umidità; per il vento l'M2 della +1h (gli anemometri Netatmo sono
     riparati e misurano meno del vento a 10 m).

File (bundle dei modelli, models.lock): model/griglia_m2/{modello,modello_umidita,modello_vento}.txt.gz,
model/griglia_m2/statico.npz (terreno di pixel e stazioni; lo costruisce scripts/griglia_m2_statico.py).

Uscita: un dict {nome file: contenuto} per docs/data/: griglia_48h.json (temperatura, passi di 0,2 °C),
griglia_umidita_48h.json (passi dell'1%), griglia_vento_48h.json (passi di 1 km/h). Stesso formato per
tutti: prima ora intera e poi variazioni da un'ora all'altra, deflate e base64 (il sito le decomprime con
DecompressionStream); "ora" è la prima ora del file se c'è l'ora attuale. ~0,9 + 0,7 + 0,6 MB.
"""

from __future__ import annotations

import asyncio
import base64
import gzip
import logging
import time
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

log = logging.getLogger("griglia_m2")
ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "model" / "griglia_m2"
LAPSE = 0.0065
FADE_Z0, FADE_Z1 = 1600.0, 2100.0
LAPSE_TD = 0.0018  # punto di rugiada, °C/m
ANCHOR_R_KM, ANCHOR_DZ, ANCHOR_MAX = 6.0, 300.0, 5.0  # ANCHOR_MAX solo per le misure dell'ora attuale
ANCHOR_EPS = 0.02  # w / (1 − w + eps): a 1 km dalla stazione pesa ~quanto lei, a metà strada fra due si passa dolce
ANCHOR_R_KM_W, ANCHOR_DZ_W = 15.0, 500.0
ANCHOR_MAX_RH, ANCHOR_MAX_LOGW = 30.0, 1.4
ANCHOR_MAX_DIR, ANCHOR_MIN_WS = 90.0, 3.0  # direzione: rotazione entro ~6 km; niente se > 90° o vento < 3 km/h
PASSO_DIR = 2.0  # gradi
OBS_MAX_MIN = 90  # minuti: misure più vecchie non agganciano l'ora attuale
ORE = 48
PASSO = 0.2  # °C, quantizzazione del file della temperatura
VARIABILI = {  # chiave, file, modello, passo, unità
    "t": ("griglia_48h.json", "modello.txt.gz", 0.2, "°C"),
    "rh": ("griglia_umidita_48h.json", "modello_umidita.txt.gz", 1.0, "%"),
    "ws": ("griglia_vento_48h.json", "modello_vento.txt.gz", 1.0, "km/h"),
}
# vento sul mare: correzione tarata sul satellite ASCAT (scripts/griglia_mare.py) con la temperatura del mare
# di Open-Meteo Marine negli stessi 5 punti di sst.py; senza il file, in mare resta ICON-2I
MARE_MODELLO = "modello_vento_mare.txt.gz"
SST_PUNTI = [(42.05, 11.72), (41.75, 12.10), (41.43, 12.55), (41.22, 12.95), (41.15, 13.45)]
SRC = {
    "icon": dict(path="openmeteo/data_run/italia_meteo_arpae_icon_2i", lat0=33.7, dlat=0.02, lon0=3.0,
                 dlon=0.025, step_h=1, ogni_h=3,
                 vars=["temperature_2m", "temperature_850hPa", "temperature_700hPa", "relative_humidity_2m",
                       "wind_speed_10m", "wind_direction_10m", "wind_speed_850hPa"]),
    "ifs": dict(path="openmeteo/data_run/ecmwf_ifs025", lat0=-90.0, dlat=0.25, lon0=-180.0, dlon=0.25,
                step_h=3, ogni_h=6,
                vars=["temperature_2m", "relative_humidity_2m", "cloud_cover", "shortwave_radiation",
                      "wind_u_component_10m", "wind_v_component_10m"]),
}


# ── lettura delle corse ──────────────────────────────────────────────────────

async def _leggi(fs, src: dict, run: datetime, box, sem) -> dict[str, np.ndarray]:
    import omfiles
    i0 = int(np.floor((box[0] - src["lat0"]) / src["dlat"])) - 1
    i1 = int(np.ceil((box[1] - src["lat0"]) / src["dlat"])) + 2
    j0 = int(np.floor((box[2] - src["lon0"]) / src["dlon"])) - 1
    j1 = int(np.ceil((box[3] - src["lon0"]) / src["dlon"])) + 2
    base = f"{src['path']}/{run:%Y/%m/%d/%H%M}Z"

    async def var(v):
        r = await omfiles.OmFileReaderAsync.from_fsspec(fs, f"{base}/{v}.om")
        nt = r.shape[2]

        async def riga(i):
            async with sem:
                return await r.read_array((slice(i, i + 1), slice(j0, j1), slice(0, nt)))
        return np.concatenate(await asyncio.gather(*[riga(i) for i in range(i0, i1)])).astype(np.float32)

    arrs = await asyncio.gather(*[var(v) for v in src["vars"]])
    out = dict(zip(src["vars"], arrs))
    out["_i0"], out["_j0"] = i0, j0
    return out


async def _ultima(fs, src: dict, ora: datetime, box, sem):
    """Corsa più recente completa (tutti i file presenti), cercando indietro fino a 36 h."""
    t = ora.replace(minute=0, second=0, microsecond=0)
    t -= timedelta(hours=t.hour % src["ogni_h"])
    for _ in range(36 // src["ogni_h"] + 1):
        base = f"{src['path']}/{t:%Y/%m/%d/%H%M}Z"
        try:
            ok = all([await fs._exists(f"{base}/{v}.om") for v in src["vars"]])
        except Exception:
            ok = False
        if ok:
            try:
                return t, await _leggi(fs, src, t, box, sem)
            except Exception as exc:  # corsa ancora in scrittura o rete: si prova la precedente
                log.warning(f"{base}: {exc}")
        t -= timedelta(hours=src["ogni_h"])
    raise RuntimeError(f"nessuna corsa completa per {src['path']}")


async def _quota(fs, src: dict, d: dict) -> np.ndarray:
    """Quota del terreno del modello (HSURF, m) sullo stesso riquadro della corsa letta in d."""
    import omfiles
    ny, nx = d[src["vars"][0]].shape[:2]
    r = await omfiles.OmFileReaderAsync.from_fsspec(fs, src["path"].replace("data_run", "data") + "/static/HSURF.om")
    h = np.asarray(await r.read_array((slice(d["_i0"], d["_i0"] + ny), slice(d["_j0"], d["_j0"] + nx))), dtype=np.float32)
    return np.where(h < -100, 0.0, h)


async def _corse(ora: datetime, box):
    import s3fs
    fs = s3fs.S3FileSystem(anon=True, asynchronous=True)
    session = await fs.set_session()
    sem = asyncio.Semaphore(64)
    try:
        (ti, ic), (tf, fc) = await asyncio.gather(_ultima(fs, SRC["icon"], ora, box, sem),
                                                  _ultima(fs, SRC["ifs"], ora, box, sem))
        ic["_hsurf"], fc["_hsurf"] = await asyncio.gather(_quota(fs, SRC["icon"], ic), _quota(fs, SRC["ifs"], fc))
    finally:
        await session.close()
    return ti, ic, tf, fc


# ── calcolo ──────────────────────────────────────────────────────────────────

def _interp(a2d: np.ndarray, src: dict, i0: int, j0: int, lat, lon) -> np.ndarray:
    from scipy.ndimage import map_coordinates
    i = (np.ravel(lat) - src["lat0"]) / src["dlat"] - i0
    j = (np.ravel(lon) - src["lon0"]) / src["dlon"] - j0
    return map_coordinates(a2d, [i, j], order=1, mode="nearest")


def _km(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = (np.sin((lat2 - lat1) * p / 2) ** 2
         + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2)
    return 12742 * np.arcsin(np.sqrt(a))


def _td(t, rh):
    a, b = 17.62, 243.12
    g = np.log(np.clip(rh, 1, 100) / 100) + a * t / (b + t)
    return b * g / (a - g)


def _rh(t, td):
    a, b = 17.62, 243.12
    return np.clip(100 * np.exp(a * td / (b + td) - a * t / (b + t)), 1, 100)


def _sst(t0: datetime, t1: datetime, lat: np.ndarray, lon: np.ndarray) -> dict:
    """Temperatura del mare oraria nei punti (pesi 1/d² dai 5 punti di sst.py), {ora ISO: array}; {} se manca."""
    import requests
    try:
        r = requests.get("https://marine-api.open-meteo.com/v1/marine", timeout=30, params={
            "latitude": ",".join(f"{a:.2f}" for a, _ in SST_PUNTI), "longitude": ",".join(f"{b:.2f}" for _, b in SST_PUNTI),
            "hourly": "sea_surface_temperature", "start_date": f"{t0:%Y-%m-%d}", "end_date": f"{t1:%Y-%m-%d}",
            "timezone": "UTC"})
        r.raise_for_status()
        j = r.json()
    except Exception as exc:
        log.warning(f"temperatura del mare non disponibile: {exc}")
        return {}
    tempi = j[0]["hourly"]["time"]
    sst = np.array([x["hourly"]["sea_surface_temperature"] for x in j], dtype=float).T  # (tempo, 5)
    pl = np.array(SST_PUNTI)
    d2 = (lat[:, None] - pl[None, :, 0]) ** 2 + ((lon[:, None] - pl[None, :, 1]) * np.cos(np.radians(42))) ** 2
    w = 1 / np.maximum(d2, 1e-6)
    w /= w.sum(1, keepdims=True)
    return {f"{t}:00+00:00": w @ v for t, v in zip(tempi, sst) if np.isfinite(v).all()}


def _booster(nome: str):
    import lightgbm as lgb
    p = DIR / nome
    if not p.exists():
        return None
    with gzip.open(p, "rt") as f:
        return lgb.Booster(model_str=f.read())


def _codifica(arr: np.ndarray, passo: float) -> tuple[bytes, bytes]:
    """passi interi: prima ora int16, poi le variazioni da un'ora all'altra in int8."""
    q = np.round(arr / passo).astype(np.int32)
    dq = np.diff(q, axis=0)
    if np.abs(dq).max() > 127:
        raise ValueError(f"variazione oraria fuori scala ({np.abs(dq).max() * passo:.1f})")
    return zlib.compress(q[0].astype("<i2").tobytes(), 9), zlib.compress(dq.astype(np.int8).tobytes(), 9)


def calcola(f48: dict, osservazioni: dict | None = None, ora: datetime | None = None) -> dict[str, dict]:
    """f48: contenuto di forecast_48h.json ({"stations": {id: {valid_for, t, rh, ws, ...}}}).
    osservazioni: {id: {recorded_at, temperature, humidity}} (ultime misure; facoltative).
    Ritorna {nome file: dict} (vuoto se nessuna ora è calcolabile)."""
    import pandas as pd

    tic = time.time()
    S = np.load(DIR / "statico.npz")
    mdl = {k: _booster(v[1]) for k, v in VARIABILI.items()}
    mdl_mare = _booster(MARE_MODELLO)
    if mdl["t"] is None:
        raise FileNotFoundError(DIR / VARIABILI["t"][1])
    g = {k: float(S["griglia"][n]) for n, k in enumerate(["lat_min", "lat_max", "lon_min", "lon_max"])}
    ny, nx = S["z"].shape
    st_id, st_lat, st_lon = S["st_id"], S["st_lat"], S["st_lon"]
    box = (min(g["lat_min"], st_lat.min()) - 0.05, max(g["lat_max"], st_lat.max()) + 0.05,
           min(g["lon_min"], st_lon.min()) - 0.05, max(g["lon_max"], st_lon.max()) + 0.05)

    ora = ora or datetime.now(timezone.utc)
    ti, ic, tf, fc = asyncio.run(_corse(ora, box))
    log.info(f"corse ICON-2I {ti:%d/%m %H} UTC, IFS {tf:%d/%m %H} UTC ({time.time() - tic:.0f} s)")

    # pixel e stazioni
    plat = np.linspace(g["lat_max"], g["lat_min"], ny)
    plon = np.linspace(g["lon_min"], g["lon_max"], nx)
    PLA, PLO = np.meshgrid(plat, plon, indexing="ij")
    ter_names = ["z", "tpi1", "tpi3", "relief3", "slope", "aspect_sin", "aspect_cos", "dist_coast",
                 "urb1", "urb3", "water3"]
    pix = {k: S[k].ravel().astype(np.float64) for k in ter_names}
    sta = {k: S[f"st_{k}"].astype(np.float64) for k in ter_names}
    # ICON-2I (2,2 km) e IFS letti direttamente nel punto (bilineare), come nello storico di addestramento
    # (storico_griglia.py, storico_umvento.py): niente celle intermedie
    punti = {"pix": (PLA.ravel(), PLO.ravel()), "sta": (st_lat, st_lon)}
    quota = {n: {m: _interp(d["_hsurf"], SRC[m], d["_i0"], d["_j0"], *ll) for m, d in (("icon", ic), ("ifs", fc))}
             for n, ll in punti.items()}
    sea = pix["z"] <= 0
    sst = (_sst(ora - timedelta(days=1), ora + timedelta(days=3), PLA.ravel()[sea], PLO.ravel()[sea])
           if mdl_mare is not None else {})
    fade = np.clip((FADE_Z1 - pix["z"]) / (FADE_Z1 - FADE_Z0), 0, 1)
    fz = np.clip((FADE_Z1 - sta["z"]) / (FADE_Z1 - FADE_Z0), 0, 1)

    # pesi dell'aggancio (pixel × stazioni), fissi
    km = _km(PLA.ravel()[:, None], PLO.ravel()[:, None], st_lat[None], st_lon[None])
    dzz = pix["z"][:, None] - sta["z"][None]
    W = (np.exp(-(km / ANCHOR_R_KM) ** 2) * np.exp(-(dzz / ANCHOR_DZ) ** 2)).astype(np.float32)
    Ww = (np.exp(-(km / ANCHOR_R_KM_W) ** 2) * np.exp(-(dzz / ANCHOR_DZ_W) ** 2)).astype(np.float32)
    del km, dzz
    W[sea] = 0
    Ww[sea] = 0
    # pixel di ogni stazione (-1 se fuori dalla mappa): lì conta solo la stazione, peso 1
    r = np.rint((g["lat_max"] - st_lat) / (g["lat_max"] - g["lat_min"]) * (ny - 1)).astype(int)
    c = np.rint((st_lon - g["lon_min"]) / (g["lon_max"] - g["lon_min"]) * (nx - 1)).astype(int)
    st_pix = np.where((r >= 0) & (r < ny) & (c >= 0) & (c < nx), r * nx + c, -1)
    for Wm in (W, Ww):
        for i in np.where(st_pix >= 0)[0]:
            Wm[st_pix[i]] = 0
        for i in np.where(st_pix >= 0)[0]:
            Wm[st_pix[i], i] = 1

    # valori delle stazioni per ora: M2 (forecast_48h) e misure dell'ora attuale
    st48 = {}
    for sid, s48 in (f48 or {}).get("stations", {}).items():
        wd48 = s48.get("wd") or [None] * len(s48["valid_for"])
        st48[int(sid)] = {vf: (s48["t"][n], s48["rh"][n], s48["ws"][n], wd48[n]) for n, vf in enumerate(s48["valid_for"])}
    adesso = ora.replace(minute=0, second=0, microsecond=0)
    obs = {}
    for sid, o in (osservazioni or {}).items():
        try:
            age = (ora - datetime.fromisoformat(str(o["recorded_at"]).replace("Z", "+00:00"))).total_seconds() / 60
        except Exception:
            continue
        if age <= OBS_MAX_MIN:
            obs[int(sid)] = (o.get("temperature"), o.get("humidity"))

    def st_vals(key: str, k_var: int) -> np.ndarray:
        return np.array([(st48.get(int(s), {}).get(key) or (np.nan,) * 4)[k_var] for s in st_id], dtype=float)

    def aggancia(grid, at_st, val, fg_st, lim, Wm):
        """Nel pixel della stazione il valore della stazione, esatto. Intorno lo scarto stazione − griglia
        (preso nel pixel) si attenua con distanza e dislivello (peso w = Wm); fra più stazioni pesa quasi solo
        la più vicina (w / (1 − w)), senza medie che le diluiscano. lim: solo per le misure dell'ora attuale,
        una stazione lontana sia dalla griglia sia da ICON più di lim si considera guasta e non si aggancia;
        le ore di previsione (M2 di stazione) si agganciano sempre."""
        at = np.where(st_pix >= 0, grid[np.maximum(st_pix, 0)], at_st)
        delta = val - at
        ok = np.isfinite(delta)
        if lim is not None:
            ok &= (np.abs(val - at_st) <= lim) | (np.abs(val - fg_st) <= lim)
        if not ok.any():
            return grid, 0
        w = Wm[:, ok]
        v = w / (1.0 - w + ANCHOR_EPS)
        corr = w.max(1) * (v @ delta[ok].astype(np.float32)) / np.maximum(v.sum(1), 1e-12)
        return grid + corr, int(ok.sum())

    nt_icon = ic["temperature_2m"].shape[2]
    h3 = np.arange(fc["temperature_2m"].shape[2]) * SRC["ifs"]["step_h"]
    times, n_agg = [], []
    out = {k: [] for k in VARIABILI}
    out_dir = []
    for k in range(ORE + 1):  # k = 0: ora attuale
        valid = adesso + timedelta(hours=k)
        li = int((valid - ti).total_seconds() // 3600)
        lf = (valid - tf).total_seconds() / 3600
        if li >= nt_icon or lf > h3[-1]:
            break
        if li < 0 or lf < 0:
            continue

        # campi dell'ora sulla griglia nativa (ICON-2I 2,2 km, IFS 0,25° interpolato nel tempo)
        m3 = min(int(lf // 3), len(h3) - 2)
        w3 = (lf - h3[m3]) / 3
        ws_n, wd_n = ic["wind_speed_10m"][:, :, li] * 3.6, np.radians(ic["wind_direction_10m"][:, :, li])
        nat = {  # nome: (sorgente, campo 2D)
            **{n: ("icon", ic[v][:, :, li]) for n, v in (("t_icon", "temperature_2m"), ("t850", "temperature_850hPa"),
                                                        ("t700", "temperature_700hPa"), ("rh_icon", "relative_humidity_2m"))},
            "ws_icon": ("icon", ws_n), "ws850": ("icon", ic["wind_speed_850hPa"][:, :, li] * 3.6),
            # direzione: si interpolano le componenti (un angolo non si media)
            "u": ("icon", ws_n * np.sin(wd_n)), "v": ("icon", ws_n * np.cos(wd_n)),
            **{n: ("ifs", fc[v][:, :, m3] * (1 - w3) + fc[v][:, :, m3 + 1] * w3)
               for n, v in (("t_ifs", "temperature_2m"), ("rh", "relative_humidity_2m"), ("cloud", "cloud_cover"),
                            ("sw", "shortwave_radiation"), ("u_ifs", "wind_u_component_10m"),
                            ("v_ifs", "wind_v_component_10m"))},
        }
        orig = {"icon": ic, "ifs": fc}

        def frame(nome, ter):
            lat, lon = punti[nome]
            v = {n: _interp(a, SRC[m], orig[m]["_i0"], orig[m]["_j0"], lat, lon) for n, (m, a) in nat.items()}
            hi, hf = quota[nome]["icon"], quota[nome]["ifs"]
            # temperatura del modello riportata dalla quota del modello a quella del punto
            v["t_icon"] = v["t_icon"] + LAPSE * (hi - ter["z"])
            v["t_ifs"] = v["t_ifs"] + LAPSE * (hf - ter["z"])
            v["ws"] = np.hypot(v.pop("u_ifs"), v.pop("v_ifs")) * 3.6
            X = pd.DataFrame({**v, **ter})
            X["dz_icon"] = hi - X.z
            X["fg"] = X.t_icon
            X["d_ifs_icon"] = X.t_ifs - X.t_icon
            X["dt_850"] = X.fg - X.t850
            X["hour_sin"], X["hour_cos"] = np.sin(2 * np.pi * valid.hour / 24), np.cos(2 * np.pi * valid.hour / 24)
            doy = valid.timetuple().tm_yday
            X["doy_sin"], X["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
            X["lead"] = max(li, 1)
            t_raw = X.t_icon - LAPSE * X.dz_icon
            X["fg_h"] = _rh(X.t_icon, _td(t_raw, X.rh_icon) + LAPSE_TD * X.dz_icon)
            X["d_rh"] = X.rh - X.rh_icon
            wd = np.arctan2(X.u, X.v)
            X["wd_sin"], X["wd_cos"] = np.sin(wd), np.cos(wd)
            return X
        X, Xs = frame("pix", pix), frame("sta", sta)
        key = valid.strftime("%Y-%m-%dT%H:00:00+00:00")
        key1 = (adesso + timedelta(hours=1)).strftime("%Y-%m-%dT%H:00:00+00:00")
        if k == 0:
            val_t = np.array([(obs.get(int(s)) or (None, None))[0] for s in st_id], dtype=float)
            val_h = np.array([(obs.get(int(s)) or (None, None))[1] for s in st_id], dtype=float)
            val_w = st_vals(key1, 2)
        else:
            val_t, val_h, val_w = st_vals(key, 0), st_vals(key, 1), st_vals(key, 2)

        def predici(m, X_, f_):
            return m.predict(X_[m.feature_name()]) * f_
        t_g = X.fg.to_numpy() + np.where(sea, 0, predici(mdl["t"], X, fade))
        t_s = Xs.fg.to_numpy() + predici(mdl["t"], Xs, fz)
        t_f, nt = aggancia(t_g, t_s, val_t, Xs.fg.to_numpy(), ANCHOR_MAX if k == 0 else None, W)
        out["t"].append(t_f)
        na = [nt]
        if mdl["rh"] is not None:
            h_g = np.clip(X.fg_h.to_numpy() + np.where(sea, 0, predici(mdl["rh"], X, fade)), 1, 100)
            h_s = np.clip(Xs.fg_h.to_numpy() + predici(mdl["rh"], Xs, fz), 1, 100)
            h_f, nh = aggancia(h_g, h_s, val_h, Xs.fg_h.to_numpy(), ANCHOR_MAX_RH if k == 0 else None, W)
            out["rh"].append(np.clip(h_f, 1, 100))
            na.append(nh)
        if mdl["ws"] is not None:
            corr_w = predici(mdl["ws"], X, fade)
            sst_k = sst.get(key)
            if mdl_mare is not None and sst_k is not None:
                # in mare: correzione tarata su ASCAT; stabilità = temperatura 2 m di ICON-2I − mare
                Xm = X[sea].copy()
                Xm["dt_mare"] = (Xm.t_icon - LAPSE * Xm.dz_icon).to_numpy() - sst_k
                corr_w[sea] = mdl_mare.predict(Xm[mdl_mare.feature_name()])
            else:
                corr_w[sea] = 0
            lw_g = np.log1p(X.ws_icon.to_numpy()) + corr_w
            lw_s = np.log1p(Xs.ws_icon.to_numpy()) + predici(mdl["ws"], Xs, fz)
            lw_f, nw = aggancia(lw_g, lw_s, np.log1p(np.clip(val_w, 0, None)), np.log1p(Xs.ws_icon.to_numpy()),
                                ANCHOR_MAX_LOGW if k == 0 else None, Ww)
            out["ws"].append(np.expm1(np.clip(lw_f, 0, None)))
            na.append(nw)
            # direzione di ICON-2I (da dove arriva, °), ruotata vicino alle stazioni verso l'M2 di stazione:
            # agli aeroporti mai visti ICON-2I sbaglia 31°, l'M2 di stazione 36° e le correzioni LightGBM
            # 33° (prova 11/11), quindi lontano dalle stazioni resta ICON-2I
            wd_g = np.degrees(np.arctan2(X.u.to_numpy(), X.v.to_numpy())) % 360
            wd_s = np.degrees(np.arctan2(Xs.u.to_numpy(), Xs.v.to_numpy())) % 360
            wd_st = st_vals(key1 if k == 0 else key, 3)
            ws_st = val_w
            rot = (wd_st - wd_s + 180) % 360 - 180
            ok = np.isfinite(rot) & (np.abs(rot) <= ANCHOR_MAX_DIR) & (np.nan_to_num(ws_st) >= ANCHOR_MIN_WS)
            r = np.where(ok, rot, 0.0).astype(np.float32)
            out_dir.append((wd_g + (W[:, ok] @ r[ok]) / np.maximum(W[:, ok].sum(1), 1.0)) % 360)
        times.append(key)
        n_agg.append(na)

    if not times:
        log.warning("griglia M2: nessuna ora calcolabile")
        return {}
    files = {}
    n_agg = np.array(n_agg)
    for n, (var, (nome, _, passo, unita)) in enumerate(VARIABILI.items()):
        if not out[var]:
            continue
        arr = np.stack(out[var]).reshape(len(times), ny, nx)
        try:
            b0, b1 = _codifica(arr, passo)
        except ValueError as exc:
            log.error(f"{nome} non scritto: {exc}")
            continue
        log.info(f"{nome}: {len(times)} ore, {arr.min():.1f}…{arr.max():.1f} {unita}, stazioni agganciate "
                 f"{n_agg[:, n].min()}–{n_agg[:, n].max()} su {len(st_id)}, {(len(b0) + len(b1)) / 1e6:.2f} MB")
        extra = {}
        if var == "ws" and len(out_dir) == len(times):
            # direzione a passi di 2° (0…179) su un pixel ogni 2 (~2 km, quanto usano particelle e frecce):
            # prima ora int16, poi variazioni int8 prese sul giro più corto
            dirs = np.stack(out_dir).reshape(len(times), ny, nx)[:, ::2, ::2]
            q = np.round(dirs / PASSO_DIR).astype(np.int32) % 180
            dq = (np.diff(q, axis=0) + 90) % 180 - 90
            d0 = zlib.compress(q[0].astype("<i2").tobytes(), 9)
            d1 = zlib.compress(dq.astype(np.int8).tobytes(), 9)
            extra = {"passo_dir": PASSO_DIR, "dir_nx": int(dirs.shape[2]), "dir_ny": int(dirs.shape[1]), "b64_dir_prima": base64.b64encode(d0).decode(),
                     "b64_dir_variazioni": base64.b64encode(d1).decode()}
            log.info(f"  direzione: {(len(d0) + len(d1)) / 1e6:.2f} MB")
        files[nome] = {
            "versione": 1,
            "variabile": var,
            "corsa_icon": ti.strftime("%Y-%m-%dT%H:00:00+00:00"),
            "corsa_ifs": tf.strftime("%Y-%m-%dT%H:00:00+00:00"),
            **g, "nx": nx, "ny": ny,
            "times": times,
            "ora": times[0] if times[0] == adesso.strftime("%Y-%m-%dT%H:00:00+00:00") else None,
            "t_min": round(float(arr.min()), 1), "t_max": round(float(arr.max()), 1),
            "passo": passo,
            "unita": unita,
            "codifica": f"righe da nord, {unita}/passo; prima ora int16 LE, poi variazioni orarie int8; deflate (zlib), base64",
            "b64_prima": base64.b64encode(b0).decode(),
            "b64_variazioni": base64.b64encode(b1).decode(),
            **extra,
        }
    log.info(f"griglia M2: {time.time() - tic:.0f} s")
    return files
