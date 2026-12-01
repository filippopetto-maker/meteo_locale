"""
ombra_m3.py — Prova in ombra di M3 (rete su griglia U-Net v2) per T, RH e vento da +1 a +48 h

Per ogni corsa 00Z/12Z con ICON-2I e IFS 0,25° già su AWS (Open-Meteo, s3://openmeteo/data_run/):
  1. campi della corsa sulla griglia del Lazio a 0,05° (m3.campi_corsa), come nel test del 29/11/2026;
  2. bias recenti delle stazioni rispetto al primo campo ICON (archivio Open-Meteo), dalle osservazioni orarie in
     Supabase (qc_flag < 2) dei 30 giorni prima del giorno di emissione: alla stessa ora UTC (≥ 5 giorni) e sui
     7 giorni (≥ 5 ore), come scripts di addestramento grid_bias.py;
  3. previsione con l'insieme dei 3 semi (model/m3/, release privata modelli-m3), emissione = corsa + 9 h
     (09 e 21 UTC), valid_for = emissione + 1…48 h.
Scrive forecasts_shadow_m3 (una riga per stazione × lead): temperature, humidity, wind_speed (km/h) di M3,
t_icon/h_icon/w_icon il primo campo ICON nel punto, bias_days i giorni con bias alla stessa ora (T).
Nessun effetto sul sito né sulle altre tabelle. Solo le stazioni del progetto su cui M3 è stato addestrato.

Tabella (creata il 30/11/2026):
  forecasts_shadow_m3 (station_id int, issue_at timestamptz, lead_hours smallint, valid_for timestamptz,
    nwp_run_at timestamptz, temperature real, humidity real, wind_speed real, t_icon real, h_icon real, w_icon real,
    bias_days smallint, model_tag text, created_at timestamptz default now(), primary key (station_id, issue_at, lead_hours))
  RLS attiva senza policy (solo la service key).

Utilizzo:
    python3 model/ombra_m3.py --dry-run
    python3 model/ombra_m3.py [--corsa 2026-11-29T00]
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

_ROOT = Path(__file__).resolve().parent.parent
for p in (_ROOT, _ROOT / "model"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import m3  # noqa: E402

log = logging.getLogger("ombra_m3")
AWS = "https://openmeteo.s3.amazonaws.com/data_run"
GIORNI_BIAS = 30
SU_ACTIONS = os.environ.get("GITHUB_ACTIONS") == "true"


def ultima_corsa(adesso: pd.Timestamp) -> pd.Timestamp:
    """La corsa 00/12Z più recente con ICON-2I e IFS entrambi pubblicati."""
    t = adesso.floor("12h")
    for k in range(6):
        c = t - pd.Timedelta(hours=12 * k)
        if all(requests.head(f"{AWS}/{m}/{c:%Y/%m/%d/%H%M}Z/meta.json", timeout=30).status_code == 200
               for m in (m3.ICON["nome"], m3.IFS["nome"])):
            return c
    raise RuntimeError("nessuna corsa ICON-2I + IFS su AWS negli ultimi 3 giorni")


def osservazioni(ids: list[int], t0: pd.Timestamp, t1: pd.Timestamp) -> pd.DataFrame:
    """Osservazioni orarie (media dell'ora, come in addestramento) delle stazioni, [t0, t1)."""
    import db
    righe, passo = [], 1000
    for sid in ids:
        da = 0
        while True:
            r = (db.get_client().table("observations").select("station_id, recorded_at, temperature, humidity, wind_speed")
                 .eq("station_id", sid).lt("qc_flag", 2)
                 .gte("recorded_at", (t0 - pd.Timedelta(minutes=30)).isoformat()).lt("recorded_at", (t1 - pd.Timedelta(minutes=30)).isoformat())
                 .order("recorded_at").range(da, da + passo - 1).execute().data)
            righe += r
            if len(r) < passo:
                break
            da += passo
    o = pd.DataFrame(righe, columns=["station_id", "recorded_at", "temperature", "humidity", "wind_speed"])
    if o.empty:
        return o
    o["ora"] = (pd.to_datetime(o.recorded_at, utc=True, format="ISO8601") + pd.Timedelta(minutes=30)).dt.floor("h")
    return o.groupby(["station_id", "ora"], as_index=False)[["temperature", "humidity", "wind_speed"]].mean()


def bias(M: m3.M3, issue_h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """→ b_ora (24, punti, 3), b_7g (punti, 3), giorni con bias alla stessa ora (punti,) per T."""
    giorno = issue_h // 24
    h0, h1 = (giorno - GIORNI_BIAS) * 24, giorno * 24
    ore, f4 = asyncio.run(m3.primo_campo_archivio(h0, h1))
    fg = M.primo_campo_punti(f4)                                           # (ore, punti, 3)
    st = M.P.tipo.eq("stazione").to_numpy()
    sid = M.P.sid.to_numpy()
    Y = np.full(fg.shape, np.nan, np.float32)
    o = osservazioni([int(s) for s in sid[st]], pd.Timestamp(h0 * 3600, unit="s", tz="UTC"), pd.Timestamp(h1 * 3600, unit="s", tz="UTC"))
    if not o.empty:
        pos = {str(s): k for k, s in enumerate(sid)}
        k = o.station_id.astype(str).map(pos).to_numpy()
        t = (o.ora.dt.tz_convert("UTC").dt.tz_localize(None).values.astype("datetime64[h]").astype(np.int64)) - h0
        Y[t, k] = o[["temperature", "humidity", "wind_speed"]].to_numpy(np.float32)
    r = np.stack([Y[..., 0] - fg[..., 0], Y[..., 1] - fg[..., 1], np.log1p(Y[..., 2]) - fg[..., 2]], -1)
    r = r.reshape(GIORNI_BIAS, 24, -1, 3)
    n_ora = np.isfinite(r).sum(0)
    b_ora = np.where(n_ora >= 5, np.nansum(r, 0) / np.maximum(n_ora, 1), np.nan)
    r7 = r[-7:].reshape(-1, r.shape[2], 3); n7 = np.isfinite(r7).sum(0)
    b_7g = np.where(n7 >= 5, np.nansum(r7, 0) / np.maximum(n7, 1), np.nan)
    b_ora[:, ~st] = np.nan; b_7g[~st] = np.nan                            # Netatmo: senza storia (come la mappa)
    log.info(f"bias: osservazioni orarie {len(o)}, stazioni con bias T {int((n_ora[..., 0] >= 5).any(0)[st].sum())}/{int(st.sum())}, "
             f"ore d'archivio ICON {int(np.isfinite(f4[:, 0, 23, 28]).sum())}/{len(ore)}")
    return b_ora.astype(np.float32), b_7g.astype(np.float32), n_ora[..., 0].min(0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corsa", help="AAAA-MM-GGTHH (00 o 12), vuoto = l'ultima su AWS")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for n in ("aiobotocore", "botocore", "s3fs", "urllib3", "httpx"):
        logging.getLogger(n).setLevel(logging.WARNING)

    init = pd.Timestamp(a.corsa, tz="UTC") if a.corsa else ultima_corsa(pd.Timestamp.now(tz="UTC"))
    init_h = int(init.value // 3_600_000_000_000); issue_h = init_h + m3.LAG
    M = m3.M3()
    log.info(f"M3 {M.tag}, corsa {init:%Y-%m-%d %HZ}, emissione {pd.Timestamp(issue_h * 3600, unit='s'):%Y-%m-%d %H}Z, semi {len(M.nets)}")
    run = asyncio.run(m3.campi_corsa(init))
    if run is None:
        log.error("corsa incompleta su AWS"); sys.exit(1)
    b_ora, b_7g, giorni = bias(M, issue_h)
    out, fg = M.prevedi(run, init_h, b_ora, b_7g)

    st = np.where(M.P.tipo.eq("stazione").to_numpy())[0]
    issue = pd.Timestamp(issue_h * 3600, unit="s", tz="UTC")
    rows = []
    for li, lead in enumerate(m3.LEADS):
        for k in st:
            v = lambda x: None if not np.isfinite(x) else round(float(x), 2)
            rows.append({"station_id": int(M.P.sid.iat[k]), "issue_at": issue.isoformat(), "lead_hours": int(lead),
                         "valid_for": (issue + pd.Timedelta(hours=int(lead))).isoformat(), "nwp_run_at": init.isoformat(),
                         "temperature": v(out[li, k, 0]), "humidity": v(out[li, k, 1]), "wind_speed": v(out[li, k, 2]),
                         "t_icon": v(fg[li, k, 0]), "h_icon": v(fg[li, k, 1]), "w_icon": v(fg[li, k, 2]),
                         "bias_days": int(giorni[k]), "model_tag": M.tag})
    nan = sum(r["temperature"] is None for r in rows)
    log.info(f"righe {len(rows)} ({len(st)} stazioni × {len(m3.LEADS)} lead), T mancanti {nan}")
    if not SU_ACTIONS:                                                    # valori per stazione solo in locale
        d = pd.DataFrame(rows)
        print(d.groupby("station_id")[["temperature", "t_icon", "humidity", "wind_speed", "bias_days"]].mean().round(1).to_string())
    if a.dry_run:
        log.info("prova a vuoto: nessuna scrittura"); return
    import db
    for i in range(0, len(rows), 500):
        db.get_client().table("forecasts_shadow_m3").upsert(rows[i:i + 500], on_conflict="station_id,issue_at,lead_hours").execute()
    log.info(f"scritte {len(rows)} righe in forecasts_shadow_m3")


if __name__ == "__main__":
    main()
