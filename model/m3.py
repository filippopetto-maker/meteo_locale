"""
m3.py — Rete su griglia M3 (U-Net v2 sul Lazio a 0,05° + testa per punto): definizione, ingressi e previsione

Stessa architettura e stessi ingressi dell'addestramento (notebook Kaggle meteo-griglia-unet2, test del 29/11/2026):
  - 18 campi orari ICON-2I + IFS 0,25° sulla griglia 46 × 56 (T2m, RH2m, u/v 10 m, raffica, T/u/v 850 hPa, MSLP;
    niente radiazione, nubi né pioggia), più T/RH/u/v a ±3 h, statici della cella e mappe lat/lon;
  - condizionamento FiLM su ora del giorno e giorno dell'anno;
  - testa per punto: contesto della U-Net nel punto, terreno fine del punto, primo campo ICON (T con −6,5 °C/km)
    e bias recenti del punto rispetto al primo campo (30 giorni alla stessa ora UTC, 7 giorni su tutte le ore);
  - uscita: residuo rispetto al primo campo, scalato (T 2 °C, RH 11 %, log1p del vento 0,7).
Insieme di 3 semi (media). Il pacchetto (model/m3/) si prepara con tools/pack_m3.py.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger("m3")
DIR = Path(__file__).resolve().parent / "m3"

# ── griglia e sorgenti Open-Meteo ───────────────────────────────────────────
LAT0, LON0, D, NY, NX = 40.7, 11.3, 0.05, 46, 56
ICON = dict(lat0=33.7, dlat=0.02, lon0=3.0, dlon=0.025, nome="italia_meteo_arpae_icon_2i")
IFS = dict(lat0=-90.0, dlat=0.25, lon0=-180.0, dlon=0.25, nome="ecmwf_ifs025")
ICON_V = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "wind_direction_10m", "wind_gusts_10m",
          "temperature_850hPa", "wind_speed_850hPa", "wind_direction_850hPa", "pressure_msl"]
IFS_V = ["temperature_2m", "relative_humidity_2m", "wind_u_component_10m", "wind_v_component_10m", "wind_gusts_10m",
         "temperature_850hPa", "wind_u_component_850hPa", "wind_v_component_850hPa", "pressure_msl"]
PASSI = 73                      # 0…72 h dalla corsa
LAG = 9                         # emissione = corsa + 9 h (come in addestramento)
LEADS = np.arange(1, 49)
Y_SD = (2.0, 11.0, 0.7)
EXTRA = [0, 1, 2, 3]            # icon t2m, rh2m, u10, v10 nei 18 canali


def icon_box():
    i0 = int(np.floor((LAT0 - ICON["lat0"]) / ICON["dlat"])) - 1
    i1 = int(np.ceil((LAT0 + NY * D - ICON["lat0"]) / ICON["dlat"])) + 1
    j0 = int(np.floor((LON0 - ICON["lon0"]) / ICON["dlon"])) - 1
    j1 = int(np.ceil((LON0 + NX * D - ICON["lon0"]) / ICON["dlon"])) + 1
    lat = ICON["lat0"] + ICON["dlat"] * np.arange(i0, i1)
    lon = ICON["lon0"] + ICON["dlon"] * np.arange(j0, j1)
    ci = np.floor((lat - LAT0) / D).astype(int); cj = np.floor((lon - LON0) / D).astype(int)
    CI, CJ = np.meshgrid(ci, cj, indexing="ij")
    ok = (CI >= 0) & (CI < NY) & (CJ >= 0) & (CJ < NX)
    return (i0, i1, j0, j1), np.where(ok, CI * NX + CJ, -1).ravel()


def icon_regrid(a, cell):
    """a: (ny_box, nx_box, ore) → (ore, NY, NX), media dei pixel 2,2 km nella cella."""
    a = a.reshape(-1, a.shape[-1]); m = cell >= 0
    s = np.zeros((NY * NX, a.shape[-1])); n = np.zeros((NY * NX, a.shape[-1]))
    np.add.at(s, cell[m], np.nan_to_num(a[m])); np.add.at(n, cell[m], np.isfinite(a[m]))
    return np.where(n > 0, s / np.maximum(n, 1), np.nan).T.reshape(-1, NY, NX)


def ifs_box():
    lat = LAT0 + D * (np.arange(NY) + 0.5); lon = LON0 + D * (np.arange(NX) + 0.5)
    fi = (lat - IFS["lat0"]) / IFS["dlat"]; fj = (lon - IFS["lon0"]) / IFS["dlon"]
    i0, j0 = int(np.floor(fi.min())), int(np.floor(fj.min()))
    i1, j1 = int(np.floor(fi.max())) + 2, int(np.floor(fj.max())) + 2
    return (i0, i1, j0, j1), fi - i0, fj - j0


def ifs_regrid(a, fi, fj):
    """a: (ny_box, nx_box, ore) → (ore, NY, NX), bilineare al centro della cella."""
    I, J = np.floor(fi).astype(int), np.floor(fj).astype(int); wi, wj = (fi - I)[:, None, None], (fj - J)[None, :, None]
    A = lambda di, dj: a[(I + di)[:, None], (J + dj)[None, :]]
    r = A(0, 0) * (1 - wi) * (1 - wj) + A(0, 1) * (1 - wi) * wj + A(1, 0) * wi * (1 - wj) + A(1, 1) * wi * wj
    return np.moveaxis(r, -1, 0)


def uv(speed, direction):
    rad = np.deg2rad(direction)
    return -speed * np.sin(rad), -speed * np.cos(rad)


async def read_om(fs, path, box):
    """Ritaglio (lat, lon, tempo) di un file .om su S3; None se il file non c'è."""
    import omfiles
    i0, i1, j0, j1 = box
    for k in range(6):
        try:
            r = await omfiles.OmFileReaderAsync.from_fsspec(fs, path)
            return np.asarray(await r.read_array((slice(i0, i1), slice(j0, j1), slice(None))), np.float32)
        except Exception as e:  # noqa: BLE001
            if "NoSuchKey" in repr(e) or "FileNotFound" in repr(e):
                return None
            if k == 5:
                raise
            log.warning(f"{path}: {e!r}, riprovo")
            await asyncio.sleep(15 * (k + 1))


async def campi_corsa(init: pd.Timestamp) -> np.ndarray | None:
    """Corsa ICON-2I + IFS → (73, 18, NY, NX) float32 sulla griglia, canali come in addestramento. None se manca."""
    import s3fs
    fs = s3fs.S3FileSystem(anon=True, asynchronous=True); session = await fs.set_session()
    try:
        ib, cell = icon_box(); fb, fi, fj = ifs_box()
        p = f"{init:%Y/%m/%d/%H%M}Z"
        ic, fx = await asyncio.gather(
            asyncio.gather(*[read_om(fs, f"openmeteo/data_run/{ICON['nome']}/{p}/{v}.om", ib) for v in ICON_V]),
            asyncio.gather(*[read_om(fs, f"openmeteo/data_run/{IFS['nome']}/{p}/{v}.om", fb) for v in IFS_V]))
    finally:
        await session.close()
    if any(a is None for a in ic + fx):
        log.warning(f"corsa {init:%Y-%m-%d %HZ}: mancano {[v for v, a in zip(ICON_V + IFS_V, ic + fx) if a is None]}")
        return None
    if min(a.shape[-1] for a in ic) < PASSI or min(a.shape[-1] for a in fx) < (PASSI - 1) // 3 + 1:
        log.warning(f"corsa {init:%Y-%m-%d %HZ}: passi insufficienti"); return None
    r = dict(zip(ICON_V, ic))
    u10, v10 = uv(r["wind_speed_10m"], r["wind_direction_10m"]); u8, v8 = uv(r["wind_speed_850hPa"], r["wind_direction_850hPa"])
    f = [r["temperature_2m"], r["relative_humidity_2m"], u10, v10, r["wind_gusts_10m"], r["temperature_850hPa"], u8, v8, r["pressure_msl"]]
    xi = np.stack([icon_regrid(a[..., :PASSI], cell) for a in f])
    n3 = (PASSI - 1) // 3 + 1                                           # IFS a 3 h → 1 h
    xf = np.stack([ifs_regrid(a[..., :n3], fi, fj) for a in fx])        # (9, 25, NY, NX)
    w = np.arange(PASSI) / 3.0; k0 = np.minimum(np.floor(w).astype(int), n3 - 2); a1 = (w - k0)[None, :, None, None]
    xf = xf[:, k0] * (1 - a1) + xf[:, k0 + 1] * a1
    return np.concatenate([xi, xf], 0).transpose(1, 0, 2, 3).astype(np.float32)


async def primo_campo_archivio(t0: int, t1: int) -> tuple[np.ndarray, np.ndarray]:
    """T2m, RH2m, u10, v10 ICON-2I dall'archivio Open-Meteo, ore [t0, t1) (ore dall'epoca) → (ore, 4, NY, NX)."""
    import s3fs
    fs = s3fs.S3FileSystem(anon=True, asynchronous=True); session = await fs.set_session()
    ib, cell = icon_box(); ch = 96
    vs = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "wind_direction_10m"]
    pezzi = list(range(t0 // ch, (t1 - 1) // ch + 1))
    try:
        arr = await asyncio.gather(*[asyncio.gather(*[read_om(fs, f"openmeteo/data/{ICON['nome']}/{v}/chunk_{c}.om", ib) for v in vs])
                                     for c in pezzi])
    finally:
        await session.close()
    ore = np.arange(t0, t1); out = np.full((len(ore), 4, NY, NX), np.nan, np.float32)
    for c, a in zip(pezzi, arr):
        if any(x is None for x in a):
            continue
        u, v = uv(a[2], a[3])
        x = np.stack([icon_regrid(z, cell) for z in (a[0], a[1], u, v)], 1)   # (96, 4, NY, NX)
        tt = c * ch + np.arange(x.shape[0]); k = (tt >= t0) & (tt < t1)
        out[tt[k] - t0] = x[k]
    return ore, out


# ── rete ─────────────────────────────────────────────────────────────────────
class FiLM(nn.Module):
    def __init__(self, c): super().__init__(); self.l = nn.Linear(4, 2 * c)
    def forward(self, x, z):
        a, b = self.l(z).chunk(2, 1); return x * (1 + a[:, :, None, None]) + b[:, :, None, None]


class Block(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(i, o, 3, padding=1), nn.Conv2d(o, o, 3, padding=1)
        self.n1, self.n2 = nn.GroupNorm(8, o), nn.GroupNorm(8, o); self.f = FiLM(o)
    def forward(self, x, z):
        x = F.gelu(self.n1(self.c1(x))); x = self.f(x, z); return F.gelu(self.n2(self.c2(x)))


class Net(nn.Module):
    def __init__(self, cin, n_pt, w=(48, 96, 192, 256), lat_c=32):
        super().__init__()
        self.e = nn.ModuleList([Block(cin, w[0]), Block(w[0], w[1]), Block(w[1], w[2]), Block(w[2], w[3])])
        self.u = nn.ModuleList([Block(w[3] + w[2], w[2]), Block(w[2] + w[1], w[1]), Block(w[1] + w[0], w[0])])
        self.out = nn.Conv2d(w[0], lat_c, 1)
        self.head = nn.Sequential(nn.Linear(lat_c + n_pt, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 3))

    def forward(self, x, z, pf, grid, ter):
        s = []
        for k, b in enumerate(self.e):
            x = b(x, z); s.append(x)
            if k < 3:
                x = F.avg_pool2d(x, 2)
        for k, b in enumerate(self.u):
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = b(torch.cat([x, s[2 - k]], 1), z)
        lat_map = self.out(x)[:, :, :NY, :NX]
        ctx = F.grid_sample(lat_map, grid.expand(x.shape[0], -1, -1, -1), align_corners=True)[:, :, 0].transpose(1, 2)
        return self.head(torch.cat([ctx, ter[None].expand(ctx.shape[0], -1, -1), pf], 2))


class M3:
    """Pacchetto model/m3/: 3 semi, normalizzazione e punti."""

    def __init__(self, cartella: Path = DIR):
        z = np.load(cartella / "m3.npz")
        self.meta = json.load(open(cartella / "meta.json")); self.tag = self.meta["tag"]
        self.P = pd.read_parquet(cartella / "punti.parquet")
        t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
        self.mu, self.sd = t(z["mu"])[None, :, None, None], t(z["sd"])[None, :, None, None]
        self.S, self.LL, self.PT, self.ZI = t(z["S"]), t(z["LL"]), t(z["PT"]), t(z["ZI"])[None, None]
        lat = LAT0 + D * (np.arange(NY) + 0.5); lon = LON0 + D * (np.arange(NX) + 0.5)
        gy = (self.P.lat.to_numpy() - lat[0]) / (lat[-1] - lat[0]) * 2 - 1
        gx = (self.P.lon.to_numpy() - lon[0]) / (lon[-1] - lon[0]) * 2 - 1
        self.GRID = t(np.stack([gx, gy], -1))[None, None]
        self.ZP = t(self.P.z.to_numpy())
        self.pady, self.padx = (8 - NY % 8) % 8, (8 - NX % 8) % 8
        cin = 18 + 8 + self.S.shape[0] + 2
        self.nets = []
        for f in sorted(cartella.glob("unet_s*.pt")):
            n = Net(cin, self.PT.shape[1] + 16); n.load_state_dict(torch.load(f, map_location="cpu")); n.eval()
            self.nets.append(n)
        if not self.nets:
            raise FileNotFoundError(f"nessun peso unet_s*.pt in {cartella}")

    # posizioni dei punti sulla griglia (per i bias, come grid_bias.py)
    def campiona(self, a: np.ndarray) -> np.ndarray:
        """a (..., NY, NX) → (..., punti), bilineare con bordi ripetuti."""
        from scipy.ndimage import map_coordinates
        pi = (self.P.lat.to_numpy() - LAT0) / D - 0.5; pj = (self.P.lon.to_numpy() - LON0) / D - 0.5
        flat = a.reshape(-1, NY, NX)
        out = np.stack([map_coordinates(np.nan_to_num(x), [pi, pj], order=1, mode="nearest") for x in flat])
        return out.reshape(a.shape[:-2] + (len(self.P),))

    def primo_campo_punti(self, f4: np.ndarray) -> np.ndarray:
        """f4 (ore, 4, NY, NX) T, RH, u, v → (ore, punti, 3): T con −6,5 °C/km, RH, log1p(vento km/h)."""
        s = self.campiona(f4); zi = self.campiona(self.ZI[0, 0].numpy())
        t = s[:, 0] - 0.0065 * (self.P.z.to_numpy() - zi)
        return np.stack([t, s[:, 1], np.log1p(np.hypot(s[:, 2], s[:, 3]) * 3.6)], -1).astype(np.float32)

    def _build(self, raw, rawm, rawp):
        B = raw.shape[0]
        x = (raw - self.mu) / self.sd
        xm = (rawm - self.mu[:, EXTRA]) / self.sd[:, EXTRA]; xp = (rawp - self.mu[:, EXTRA]) / self.sd[:, EXTRA]
        x = torch.nan_to_num(torch.cat([x, xm, xp, self.S.expand(B, -1, -1, -1), self.LL.expand(B, -1, -1, -1)], 1))
        return F.pad(x, (0, self.padx, 0, self.pady), mode="replicate")

    def _first_guess(self, raw):
        g = self.GRID.expand(raw.shape[0], -1, -1, -1)
        sm = lambda a: F.grid_sample(a, g, align_corners=True)[:, :, 0]
        f = sm(raw[:, EXTRA]); zi = sm(self.ZI.expand(raw.shape[0], -1, -1, -1))[:, 0]
        return f[:, 0] - 0.0065 * (self.ZP[None] - zi), f[:, 1], torch.hypot(f[:, 2], f[:, 3]) * 3.6

    @staticmethod
    def _zfeat(hours):
        t = pd.to_datetime(np.asarray(hours) * 3600, unit="s", utc=True)
        return torch.tensor(np.stack([np.sin(2 * np.pi * t.hour / 24), np.cos(2 * np.pi * t.hour / 24),
                                      np.sin(2 * np.pi * t.dayofyear / 365.25), np.cos(2 * np.pi * t.dayofyear / 365.25)], 1),
                            dtype=torch.float32)

    @torch.no_grad()
    def prevedi(self, run: np.ndarray, init_h: int, b_ora: np.ndarray, b_7g: np.ndarray):
        """run (73, 18, NY, NX); init_h ore dall'epoca; b_ora (24, punti, 3) e b_7g (punti, 3) con NaN dove manca.
        → (48, punti, 3) T, RH, vento km/h e (48, punti, 3) primo campo ICON."""
        R = torch.tensor(run, dtype=torch.float32)
        off = LAG + LEADS; valid = init_h + LAG + LEADS
        raw = R[off]
        x = self._build(raw, R[off - 3][:, EXTRA], R[off + 3][:, EXTRA])
        t, rh, ws = self._first_guess(raw)
        fg = torch.stack([(t - 15) / 8, (rh - 70) / 20, torch.log1p(ws) - 2, torch.ones_like(t)], -1)
        ysd = torch.tensor(Y_SD)
        b = torch.cat([torch.tensor(b_ora[valid % 24], dtype=torch.float32),
                       torch.tensor(b_7g, dtype=torch.float32)[None].expand(len(LEADS), -1, -1)], -1) / ysd.repeat(2)
        miss = torch.isnan(b)
        pf = torch.nan_to_num(torch.cat([fg, torch.where(miss, torch.zeros_like(b), b), miss.float()], -1))
        z = self._zfeat(valid)
        outs = []
        for n in self.nets:                      # media dei semi in unità fisiche, come in addestramento
            p = n(x, z, pf, self.GRID, self.PT) * ysd
            outs.append(torch.stack([t + p[..., 0], (rh + p[..., 1]).clamp(0, 100),
                                     torch.expm1(torch.log1p(ws) + p[..., 2]).clamp(min=0)], -1))
        return torch.stack(outs).mean(0).numpy(), torch.stack([t, rh, ws], -1).numpy()
