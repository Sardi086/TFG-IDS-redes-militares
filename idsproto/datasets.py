"""C2 (parte 1): carga y armonización de datasets de flujos (formato CICFlowMeter).

Cubre CICIDS2017 y CSE-CIC-IDS2018 en su versión CICFlowMeter. Las dos usan nombres de columna
distintos para las mismas características (p. ej. «Total Fwd Packets» frente a «Tot Fwd Pkts»), así
que se normalizan a un nombre canónico y se trabaja con la intersección.

AVISO: la tabla de alias se ha escrito a partir de la documentación de las cabeceras y NO se ha
contrastado con los ficheros reales. Al cargar datos reales, `harmonize` imprime las columnas que no
han casado; hay que revisarlas y, si procede, ampliar ALIASES.
"""
import glob
import os
import re

import numpy as np
import pandas as pd

DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday"]

TOKEN_MAP = {
    "tot": "total", "totlen": "total length", "pkts": "packets", "pkt": "packet", "byts": "bytes",
    "len": "length", "cnt": "count", "dst": "destination", "src": "source", "seg": "segment",
    "blk": "bulk", "b": "bulk", "forward": "fwd", "backward": "bwd",
}

ALIASES = {
    "packet length min": "min packet length", "packet length max": "max packet length",
    "packet length var": "packet length variance", "packet size avg": "average packet size",
    "fwd segment size avg": "avg fwd segment size", "bwd segment size avg": "avg bwd segment size",
    "init fwd win bytes": "init win bytes fwd", "init bwd win bytes": "init win bytes bwd",
    "fwd act data packets": "act data packet fwd", "fwd segment size min": "min segment size fwd",
    "fwd bytes bulk avg": "fwd avg bytes bulk", "fwd packets bulk avg": "fwd avg packets bulk",
    "fwd bulk rate avg": "fwd avg bulk rate", "bwd bytes bulk avg": "bwd avg bytes bulk",
    "bwd packets bulk avg": "bwd avg packets bulk", "bwd bulk rate avg": "bwd avg bulk rate",
}

META = {"src_ip", "dst_ip", "host_a", "host_b", "ts", "day", "label", "family", "is_attack", "dataset"}
ALWAYS_DROP = {"flow id", "source port", "unnamed 0", "timestamp", "source ip", "destination ip",
               "src ip", "dst ip", "label"}


def canon(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", " ", str(name).strip().lower()).strip()
    toks = []
    for t in s.split():
        if t == "of":
            continue
        toks.extend(TOKEN_MAP.get(t, t).split())
    c = " ".join(toks)
    return ALIASES.get(c, c)


def family_of(label) -> str:
    """Agrupa las etiquetas de CICIDS2017 y CSE-CIC-IDS2018 en familias comparables."""
    l = str(label).strip().lower()
    if l in ("benign", "normal"):
        return "Benign"
    rules = [("heartbleed", "Heartbleed"), ("ddos", "DDoS"), ("dos", "DoS"), ("portscan", "PortScan"),
             ("port scan", "PortScan"), ("web", "WebAttack"), ("sql", "WebAttack"), ("xss", "WebAttack"),
             ("infil", "Infiltration"), ("bot", "Bot"), ("patator", "BruteForce"),
             ("brute", "BruteForce"), ("ftp", "BruteForce"), ("ssh", "BruteForce")]
    for key, fam in rules:
        if key in l:
            return fam
    return "Other"


def infer_day(path: str) -> str:
    name = os.path.basename(path).lower()
    for d in DAYS:
        if d in name:
            return d
    return os.path.splitext(name)[0]


def _parse_ts(series: pd.Series, fix_pm: bool) -> pd.Series:
    t = pd.to_datetime(series, errors="coerce", format="mixed", dayfirst=True)
    if fix_pm:
        # CICIDS2017: la captura va de ~9:00 a ~17:00 y las horas se guardan sin AM/PM,
        # así que las horas 1-7 son realmente de la tarde.
        t = t.where(t.dt.hour >= 8, t + pd.Timedelta(hours=12))
    return (t - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)


def load_cic_csvs(paths, sample_frac=1.0, seed=42, drop_dst_port=False, fix_pm=True, dataset=None):
    """Lee uno o varios CSV de CICFlowMeter y devuelve un DataFrame con metadatos normalizados:
    src_ip, dst_ip, ts (segundos), day, label, family, is_attack, dataset + características numéricas."""
    frames = []
    for p in paths:
        df = pd.read_csv(p, encoding="latin-1", low_memory=False)
        df.columns = [canon(c) for c in df.columns]
        df = df.loc[:, ~df.columns.duplicated()]
        df = df.drop(columns=[c for c in df.columns if c.endswith(" 1") and c[:-2] in df.columns])
        if "label" not in df.columns:
            raise ValueError(f"{p}: no hay columna Label")
        df = df[df["label"].astype(str).str.strip().str.lower() != "label"]  # cabeceras repetidas (2018)
        n0 = len(df)
        df = df[df["label"].notna()]
        df = df[~df["label"].astype(str).str.strip().str.lower().isin(["", "nan", "none"])]  # filas sin etiqueta
        if len(df) < n0:
            print(f"[load] {os.path.basename(p)}: descartadas {n0 - len(df):,} filas sin etiqueta")
        if sample_frac < 1.0:
            df = df.sample(frac=sample_frac, random_state=seed)
        out = pd.DataFrame(index=df.index)
        out["src_ip"] = df["source ip"] if "source ip" in df.columns else np.nan
        out["dst_ip"] = df["destination ip"] if "destination ip" in df.columns else np.nan
        out["ts"] = _parse_ts(df["timestamp"], fix_pm) if "timestamp" in df.columns else np.nan
        a_, b_ = out["src_ip"].astype(str), out["dst_ip"].astype(str)
        # Par de hosts sin dirección: CICFlowMeter no mantiene siempre el sentido cliente->servidor
        out["host_a"] = np.where(a_ <= b_, a_, b_)
        out["host_b"] = np.where(a_ <= b_, b_, a_)
        out["day"] = infer_day(p)
        out["label"] = df["label"].astype(str).str.strip()
        out["family"] = out["label"].map(family_of)
        otros = sorted(set(out.loc[out["family"] == "Other", "label"]))
        if otros:
            print(f"[load] AVISO {os.path.basename(p)}: etiquetas sin familia conocida (se tratan como ataque): {otros}")
        out["is_attack"] = (out["family"] != "Benign").astype(int)
        out["dataset"] = dataset or os.path.basename(os.path.dirname(os.path.abspath(p)))
        drop = set(ALWAYS_DROP) | ({"destination port"} if drop_dst_port else set())
        feats = df.drop(columns=[c for c in df.columns if c in drop])
        feats = feats.apply(pd.to_numeric, errors="coerce")
        feats = feats.loc[:, feats.notna().any()]
        frames.append(pd.concat([out, feats], axis=1))
    df = pd.concat(frames, ignore_index=True)
    return df


def load_dir(directory, **kw):
    paths = sorted(glob.glob(os.path.join(directory, "*.csv")))
    if not paths:
        raise SystemExit(f"No hay ficheros .csv en {directory}")
    return load_cic_csvs(paths, **kw)


def feature_columns(df: pd.DataFrame):
    return [c for c in df.columns if c not in META]


def harmonize(a: pd.DataFrame, b: pd.DataFrame, verbose=True):
    """Devuelve las características comunes a ambos datasets e informa de las que no casan."""
    fa, fb = feature_columns(a), feature_columns(b)
    common = [c for c in fa if c in set(fb)]
    if verbose:
        print(f"[harmonize] {len(common)} características comunes (A: {len(fa)}, B: {len(fb)})")
        print("[harmonize] solo en A:", sorted(set(fa) - set(fb)))
        print("[harmonize] solo en B:", sorted(set(fb) - set(fa)))
    return common
