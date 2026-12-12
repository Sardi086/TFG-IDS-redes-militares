"""Datos SINTÉTICOS solo para comprobar que el código funciona de principio a fin.

Los resultados obtenidos con ellos no tienen ningún valor científico y no deben aparecer en la memoria.
Imitan la estructura de los CSV de CICFlowMeter (CICIDS2017 por día y CSE-CIC-IDS2018).
"""
import os
import zlib

import numpy as np
import pandas as pd

FEATS_2017 = ["Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
              "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Fwd Packet Length Max",
              "Fwd Packet Length Mean", "Bwd Packet Length Max", "Bwd Packet Length Mean", "Flow Bytes/s",
              "Flow Packets/s", "Flow IAT Mean", "Flow IAT Max", "Fwd IAT Total", "Min Packet Length",
              "Max Packet Length", "Packet Length Mean", "SYN Flag Count", "ACK Flag Count", "Average Packet Size",
              "Init_Win_bytes_forward", "Init_Win_bytes_backward", "Avg Fwd Segment Size"]

NAMES_2018 = {"Destination Port": "Dst Port", "Total Fwd Packets": "Tot Fwd Pkts", "Total Backward Packets": "Tot Bwd Pkts",
              "Total Length of Fwd Packets": "TotLen Fwd Pkts", "Total Length of Bwd Packets": "TotLen Bwd Pkts",
              "Fwd Packet Length Max": "Fwd Pkt Len Max", "Fwd Packet Length Mean": "Fwd Pkt Len Mean",
              "Bwd Packet Length Max": "Bwd Pkt Len Max", "Bwd Packet Length Mean": "Bwd Pkt Len Mean",
              "Flow Bytes/s": "Flow Byts/s", "Flow Packets/s": "Flow Pkts/s", "Fwd IAT Total": "Fwd IAT Tot",
              "Min Packet Length": "Pkt Len Min", "Max Packet Length": "Pkt Len Max", "Packet Length Mean": "Pkt Len Mean",
              "SYN Flag Count": "SYN Flag Cnt", "ACK Flag Count": "ACK Flag Cnt", "Average Packet Size": "Pkt Size Avg",
              "Init_Win_bytes_forward": "Init Fwd Win Byts", "Init_Win_bytes_backward": "Init Bwd Win Byts",
              "Avg Fwd Segment Size": "Fwd Seg Size Avg"}

SCHEDULE_2017 = {
    "monday": {},
    "tuesday": {"FTP-Patator": 500, "SSH-Patator": 400},
    "wednesday": {"DoS Hulk": 700, "DoS slowloris": 300, "Heartbleed": 8},
    "thursday": {"Web Attack \x96 Brute Force": 250, "Web Attack \x96 XSS": 120, "Infiltration": 25},
    "friday": {"PortScan": 600, "DDoS": 700, "Bot": 200},
}
DAY_DATE = {"monday": (7, 3), "tuesday": (7, 4), "wednesday": (7, 5), "thursday": (7, 6), "friday": (7, 7)}


def _base_params(seed=7):
    rng = np.random.default_rng(seed)
    return rng.uniform(1.0, 6.0, len(FEATS_2017)), rng.uniform(0.5, 1.0, len(FEATS_2017))


def _shift_for(label, scale):
    rs = np.random.default_rng(zlib.crc32(label.encode()))
    idx = rs.choice(len(FEATS_2017), 7, replace=False)
    sh = np.zeros(len(FEATS_2017)); sh[idx] = rs.choice([-1, 1], 7) * rs.uniform(1.5, 3.0, 7) * scale
    return sh


def _flows(rng, n, mu, sd, shift):
    return np.exp(rng.normal(mu + shift, sd, (n, len(mu))))


def make_2017_dir(directory, n_benign=6000, seed=0):
    os.makedirs(directory, exist_ok=True)
    rng = np.random.default_rng(seed)
    mu, sd = _base_params()
    servers = [f"192.168.10.{i}" for i in (3, 5, 9, 12, 14, 15, 16, 17)]
    hosts = [f"192.168.10.{i}" for i in range(20, 80)]
    for day, spec in SCHEDULE_2017.items():
        m, d = DAY_DATE[day]
        rows = [(_flows(rng, n_benign, mu, sd, 0), ["BENIGN"] * n_benign,
                 rng.choice(hosts, n_benign), rng.choice(servers, n_benign), rng.uniform(9 * 3600, 17 * 3600, n_benign))]
        for k, (label, n) in enumerate(spec.items()):
            attacker = f"172.16.0.{k + 1}"
            starts = rng.uniform(9.5 * 3600, 16 * 3600, 3)
            t = np.concatenate([rng.uniform(s, s + 600, n // 3 + 1) for s in starts])[:n]
            rows.append((_flows(rng, len(t), mu, sd, _shift_for(label, 1.0)), [label] * len(t),
                         np.array([attacker] * len(t)), np.array(["192.168.10.50"] * len(t)), t))
        X = np.vstack([r[0] for r in rows]); lab = sum([r[1] for r in rows], [])
        src = np.concatenate([r[2] for r in rows]); dst = np.concatenate([r[3] for r in rows]); ts = np.concatenate([r[4] for r in rows])
        order = np.argsort(ts)
        df = pd.DataFrame(X[order], columns=[" " + c for c in FEATS_2017])
        hh = (ts[order] // 3600).astype(int); mm = ((ts[order] % 3600) // 60).astype(int)
        h12 = np.where(hh > 12, hh - 12, hh)  # sin AM/PM, como en CICIDS2017
        df.insert(0, "Flow ID", [f"{s}-{t}" for s, t in zip(src[order], dst[order])])
        df.insert(1, " Source IP", src[order]); df.insert(2, " Source Port", 40000)
        df.insert(3, " Destination IP", dst[order]); df.insert(5, " Protocol", 6)
        df.insert(6, " Timestamp", [f"{m}/{d}/2017 {a}:{b:02d}" for a, b in zip(h12, mm)])
        df[" Label"] = np.array(lab)[order]
        df = pd.concat([df, pd.DataFrame({" Label": [None] * 20})], ignore_index=True)  # filas sin etiqueta, como en los CSV reales
        name = f"{day.capitalize()}-WorkingHours.pcap_ISCX.csv"
        df.to_csv(os.path.join(directory, name), index=False, encoding="latin-1")
    return directory


def make_2018_dir(directory, n_benign=8000, seed=1):
    """Estilo CSE-CIC-IDS2018: otros nombres de columna, sin IP, etiquetas distintas, cabecera repetida y deriva."""
    os.makedirs(directory, exist_ok=True)
    rng = np.random.default_rng(seed)
    mu, sd = _base_params()
    mu2 = mu + rng.normal(0, 0.15, len(mu))
    labels = {"Bot": 400, "DoS attacks-Hulk": 700, "DDOS attack-HOIC": 700, "FTP-BruteForce": 300, "SSH-Bruteforce": 300,
              "Infilteration": 60, "Brute Force -Web": 100, "Brute Force -XSS": 60, "SQL Injection": 20}
    for day, tag in (("02-14-2018", 0), ("02-15-2018", 1)):
        X = [_flows(rng, n_benign, mu2, sd, 0)]; lab = ["Benign"] * n_benign
        for label, n in labels.items():
            n = n // 2 + tag
            X.append(_flows(rng, n, mu2, sd, _shift_for(label, 1.0))); lab += [label] * n
        df = pd.DataFrame(np.vstack(X), columns=[NAMES_2018.get(c, c) for c in FEATS_2017])
        df.insert(1, "Protocol", 6)
        df.insert(2, "Timestamp", "14/02/2018 08:31:01")
        df["Label"] = lab
        df = df.sample(frac=1, random_state=3).reset_index(drop=True)
        rep = pd.DataFrame([list(df.columns)], columns=df.columns)  # fila de cabecera repetida
        pd.concat([df.iloc[:100], rep, df.iloc[100:]]).to_csv(os.path.join(directory, f"{day}.csv"), index=False)
    return directory
