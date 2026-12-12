"""Prueba de humo: ejecuta todo el flujo sobre datos sintéticos y comprueba invariantes básicos.

  python tests/run_smoke.py

Que pase significa que el código funciona, NO que el detector sea bueno: los datos son inventados.
"""
import os
import shutil
import struct
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

import synthetic as syn
from idsproto.c2_flows import extract_flows
from idsproto.datasets import canon, family_of, harmonize, load_dir

tmp = tempfile.mkdtemp(prefix="idsproto_")
ok = lambda m: print("  OK ", m)


def t_canon():
    pairs = [("Tot Fwd Pkts", "Total Fwd Packets"), ("TotLen Fwd Pkts", "Total Length of Fwd Packets"),
             ("Pkt Len Min", "Min Packet Length"), ("Pkt Size Avg", "Average Packet Size"),
             ("Init Fwd Win Byts", "Init_Win_bytes_forward"), ("Flow Byts/s", "Flow Bytes/s"),
             ("Dst Port", " Destination Port"), ("Fwd Seg Size Avg", "Avg Fwd Segment Size")]
    for a, b in pairs:
        assert canon(a) == canon(b), (a, b, canon(a), canon(b))
    for lab, fam in [("BENIGN", "Benign"), ("Web Attack \x96 Brute Force", "WebAttack"), ("FTP-Patator", "BruteForce"),
                     ("DDOS attack-HOIC", "DDoS"), ("DoS attacks-Hulk", "DoS"), ("Infilteration", "Infiltration"),
                     ("Brute Force -XSS", "WebAttack"), ("SSH-Bruteforce", "BruteForce"), ("Bot", "Bot")]:
        assert family_of(lab) == fam, (lab, family_of(lab))
    ok("alias de columnas y familias de etiquetas")


def t_load():
    d17 = syn.make_2017_dir(os.path.join(tmp, "c17")); d18 = syn.make_2018_dir(os.path.join(tmp, "c18"))
    a = load_dir(d17, dataset="A")
    assert set(a["day"]) == set(syn.SCHEDULE_2017), set(a["day"])
    hrs = pd.to_datetime(a["ts"], unit="s").dt.hour
    assert hrs.min() >= 9 and hrs.max() <= 17, (hrs.min(), hrs.max())  # corrección AM/PM
    assert a["src_ip"].notna().all()
    assert not (a["family"] == "Other").any(), "filas sin etiqueta no descartadas"
    b = load_dir(d18, dataset="B", fix_pm=False)
    assert not (b["label"].str.lower() == "label").any(), "cabecera repetida sin eliminar"
    feats = harmonize(a, b, verbose=False)
    assert len(feats) >= 20, len(feats)
    ok(f"carga 2017/2018, hora corregida ({hrs.min()}-{hrs.max()} h), {len(feats)} características comunes")
    return d17, d18, a, b


def t_experiments(d17, a, b):
    import exp_c4_workload, exp_cross_dataset, exp_explain_robust, exp_temporal
    r = exp_temporal.run(d17, os.path.join(tmp, "o_temporal"), df=a, anomaly_fpr=0.01)
    unseen = r["family"][~r["family"]["seen_in_train"]]
    assert len(unseen) >= 3 and not r["family"]["seen_in_train"].any()  # jueves-viernes: todo no visto
    for f in ("metricas_globales.csv", "recall_por_familia.csv", "scored_test.csv.gz", "fig_temporal.png"):
        assert os.path.exists(os.path.join(tmp, "o_temporal", f)), f
    ok("experimento temporal")
    scored = pd.read_csv(os.path.join(tmp, "o_temporal", "scored_test.csv.gz"))
    out = exp_c4_workload.run(scored, os.path.join(tmp, "o_c4"), repeticiones=3)
    assert (out["incidentes_con_C4"] <= out["alertas_sin_C4"] + 1e-9).all()
    ok("carga del analista con/sin C4: incidentes <= alertas en todas las prevalencias")
    res, fam = exp_cross_dataset.run(None, None, os.path.join(tmp, "o_cross"), a=a, b=b, anomaly_fpr=0.01)
    assert {"Supervisado", "No supervisado", "Híbrido"} <= set(res["modelo"])
    res2, _ = exp_cross_dataset.run(None, None, os.path.join(tmp, "o_cross2"), a=a, b=b, anomaly_fpr=0.01, sin_temporales=True)
    assert {"Supervisado"} <= set(res2["modelo"])
    res3, _ = exp_cross_dataset.run(None, None, os.path.join(tmp, "o_cross3"), a=a, b=b, anomaly_fpr=0.01, solo_netflow=True)
    assert len(res3) == 9
    ok("validación entre datasets (completa, sin temporales y conjunto mínimo tipo NetFlow)")
    imp, probe = exp_explain_robust.run(d17, os.path.join(tmp, "o_expl"), df=a)
    assert probe["detectado_hibrido"].iloc[0] >= probe["detectado_hibrido"].iloc[-1] - 0.5
    ok(f"explicabilidad ({imp['method'].iloc[0]}) y robustez")


def _pcap_pkt(src, dst, sp, dp, proto, flags=0, payload=0, win=8192):
    ip_src, ip_dst = bytes(map(int, src.split("."))), bytes(map(int, dst.split(".")))
    if proto == 6:
        l4 = struct.pack("!HHIIBBHHH", sp, dp, 0, 0, 5 << 4, flags, win, 0, 0) + b"x" * payload
    else:
        l4 = struct.pack("!HHHH", sp, dp, 8 + payload, 0) + b"x" * payload
    ip = struct.pack("!BBHHHBBH", 0x45, 0, 20 + len(l4), 0, 0, 64, proto, 0) + ip_src + ip_dst
    return b"\x00" * 12 + b"\x08\x00" + ip + l4


def t_pcap():
    path = os.path.join(tmp, "t.pcap")
    pk = [(1.0, "10.0.0.1", "10.0.0.2", 5555, 80, 6, 0x02, 0), (1.1, "10.0.0.2", "10.0.0.1", 80, 5555, 6, 0x12, 0),
          (1.2, "10.0.0.1", "10.0.0.2", 5555, 80, 6, 0x10, 0), (1.3, "10.0.0.1", "10.0.0.2", 5555, 80, 6, 0x18, 100),
          (1.4, "10.0.0.2", "10.0.0.1", 80, 5555, 6, 0x18, 300), (1.5, "10.0.0.1", "10.0.0.2", 5555, 80, 6, 0x11, 0),
          (2.0, "10.0.0.3", "10.0.0.9", 4000, 53, 17, 0, 40),
          (300.0, "10.0.0.1", "10.0.0.2", 5555, 80, 6, 0x02, 0)]  # mismo 5-tupla tras el temporizador
    with open(path, "wb") as f:
        f.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
        for ts, s, d, sp, dp, pr, fl, pl in pk:
            data = _pcap_pkt(s, d, sp, dp, pr, fl, pl)
            f.write(struct.pack("<IIII", int(ts), int((ts % 1) * 1e6), len(data), len(data)) + data)
    fl = extract_flows(path)
    assert len(fl) == 3, len(fl)
    tcp = fl[(fl["Protocol"] == 6)].sort_values("ts").iloc[0]
    assert tcp["Total Fwd Packets"] == 4 and tcp["Total Backward Packets"] == 2, tcp[["Total Fwd Packets", "Total Backward Packets"]]
    assert tcp["Total Length of Fwd Packets"] == 100 and tcp["Total Length of Bwd Packets"] == 300
    assert tcp["SYN Flag Count"] == 2 and tcp["FIN Flag Count"] == 1
    assert abs(tcp["Flow Duration"] - 0.5e6) < 1.0
    ok("extracción de flujos desde PCAP (paquetes, bytes, flags, duración, temporizador)")


if __name__ == "__main__":
    try:
        print("Prueba de humo (datos sintéticos)")
        t_canon()
        d17, d18, a, b = t_load()
        t_pcap()
        t_experiments(d17, a, b)
        print("\nTODO CORRECTO")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
