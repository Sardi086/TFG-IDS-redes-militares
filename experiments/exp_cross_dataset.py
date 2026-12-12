"""Experimento 2: validación entre datasets (CICIDS2017 frente a CSE-CIC-IDS2018).

Entrena en un dataset y prueba en el otro, en las dos direcciones, y lo compara con la división
aleatoria dentro del mismo dataset (la cifra optimista habitual). Ambos deben estar en formato
CICFlowMeter; las características se armonizan por nombre (ver datasets.harmonize).

Uso:
  python experiments/exp_cross_dataset.py --a RUTA/CICIDS2017 --b RUTA/CSE2018 --salida resultados/cruzado [--muestra 0.1]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from idsproto.c3_detector import HybridDetector
from idsproto.datasets import harmonize, load_dir
from idsproto.evaluation import metrics, recall_by_family
from sklearn.metrics import roc_auc_score


def _fit_eval(train, test, feats, name, anomaly_fpr, seed):
    rng = np.random.default_rng(seed)
    ben = train.index[train["is_attack"] == 0].to_numpy()
    val = rng.choice(ben, size=max(1, int(0.15 * len(ben))), replace=False)
    fit = train.drop(index=val)
    det = HybridDetector(anomaly_fpr=anomaly_fpr, seed=seed).fit(fit[feats], fit["is_attack"], train.loc[val, feats])
    test = test.join(det.predict(test[feats]))
    rows = []
    aucs = {"alert_sup": roc_auc_score(test["is_attack"], test["p_sup"]),
            "alert_anom": roc_auc_score(test["is_attack"], test["a_score"]), "alert": float("nan")}
    for model, col in (("Supervisado", "alert_sup"), ("No supervisado", "alert_anom"), ("Híbrido", "alert")):
        m = metrics(test["is_attack"], test[col])
        rows.append({"escenario": name, "modelo": model, **{k: m[k] for k in ("precision", "recall", "fpr", "f1")},
                     "auc": aucs[col]})
    fam = recall_by_family(test, ["alert_sup", "alert_anom", "alert"], set(train.loc[train["is_attack"] == 1, "family"]))
    fam.insert(0, "escenario", name)
    return rows, fam


NETFLOW_LIKE = ["protocol", "flow duration", "total fwd packets", "total bwd packets", "total length fwd packets",
                "total length bwd packets", "fin flag count", "syn flag count", "rst flag count", "psh flag count",
                "ack flag count", "urg flag count"]


def es_temporal(f):
    """Características que dependen de tiempos o de cómo la herramienta delimita los flujos."""
    return any(t in f for t in ("iat", "active", "idle", "duration", "rate")) or f.endswith(" s")


def run(dir_a, dir_b, out_dir, name_a="CICIDS2017", name_b="CSE-CIC-IDS2018", sample=1.0, anomaly_fpr=0.005, seed=42,
        drop_dst_port=True, a=None, b=None, sin_temporales=False, solo_netflow=False):
    os.makedirs(out_dir, exist_ok=True)
    a = a if a is not None else load_dir(dir_a, sample_frac=sample, seed=seed, drop_dst_port=drop_dst_port, dataset=name_a)
    b = b if b is not None else load_dir(dir_b, sample_frac=sample, seed=seed, drop_dst_port=drop_dst_port, dataset=name_b, fix_pm=False)
    feats = harmonize(a, b)
    if sin_temporales:
        quitadas = [f for f in feats if es_temporal(f)]
        feats = [f for f in feats if not es_temporal(f)]
        print(f"[cruzado] sin características temporales: se excluyen {len(quitadas)} y quedan {len(feats)}")
        print("[cruzado] excluidas:", quitadas)
    if solo_netflow:
        feats = [f for f in feats if f in NETFLOW_LIKE]
        print(f"[cruzado] conjunto mínimo tipo NetFlow: {len(feats)} características -> {feats}")
        if len(feats) < 4:
            raise SystemExit("Muy pocas características NetFlow encontradas: revisa los alias en datasets.py")
    elif len(feats) < 10:
        raise SystemExit("Hay muy pocas características comunes: revisa los alias en datasets.py")
    # Diagnóstico de deriva: características cuya mediana en tráfico benigno más difiere entre datasets
    ba, bb = a[a["is_attack"] == 0][feats], b[b["is_attack"] == 0][feats]
    med = pd.DataFrame({"mediana_A": ba.median(), "mediana_B": bb.median()})
    med["desviacion_log10"] = np.abs(np.log10((med["mediana_A"].abs() + 1) / (med["mediana_B"].abs() + 1)))
    med = med.sort_values("desviacion_log10", ascending=False)
    med.to_csv(os.path.join(out_dir, "deriva_caracteristicas.csv"))
    print("\n=== Características con mayor diferencia de mediana (tráfico benigno) entre datasets ===")
    print(med.head(12).to_string(float_format=lambda v: f"{v:.4g}"))
    rows, fams = [], []
    for tr, te, nm in ((a, b, f"{name_a} → {name_b}"), (b, a, f"{name_b} → {name_a}")):
        r, f = _fit_eval(tr, te, feats, nm, anomaly_fpr, seed)
        rows += r; fams.append(f)
    # Referencia optimista: división aleatoria 70/30 dentro de A
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(a)); cut = int(0.7 * len(a))
    r, f = _fit_eval(a.iloc[idx[:cut]], a.iloc[idx[cut:]], feats, f"{name_a} → {name_a} (división aleatoria)", anomaly_fpr, seed)
    rows += r; fams.append(f)
    res = pd.DataFrame(rows)
    fam = pd.concat(fams, ignore_index=True)
    res.to_csv(os.path.join(out_dir, "metricas_cruzadas.csv"), index=False)
    fam.to_csv(os.path.join(out_dir, "recall_por_familia_cruzado.csv"), index=False)
    print(res.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    cross = fam[fam["escenario"].str.contains("→") & ~fam["escenario"].str.contains("aleatoria")]
    print("\n=== Exhaustividad por familia en los escenarios entre datasets ===")
    print(cross.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return res, fam


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--name-a", default="CICIDS2017"); ap.add_argument("--name-b", default="CSE-CIC-IDS2018")
    ap.add_argument("--salida", default="resultados/cruzado")
    ap.add_argument("--muestra", type=float, default=1.0)
    ap.add_argument("--anomaly-fpr", type=float, default=0.005)
    ap.add_argument("--con-puerto-destino", action="store_true")
    ap.add_argument("--solo-netflow", action="store_true", help="Solo un conjunto mínimo tipo NetFlow")
    ap.add_argument("--sin-temporales", action="store_true", help="Excluye características de tiempos, duración y tasas")
    x = ap.parse_args()
    run(x.a, x.b, x.salida, x.name_a, x.name_b, x.muestra, x.anomaly_fpr, drop_dst_port=not x.con_puerto_destino, sin_temporales=x.sin_temporales, solo_netflow=x.solo_netflow)
