"""Experimento 1: división temporal en CICIDS2017 (ataques no vistos en la prueba).

Se entrena con los primeros días y se prueba con los últimos. Con los datos originales, lunes a
miércoles contienen fuerza bruta, DoS y Heartbleed; jueves y viernes añaden ataques web,
infiltración, botnet, escaneo de puertos y DDoS que el modelo no ha visto. Se compara el detector
supervisado, el no supervisado y el híbrido.

Uso:
  python experiments/exp_temporal.py RUTA/CSVs_CICIDS2017 --salida resultados/temporal [--muestra 0.3]
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from idsproto.c3_detector import HybridDetector
from idsproto.datasets import feature_columns, load_dir
from idsproto.evaluation import metrics, recall_by_family


def run(data_dir, out_dir, train_days=("monday", "tuesday", "wednesday"), test_days=("thursday", "friday"),
        sample=1.0, anomaly_fpr=0.005, seed=42, drop_dst_port=False, df=None):
    os.makedirs(out_dir, exist_ok=True)
    if df is None:
        df = load_dir(data_dir, sample_frac=sample, seed=seed, drop_dst_port=drop_dst_port)
    feats = feature_columns(df)
    train, test = df[df["day"].isin(train_days)], df[df["day"].isin(test_days)].copy()
    if train.empty or test.empty:
        raise SystemExit(f"Días de entrenamiento o prueba vacíos. Días encontrados: {sorted(df['day'].unique())}")

    rng = np.random.default_rng(seed)
    ben_idx = train.index[train["is_attack"] == 0].to_numpy()
    val_idx = rng.choice(ben_idx, size=max(1, int(0.15 * len(ben_idx))), replace=False)
    fit = train.drop(index=val_idx)

    det = HybridDetector(anomaly_fpr=anomaly_fpr, seed=seed).fit(fit[feats], fit["is_attack"], train.loc[val_idx, feats])
    scored = det.predict(test[feats])
    test = test.join(scored)

    seen = set(train.loc[train["is_attack"] == 1, "family"])
    rows = []
    for name, col in (("Supervisado", "alert_sup"), ("No supervisado", "alert_anom"), ("Híbrido", "alert")):
        m = metrics(test["is_attack"], test[col])
        unseen = test[(test["is_attack"] == 0) | (~test["family"].isin(seen))]
        m_unseen = metrics(unseen["is_attack"], unseen[col])
        rows.append({"modelo": name, **{k: m[k] for k in ("precision", "recall", "fpr", "f1")},
                     "recall_ataques_no_vistos": m_unseen["recall"]})
    glob = pd.DataFrame(rows)
    fam = recall_by_family(test, ["alert_sup", "alert_anom", "alert"], seen)
    # AUC: separa la calidad de la puntuación (independiente del umbral) de la calibración del umbral
    from sklearn.metrics import roc_auc_score
    ben = test[test["is_attack"] == 0]
    aucs = []
    for f in fam["family"]:
        g = test[test["family"] == f]
        yy = np.r_[np.zeros(len(ben)), np.ones(len(g))]
        aucs.append({"auc_sup": roc_auc_score(yy, np.r_[ben["p_sup"], g["p_sup"]]),
                     "auc_anom": roc_auc_score(yy, np.r_[ben["a_score"], g["a_score"]])})
    fam = pd.concat([fam, pd.DataFrame(aucs)], axis=1)
    glob["auc"] = [roc_auc_score(test["is_attack"], test["p_sup"]), roc_auc_score(test["is_attack"], test["a_score"]),
                   float("nan")]
    glob.to_csv(os.path.join(out_dir, "metricas_globales.csv"), index=False)
    fam.to_csv(os.path.join(out_dir, "recall_por_familia.csv"), index=False)
    # --- Puntos de operación: el compromiso entre detectar más y generar falsas alarmas ---
    from idsproto.features import prepare
    a_val = det._anomaly(prepare(train.loc[val_idx, feats]))
    ben_t = test[test["is_attack"] == 0]
    att_t = test[test["is_attack"] == 1]
    rows_op = []
    for thr_sup in (0.5, 0.2, 0.1, 0.05):
        for fpr_a in (0.005, 0.02, 0.05, 0.10):
            thr_a = float(np.quantile(a_val, 1 - fpr_a))
            al = (test["p_sup"] >= thr_sup) | (test["a_score"] >= thr_a)
            m = metrics(test["is_attack"], al)
            rows_op.append({"umbral_sup": thr_sup, "fpr_objetivo_anomalia": fpr_a, "recall": m["recall"],
                            "fpr": m["fpr"], "precision": m["precision"]})
    op = pd.DataFrame(rows_op)
    op.to_csv(os.path.join(out_dir, "puntos_de_operacion.csv"), index=False)
    # Exhaustividad a FPR fijo (umbral elegido sobre el benigno de prueba: cota optimista, "oráculo")
    rows_fx = []
    for fpr_t in (0.001, 0.01, 0.05):
        for nm, col in (("Supervisado", "p_sup"), ("No supervisado", "a_score")):
            thr = float(np.quantile(ben_t[col], 1 - fpr_t))
            r = {"modelo": nm, "fpr_fijo": fpr_t, "recall_global": float((att_t[col] >= thr).mean())}
            for f, g in att_t.groupby("family"):
                r[f] = float((g[col] >= thr).mean())
            rows_fx.append(r)
    fx = pd.DataFrame(rows_fx)
    fx.to_csv(os.path.join(out_dir, "recall_a_fpr_fijo.csv"), index=False)
    print("\n=== Puntos de operación del detector híbrido (umbral supervisado x FPR objetivo del no supervisado) ===")
    print(op.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n=== Exhaustividad a FPR fijo (umbral elegido sobre el benigno de prueba; cota optimista) ===")
    print(fx.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    keep = ["src_ip", "dst_ip", "host_a", "host_b", "ts", "day", "label", "family", "is_attack", "p_sup", "a_score",
            "alert_sup", "alert_anom", "alert"]
    test[keep].to_csv(os.path.join(out_dir, "scored_test.csv.gz"), index=False)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(fam)); w = 0.27
    for i, (c, lab) in enumerate((("alert_sup", "Supervisado"), ("alert_anom", "No supervisado"), ("alert", "Híbrido"))):
        ax.bar(x + (i - 1) * w, fam[c], w, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{f}{'' if s else ' *'}" for f, s in zip(fam["family"], fam["seen_in_train"])], rotation=30, ha="right")
    ax.set_ylim(0, 1.05); ax.set_ylabel("Exhaustividad"); ax.legend(fontsize=8)
    ax.set_title("Exhaustividad por familia de ataque (* = no vista en entrenamiento)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "fig_temporal.png"), dpi=200); plt.close(fig)

    print("\n=== Métricas globales (conjunto de prueba temporal) ===")
    print(glob.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n=== Exhaustividad por familia (* no vista) ===")
    print(fam.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return {"detector": det, "test": test, "train": fit, "features": feats, "global": glob, "family": fam}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("datos", help="Carpeta con los CSV por día de CICIDS2017")
    ap.add_argument("--salida", default="resultados/temporal")
    ap.add_argument("--muestra", type=float, default=1.0, help="Fracción de filas a leer de cada fichero")
    ap.add_argument("--train", nargs="+", default=["monday", "tuesday", "wednesday"])
    ap.add_argument("--test", nargs="+", default=["thursday", "friday"])
    ap.add_argument("--anomaly-fpr", type=float, default=0.005)
    ap.add_argument("--sin-puerto-destino", action="store_true")
    a = ap.parse_args()
    run(a.datos, a.salida, tuple(a.train), tuple(a.test), a.muestra, a.anomaly_fpr, drop_dst_port=a.sin_puerto_destino)
