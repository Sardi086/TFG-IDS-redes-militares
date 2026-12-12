"""Experimento 4: explicabilidad (C5) y robustez adversarial sencilla.

Reentrena el detector con la división temporal y: (1) calcula la importancia global de las
características (SHAP si está instalado), y (2) mide cuántos ataques siguen detectándose cuando un
atacante manipula las características que controla.

Uso:
  python experiments/exp_explain_robust.py RUTA/CSVs_CICIDS2017 --salida resultados/explicabilidad [--muestra 0.3]
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from exp_temporal import run as run_temporal
from idsproto.explain import explain_alert, global_importance
from idsproto.robustness import adversarial_probe, adversarial_topk


def run(data_dir, out_dir, sample=1.0, df=None, seed=42, drop_dst_port=False):
    os.makedirs(out_dir, exist_ok=True)
    r = run_temporal(data_dir, os.path.join(out_dir, "_temporal"), sample=sample, df=df, seed=seed, drop_dst_port=drop_dst_port)
    det, test, feats = r["detector"], r["test"], r["features"]
    imp = global_importance(det, test, y=test["is_attack"].to_numpy())
    imp.to_csv(os.path.join(out_dir, "importancia_global.csv"), index=False)
    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.barh(top["feature"], top["importance"]); ax.set_xlabel(f"Importancia ({imp['method'].iloc[0]})")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "fig_importancia.png"), dpi=200); plt.close(fig)

    att = test[(test["is_attack"] == 1) & test["alert_sup"]]
    if len(att):
        ex = explain_alert(det, att.iloc[[0]], r["train"][r["train"]["is_attack"] == 0].head(5000))
        ex.to_csv(os.path.join(out_dir, "ejemplo_alerta.csv"), index=False)
        print("\n=== Explicación de una alerta ===\n", ex.to_string(index=False))

    probe = adversarial_probe(det, test[test["is_attack"] == 1][feats])
    probe.to_csv(os.path.join(out_dir, "robustez.csv"), index=False)
    print("\n=== Robustez (fracción de ataques detectados al manipular características) ===")
    print(probe.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    ben_ref = r["train"][r["train"]["is_attack"] == 0].sample(min(20000, int((r["train"]["is_attack"] == 0).sum())), random_state=seed)
    ev = adversarial_topk(det, test[test["is_attack"] == 1][feats], ben_ref, imp["feature"].tolist())
    ev.to_csv(os.path.join(out_dir, "evasion_topk.csv"), index=False)
    print("\n=== Peor caso: el atacante iguala a lo benigno sus k características más importantes ===")
    print(ev.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n=== Importancia global (top 10) ===\n", imp.head(10).to_string(index=False))
    return imp, probe


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("datos"); ap.add_argument("--salida", default="resultados/explicabilidad")
    ap.add_argument("--muestra", type=float, default=1.0)
    ap.add_argument("--sin-puerto-destino", action="store_true")
    x = ap.parse_args()
    run(x.datos, x.salida, x.muestra, drop_dst_port=x.sin_puerto_destino)
