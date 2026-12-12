"""Experimento 3: carga del analista con y sin la capa C4 a prevalencias realistas (valida RNF6).

Lee el fichero scored_test.csv.gz que genera exp_temporal.py. Para cada prevalencia, submuestrea los
flujos de ataque (el tráfico benigno se conserva), repite el proceso y promedia. Compara:
  sin C4: el analista revisa cada alerta
  con C4: el analista revisa cada incidente (alertas agrupadas por origen-destino y ventana temporal)

Uso:
  python experiments/exp_c4_workload.py resultados/temporal/scored_test.csv.gz --salida resultados/c4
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
from idsproto.c4_correlation import subsample_prevalence, workload

PREVALENCIAS = [None, 0.01, 0.001, 0.0001]


def run(scored, out_dir, gap=120.0, key=("host_a", "host_b"), repeticiones=10, seed=42, min_alerts_list=(1, 5, 20)):
    os.makedirs(out_dir, exist_ok=True)
    flows = scored.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    rows = []
    for p in PREVALENCIAS:
        reps = 1 if p is None else repeticiones
        res = []
        for _ in range(reps):
            sub = flows if p is None else subsample_prevalence(flows, p, rng)
            res.append(workload(sub, key=key, gap=gap))
        r = pd.DataFrame(res).mean(numeric_only=True)
        r["prevalencia_objetivo"] = "original" if p is None else str(p)
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(out_dir, "carga_analista.csv"), index=False)
    # Sensibilidad: ignorar incidentes con pocas alertas (parámetro de C4, no se ajusta sobre los datos de prueba)
    sens = []
    for m in min_alerts_list:
        for p in PREVALENCIAS:
            reps = 1 if p is None else repeticiones
            rr = pd.DataFrame([workload(flows if p is None else subsample_prevalence(flows, p, rng), key=key, gap=gap, min_alerts=m)
                               for _ in range(reps)]).mean(numeric_only=True)
            sens.append({"min_alertas": m, "prevalencia_objetivo": "original" if p is None else str(p),
                         "incidentes_mostrados": rr["incidentes_con_C4"], "precision_incidentes": rr["precision_incidentes"],
                         "recall_incidentes": rr["recall_incidentes"], "alertas_sin_C4": rr["alertas_sin_C4"]})
    sens = pd.DataFrame(sens)
    sens.to_csv(os.path.join(out_dir, "sensibilidad_min_alertas.csv"), index=False)
    print("\n=== Sensibilidad: mínimo de alertas para abrir un incidente ===")
    print(sens.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    x = np.arange(len(out)); w = 0.38
    ax.bar(x - w / 2, out["alertas_sin_C4"], w, label="Sin C4 (alertas)")
    ax.bar(x + w / 2, out["incidentes_con_C4"], w, label="Con C4 (incidentes)")
    ax.set_yscale("log"); ax.set_xticks(x)
    ax.set_xticklabels([f"{p:.2%}" if isinstance(p, float) else str(p) for p in out["prevalencia_objetivo"]])
    ax.set_xlabel("Prevalencia objetivo de ataques"); ax.set_ylabel("Elementos que revisa el analista (escala log.)")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_carga_analista.png"), dpi=200); plt.close(fig)
    cols = ["prevalencia_objetivo", "alertas_sin_C4", "incidentes_con_C4", "reduccion", "precision_alertas",
            "precision_incidentes", "recall_incidentes"]
    print(out[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scored")
    ap.add_argument("--salida", default="resultados/c4")
    ap.add_argument("--ventana", type=float, default=120.0, help="Hueco máximo (s) entre alertas de un mismo incidente")
    ap.add_argument("--clave", nargs="+", default=["host_a", "host_b"])
    x = ap.parse_args()
    run(pd.read_csv(x.scored), x.salida, x.ventana, tuple(x.clave))
