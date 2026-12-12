# ids_proto: prototipo de IDS por capas (C2-C4 + C5)

TFG «Sistema inteligente de detección de intrusiones en redes militares basado en Machine Learning» (UNIR).

| Capa | Módulo |
|---|---|
| C2 Flujos y características | `idsproto/c2_flows.py` (PCAP → flujos), `idsproto/datasets.py` (CICIDS2017 / CSE-CIC-IDS2018) |
| C3 Motor híbrido (RF + Isolation Forest) | `idsproto/c3_detector.py` |
| C4 Correlación en incidentes | `idsproto/c4_correlation.py` |
| C5 Explicabilidad (SHAP) y robustez | `idsproto/explain.py`, `idsproto/robustness.py` |

## Uso
    python -m venv .venv && .venv\Scripts\activate      # Windows
    pip install -r requirements.txt
    python tests/run_smoke.py                            # prueba con datos SINTÉTICOS (solo valida el código)
    python experiments/exp_temporal.py  RUTA\CICIDS2017 --salida resultados/temporal
    python experiments/exp_c4_workload.py resultados/temporal/scored_test.csv.gz --salida resultados/c4
    python experiments/exp_cross_dataset.py --a RUTA\CICIDS2017 --b RUTA\CSE2018 --salida resultados/cruzado
    python experiments/exp_explain_robust.py RUTA\CICIDS2017 --salida resultados/explicabilidad

Para C4 y la división temporal hacen falta los CSV con IP y marca temporal (carpeta TrafficLabelling /
GeneratedLabelledFlows), no los de MachineLearningCVE. Los resultados de `tests/` no tienen valor científico.
