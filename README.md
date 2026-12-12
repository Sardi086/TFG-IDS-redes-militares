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


## Experimentos y resultados
Los resultados de la memoria están en `resultados/` (CSV y figuras) y las versiones de las librerías en
`resultados/versiones.txt`. Se ejecutaron con el 50 % de los datos de CICIDS2017 (partición temporal, C4 y
explicabilidad) y con el 10 % en la validación entre datasets, por límite de memoria (8 GB). Semilla fija: 42.

| Carpeta | Experimento |
|---|---|
| `temporal_sin_puerto/`, `temporal_con_puerto/` | Partición temporal de CICIDS2017 (entrenar lunes-miércoles, probar jueves-viernes) |
| `c4/` | Carga del analista con y sin C4 a distintas prevalencias, y sensibilidad al mínimo de alertas |
| `explicabilidad/` | SHAP, robustez y evasión de peor caso |
| `cruzado/`, `cruzado_sin_temporales/`, `cruzado_netflow/` | Validación CICIDS2017 frente a CSE-CIC-IDS2018 |

Los ficheros `scored_test.csv.gz` (puntuaciones por flujo) no se suben por tamaño; se regeneran con `exp_temporal.py`.

## Datos
- CICIDS2017, carpeta `TrafficLabelling` (CSV con IP y marca temporal): https://www.unb.ca/cic/datasets/ids-2017.html
- CSE-CIC-IDS2018, carpeta «Processed Traffic Data for ML Algorithms»: `aws s3 cp --no-sign-request --region ca-central-1 "s3://cse-cic-ids2018/Processed Traffic Data for ML Algorithms/<fichero>" .`
