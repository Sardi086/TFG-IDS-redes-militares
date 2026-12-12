"""C4: correlación de alertas en incidentes y medida de la carga de trabajo del analista.

Una alerta es un flujo marcado por C3. Un incidente agrupa las alertas con la misma clave (por
defecto, origen y destino) cuyo hueco temporal consecutivo no supera `gap` segundos. Sin C4, el
analista revisa cada alerta; con C4, revisa cada incidente.

Requiere IP y marca de tiempo por flujo. Los CSV «MachineLearningCVE» de CICIDS2017 no las incluyen:
hay que usar los de «TrafficLabelling» (GeneratedLabelledFlows) o una versión con direcciones.
"""
import numpy as np
import pandas as pd

KEY = ("host_a", "host_b")  # par de hosts sin dirección


def _require(flows, key):
    need = list(key) + ["ts"]
    for c in need:
        if c not in flows.columns or flows[c].isna().all():
            raise ValueError(f"C4 necesita la columna '{c}' con valores; este dataset no la tiene.")


def _assign(df, key, gap, col):
    """Asigna un identificador de incidente por (clave, ventana temporal)."""
    df = df.sort_values(list(key) + ["ts"])
    diff = df.groupby(list(key))["ts"].diff()
    new = diff.isna() | (diff > gap)
    df[col] = new.cumsum().astype(int)
    return df


def correlate(flows: pd.DataFrame, alert_col="alert", key=KEY, gap=120.0, min_alerts=1):
    """Devuelve la tabla de incidentes a partir de los flujos con alerta."""
    _require(flows, key)
    al = flows.loc[flows[alert_col]].copy()
    if al.empty:
        return pd.DataFrame(columns=["incident", "n_alerts", "n_attack", "max_p_sup", "max_a", "priority"])
    al = _assign(al, key, gap, "incident")
    if min_alerts > 1:  # un incidente con muy pocas alertas aisladas se considera ruido
        al = al[al.groupby("incident")["ts"].transform("size") >= min_alerts]
        if al.empty:
            return pd.DataFrame(columns=["incident", "n_alerts", "n_attack", "max_p_sup", "max_a", "priority"])
    g = al.groupby("incident")
    inc = g.agg(host_a=("host_a", "first"), host_b=("host_b", "first"), start=("ts", "min"), end=("ts", "max"),
                n_alerts=("ts", "size"), n_attack=("is_attack", "sum"), max_p_sup=("p_sup", "max"),
                max_a=("a_score", "max"), n_sup=("alert_sup", "sum"), n_anom=("alert_anom", "sum"))
    inc["is_true"] = inc["n_attack"] > 0
    # Prioridad heurística: confianza del supervisado + volumen de evidencia. Sustituible por una
    # ponderación por criticidad de activos cuando se disponga de inventario.
    inc["priority"] = inc["max_p_sup"] + 0.25 * np.log1p(inc["n_alerts"])
    out = inc.sort_values("priority", ascending=False).reset_index()
    out.attrs["kept"] = al.index
    return out


def ground_truth_incidents(flows, key=KEY, gap=120.0):
    """Incidentes de ataque reales (para medir cuántos detecta el sistema)."""
    _require(flows, key)
    att = flows.loc[flows["is_attack"] == 1].copy()
    if att.empty:
        return att.assign(gt_incident=pd.Series(dtype=int))
    return _assign(att, key, gap, "gt_incident")


def subsample_prevalence(flows: pd.DataFrame, prevalence: float, rng) -> pd.DataFrame:
    """Conserva todo el tráfico benigno y submuestrea los flujos de ataque hasta la prevalencia dada."""
    benign = flows[flows["is_attack"] == 0]
    att = flows[flows["is_attack"] == 1]
    n_att = int(round(prevalence / (1 - prevalence) * len(benign)))
    if n_att >= len(att):
        return flows
    keep = att.iloc[rng.choice(len(att), size=max(n_att, 1), replace=False)]
    return pd.concat([benign, keep]).sort_values("ts")


def workload(flows: pd.DataFrame, key=KEY, gap=120.0, min_alerts=1) -> dict:
    """Carga del analista con y sin C4 sobre un conjunto de flujos ya puntuados."""
    inc = correlate(flows, key=key, gap=gap, min_alerts=min_alerts)
    gt = ground_truth_incidents(flows, key=key, gap=gap)
    n_alerts = int(flows["alert"].sum())
    alerts_true = int((flows["alert"] & (flows["is_attack"] == 1)).sum())
    n_inc = len(inc)
    gt_ids = set(gt["gt_incident"].unique()) if len(gt) else set()
    kept = inc.attrs.get("kept", flows.index[:0])
    detected = set(gt.loc[gt.index.isin(kept), "gt_incident"].unique()) if len(gt) else set()
    return {
        "flujos": len(flows), "ataques": int(flows["is_attack"].sum()),
        "prevalencia": float(flows["is_attack"].mean()),
        "alertas_sin_C4": n_alerts, "precision_alertas": alerts_true / n_alerts if n_alerts else 0.0,
        "incidentes_con_C4": n_inc, "precision_incidentes": float(inc["is_true"].mean()) if n_inc else 0.0,
        "reduccion": n_alerts / n_inc if n_inc else float("nan"),
        "incidentes_reales": len(gt_ids), "incidentes_detectados": len(detected),
        "recall_incidentes": len(detected) / len(gt_ids) if gt_ids else float("nan"),
        "falsas_alertas_sin_C4": n_alerts - alerts_true,
        "incidentes_falsos_con_C4": int((~inc["is_true"]).sum()) if n_inc else 0,
    }
