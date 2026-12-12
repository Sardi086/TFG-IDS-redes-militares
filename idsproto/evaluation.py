"""Métricas de evaluación comunes a todos los experimentos."""
import numpy as np
import pandas as pd


def metrics(y_true, y_pred) -> dict:
    t = np.asarray(y_true).astype(bool)
    p = np.asarray(y_pred).astype(bool)
    tp, fp = int((t & p).sum()), int((~t & p).sum())
    fn, tn = int((t & ~p).sum()), int((~t & ~p).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "fpr": fpr, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def recall_by_family(df: pd.DataFrame, pred_cols, seen_families=()) -> pd.DataFrame:
    att = df[df["is_attack"] == 1]
    rows = []
    for fam, g in att.groupby("family"):
        row = {"family": fam, "n": len(g), "seen_in_train": fam in set(seen_families)}
        for c in pred_cols:
            row[c] = float(g[c].mean())
        rows.append(row)
    return pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)
