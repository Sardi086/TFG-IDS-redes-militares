"""C5: explicabilidad sobre el modelo supervisado.

Con la librería `shap` instalada se usa TreeExplainer. Si no está, se recurre a la importancia por
permutación (global) y a la desviación respecto al tráfico benigno (por alerta). El resultado indica
siempre qué método se ha usado para que no se confunda en la memoria.
"""
import numpy as np
import pandas as pd

from .features import prepare


def _shap_values(detector, Xp):
    import shap  # puede no estar instalada
    sv = shap.TreeExplainer(detector.sup_).shap_values(Xp, check_additivity=False)
    if isinstance(sv, list):          # versiones antiguas: lista por clase
        sv = sv[1]
    elif getattr(sv, "ndim", 2) == 3:  # versiones nuevas: (muestras, características, clases)
        sv = sv[:, :, 1]
    return sv


def global_importance(detector, X: pd.DataFrame, y=None, n=2000, seed=42) -> pd.DataFrame:
    """Importancia global de cada característica en la decisión del modelo supervisado."""
    sample = X[detector.features_].sample(min(n, len(X)), random_state=seed)
    Xp = prepare(sample)
    try:
        sv = _shap_values(detector, Xp)
        imp = np.abs(sv).mean(axis=0)
        out = pd.DataFrame({"feature": detector.features_, "importance": imp, "method": "SHAP (mean |value|)"})
    except ImportError:
        if y is None:
            imp = detector.sup_.feature_importances_
            method = "importancia por impurezas (SHAP no instalado)"
        else:
            from sklearn.inspection import permutation_importance
            yy = np.asarray(y)[X.index.get_indexer(sample.index)]
            imp = permutation_importance(detector.sup_, Xp, yy, n_repeats=3, random_state=seed, n_jobs=-1).importances_mean
            method = "permutación (SHAP no instalado)"
        out = pd.DataFrame({"feature": detector.features_, "importance": imp, "method": method})
    return out.sort_values("importance", ascending=False).reset_index(drop=True)


def explain_alert(detector, X_row: pd.DataFrame, benign_ref: pd.DataFrame, top_k=5) -> pd.DataFrame:
    """Características que más han influido en una alerta concreta (la explicación que ve el analista en C5)."""
    Xp = prepare(X_row[detector.features_])
    try:
        sv = _shap_values(detector, Xp)[0]
        out = pd.DataFrame({"feature": detector.features_, "valor": X_row[detector.features_].iloc[0].to_numpy(),
                            "aporte": sv, "metodo": "SHAP"})
        return out.reindex(out["aporte"].abs().sort_values(ascending=False).index).head(top_k).reset_index(drop=True)
    except ImportError:
        ref = prepare(benign_ref[detector.features_])
        mu, sd = ref.mean(axis=0), ref.std(axis=0) + 1e-9
        z = (Xp[0] - mu) / sd
        out = pd.DataFrame({"feature": detector.features_, "valor": X_row[detector.features_].iloc[0].to_numpy(),
                            "aporte": z, "metodo": "desviación típica frente a tráfico benigno (SHAP no instalado)"})
        return out.reindex(out["aporte"].abs().sort_values(ascending=False).index).head(top_k).reset_index(drop=True)
