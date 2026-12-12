"""Limpieza y transformación común de características de flujo."""
import numpy as np
import pandas as pd


def clean(X: pd.DataFrame) -> pd.DataFrame:
    """Convierte a numérico, sustituye infinitos y vacíos por 0."""
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    return X.fillna(0.0)


def signed_log1p(a) -> np.ndarray:
    """log(1+|x|) con el signo original. Atenúa las colas pesadas típicas de
    bytes, duraciones y tasas, que en los datasets de flujos abarcan muchos órdenes de magnitud."""
    a = np.asarray(a, dtype=np.float64)
    return np.sign(a) * np.log1p(np.abs(a))


def prepare(X: pd.DataFrame) -> np.ndarray:
    """Matriz lista para los modelos de C3."""
    return signed_log1p(clean(X).to_numpy()).astype(np.float32)
