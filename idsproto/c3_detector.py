"""C3: motor de detección híbrido.

Combina dos detectores complementarios:
  * supervisado (Random Forest, o XGBoost si está instalado), entrenado con tráfico benigno y de ataque;
  * no supervisado (Isolation Forest), entrenado SOLO con tráfico benigno, para ataques no vistos.

Un flujo genera alerta si el supervisado supera su umbral O si el no supervisado supera el suyo. El
umbral del no supervisado se calibra sobre tráfico benigno de validación para fijar su tasa de
falsos positivos (`anomaly_fpr`): es el parámetro que regula el compromiso entre detectar ataques
nuevos y saturar al analista.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier

from .features import prepare


class HybridDetector:
    def __init__(self, anomaly_fpr=0.005, sup_threshold=0.5, n_estimators=200, max_unsup_samples=200_000,
                 seed=42, use_xgboost=False):
        self.anomaly_fpr = anomaly_fpr
        self.sup_threshold = sup_threshold
        self.n_estimators = n_estimators
        self.max_unsup_samples = max_unsup_samples
        self.seed = seed
        self.use_xgboost = use_xgboost

    def _anomaly(self, Xp):
        return -self.iforest_.score_samples(Xp)  # mayor = más anómalo

    def fit(self, X_train: pd.DataFrame, y_train, X_benign_val: pd.DataFrame):
        self.features_ = list(X_train.columns)
        y = np.asarray(y_train).astype(int)
        Xp = prepare(X_train)
        if self.use_xgboost:
            from xgboost import XGBClassifier
            self.sup_ = XGBClassifier(n_estimators=self.n_estimators, max_depth=8, n_jobs=-1, random_state=self.seed)
        else:
            self.sup_ = RandomForestClassifier(n_estimators=self.n_estimators, n_jobs=-1, random_state=self.seed)
        self.sup_.fit(Xp, y)
        benign = Xp[y == 0]
        if len(benign) > self.max_unsup_samples:
            rng = np.random.default_rng(self.seed)
            benign = benign[rng.choice(len(benign), self.max_unsup_samples, replace=False)]
        self.iforest_ = IsolationForest(n_estimators=200, random_state=self.seed, n_jobs=-1).fit(benign)
        a_val = self._anomaly(prepare(X_benign_val[self.features_]))
        self.anomaly_threshold_ = float(np.quantile(a_val, 1.0 - self.anomaly_fpr))
        return self

    def score(self, X: pd.DataFrame) -> pd.DataFrame:
        Xp = prepare(X[self.features_])
        return pd.DataFrame({"p_sup": self.sup_.predict_proba(Xp)[:, 1], "a_score": self._anomaly(Xp)}, index=X.index)

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        s = self.score(X)
        s["alert_sup"] = s["p_sup"] >= self.sup_threshold
        s["alert_anom"] = s["a_score"] >= self.anomaly_threshold_
        s["alert"] = s["alert_sup"] | s["alert_anom"]
        return s
