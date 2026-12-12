"""Prueba sencilla de robustez adversarial.

Simula a un atacante que manipula características que controla (tamaño de paquetes, ritmo de envío,
duración) escalándolas por un factor, y mide cuántos ataques siguen detectándose. Limitación: cada
característica se perturba de forma independiente, sin mantener la coherencia entre ellas (p. ej. bytes
totales frente a número de paquetes), así que es una cota optimista para el atacante, no un ataque
adversarial completo.
"""
import pandas as pd

from .datasets import canon

# Características que un atacante puede modificar con relativa facilidad (nombres canónicos).
MANIPULABLE = ["Fwd Packet Length Max", "Fwd Packet Length Mean", "Fwd Packet Length Min", "Avg Fwd Segment Size",
               "Average Packet Size", "Flow IAT Mean", "Flow IAT Max", "Fwd IAT Total", "Flow Duration",
               "Flow Bytes/s", "Flow Packets/s"]


def adversarial_probe(detector, X_attack: pd.DataFrame, features=None, factors=(1, 1.5, 2, 4, 8)) -> pd.DataFrame:
    wanted = {canon(f) for f in (features or MANIPULABLE)}
    cols = [c for c in detector.features_ if canon(c) in wanted]
    if not cols:
        raise ValueError("Ninguna de las características manipulables está en el modelo.")
    rows = []
    for k in factors:
        Xp = X_attack[detector.features_].copy()
        Xp[cols] = Xp[cols] * k
        s = detector.predict(Xp)
        rows.append({"factor": k, "n_features_perturbadas": len(cols),
                     "detectado_supervisado": float(s["alert_sup"].mean()),
                     "detectado_anomalia": float(s["alert_anom"].mean()),
                     "detectado_hibrido": float(s["alert"].mean())})
    return pd.DataFrame(rows)
