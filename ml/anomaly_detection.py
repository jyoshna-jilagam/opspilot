"""Isolation Forest on seller-level operational metrics. Anomaly != fraud: it only means 'unusual vs peers'."""
import numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest

METRICS = ["late_rate", "avg_delivery_days", "freight_ratio", "avg_handoff_days", "orders"]
LABELS = {"late_rate": "late delivery rate", "avg_delivery_days": "avg delivery days", "freight_ratio": "freight/GMV ratio",
          "avg_handoff_days": "avg carrier handoff days", "orders": "order volume"}

def seller_metrics(df, min_orders=10):
    g = df.groupby("seller_id")
    m = pd.DataFrame({"orders": g.size(), "late_rate": g.is_late.apply(lambda s: s.dropna().astype(float).mean()),
        "avg_delivery_days": g.delivery_days.mean(), "avg_handoff_days": g.handoff_days.mean(),
        "freight_ratio": g.freight_value.sum() / g.item_value.sum()})
    return m[m.orders >= min_orders].dropna()

def detect_anomalies(df, contamination=0.05, top=None):
    m = seller_metrics(df)
    if len(m) < 10:
        return []
    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=42).fit(m[METRICS])
    m["anomaly_score"] = -iso.score_samples(m[METRICS])  # higher = more unusual
    m["is_anomaly"] = iso.predict(m[METRICS]) == -1
    mu, sd = m[METRICS].mean(), m[METRICS].std().replace(0, 1)
    out = []
    for sid, r in m.sort_values("anomaly_score", ascending=False).iterrows():
        z = ((r[METRICS] - mu) / sd)
        top_z = z.abs().sort_values(ascending=False).head(2).index
        why = "; ".join(f"{LABELS[k]} {r[k]:.2f} is {z[k]:+.1f} std devs vs peer average ({mu[k]:.2f})" for k in top_z)
        out.append({"seller_id": sid, "anomaly_score": round(float(r.anomaly_score), 4), "status": "anomalous" if r.is_anomaly else "normal",
                    "metrics": {k: round(float(r[k]), 3) for k in METRICS}, "explanation": why + ". Unusual does not imply fraud; investigate before acting."})
    return out[:top] if top else out
