"""Calibration on the untouched test split and PSI drift (train+val vs test). Run: python -m scripts.monitor"""
import json
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sqlalchemy import create_engine
from app.config import get_config
from app import ml_service
from ml.features import NUM, CAT

def psi(a, b, numeric):
    if numeric:
        cuts = np.unique(np.nanquantile(a, np.linspace(0, 1, 11)))[1:-1]
        h = lambda x: np.bincount(np.where(np.isnan(x), len(cuts) + 1, np.searchsorted(cuts, x, side="right")), minlength=len(cuts) + 2)
        p, q = h(a.to_numpy(float)), h(b.to_numpy(float))
    else:
        keys = sorted(set(a) | set(b)); p = a.value_counts().reindex(keys, fill_value=0).to_numpy(); q = b.value_counts().reindex(keys, fill_value=0).to_numpy()
    p, q = np.maximum(p / p.sum(), 1e-4), np.maximum(q / q.sum(), 1e-4)
    return float(((q - p) * np.log(q / p)).sum())

def main():
    cfg = get_config(); art = Path(cfg["ARTIFACT_DIR"]); model, info = ml_service.load_artifacts(art)
    X = joblib.load(art / "order_features.joblib")
    y = pd.read_sql("select order_id, is_late, purchase_ts from orders where is_late is not null", create_engine(cfg["DATABASE_URL"])).sort_values("purchase_ts")
    n_test = info["split"]["test"][2]
    tr, te = y.iloc[:-n_test], y.iloc[-n_test:]
    p = model.predict_proba(X.loc[te.order_id])[:, 1]; t = te.is_late.to_numpy(float)
    bins = [{"range": [lo / 10, (lo + 1) / 10], "n": int(m.sum()), "mean_score": round(float(p[m].mean()), 3), "observed_late": round(float(t[m].mean()), 3)}
            for lo in range(10) if (m := (p >= lo / 10) & (p < (lo + 1) / 10 + (lo == 9))).any()]
    d = {c: round(psi(X.loc[tr.order_id][c], X.loc[te.order_id][c], c in NUM), 3) for c in NUM + CAT}
    out = {"model_version": ml_service.model_version(art), "test_rows": len(te),
           "calibration": {"brier": round(float(((p - t) ** 2).mean()), 4), "brier_base_rate": round(float(((t.mean() - t) ** 2).mean()), 4),
                           "mean_score": round(float(p.mean()), 3), "late_rate": round(float(t.mean()), 3), "bins": bins},
           "drift": {"method": "PSI, train+val vs test", "psi": d, "major": [c for c, v in d.items() if v > 0.25]},
           "limitation": "Offline historical comparison only; there is no live data feed to monitor."}
    (art / "monitoring.json").write_text(json.dumps(out, indent=1)); print(json.dumps({k: out[k] for k in ("calibration", "drift")}))

if __name__ == "__main__": main()
