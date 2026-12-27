import hashlib, json, logging
from datetime import datetime, timezone
from pathlib import Path
import joblib, pandas as pd
from ml.features import build_features, NUM, CAT
from ml.anomaly_detection import detect_anomalies as _detect

log = logging.getLogger(__name__)
class ModelNotAvailable(Exception): ...
class OrderNotFound(Exception): ...
_cache = {}

def model_file(d):
    """Prefer XGBoost's native format: pickled boosters are not reliably portable between machines."""
    native = Path(d) / "delivery_booster.ubj"
    return native if native.exists() else Path(d) / "delivery_model.joblib"

def _read_model(d):
    f = model_file(d)
    if f.suffix != ".ubj": return joblib.load(f)
    from sklearn.pipeline import Pipeline
    from xgboost import XGBClassifier
    clf = XGBClassifier(); clf.load_model(f)
    return Pipeline([("pre", joblib.load(d / "delivery_preprocessor.joblib")), ("clf", clf)])

def load_artifacts(artifact_dir):
    key = str(artifact_dir)
    if key not in _cache:
        d = Path(artifact_dir)
        if not model_file(d).exists() or not (d/"model_metrics.json").exists():
            raise ModelNotAvailable("Model artifacts missing. Run: python -m ml.train_delivery")
        try:
            _cache[key] = (_read_model(d), json.loads((d/"model_metrics.json").read_text()))
        except Exception as e:  # e.g. scikit-learn/xgboost version mismatch with the pickled model
            log.error("Could not load model artifacts: %s", e)
            raise ModelNotAvailable("Model artifacts could not be loaded (library version mismatch?). Run: python -m ml.train_delivery")
    return _cache[key]

def model_metrics(artifact_dir):
    return load_artifacts(artifact_dir)[1]

def risk_category(p, thr):
    return "High" if p >= thr else "Medium" if p >= thr * 0.75 else "Low"

_feat = {}

def _order_features(engine, order_id, artifact_dir=None):
    """Point-in-time features per order. Loaded from artifacts/order_features.joblib (written at training time);
    falls back to computing from the DB (slow, ~20s) if that file is missing."""
    key = (str(engine.url), str(artifact_dir))
    if key not in _feat:
        f = Path(artifact_dir) / "order_features.joblib" if artifact_dir else None
        if f is not None and f.exists():
            _feat[key] = joblib.load(f)
        else:
            cols = ["order_id", "seller_id", "purchase_ts", "approved_ts", "delivered_ts", "estimated_ts", "is_late", "freight_value", "item_value", "n_items", "total_weight_g", "seller_state", "customer_state", "category"]
            df = pd.read_sql(f"select {','.join(cols)} from orders", engine, parse_dates=["purchase_ts", "approved_ts", "delivered_ts", "estimated_ts"]).sort_values("purchase_ts").reset_index(drop=True)
            if df.empty:
                raise OrderNotFound("No orders in database")
            X = build_features(df); X.index = df.order_id.values; _feat[key] = X
    X = _feat[key]
    if order_id not in X.index:
        raise OrderNotFound(f"Order '{order_id}' not found")
    return X.loc[[order_id]]

_ver = {}
def model_version(artifact_dir):
    k = str(artifact_dir)
    if k not in _ver:
        _ver[k] = hashlib.sha256(model_file(artifact_dir).read_bytes()).hexdigest()[:12]
    return _ver[k]

def shap_contributions(model, X):
    """XGBoost's built-in TreeSHAP (log-odds), one-hot columns summed back to source features. None for other models."""
    clf, pre = model.named_steps["clf"], model.named_steps["pre"]
    if not hasattr(clf, "get_booster"): return None
    import xgboost as xgb
    Z = pre.transform(X)
    c = clf.get_booster().predict(xgb.DMatrix(Z), pred_contribs=True)[:, :-1]
    names = pre.get_feature_names_out()
    cols = {f: [i for i, n in enumerate(names) if n == f"num__{f}" or n.startswith(f"cat__{f}_")] for f in NUM + CAT}
    return pd.DataFrame({f: c[:, i].sum(axis=1) for f, i in cols.items()}, index=X.index)

def features_for(engine, artifact_dir, order_ids):
    _order_features(engine, order_ids[0], artifact_dir)   # fills the cache
    X = _feat[(str(engine.url), str(artifact_dir))]
    return X.loc[X.index.intersection(order_ids)]

def predict_order(engine, artifact_dir, order_id):
    model, info = load_artifacts(artifact_dir)
    x = _order_features(engine, order_id, artifact_dir); thr = info["threshold"]
    p = float(model.predict_proba(x)[0, 1])
    factors = []
    for c in NUM + CAT:  # occlusion: swap one feature for its reference value, measure probability change
        x2 = x.copy(); x2[c] = info["reference"][c]
        delta = p - float(model.predict_proba(x2)[0, 1])
        factors.append({"feature": c, "value": x[c].iloc[0] if c in CAT else (None if pd.isna(x[c].iloc[0]) else round(float(x[c].iloc[0]), 2)),
                        "impact": round(delta, 4)})
    factors = sorted(factors, key=lambda f: -abs(f["impact"]))[:4]
    sh = shap_contributions(model, x)
    shap = [] if sh is None else [{"feature": f, "contribution_log_odds": round(float(val), 4)}
                                  for f, val in sorted(sh.iloc[0].items(), key=lambda kv: -abs(kv[1]))[:5]]
    return {"shap_factors": shap, "model_version": model_version(artifact_dir),
            "predicted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "explanation_caveat": "Contributions describe the model's score, not causes of lateness. The score is not a calibrated probability.",
            "order_id": order_id, "risk_probability": round(p, 4), "risk_category": risk_category(p, thr), "threshold": thr,
            "model": info["selected_model"], "contributing_factors": factors,
            "note": "Prioritisation signal, not a guarantee. Model has modest discriminative power (see /api/ml/model-metrics)."}

def anomalies(df, top=None):
    return _detect(df, top=top)
