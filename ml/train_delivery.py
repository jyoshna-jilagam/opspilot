"""Train delivery-delay models. Target: delivered_ts > estimated_ts (1=late). Prediction time: order approval.
Chronological split 60/20/20 by purchase time. Run: python -m ml.train_delivery"""
import json, logging
import joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, precision_recall_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from app.config import BASE, get_config
from ml.features import NUM, CAT, build_features

log = logging.getLogger("train")

def pipe(model):
    pre = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM),
                             ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CAT)])
    return Pipeline([("pre", pre), ("clf", model)])

def metrics(y, p, thr):
    yh = (p >= thr).astype(int)
    k = max(1, int(len(p) * 0.10)); top = np.argsort(-np.asarray(p))[:k]; yv = np.asarray(y)  # capacity view: review the riskiest 10%
    cap = {"precision_top10pct": float(yv[top].mean()), "recall_top10pct": float(yv[top].sum() / max(yv.sum(), 1)), "lift_top10pct": float(yv[top].mean() / max(yv.mean(), 1e-9))}
    return cap | {"accuracy": accuracy_score(y, yh), "precision": precision_score(y, yh, zero_division=0), "recall": recall_score(y, yh),
            "f1": f1_score(y, yh), "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p), "threshold": float(thr)}

def best_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    ok = rc[:-1] >= 0.5  # ops capacity rule: catch >=50% of late orders, then maximise precision
    return float(th[ok][pr[:-1][ok].argmax()]) if ok.any() else float(th[0])

def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    df = pd.read_csv(BASE/"data"/"processed"/"orders_clean.csv", parse_dates=["purchase_ts", "approved_ts", "carrier_ts", "delivered_ts", "estimated_ts"])
    df = df.sort_values("purchase_ts").reset_index(drop=True)
    X = build_features(df); y = df.is_late
    art = BASE/"ml"/"artifacts"; art.mkdir(exist_ok=True)
    joblib.dump(X.set_axis(df.order_id.values), art/"order_features.joblib", compress=3)  # serving-time lookup (leak-safe, point-in-time features)
    m = y.notna(); X, y, df = X[m].reset_index(drop=True), y[m].astype(int).reset_index(drop=True), df[m].reset_index(drop=True)
    n = len(X); a, b = int(n * .6), int(n * .8)
    Xtr, Xva, Xte, ytr, yva, yte = X[:a], X[a:b], X[b:], y[:a], y[a:b], y[b:]
    info = {"target": "is_late = delivered date > estimated date", "prediction_time": "order approval (before carrier handoff)",
            "split": {"train": [str(df.purchase_ts[0].date()), str(df.purchase_ts[a-1].date()), a], "val": [str(df.purchase_ts[a].date()), str(df.purchase_ts[b-1].date()), b-a],
                      "test": [str(df.purchase_ts[b].date()), str(df.purchase_ts[n-1].date()), n-b]},
            "late_rate": {"train": float(ytr.mean()), "val": float(yva.mean()), "test": float(yte.mean())}, "models": {}}
    cands = {"logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
             "random_forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=30, max_depth=14, class_weight="balanced_subsample", n_jobs=-1, random_state=42)}
    try:
        from xgboost import XGBClassifier
        cands["xgboost"] = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                         scale_pos_weight=float((1 - ytr.mean()) / ytr.mean()), tree_method="hist", n_jobs=-1, random_state=42, eval_metric="logloss")
    except ImportError:
        log.info("xgboost not installed; skipping")
    fitted, val_pr = {}, {}
    for name, mdl in cands.items():
        p = pipe(mdl).fit(Xtr, ytr); fitted[name] = p
        pv = p.predict_proba(Xva)[:, 1]; thr = best_threshold(yva, pv)
        val_pr[name] = average_precision_score(yva, pv)
        info["models"][name] = {"val": metrics(yva, pv, thr), "test": metrics(yte, p.predict_proba(Xte)[:, 1], thr)}
        log.info("%s val=%s", name, {k: round(v, 3) for k, v in info["models"][name]["val"].items()})
        log.info("%s test=%s", name, {k: round(v, 3) for k, v in info["models"][name]["test"].items()})
    best = max(val_pr, key=val_pr.get); info["selected_model"] = best; info["threshold"] = info["models"][best]["val"]["threshold"]
    info["selection_rule"] = "highest validation PR-AUC; threshold = highest-precision point with validation recall >= 0.5"
    final = pipe(cands[best]).fit(pd.concat([Xtr, Xva]), pd.concat([ytr, yva]))  # refit on train+val, test untouched
    info["reference"] = {c: float(pd.concat([Xtr, Xva])[c].median()) for c in NUM} | {c: pd.concat([Xtr, Xva])[c].mode()[0] for c in CAT}
    joblib.dump(final, art/"delivery_model.joblib")
    from scripts.export_model import export
    export(final, art)
    (art/"model_metrics.json").write_text(json.dumps(info, indent=2, default=float))
    log.info("Selected %s threshold=%.3f. Saved artifacts.", best, info["threshold"])

if __name__ == "__main__":
    main()
