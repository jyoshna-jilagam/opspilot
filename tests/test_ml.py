import pandas as pd
from app import analytics
from ml.features import build_features, FEATURES
from ml.anomaly_detection import detect_anomalies

def _df():
    from sqlalchemy import create_engine; from app.config import BASE
    return analytics.load_orders(create_engine(f"sqlite:///{(BASE/'data'/'opspilot.db').as_posix()}"))
def test_kpi_math():
    df = _df(); k = analytics.kpis(df); ok = df[df.status != "canceled"]
    assert abs(k["gmv"] - ok.item_value.sum()) < 0.01 and abs(k["aov"] - k["gmv"] / len(ok)) < 0.01
def test_kpis_empty():
    assert analytics.kpis(_df().iloc[0:0])["empty"]
def test_no_leakage_columns():
    banned = {"delivered_ts", "carrier_ts", "is_late", "delivery_days", "handoff_days", "status"}
    assert not banned & set(FEATURES)
def test_seller_history_is_leak_safe():
    from sqlalchemy import create_engine; from app.config import BASE
    df = pd.read_sql("select * from orders", create_engine(f"sqlite:///{(BASE/'data'/'opspilot.db').as_posix()}"),
                     parse_dates=["purchase_ts", "approved_ts", "carrier_ts", "delivered_ts", "estimated_ts"]).sort_values("purchase_ts").reset_index(drop=True); X = build_features(df)
    sid = df.seller_id.value_counts().index[3]; i = df.index[df.seller_id == sid][40]  # recompute by brute force
    prior = df[(df.seller_id == df.seller_id[i]) & (df.delivered_ts < df.approved_ts[i])]
    exp = prior.is_late.astype(float).mean() if len(prior) else float("nan")
    got = X.seller_prior_late_rate[i]; assert (pd.isna(exp) and pd.isna(got)) or abs(exp - got) < 1e-9
def test_anomalies_shape():
    a = detect_anomalies(_df()); assert a and {"anomaly_score", "status", "explanation", "metrics"} <= set(a[0]) and a[0]["anomaly_score"] >= a[-1]["anomaly_score"]
