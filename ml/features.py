"""Features available at PREDICTION TIME = order approval (before carrier handoff). No delivery/handoff actuals."""
import numpy as np, pandas as pd

NUM = ["est_days", "approval_lag_h", "freight_value", "item_value", "freight_ratio", "n_items",
       "total_weight_g", "purch_dow", "purch_month", "same_state", "seller_prior_late_rate", "seller_prior_orders", "platform_late_30d", "purch_hour"]
CAT = ["category", "seller_state", "customer_state"]
FEATURES = NUM + CAT

def seller_history(df):
    """Leak-safe seller late rate: only orders already DELIVERED before this order's approval time."""
    prior_rate = np.full(len(df), np.nan); prior_n = np.zeros(len(df))
    dl = df[df.delivered_ts.notna()]
    for sid, g in df.groupby("seller_id"):
        h = dl[dl.seller_id == sid].sort_values("delivered_ts")
        t = h.delivered_ts.values; cum = h.is_late.astype(float).cumsum().values
        idx = np.searchsorted(t, g.approved_ts.values, side="left")  # count delivered strictly before approval
        n = idx; late = np.where(idx > 0, cum[np.maximum(idx - 1, 0)], 0) if len(cum) else np.zeros(len(g))
        pos = df.index.get_indexer(g.index)
        prior_n[pos] = n; prior_rate[pos] = np.where(n > 0, late / np.maximum(n, 1), np.nan)
    return prior_rate, prior_n

def platform_recent_rate(df, days=30, min_n=30):
    """Platform-wide late rate over orders DELIVERED in the `days` before this order's approval (regime-shift signal, leak-safe)."""
    h = df[df.delivered_ts.notna()].sort_values("delivered_ts")
    t = h.delivered_ts.values; cum = np.concatenate([[0.0], h.is_late.astype(float).cumsum().values])
    a = df.approved_ts.values
    hi = np.searchsorted(t, a, side="left"); lo = np.searchsorted(t, a - np.timedelta64(days, "D"), side="left")
    n = hi - lo
    return np.where(n >= min_n, (cum[hi] - cum[lo]) / np.maximum(n, 1), np.nan)

def build_features(df, with_history=True):
    d = df.copy()
    X = pd.DataFrame(index=d.index)
    X["est_days"] = (d.estimated_ts - d.purchase_ts).dt.days
    X["approval_lag_h"] = (d.approved_ts - d.purchase_ts).dt.total_seconds() / 3600
    X["freight_value"] = d.freight_value; X["item_value"] = d.item_value
    X["freight_ratio"] = d.freight_value / d.item_value.replace(0, np.nan)
    X["n_items"] = d.n_items; X["total_weight_g"] = d.total_weight_g;
    X["purch_dow"] = d.purchase_ts.dt.dayofweek; X["purch_month"] = d.purchase_ts.dt.month; X["purch_hour"] = d.purchase_ts.dt.hour
    X["same_state"] = (d.seller_state.astype(str) == d.customer_state.astype(str)).astype(int)
    if with_history and "seller_prior_late_rate" not in d:
        X["seller_prior_late_rate"], X["seller_prior_orders"] = seller_history(d); X["platform_late_30d"] = platform_recent_rate(d)
    else:
        X["seller_prior_late_rate"] = d.get("seller_prior_late_rate", np.nan); X["seller_prior_orders"] = d.get("seller_prior_orders", 0); X["platform_late_30d"] = d.get("platform_late_30d", np.nan)
    for c in CAT:
        X[c] = d[c].astype(str)
    return X[FEATURES]
