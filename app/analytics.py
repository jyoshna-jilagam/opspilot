import pandas as pd
NOT_SOLD = ("canceled", "unavailable")
DATES = ["purchase_ts", "approved_ts", "carrier_ts", "delivered_ts", "estimated_ts"]

_cache = {}

def full_orders(engine):
    key = str(engine.url)
    if key not in _cache:
        cols = "order_id,seller_id,status,purchase_ts,delivered_ts,is_late,item_value,freight_value,category,seller_state,delivery_days,handoff_days,month"
        df = pd.read_sql(f"select {cols} from orders", engine, parse_dates=["purchase_ts", "delivered_ts"])
        for c in ("seller_id", "category", "seller_state", "status", "month"):
            df[c] = df[c].astype("category")
        for c in ("item_value", "freight_value"):
            df[c] = df[c].astype("float32")
        _cache[key] = df
    return _cache[key]

def load_orders(engine, start=None, end=None, category=None, state=None):
    df = full_orders(engine)
    if start: df = df[df.purchase_ts >= pd.Timestamp(start)]
    if end: df = df[df.purchase_ts < pd.Timestamp(end) + pd.Timedelta(days=1)]
    if category: df = df[df.category == category]
    if state: df = df[df.seller_state == state]
    return df.reset_index(drop=True)

def _records(df):
    """DataFrame -> list of dicts with NaN replaced by None (NaN is not valid JSON)."""
    return df.astype(object).where(df.notna(), None).to_dict("records")

def _r(x, n=2):
    return None if pd.isna(x) else round(float(x), n)

def kpis(df):
    """Definitions: GMV = sum(item price) of non-canceled orders (revenue PROXY, excl. freight, not company revenue);
    AOV = GMV / non-canceled orders; late_rate = late delivered / delivered; freight_ratio = freight / GMV."""
    if df.empty:
        return {"total_orders": 0, "gmv": 0, "aov": None, "late_delivery_pct": None, "avg_delivery_days": None,
                "freight_total": 0, "freight_ratio_pct": None, "canceled_pct": None, "empty": True}
    ok = df[~df.status.isin(NOT_SOLD)]; dl = df[df.delivered_ts.notna()]
    gmv = ok.item_value.sum()
    return {"total_orders": int(len(df)), "gmv": _r(gmv), "aov": _r(gmv / len(ok)) if len(ok) else None,
            "late_delivery_pct": _r(dl.is_late.astype(float).mean() * 100) if len(dl) else None,
            "avg_delivery_days": _r(dl.delivery_days.mean()), "freight_total": _r(ok.freight_value.sum()),
            "freight_ratio_pct": _r(ok.freight_value.sum() / gmv * 100) if gmv else None,
            "canceled_pct": _r(df.status.isin(NOT_SOLD).mean() * 100), "empty": False}

def delivery_metrics(df, top=5):
    dl = df[df.delivered_ts.notna()].copy()
    if dl.empty: return {"empty": True}
    dl["late"] = dl.is_late.astype(float)
    sel = lambda col: (dl.groupby(col).agg(orders=("late", "size"), late_pct=("late", lambda s: s.mean() * 100), avg_days=("delivery_days", "mean"))
                       .query("orders >= 30").sort_values("late_pct", ascending=False).head(top).round(2).reset_index().to_dict("records"))
    return {"empty": False, "late_pct": _r(dl.late.mean() * 100), "worst_sellers": sel("seller_id"), "worst_categories": sel("category")}

def trends(df):
    if df.empty: return {"empty": True}
    ok = df[~df.status.isin(NOT_SOLD)]; dl = df[df.delivered_ts.notna()].copy(); dl["late"] = dl.is_late.astype(float)
    monthly = df.groupby("month").size().rename("orders").to_frame().join(ok.groupby("month").item_value.sum().rename("gmv")) \
        .join(dl.groupby("month").late.mean().mul(100).rename("late_pct")).join(ok.groupby("month").freight_value.sum().rename("freight")).round(2).reset_index()
    cat = ok.groupby("category").agg(gmv=("item_value", "sum"), orders=("order_id", "count"), freight=("freight_value", "sum")).round(2) \
        .join(dl.groupby("category").late.mean().mul(100).round(2).rename("late_pct")).sort_values("gmv", ascending=False).reset_index()
    sel = dl.groupby("seller_id").agg(orders=("late", "size"), late_pct=("late", lambda s: s.mean() * 100), avg_days=("delivery_days", "mean")).query("orders >= 30") \
        .sort_values("late_pct", ascending=False).head(15).round(2).reset_index()
    return {"empty": False, "monthly": _records(monthly), "categories": _records(cat), "sellers": _records(sel),
            "delivery_days": dl.delivery_days.dropna().astype(int).tolist(),
            "filters": {"categories": sorted(df.category.dropna().unique().tolist()), "states": sorted(df.seller_state.dropna().unique().tolist())}}
