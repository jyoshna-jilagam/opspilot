"""Olist raw CSVs -> cleaned, joined 'orders' table in SQLite + processed CSV. Run: python -m ml.prepare_data"""
import logging
import pandas as pd
from app.config import BASE, get_config
from app.models import make_engine

log = logging.getLogger("prepare")
RAW, PROC = BASE/"data"/"raw", BASE/"data"/"processed"
DATES = ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
         "order_delivered_customer_date", "order_estimated_delivery_date"]

def build(raw=RAW):
    o = pd.read_csv(raw/"olist_orders_dataset.csv"); it = pd.read_csv(raw/"olist_order_items_dataset.csv")
    p = pd.read_csv(raw/"olist_products_dataset.csv"); s = pd.read_csv(raw/"olist_sellers_dataset.csv")
    c = pd.read_csv(raw/"olist_customers_dataset.csv")
    tr = pd.read_csv(raw/"product_category_name_translation.csv", encoding="utf-8-sig")
    report = {"raw_orders": len(o), "duplicate_orders": int(o.order_id.duplicated().sum()),
              "nulls": o.isna().sum()[lambda x: x > 0].to_dict(), "status_counts": o.order_status.value_counts().to_dict()}
    o = o.drop_duplicates("order_id")
    for col in DATES:
        o[col] = pd.to_datetime(o[col], errors="coerce")
    p = p.merge(tr, on="product_category_name", how="left")
    p["category"] = p.product_category_name_english.fillna(p.product_category_name).fillna("unknown")
    it = it.drop_duplicates(["order_id", "order_item_id"]).merge(p[["product_id", "category", "product_weight_g"]], on="product_id", how="left")
    it["category"] = it.category.fillna("unknown")
    it = it.sort_values(["order_id", "order_item_id"])
    report["multi_seller_orders"] = int((it.groupby("order_id").seller_id.nunique() > 1).sum())
    agg = it.groupby("order_id").agg(seller_id=("seller_id", "first"), n_items=("order_item_id", "count"), item_value=("price", "sum"),
            freight_value=("freight_value", "sum"), total_weight_g=("product_weight_g", "sum"), category=("category", "first")).reset_index()
    d = o.merge(agg, on="order_id", how="inner")  # orders without items are dropped (no value/seller)
    report["orders_without_items_dropped"] = len(o) - len(d)
    d = d.merge(s[["seller_id", "seller_state"]], on="seller_id", how="left").merge(c[["customer_id", "customer_state"]], on="customer_id", how="left")
    d = d.rename(columns={"order_purchase_timestamp": "purchase_ts", "order_approved_at": "approved_ts", "order_delivered_carrier_date": "carrier_ts",
        "order_delivered_customer_date": "delivered_ts", "order_estimated_delivery_date": "estimated_ts", "order_status": "status"})
    d["approved_ts"] = d.approved_ts.fillna(d.purchase_ts)
    early = d.purchase_ts < "2017-01-01"  # 2016 is very sparse (few hundred orders); excluded from analysis/modelling
    report["dropped_before_2017"] = int(early.sum()); d = d[~early]
    bad = d.delivered_ts.notna() & (d.delivered_ts < d.purchase_ts)  # impossible timestamps
    report["dropped_delivered_before_purchase"] = int(bad.sum()); d = d[~bad]
    d["delivery_days"] = (d.delivered_ts - d.purchase_ts).dt.days
    d["handoff_days"] = (d.carrier_ts - d.approved_ts).dt.days
    # late = delivered calendar date after estimated calendar date (delivered orders only)
    d["is_late"] = (d.delivered_ts.dt.normalize() > d.estimated_ts.dt.normalize()).astype("float")
    d.loc[d.delivered_ts.isna(), "is_late"] = float("nan")
    d["month"] = d.purchase_ts.dt.to_period("M").astype(str)
    report.update(clean_orders=len(d), delivered=int(d.delivered_ts.notna().sum()), date_range=[str(d.purchase_ts.min().date()), str(d.purchase_ts.max().date())])
    return d.sort_values("purchase_ts").reset_index(drop=True), s, p, report

def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    d, s, p, report = build()
    PROC.mkdir(parents=True, exist_ok=True)
    d.to_csv(PROC/"orders_clean.csv", index=False)
    eng = make_engine(get_config()["DATABASE_URL"])
    d.to_sql("orders", eng, if_exists="replace", index=False, chunksize=10000)
    s.to_sql("sellers", eng, if_exists="replace", index=False)
    p[["product_id", "category", "product_weight_g"]].to_sql("products", eng, if_exists="replace", index=False)
    for k, v in report.items():
        log.info("%s: %s", k, v)
    log.info("Saved data/opspilot.db and data/processed/orders_clean.csv")

if __name__ == "__main__":
    main()
