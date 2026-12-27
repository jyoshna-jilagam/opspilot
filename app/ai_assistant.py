"""One controlled assistant. Intent router -> whitelisted tools -> grounded answer. LLM is optional (only rephrases tool output)."""
import json, logging, re, urllib.request
from . import analytics, ml_service, investigation
from .rag import cite

log = logging.getLogger(__name__)
ORDER_RE = re.compile(r"\b[0-9a-f]{32}\b", re.I)

def _tools(ctx):
    eng, cfg, rag = ctx["engine"], ctx["cfg"], ctx["rag"]
    load = lambda: analytics.load_orders(eng)
    return {
        "get_business_kpis": lambda: analytics.kpis(load()),
        "get_delivery_metrics": lambda: analytics.delivery_metrics(load()),
        "predict_delivery_risk": lambda order_id: ml_service.predict_order(eng, cfg["ARTIFACT_DIR"], order_id.lower()),
        "detect_anomalies": lambda: ml_service.anomalies(load(), top=5),
        "search_business_docs": lambda query: rag.search(query),
    }

def _llm_rephrase(cfg, question, facts):
    if not cfg.get("LLM_API_KEY"): return None, None
    body = json.dumps({"model": cfg["LLM_MODEL"], "messages": [
        {"role": "system", "content": "Answer ONLY from the provided FACTS. Never invent numbers. If facts are insufficient say so. Be concise."},
        {"role": "user", "content": f"Question: {question}\nFACTS: {json.dumps(facts, default=str)[:6000]}"}]}).encode()
    req = urllib.request.Request(cfg["LLM_BASE_URL"].rstrip("/") + "/chat/completions", body,
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {cfg['LLM_API_KEY']}"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"], None
    except Exception as e:
        log.warning("LLM unavailable: %s", e)
        return None, f"LLM provider unavailable ({type(e).__name__}); showing deterministic answer."

def chat(message, ctx):
    q = message.lower(); t = _tools(ctx); used, facts, source, text, proposed = [], None, "unavailable", "", None
    try:
        if "seller" in q and investigation.HEX.search(q):
            r = investigation.run(ctx, message)
            if "error" in r: return _resp(r["error"], "unavailable", [], None, None, None)
            out = _resp(investigation.summary(r), "investigation", list(investigation.TOOLS), r, None, None)
            out["investigation_id"] = r["investigation_id"]; out["requires_confirmation"] = True
            return out          # never sent to an external LLM: the sections must stay separated
        m = ORDER_RE.search(message)
        if m or "predict" in q:
            if not m: return _resp("Please include an order id (32-character Olist order_id).", "unavailable", [], None, None, None)
            facts = t["predict_delivery_risk"](m.group(0)); used = ["predict_delivery_risk"]; source = "ml_model"
            f = ", ".join(f"{x['feature']}={x['value']} ({x['impact']:+.2f})" for x in facts["contributing_factors"][:3])
            text = f"Order {facts['order_id']}: {facts['risk_probability']:.0%} late risk -> **{facts['risk_category']}**. Top factors: {f}. This is a prioritisation signal, not a guarantee."
        elif any(w in q for w in ("policy", "procedure", "guideline", "rule", "what should we do when", "says", "law", "legal", "nist", "consumer", "grievance", "refund", "complaint", "e-commerce", "trustworth", "framework")):
            facts = t["search_business_docs"](message); used = ["search_business_docs"]; source = "policy_documents" if facts else "unavailable"
            text = "\n".join(f"- {c['text'][:400]} {cite(c)}" + (f" NOTE: {c['note']}" if c.get("note") else "") for c in facts) or "The indexed documents do not provide enough information to answer this."
        elif any(w in q for w in ("anomal", "unusual", "abnormal", "outlier")):
            facts = t["detect_anomalies"](); used = ["detect_anomalies"]; source = "business_data"
            text = "Flagged sellers (unusual != fraud):\n" + "\n".join(f"- {a['seller_id']} (score {a['anomaly_score']}): {a['explanation']}" for a in facts if a["status"] == "anomalous")
        elif any(w in q for w in ("seller", "categor")) and any(w in q for w in ("delay", "late", "perform", "worst", "poor")):
            facts = t["get_delivery_metrics"](); used = ["get_delivery_metrics"]; source = "business_data"
            key, lab = ("worst_categories", "categories") if "categor" in q else ("worst_sellers", "sellers")
            text = f"Highest late-delivery {lab} (min 30 delivered orders):\n" + "\n".join(f"- {r[list(r)[0]]}: {r['late_pct']}% late over {r['orders']} orders" for r in facts[key])
        elif any(w in q for w in ("late", "kpi", "revenue", "gmv", "orders", "delivery rate", "freight", "average")):
            facts = t["get_business_kpis"](); used = ["get_business_kpis"]; source = "business_data"
            text = (f"Orders: {facts['total_orders']:,}; GMV (revenue proxy): {facts['gmv']:,}; AOV: {facts['aov']}; late delivery rate: {facts['late_delivery_pct']}%; "
                    f"avg delivery days: {facts['avg_delivery_days']}; freight/GMV: {facts['freight_ratio_pct']}%.")
        elif any(w in q for w in ("investigate", "recommend", "should", "focus", "priorit")):
            d, a = t["get_delivery_metrics"](), t["detect_anomalies"](); used = ["get_delivery_metrics", "detect_anomalies"]; facts = {"delivery": d, "anomalies": a}
            source = "business_data+general_suggestion"; flagged = [x["seller_id"] for x in a if x["status"] == "anomalous"][:3]
            text = (f"Suggested investigation (general suggestion based on data): 1) review top late sellers {[r['seller_id'] for r in d['worst_sellers'][:3]]}; "
                    f"2) check anomalous sellers {flagged}; 3) review worst category {d['worst_categories'][0]['category']}.")
            proposed = {"title": "Investigate top late-delivery sellers", "description": text, "priority": "High", "source": "assistant"}
        else:
            return _resp("I can't answer that from available data/policies. Try asking about KPIs, late sellers/categories, anomalies, an order id risk, or delivery policy.", "unavailable", [], None, None, None)
    except ml_service.OrderNotFound as e:
        return _resp(str(e), "unavailable", used, None, None, None)
    except ml_service.ModelNotAvailable as e:
        return _resp(str(e), "unavailable", used, None, None, None)
    llm, warn = _llm_rephrase(ctx["cfg"], message, facts)
    return _resp(llm or text, source, used, facts, warn, proposed, llm is not None)

def _resp(answer, source, tools, data, warning, proposed, llm_used=False):
    return {"answer": answer, "source_type": source, "tools_used": tools, "data": data, "warning": warning,
            "proposed_action": proposed, "requires_confirmation": proposed is not None, "llm_used": llm_used}
