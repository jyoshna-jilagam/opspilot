"""Deterministic multi-step seller investigation over a fixed tool registry. Creates a PROPOSAL only."""
import json, re
import pandas as pd
from . import analytics, ml_service, audit
from .models import Investigation, Action, ActionHistory, now
from .rag import cite

HEX = re.compile(r"\b[0-9a-f]{8,32}\b", re.I)
EVIDENCE_QUERIES = ("seller refuse to take back goods delivered late from stated delivery schedule refund",
                    "delivery is delayed verify carrier scan contact seller or carrier",
                    "investigate repeated patterns seller performance review order sample")

def resolve_seller(engine, message):
    """Return (seller_id, None) or (None, reason). Accepts a full id or a unique prefix of 8+ characters."""
    ids = analytics.full_orders(engine).seller_id.cat.categories
    for tok in HEX.findall(message.lower()):
        m = [s for s in ids if s.startswith(tok)]
        if len(m) == 1: return m[0], None
        if len(m) > 1: return None, f"'{tok}' matches {len(m)} sellers; give more characters."
    return None, "No known seller id found in the question."

def tool_kpis(ctx, sid):
    df = analytics.load_orders(ctx["engine"]); s = df[df.seller_id == sid]
    k, base = analytics.kpis(s), analytics.kpis(df)
    dl = s[s.delivered_ts.notna()]; adl = df[df.delivered_ts.notna()]
    late = dl[dl.is_late.astype(float) == 1]; ontime = dl[dl.is_late.astype(float) == 0]
    mean = lambda x: None if x.dropna().empty else round(float(x.mean()), 2)
    monthly = dl.assign(late=dl.is_late.astype(float)).groupby("month", observed=True).late.agg(["size", "mean"]).tail(6)
    return {"orders": k["total_orders"], "delivered": len(dl), "late_orders": len(late), "late_pct": k["late_delivery_pct"],
            "platform_late_pct": base["late_delivery_pct"], "avg_delivery_days": k["avg_delivery_days"], "platform_avg_delivery_days": base["avg_delivery_days"],
            "avg_handoff_days": mean(dl.handoff_days), "platform_avg_handoff_days": mean(adl.handoff_days),
            "late_orders_handoff_days": mean(late.handoff_days), "ontime_orders_handoff_days": mean(ontime.handoff_days),
            "last_months": [{"month": str(m), "delivered": int(r["size"]), "late_pct": round(float(r["mean"]) * 100, 1)} for m, r in monthly.iterrows()],
            "data_range": [str(s.purchase_ts.min().date()), str(s.purchase_ts.max().date())]}

def tool_risk(ctx, sid, n=50):
    art = ctx["cfg"]["ARTIFACT_DIR"]; model, info = ml_service.load_artifacts(art)
    df = analytics.full_orders(ctx["engine"]); s = df[df.seller_id == sid].sort_values("purchase_ts").tail(n)
    X = ml_service.features_for(ctx["engine"], art, list(s.order_id))
    p = model.predict_proba(X)[:, 1]; sh = ml_service.shap_contributions(model, X)
    test_start = pd.Timestamp(info["split"]["test"][0])
    drivers = [] if sh is None else [{"feature": f, "mean_log_odds": round(float(v), 3)} for f, v in sh.mean().sort_values(ascending=False).head(3).items() if v > 0]
    return {"mode": "replay on historical orders (not live open orders)", "scored": len(X), "flagged_high": int((p >= info["threshold"]).sum()),
            "mean_score": round(float(p.mean()), 3), "in_training_period": int((s.purchase_ts < test_start).sum()),
            "drivers": drivers, "model_version": ml_service.model_version(art)}

def tool_anomaly(ctx, sid):
    hit = next((a for a in ml_service.anomalies(analytics.load_orders(ctx["engine"])) if a["seller_id"] == sid), None)
    return hit or {"status": "not assessed", "explanation": "Fewer than 10 orders or missing metrics."}

def tool_evidence(ctx, sid):
    seen, out = set(), []
    for q in EVIDENCE_QUERIES:
        for c in ctx["rag"].search(q, k=2):
            key = (c["source"], c["chunk_id"])
            if key not in seen:
                seen.add(key)
                out.append({"citation": cite(c), "kind": c["kind"], "text": c["text"][:500], "note": c.get("note")})
    return out

TOOLS = {"seller_kpis": tool_kpis, "delivery_risk": tool_risk, "anomaly_check": tool_anomaly, "policy_evidence": tool_evidence}

def recommend(k, risk, an):
    recs = []
    if not k["delivered"] or k["delivered"] < 30:
        return "Low", ["Sample is under 30 delivered orders: monitor, and do not act on the seller from this evidence alone."]
    ratio = k["late_pct"] / k["platform_late_pct"] if k["platform_late_pct"] else 0
    priority = "High" if ratio >= 2 else "Medium" if ratio >= 1.2 else "Low"
    h, ph = k["avg_handoff_days"], k["platform_avg_handoff_days"]
    if h is not None and ph and h > ph * 1.25:
        recs.append(f"Review dispatch with the seller: average carrier handoff is {h} days against {ph} platform-wide.")
    elif ratio >= 1.2:
        recs.append("Handoff time is not far above average: check carrier scans and routes for the late orders.")
    if risk and risk["flagged_high"]: recs.append("Have an operations coordinator review new orders that the model flags as High.")
    if an["status"] == "anomalous": recs.append("Manually verify the unusual metrics before any escalation.")
    if not recs: recs.append("Late rate is close to or below the platform level: keep monitoring; no intervention indicated.")
    return priority, recs

def run(ctx, question):
    sid, why = resolve_seller(ctx["engine"], question)
    if not sid: return {"error": why}
    results, failures, steps = {}, [], []
    for name, fn in TOOLS.items():
        try: results[name] = fn(ctx, sid); steps.append({"tool": name, "ok": True})
        except ml_service.ModelNotAvailable as e:
            results[name] = None; failures.append(str(e)); steps.append({"tool": name, "ok": False})
    k, risk, an, ev = (results[n] for n in TOOLS)
    priority, recs = recommend(k, risk, an)
    unknowns = ["Root cause: the data has no carrier identity, scan events, stock or staffing records.",
                "Force majeure status of late orders.", "Current status: the data is historical Brazilian (Olist) data, not live.",
                "Legal applicability: Indian documents are reference material for a simulated scenario, not a finding about this seller."] + failures
    if not any(e["kind"] == "sample_policy" for e in ev): unknowns.append("No internal operations policy was retrieved.")
    report = {"seller_id": sid, "objective": "Explain delivery delays and propose an operational action",
              "observed_facts": k, "ml_predictions": risk, "anomaly_signal": an, "document_evidence": ev,
              "recommendations": {"generated_by": "rule-based logic (no LLM)", "priority": priority, "items": recs},
              "unknowns": unknowns, "steps": steps,
              "proposed_action": {"title": f"Delivery review for seller {sid[:8]}", "priority": priority, "description": " ".join(recs)[:2000]}}
    with ctx["sessions"]() as s:
        row = Investigation(question=question[:500], seller_id=sid, report=json.dumps(report)); s.add(row); s.commit(); iid = row.id
    audit.event(ctx["sessions"], "investigation_created", id=iid, seller=sid)
    return {"investigation_id": iid, "status": "pending", **report}

def decide(sessions, iid, decision, approver):
    """One-time human decision. The status update is conditional so two requests cannot both succeed."""
    with sessions() as s:
        row = s.get(Investigation, iid)
        if not row: return None, 404
        status = "approved" if decision == "approve" else "rejected"
        changed = s.query(Investigation).filter_by(id=iid, status="pending").update({"status": status, "decided_by": approver, "decided_at": now()})
        if not changed: return None, 409
        action = None
        if status == "approved":
            p = json.loads(row.report)["proposed_action"]
            action = Action(source="investigation", **p); s.add(action); s.flush()
            s.add(ActionHistory(action_id=action.id, event=f"Created (Open) from investigation #{iid}, approved by {approver}"))
            s.query(Investigation).filter_by(id=iid).update({"action_id": action.id})
        s.commit(); aid = action.id if action else None
    audit.event(sessions, f"investigation_{status}", id=iid, by=approver, action_id=aid)
    return {"investigation_id": iid, "status": status, "action_id": aid}, 200

def summary(r):
    k, m = r["observed_facts"], r["ml_predictions"]
    t = (f"Investigation #{r['investigation_id']} for seller {r['seller_id']}\n\nOBSERVED: {k['late_orders']} of {k['delivered']} delivered orders late "
         f"({k['late_pct']}% vs {k['platform_late_pct']}% platform). Handoff {k['avg_handoff_days']} days vs {k['platform_avg_handoff_days']}.\n\n")
    t += (f"ML (replay, not causal): {m['flagged_high']} of {m['scored']} recent orders scored High; {m['in_training_period']} of those scored were in the training period.\n" if m else "ML: unavailable.\n")
    t += f"Anomaly check: {r['anomaly_signal']['status']}.\n\nDOCUMENTS:\n" + "\n".join(f"- {e['citation']}" for e in r["document_evidence"][:4])
    t += f"\n\nRECOMMENDED ({r['recommendations']['priority']}, rule-based):\n" + "\n".join(f"- {x}" for x in r["recommendations"]["items"])
    return t + "\n\nUNKNOWN:\n" + "\n".join(f"- {u}" for u in r["unknowns"][:3])
