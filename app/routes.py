import logging
from flask import Blueprint, current_app as app, jsonify, render_template, request
from sqlalchemy import text
from . import analytics, ai_assistant, ml_service
from .models import Action, ActionHistory, STATUSES, PRIORITIES, now

MAX_ACTIONS = 500
bp = Blueprint("main", __name__)
log = logging.getLogger(__name__)

def err(msg, code): return jsonify({"error": msg}), code
def _filters(): return {k: request.args.get(k) or None for k in ("start", "end", "category", "state")}

@bp.errorhandler(Exception)
def unhandled(e):
    from werkzeug.exceptions import HTTPException
    if isinstance(e, HTTPException): return err(e.description, e.code)
    log.exception("Unhandled error"); return err("Internal server error", 500)

# ---- pages
for _p, _t in {"/": "dashboard", "/analytics": "analytics", "/intelligence": "intelligence", "/assistant": "assistant", "/actions-page": "actions"}.items():
    bp.add_url_rule(_p, _t, (lambda t: lambda: render_template(f"{t}.html", page=t))(_t))

@bp.get("/api/health")
def health():
    try:
        with app.config["ENGINE"].connect() as c: n = c.execute(text("select count(*) from orders")).scalar()
        db = "ok"
    except Exception as e:
        log.error("DB error: %s", e); return jsonify({"status": "degraded", "database": "unavailable"}), 503
    try: ml_service.load_artifacts(app.config["CFG"]["ARTIFACT_DIR"]); model = "loaded"
    except ml_service.ModelNotAvailable: model = "missing"
    return jsonify({"status": "ok", "database": db, "orders": n, "model": model, "rag_backend": app.config["RAG"].backend, "llm_configured": bool(app.config["CFG"]["LLM_API_KEY"])})

def _load():
    try: return analytics.load_orders(app.config["ENGINE"], **_filters())
    except ValueError: raise
    
@bp.get("/api/dashboard/summary")
def summary():
    try: df = _load()
    except ValueError: return err("Invalid date filter (use YYYY-MM-DD)", 400)
    except Exception: log.exception("db"); return err("Database unavailable", 503)
    return jsonify({"kpis": analytics.kpis(df), "delivery": analytics.delivery_metrics(df)})

@bp.get("/api/analytics/trends")
def trends():
    try: df = _load()
    except ValueError: return err("Invalid date filter (use YYYY-MM-DD)", 400)
    except Exception: log.exception("db"); return err("Database unavailable", 503)
    return jsonify(analytics.trends(df))

@bp.post("/api/ml/delivery/predict")
def predict():
    body = request.get_json(silent=True) or {}
    oid = str(body.get("order_id", "")).strip().lower()
    if not oid: return err("order_id is required", 400)
    try: return jsonify(ml_service.predict_order(app.config["ENGINE"], app.config["CFG"]["ARTIFACT_DIR"], oid))
    except ml_service.OrderNotFound as e: return err(str(e), 404)
    except ml_service.ModelNotAvailable as e: return err(str(e), 503)

@bp.get("/api/ml/anomalies")
def anomalies():
    try: top = int(request.args.get("top", 15))
    except ValueError: return err("top must be an integer", 400)
    df = _load()
    if df.empty: return jsonify({"anomalies": [], "note": "No data"})
    return jsonify({"anomalies": ml_service.anomalies(df, top=top), "note": "Anomaly means unusual vs peers; it does not imply fraud."})

@bp.get("/api/ml/model-metrics")
def metrics():
    try: return jsonify(ml_service.model_metrics(app.config["CFG"]["ARTIFACT_DIR"]))
    except ml_service.ModelNotAvailable as e: return err(str(e), 503)

@bp.post("/api/assistant/chat")
def chat():
    msg = str((request.get_json(silent=True) or {}).get("message", "")).strip()
    if not msg: return err("message is required", 400)
    if len(msg) > 500: return err("message too long (max 500 chars)", 400)
    return jsonify(ai_assistant.chat(msg, {"engine": app.config["ENGINE"], "cfg": app.config["CFG"], "rag": app.config["RAG"]}))

@bp.get("/api/actions")
def list_actions():
    st = request.args.get("status")
    if st and st not in STATUSES: return err(f"status must be one of {STATUSES}", 400)
    with app.config["SESSION"]() as s:
        q = s.query(Action).order_by(Action.id.desc())
        if st: q = q.filter(Action.status == st)
        return jsonify({"actions": [a.to_dict(True) for a in q.all()]})

@bp.post("/api/actions")
def create_action():
    b = request.get_json(silent=True) or {}
    title = str(b.get("title", "")).strip()
    if not title or len(title) > 200: return err("title is required (max 200 chars)", 400)
    pr = b.get("priority", "Medium")
    if pr not in PRIORITIES: return err(f"priority must be one of {PRIORITIES}", 400)
    if not b.get("confirmed"): return err("Human confirmation required: send confirmed=true", 400)
    with app.config["SESSION"]() as s:
        if s.query(Action).count() >= MAX_ACTIONS: return err("Action limit reached; resolve/clean up existing actions", 409)
        a = Action(title=title, description=str(b.get("description", ""))[:2000], priority=pr, owner=str(b.get("owner", ""))[:80], source=str(b.get("source", "manual"))[:40])
        s.add(a); s.flush(); s.add(ActionHistory(action_id=a.id, event="Created (Open)")); s.commit(); s.refresh(a)
        return jsonify(a.to_dict(True)), 201

@bp.patch("/api/actions/<int:aid>")
def update_action(aid):
    b = request.get_json(silent=True) or {}
    with app.config["SESSION"]() as s:
        a = s.get(Action, aid)
        if not a: return err("Action not found", 404)
        if "status" in b:
            if b["status"] not in STATUSES: return err(f"status must be one of {STATUSES}", 400)
            if b["status"] != a.status:
                s.add(ActionHistory(action_id=a.id, event=f"Status {a.status} -> {b['status']}")); a.status = b["status"]
        if "owner" in b:
            s.add(ActionHistory(action_id=a.id, event=f"Owner set to '{str(b['owner'])[:80]}'")); a.owner = str(b["owner"])[:80]
        if "status" not in b and "owner" not in b: return err("Provide status and/or owner", 400)
        a.updated_at = now(); s.commit(); s.refresh(a)
        return jsonify(a.to_dict(True))
