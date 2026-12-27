import pytest
from app import create_app

def test_health(client):
    r = client.get("/api/health"); assert r.status_code == 200 and r.json["orders"] > 90000
def test_summary_kpis(client):
    k = client.get("/api/dashboard/summary").json["kpis"]; assert k["total_orders"] > 90000 and 0 < k["late_delivery_pct"] < 100
def test_summary_filter_empty(client):
    k = client.get("/api/dashboard/summary?start=1999-01-01&end=1999-02-01").json["kpis"]; assert k["empty"] and k["total_orders"] == 0
def test_bad_date(client):
    assert client.get("/api/dashboard/summary?start=abc").status_code == 400
def test_trends(client):
    t = client.get("/api/analytics/trends").json; assert len(t["monthly"]) >= 18
def test_predict_ok_and_validation(client, order_id):
    r = client.post("/api/ml/delivery/predict", json={"order_id": order_id})
    assert r.status_code == 200 and 0 <= r.json["risk_probability"] <= 1 and r.json["risk_category"] in ("Low", "Medium", "High")
    assert client.post("/api/ml/delivery/predict", json={}).status_code == 400
    assert client.post("/api/ml/delivery/predict", json={"order_id": "NOPE"}).status_code == 404
def test_missing_model(tmp_path, client, order_id):
    import shutil; from app.config import BASE
    db = tmp_path / "m.db"; shutil.copy(BASE / "data" / "opspilot.db", db)
    c = create_app({"DATABASE_URL": f"sqlite:///{db.as_posix()}", "ARTIFACT_DIR": str(tmp_path / "none")}).test_client()
    assert c.post("/api/ml/delivery/predict", json={"order_id": order_id}).status_code == 503
    assert c.get("/api/ml/model-metrics").status_code == 503
def test_anomalies(client):
    a = client.get("/api/ml/anomalies?top=5").json["anomalies"]; assert len(a) == 5 and "explanation" in a[0]
def test_assistant(client):
    r = client.post("/api/assistant/chat", json={"message": "What is our late delivery rate?"}).json
    assert r["source_type"] == "business_data" and str(client.get("/api/dashboard/summary").json["kpis"]["late_delivery_pct"]) in r["answer"]
    assert client.post("/api/assistant/chat", json={"message": "what does the delivery policy say"}).json["source_type"] == "policy_documents"
    assert client.post("/api/assistant/chat", json={"message": "tell me a joke"}).json["source_type"] == "unavailable"
    assert client.post("/api/assistant/chat", json={}).status_code == 400
def test_llm_unavailable_falls_back(tmp_path):
    import shutil; from app.config import BASE
    db = tmp_path / "l.db"; shutil.copy(BASE / "data" / "opspilot.db", db)
    c = create_app({"DATABASE_URL": f"sqlite:///{db.as_posix()}", "LLM_API_KEY": "x", "LLM_BASE_URL": "http://127.0.0.1:9"}).test_client()
    r = c.post("/api/assistant/chat", json={"message": "kpis"}).json
    assert r["warning"] and not r["llm_used"] and "Orders" in r["answer"]
def test_action_workflow(client):
    assert client.post("/api/actions", json={"title": "x"}).status_code == 400  # needs confirmation
    assert client.post("/api/actions", json={"title": "", "confirmed": True}).status_code == 400
    a = client.post("/api/actions", json={"title": "Call SEL0035", "confirmed": True, "priority": "High"}); assert a.status_code == 201
    i = a.json["id"]; assert a.json["status"] == "Open"
    p = client.patch(f"/api/actions/{i}", json={"status": "In Progress"}); assert p.json["status"] == "In Progress" and len(p.json["history"]) == 2
    assert client.patch(f"/api/actions/{i}", json={"status": "Bogus"}).status_code == 400
    assert client.patch("/api/actions/9999", json={"status": "Resolved"}).status_code == 404
    assert len(client.get("/api/actions?status=In Progress").json["actions"]) == 1

def test_trends_json_has_no_nan(client):
    import json
    raw = client.get("/api/analytics/trends").get_data(as_text=True)
    assert "NaN" not in raw; json.loads(raw)

def test_security_headers_and_json_404(client):
    r = client.get("/api/health"); assert r.headers["X-Content-Type-Options"] == "nosniff" and r.headers["X-Frame-Options"] == "DENY"
    r = client.get("/api/nope"); assert r.status_code == 404 and r.json["error"] == "Not found"
    assert client.delete("/api/health").status_code == 405
def test_oversized_body_rejected(client):
    assert client.post("/api/assistant/chat", data="x" * 20000, content_type="application/json").status_code == 413
def test_rate_limit(client):
    from app import security; security._hits.clear()
    codes = [client.post("/api/assistant/chat", json={"message": "kpis"}).status_code for _ in range(32)]
    assert 429 in codes; security._hits.clear()
def test_xss_payload_is_stored_as_text_only(client):
    a = client.post("/api/actions", json={"title": "<script>alert(1)</script>", "confirmed": True})
    assert a.status_code == 201 and a.json["title"] == "<script>alert(1)</script>"  # stored verbatim; UI escapes on render (esc())
