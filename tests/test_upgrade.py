import json, shutil, sqlite3, pytest
from app import create_app
from app.config import BASE, get_config
from app.rag import PolicyIndex
from scripts.eval_rag import run

def seller():
    return sqlite3.connect(BASE / "data" / "opspilot.db").execute("select seller_id from orders group by seller_id order by count(*) desc limit 1").fetchone()[0]

def test_rag_citations_and_abstention():
    c = get_config(); idx = PolicyIndex(c["DOCS_DIR"], c["KNOWLEDGE_FILE"])
    h = idx.search("Can an e-commerce entity record consent using pre-ticked checkboxes?")
    assert any(x["source"] == "ecom_rules_2020.pdf" and x["page"] == 4 for x in h)
    assert idx.search("How many vacation leaves does an employee get?") == []
    assert all(x["kind"] == "ai_governance" for x in idx.search("What does NIST say about AI risk tolerance?"))
    assert not any("Prior to substitution" in x["text"] for x in idx.chunks)

def test_rag_eval_dev_set():
    assert all(d["ok"] for d in run()["dev"]["details"])

def test_investigation_needs_human_and_is_single_use(client):
    r = client.post("/api/assistant/chat", json={"message": f"Why are deliveries from seller {seller()} delayed?"}).json
    assert r["source_type"] == "investigation" and r["data"]["document_evidence"] and r["data"]["unknowns"]
    url = f"/api/investigations/{r['investigation_id']}/decision"
    assert client.get("/api/actions").json["actions"] == []
    assert client.post(url, json={"decision": "approve"}).status_code == 400
    a = client.post(url, json={"decision": "approve", "approver": "tester", "title": "tampered"})
    assert a.status_code == 200 and client.post(url, json={"decision": "approve", "approver": "x"}).status_code == 409
    act = client.get("/api/actions").json["actions"]
    assert len(act) == 1 and act[0]["title"].startswith("Delivery review") and "tester" in act[0]["history"][0]["event"]
    assert any(e["event"] == "investigation_approved" for e in client.get("/api/events").json["events"])

def test_reject_and_unknown_seller(client):
    i = client.post("/api/investigations", json={"question": f"check seller {seller()}"}).json["investigation_id"]
    assert client.post(f"/api/investigations/{i}/decision", json={"decision": "reject", "approver": "t"}).json["action_id"] is None
    assert client.post("/api/investigations", json={"question": "seller 0000000000"}).status_code == 404
    assert client.post("/api/investigations/999/decision", json={"decision": "reject", "approver": "t"}).status_code == 404

def test_p0_regressions(client):
    assert client.get("/api/ml/anomalies?start=abc").status_code == 400
    assert client.post("/api/actions", json={"title": "x", "confirmed": "false"}).status_code == 400

def test_shap_and_prediction_log(client, order_id):
    p = client.post("/api/ml/delivery/predict", json={"order_id": order_id}).json
    assert p["shap_factors"] and len(p["model_version"]) == 12
    db = client.application.config["ENGINE"].url.database
    assert sqlite3.connect(db).execute("select count(*) from prediction_log").fetchone()[0] == 1

def test_optional_basic_auth(tmp_path):
    db = tmp_path / "a.db"; shutil.copy(BASE / "data" / "opspilot.db", db)
    c = create_app({"DATABASE_URL": f"sqlite:///{db.as_posix()}", "AUTH_USER": "u", "AUTH_PASSWORD": "p"}).test_client()
    assert c.get("/api/actions").status_code == 401 and c.get("/api/health").status_code == 200
    assert c.get("/api/actions", auth=("u", "p")).status_code == 200

def test_native_model_loads_without_pickled_booster(tmp_path):
    from app import ml_service
    art = BASE / "ml" / "artifacts"
    for n in ("delivery_booster.ubj", "delivery_preprocessor.joblib", "model_metrics.json"): shutil.copy(art / n, tmp_path / n)
    (tmp_path / "delivery_model.joblib").write_bytes(b"corrupted")
    assert ml_service.load_artifacts(tmp_path)[0].named_steps["clf"].n_features_in_ > 0
