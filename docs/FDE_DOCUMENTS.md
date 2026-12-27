# OpsPilot — FDE Documentation (simulated customer; real Olist data 2017–2018)

## 1. Customer Discovery (simulated)
Persona: Operations Manager at a fictional mid-size e-commerce marketplace. Pain points: no single view of delivery performance, unclear which sellers underperform, rising freight cost, data too large to read manually, no tracked follow-up on issues. Discovery questions asked: Which decisions are made weekly? Which delays matter (vs promised date)? Who acts on a flagged order? What data exists at order approval?

## 2. Problem Statement
Operations staff learn about late deliveries after they happen and cannot prioritise sellers/orders for intervention. Goal: surface performance, flag risky orders and sellers early, and track follow-up actions.

## 3. Stakeholder Requirements
| Stakeholder | Need |
|---|---|
| Operations manager | KPIs, worst sellers/categories, action tracking |
| Ops coordinator | Prioritised at-risk orders with reasons |
| Seller manager | Evidence for seller reviews (anomalies, late rates) |
| Data/IT | Reproducible pipeline, tests, swappable DB |

## 4. Functional Requirements
FR1 KPI dashboard with filters · FR2 monthly/category/seller analytics · FR3 delay-risk prediction per order · FR4 seller anomaly detection with explanation · FR5 assistant answering from data/policies with source label · FR6 policy retrieval · FR7 create/track actions with audit trail and human confirmation.

## 5. Non-functional Requirements
Runs locally without paid services · LLM optional · input validated, sensible HTTP codes, logging · no secrets in code (`.env`) · SQLAlchemy URL-based DB (PostgreSQL-ready) · responses < ~1s on 12k orders · automated tests.

## 6. User Stories
- As a manager, I see late % and GMV proxy so I know overall health.
- As a coordinator, I enter an order id and see risk with top factors so I can prioritise review.
- As a seller manager, I see anomalous sellers with reasons so I can investigate (not accuse).
- As a manager, I ask the assistant about policy and get a cited rule.
- As a manager, I confirm and track an action through Open → In Progress → Resolved.

## 7. Solution Architecture
See `architecture.png` / `architecture.mmd`. Flask app factory; blueprints in `routes.py`; services: `analytics`, `ml_service`, `ai_assistant` (whitelisted tools), `rag`. SQLite via SQLAlchemy; model artifacts via joblib.

## 8. API Documentation
See README API table. Errors return `{"error": "..."}` with 400 (validation), 404 (unknown order/action), 503 (DB/model unavailable), 500 (unexpected).

## 9. Data Dictionary (`orders` table, one row per order)
| Column | Meaning |
|---|---|
| order_id, customer_id, seller_id | identifiers (seller = seller of the order's first item) |
| purchase_ts / approved_ts / carrier_ts / delivered_ts / estimated_ts | order lifecycle timestamps |
| status | delivered, shipped, canceled, unavailable, etc. |
| n_items, item_value, freight_value, total_weight_g, category | aggregated from order_items + products (+ English translation); category = first item's |
| seller_state, customer_state | Brazilian state codes |
| delivery_days | delivered − purchase (days; outcome, not a feature) |
| handoff_days | carrier handoff − approval (days; outcome, not a feature) |
| is_late | 1 if delivered date > estimated date; null if not delivered |
| month | purchase month (YYYY-MM) |
Assumptions: item_value excludes freight; GMV excludes canceled/unavailable; orders without items and 2016 orders dropped; not live data.

## 10. Model Evaluation
See README table and `ml/artifacts/model_metrics.json`. XGBoost selected on validation PR-AUC; test ROC-AUC ≈ 0.69, PR-AUC ≈ 0.07 vs a 3.5% base rate, ~2.2× lift in the riskiest 10%. Late rate shifted from 9.8% (val) to 3.5% (test), so the validation-chosen threshold under-flags on test. Prioritisation signal only.

## 11. Deployment & Operations
Local: see README. Any host with Python: `pip install -r requirements.txt`, run prepare+train, serve with `gunicorn run:app` (Linux) or `waitress-serve --port=8000 run:app` (Windows). Set `DATABASE_URL` for PostgreSQL. Retrain monthly or on drift. Monitor `/api/health`. Deployment itself was not performed.

## 12. Known Limitations & Future Scope
Modest model lift and distribution shift; occlusion-based explanations are approximate; TF-IDF fallback RAG; no auth/roles; SQLite single-writer. Future: XGBoost, real Olist data, drift monitoring, auth, scheduled retraining, Alembic migrations.

## Success criteria (targets to measure, no results claimed)
Dashboard answers the 5 core questions in < 3 clicks (met in demo); prediction API < 1 s after warm-up (measured ≈ 0.07 s); ≥ 50% recall of late orders at the chosen threshold on held-out data (NOT met on test: 13%, due to distribution shift; met on validation by construction); riskiest-10% lift ≥ 2× (met: 2.2×); 100% of actions carry an audit trail (met).
