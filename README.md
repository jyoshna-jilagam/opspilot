# OpsPilot — AI-Powered Business Operations Intelligence Platform

Operations dashboard + delivery-delay ML + anomaly detection + controlled AI assistant (with policy RAG) + action tracking, built on the **real public Olist Brazilian E-Commerce dataset (2017–2018, historical — not live data)**. The customer/operations-manager scenario is a **simulation**; no real company used this product.

![Architecture](docs/architecture.png)

More docs: [`docs/FDE_DOCUMENTS.md`](docs/FDE_DOCUMENTS.md) · [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) · [`docs/INTERVIEW_NOTES.md`](docs/INTERVIEW_NOTES.md) · screenshots in `docs/screenshots/`.

## Data & attribution
**Licensing:** code = MIT; the committed database/artifacts derived from Olist remain under the dataset licence (see `LICENSE`).

Olist dataset: *Brazilian E-Commerce Public Dataset by Olist* (Kaggle), listed as CC BY-NC-SA 4.0 — **non-commercial use with attribution, share-alike; please verify on the Kaggle page**. Raw CSVs are **not** in this repo; the cleaned SQLite DB derived from them is (`data/opspilot.db`). To rebuild: download the dataset, place `olist_orders/order_items/products/sellers/customers` CSVs and `product_category_name_translation.csv` in `data/raw/`, then run the pipeline below.

Cleaning (see `ml/prepare_data.py`): 99,441 raw orders → **98,354** modelled. Dropped: 775 orders with no items, 312 orders before 2017 (sparse 2016). Missing approval time filled with purchase time. Category names translated to English. Multi-seller orders (1,278) assigned to the seller of item 1. Delivered orders: 96,204.

## Customer scenario → solution mapping
| Problem | Data | Analytics / ML | Endpoint | UI | Decision |
|---|---|---|---|---|---|
| No delivery visibility | orders | late %, avg days | `/api/dashboard/summary` | Dashboard | Where to intervene |
| Weak sellers/categories | orders+sellers | seller/category late % | `/api/analytics/trends` | Analytics | Seller reviews |
| Late deliveries found too late | features at approval | XGBoost / LogReg / RF | `/api/ml/delivery/predict` | ML Intelligence | Prioritise review |
| Unusual patterns | seller metrics | Isolation Forest | `/api/ml/anomalies` | ML Intelligence | Investigate |
| Hard to query data | all | assistant + RAG | `/api/assistant/chat` | Assistant | Faster answers |
| No follow-up tracking | actions | workflow + audit | `/api/actions` | Decision Center | Accountability |

## Headline numbers (from the data, all orders 2017-01 → 2018-09)
Orders 98,354 · GMV (revenue proxy) R$ 13.45M · AOV R$ 137.37 · late delivery **6.79%** of delivered orders · avg delivery 12.1 days · freight/GMV 16.6%.

## KPI definitions
- **Orders** = count of orders. **GMV (revenue proxy)** = Σ item price of orders not canceled/unavailable (excludes freight; *not* company revenue, *not* payment value).
- **AOV** = GMV / sold orders. **Late %** = delivered calendar date > estimated date, over delivered orders. **Avg delivery days** = mean(delivered − purchase). **Freight/GMV** = Σ freight / GMV.

## Run (Windows PowerShell)
```
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q          # 21 tests (uses the committed data/opspilot.db)
python run.py                # open http://127.0.0.1:5000
```
Rebuild from raw data (optional): `python -m ml.prepare_data` then `python -m ml.train_delivery` (~2 min; also regenerates `order_features.joblib`). Requires Python 3.11+ (tested on 3.13); versions are pinned because the saved model is a pickle — if you change scikit-learn/xgboost, retrain.
Optional LLM: set `$env:LLM_API_KEY="..."` (OpenAI-compatible; see `.env.example`). Without it the assistant is deterministic.

## ML: delivery-delay prediction
- **Target:** `is_late` = delivered date > estimated date (delivered orders only). **Prediction time:** order approval, before carrier handoff.
- **Features (no leakage):** estimated days, approval lag, price/freight/ratio, items, weight, weekday/month/hour, same-state flag, category/state, **seller prior late rate** and **platform late rate over previous 30 days** — both computed only from orders *delivered before the prediction time* (unit-tested against brute force). Excluded: delivery/handoff dates, status, reviews.
- **Split (chronological):** train 2017-01-05 → 2018-03-03 (57,722), val → 2018-05-27 (19,241), test → 2018-08-29 (19,241). Final model refit on train+val; test untouched.
- **Imbalance:** late rate train 6.9% / val 9.8% / test 3.5% (heavily imbalanced *and* shifting — early 2018 had a delay spike). Class weighting / `scale_pos_weight`; accuracy is misleading here.
- **Threshold:** highest precision with validation recall ≥ 0.5 → **0.574**. Because the late rate dropped in the test period, this threshold catches fewer late orders on test (recall 0.13); that is a real distribution-shift limitation, so a capacity view (review the riskiest 10%) is also reported.

| Model | Split | Precision@thr | Recall@thr | ROC-AUC | PR-AUC | Lift@top10% |
|---|---|---|---|---|---|---|
| logistic_regression | val | 0.195 | 0.500 | 0.695 | 0.193 | 2.601 |
| logistic_regression | test | 0.059 | 0.450 | 0.668 | 0.066 | 2.170 |
| random_forest | val | 0.240 | 0.500 | 0.740 | 0.277 | 3.116 |
| random_forest | test | 0.026 | 0.045 | 0.453 | 0.031 | 0.847 |
| xgboost ✔ | val | 0.286 | 0.500 | 0.758 | 0.314 | 3.493 |
| xgboost ✔ | test | 0.084 | 0.131 | 0.689 | 0.072 | 2.184 |

**Honest reading:** the selected model (XGBoost, best validation PR-AUC) ranks orders better than chance (test ROC-AUC 0.69; the riskiest 10% of orders contain ~2.2× the average late rate), but absolute precision is low because late deliveries are rare and not strongly predictable from pre-handoff information. Random Forest overfit the early-2018 regime and generalised poorly (test ROC-AUC 0.45). Use it as a **prioritisation signal**, not a guarantee. No business-improvement claims are made.

## Anomaly detection
Isolation Forest (5% contamination) on seller-level late rate, delivery days, freight/GMV, handoff days and volume (sellers with ≥10 orders). Returns score, status, metrics and a z-score explanation. **Anomaly ≠ fraud.**

## Assistant & RAG
Intent router → whitelisted tools (`get_business_kpis`, `get_delivery_metrics`, `predict_delivery_risk`, `detect_anomalies`, `search_business_docs`). `create_action` is exposed only as a *proposal*; a human must click confirm (`confirmed=true`). No SQL/Python from user text; message length and arguments validated. Replies are labelled `business_data`, `ml_model`, `policy_documents`, `general_suggestion` or `unavailable`. RAG: one chunk per policy rule, retrieval with source references; uses SentenceTransformers+FAISS if installed, otherwise TF-IDF (shown in `/api/health`). An optional LLM only rephrases tool facts; if it fails, the deterministic answer is returned with a warning.

## API summary
| Endpoint | Purpose | Input | Codes |
|---|---|---|---|
| GET `/api/health` | db, model, rag status | – | 200/503 |
| GET `/api/dashboard/summary` | KPIs + delivery metrics | `start,end,category,state` | 200/400/503 |
| GET `/api/analytics/trends` | monthly, category, seller series | same filters | 200/400/503 |
| POST `/api/ml/delivery/predict` | `{"order_id"}` → probability, category, factors | JSON | 200/400/404/503 |
| GET `/api/ml/anomalies` | `top` | – | 200/400 |
| GET `/api/ml/model-metrics` | saved evaluation | – | 200/503 |
| POST `/api/assistant/chat` | `{"message"}` (≤500 chars) | JSON | 200/400 |
| GET/POST `/api/actions` | list (`status`) / create (`title`, `confirmed:true`) | JSON | 200/201/400 |
| PATCH `/api/actions/<id>` | `status`/`owner` + audit row | JSON | 200/400/404 |

Request lifecycle (prediction): browser `fetch` → Flask route validates JSON → `ml_service.predict_order` looks up precomputed leak-safe features in SQLite-derived frame → saved pipeline `predict_proba` → occlusion-based factor impacts → `jsonify`.

## Deploy
**Docker (recommended, any host):** `docker build -t opspilot . && docker run -p 8000:8000 opspilot` → http://localhost:8000. The image runs as a non-root user, one gunicorn worker (4 threads), `PORT` env supported, health check at `/api/health`.
**Render:** push to GitHub → New → Blueprint → select repo (`render.yaml` included, Docker runtime). Or any host with Python: start command `gunicorn -w 1 --threads 4 --timeout 120 run:app` (Procfile included). Windows: `waitress-serve --port=8000 run:app`.
Set `FLASK_DEBUG=1` only locally; put `LLM_API_KEY` (optional) in the host's environment settings, never in the repo.

**Measured here (local gunicorn, 1 worker):** idle ≈ 250 MB, ≈ 370 MB after exercising every endpoint; page/API responses 0.02–0.9 s; prediction ≈ 0.07 s. Use a plan with ≥ 512 MB RAM. Free tiers sleep when idle, so the first request after a pause is slow. **The Docker image/Render blueprint were not built or deployed in my environment — they are untested.**

## Security & safety measures
Debug off by default · request body limit (16 KB) · input validation on every endpoint · per-IP rate limits on prediction, chat and write endpoints (429) · max 500 stored actions · JSON errors without stack traces · security headers (`nosniff`, `X-Frame-Options: DENY`, no-referrer) · all dynamic text escaped in the UI · SQLAlchemy parameterised queries only, no user-supplied SQL/Python · assistant tools are whitelisted · actions need explicit human confirmation · no secrets in repo (`.env` ignored) · dependencies pinned and audited with `pip-audit` (no known vulnerabilities at build time) · CI workflow (`.github/workflows/ci.yml`) runs the tests on every push.
**Not included:** user authentication/authorisation (anyone with the URL can create actions — acceptable for a demo on historical data, not for real operations), persistent storage on ephemeral hosts, HTTPS termination (provided by the host), monitoring/alerting.

## Known limitations / future scope
Pre-handoff delay prediction is inherently hard (modest lift); validation→test distribution shift; factor impacts are occlusion approximations (SHAP is future work); TF-IDF fallback RAG unless embeddings installed; no auth/roles (see Security); SQLite single-writer (SQLAlchemy URL allows PostgreSQL); no real carrier/geo-distance features (geolocation file not used); retraining/monitoring not automated.
