# Upgrade report (27 December 2026)

## Setup (Windows PowerShell)
    python -m venv .venv; .\.venv\Scripts\Activate.ps1
    pip install -r requirements-dev.txt
    python -m pytest -q
    python run.py          # http://127.0.0.1:5000
Optional: `python -m scripts.eval_rag`, `python -m scripts.monitor`, `python -m scripts.ingest_pdfs` (needs requirements-ingest.txt).
Deploy: the existing Dockerfile / render.yaml. Not built or deployed during this upgrade. Set OPSPILOT_USER and OPSPILOT_PASSWORD on any public host.

## New endpoints
| Endpoint | Body | Codes |
|---|---|---|
| POST /api/investigations | question | 201/400/404 |
| GET /api/investigations | | 200 |
| POST /api/investigations/{id}/decision | decision, approver | 200/400/404/409 |
| GET /api/events | | 200 |
| GET /api/ml/monitoring | | 200/503 |

## Data flow
New tables investigations, prediction_log, event_log and four indexes are added at startup; existing tables and rows are kept.
The proposed action is stored on the server, so a client cannot alter it at approval time.

## RAG
- 279 chunks from the three PDFs plus the sample TXT rules. PDF page and printed page are stored.
- Rules PDF is a scan (OCR, may contain errors). Footnotes are dropped so the superseded rule 4(1) is not retrieved.
- BM25 and LSA vectors in FAISS, fused by reciprocal rank. Refuses when query terms are poorly covered.
- NIST is searched only for AI-risk questions; law and sample policy only for other questions.
- The Act is the 2019 text. Chunks with the old crore limits carry a note about the 30-12-2021 Jurisdiction Rules.
- Separate "Amendment Rules 2021" file was not provided.

| Set | Source hit@4 | Page hit@4 | Correct refusals |
|---|---|---|---|
| Main (12 questions) | 9/9 | 9/9 | 3/3 |
| Second (8 questions) | 3/4 | 3/4 | 4/4 |

Both sets are small and written by the same author as the code. Miss: "How is a defect defined?" was refused.

## Investigation
Tools: seller_kpis, delivery_risk, anomaly_check, policy_evidence. Recommendations are fixed rules, not an LLM.
No SQL, code or file access from user text.

## ML (model not retrained)
XGBoost, test ROC-AUC 0.689, PR-AUC 0.072 (base rate 0.035). Test Brier 0.156 against 0.034 for always predicting the base rate;
mean score 0.355 against 0.035 actual, so scores are NOT probabilities (class weighting). Drift (PSI > 0.25): est_days,
freight_value, purch_month, seller_prior_late_rate, platform_late_30d. SHAP values come from XGBoost itself.
Seller risk is a replay of past orders; the report counts how many fell in the training period.

## Security
Optional Basic auth, strict `confirmed: true`, input limits, rate limiting, event log.

## Limitations
- The UI, Windows, Python 3.13 and Docker were not verified. No new screenshots.
- No reranker. MiniLM path untested (model download blocked).
- Approver name is typed, not authenticated. No roles or CSRF protection.
- The direct POST /api/actions endpoint still allows manual actions with confirmed=true.
- With the optional LLM enabled, non-investigation answers may be rephrased by it.
- Keep documents/pdfs out of a public repository unless you may redistribute them.
