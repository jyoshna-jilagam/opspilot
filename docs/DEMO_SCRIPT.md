# 4-minute demo script
**0:00** "OpsPilot helps a simulated e-commerce operations manager see delivery problems early. It runs on the real, historical Olist dataset: ~98k orders, 2017–2018."
**0:30 Dashboard** 6.8% late deliveries, 12-day average delivery, GMV R$13.4M is a *revenue proxy* (item prices, not company revenue). Worst sellers/categories by late rate.
**1:00 Analytics** Late % spikes in early 2018 — mention this drives model distribution shift. Use the category/date filters.
**1:40 ML Intelligence** Paste `97415fb39aa90a8bfea4424d7bfbc5db` → High risk, ~90%, with top factors. Explain: predicted at order approval; no leakage; seller/platform history only from orders delivered earlier. Show metrics honestly: test ROC-AUC 0.69, riskiest 10% ≈ 2.2× average late rate; low absolute precision; late rate shifted 9.8% → 3.5%. Show anomalous sellers: unusual ≠ fraud.
**2:40 Assistant** "Which categories have poor delivery performance?" → source label business_data. "What does our delivery policy say about delayed orders?" → policy_documents with citations. "What should we investigate?" → click **Confirm & create action**.
**3:30 Decision Center** Move the action to In Progress; open audit history. "AI proposes, a human confirms."
**3:50** Limitations (modest lift, distribution shift, no auth, deployment unverified) and next steps (SHAP, drift monitoring, geo features, auth).
