const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const showErr = m => $("alert").innerHTML = `<div class="alert alert-danger">${esc(m)}</div>`;
async function api(url, opts) {
  try {
    const r = await fetch(url, opts && {headers: {"Content-Type": "application/json"}, ...opts});
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.statusText);
    return j;
  } catch (e) { showErr(e.message); throw e; }
}
const plot = (id, data, title) => Plotly.newPlot(id, data, {margin: {t: 10, l: 45, r: 10, b: 60}, height: 300, xaxis: {title}}, {responsive: true});
const empty = id => $(id).innerHTML = '<div class="text-muted">No data for the selected filters.</div>';
const qs = () => new URLSearchParams(Object.entries({start: $("f-start")?.value, end: $("f-end")?.value, category: $("f-cat")?.value, state: $("f-state")?.value}).filter(e => e[1])).toString();

const pages = {
  async dashboard() {
    const d = await api("/api/dashboard/summary"), k = d.kpis;
    const cards = [["Total orders", k.total_orders.toLocaleString()], ["GMV (proxy)", "R$ " + (k.gmv ?? 0).toLocaleString()], ["Avg order value", k.aov], ["Late delivery %", k.late_delivery_pct + "%"],
      ["Avg delivery days", k.avg_delivery_days], ["Freight / GMV", k.freight_ratio_pct + "%"], ["Canceled %", k.canceled_pct + "%"]];
    $("kpis").innerHTML = cards.map(c => `<div class="col-6 col-lg-3"><div class="card p-3 kpi"><div class="l">${c[0]}</div><div class="v">${c[1]}</div></div></div>`).join("");
    const bar = (id, rows, key) => plot(id, [{type: "bar", x: rows.map(r => String(r[key]).slice(0, 10)), y: rows.map(r => r.late_pct), marker: {color: "#d9534f"}}], "");
    bar("c-sellers", d.delivery.worst_sellers, "seller_id"); bar("c-cats", d.delivery.worst_categories, "category");
  },
  async analytics() {
    const t = await api("/api/analytics/trends?" + qs());
    if (t.empty) { ["c-orders","c-late","c-gmv","c-days","c-freight","c-sel"].forEach(empty); return; }
    if ($("f-cat").options.length === 1) { t.filters.categories.forEach(c => $("f-cat").add(new Option(c, c))); t.filters.states.forEach(c => $("f-state").add(new Option(c, c))); }
    const m = t.monthly, x = m.map(r => r.month);
    plot("c-orders", [{x, y: m.map(r => r.orders), type: "scatter"}], "Month");
    plot("c-late", [{x, y: m.map(r => r.late_pct), type: "scatter", connectgaps: false, line: {color: "#d9534f"}}], "Month");
    plot("c-gmv", [{type: "bar", x: t.categories.map(r => r.category), y: t.categories.map(r => r.gmv)}], "");
    plot("c-days", [{type: "histogram", x: t.delivery_days}], "Days");
    plot("c-freight", [{x, y: m.map(r => r.freight), type: "bar", marker: {color: "#f0ad4e"}}], "Month");
    plot("c-sel", [{type: "bar", x: t.sellers.map(r => r.seller_id.slice(0, 8)), y: t.sellers.map(r => r.late_pct)}], "");
  },
  async intelligence() {
    $("predict").onclick = async () => {
      $("pred").innerHTML = '<span class="loading">Predicting…</span>';
      try {
        const p = await api("/api/ml/delivery/predict", {method: "POST", body: JSON.stringify({order_id: $("oid").value})});
        const cls = {High: "danger", Medium: "warning", Low: "success"}[p.risk_category];
        $("pred").innerHTML = `<span class="badge bg-${cls}">${p.risk_category}</span> ${(p.risk_probability * 100).toFixed(1)}% late probability (threshold ${(p.threshold*100).toFixed(1)}%)
          <ul>${p.contributing_factors.map(f => `<li>${esc(f.feature)} = ${esc(f.value)} (impact ${f.impact > 0 ? "+" : ""}${f.impact})</li>`).join("")}</ul><small class="text-muted">${esc(p.note)}</small><h6 class="mt-2">SHAP contributions (log-odds)</h6><ul>${p.shap_factors.map(f => `<li>${esc(f.feature)}: ${f.contribution_log_odds > 0 ? "+" : ""}${f.contribution_log_odds}</li>`).join("")}</ul><small class="text-muted">${esc(p.explanation_caveat)} Model ${esc(p.model_version)}, ${esc(p.predicted_at)}.</small>`;
      } catch (e) { $("pred").innerHTML = ""; }
    };
    const mt = await api("/api/ml/model-metrics"), rows = [];
    for (const [n, v] of Object.entries(mt.models)) for (const s of ["val", "test"]) rows.push(`<tr><td>${n}${n === mt.selected_model ? " ✔" : ""}</td><td>${s}</td>` + ["precision","recall","roc_auc","pr_auc","lift_top10pct"].map(k => `<td>${v[s][k].toFixed(3)}</td>`).join("") + "</tr>");
    $("metrics").innerHTML = `<table class="table table-sm"><thead><tr><th>Model</th><th>Split</th><th>Prec@thr</th><th>Recall@thr</th><th>ROC-AUC</th><th>PR-AUC</th><th>Lift@top10%</th></tr></thead><tbody>${rows.join("")}</tbody></table><small class="text-muted">Late rate: train ${(mt.late_rate.train*100).toFixed(1)}% / val ${(mt.late_rate.val*100).toFixed(1)}% / test ${(mt.late_rate.test*100).toFixed(1)}% (PR-AUC baseline = that split\u2019s late rate). Lift@top10% = late rate among the 10% riskiest orders ÷ overall late rate. ${esc(mt.selection_rule)}</small>`;
    fetch("/api/ml/monitoring").then(r => r.ok ? r.json() : null).then(m => {
      $("monitor").textContent = m ? `Test Brier score ${m.calibration.brier} (predicting the base rate: ${m.calibration.brier_base_rate}). Mean score ${m.calibration.mean_score} vs actual late rate ${m.calibration.late_rate}. Drifted features (PSI above 0.25): ${m.drift.major.join(", ") || "none"}.` : "Run python -m scripts.monitor to create the report.";
    });
    const a = await api("/api/ml/anomalies?top=8");
    $("anoms").innerHTML = a.anomalies.length ? `<table class="table table-sm"><tbody>${a.anomalies.map(r => `<tr><td title="${r.seller_id}">${r.seller_id.slice(0, 8)}…</td><td><span class="badge bg-${r.status === "anomalous" ? "danger" : "secondary"}">${r.status}</span></td><td>${r.anomaly_score}</td><td>${esc(r.explanation)}</td></tr>`).join("")}</tbody></table>` : "No data.";
  },
  assistant() {
    const add = (cls, html) => { $("chat").insertAdjacentHTML("beforeend", `<div class="msg ${cls}">${html}</div>`); $("chat").scrollTop = $("chat").scrollHeight; };
    add("a", "Hi! Ask about KPIs, late sellers/categories, anomalies, an order id, or delivery policy.");
    const send = async () => {
      const m = $("msg").value.trim(); if (!m) return; $("msg").value = ""; add("u", esc(m));
      try {
        const r = await api("/api/assistant/chat", {method: "POST", body: JSON.stringify({message: m})});
        let h = esc(r.answer).replace(/\n/g, "<br>").replace(/\*\*(.+?)\*\*/g, "<b>$1</b>") + `<div class="small text-muted mt-1">Source: ${esc(r.source_type)}${r.tools_used.length ? " · tools: " + r.tools_used.join(", ") : ""}${r.llm_used ? " · LLM" : ""}</div>`;
        if (r.warning) h += `<div class="small text-warning">${esc(r.warning)}</div>`;
        if (r.proposed_action) h += `<button class="btn btn-sm btn-outline-primary mt-2" data-confirm>Confirm & create action</button>`;
        add("a", h);
        const btn = $("chat").lastElementChild.querySelector("[data-confirm]");
        if (r.investigation_id) {
          const box = $("chat").lastElementChild;
          box.insertAdjacentHTML("beforeend", `<div class="mt-2"><input class="form-control form-control-sm d-inline w-auto" placeholder="Your name" aria-label="Approver name"> <button class="btn btn-sm btn-primary" data-d="approve">Approve action</button> <button class="btn btn-sm btn-outline-secondary" data-d="reject">Reject</button></div>`);
          const wrap = box.lastElementChild;
          wrap.querySelectorAll("button").forEach(b => b.onclick = async () => {
            const who = wrap.querySelector("input").value.trim(); if (!who) return showErr("Enter your name to record the decision");
            const d = await api(`/api/investigations/${r.investigation_id}/decision`, {method: "POST", body: JSON.stringify({decision: b.dataset.d, approver: who})});
            wrap.textContent = d.status === "approved" ? `Approved. Action #${d.action_id} is in the Decision Center.` : "Rejected. No action was created.";
          });
        }
        if (btn) btn.onclick = async e => { await api("/api/actions", {method: "POST", body: JSON.stringify({...r.proposed_action, confirmed: true})}); e.target.outerHTML = "✅ Action created in Decision Center"; };
      } catch (e) {}
    };
    $("send").onclick = send; $("msg").onkeydown = e => { if (e.key === "Enter") send(); };   // returning false here would block typing
  },
  async actions() {
    const render = async () => {
      const {actions} = await api("/api/actions");
      $("actions").innerHTML = actions.length ? actions.map(a => `<div class="card p-3 mb-2"><div class="d-flex justify-content-between"><b>#${a.id} ${esc(a.title)}</b><span class="badge bg-${a.priority === "High" ? "danger" : "secondary"}">${a.priority}</span></div>
        <div class="text-muted small">${esc(a.description)}</div>
        <div class="mt-2"><select class="form-select form-select-sm d-inline w-auto" data-id="${a.id}">${["Open","In Progress","Resolved"].map(s => `<option ${s === a.status ? "selected" : ""}>${s}</option>`).join("")}</select>
        <span class="small text-muted ms-2">${esc(a.source)} · updated ${a.updated_at.slice(0,16)}</span></div>
        <details class="small mt-1"><summary>Audit history</summary>${a.history.map(h => `<div>${h.at.slice(0,16)} — ${esc(h.event)}</div>`).join("")}</details></div>`).join("") : '<div class="text-muted">No actions yet. Create one above or from the Assistant.</div>';
      document.querySelectorAll("select[data-id]").forEach(s => s.onchange = async () => { await api("/api/actions/" + s.dataset.id, {method: "PATCH", body: JSON.stringify({status: s.value})}); render(); });
    };
    $("a-add").onclick = async () => {
      if (!$("a-title").value.trim()) return showErr("Title required");
      if (!confirm("Create this operational action?")) return;
      await api("/api/actions", {method: "POST", body: JSON.stringify({title: $("a-title").value, description: $("a-desc").value, priority: $("a-pr").value, confirmed: true})});
      $("a-title").value = $("a-desc").value = ""; render();
    };
    render();
  }
};
document.addEventListener("DOMContentLoaded", () => {
  const p = document.body.dataset.page; if ($("f-apply")) $("f-apply").onclick = () => pages.analytics();
  pages[p]?.();
});
