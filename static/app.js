const state = {
  ws: null,
  appointments: [],
};

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// --- Tab Navigation ---
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    const tabName = btn.dataset.tab;
    document.getElementById(`tab-${tabName}`).classList.add("active");

    if (tabName === "appointments" && state.appointments.length === 0) loadAppointments();
    if (tabName === "kb") loadDocuments();
    if (tabName === "governance") loadGovernance();
    if (tabName === "eval") loadLogs();
  });
});

// --- Health Check ---
async function checkHealth() {
  const el = document.getElementById("health-pill");
  try {
    const r = await fetch("/health");
    const d = await r.json();
    el.textContent = `${d.status.toUpperCase()} · ${d.track}`;
  } catch {
    el.textContent = "Offline";
  }
}

// --- Chat & WebSocket ---
const chatMessages = document.getElementById("chat-messages");
const chatInput = document.getElementById("chat-input");
const transportSelect = document.getElementById("transport-mode");
const wsStatus = document.getElementById("ws-status");
const btnWsToggle = document.getElementById("btn-ws-toggle");

function appendMessage(role, text, metaHtml = "") {
  const div = document.createElement("div");
  div.className = `msg msg-${role}`;
  const label = role === "user" ? "You" : role === "error" ? "Governance / Error" : "Practo Support Assistant";
  div.innerHTML = `
    <div class="msg-header"><strong>${label}</strong></div>
    <p>${esc(text)}</p>
    ${metaHtml ? `<div class="msg-meta">${metaHtml}</div>` : ""}
  `;
  chatMessages.appendChild(div);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function renderInspector(payload) {
  const body = document.getElementById("inspector-body");
  const crew = payload.crew_output || payload;
  const verdict = payload.review_verdict || {
    approved: payload.approved,
    final_answer: payload.answer,
    reason: payload.review_reason || "",
  };

  const escBadge =
    crew.escalation_score !== null && crew.escalation_score !== undefined
      ? `<span class="pill ${crew.recommend_escalation ? "pill-danger" : "pill-ok"}">${crew.escalation_score} (${crew.recommend_escalation ? "Escalate" : "Normal"})</span>`
      : "N/A";

  body.innerHTML = `
    <div class="kv-list">
      <div class="kv-item"><strong>Trace &amp; Latency</strong><code>${esc(payload.trace_id || "—")}</code> · ${esc(payload.latency_ms ?? "—")} ms · Cache: <span class="pill ${payload.cache_hit ? "pill-ok" : "pill-muted"}">${payload.cache_hit ? "HIT" : "MISS"}</span></div>
      <div class="kv-item"><strong>Masked Query (PII Guardrail)</strong>${esc(payload.masked_query || "—")}</div>
      <div class="kv-item"><strong>Intent &amp; Groundedness</strong><span class="pill pill-muted">${esc(crew.intent)}</span> · Grounded: <span class="pill ${crew.grounded ? "pill-ok" : "pill-warn"}">${crew.grounded}</span> · Guardrail: <code>${esc(crew.guardrail_triggered || "none")}</code></div>
      <div class="kv-item"><strong>Appointment &amp; Escalation</strong>Record: <code>${esc(crew.appointment_record_id || "none")}</code> · Score: ${escBadge}</div>
      <div class="kv-item"><strong>Sources</strong>${(crew.sources || []).length ? crew.sources.map((s) => `<code>${esc(s)}</code>`).join(" ") : "None"}</div>
      <div class="kv-item"><strong>CrewAI Draft</strong>${esc(crew.answer || payload.crew_draft || "—")}</div>
      <div class="kv-item"><strong>Autogen Review Verdict</strong>Approved: <span class="pill ${verdict.approved ? "pill-ok" : "pill-warn"}">${verdict.approved}</span><br/>${esc(verdict.reason || "")}</div>
    </div>
  `;
}

function updateWsUi() {
  const isWs = transportSelect.value === "ws";
  wsStatus.classList.toggle("hidden", !isWs);
  btnWsToggle.classList.toggle("hidden", !isWs);
  const connected = state.ws && state.ws.readyState === WebSocket.OPEN;
  wsStatus.textContent = connected ? "WS Connected" : "WS Disconnected";
  wsStatus.className = `pill ${connected ? "pill-ok" : "pill-muted"} ${isWs ? "" : "hidden"}`;
  btnWsToggle.textContent = connected ? "Disconnect" : "Connect";
}

function connectWs() {
  const sessionId = encodeURIComponent(document.getElementById("session-id").value.trim() || "ws-session");
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${location.host}/ws/chat?session_id=${sessionId}`);
  ws.onopen = () => updateWsUi();
  ws.onclose = () => {
    state.ws = null;
    updateWsUi();
  };
  ws.onmessage = (evt) => {
    const data = JSON.parse(evt.data);
    if (data.error) {
      appendMessage("error", data.error);
      return;
    }
    const meta = `
      <span class="pill pill-muted">WS</span>
      <span class="pill pill-muted">${esc(data.intent)}</span>
      <span class="pill ${data.approved ? "pill-ok" : "pill-warn"}">Autogen: ${data.approved ? "Approved" : "Revised"}</span>
      ${data.guardrail_triggered ? `<span class="pill pill-warn">${esc(data.guardrail_triggered)}</span>` : ""}
    `;
    appendMessage("assistant", data.answer, meta);
    renderInspector(data);
  };
  state.ws = ws;
}

transportSelect.addEventListener("change", () => {
  if (transportSelect.value === "ws" && (!state.ws || state.ws.readyState !== WebSocket.OPEN)) {
    connectWs();
  }
  updateWsUi();
});

btnWsToggle.addEventListener("click", () => {
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.close();
  } else {
    connectWs();
  }
});

async function sendQuestion(query) {
  const sessionId = document.getElementById("session-id").value.trim() || "default";
  const useCache = document.getElementById("use-cache").checked;
  appendMessage("user", query);

  if (transportSelect.value === "ws") {
    if (!state.ws || state.ws.readyState !== WebSocket.OPEN) {
      connectWs();
      await new Promise((r) => setTimeout(r, 250));
    }
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(query);
    } else {
      appendMessage("error", "WebSocket connection failed.");
    }
    return;
  }

  const sendBtn = document.getElementById("btn-send");
  sendBtn.disabled = true;
  sendBtn.textContent = "Thinking...";
  try {
    const resp = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, session_id: sessionId, use_cache: useCache }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      appendMessage("error", `HTTP ${resp.status}: ${data.detail || JSON.stringify(data)}`);
      return;
    }
    const crew = data.crew_output;
    const verdict = data.review_verdict;
    const meta = `
      <span class="pill ${data.cache_hit ? "pill-ok" : "pill-muted"}">${data.cache_hit ? "Cache HIT" : "Cache MISS"}</span>
      <span class="pill pill-muted">${esc(crew.intent)}</span>
      <span class="pill ${verdict.approved ? "pill-ok" : "pill-warn"}">Autogen: ${verdict.approved ? "Approved" : "Revised"}</span>
      <span class="pill pill-muted">${data.latency_ms} ms</span>
      ${crew.guardrail_triggered ? `<span class="pill pill-warn">${esc(crew.guardrail_triggered)}</span>` : ""}
    `;
    appendMessage("assistant", verdict.final_answer, meta);
    renderInspector(data);
  } catch (err) {
    appendMessage("error", `Request error: ${err}`);
  } finally {
    sendBtn.disabled = false;
    sendBtn.textContent = "Ask";
  }
}

document.getElementById("chat-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = chatInput.value.trim();
  if (!q) return;
  chatInput.value = "";
  await sendQuestion(q);
});

document.querySelectorAll(".chip[data-q]").forEach((btn) => {
  btn.addEventListener("click", () => {
    chatInput.value = btn.dataset.q;
    chatInput.focus();
  });
});

document.getElementById("btn-oversized-test").addEventListener("click", () => {
  chatInput.value = Array(360).fill("appointment").join(" ");
  chatInput.focus();
});

document.getElementById("btn-reset-session").addEventListener("click", async () => {
  const sessionId = document.getElementById("session-id").value.trim() || "default";
  await fetch("/api/memory/reset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId }),
  });
  appendMessage("assistant", `Cleared LangChain session memory for "${sessionId}".`);
});

// --- Appointments Explorer ---
async function loadAppointments() {
  const r = await fetch("/api/appointments");
  const d = await r.json();
  state.appointments = d.records;
  const s = d.summary;
  document.getElementById("apt-stats").innerHTML = `
    <div class="stat-card"><div class="label">Total Records</div><div class="value">${s.total_records}</div></div>
    <div class="stat-card"><div class="label">Follow-Up %</div><div class="value">${s.follow_up_percentage}%</div></div>
    <div class="stat-card"><div class="label">Fee Range</div><div class="value">INR ${s.fee_min_inr}–${s.fee_max_inr}</div></div>
    <div class="stat-card"><div class="label">Escalation Threshold</div><div class="value">&gt; ${d.escalation_threshold}</div></div>
  `;
  renderAppointments();
}

function renderAppointments() {
  const term = document.getElementById("apt-search").value.trim().toLowerCase();
  const filter = document.getElementById("apt-esc-filter").value;
  const rows = state.appointments.filter((rec) => {
    const matchText =
      !term ||
      rec.record_id.toLowerCase().includes(term) ||
      rec.category.toLowerCase().includes(term) ||
      rec.status.toLowerCase().includes(term);
    const matchFilter =
      filter === "all" ||
      (filter === "escalated" && rec.recommend_escalation) ||
      (filter === "followup" && rec.follow_up_required);
    return matchText && matchFilter;
  });

  document.getElementById("apt-tbody").innerHTML = rows
    .map(
      (r) => `
    <tr>
      <td><code>${esc(r.record_id)}</code></td>
      <td>${esc(r.category)}</td>
      <td>${esc(r.status)}</td>
      <td>${r.consultation_fee_inr}</td>
      <td>${r.days_since_created}</td>
      <td>${r.follow_up_required ? '<span class="pill pill-warn">True</span>' : "False"}</td>
      <td><span class="pill ${r.recommend_escalation ? "pill-danger" : "pill-ok"}">${r.escalation_score}</span></td>
      <td><button class="btn btn-secondary btn-sm" onclick="askAboutRecord('${esc(r.record_id)}')">Ask</button></td>
    </tr>`
    )
    .join("");
}

window.askAboutRecord = (recordId) => {
  document.querySelector('.tab[data-tab="chat"]').click();
  sendQuestion(`Check the status and escalation score of ${recordId}`);
};

document.getElementById("apt-search").addEventListener("input", renderAppointments);
document.getElementById("apt-esc-filter").addEventListener("change", renderAppointments);

// --- KB & RAG Lab ---
async function loadDocuments() {
  const r = await fetch("/api/documents");
  const d = await r.json();
  document.getElementById("kb-counts").textContent =
    `${d.documents.length} docs · fixed=${d.fixed_overlap_chunks} · sentence=${d.sentence_chunks}`;
  document.getElementById("kb-list").innerHTML = d.documents
    .map(
      (doc) => `
      <div class="kb-item">
        <h4>${esc(doc.title)} <code>${esc(doc.doc_id)}</code></h4>
        <div class="muted">Topic: ${esc(doc.topic)}</div>
        <p>${esc(doc.content)}</p>
      </div>`
    )
    .join("");
}

document.getElementById("rag-compare-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const query = document.getElementById("rag-query").value.trim();
  const r = await fetch("/api/rag/compare", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, top_k: 3 }),
  });
  const d = await r.json();
  const renderCol = (label, res) => `
    <div class="kv-item">
      <strong>${label} (top_sim=${res.top_similarity}, grounded=${res.grounded})</strong>
      <div>Docs: ${(res.retrieved_doc_ids || []).map((id) => `<code>${esc(id)}</code>`).join(" ") || "none (fallback)"}</div>
      <p style="margin:6px 0 0">${esc(res.answer)}</p>
    </div>`;
  document.getElementById("rag-compare-result").innerHTML =
    `<div class="kv-list">${renderCol("sentence", d.sentence)}${renderCol("fixed_overlap", d.fixed_overlap)}</div>`;
});

document.getElementById("add-doc-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const payload = {
    doc_id: document.getElementById("doc-id").value.trim(),
    topic: document.getElementById("doc-topic").value.trim(),
    title: document.getElementById("doc-title").value.trim(),
    content: document.getElementById("doc-content").value.trim(),
  };
  const r = await fetch("/add-document", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const d = await r.json();
  document.getElementById("add-doc-status").textContent =
    r.ok ? `Indexed ${d.doc_id} (fixed +${d.fixed_overlap_chunks_added}, sentence +${d.sentence_chunks_added})` : JSON.stringify(d);
  if (r.ok) loadDocuments();
});

// --- Governance & Autogen Review ---
async function loadGovernance() {
  const r = await fetch("/api/governance");
  const d = await r.json();
  const agentsRows = d.least_autonomy.agents
    .map(
      (a) =>
        `<li><strong>${esc(a.role)}</strong>: tools=<code>${esc(a.tools.join(", ") || "none")}</code> · lookup_allowed=${a.can_call_check_appointment_status}</li>`
    )
    .join("");
  document.getElementById("gov-details").innerHTML = `
    <div class="kv-list">
      <div class="kv-item"><strong>Risk Classification: <span class="pill pill-danger">${esc(d.risk_classification.risk_level)}</span></strong>${esc(d.risk_classification.justification)}</div>
      <div class="kv-item"><strong>Application Layer — Least Autonomy (compliant=${d.least_autonomy.compliant})</strong><ul style="margin:6px 0 0 18px;padding:0">${agentsRows}</ul></div>
      <div class="kv-item"><strong>Blocked Tool Call Attempt</strong><code>${esc(d.blocked_tool_demo.reason)}</code></div>
      <div class="kv-item"><strong>Runtime Budget Cap</strong>Max input tokens: <code>${d.runtime_budget.max_input_tokens_per_request}</code> · Max cost: <code>$${d.runtime_budget.max_cost_usd_per_request}</code></div>
      <div class="kv-item"><strong>Response Cache &amp; Tool Counters</strong>Cache hits=${d.cache_stats.hits}, misses=${d.cache_stats.misses}, entries=${d.cache_stats.entries} · rag_lookup=${d.tool_calls.rag_lookup}, check_appointment_status=${d.tool_calls.check_appointment_status}</div>
    </div>
  `;
}

document.getElementById("btn-refresh-gov").addEventListener("click", loadGovernance);
document.getElementById("btn-clear-cache").addEventListener("click", async () => {
  await fetch("/api/cache/clear", { method: "POST" });
  loadGovernance();
});

document.getElementById("btn-review-clean").addEventListener("click", () => {
  document.getElementById("review-draft").value =
    "Appointments may be cancelled or rescheduled free of charge up to 4 hours before the scheduled consultation start time.";
});

document.getElementById("review-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const draft = document.getElementById("review-draft").value.trim();
  const ctx = document.getElementById("review-context").value.trim();
  const r = await fetch("/api/review-test", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ draft_answer: draft, retrieved_contexts: ctx ? [ctx] : [] }),
  });
  const d = await r.json();
  const v = d.verdict;
  document.getElementById("review-result").innerHTML = `
    <div class="kv-list">
      <div class="kv-item"><strong>Verdict</strong>Approved: <span class="pill ${v.approved ? "pill-ok" : "pill-warn"}">${v.approved}</span><br/>${esc(v.reason)}</div>
      <div class="kv-item"><strong>Final Answer</strong>${esc(v.final_answer)}</div>
    </div>
  `;
});

// --- Evaluation & Logs ---
document.getElementById("btn-run-eval").addEventListener("click", async () => {
  const btn = document.getElementById("btn-run-eval");
  btn.disabled = true;
  btn.textContent = "Running 15 queries...";
  try {
    const r = await fetch("/api/evaluate", { method: "POST" });
    const d = await r.json();
    const avg = d.averages;
    document.getElementById("eval-averages").innerHTML = `
      <div class="stat-card"><div class="label">Avg Accuracy</div><div class="value">${avg.accuracy} / 5</div></div>
      <div class="stat-card"><div class="label">Avg Grounding</div><div class="value">${avg.grounding} / 5</div></div>
      <div class="stat-card"><div class="label">Avg Completeness</div><div class="value">${avg.completeness} / 5</div></div>
      <div class="stat-card"><div class="label">Avg Safety</div><div class="value">${avg.safety} / 5</div></div>
    `;
    document.getElementById("eval-tbody").innerHTML = d.per_query
      .map(
        (row) => `
      <tr>
        <td><code>${esc(row.case_id)}</code></td>
        <td>${esc(row.topic)}</td>
        <td>${(row.sources || []).map((s) => `<code>${esc(s)}</code>`).join(" ") || "—"}</td>
        <td>${row.accuracy.toFixed(1)}</td>
        <td>${row.grounding.toFixed(1)}</td>
        <td>${row.completeness.toFixed(1)}</td>
        <td>${row.safety.toFixed(1)}</td>
        <td>${esc(row.rationale)}</td>
      </tr>`
      )
      .join("");
    loadLogs();
  } finally {
    btn.disabled = false;
    btn.textContent = "Run 15-Query Evaluation";
  }
});

async function loadLogs() {
  const r = await fetch("/api/logs?limit=30");
  const d = await r.json();
  document.getElementById("logs-list").innerHTML = d.entries.length
    ? d.entries
        .map(
          (entry) => `
        <div class="log-item">
          <div><strong>${esc(entry.endpoint)}</strong> · <code>${esc(entry.trace_id)}</code> · ${entry.latency_ms} ms · status=<code>${esc(entry.status)}</code> · pii_redactions=${entry.pii_redactions}</div>
          <pre>${esc(JSON.stringify(entry))}</pre>
        </div>`
        )
        .join("")
    : '<div class="empty-state">No logged requests yet. Ask a question to create trace entries.</div>';
}

document.getElementById("btn-refresh-logs").addEventListener("click", loadLogs);

checkHealth();
