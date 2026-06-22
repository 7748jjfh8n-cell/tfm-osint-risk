// Frontend for the OSINT Risk Assessment app.
// Single-file vanilla JS, no build step.  All state lives on the server;
// the client just polls /api/jobs/{id} and reacts to status transitions.

"use strict";

const POLL_INTERVAL_MS = 2000;
const SYSTEM_POLL_INTERVAL_MS = 3000;
const CONFIRM_TIMEOUT_SECONDS = 30;  // mirrors PROMPT_TIMEOUT_SECONDS server-side

const $ = (id) => document.getElementById(id);

const state = {
  jobId: null,
  pollTimer: null,
  systemTimer: null,
  pendingShown: null,        // "kind:value" currently displayed in the modal
  adviserOpened: false,
  countdownTimer: null,      // interval id for the modal countdown
  countdownEndsAt: 0,        // epoch-ms when the modal auto-closes server-side
};

// ---------------------------------------------------------------- utilities

async function api(method, path, body) {
  const res = await fetch(path, {
    method,
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  const text = await res.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { /* HTML response */ }
  if (!res.ok) {
    const detail = data && data.detail ? data.detail : (text || res.statusText);
    const err = new Error(detail);
    err.status = res.status;
    throw err;
  }
  return data;
}

function splitLines(s) {
  return (s || "")
    .split(/[\n,]/)
    .map((x) => x.trim())
    .filter((x) => x.length > 0);
}

function showError(el, msg) {
  el.textContent = msg;
  el.hidden = false;
}

function clearError(el) {
  el.textContent = "";
  el.hidden = true;
}

// ----------------------------------------------------------- system banner

async function pollSystem() {
  try {
    const sys = await api("GET", "/api/system");
    const banner = $("system-banner");
    const stateEl = $("system-state");
    const detailEl = $("system-detail");
    banner.classList.remove("idle", "busy", "cooldown", "error");
    if (sys.state === "IDLE") {
      banner.classList.add("idle");
      stateEl.textContent = "● Server idle — ready for a new assessment";
      detailEl.textContent = "";
    } else if (sys.state === "BUSY") {
      banner.classList.add("busy");
      stateEl.textContent = "● Server busy";
      detailEl.textContent = sys.current_job_id
        ? "Running job " + sys.current_job_id
        : "";
    } else if (sys.state === "COOLDOWN") {
      banner.classList.add("cooldown");
      stateEl.textContent = "● Cooldown";
      detailEl.textContent =
        sys.cooldown_remaining_seconds + "s until next submission allowed";
    }
    // Disable the submit button while another user holds the slot.
    if (!state.jobId) {
      $("submit-btn").disabled = sys.state !== "IDLE";
    }
  } catch (err) {
    const banner = $("system-banner");
    banner.classList.remove("idle", "busy", "cooldown");
    banner.classList.add("error");
    $("system-state").textContent = "● Server unreachable";
    $("system-detail").textContent = err.message;
  }
}

// ---------------------------------------------------------------- submit

$("submit-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  clearError($("submit-error"));
  const payload = {
    emails: splitLines($("emails").value),
    usernames: splitLines($("usernames").value),
    phones: $("phone").value.trim() ? [$("phone").value.trim()] : [],
    name: $("name").value.trim(),
  };
  $("submit-btn").disabled = true;
  $("submit-btn").setAttribute("aria-busy", "true");
  try {
    const res = await api("POST", "/api/jobs", payload);
    state.jobId = res.job_id;
    $("form-section").hidden = true;
    $("job-section").hidden = false;
    $("job-id").textContent = res.job_id;
    startPolling();
  } catch (err) {
    showError($("submit-error"), err.message);
    $("submit-btn").disabled = false;
    $("submit-btn").removeAttribute("aria-busy");
  }
});

// ---------------------------------------------------------------- polling

function startPolling() {
  if (state.pollTimer) clearInterval(state.pollTimer);
  pollJob();   // immediate
  state.pollTimer = setInterval(pollJob, POLL_INTERVAL_MS);
}

function stopPolling() {
  if (state.pollTimer) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
}

async function pollJob() {
  if (!state.jobId) return;
  let job;
  try {
    job = await api("GET", "/api/jobs/" + state.jobId);
  } catch (err) {
    $("job-message").textContent = "Polling failed: " + err.message;
    return;
  }

  $("job-status").textContent = job.status;
  $("job-message").textContent = job.message || "";
  if (job.error) {
    showError($("job-error"), job.error);
  } else {
    clearError($("job-error"));
  }

  // ----- pending confirmation -----
  if (job.pending_confirmation) {
    const key = job.pending_confirmation.kind + ":" + job.pending_confirmation.value;
    if (state.pendingShown !== key) {
      showPendingModal(job.pending_confirmation);
      state.pendingShown = key;
    }
  } else if (state.pendingShown) {
    // Confirmation was resolved (by us or auto); close any open modal.
    closePendingModal();
  }

  // ----- terminal states -----
  if (job.status === "COMPLETED") {
    stopPolling();
    $("job-section").hidden = true;
    if (job.risk) {
      renderRiskSummary(job.risk);
      $("risk-section").hidden = false;
    }
    if (job.graph_url) {
      $("graph-frame").src = job.graph_url;
      $("graph-open").href = job.graph_url;
      $("graph-section").hidden = false;
    }
    $("adviser-section").hidden = false;
    if (!state.adviserOpened) {
      state.adviserOpened = true;
      loadAdviserHistory();   // triggers initial assessment generation
    }
  } else if (job.status === "FAILED" || job.status === "CANCELLED") {
    stopPolling();
    $("job-progress").hidden = true;
  }
}

// ----------------------------------------------------------- risk summary

function renderRiskSummary(risk) {
  const card = $("risk-score-card") || $("risk-percent").parentElement;
  // Apply the band class to the score block.
  card.classList.remove("band-low", "band-moderate", "band-high", "band-critical");
  card.classList.add("band-" + risk.band.toLowerCase());

  const pct = Math.round((risk.score || 0) * 100);
  $("risk-percent").textContent = pct + "%";
  $("risk-band").textContent = risk.band;

  const list = $("risk-contributors-list");
  list.innerHTML = "";
  for (const c of (risk.top_contributors || []).slice(0, 5)) {
    const li = document.createElement("li");
    const label = document.createElement("code");
    label.textContent = c.node_id;
    li.appendChild(label);
    const contrib = document.createElement("span");
    contrib.className = "contribution";
    contrib.textContent = "+" + (c.contribution * 100).toFixed(1) + " pts";
    li.appendChild(contrib);
    list.appendChild(li);
  }
  if (!risk.top_contributors || risk.top_contributors.length === 0) {
    const li = document.createElement("li");
    li.className = "muted";
    li.textContent = "No specific contributors identified.";
    list.appendChild(li);
  }
  $("risk-target").textContent = "Subject node: " + risk.target_node_id;
}

// -------------------------------------------------------- confirmation modal

function showPendingModal(pending) {
  $("confirm-kind").textContent = pending.kind;
  $("confirm-value").textContent = pending.value;
  $("confirm-source").textContent = pending.source;
  const modal = $("confirm-modal");
  if (typeof modal.showModal === "function" && !modal.open) {
    modal.showModal();
  }
  startCountdown();
}

function closePendingModal() {
  const modal = $("confirm-modal");
  if (modal.open) modal.close();
  state.pendingShown = null;
  stopCountdown();
}

function startCountdown() {
  stopCountdown();
  state.countdownEndsAt = Date.now() + CONFIRM_TIMEOUT_SECONDS * 1000;
  updateCountdownText();
  state.countdownTimer = setInterval(updateCountdownText, 500);
}

function stopCountdown() {
  if (state.countdownTimer) {
    clearInterval(state.countdownTimer);
    state.countdownTimer = null;
  }
}

function updateCountdownText() {
  const remaining = Math.max(0, Math.ceil((state.countdownEndsAt - Date.now()) / 1000));
  const el = $("confirm-countdown");
  if (remaining > 0) {
    el.textContent =
      "You have " + remaining + " second" + (remaining === 1 ? "" : "s") +
      " to respond. If you don't, we will treat it as a Yes.";
  } else {
    el.textContent = "Time's up — treating this as a Yes…";
    stopCountdown();
    // Server will auto-accept on its own; the next /api/jobs poll will
    // clear pending_confirmation and close the modal.
  }
}

async function resolvePending(accept) {
  // Snapshot the current pending from the modal text (which mirrors what
  // the user is looking at) — protects against races where the server
  // already moved on while the user was deciding.
  const kind = $("confirm-kind").textContent;
  const value = $("confirm-value").textContent;
  try {
    await api("POST", "/api/jobs/" + state.jobId + "/confirm",
              { kind, value, accept });
  } catch (err) {
    // 409 = stale; just close and let polling pick up the next prompt.
    if (err.status !== 409) alert("Confirmation failed: " + err.message);
  }
  closePendingModal();
}

$("confirm-accept").addEventListener("click", () => resolvePending(true));
$("confirm-deny").addEventListener("click", () => resolvePending(false));

// ---------------------------------------------------------------- cancel

$("cancel-btn").addEventListener("click", async () => {
  if (!state.jobId) return;
  if (!confirm("Cancel this assessment?")) return;
  try {
    await api("POST", "/api/jobs/" + state.jobId + "/cancel");
  } catch (err) {
    alert("Cancel failed: " + err.message);
  }
});

$("restart-btn").addEventListener("click", () => {
  // Reload — easier than resetting all the DOM state by hand.
  window.location.reload();
});

// ---------------------------------------------------------------- adviser

async function loadAdviserHistory() {
  $("adviser-loading").hidden = false;
  try {
    const data = await api("GET", "/api/jobs/" + state.jobId + "/adviser");
    renderAdviserHistory(data);
  } catch (err) {
    showError($("adviser-error"), err.message);
  } finally {
    $("adviser-loading").hidden = true;
  }
}

function renderMarkdown(text) {
  // marked + DOMPurify are loaded from CDN.  If either is unavailable
  // (offline?), fall back to plain text rendered into a <pre>.
  if (typeof marked === "undefined" || typeof DOMPurify === "undefined") {
    const pre = document.createElement("pre");
    pre.textContent = text;
    return pre.outerHTML;
  }
  const raw = marked.parse(text, { breaks: true, gfm: true });
  return DOMPurify.sanitize(raw);
}

function renderAdviserHistory(data) {
  const container = $("adviser-history");
  container.innerHTML = "";
  for (const turn of data.history) {
    const msg = document.createElement("div");
    msg.className = "msg " + turn.role;
    const role = document.createElement("span");
    role.className = "role";
    role.textContent = turn.role === "initial"
      ? "Initial assessment"
      : turn.role;
    msg.appendChild(role);
    const body = document.createElement("div");
    body.className = "markdown";
    if (turn.role === "user") {
      // User messages stay plain text — no markdown surprises from input.
      body.textContent = turn.content;
    } else {
      body.innerHTML = renderMarkdown(turn.content);
    }
    msg.appendChild(body);
    container.appendChild(msg);
  }
  container.scrollTop = container.scrollHeight;

  $("adviser-send-btn").disabled = false;
  $("adviser-question").disabled = false;
}

$("adviser-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  clearError($("adviser-error"));
  const q = $("adviser-question").value.trim();
  if (!q) return;
  $("adviser-question").value = "";
  $("adviser-send-btn").disabled = true;
  $("adviser-send-btn").setAttribute("aria-busy", "true");
  $("adviser-loading").hidden = false;
  try {
    const data = await api("POST", "/api/jobs/" + state.jobId + "/adviser",
                           { question: q });
    renderAdviserHistory(data);
  } catch (err) {
    showError($("adviser-error"), err.message);
    $("adviser-question").value = q;  // restore so user doesn't lose input
  } finally {
    $("adviser-loading").hidden = true;
    $("adviser-send-btn").removeAttribute("aria-busy");
    // renderAdviserHistory re-enables/disables based on remaining quota.
  }
});

// ---------------------------------------------------------------- bootstrap

pollSystem();
state.systemTimer = setInterval(pollSystem, SYSTEM_POLL_INTERVAL_MS);

// View an already-completed job directly: open ?job=<id> to jump to the
// final stage (risk summary + graph + adviser) without submitting the form.
const _seedJobId = new URLSearchParams(window.location.search).get("job");
if (_seedJobId) {
  state.jobId = _seedJobId;
  $("form-section").hidden = true;
  $("job-section").hidden = false;
  $("job-id").textContent = _seedJobId;
  startPolling();
}
