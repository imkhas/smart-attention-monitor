/**
 * Attention Monitor Dashboard
 * Polls a local REST endpoint every 1.5 s for live status updates.
 * For demo/testing without a backend, call window.__mockStatus("focused") in the console.
 */

const POLL_URL = "http://localhost:5050/status";
const POLL_MS  = 1500;

const counts = { focused: 0, distracted: 0, absent: 0 };
let total = 0;

const card    = document.getElementById("status-card");
const icon    = document.getElementById("status-icon");
const label   = document.getElementById("status-label");
const timeEl  = document.getElementById("status-time");
const badge   = document.getElementById("connection-badge");
const logList = document.getElementById("log-list");

const ICONS = { focused: "👁", distracted: "↔", absent: "✗" };

function applyStatus(status) {
  const ts = new Date().toLocaleTimeString();

  card.className    = `status-card ${status}`;
  icon.textContent  = ICONS[status] ?? "?";
  label.className   = `status-label ${status}`;
  label.textContent = status;
  timeEl.textContent = `Last updated: ${ts}`;

  counts[status] = (counts[status] ?? 0) + 1;
  total++;
  document.getElementById("focused-pct").textContent    = pct("focused");
  document.getElementById("distracted-pct").textContent = pct("distracted");
  document.getElementById("absent-pct").textContent     = pct("absent");

  const li = document.createElement("li");
  li.className = status;
  li.innerHTML = `<span>${status.toUpperCase()}</span><span>${ts}</span>`;
  logList.prepend(li);
  if (logList.children.length > 50) logList.lastChild.remove();
}

function pct(s) {
  return total ? Math.round((counts[s] / total) * 100) + "%" : "0%";
}

async function poll() {
  try {
    const res = await fetch(POLL_URL, { signal: AbortSignal.timeout(1200) });
    if (!res.ok) throw new Error(res.statusText);
    const { status } = await res.json();
    badge.className   = "badge badge--online";
    badge.textContent = "Live";
    applyStatus(status);
  } catch {
    badge.className   = "badge badge--offline";
    badge.textContent = "Offline";
  }
}

// Expose mock for browser console testing
window.__mockStatus = applyStatus;

setInterval(poll, POLL_MS);
poll();