"use strict";

const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (char) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
})[char]);
const formatDate = (value) => new Date(`${value}T12:00:00Z`).toLocaleDateString("en-GB", {
  day: "2-digit", month: "short", year: "numeric", timeZone: "UTC",
});

async function startArchive() {
  const list = document.querySelector("#report-list");
  const search = document.querySelector("#report-search");
  const typeFilter = document.querySelector("#type-filter");
  const sort = document.querySelector("#report-sort");
  const empty = document.querySelector("#empty-state");
  const error = document.querySelector("#error-state");
  let reports;

  try {
    const response = await fetch("reports.json");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    reports = await response.json();
    if (!Array.isArray(reports)) throw new Error("Report index must be a list");
  } catch (cause) {
    error.hidden = false;
    document.querySelector("#result-count").textContent = "Report index unavailable";
    return;
  }

  const types = [...new Set(reports.map((report) => report.type))].sort((a, b) => a.localeCompare(b));
  for (const type of types) typeFilter.insertAdjacentHTML("beforeend", `<option value="${esc(type)}">${esc(type)}</option>`);
  document.querySelector("#report-total").textContent = String(reports.length).padStart(2, "0");
  document.querySelector("#type-total").textContent = String(types.length).padStart(2, "0");
  const latest = reports.map((report) => report.updatedAt).sort().at(-1);
  document.querySelector("#latest-update").textContent = latest ? formatDate(latest) : "—";

  function render() {
    const matching = window.ReportDirectory.filterReports(reports, { type: typeFilter.value, query: search.value });
    const visible = window.ReportDirectory.sortReports(matching, sort.value);
    document.querySelector("#result-count").textContent = `${visible.length} ${visible.length === 1 ? "report" : "reports"}`;
    empty.hidden = visible.length > 0;
    list.innerHTML = visible.map((report, index) => `
      <article class="report-card">
        <div class="card-index">${String(index + 1).padStart(2, "0")}<span></span></div>
        <div class="card-main">
          <div class="card-kicker"><span class="type-badge">${esc(report.type)}</span><span>${esc(report.status || "Report")}</span></div>
          <h3><a href="${esc(report.path)}">${esc(report.title)}</a></h3>
          <p class="card-summary">${esc(report.summary)}</p>
          <div class="tag-list">${(report.tags || []).map((tag) => `<span>${esc(tag)}</span>`).join("")}</div>
        </div>
        <div class="card-details">
          <div><span>PUBLISHED</span><b>${esc(formatDate(report.publishedAt))}</b></div>
          <div><span>UPDATED</span><b>${esc(formatDate(report.updatedAt))}</b></div>
          <div><span>PLATFORM</span><b>${esc(report.platform || "—")}</b></div>
          <div><span>COVERAGE</span><b>${esc(report.coverage || "—")}</b></div>
          <a class="open-report" href="${esc(report.path)}">Open report <span>↗</span></a>
        </div>
      </article>`).join("");
  }

  search.addEventListener("input", render);
  typeFilter.addEventListener("change", render);
  sort.addEventListener("change", render);
  render();
}

startArchive();
