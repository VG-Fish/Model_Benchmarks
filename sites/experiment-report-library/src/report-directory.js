"use strict";

function filterReports(reports, { type = "all", query = "" } = {}) {
  const needle = String(query).trim().toLocaleLowerCase();
  return reports.filter((report) => {
    const matchesType = type === "all" || report.type === type;
    const searchable = [report.title, report.type, report.summary, ...(report.tags || [])]
      .join(" ")
      .toLocaleLowerCase();
    return matchesType && (!needle || searchable.includes(needle));
  });
}

function sortReports(reports, order = "newest") {
  const copy = [...reports];
  const byTitle = (a, b) => a.title.localeCompare(b.title);
  const byDate = (a, b, direction) => direction * (Date.parse(a.publishedAt) - Date.parse(b.publishedAt));

  if (order === "oldest") return copy.sort((a, b) => byDate(a, b, 1) || byTitle(a, b));
  if (order === "type") {
    return copy.sort((a, b) => a.type.localeCompare(b.type) || byDate(a, b, -1) || byTitle(a, b));
  }
  if (order === "title") return copy.sort(byTitle);
  return copy.sort((a, b) => byDate(a, b, -1) || byTitle(a, b));
}

if (typeof module !== "undefined" && module.exports) module.exports = { filterReports, sortReports };
if (typeof window !== "undefined") window.ReportDirectory = { filterReports, sortReports };
