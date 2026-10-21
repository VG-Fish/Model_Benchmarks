const assert = require("node:assert/strict");
const test = require("node:test");
const { filterReports, sortReports } = require("../src/report-directory.js");

const reports = [
  { title: "Zeta Notes", type: "Training", publishedAt: "2026-03-01", summary: "Adapter run" },
  { title: "Atlas", type: "Model Benchmarks", publishedAt: "2026-06-12", summary: "GB10 model results" },
  { title: "Alpha Notes", type: "Training", publishedAt: "2026-03-01", summary: "Other run" },
];

test("filters reports by type and case-insensitive text", () => {
  assert.deepEqual(
    filterReports(reports, { type: "Training", query: "ALPHA" }).map((report) => report.title),
    ["Alpha Notes"],
  );
});

test("sorts by date, type, and title without mutating the source list", () => {
  const originalTitles = reports.map((report) => report.title);

  assert.deepEqual(sortReports(reports, "newest").map((report) => report.title), ["Atlas", "Alpha Notes", "Zeta Notes"]);
  assert.deepEqual(sortReports(reports, "oldest").map((report) => report.title), ["Alpha Notes", "Zeta Notes", "Atlas"]);
  assert.deepEqual(sortReports(reports, "type").map((report) => report.title), ["Atlas", "Alpha Notes", "Zeta Notes"]);
  assert.deepEqual(sortReports(reports, "title").map((report) => report.title), ["Alpha Notes", "Atlas", "Zeta Notes"]);
  assert.deepEqual(reports.map((report) => report.title), originalTitles);
});
