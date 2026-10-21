# ECE 2k7 Research Reports

A static, Vercel-ready report index. It supports text search, filtering by report type, and sorting by publish date, type, or title. Each report lives in its own directory and can bring its own data and downloads.

## Add a report

1. Create a directory under `reports/` and place the report's HTML, assets, and data there.
2. Add an entry to `reports.json` with a unique `id`, `title`, `type`, ISO `publishedAt` and `updatedAt` dates, `summary`, `tags`, and relative `path`. `platform`, `coverage`, and `status` are optional display fields.
3. Open the index locally and confirm the new entry is searchable, filterable, and opens at the expected path.

The first entry is the GB10 Experiment Atlas. Its source snapshot and exported CSV files are preserved under `reports/gb10-experiment-atlas/`.

## Local checks

```sh
node --test tests/report-directory.test.js
node --check src/app.js
node --check src/report-directory.js
python3 -m json.tool reports.json >/dev/null
```

Serve this directory with any static file server, such as `python3 -m http.server 8000`, then open `http://localhost:8000`.
