"""MTP decoding check and best-depth choice (plan "MTP").

At temperature 0 an MTP-k run must write the same answers as the MTP-0 run, question by question.
  exact_match_vs_mtp0 = share of questions (answered in both runs) whose answer_text is identical

The best depth for a checkpoint and level is the one with the lowest p90 total time at 8 students
in its agreement check, among completed error-free depths with the same question/seed
coverage and compatible run settings whose answers all match MTP 0. A depth that
disagrees is out however fast it is; --min-match cannot weaken this gate.

  python -m sweep.mtp_check RUN_DIR [--ref MTP0_RUN_DIR] [--no-write]
        compare one run with its MTP-0 reference (prefer the same run kind, then mtpcheck/eval,
        at the same concurrency) -> RUN_DIR/mtp_check.json, summary.json refreshed
  python -m sweep.mtp_check --all          every greedy MTP>0 run, then --best
  python -m sweep.mtp_check --best [--ckpt KEY] [--min-match 1.0]
        best depth per checkpoint x level x option -> results/mtp_best.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from sweep.registry import LEVELS, MTP_DEPTHS, config_id, parse_config_id
from sweep.summarize_run import ROOT, pct, read_jsonl, summarize

RESULTS = ROOT / "results"


def run_meta(run_dir: Path) -> dict:
    p = Path(run_dir) / "run_meta.json"
    return json.loads(p.read_text()) if p.exists() else {}


def latest_run(cid: str, kinds=("mtpcheck", "eval"), results_root: Path = RESULTS,
               exclude: Path | None = None, concurrency: int | None = 8) -> Path | None:
    """Latest complete greedy run of this config id, trying kinds in order."""
    d = Path(results_root) / "runs" / cid
    for kind in kinds:
        runs = []
        for r in sorted(d.glob(f"{kind}-*")):
            m = run_meta(r)
            if (not m or not m.get("complete") or m.get("sampling", "greedy") != "greedy"
                    or (concurrency is not None and m.get("concurrency", 8) != concurrency)
                    or (exclude and r.resolve() == Path(exclude).resolve())):
                continue
            runs.append((bool(m.get("complete")), r.name, r))
        if runs:
            return max(runs)[2]
    return None


def _first_diff(a: str, b: str) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n if len(a) != len(b) else -1


def _record_failure(record: dict, meta: dict) -> str | None:
    """Only complete, nonempty, naturally ended answers can validate decoding."""
    if record.get("error"):
        return str(record["error"])
    answer = record.get("answer_text")
    if not isinstance(answer, str) or not answer.strip():
        return "empty_answer"
    if "finish_reason" in record:
        if record["finish_reason"] != "stop":
            return f"nonterminal_answer: {record['finish_reason']!r}"
    elif "complete" in meta:
        return "missing_finish_reason"
    return None


def compare(run_k: Path, run_0: Path) -> dict:
    """Question-by-question answer agreement of run_k with the reference run_0."""
    def index(run):
        rows = read_jsonl(Path(run) / "records.jsonl")
        indexed = {(r["question_id"], r.get("seed")): r for r in rows}
        return indexed, len(rows) != len(indexed)
    (rk, dup_k), (r0, dup_0) = index(run_k), index(run_0)
    mk, m0 = run_meta(run_k), run_meta(run_0)
    incompatibilities = []
    for field in ("concurrency", "eval_sha256", "eval_sha256_16", "sampling_params",
                  "budget_tokens", "cap_tokens", "max_model_len", "answer_max_tokens"):
        if field in mk and field in m0 and mk[field] != m0[field]:
            incompatibilities.append(field)
    fingerprint_k = mk.get("eval_sha256") or mk.get("eval_sha256_16")
    fingerprint_0 = m0.get("eval_sha256") or m0.get("eval_sha256_16")
    if (fingerprint_k and fingerprint_0
            and str(fingerprint_k)[:16] != str(fingerprint_0)[:16]
            and "eval_sha256" not in incompatibilities):
        incompatibilities.append("eval_sha256")
    for meta in (mk, m0):
        if meta.get("sampling", "greedy") != "greedy" or meta.get("complete") is False:
            incompatibilities.append("sampling or incomplete run")
    if mk.get("config_id") and m0.get("config_id"):
        ck, c0 = parse_config_id(mk["config_id"]), parse_config_id(m0["config_id"])
        if any(ck[f] != c0[f] for f in ("ckpt_key", "level", "option")) or c0["k"] != 0:
            incompatibilities.append("configuration")
    keys = [key for key in rk if key in r0]
    rows, matches, think_matches = [], 0, 0
    for key in keys:
        a, b = rk[key], r0[key]
        failure = _record_failure(a, mk) or _record_failure(b, m0)
        if failure:
            rows.append({"question_id": key[0], "seed": key[1], "match": None,
                         "error": failure})
            continue
        ta, tb = a.get("answer_text") or "", b.get("answer_text") or ""
        m = ta == tb
        tm = (a.get("reasoning_text") or "") == (b.get("reasoning_text") or "")
        matches += m
        think_matches += tm
        fd = _first_diff(ta, tb)
        rows.append({"question_id": key[0], "seed": key[1], "match": m, "reasoning_match": tm,
                     "first_diff_char": fd, "len_k": len(ta), "len_0": len(tb),
                     "agree_prefix_frac": 1.0 if m else round(fd / max(1, max(len(ta), len(tb))), 4)})
    n = sum(1 for r in rows if r["match"] is not None)
    missing = len([k for k in rk if k not in r0])
    missing_k = len([k for k in r0 if k not in rk])
    pk = [r.get("total_s") for r in rk.values() if not _record_failure(r, mk)]
    p0 = [r.get("total_s") for r in r0.values() if not _record_failure(r, m0)]
    return {
        "run": str(Path(run_k).resolve().relative_to(ROOT)) if Path(run_k).resolve().is_relative_to(ROOT) else str(run_k),
        "ref_run": str(Path(run_0).resolve().relative_to(ROOT)) if Path(run_0).resolve().is_relative_to(ROOT) else str(run_0),
        "n_compared": n, "n_matching": matches, "n_errors": len(rows) - n, "n_missing_in_ref": missing,
        "n_missing_in_run": missing_k, "duplicate_keys": dup_k or dup_0,
        "incompatibilities": incompatibilities,
        "exact_match_vs_mtp0": round(matches / n, 4) if n else None,
        "all_match": (n > 0 and matches == n and missing == 0 and missing_k == 0
                      and len(rows) == n and not (dup_k or dup_0 or incompatibilities)),
        "reasoning_match_rate": round(think_matches / n, 4) if n else None,
        "mean_agree_prefix_frac": round(sum(r["agree_prefix_frac"] for r in rows if r["match"] is not None) / n, 4) if n else None,
        "p90_total_s": pct(pk, 90), "p90_total_s_ref": pct(p0, 90),
        "questions": rows,
    }


def check_run(run_dir: Path, ref: Path | None = None, write: bool = True,
              results_root: Path = RESULTS) -> dict:
    run_dir = Path(run_dir)
    m = run_meta(run_dir)
    if ref is None:
        p = parse_config_id(m["config_id"])
        ref_cid = config_id(p["ckpt_key"], p["level"], 0, p["option"])
        kinds = tuple(dict.fromkeys((m.get("kind", "mtpcheck"), "mtpcheck", "eval")))
        ref = latest_run(ref_cid, kinds=kinds, results_root=results_root, exclude=run_dir,
                         concurrency=m.get("concurrency", 8))
        if ref is None:
            raise SystemExit(f"no MTP-0 reference run for {m['config_id']} under {results_root}/runs/{ref_cid}")
    res = compare(run_dir, ref)
    if write:
        (run_dir / "mtp_check.json").write_text(json.dumps(res, indent=1))
        summarize(run_dir, do_grade=False)
    return res


def best_depth(ckpt: str, level: str, option: str | None = None, min_match: float = 1.0,
               results_root: Path = RESULTS, kinds=("mtpcheck", "eval"), *, concurrency: int = 8) -> dict:
    """The fastest depth (p90 total time) among those whose answers match MTP 0."""
    cands = {}
    for k in MTP_DEPTHS:
        run = latest_run(config_id(ckpt, level, k, option), kinds=kinds, results_root=results_root,
                         concurrency=concurrency)
        if run is None:
            continue
        s = summarize(run, do_grade=False, write=False)
        if k == 0:
            checked = compare(run, run)
            match = checked["exact_match_vs_mtp0"]
            valid = checked["all_match"]
        else:
            ref = latest_run(config_id(ckpt, level, 0, option), kinds=kinds,
                             results_root=results_root, concurrency=concurrency)
            checked = compare(run, ref) if ref else {}
            match = checked.get("exact_match_vs_mtp0")
            valid = bool(checked.get("all_match"))
        cands[k] = {"run": s["run_dir"], "p90_total_s": s["p90_total_s"], "exact_match_vs_mtp0": match,
                    "mtp_mean_accept_len": s["mtp_mean_accept_len"], "n_ok": s["n_ok"],
                    "eligible": valid and match is not None and match >= min_match and s["p90_total_s"] is not None}
    elig = {k: c for k, c in cands.items() if c["eligible"]}
    best = min(elig, key=lambda k: (elig[k]["p90_total_s"], k)) if elig else None
    return {"ckpt_key": ckpt, "level": level, "option": option, "best_k": best,
            "min_match": min_match, "depths": {str(k): c for k, c in cands.items()}}


def best_all(min_match: float = 1.0, ckpts: list[str] | None = None, results_root: Path = RESULTS) -> dict:
    groups = set()
    for meta_p in (Path(results_root) / "runs").glob("*/*/run_meta.json"):
        try:
            p = parse_config_id(meta_p.parent.parent.name)
        except ValueError:
            continue
        if not ckpts or p["ckpt_key"] in ckpts:
            groups.add((p["ckpt_key"], p["level"], p["option"]))
    out: dict = {}
    for ckpt, level, option in sorted(groups, key=lambda g: (g[0], LEVELS.index(g[1]), g[2] or "")):
        b = best_depth(ckpt, level, option, min_match, results_root)
        out.setdefault(ckpt + (f".{option}" if option else ""), {})[level] = b
    return out


def _f(x):
    return "-" if x is None else f"{x:.2f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="*")
    ap.add_argument("--ref", help="MTP-0 reference run (default: latest mtpcheck/eval run at mtp0)")
    ap.add_argument("--no-write", action="store_true", help="print only (e.g. MTP-0 vs MTP-0 noise check)")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--best", action="store_true")
    ap.add_argument("--ckpt", action="append")
    ap.add_argument("--min-match", type=float, default=1.0)
    ap.add_argument("--results-root", default=str(RESULTS))
    a = ap.parse_args()
    root = Path(a.results_root)
    dirs = [Path(d) for d in a.run_dirs]
    if a.all:
        for meta_p in sorted((root / "runs").glob("*/*/run_meta.json")):
            m = json.loads(meta_p.read_text())
            if m.get("k", 0) > 0 and m.get("sampling", "greedy") == "greedy" and m.get("kind") in ("mtpcheck", "eval"):
                dirs.append(meta_p.parent)
    for d in dirs:
        r = check_run(d, Path(a.ref) if a.ref else None, write=not a.no_write, results_root=root)
        print(f"{r['run']} vs {r['ref_run']}: exact {r['n_matching']}/{r['n_compared']} = {r['exact_match_vs_mtp0']}, "
              f"reasoning {r['reasoning_match_rate']}, mean agreeing prefix {r['mean_agree_prefix_frac']}, "
              f"errors {r['n_errors']}, p90 {_f(r['p90_total_s'])} s vs {_f(r['p90_total_s_ref'])} s")
    if a.best or a.all:
        best = best_all(a.min_match, a.ckpt, root)
        (root / "mtp_best.json").write_text(json.dumps(best, indent=1))
        for key, levels in best.items():
            for level, b in levels.items():
                ds = ", ".join(f"k{k}: p90 {c['p90_total_s']} match {c['exact_match_vs_mtp0']}"
                               for k, c in b["depths"].items())
                print(f"best {key} {level}: k={b['best_k']}  ({ds})")
    if not dirs and not (a.best or a.all):
        ap.error("give run directories, --all or --best")


if __name__ == "__main__":
    main()
