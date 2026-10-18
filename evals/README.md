# Eval items and grading

One eval set is one JSONL file, one item per line. `sweep/grade.py` reads it, checks it against this schema, and grades every answer in a run. The same grader grades QLoRA training traces and 9B-pref samples, so their items use this schema too.

- `placeholder.jsonl`: the 24 quant_compare items converted to this schema (built by `convert_quant_compare.py`). It gives the same verdicts as `quant_qlora/quant_compare/checks.py`; `sweep/tests/test_grade_equiv.py` checks this.
- [`ece2k7.jsonl`](ece2k7.jsonl): 72 original Purdue ECE 20007 topic-aligned questions (48 numeric, 24 multiple choice), all rule-graded without a judge. See the [questions and answer key](ece2k7.md) and [official-source research](ece2k7_sources.md). The detailed manuals require Purdue authentication; these are supplemental questions, with current-semester lab numbering unverified.

Select the ECE 20007 set explicitly with `--eval-file evals/ece2k7.jsonl` in `sweep.run_eval` or `sweep.pipeline`. Keep it held out from training, including its answers and paraphrases. Use a separate results root for it; existing placeholder runs and budgets do not certify this dataset. Defaults remain on the placeholder fixture.

## Item

```json
{"id": "numeric_01_rc_time_constant",
 "category": "numeric",
 "messages": [{"role": "system", "content": "..."},
              {"role": "user", "content": "... retrieved context inline ..."}],
 "grading": {"type": "numeric", "value": 0.047, "unit": "s", "rel_tol": 0.02}}
```

| Field | Meaning |
| --- | --- |
| `id` | Unique string. Records refer to it as `question_id`. |
| `category` | Free text; grades are averaged per category in `grades_meta.json`. |
| `messages` | The chat sent to the model: system prompt, then user turns with any retrieved context inline. It must end with a user turn. |
| `grading` | How the answer is graded; one of the four types below. Leave it out and the item is graded by the judge only. |

Optional extra fields (`source`, `reference`, `notes`, ...) are allowed and ignored by the rules.

The grader sees only the answer text, never the reasoning block. Before any rule runs, the answer is normalised: LaTeX (`\text{}`, `\Omega`, `\mu`, `\times`, `\frac`, `\pm`, `\boxed`, `$`), Unicode (µ/μ, Ω/Ω, −/–, ×, superscripts, non-breaking spaces) and markdown bold are turned into plain text. Regexes in `rubric` and strings in `exact` are matched against this normalised text.

An empty answer scores 0 under every rule type.

## `exact`

```json
{"type": "exact", "answers": ["B"], "match": "choice"}
```

| Field | Default | Meaning |
| --- | --- | --- |
| `answers` | required | Accepted answers (strings). |
| `match` | `final` | `final`: the final stated answer (the last `\boxed{}`, else the line after the last "final answer" / "the answer is" / "Answer:" marker, else the last non-empty line) must equal an accepted answer. `full`: the whole answer must equal one. `contains`: an accepted answer appears as a whole word or phrase. `choice`: a multiple-choice letter A to H is pulled from the final answer ("the answer is (B)", "**B**", "Option B", a bare "B") and compared. |
| `case_sensitive` | `false` | Compare case. Comparison ignores surrounding punctuation, markdown and repeated spaces. |

## `numeric`

```json
{"type": "numeric", "value": 4700, "unit": "ohm", "rel_tol": 0.02}
```

| Field | Default | Meaning |
| --- | --- | --- |
| `value` | required | Correct value in base SI units (0.047 for 47 ms). |
| `unit` | `""` | Canonical unit the answer must state: `s Hz V A ohm W F H dB % deg rad rad/s bps`. `""` (or missing) accepts any unit or none; `"none"` accepts only unitless numbers. |
| `rel_tol` / `abs_tol` | 0 | Passes when `math.isclose(answer, value, rel_tol, abs_tol)`. At least one is required. With `value` 0 and no `abs_tol`, `rel_tol` is used as the absolute tolerance. |
| `pick` | `final` | Which number counts. `final`: the last number with the right unit inside the final-answer segment (`\boxed{}` or after a "final answer"/"the answer is"/"Answer:" marker), else the last one with the right unit in the whole answer. `first`: the first one. `any`: any number with the right unit within tolerance passes (lenient; the checks.py behaviour). |
| `ranges` | `strict` | A range ("4.5-5 V", "4.5–5 V", "4.5 to 5 V", "between 4.5 and 5 V") is one quantity. `strict`: both ends must be within tolerance. `contains`: the value lies in the range (or an end is within tolerance). `endpoints`: either end counts as a separate number. |
| `sign` | `strict` | `ignore` compares magnitudes, so -5 V passes for 5 V. Under `strict` a wrong sign fails. |

Number parsing: plain, comma-grouped (`4,700`), decimals (`.5`), scientific (`4.7e-2`, `4.7 × 10^-2`, `4.7\times10^{-2}`, `4.7×10⁻²`); SI prefixes p n u µ m k M G before a unit (`4.7 kΩ`, `47ms`, `726 us`); spelled units (`ohms`, `volts`, `seconds`, `kilohm`, `megohm`); resistor shorthand (`4.7k`, `10K`, `1M` without a unit read as ohms, RKM codes like `4k7`); `47 ± 1 ms` gives 47 ms (the tolerance number is dropped); a unitless first end of a range takes the second end's prefix and unit. A number in the wrong unit never passes (`detail.wrong_unit` is set when the right value appears with the wrong unit). A wrong SI prefix is a wrong value (4.7 ms is not 47 ms).

## `rubric`

```json
{"type": "rubric", "mode": "all",
 "criteria": [{"id": "floating", "any": ["float", "undefined", "high[- ]impedance"]},
              {"id": "pullup", "any": ["pull[- ]?up"], "weight": 2},
              {"id": "no_giveaway", "none": ["\\b47\\s*ms\\b"]},
              {"id": "tau", "numeric": {"value": 0.047, "unit": "s", "rel_tol": 0.02}}]}
```

Each criterion has exactly one check:

| Check | Met when |
| --- | --- |
| `any: [regex, ...]` | at least one regex matches |
| `all: [regex, ...]` | every regex matches |
| `none: [regex, ...]` | no regex matches (forbidden content: a wrong claim, a leaked answer) |
| `numeric: {...}` | the numeric spec above passes |

Regexes are Python `re`, case-insensitive unless `"case_sensitive": true`; `"literal": true` matches the strings literally. `id` and `weight` (default 1) are optional.

| `mode` | Pass | Score |
| --- | --- | --- |
| `all` (default) | every criterion met | 1 or 0 |
| `any` | at least one met | 1 or 0 |
| `k_of_n` (needs `k`) | at least `k` met | 1 or 0 |
| `weighted` (needs `threshold` in 0..1) | weighted fraction met ≥ threshold | the weighted fraction |

## `judge`

```json
{"type": "judge",
 "rubric": "Correct if it says the input floats and a pull-up or pull-down fixes it.",
 "reference": "Optional reference answer or key facts."}
```

For answers no rule can grade, such as explanations. With the judge on (`--judge`), the judge model reads the question, `reference`, `rubric` (a default rubric when missing) and the answer, and replies `{"verdict": "correct|partially_correct|incorrect", "score": 0..1, "reason": "..."}`. Score is the judge's score; the answer passes when the verdict is `correct`. With the judge off, the item is `ungraded` (score `null`) and leaves the accuracy average. The judge never overrides a rule: `exact`, `numeric` and `rubric` items are graded by rules whether the judge is on or off.

## Grades

`python -m sweep.grade <run_dir>` writes `<run_dir>/grades.jsonl`, one row per record, in record order:

```json
{"question_id": "numeric_01_rc_time_constant", "record_idx": 5, "category": "numeric",
 "score": 1.0, "method": "numeric", "detail": {"pass": true, "value": 0.047, "unit": "s", "rel_err": 0.0}}
```

- `score` is in 0..1, or `null` when `method` is `ungraded` (judge off, judge failed twice, or the question is not in the eval file). Averages skip `null`.
- `detail.pass` is the pass/fail verdict; training-trace and preference filters should use it (`sweep.grade.is_correct`).
- An answer that is a list (several samples) is graded per sample: `score` is the mean, `detail.samples` holds each grade.

and `<run_dir>/grades_meta.json`: `judge` (model or null), `judge_url`, `judge_served_root`, `judge_prompt_version`, `rules_version`, `eval_file`, `eval_sha256`, counts (`n_records`, `n_graded`, `n_ungraded`, `n_pass`), `mean_score`, `by_method`, `by_category`, `missing_items`, `unknown_questions`, `forced_mix`, `graded_at`.

## Writing new items

- Prefer `numeric` with `pick: final` for computed answers, and give `value` in base units.
- A tutor that guides instead of telling may never state the number. For those items use a `rubric` with `none` criteria for the leaked answer and `any` criteria for the steps it should mention, or a `judge` item.
- Keep regexes tolerant of spelling (`pull[- ]?up`) and test them: `python -c "from sweep.grade import load_eval, grade_answer; ..."`.
- `load_eval` rejects unknown types, units, modes, bad regexes and duplicate ids, so `python -c "from sweep.grade import load_eval; load_eval('evals/x.jsonl')"` checks a new file.
