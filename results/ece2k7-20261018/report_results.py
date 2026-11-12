"""Export verified real-run scores and a core-only analysis view, without model inference."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

CORE_KEYS = {'ornith9b-bf16-base', 'ornith9b-nvfp4-base', 'swift27b-bf16-base',
             'swift27b-nvfp4-base-ukisai', 'q36a3b-nvfp4-base'}


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def latency(row):
    value = row['p90_total_s']
    return 'unavailable' if value is None else f'{value:.2f} s'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--eval-file', type=Path, required=True)
    a = parser.parse_args()
    root = a.results.resolve()
    fingerprint = hashlib.sha256(a.eval_file.read_bytes()).hexdigest()
    expected = {json.loads(line)['id'] for line in a.eval_file.read_text().splitlines() if line.strip()}
    if len(expected) != 72:
        raise ValueError('this report expects the original 72-question ECE dataset')
    rows, cards = {}, {}
    for p in sorted((root/'runs').glob('*/*/run_meta.json')):
        meta = read(p)
        if meta.get('kind') != 'eval' or not meta.get('complete') or meta.get('n_questions') != 72:
            continue
        source_sha = meta.get('eval_sha256') or meta.get('eval_sha256_16')
        if not source_sha or str(source_sha)[:16] != fingerprint[:16]:
            continue
        if meta.get('judge'):
            continue
        summary, grades = read(p.with_name('summary.json')), read(p.with_name('grades_meta.json'))
        records_file = p.with_name('records.jsonl')
        if not records_file.is_file():
            continue
        try:
            records = [json.loads(line) for line in records_file.read_text().splitlines() if line.strip()]
        except ValueError:
            continue
        sampling = meta.get('sampling', 'greedy')
        seeds = set(meta.get('seeds') or [0])
        required = {(qid, seed) for qid in expected for seed in seeds}
        got = [(record.get('question_id'), record.get('seed')) for record in records]
        if (len(got) != len(required) or set(got) != required
                or grades.get('n_graded') != len(required) or grades.get('n_ungraded')):
            continue
        if sampling == 'greedy' and seeds != {0}:
            continue
        runtime = meta.get('runtime') or meta.get('vllm_version')
        if isinstance(runtime, dict):
            runtime = json.dumps(runtime, sort_keys=True)
        row = {'config_id': meta['config_id'], 'level': meta['level'], 'sampling': sampling,
               'correct': grades['n_pass'], 'samples': len(required), 'questions': 72,
               'accuracy': grades['n_pass']/len(required), 'p90_total_s': summary.get('p90_total_s'),
               'errors': meta.get('n_errors', 0), 'finish_length_rate': summary.get('finish_length_rate'),
               'runtime': runtime, 'fmt': meta.get('fmt'), 'diagnostic_only': meta.get('diagnostic_only', False),
               'run_dir': str(p.parent.relative_to(root))}
        (rows if sampling == 'greedy' else cards)[row['config_id']] = row
    columns = ['config_id', 'level', 'sampling', 'correct', 'samples', 'questions', 'accuracy',
               'p90_total_s', 'errors', 'finish_length_rate', 'runtime', 'fmt', 'diagnostic_only', 'run_dir']
    ordered = sorted(rows.values(), key=lambda row: (row['level'] != 'off', -row['accuracy'], row['p90_total_s'] or 1e9))
    for filename, data in [('scores.csv', ordered), ('confirmation_scores.csv', list(cards.values()))]:
        with (root/filename).open('w') as output:
            writer = csv.DictWriter(output, fieldnames=columns)
            writer.writeheader()
            writer.writerows(data)
    view = root/'core'
    for kind in ('runs', 'stress'):
        out = view/kind
        out.mkdir(parents=True, exist_ok=True)
        for source in (root/kind).glob('*'):
            if not source.is_dir() or source.name.split('.')[0] not in CORE_KEYS:
                continue
            link = out/source.name
            target = os.path.relpath(source, out)
            if link.is_symlink() and os.readlink(link) != target:
                link.unlink()
            if not link.exists():
                link.symlink_to(target, target_is_directory=True)
    final = read(root/'finalization.json')
    status = final.get('status', 'running')
    now = datetime.now(timezone.utc).isoformat(timespec='seconds')
    output = ['# ECE 2k7 model evaluation results', '', f'Status: **{status}**. Collected: {now}.', '',
              'Every score below covers final answers to all 72 original questions at eight concurrent students, using rule grading without a judge. Explanations are not graded. Pilots and 50-question agreement checks are excluded.', '',
              '## Thinking-off baselines', '', '| Configuration | Correct | Accuracy | p90 full answer | Errors |',
              '| --- | ---: | ---: | ---: | ---: |']
    for row in ordered:
        if row['level'] == 'off':
            output.append(f"| {row['config_id']} | {row['correct']}/72 | {row['accuracy']:.2%} | {latency(row)} | {row['errors']} |")
    output += ['', '## Reasoning runs', '', '| Configuration | Correct | Accuracy | p90 full answer | Errors |',
               '| --- | ---: | ---: | ---: | ---: |']
    for row in ordered:
        if row['level'] != 'off':
            output.append(f"| {row['config_id']} | {row['correct']}/72 | {row['accuracy']:.2%} | {latency(row)} | {row['errors']} |")
    output += ['', '## Sampling confirmation', '',
               f'{len(cards)} configurations have complete model-card runs. Coverage and aggregate scores are in [confirmation_scores.csv](confirmation_scores.csv).', '',
               '## Interpretation and scope', '',
               '- Errors count incorrect. Latency percentiles use successful requests. The E2B adapter processed all questions; one looping answer reached its token limit, and its poor score is retained.',
               '- The [answer audit](baseline_error_examples.md) found contradictory explanations in E2B adapter responses, including incorrect grounded-oscilloscope advice despite a correct final choice. Final-answer accuracy does not measure explanation quality.',
               '- The Ornith smoke adapter is diagnostic and has no four-level training gate; Gemma adapters are supplemental references.',
               '- Nemotron uses its separately recorded nightly/B12X runtime and FP8 KV. The GGUF run uses llama.cpp with a different KV allocation and remains outside core capacity/memory comparisons.',
               '- Core-only frontiers and charts are in [core](core/). Their “deployed” label means a provisional benchmark selection under the default 30-second target.',
               '- MTP depths qualify only with exact greedy agreement on every agreement question. Faster disagreeing runs remain diagnostic.',
               '- Unbuilt QLoRA and push checkpoints are absent from this test; no training or additional model-weight downloads were performed.', '',
               f'Eval SHA256: `{fingerprint}`. Full run paths and runtime details are in [scores.csv](scores.csv). Controller JSON/logs and [finalization.json](finalization.json) record completion and failures.']
    (root/'RESULTS.md').write_text('\n'.join(output)+'\n')
    print(json.dumps({'full_greedy_configs': len(rows), 'baseline_variants': sum(r['level'] == 'off' for r in rows.values()),
                      'card_configs': len(cards), 'status': status}))


if __name__ == '__main__':
    main()
