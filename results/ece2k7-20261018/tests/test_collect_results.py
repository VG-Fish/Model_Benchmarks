"""Download-only collector behavior using local subprocess transports and real artifacts."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

EXPERIMENT = Path(__file__).resolve().parents[1]
SCRIPT = EXPERIMENT / 'collect_results.py'
spec = importlib.util.spec_from_file_location('completion_fixtures', Path(__file__).with_name('test_verify_completion.py'))
fixtures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixtures)


class CollectorTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.CompletionTests('test_correct_card_coverage_and_all_three_extras_complete')
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.tmp = tempfile.TemporaryDirectory(prefix='ece-collector-')
        self.addCleanup(self.tmp.cleanup)
        self.work = Path(self.tmp.name)
        self.repo = self.work / 'project'
        self.local = self.repo / 'results/experiment'
        self.stage = self.work / 'download'
        self.local.mkdir(parents=True)
        (self.repo / 'evals').mkdir()
        shutil.copy2(self.fixture.eval, self.repo / 'evals/ece2k7.jsonl')
        for name in ('report_results.py', 'verify_completion.py'):
            shutil.copy2(EXPERIMENT / name, self.local / name)
            shutil.copy2(EXPERIMENT / name, self.fixture.root / name)
        fixtures.dump(self.fixture.root / 'finalization.json', {'status': 'confirming_model_card_sampling'})
        fixtures.dump(self.fixture.root / 'confirmation_manifest.json', {'launches': []})
        self.complete_metadata()
        self.tools = self.work / 'tools'
        self.tools.mkdir()
        self.rsync = self.tools / 'rsync'
        self.rsync.write_text('#!/usr/bin/env python3\n'
            'import json,os,pathlib,shutil,sys\n'
            'control=pathlib.Path(os.environ["COLLECTOR_TEST_CONTROL"])\n'
            'with (control/"rsync_calls.jsonl").open("a") as f:f.write(json.dumps(sys.argv[1:])+"\\n")\n'
            'if (control/"fail_transfer").exists():print("fixture transfer failed",file=sys.stderr);sys.exit(23)\n'
            'shutil.copytree(os.environ["COLLECTOR_TEST_REMOTE"],sys.argv[-1],dirs_exist_ok=True,symlinks=True)\n')
        self.rsync.chmod(0o755)
        self.rsh = self.tools / 'rsh'
        self.rsh.write_text('#!/usr/bin/env python3\n'
            'import os,pathlib\n'
            'print((pathlib.Path(os.environ["COLLECTOR_TEST_REMOTE"])/"finalization.json").read_text(),end="")\n')
        self.rsh.chmod(0o755)
        self.env = {**os.environ, 'COLLECTOR_TEST_CONTROL': str(self.work),
                    'COLLECTOR_TEST_REMOTE': str(self.fixture.root)}
        # The audit has its own real 80-configuration fixture tests. Exercise the
        # collector's subprocess contract here without replacing its artifact verifier.
        package = self.repo / 'sweep'
        package.mkdir()
        (package / '__init__.py').touch()
        (package / 'audit_mtp_grid.py').write_text(
            'import argparse,json,pathlib,sys\n'
            'p=argparse.ArgumentParser();p.add_argument("--results");p.add_argument("--eval-file");'
            'p.add_argument("--output");a=p.parse_args()\n'
            'data=json.loads((pathlib.Path(a.results)/"audit_fixture.json").read_text())\n'
            'pathlib.Path(a.output).write_text(json.dumps(data))\n'
            'sys.exit(data.pop("exit_code",0))\n')
        fixtures.dump(self.fixture.root / 'audit_fixture.json', {
            'status': 'complete', 'expected_configurations': 80,
            'agreement_complete': 80, 'capacity_complete': 80,
            'missing_configurations': [], 'integrity_errors': [], 'exit_code': 0})

    def complete_metadata(self):
        for path in self.fixture.root.glob('runs/*/*/run_meta.json'):
            value = json.loads(path.read_text())
            value['level'] = value['config_id'].split('.')[1]
            fixtures.dump(path, value)

    def command(self, *, once=True):
        command = [sys.executable, str(SCRIPT), '--local-root', str(self.local), '--repo-root', str(self.repo),
                   '--staging', str(self.stage), '--rsh', str(self.rsh), '--rsync', str(self.rsync),
                   '--remote-root', '/rowdy/experiment', '--poll-seconds', '.2']
        if once:
            command.append('--once')
        return command

    def invoke(self, want=0):
        self.complete_metadata()
        result = subprocess.run(self.command(), env=self.env, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, want, result.stderr + result.stdout)
        return json.loads((self.local / 'collector_status.json').read_text())

    def test_success_downloads_to_staging_then_rebuilds_local_report_and_core_links(self):
        status = self.invoke()
        self.assertEqual(status['successful_pulls'], 1)
        self.assertEqual(status['remote_status'], 'confirming_model_card_sampling')
        self.assertTrue((self.local / 'RESULTS.md').is_file())
        link = self.local / 'core/runs/q36a3b-nvfp4-base.off.mtp0'
        self.assertTrue(link.is_symlink())
        self.assertEqual(link.resolve(), (self.local / 'runs/q36a3b-nvfp4-base.off.mtp0').resolve())
        call = json.loads((self.work / 'rsync_calls.jsonl').read_text().splitlines()[0])
        self.assertEqual(Path(call[-1]).resolve(), self.stage.resolve())

    def test_newer_local_scripts_audits_and_root_frontier_are_preserved(self):
        local_script = self.local / 'report_results.py'
        local_script.write_text(local_script.read_text() + '\n# Preserve local reviewed source.\n')
        original = local_script.read_bytes()
        os.utime(local_script, (300, 300))
        os.utime(self.fixture.root / 'report_results.py', (100, 100))
        (self.local / 'local_audit.md').write_text('newer local audit')
        os.utime(self.local / 'local_audit.md', (300, 300))
        (self.fixture.root / 'local_audit.md').write_text('older remote copy')
        os.utime(self.fixture.root / 'local_audit.md', (100, 100))
        (self.fixture.root / 'frontier.csv').write_text('unqualified root frontier')
        (self.fixture.root / 'core').mkdir(exist_ok=True)
        (self.fixture.root / 'core/frontier.csv').write_text('qualified core frontier')
        (self.fixture.root / 'core/confirmation_frontier.csv').write_text('qualified card frontier')
        self.invoke()
        self.assertEqual(local_script.read_bytes(), original)
        self.assertEqual((self.local / 'local_audit.md').read_text(), 'newer local audit')
        self.assertFalse((self.local / 'frontier.csv').exists())
        self.assertEqual((self.local / 'core/frontier.csv').read_text(), 'qualified core frontier')
        self.assertEqual((self.local / 'core/confirmation_frontier.csv').read_text(), 'qualified card frontier')

    def test_weights_sources_and_external_symlink_destinations_are_not_written(self):
        (self.fixture.root / 'model.safetensors').write_text('weight canary')
        (self.fixture.root / 'source').mkdir()
        (self.fixture.root / 'source/module.py').write_text('source canary')
        outside = self.work / 'outside'; outside.mkdir()
        (self.local / 'escape').symlink_to(outside, target_is_directory=True)
        (self.fixture.root / 'escape').mkdir()
        (self.fixture.root / 'escape/canary').write_text('must remain outside')
        self.invoke()
        self.assertFalse((self.local / 'model.safetensors').exists())
        self.assertFalse((self.local / 'source').exists())
        self.assertFalse((outside / 'canary').exists())

    def test_failed_download_keeps_local_evidence_and_records_failure(self):
        (self.work / 'fail_transfer').touch()
        (self.local / 'evidence.txt').write_text('keep existing evidence')
        status = self.invoke(want=1)
        self.assertEqual((self.local / 'evidence.txt').read_text(), 'keep existing evidence')
        self.assertEqual(status['successful_pulls'], 0)
        self.assertIn('fixture transfer failed', status['last_error'])

    def test_complete_remote_runs_local_216_record_and_supplement_verification(self):
        self.fixture.card_fixture()
        fixtures.dump(self.fixture.root / 'confirmation_manifest.json', {'launches': fixtures.PICKS})
        fixtures.dump(self.fixture.root / 'finalization.json', {'status': 'complete'})
        status = self.invoke()
        self.assertEqual(status['state'], 'finished')
        self.assertTrue(status['verification_complete'])
        self.assertEqual(status['mtp_grid_status'], 'complete')
        verdict = json.loads((self.local / 'local_completion_verification.json').read_text())
        self.assertEqual(verdict['evidence']['card_runs'][fixtures.CID]['records'], 216)
        self.assertEqual(len(verdict['evidence']['stress_extra'][fixtures.CID]), 3)
        grid = json.loads((self.local / 'local_mtp_grid_validation.json').read_text())
        self.assertEqual(grid['agreement_complete'], 80)

    def test_terminal_remote_cannot_finish_with_missing_mtp_grid_artifacts(self):
        fixtures.dump(self.fixture.root / 'finalization.json', {'status': 'complete'})
        fixtures.dump(self.fixture.root / 'audit_fixture.json', {
            'status': 'incomplete', 'expected_configurations': 80,
            'agreement_complete': 76, 'capacity_complete': 76,
            'missing_configurations': ['swift.high.mtp3'], 'integrity_errors': [], 'exit_code': 2})
        status = self.invoke()
        self.assertEqual(status['state'], 'waiting_for_valid_local_completion')
        self.assertFalse(status['verification_complete'])
        self.assertEqual(status['mtp_grid_status'], 'incomplete')
        verdict = json.loads((self.local / 'local_completion_verification.json').read_text())
        self.assertFalse(verdict['complete'])
        self.assertTrue(any(item['kind'] == 'mtp_grid' for item in verdict['missing']))

    def test_terminal_remote_retains_mtp_integrity_failure_and_keeps_collecting(self):
        fixtures.dump(self.fixture.root / 'finalization.json', {'status': 'complete_with_failures'})
        fixtures.dump(self.fixture.root / 'audit_fixture.json', {
            'status': 'integrity_failures', 'expected_configurations': 80,
            'agreement_complete': 80, 'capacity_complete': 80,
            'missing_configurations': [], 'integrity_errors': ['saved depth differs'], 'exit_code': 1})
        status = self.invoke()
        self.assertEqual(status['state'], 'waiting_for_valid_local_completion')
        self.assertFalse(status['verification_complete'])
        grid = json.loads((self.local / 'local_mtp_grid_validation.json').read_text())
        self.assertEqual(grid['integrity_errors'], ['saved depth differs'])

    def test_needs_review_is_verified_but_collector_remains_ready_to_poll(self):
        fixtures.dump(self.fixture.root / 'confirmation_manifest.json', {'launches': fixtures.PICKS})
        fixtures.dump(self.fixture.root / 'finalization.json', {'status': 'needs_review'})
        status = self.invoke()
        self.assertEqual(status['state'], 'waiting_for_remote_review')
        self.assertFalse(status['verification_complete'])
        self.assertTrue((self.local / 'local_completion_verification.json').exists())

    def test_second_collector_cannot_replace_the_active_status(self):
        first = subprocess.Popen(self.command(once=False), env=self.env, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.PIPE, text=True)
        try:
            deadline = time.time() + 10
            while time.time() < deadline:
                path = self.local / 'collector_status.json'
                if path.exists() and json.loads(path.read_text()).get('successful_pulls') == 1:
                    break
                if first.poll() is not None:
                    self.fail(first.stderr.read())
                time.sleep(.02)
            else:
                self.fail('collector did not complete its first pull')
            second = subprocess.run(self.command(), env=self.env, text=True, capture_output=True, timeout=10)
            self.assertEqual(second.returncode, 3, second.stderr)
            self.assertEqual(json.loads(path.read_text())['collector_pid'], first.pid)
        finally:
            first.terminate()
            first.wait(timeout=10)
            first.stderr.close()


if __name__ == '__main__':
    unittest.main()
