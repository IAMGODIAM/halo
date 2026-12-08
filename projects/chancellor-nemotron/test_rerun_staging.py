"""CPU contract tests for the Nemotron GPU runner. Inference and Hub downloads are stubbed.

Port of the ft-meta Chancellor test_rerun_staging.py (Sarah, IAMGODIAM/halo
projects/chancellor/test_rerun_staging.py) to the Nemotron runner
(projects/chancellor-nemotron/run_eval.sh). The runner under test is
single-seed — the paired-eval driver loops the seeds — so these tests
stage one seed (617) and assert the resolver contract:

  * a clean checkout downloads two pinned, anonymous snapshots
    (base from the recipe, adapter from ADAPTER_REPO/ADAPTER_REVISION)
    with token=False;
  * a valid staged base + a local adapter avoid the Hub entirely;
  * a staged base missing a shard fails closed WITHOUT Hub or inference;
  * a staged base holding only config.json fails closed (the live hole:
    the old check selected it as [staged], exit 0);
  * an incomplete downloaded adapter stops before any inference;
  * --eval-file is passed through to infer (the holdout path).
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

RUNNER = Path(__file__).with_name('run_eval.sh').read_text()
BASE_REPO = 'nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16'
BASE_REVISION = 'a9904d24bcc1d289a1950fa9d2b978c47cf903b9'
ADAPTER_REPO = 'IAmGodIAm/chancellor-judge-nemotron-lora'
ADAPTER_REVISION = 'feedface00000000000000000000000000000000'


class Staging(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        project = self.root / 'projects/chancellor-nemotron'
        project.mkdir(parents=True)
        self.script = project / 'run_eval.sh'
        self.script.write_text(RUNNER)
        (project / 'nemotron-sft.yaml').write_text(
            f'model_name_or_path: {BASE_REPO}\nmodel_revision: {BASE_REVISION}\n')
        self.base = self.root / 'hub base'
        self.adapter = self.root / 'hub adapter'
        for folder, names in [(self.base, ['config.json', 'tokenizer.json',
                                           'tokenizer_config.json', 'model-1.safetensors']),
                              (self.adapter, ['adapter_config.json', 'adapter_model.safetensors'])]:
            folder.mkdir()
            for name in names:
                (folder / name).write_text('{}')
        (self.base / 'model.safetensors.index.json').write_text(
            '{"weight_map":{"x":"model-1.safetensors"}}')
        self.log = self.root / 'log'
        self.hublog = self.root / 'hublog'
        # A `python` shim, so the runner's `python` calls work even where
        # only `python3` exists.
        self.shimdir = self.root / 'shim'
        self.shimdir.mkdir()
        python = shutil.which('python') or shutil.which('python3')
        (self.shimdir / 'python').symlink_to(python)
        self.env = {k: v for k, v in os.environ.items()
                    if k not in ('BASE_DIR', 'ADAPTER_DIR', 'OUT_DIR', 'BASE_REPO',
                                 'BASE_REVISION', 'ADAPTER_REPO', 'ADAPTER_REVISION')}
        self.env.update(PATH=f'{self.shimdir}:{os.environ["PATH"]}',
                        PYTHONPATH=str(self.root), CALL_LOG=str(self.log),
                        HUB_LOG=str(self.hublog),
                        BASE_FIXTURE=str(self.base), ADAPTER_FIXTURE=str(self.adapter),
                        ADAPTER_REPO=ADAPTER_REPO, ADAPTER_REVISION=ADAPTER_REVISION,
                        OUT_DIR=str(self.root / 'eval-out'))
        (self.root / 'huggingface_hub.py').write_text('''import json, os

def snapshot_download(repo_id, **kwargs):
    with open(os.environ['HUB_LOG'], 'a') as f:
        f.write(json.dumps({'repo_id': repo_id, 'revision': kwargs.get('revision'),
                            'token': kwargs.get('token')}) + '\\n')
    return os.environ['BASE_FIXTURE' if repo_id.startswith('nvidia/') else 'ADAPTER_FIXTURE']
''')
        (project / 'infer.py').write_text('''import json, os, sys
from pathlib import Path
with open(os.environ['CALL_LOG'], 'a') as f:
    f.write(json.dumps(sys.argv[1:]) + '\\n')
Path(sys.argv[sys.argv.index('--out') + 1]).write_text('stub\\n')
''')
        (project / 'bench.py').write_text('''import sys
from pathlib import Path
Path(sys.argv[sys.argv.index('--out') + 1]).write_text('{}\\n')
''')

    def run_eval(self, *args, **overrides):
        out = self.root / 'eval-out'
        return subprocess.run(['bash', str(self.script), '--seed', '617',
                               '--out-dir', str(out), *args],
                              cwd=self.root, env=self.env | overrides,
                              capture_output=True, text=True)

    def check_pair(self, base, adapter):
        calls = [json.loads(line) for line in self.log.read_text().splitlines()]
        self.assertEqual(len(calls), 2)
        # The runner names metrics files <arm>_<seed>_metrics.json
        # (underscore, matching the repo's evidence convention).
        self.assertEqual(len(list((self.root / 'eval-out').glob('*_metrics.json'))), 2)
        for j, args in enumerate(calls):
            self.assertEqual(args[args.index('--seed') + 1], '617')
            self.assertEqual(args[args.index('--model-dir') + 1], str(base))
            if j:
                self.assertEqual(args[args.index('--adapter-dir') + 1], str(adapter))
            else:
                self.assertNotIn('--adapter-dir', args)

    def test_clean_checkout_uses_two_pinned_anonymous_snapshots(self):
        p = self.run_eval()
        self.assertEqual(p.returncode, 0, p.stderr)
        calls = [json.loads(line) for line in self.hublog.read_text().splitlines()]
        self.assertEqual([(c['repo_id'], c['revision'], c['token']) for c in calls], [
            (BASE_REPO, BASE_REVISION, False),
            (ADAPTER_REPO, ADAPTER_REVISION, False)])
        self.check_pair(self.base, self.adapter)

    def test_staged_base_and_local_adapter_avoid_hub(self):
        p = self.run_eval('--adapter-dir', str(self.adapter), BASE_DIR=str(self.base))
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertFalse(self.hublog.exists())
        self.check_pair(self.base, self.adapter)

    def test_missing_explicit_shard_stops_without_hub_or_inference(self):
        (self.base / 'model-1.safetensors').unlink()
        p = self.run_eval('--adapter-dir', str(self.adapter), BASE_DIR=str(self.base))
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('incomplete', p.stderr)
        self.assertFalse(self.hublog.exists())
        self.assertFalse(self.log.exists())

    def test_config_only_staged_base_fails_closed(self):
        only_config = self.root / 'only-config'
        only_config.mkdir()
        (only_config / 'config.json').write_text('{}')
        p = self.run_eval('--adapter-dir', str(self.adapter), BASE_DIR=str(only_config))
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('incomplete', p.stderr)
        self.assertFalse(self.hublog.exists())
        self.assertFalse(self.log.exists())

    def test_incomplete_downloaded_adapter_stops_before_inference(self):
        (self.adapter / 'adapter_model.safetensors').unlink()
        p = self.run_eval()
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('adapter', p.stderr)
        self.assertFalse(self.log.exists())

    def test_eval_file_passes_through_to_infer(self):
        holdout = self.root / 'holdout.jsonl'
        holdout.write_text('{}\n')
        p = self.run_eval('--adapter-dir', str(self.adapter),
                          '--eval-file', str(holdout), BASE_DIR=str(self.base))
        self.assertEqual(p.returncode, 0, p.stderr)
        calls = [json.loads(line) for line in self.log.read_text().splitlines()]
        self.assertEqual(len(calls), 2)
        for args in calls:
            self.assertEqual(args[args.index('--eval-file') + 1], str(holdout))


if __name__ == '__main__':
    unittest.main()
