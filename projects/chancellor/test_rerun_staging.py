"""CPU contract tests for the GPU runner. Inference and Hub downloads are stubbed."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

RUNNER = Path(__file__).with_name('run_eval.sh').read_text()


class Staging(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        project = self.root / 'projects/chancellor'
        project.mkdir(parents=True)
        self.script = project / 'run_eval.sh'
        self.stage = self.root / 'stage'
        # Model synthetic mount points without needing root privileges.
        self.script.write_text(RUNNER)
        (project / 'glimmer-sft.yaml').write_text(Path(__file__).with_name('glimmer-sft.yaml').read_text())
        self.base = self.root / 'hub base'
        self.adapter = self.root / 'hub adapter'
        for folder, names in [(self.base, ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'model-1.safetensors']),
                              (self.adapter, ['adapter_config.json', 'adapter_model.safetensors'])]:
            folder.mkdir()
            for name in names:
                (folder / name).write_text('{}')
        (self.base / 'model.safetensors.index.json').write_text('{"weight_map":{"x":"model-1.safetensors"}}')
        self.log = self.root / 'log'
        self.hublog = self.root / 'hublog'
        self.env = {k: v for k, v in os.environ.items() if k not in ('BASE_DIR', 'ADAPTER_DIR', 'OUT_DIR', 'BASE_REPO', 'BASE_REVISION', 'ADAPTER_REPO', 'ADAPTER_REVISION', 'CHANCELLOR_EVAL_RESOLVE_ONLY')}
        self.env.update(PYTHONPATH=str(self.root), CALL_LOG=str(self.log), HUB_LOG=str(self.hublog),
                        BASE_FIXTURE=str(self.base), ADAPTER_FIXTURE=str(self.adapter),
                        STAGED_ROOT=str(self.stage), OUT_DIR=str(self.root / 'eval-out'))
        (self.root / 'huggingface_hub.py').write_text('''import json, os

def snapshot_download(repo_id, **kwargs):
    kwargs['repo_id'] = repo_id
    if kwargs['local_files_only'] and not os.environ.get('USE_HUB_CACHE'):
        raise FileNotFoundError('cache miss')
    with open(os.environ['HUB_LOG'], 'a') as f:
        f.write(json.dumps(kwargs) + '\\n')
    return os.environ['BASE_FIXTURE' if kwargs['repo_id'].startswith('meta-models/') else 'ADAPTER_FIXTURE']
''')
        (project / 'infer.py').write_text('''import json, os, sys
from pathlib import Path
with open(os.environ['CALL_LOG'], 'a') as f:
    f.write(json.dumps(sys.argv[1:]) + '\\n')
Path(sys.argv[sys.argv.index('--out') + 1]).write_text('stub\\n')
''')
        (project / 'bench.py').write_text('print("{}")\n')

    def run_eval(self, **overrides):
        return subprocess.run(['bash', str(self.script)], cwd=self.root, env=self.env | overrides,
                              capture_output=True, text=True)

    def check_pair(self, base, adapter):
        calls = [json.loads(line) for line in self.log.read_text().splitlines()]
        self.assertEqual(len(calls), 6)
        self.assertEqual(len(list((self.root / 'eval-out').glob('*-metrics.json'))), 6)
        for i, seed in enumerate(('617', '618', '619')):
            for j, args in enumerate(calls[2*i:2*i+2]):
                self.assertEqual(args[args.index('--seed') + 1], seed)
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
            ('meta-models/Muse-Glimmer-30B', '1297fd7dfeac4598948a5d15886968435c81c2b7', False),
            ('IAmGodIAm/chancellor-judge-glimmer-lora', '3d3046adbe9556c4eab5c12b9b80e07c9621e602', False)])
        self.check_pair(self.base, self.adapter)

    def test_mounted_defaults_avoid_hub(self):
        self.stage.mkdir()
        base, adapter = self.stage/'base', self.stage/'adapter'
        base.symlink_to(self.base, target_is_directory=True)
        adapter.symlink_to(self.adapter, target_is_directory=True)
        p = self.run_eval()
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertFalse(self.hublog.exists())
        self.check_pair(base, adapter)

    def test_explicit_local_paths_take_priority_and_avoid_hub(self):
        self.stage.mkdir()
        (self.stage/'base').mkdir()
        (self.stage/'adapter').mkdir()
        p = self.run_eval(BASE_DIR=str(self.base), ADAPTER_DIR=str(self.adapter))
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertFalse(self.hublog.exists())
        self.check_pair(self.base, self.adapter)

    def test_missing_explicit_shard_stops_without_hub_or_inference(self):
        (self.base/'model-1.safetensors').unlink()
        p = self.run_eval(BASE_DIR=str(self.base), ADAPTER_DIR=str(self.adapter))
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('explicit path', p.stderr)
        self.assertFalse(self.hublog.exists())
        self.assertFalse(self.log.exists())

    def test_incomplete_staged_base_falls_through_to_cache(self):
        (self.stage/'base').mkdir(parents=True)
        (self.stage/'base'/'config.json').write_text('{}')
        p = self.run_eval(USE_HUB_CACHE='1')
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn('[hf-cache]', p.stderr)
        self.assertEqual(len(self.hublog.read_text().splitlines()), 2)
        self.check_pair(self.base, self.adapter)

    def test_incomplete_downloaded_adapter_stops_before_inference(self):
        (self.adapter/'adapter_model.safetensors').write_bytes(b'')
        p = self.run_eval()
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('adapter: no valid adapter found', p.stderr)
        self.assertFalse(self.log.exists())


if __name__ == '__main__':
    unittest.main()
