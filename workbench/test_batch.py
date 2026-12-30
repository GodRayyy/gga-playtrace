import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from . import build, cloud, flow


class Batch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / 'aabbcc'
        self.folder = self.root / 'screen'
        self.folder.mkdir(parents=True)
        self.panel = SimpleNamespace(PHASES=['screen1', 'screen2'])
        self.lab = build.notebook({'boot': 'pass', 'evaluate': 'pass'}, {})
        (self.folder / 'lab.ipynb').write_bytes(build.encoded(self.lab))
        receipt = dict(lab=build.LAB, build=self.root.name, stage='screen', version=9)
        (self.folder / 'receipt.json').write_bytes(build.encoded(receipt))
        self.api = Mock(spec=['kernels_status', 'kernels_pull', 'kernels_output', 'kernels_logs'])
        self.api.kernels_status.return_value = SimpleNamespace(status='COMPLETE')
        self.api.kernels_logs.return_value = 'model startup failed'
        self.api.kernels_pull.side_effect = self.pull
        self.api.kernels_output.side_effect = self.output
        self.files = dict(screen1=b'one', screen2=b'two')
        self.remote = self.lab
        for obj, key, value in ((cloud, 'LAB_ID', 99), (build, 'LAB_ID', 99), (flow, 'RUNS', self.root),
                                (cloud, 'client', lambda: self.api)):
            mock = patch.object(obj, key, value)
            mock.start()
            self.addCleanup(mock.stop)

    def pull(self, ref, dest, **kwargs):
        self.assertEqual(ref, build.LAB + '/9')
        (Path(dest) / 'kernel-metadata.json').write_bytes(build.encoded(build.settings()))
        (Path(dest) / build.LIVE.name).write_bytes(build.encoded(self.remote))

    def output(self, ref, dest, file_pattern, **kwargs):
        self.assertEqual(ref, build.LAB + '/9')
        for phase, data in self.files.items():
            name = f'gga-playtrace/{self.root.name}/{phase}.zip'
            self.assertRegex(name, file_pattern)
            path = Path(dest) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    def fetch(self):
        return cloud.fetch(self.root, 'screen', self.panel)

    def test_failed_run_preserves_diagnostics(self):
        self.api.kernels_status.return_value.status = 'ERROR'
        result = self.fetch()
        self.assertEqual(result['state'], 'ERROR')
        folder = Path(result['diagnostic'])
        self.assertTrue(list(folder.glob('*.log')))
        self.assertEqual(len(list(folder.glob('*.zip'))), 2)
        self.assertFalse(list(self.root.glob('*.zip')))

    def test_wrong_source(self):
        self.remote = build.notebook({'boot': 'different=1', 'evaluate': 'pass'}, {})
        with self.assertRaisesRegex(ValueError, 'Remote code mismatch'):
            self.fetch()
        self.api.kernels_output.assert_not_called()

    def test_partial_result(self):
        self.files.pop('screen2')
        with self.assertRaisesRegex(ValueError, 'Missing'):
            self.fetch()
        self.assertTrue(list((self.folder / 'diagnostics/9').glob('screen1-*.zip')))
        self.assertFalse(list(self.root.glob('*.zip')))

    def test_invalid_second_zip_does_not_publish_first(self):
        with patch('workbench.evidence.checked', side_effect=[[], zipfile.BadZipFile('invalid')]):
            with self.assertRaisesRegex(ValueError, 'not admitted'):
                self.fetch()
        self.assertFalse(list(self.root.glob('*.zip')))
        self.assertFalse((self.folder / 'verified.json').exists())

    def test_fetch_once(self):
        report = dict(archives={k: build.sha(v) for k, v in self.files.items()})
        with patch('workbench.evidence.checked'), patch('workbench.evidence.review', return_value=report):
            self.assertEqual(self.fetch(), report)
        self.assertTrue((self.folder / 'verified.json').exists())
        with patch.object(cloud, 'review', return_value=report):
            self.assertEqual(self.fetch(), report)
        self.api.kernels_output.assert_called_once()
        (self.root / 'screen2.zip').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'archives changed'):
            self.fetch()

    def test_wait_ends_on_completion(self):
        states = [dict(state=state, ref='lab/9') for state in ('QUEUED', 'RUNNING')] + [dict(eligible=False)]
        with patch.object(flow, 'main', side_effect=states), patch.object(flow.time, 'sleep') as sleep:
            self.assertEqual(flow.monitor(None, 120), states[-1])
            self.assertEqual(sleep.call_count, 2)
