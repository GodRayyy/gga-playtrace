import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from . import build, cloud, flow, validate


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

    def test_fetch_can_wait_for_another_local_reader(self):
        with patch.object(flow.fcntl, 'flock', side_effect=[BlockingIOError(), None]), \
                patch.object(flow, 'main', return_value={'eligible': False}) as handle, \
                patch.object(flow.time, 'sleep') as sleep:
            args = SimpleNamespace(action='fetch')
            self.assertEqual(flow.monitor(args, 120), {'eligible': False})
            handle.assert_called_once_with(args)
            sleep.assert_called_once_with(1.)

    def test_contended_fetch_honours_deadline(self):
        with patch.object(flow.fcntl, 'flock', side_effect=BlockingIOError), \
                patch.object(flow.time, 'monotonic', side_effect=[0., .95, 1.01]), \
                patch.object(flow.time, 'sleep') as sleep, patch.object(flow, 'main') as handle:
            with self.assertRaises(BlockingIOError):
                flow.monitor(SimpleNamespace(action='fetch'), 1)
            self.assertAlmostEqual(sleep.call_args.args[0], .05)
            handle.assert_not_called()

    def test_remote_status_does_not_take_the_write_lock(self):
        with patch.object(flow.fcntl, 'flock') as lock, patch.object(flow, 'main', return_value={}) as handle:
            flow.monitor(SimpleNamespace(action='remote'), 0)
            lock.assert_not_called()
            handle.assert_called_once()

    def test_never_retry_a_send_or_an_error_inside_fetch(self):
        with patch.object(flow.fcntl, 'flock', side_effect=BlockingIOError), patch.object(flow, 'main') as handle:
            with self.assertRaises(BlockingIOError):
                flow.monitor(SimpleNamespace(action='batch'), 120)
            handle.assert_not_called()
        with patch.object(flow, 'main', side_effect=BlockingIOError) as handle:
            with self.assertRaises(BlockingIOError):
                flow.monitor(SimpleNamespace(action='fetch'), 120)
            handle.assert_called_once()

    def test_slow_skip_only_counts_towards_maximum(self):
        first = build.sha(b'first')[:16]
        (self.folder / 'first.jpg').write_bytes(b'first')
        (self.folder / 'last.jpg').write_bytes(b'last')
        step = dict(screen=first, events=[], ok=True, refused=None, params={}, mode='act', best=1)
        trace = [dict(step, t=0, frame=0, applied=1, tool='click', seconds=.1),
                 dict(step, t=1, frame=20, applied=27, tool='skip', seconds=.3)]
        (self.folder / 'trace.json').write_bytes(build.encoded(trace))
        row = dict(valid=True, coach_policy='upstream', seconds=2, elapsed=2, raw=1, checkpoints={'2': 1},
                   actions=1, calls=2, first_hash=first, late=None, changes=[], events={}, wait_s=0,
                   p95_s=.1, reason='', incidents=[], reader_lost=False, observer_failures=0, refusals=0,
                   coach_errors=0, reloads=0, relaunches=0, coach_calls=0)
        def check(maximum):
            row['max_s'] = maximum
            (self.folder / 'episode.json').write_bytes(build.encoded(row))
            validate._episode(self.folder, {'seconds': 2}, row, self.panel)
        check(.3)
        with self.assertRaisesRegex(ValueError, 'latency mismatch'):
            check(.1)
