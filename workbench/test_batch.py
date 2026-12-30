import contextlib
import io
import json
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

    def test_cli_separates_sdk_notices_from_json(self):
        output, errors = io.StringIO(), io.StringIO()
        def sdk_status(name):
            print('SDK update available')
            return SimpleNamespace(status='RUNNING')
        self.api.kernels_status.side_effect = sdk_status
        with patch.object(flow.sys, 'argv', ['gga', 'remote']), \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            flow.cli()
        self.assertEqual(json.loads(output.getvalue()), dict(lab=build.LAB, state='RUNNING'))
        self.assertEqual(errors.getvalue(), 'SDK update available\n')
        self.api.kernels_status.assert_called_once_with(build.LAB)

    def pending(self):
        (self.folder / 'receipt.json').unlink()
        cfg = build.settings()
        intent = dict(lab=build.LAB, build=self.root.name, stage='screen', accelerator=cfg['machine_shape'])
        (self.folder / 'requested.json').write_bytes(build.encoded(intent))
        (self.folder / 'inputs.json').write_bytes(build.encoded(cfg))
        meta = SimpleNamespace(ref=build.LAB, id=cloud.LAB_ID, current_version_number=10, **{
            k: cfg[k] for k in ('enable_gpu', 'enable_tpu', 'is_private', 'enable_internet',
                                'machine_shape', 'docker_image')})
        for k in ('dataset', 'kernel', 'model', 'competition'):
            setattr(meta, k + '_data_sources', list(reversed(cfg[k + '_sources'])))
        return SimpleNamespace(metadata=meta, blob=SimpleNamespace(source=build.encoded(self.lab)))

    def test_inspect_missing_receipt_does_not_admit_or_resend(self):
        snapshot = self.pending()
        args = SimpleNamespace(action='remote', progress=True, build=None, stage=None)
        before = {p: p.read_bytes() for p in self.folder.iterdir()}
        with patch.object(flow, 'current', return_value=(self.root, 'screen', self.panel, self.lab)), \
                patch.object(cloud, '_latest', return_value=snapshot):
            result = flow.monitor(args, 0)
            self.assertEqual(result, dict(build=self.root.name, stage='screen', request_unconfirmed=True,
                                         latest_ref=build.LAB + '/10', latest_state='COMPLETE',
                                         code_match=True, settings_match=True))
            self.api.kernels_status.assert_called_once_with(build.LAB + '/10')
            snapshot.metadata.model_data_sources = ['different']
            snapshot.blob.source = build.encoded(build.notebook({'evaluate': 'pass', 'boot': 'pass'}, {}))
            result = flow.monitor(args, 0)
            self.assertFalse(result['settings_match'])
            self.assertFalse(result['code_match'])
        with self.assertRaisesRegex(ValueError, 'Already requested'):
            cloud.batch(self.root, 'screen', self.lab, True)
        self.api.kernels_output.assert_not_called()
        self.assertEqual({p: p.read_bytes() for p in self.folder.iterdir()}, before)

    def test_unconfirmed_request_requires_the_approved_lab(self):
        snapshot = self.pending()
        with patch.object(cloud, '_latest', return_value=snapshot) as latest:
            snapshot.metadata.is_private = False
            with self.assertRaisesRegex(ValueError, 'privacy'):
                cloud.pending_status(self.root, 'screen')
            self.api.kernels_status.assert_not_called()
            path = self.folder / 'requested.json'
            path.write_bytes(build.encoded(dict(build.read(path), stage='blind')))
            with self.assertRaisesRegex(ValueError, 'Mismatched'):
                cloud.pending_status(self.root, 'screen')
            latest.assert_called_once()

    def test_concurrent_receipt_wins_and_also_blocks_duplicate_send(self):
        snapshot = self.pending()
        receipt = self.folder / 'receipt.json'
        def update(ref):
            receipt.write_bytes(build.encoded(dict(build.read(self.folder / 'requested.json'), version=10)))
            return SimpleNamespace(status='QUEUED')
        self.api.kernels_status.side_effect = update
        with patch.object(cloud, '_latest', return_value=snapshot):
            with self.assertRaisesRegex(ValueError, 'changed during inspection'):
                cloud.pending_status(self.root, 'screen')
        (self.folder / 'requested.json').unlink()
        with self.assertRaisesRegex(ValueError, 'Already requested'):
            cloud.batch(self.root, 'screen', self.lab, True)

    def test_transient_status_denial_on_fetch(self):
        ref = build.LAB + '/9'
        denied = ValueError(f"Cannot access kernel '{ref}' (Permission 'kernels.get' was denied).")
        self.api.kernels_status.side_effect = [denied, SimpleNamespace(status='RUNNING')]
        with patch.object(cloud.time, 'sleep') as wait:
            self.assertEqual(self.fetch(), dict(ref=ref, state='RUNNING'))
            wait.assert_called_once_with(2)
        self.assertEqual([c.args for c in self.api.kernels_status.call_args_list], [(ref,), (ref,)])
        self.api.kernels_output.assert_not_called()
        self.api.kernels_pull.assert_not_called()
        self.assertFalse((self.folder / 'requested.json').exists())

    def test_status_retry_is_bounded_and_specific(self):
        ref = build.LAB + '/9'
        denied = ValueError(f"Cannot access kernel '{ref}' (Permission 'kernels.get' was denied). More details.")
        with patch.object(cloud.time, 'sleep') as wait:
            self.api.kernels_status.side_effect = denied
            with self.assertRaisesRegex(ValueError, 'denied'):
                cloud.status(self.api, ref)
            self.assertEqual(self.api.kernels_status.call_count, 3)
            self.assertEqual([c.args for c in wait.call_args_list], [(2,), (6,)])
            wait.reset_mock()
            for name, error in [(build.LAB, denied), (ref, ValueError('Invalid version'))]:
                self.api.kernels_status.reset_mock()
                self.api.kernels_status.side_effect = error
                with self.assertRaises(ValueError):
                    cloud.status(self.api, name)
                self.api.kernels_status.assert_called_once_with(name)
            wait.assert_not_called()

    def test_failed_run_preserves_diagnostics(self):
        self.api.kernels_status.return_value.status = 'ERROR'
        result = self.fetch()
        self.assertEqual(result['state'], 'ERROR')
        folder = Path(result['diagnostic'])
        self.assertTrue(list(folder.glob('*.log')))
        self.assertEqual(len(list(folder.glob('*.zip'))), 2)
        self.assertFalse(list(self.root.glob('*.zip')))

    def test_transient_log_and_output_denials_preserve_diagnostics(self):
        ref = build.LAB + '/9'
        denied = ValueError(f"Cannot access kernel '{ref}' (Permission 'kernels.get' was denied).")
        self.api.kernels_status.return_value.status = 'ERROR'
        self.api.kernels_logs.side_effect = [denied, 'verified example log']
        def output(*args, **kwargs):
            if self.api.kernels_output.call_count == 1:
                raise denied
            return self.output(*args, **kwargs)
        self.api.kernels_output.side_effect = output
        with patch.object(cloud.time, 'sleep') as wait:
            result = self.fetch()
        self.assertEqual([c.args for c in wait.call_args_list], [(2,), (2,)])
        self.assertEqual([c.args for c in self.api.kernels_logs.call_args_list], [(ref,), (ref,)])
        attempts = self.api.kernels_output.call_args_list
        self.assertEqual(len(attempts), 2)
        self.assertEqual(attempts[0].args[0], attempts[1].args[0])
        self.assertEqual(attempts[0].kwargs, attempts[1].kwargs)
        self.assertNotEqual(attempts[0].args[1], attempts[1].args[1])
        folder = Path(result['diagnostic'])
        self.assertEqual(next(folder.glob('*.log')).read_text(), 'verified example log')
        self.assertEqual(len(list(folder.glob('*.zip'))), 2)
        self.assertFalse((self.folder / 'verified.json').exists())
        self.assertFalse(list(self.root.glob('*.zip')))

    def signed_error(self, status=403, url='https://www.kaggleusercontent.com/kf/1/hidden/file.zip'):
        from requests import HTTPError, Response
        response = Response()
        response.status_code, response.url = status, url
        return HTTPError(f'{status} download failed for url: {url}', response=response)

    def test_output_refresh_discards_partial_download(self):
        def download(ref, dest, **kwargs):
            if self.api.kernels_output.call_count == 1:
                self.files = dict(screen1=b'partial')
                self.output(ref, dest, **kwargs)
                (Path(dest) / 'failed.log').write_text('old')
                raise self.signed_error()
            self.files = dict(screen2=b'final')
            self.output(ref, dest, **kwargs)
            (Path(dest) / 'good.log').write_text('new')
        self.api.kernels_output.side_effect = download
        ref = build.LAB + '/9'
        with tempfile.TemporaryDirectory() as tmp, patch.object(cloud.time, 'sleep') as wait:
            blobs = cloud.download(self.api, ref, Path(tmp), self.root, 'screen')
            self.assertEqual(blobs, dict(screen2=b'final'))
            self.assertEqual([p.name for p in Path(tmp).glob('*.log')], ['good.log'])
            wait.assert_called_once_with(2)
        attempts = self.api.kernels_output.call_args_list
        self.assertEqual([c.args[0] for c in attempts], [ref, ref])
        self.assertEqual(attempts[0].kwargs, attempts[1].kwargs)
        self.assertFalse((self.folder / 'verified.json').exists())

    def test_output_refresh_stops_on_permanent_error(self):
        from requests import HTTPError
        with patch.object(cloud.time, 'sleep') as wait:
            self.api.kernels_output.side_effect = self.signed_error()
            with self.assertRaises(HTTPError):
                self.fetch()
            self.assertEqual(self.api.kernels_output.call_count, 3)
            self.assertEqual([c.args for c in wait.call_args_list], [(2,), (6,)])
            wait.reset_mock()
            for error in (self.signed_error(404), self.signed_error(url='https://api.kaggle.com/v1'),
                          self.signed_error(url='https://www.kaggleusercontent.com.example.org/kf/1/hidden')):
                self.api.kernels_output.reset_mock()
                self.api.kernels_output.side_effect = error
                with self.assertRaises(HTTPError):
                    self.fetch()
                self.api.kernels_output.assert_called_once()
            self.api.kernels_status.side_effect = self.signed_error()
            with self.assertRaises(HTTPError):
                self.fetch()
            wait.assert_not_called()
        self.assertFalse(list(self.root.glob('*.zip')))
        self.assertFalse((self.folder / 'verified.json').exists())

    def test_cli_omits_signed_urls_and_paths(self):
        self.assertEqual(flow.error_text(self.signed_error()), '403 download failed for url: [URL omitted]')
        self.assertEqual(flow.error_text(OSError('url: /kf/123/hidden.zip timed out')),
                         'url: [URL omitted] timed out')
        self.assertEqual(flow.error_text(ValueError('Invalid version')), 'Invalid version')

    def test_exhausted_log_denial_still_saves_output(self):
        ref = build.LAB + '/9'
        denied = ValueError(f"Cannot access kernel '{ref}' (Permission 'kernels.get' was denied).")
        self.api.kernels_status.return_value.status = 'ERROR'
        self.api.kernels_logs.side_effect = denied
        with patch.object(cloud.time, 'sleep') as wait:
            result = self.fetch()
        self.assertEqual([c.args for c in wait.call_args_list], [(2,), (6,)])
        self.assertEqual(self.api.kernels_logs.call_count, 3)
        self.api.kernels_output.assert_called_once()
        folder = Path(result['diagnostic'])
        self.assertIn('logs unavailable', build.read(next(folder.glob('*.json')))['reason'])
        self.assertEqual(len(list(folder.glob('*.zip'))), 2)

    def test_read_retry_blocks_writes(self):
        with self.assertRaisesRegex(ValueError, 'read-only'):
            cloud._kernel_read(self.api, 'kernels_push', build.LAB)
        self.assertFalse(self.api.mock_calls)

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

    def monitor_fetch(self, events, seconds=600):
        args = SimpleNamespace(action='fetch', build=self.root.name, stage='screen')
        with patch.object(flow, 'main', side_effect=events), patch.object(flow, 'RUNS', self.root.parent):
            return flow.monitor(args, seconds)

    def test_wait_recovers_after_confirmed_batch_becomes_unavailable(self):
        ref = build.LAB + '/9'
        running = dict(ref=ref, state='RUNNING')
        denied = cloud.StatusUnavailable(ref, 'denied')
        done = dict(eligible=False)
        with patch.object(flow.time, 'sleep') as sleep, contextlib.redirect_stderr(io.StringIO()) as errors:
            sequence = [running, denied, denied, running, denied, done]
            self.assertEqual(self.monitor_fetch(sequence), done)
            self.assertEqual([c.args for c in sleep.call_args_list], [(45,)] * 5)
            self.assertEqual(errors.getvalue().count('status unavailable'), 3)
            self.assertNotIn('denied', errors.getvalue())

    def test_wait_requires_previous_success_and_unchanged_receipt(self):
        ref = build.LAB + '/9'
        active = dict(ref=ref, state='QUEUED')
        denied = cloud.StatusUnavailable(ref, 'denied')
        with patch.object(flow.time, 'sleep') as sleep, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(cloud.StatusUnavailable):
                self.monitor_fetch([denied])
            sleep.assert_not_called()
            for error in (cloud.StatusUnavailable(build.LAB + '/10', 'other'), ValueError('unrelated')):
                with self.assertRaisesRegex(ValueError, str(error)):
                    self.monitor_fetch([active, error])
            receipt = self.folder / 'receipt.json'
            receipt.write_bytes(build.encoded(dict(build.read(receipt), version=10)))
            with self.assertRaisesRegex(ValueError, 'receipt changed'):
                self.monitor_fetch([active])

    def test_wait_limits_misses_and_obeys_deadline(self):
        ref = build.LAB + '/9'
        active = dict(ref=ref, state='RUNNING')
        denied = cloud.StatusUnavailable(ref, 'denied')
        with patch.object(flow.time, 'sleep') as sleep, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(cloud.StatusUnavailable):
                self.monitor_fetch([active, denied, denied, denied])
            self.assertEqual(sleep.call_count, 3)
            for times, calls in (([0., 0., 50.], 1), ([0., 0., 40., 91.], 2)):
                sleep.reset_mock()
                with patch.object(flow.time, 'monotonic', side_effect=times):
                    with self.assertRaises(cloud.StatusUnavailable):
                        self.monitor_fetch([active, denied], 90)
                self.assertEqual(sleep.call_count, calls)

    def test_confirmed_fetch_only_retries_status_reads_outside_lock(self):
        ref = build.LAB + '/9'
        denied = ValueError(f"Cannot access kernel '{ref}' (Permission 'kernels.get' was denied).")
        self.api.kernels_status.side_effect = [SimpleNamespace(status='RUNNING'), denied, denied, denied,
                                               SimpleNamespace(status='COMPLETE')]
        args = SimpleNamespace(action='fetch', build=self.root.name, stage='screen')
        report = dict(eligible=False, archives={k: build.sha(v) for k, v in self.files.items()})
        def check_lock(delay):
            if delay == 45:
                with (self.root.parent / '.lock').open('a') as lock:
                    flow.fcntl.flock(lock, flow.fcntl.LOCK_EX | flow.fcntl.LOCK_NB)
        with patch.object(flow, 'RUNS', self.root.parent), patch.object(flow, 'main', side_effect=lambda *_: self.fetch()), \
                patch.object(flow.time, 'sleep', side_effect=check_lock) as sleep, contextlib.redirect_stderr(io.StringIO()), \
                patch('workbench.evidence.checked'), patch('workbench.evidence.review', return_value=report):
            self.assertEqual(flow.monitor(args, 180), report)
        self.assertEqual(build.read(self.folder / 'verified.json')['archives'], report['archives'])
        self.assertEqual([c.args for c in sleep.call_args_list], [(45,), (2,), (6,), (45,)])
        self.assertEqual([c.args for c in self.api.kernels_status.call_args_list], [(ref,)] * 5)
        self.api.kernels_pull.assert_called_once()
        self.api.kernels_output.assert_called_once()
        self.assertFalse((self.folder / 'requested.json').exists())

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


class OpeningRecovery(unittest.TestCase):
    def setUp(self):
        from . import session
        self.session = session
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / 'screen1'
        self.dest = self.root / 'example/base'
        self.dest.mkdir(parents=True)
        self.first = dict(phase='screen1', game='example', variant='base', seconds=10, seed=1)
        self.job = dict(self.first)
        (self.root / 'jobs.json').write_bytes(build.encoded([self.job]))
        self.bad = dict(self.first, valid=False, coach_policy='upstream', reason='missing or unstable reader',
                        elapsed=10., reader_lost=dict(count=1, reason='reader returned no state', at_s=2.1),
                        reloads=1, relaunches=0, incidents=[], refusals=0, observer_failures=None, coach_errors=0)
        self.steps = [dict(t=2., frame=40, applied=144, ok=True, refused=None, dropped=[dict(code='reload')])]
        self.ready = Mock()
        self.calls = []

    def play(self, cfg, dest):
        self.assertFalse(any(dest.iterdir()))
        self.calls.append(dict(cfg))
        row = dict(self.bad, **cfg)
        (dest / 'episode.json').write_bytes(build.encoded(row))
        (dest / 'trace.json').write_bytes(build.encoded(self.steps))
        return row

    def run_job(self):
        play = self.session._screen_runner(self.play, self.first, 'base', self.ready)
        with contextlib.redirect_stdout(io.StringIO()) as log:
            result = play(self.job, self.dest)
        return result, log.getvalue()

    def test_single_recovery_preserves_both_failures_and_budget(self):
        row, log = self.run_job()
        self.assertFalse(row['valid'])
        self.assertEqual(log.strip(), 'GGA_RECOVERY screen1 initial')
        self.assertEqual(self.calls, [self.first, self.first])
        self.ready.assert_called_once_with()
        for f in ('trace.json', 'episode.json'):
            self.assertEqual((self.root / 'excluded/initial' / f).read_bytes(), (self.dest / f).read_bytes())

    def test_recovery_is_independent_of_scores(self):
        for score in (0, 1, 1000, None):
            row = dict(self.bad, raw=score, normalized=score)
            self.assertTrue(self.session._lost_opener(self.first, row, self.steps, 'base'))

    def test_reader_loss_during_a_longer_decision(self):
        self.steps[0].update(t=1.6, frame=32)
        self.steps.append(dict(t=7.2, frame=144, ok=True, refused=None, dropped=[]))
        self.assertTrue(self.session._lost_opener(self.first, self.bad, self.steps, 'base'))
        self.steps[1]['frame'] += 4
        self.assertFalse(self.session._lost_opener(self.first, self.bad, self.steps, 'base'))

    def test_opening_requires_the_reload_interval(self):
        for attrs in (dict(frame=None), dict(frame=40.), dict(applied=None), dict(applied=144.),
                      dict(frame=44,t=2.2), dict(frame=41,t=2.05), dict(applied=140),
                      dict(applied=148), dict(applied=145), dict(applied=204), dict(applied=44)):
            trace = [dict(self.steps[0], **attrs)]
            self.assertFalse(self.session._lost_opener(self.first, self.bad, trace, 'base'), attrs)

    def test_wrong_failure_never_retried(self):
        for change in (dict(valid=True), dict(phase='screen2'), dict(variant='candidate'),
                       dict(elapsed=2.6), dict(incidents=['timeout']), dict(reloads=2),
                       dict(observer_failures=1), dict(reason='network'), dict(reader_lost=None),
                       dict(coach_errors=1), dict(refusals=1), dict(seed=2), dict(relaunches=1)):
            self.assertFalse(self.session._lost_opener(self.first, dict(self.bad, **change), self.steps, 'base'))
        for changes in (dict(t=1.), dict(ok=False), dict(dropped=[]), dict(dropped=[dict(code='other')])):
            trace = [dict(self.steps[0], **changes)]
            self.assertFalse(self.session._lost_opener(self.first, self.bad, trace, 'base'))

    def test_never_replace_a_valid_result(self):
        self.bad.update(valid=True, raw=0, reader_lost=None, reason='')
        row, log = self.run_job()
        self.assertTrue(row['valid'])
        self.assertEqual((self.calls, log), ([self.first], ''))
        self.ready.assert_not_called()

    def test_no_recovery_after_other_work(self):
        (self.root / 'rows.json').write_text('[]')
        row, log = self.run_job()
        self.assertFalse(row['valid'])
        self.assertEqual((self.calls, log), ([self.first], ''))
        self.ready.assert_not_called()

    def test_no_recovery_for_candidate(self):
        self.first.update(variant='new')
        self.job.update(variant='new')
        self.run_job()
        self.assertEqual(len(self.calls), 1)
        self.ready.assert_not_called()

    def test_invalid_exclusion_is_rejected(self):
        self.run_job()
        folder = self.root / 'excluded'
        file = folder / 'initial/episode.json'
        file.write_bytes(build.encoded(dict(self.bad, valid=True)))
        with self.assertRaisesRegex(ValueError, 'invalid screen recovery'):
            validate._excluded(folder, self.first, SimpleNamespace(BASE='base'))
        (folder / 'other').mkdir()
        with self.assertRaisesRegex(ValueError, 'unexpected excluded'):
            validate._excluded(folder, self.first, SimpleNamespace(BASE='base'))


class Progress(unittest.TestCase):
    def setUp(self):
        from . import progress
        self.progress = progress
        self.ref = 'user/example/12'
        self.build = 'ab' * 10
        self.jobs = [dict(game='example', variant=v) for v in ('base', 'new')]
        self.lines = ['SGLang pid 100', 'GGA_STARTUP wait_s=60 shards=3/5',
                      'Flash-Next ready at notebook 118s', f'GGA_TRIAL {self.build} screen',
                      'GGA_STEP example base 0.2 0 {}', 'GGA_RESULT example base 10 True {}',
                      'GGA_STEP example new 1.6 5 {}']
        self.api = Mock(spec=['kernels_logs', 'kernels_logs_stream'])

    def check(self, state='RUNNING', seconds=1):
        return self.progress.sample(self.api, self.ref, state, self.build, 'screen', self.jobs, seconds)

    def stream(self, lines):
        self.api.kernels_logs_stream.return_value = (dict(data=x) for x in lines)

    def test_one_excluded_opening_does_not_advance_progress(self):
        marker = 'GGA_RECOVERY screen1 initial'
        lost = 'GGA_RESULT example base 7 False {} missing or unstable reader'
        self.stream(self.lines[:5] + [lost, marker] + self.lines[4:])
        current = self.check()
        self.assertTrue(current['recovered'])
        self.assertEqual(current['observed_results'], 1)
        self.assertEqual(current['game_time_s'], 1.6)
        for lines in (self.lines + [marker], self.lines[:5] + [lost, marker, lost, marker]):
            self.stream(lines)
            self.assertEqual(self.check()['last_marker'], 'incomplete_log')

    def test_redacted_progress(self):
        self.stream(['private text'] + self.lines + ['type a secret here'])
        self.assertEqual(self.check(), dict(ready_s=118, last_marker='step', shards='3/5', wait_s=60,
                                            observed_results=1, expected=2, game_time_s=1.6))
        self.api.kernels_logs_stream.assert_called_once_with(self.ref)
        self.api.kernels_logs.assert_not_called()

    def test_startup_extension_marker(self):
        self.stream(self.lines[:2] + ['GGA_STARTUP limit_s=4200', 'GGA_STARTUP limit_s=99999'])
        result = self.check()
        self.assertEqual((result['limit_s'], result['shards'], result['last_marker']), (4200, '3/5', 'loading'))

    def test_slow_load_marker(self):
        self.stream(['GGA_STARTUP slow_read wait_s=721 shards=5/38',
                     'RuntimeError: Model startup timed out after sustained slow shard reads'])
        self.assertEqual(self.check(), dict(expected=2, observed_results=0, slow_read=True,
                                            wait_s=721, shards='5/38', last_marker='startup_timeout'))
        self.stream(['GGA_STARTUP slow_read wait_s=721 shards=7/2'])
        self.assertNotIn('slow_read', self.check())

    def test_finished(self):
        rows = self.lines + ['GGA_RESULT example new 30 True']
        self.api.kernels_logs.return_value = json.dumps([dict(data='\n'.join(rows))])
        finished = self.check('COMPLETE')
        self.assertEqual(finished['observed_results'], 2)
        self.assertNotIn('game_time_s', finished)
        self.api.kernels_logs.assert_called_once_with(self.ref)
        self.api.kernels_logs_stream.assert_not_called()
        self.api.kernels_logs.return_value = json.dumps([
            dict(data='Loading checkpoint shards: 50% | 2/4 [00:10]\rRuntimeError: Model startup timed out')])
        timeout = self.check('ERROR')
        self.assertEqual((timeout['last_marker'], timeout['shards']), ('startup_timeout', '2/4'))

    def test_reject_mixed_or_partial(self):
        self.stream(self.lines + [self.lines[3]])
        self.assertEqual(self.check(), {'last_marker': 'unexpected_trial'})
        self.stream([self.lines[3].replace('screen', 'blind')])
        self.assertEqual(self.check(), {'last_marker': 'unexpected_trial'})
        self.stream([self.lines[3], self.lines[-1]])
        self.assertEqual(self.check()['last_marker'], 'incomplete_log')
        self.stream(['GGA_RESULT example new 2 True', 'GGA_STARTUP wait_s=60 shards=5/2'])
        self.assertEqual(self.check(), dict(observed_results=0, expected=2, last_marker='loading', wait_s=60))

    def test_absent_or_failed_log(self):
        self.assertEqual(self.check('QUEUED'), {'last_marker': None})
        self.api.kernels_logs_stream.assert_not_called()
        self.api.kernels_logs.assert_not_called()
        self.api.kernels_logs.return_value = 'invalid'
        self.assertEqual(self.check('ERROR'), {'log_unavailable': True})
        self.api.kernels_logs_stream.side_effect = OSError('private detail')
        self.assertEqual(self.check(), {'log_unavailable': True})

    def test_empty_logs_leave_count_unknown(self):
        for rows in ([], ['not a progress marker'], ['GGA_RESULT example base 10 True']):
            self.stream(rows)
            self.assertEqual(self.check(), {'log_unavailable': True})
        self.api.kernels_logs.return_value = '[]'
        self.assertEqual(self.check('COMPLETE'), {'log_unavailable': True})
        self.stream(self.lines[:4])
        self.assertEqual(self.check()['observed_results'], 0)

    def test_timeout_without_marker_leaves_count_unknown(self):
        def timed_out():
            yield {'data': 'notice'}
            raise self.progress.EndOfSample()
        self.api.kernels_logs_stream.return_value = timed_out()
        self.assertEqual(self.check(), {'log_unavailable': True})

    def test_blocked_stream_releases_alarm(self):
        import signal
        import time
        old = signal.getsignal(signal.SIGALRM)
        def blocked():
            yield dict(data=self.lines[0])
            time.sleep(1)
        self.api.kernels_logs_stream.return_value = blocked()
        result = self.check(seconds=.05)
        self.assertEqual(result['last_marker'], 'server_launched')
        self.assertEqual(signal.getsignal(signal.SIGALRM), old)
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL), (0., 0.))
        with patch('signal.getitimer', return_value=(1., 0.)):
            self.assertEqual(self.check(), {'log_unavailable': True})

    def test_receipt_pins_status_and_stream(self):
        args = SimpleNamespace(action='remote', progress=True, build=None, stage=None)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/self.build
            stage = root/'screen'
            stage.mkdir(parents=True)
            path = stage/'receipt.json'
            rec = dict(lab=build.LAB, stage='screen', build=self.build, version=12)
            panel = SimpleNamespace(PHASES=['screen1', 'blind1'], schedule=lambda s: self.jobs)
            api = Mock(spec=['kernels_status', 'kernels_logs_stream'])
            api.kernels_status.return_value = SimpleNamespace(status='RUNNING')
            api.kernels_logs_stream.return_value = iter([dict(data=self.lines[0])])
            with patch.object(flow, 'current', return_value=(root, 'screen', panel, None)), \
                    patch.object(cloud, 'client', return_value=api), patch.object(cloud, 'LAB_ID', 1):
                with self.assertRaisesRegex(ValueError, 'No receipt'):
                    flow.monitor(args, 0)
                path.write_bytes(build.encoded(dict(rec, stage='blind')))
                with self.assertRaisesRegex(ValueError, 'receipt'):
                    flow.monitor(args, 0)
                api.kernels_status.assert_not_called()
                path.write_bytes(build.encoded(rec))
                res = flow.monitor(args, 0)
                self.assertEqual(res['log']['expected'], 2)
                self.assertEqual(res['ref'], build.LAB + '/12')
                api.kernels_status.assert_called_once_with(res['ref'])
                api.kernels_logs_stream.assert_called_once_with(res['ref'])
                self.assertEqual(list(stage.iterdir()), [path])
