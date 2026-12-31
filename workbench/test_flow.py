import base64
import contextlib
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from . import build, cloud, evidence, flow, upstream


class PracticeStyles(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=Path(tmp.name)
        self.harness=root/'lab'
        self.harness.mkdir()
        (self.harness/'lab.ready').touch()
        self.game=root/'source'
        (self.game/'css').mkdir(parents=True)
        (self.game/'index.html').write_bytes(b'<link href="css/game.min.css" rel="stylesheet">')
        (self.game/'css/game.css').write_bytes(b'body { margin: 0 }')
        (self.game/'logic.js').write_bytes(b'void 0')
        self.env={}
        exec(upstream.script('practice_styles'),self.env)
        self.env['PRACTICE_STYLES']={'demo':self.pins()}

    def pins(self):
        return tuple(build.sha((self.game/f).read_bytes()) for f in ('index.html','css/game.css'))

    def stage(self):
        return self.env['practice_layout'](self.harness,self.game,'demo')

    def test_private_copy(self):
        prior=self.pins()
        result=self.stage()
        self.assertEqual(self.stage(),result)
        self.assertTrue(result.is_relative_to(self.harness.resolve()))
        self.assertFalse((self.game/'css/game.min.css').exists())
        self.assertEqual(self.pins(),prior)
        self.assertEqual((self.game/'css/game.css').read_bytes(),(result/'css/game.min.css').read_bytes())
        self.assertEqual((self.game/'logic.js').read_bytes(),(result/'logic.js').read_bytes())
        self.assertIs(self.env['practice_layout'](self.harness,self.game,'other'),self.game)

    def test_existing_bundle_and_changed_input(self):
        bundle=self.game/'css/game.min.css'
        bundle.write_bytes(b'different')
        with self.assertRaises(ValueError):
            self.stage()
        self.assertEqual(bundle.read_bytes(),b'different')
        bundle.unlink()
        (self.game/'css/game.css').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            self.stage()

    def test_modified_overlay(self):
        result=self.stage()
        (result/'logic.js').write_bytes(b'new code')
        with self.assertRaises(ValueError):
            self.stage()
        self.assertEqual((self.game/'logic.js').read_bytes(),b'void 0')

    def test_private_target(self):
        fn=self.env['practice_layout']
        with self.assertRaises(RuntimeError):
            fn(self.game,self.game,'demo')
        (self.harness/'lab.ready').unlink()
        with self.assertRaises(RuntimeError):
            self.stage()
        self.assertFalse((self.harness/'.practice-layout').exists())

    def test_link_rejected(self):
        (self.harness/'.practice-layout').symlink_to(self.game,target_is_directory=True)
        with self.assertRaises(ValueError):
            self.stage()
        self.assertFalse((self.game/'demo').exists())

    def test_installation_point(self):
        src=upstream.practice_script()
        compile(src,'practice','exec')
        self.assertEqual(src.count('src=practice_layout(harness,src,key)'),1)
        self.assertLess(src.index('src=practice_layout('),src.index('link.symlink_to(src'))
        with patch.object(upstream,'script',return_value='other'):
            with self.assertRaisesRegex(ValueError,'installer changed'):
                upstream.practice_script()

    @unittest.skipUnless(upstream.SOURCE.exists(), 'Needs pinned model source')
    def test_lab_only(self):
        parts=upstream.base_cells()
        self.assertFalse(any('practice_layout' in s for s in parts.values()))
        lab=upstream.lab_cells(parts)
        self.assertEqual([k for k,v in lab.items() if 'practice_layout' in v],['jam'])


@unittest.skipUnless(upstream.SOURCE.exists(), 'Run ./gga upstream for integration tests')
class Workbench(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.info, self.panel, self.release, self.payload = build.assemble('main')
        self.doc = build.render(self.info, self.payload, 'screen')
        self.root = self.tmp / self.info['build']
        build.immutable(self.root / 'identity.json', build.encoded(self.info))
        build.immutable(self.root / 'screen/lab.ipynb', build.encoded(self.doc))

    def test_pinned_build(self):
        self.assertEqual(self.info, build.assemble('main')[0])
        other = build.assemble('repeat')[0]
        self.assertNotEqual(self.info['build'], other['build'])
        self.assertEqual(self.info['candidate'], other['candidate'])
        self.assertEqual(self.info['runtime'], other['runtime'])
        release = build.sources(self.release)
        self.assertEqual(release['select'].strip(), 'Agent=' + build.variant.agent_name(build.PARTS))
        self.assertTrue(set(release).isdisjoint({'jam', 'design', 'benchmark', 'evaluate'}))
        self.assertIn('_prime_requests', self.payload[0])
        self.assertTrue(all('_prime_requests' not in text for text in release.values()))
        for name in build.PARTS:
            self.assertEqual(release[name], self.payload[2][name])
        self.assertEqual(len(self.doc['cells']), 2)
        self.assertTrue(all(not c['outputs'] for c in self.doc['cells']))

    def test_session_rerun(self):
        events = []
        def start(key, cells):
            self.assertEqual(cells, self.payload[1])
            ns['_prime_requests'] = prime
            ns['start_session'](key, {'boot': "MANAGER=manager\nevents.append('loaded')"})
        prime = Mock()
        ns = dict(events=events, chromium=SimpleNamespace(wait=lambda: 0), RERUN=False,
                  manager=SimpleNamespace(ready=lambda: True, backend=True, relaunches=0),
                  BACKGROUND_COACH=SimpleNamespace(available=lambda: True),
                  _flash_healthy=lambda timeout: True, OpeningAgent=object(), start=start)
        boot, evaluate = build.sources(self.doc).values()
        boot = boot.replace('\nstart_session(', '\nstart(')
        exec(boot, ns)
        exec(boot, ns)
        prime.assert_called_once_with()
        ns['manager'].relaunches += 1
        exec(boot, ns)
        self.assertEqual(prime.call_count, 2)
        self.assertEqual(events, ['loaded'])
        run = ns['run_trial']
        def evaluate_mock(key, build_id, stage, cells):
            self.assertEqual(cells, self.payload[2])
            fake = """
assert 'counter' not in globals()
counter=1
ARMS={BASE:OpeningAgent}
def play_one(cfg,dest):
    raise AssertionError
def run_and_export(phase):
    events.append((BUILD_ID,phase))
    return {'complete':True}
def check_grade(stage):
    events.append(stage)
"""
            run(key, build_id, stage, dict(design=cells['design'], benchmark=fake))
        ns['run_trial'] = evaluate_mock
        exec(evaluate, ns)
        exec(evaluate, ns)
        self.assertEqual(events[1:4], [(self.root.name, 'screen1'), (self.root.name, 'screen2'), 'screen'])
        self.assertEqual(events[1:4], events[4:])
        with self.assertRaises(RuntimeError):
            run('other', self.root.name, 'screen', {})
        ns['_flash_healthy'] = lambda timeout: False
        ns['time'] = SimpleNamespace(sleep=lambda seconds: None)
        with self.assertRaises(RuntimeError):
            exec(evaluate, ns)

    def test_live_preserved(self):
        live = self.tmp / 'live.ipynb'
        saved = build.read(self.root / 'screen/lab.ipynb')
        saved['cells'][0]['execution_count'] = 1
        saved['cells'][1]['execution_count'] = 2
        live.write_bytes(build.encoded(saved))
        updated = build.render(self.info, self.payload, 'blind')
        with patch.object(flow, 'RUNS', self.tmp), patch.object(flow, 'LIVE', live):
            flow.save_live(self.doc)
            self.assertEqual(build.read(live), saved)
            flow.save_live(updated)
            self.assertEqual(build.read(live)['cells'][0], saved['cells'][0])
            self.assertIsNone(build.read(live)['cells'][1]['execution_count'])
            self.assertEqual(len(list((self.root / 'screen').glob('saved-*.ipynb'))), 1)
            saved['cells'][0]['source'] = ['user_change=1']
            live.write_bytes(build.encoded(saved))
            with self.assertRaises(ValueError):
                flow.save_live(updated)
            self.assertEqual(build.read(live), saved)

    @unittest.skipUnless('fixtures' in build.CONFIG, 'Private replay archives are optional')
    def test_real_replay(self):
        panel = build.design_module(upstream.script('design'))
        panel.TEST = 'v64'
        panel.ACTIONS = {'early', 'navigation', 'probe'}
        old = self.tmp / '05c7fbbc8ff62874'
        html = []
        for name in ('screen1', 'screen2'):
            blob = (build.ROOT / build.CONFIG['fixtures'] / 'gga-v64-20261221/gpu' / (name + '.zip')).read_bytes()
            data = base64.b64encode(blob).decode()
            html.append(f'<a download="{name}.zip" href="data:application/zip;base64,{data}">{name} {build.sha(blob)}</a>')
        doc = {'cells': [{'outputs': [{'data': {'text/html': html}}]}]}
        progress = evidence.record(old, 'screen', panel, evidence.attachments(doc))
        result = progress['decisions']['screen']
        self.assertEqual((result['wins'], result['losses']), (4, 4))
        self.assertAlmostEqual(result['delta'], .11810897435897434)
        self.assertFalse(progress['eligible'])
        with self.assertRaises(ValueError):
            evidence.permit('blind', progress)
        with self.assertRaises(ValueError):
            evidence.record(self.root, 'screen', self.panel, evidence.attachments(doc))
        retry = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(blob)) as original, zipfile.ZipFile(retry, 'w') as new:
            for name in original.namelist():
                new.writestr(name, original.read(name))
        repeated = evidence.record(old, 'screen', panel, [('screen2', retry.getvalue())])
        self.assertEqual(progress['archives'], repeated['archives'])
        html[0] = html[0].replace('base64,', 'base64,AAAA')
        with self.assertRaises(ValueError):
            list(evidence.attachments(doc))

    def test_broken_output_can_restart(self):
        live = self.tmp / 'live.ipynb'
        self.doc['cells'][1]['outputs'] = [{'data': {'text/html': ['data:application/zip;base64,corrupt']}}]
        live.write_bytes(build.encoded(self.doc))
        info, _, _, payload = build.assemble('retry')
        next_lab = build.render(info, payload, 'screen')
        with patch.object(flow, 'RUNS', self.tmp), patch.object(flow, 'LIVE', live), contextlib.redirect_stderr(io.StringIO()):
            flow.save_live(next_lab)
        self.assertEqual(build.read(live)['metadata']['gga']['build'], info['build'])
        self.assertFalse(list(self.root.glob('*.zip')))
        self.assertEqual(build.read(next((self.root / 'screen').glob('saved-*.ipynb'))), self.doc)

    def test_freeze_tag_and_no_resubmission(self):
        for stage in build.STAGES:
            lab = build.render(self.info, self.payload, stage)
            build.immutable(self.root / stage / 'lab.ipynb', build.encoded(lab))
        build.immutable(self.root / 'offline.json', build.encoded(dict(source_sha256=self.info['sources'])))
        build.immutable(self.root / 'candidate.ipynb', build.encoded(self.release))
        passed = dict(eligible=True, archives={'screen1': 'abc'}, pairs={},
                      decisions={s: {'delta': .02} for s in build.STAGES})
        with patch.object(evidence, 'BOOK', self.tmp), patch.object(evidence, 'review', return_value=passed):
            def run():
                return evidence.freeze(self.root, self.info, self.panel, self.release, self.payload, build.render)
            tag = run()
            self.assertEqual(tag, 'GGA-' + self.info['candidate'][:12])
            self.assertEqual(run(), tag)
            passed['archives'] = {'screen1': 'def'}
            with self.assertRaises(ValueError):
                run()

    def test_unsafe_archive(self):
        payload = io.BytesIO()
        with zipfile.ZipFile(payload, 'w') as z:
            z.writestr('../x.json', '{}')
        with self.assertRaisesRegex(ValueError, 'ZIP path'):
            evidence.checked(payload.getvalue(), 'screen1', self.root.name, self.panel)

    def test_gates(self):
        for kind in build.STAGES:
            phases = {}
            for p in self.panel.PHASES:
                if p.startswith(kind):
                    phases[p] = [dict(job, valid=True, events={sorted(self.panel.ACTIONS)[0]: 1} if job['variant'] != 'v62' else {},
                                      first_hash='a', actions=10, wait_s=0, p95_s=.1, reloads=0,
                                      raw=self.panel.REFS[job['game']][1] if job['variant'] != 'v62' else 0)
                                 for job in self.panel.schedule(p)]
            stats, pairs = evidence.decision(self.panel, kind, phases)
            self.assertTrue(stats['pass_gate'])
            self.assertEqual(len(pairs), dict(screen=8, blind=24, long=12)[kind])
            for rows in phases.values():
                for r in rows:
                    r['raw'] *= .005
            if kind != 'screen':
                stats, _ = evidence.decision(self.panel, kind, phases)
                self.assertIn('gain_below_0.01', stats['problems'])
        with self.assertRaises(ValueError):
            evidence.freeze(self.root, self.info, self.panel, self.release, self.payload, build.render)

    @patch.object(build, 'LAB_ID', 123)
    @patch.object(cloud, 'LAB_ID', 123)
    def test_batch_only_when_requested(self):
        cfg = build.settings()
        api = Mock(spec=['kernels_push', 'kernels_status', 'kernels_pull', 'kernels_output'])
        def pull(name, folder, **kwargs):
            (Path(folder) / 'kernel-metadata.json').write_bytes(build.encoded(cfg))
        api.kernels_pull.side_effect = pull
        api.kernels_status.return_value.status = 'RUNNING'
        api.kernels_push.return_value = SimpleNamespace(error=None, kernel_id=build.LAB_ID,
                                                        version_number=9, to_dict=lambda: {})
        with patch.object(cloud, 'client', return_value=api) as connect:
            self.assertTrue(cloud.batch(self.root, 'screen', self.doc, False)['dry_run'])
            connect.assert_not_called()
            with self.assertRaises(ValueError):
                cloud.batch(self.root, 'screen', self.doc, True)
            api.kernels_push.assert_not_called()
            api.kernels_status.return_value.status = 'COMPLETE'
            self.assertEqual(cloud.batch(self.root, 'screen', self.doc, True)['version'], 9)
            with self.assertRaises(ValueError):
                cloud.batch(self.root, 'screen', self.doc, True)
            api.kernels_push.assert_called_once()
            api.kernels_status.return_value.status = 'QUEUED'
            self.assertEqual(cloud.fetch(self.root, 'screen', self.panel)['state'], 'QUEUED')
            api.kernels_status.assert_called_with(build.LAB + '/9')
            api.kernels_output.assert_not_called()


class Startup(unittest.TestCase):
    def load(self, **updates):
        ns = dict(NOTEBOOK_START_TIME=1.0,
                  time=SimpleNamespace(time=lambda: 4.0, monotonic=lambda: 3.0))
        ns.update(updates)
        exec((build.HERE / 'session.py').read_text(), ns)
        return ns

    def test_warmup_uses_synthetic_requests_without_conversation(self):
        from threading import Barrier
        gate = Barrier(2, timeout=5)
        def respond(body, timeout):
            gate.wait()
            return {}, dict(prompt_tokens=789)
        clients = [SimpleNamespace(model='test', _post_full=Mock(side_effect=respond),
                                   _data_url=Mock(return_value='synthetic')) for _ in range(2)]
        stats = {'calls': 0, 'errors': 0}
        ns = self.load(SYSTEM_ACT='act', SYSTEM_PLAN='plan', COACH_STATS=stats,
                       MANAGER=SimpleNamespace(backend=clients[0]),
                       BACKGROUND_COACH=SimpleNamespace(client=clients[1]))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ns['_prime_requests']()
        self.assertIn('GGA_PREFLIGHT', out.getvalue())
        self.assertIn('actor=789 coach=789', out.getvalue())
        self.assertEqual(stats, {'calls': 0, 'errors': 0})
        for i, client in enumerate(clients):
            client._data_url.assert_called_once()
            im = client._data_url.call_args.args[0]
            self.assertEqual(im.size, (1024, 640))
            self.assertEqual(len(im.getcolors()), 1)
            client._post_full.assert_called_once()
            body, timeout = client._post_full.call_args.args
            self.assertEqual(timeout, 90)
            self.assertEqual(body['chat_template_kwargs']['enable_thinking'], bool(i))
            self.assertEqual(body['max_tokens'], 32)
            self.assertEqual(len(body['messages']), 2)
            self.assertEqual(body['messages'][0]['content'], ('act', 'plan')[i])
            self.assertEqual(body['messages'][1]['content'][0]['image_url']['url'], 'synthetic')
            self.assertNotIn('seed', body)

    def test_failed_preflight_does_not_mark_session_ready(self):
        ns = self.load(_gga_session='demo', MANAGER=SimpleNamespace(relaunches=0))
        ns['ensure_backend'] = Mock()
        ns['_prime_requests'] = Mock(side_effect=RuntimeError('not ready'))
        with self.assertRaisesRegex(RuntimeError, 'not ready'):
            ns['start_session']('demo', {})
        self.assertNotIn('_gga_primed', ns)
        ns['_prime_requests'].side_effect = None
        with contextlib.redirect_stdout(io.StringIO()):
            ns['start_session']('demo', {})
        self.assertEqual(ns['_gga_primed'], ('demo', 0))
        self.assertEqual(ns['_prime_requests'].call_count, 2)

    def test_tail_and_latest_count(self):
        parse = self.load()['_progress_shards']
        self.assertIsNone(parse(None))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'loader'
            self.assertIsNone(parse(p))
            marker = b'Loading safetensors checkpoint shards: 10% Completed | 1/8 [1s]'
            p.write_bytes(marker + b'x' * 140000)
            self.assertIsNone(parse(p))
            with p.open('ab') as stream:
                stream.write(b'\r' + marker + b'\rLoading weights shards: 75% | 6/8 [2s]\n')
            self.assertEqual(parse(p), '6/8')
            for line in (b'unrelated | 2/15 [pending]', b'Loading shards: | 9/8 ', b'Loading shards: | 1/'):
                p.write_bytes(line)
                self.assertIsNone(parse(p))

    def test_message_does_not_echo_log(self):
        stream = io.StringIO()
        stop = SimpleNamespace(wait=Mock(side_effect=[False, False, True]))
        clock = Mock(side_effect=[70, 130])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'loader'
            p.write_bytes(b'private detail\nLoading model shards: 10% | 1/10 [here]\n')
            with contextlib.redirect_stdout(stream):
                self.load(LOG=p)['_report_startup'](stop, 10, clock)
        self.assertEqual(stream.getvalue().splitlines(),
                         ['GGA_STARTUP wait_s=60 shards=1/10', 'GGA_STARTUP wait_s=120 shards=1/10'])

    def test_startup_checkpoint_and_cleanup(self):
        for outcome in [True, False, RuntimeError('unavailable')]:
            stop = Mock()
            method = Mock(side_effect=[outcome, outcome])
            run = self.load(MANAGER=SimpleNamespace(wait_until=method))['_await_backend']
            with patch('threading.Event', return_value=stop), patch('threading.Thread') as monitor:
                if isinstance(outcome, Exception):
                    with self.assertRaisesRegex(RuntimeError, 'unavailable'):
                        run()
                else:
                    self.assertIs(run(), outcome)
            stop.set.assert_called_once()
            monitor.return_value.join.assert_called_once()
            expected = [723.0, 3603.0] if outcome is False else [723.0]
            self.assertEqual([c.args[0] for c in method.call_args_list], expected)

    def test_slow_shard_history(self):
        slow = self.load()['_slow_start']
        samples = [(t, f'{t // 120}/38') for t in range(300, 721, 60)]
        self.assertTrue(slow(samples, 720, '6/38'))
        self.assertTrue(slow(samples[:-1], 722, '6/38'))
        self.assertTrue(slow([(t, '0/38') for t, _ in samples], 720, '0/38'))
        for history, now, count in [
                (samples, 720, None), (samples, 720, '5/38'), (samples, 720, '8/38'),
                (samples, 720, '6/39'), (samples, 720, '1/2'), ([], 720, '6/38'),
                (samples, 719, '6/38'), (samples, 780, '6/38'), (samples[2:], 720, '6/38'),
                (samples[:3] + samples[4:], 720, '6/38'),
                (samples[:3] + [(480, None)] + samples[4:], 720, '6/38'),
                (samples[:3] + [(480, '2/38')] + samples[4:], 720, '6/38'),
                (samples[:3] + [(480, '4/40')] + samples[4:], 720, '6/38'),
                ([(360, '1/38')] + samples[2:], 720, '6/38'),
                ([(t, '3/38') for t, _ in samples[:-1]], 720, '6/38')]:
            self.assertFalse(slow(history, now, count))

    def test_exit_only_when_slow_and_uninterrupted(self):
        for resets in (0, 1):
            clock = SimpleNamespace(time=lambda: 4., monotonic=Mock(side_effect=[3., 725.]))
            wait = Mock(side_effect=[False, True])
            ns = self.load(MANAGER=SimpleNamespace(relaunches=resets, wait_until=wait), time=clock)
            ns['_progress_shards'] = lambda path: '6/38'
            stopped = Mock()
            out = io.StringIO()
            with patch('threading.Event', return_value=stopped), patch('threading.Thread') as monitor:
                def record():
                    history = monitor.call_args.kwargs['args'][-1]
                    history.extend((t, f'{t // 120}/38') for t in range(300, 721, 60))
                monitor.return_value.start.side_effect = record
                with contextlib.redirect_stdout(out):
                    if resets:
                        self.assertTrue(ns['_await_backend']())
                        self.assertEqual(wait.call_count, 2)
                        self.assertEqual(out.getvalue(), '')
                    else:
                        with self.assertRaisesRegex(RuntimeError, 'sustained slow shard reads'):
                            ns['_await_backend']()
                        wait.assert_called_once_with(723.)
                        self.assertEqual(out.getvalue(), 'GGA_STARTUP slow_read wait_s=722 shards=6/38\n')
            stopped.set.assert_called_once()
            monitor.return_value.join.assert_called_once_with(timeout=1)

    def test_monitor_optional(self):
        method = Mock(return_value=True)
        with patch('threading.Thread') as monitor:
            monitor.return_value.start.side_effect = RuntimeError('no thread')
            self.assertTrue(self.load(MANAGER=SimpleNamespace(wait_until=method))['_await_backend']())
            method.assert_called_once_with(3603.0)
            monitor.return_value.join.assert_not_called()

    def test_extensions_need_consistent_recent_progress(self):
        test = self.load()['_shards_advancing']
        self.assertTrue(test([(3010, '30/38'), (3580, '33/38')], 3600, '34/38'))
        self.assertTrue(test([(3050, '25/38')], 3600, '26/38'))
        self.assertTrue(test([(3000, '1/3')], 3600, '2/3'))
        for history, current in [
                ([], '34/38'), ([(3300, '33/38')], None), ([(3300, None)], '34/38'),
                ([(2999, '29/38'), (3580, '34/38')], '34/38'), ([(3300, '30/38')], '29/38'),
                ([(3300, '3/5')], '34/38'), ([(3300, '20/38')], '25/38'),
                ([(3300, '29/38'), (3400, '27/38')], '34/38')]:
            self.assertFalse(test(history, 3600, current))

    def test_bounded_model_wait(self):
        for answers, resets, expected, result in [
                ([True], 0, [3600], True), ([False], 1, [3600], False),
                ([False, True], 0, [3600, 4200], True),
                ([False] * 5, 0, [3600, 4200, 4800, 5400, 6000], False)]:
            history = []
            clock = Mock()
            manager = SimpleNamespace(relaunches=resets)
            def wait(deadline):
                clock.monotonic.return_value = deadline
                history.append((deadline - 60, f'{79 + deadline // 600}/100'))
                return answers.pop(0)
            manager.wait_until = Mock(side_effect=wait)
            ns = self.load(MANAGER=manager, time=clock)
            ns['_progress_shards'] = lambda path: f'{80 + clock.monotonic.return_value // 600}/100'
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                self.assertIs(ns['_wait_with_progress'](3600, 0, history), result)
            self.assertEqual([c.args[0] for c in manager.wait_until.call_args_list], expected)
            self.assertEqual(stream.getvalue().splitlines(),
                             [f'GGA_STARTUP limit_s={limit}' for limit in expected[1:]])

    def test_stalled_after_extension(self):
        clock = Mock()
        clock.monotonic.side_effect = [3600, 4200]
        manager = SimpleNamespace(wait_until=Mock(return_value=False))
        ns = self.load(MANAGER=manager, time=clock)
        ns['_progress_shards'] = lambda path: '35/38'
        history = [(3200, '34/38'), (3590, '35/38'), (3800, '35/38')]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(ns['_wait_with_progress'](3600, 0, history))
        self.assertEqual(manager.wait_until.call_count, 2)


if __name__ == '__main__':
    unittest.main()
