import unittest

from . import build, offline, upstream, variant
from .protocol import reviewed_panel


@unittest.skipUnless(variant.PARTS == variant.SINGLE, 'Single-policy experiments only')
class Experiment(unittest.TestCase):
    def test_replay_source(self):
        result = offline.run()
        path = build.HERE / 'src/strategy.py'
        self.assertEqual(result['source_sha256'], {'strategy': build.sha(path.read_bytes())})
        self.assertFalse(result['model_inference'])
        self.assertEqual(result['replay']['traces'], result['legacy_regression']['replay']['traces'])

    @unittest.skipUnless(upstream.SOURCE.exists(), 'Needs pinned model source')
    def test_consistent_arms(self):
        info, panel, release, payload = build.assemble('smoke')
        self.assertEqual(panel.ACTIONS, {'decision'})
        self.assertEqual(set(info['sources']), {'strategy'})
        self.assertTrue(set(build.sources(release)).isdisjoint(variant.LEGACY))
        doc = build.render(info, payload, 'screen')
        self.assertEqual(reviewed_panel(doc, info).ACTIONS, panel.ACTIONS)
        bad = dict(info, sources={'strategy': 'a' * 64})
        with self.assertRaisesRegex(ValueError, 'source drift'):
            reviewed_panel(doc, bad)

    def config(self):
        from types import SimpleNamespace
        env=vars(offline._candidate()[0]).copy()
        exec((build.HERE/'src/strategy.py').read_text(),env)
        return SimpleNamespace(**env)

    def test_budget(self):
        e=self.config()
        self.assertEqual(e.budget_request(()),())
        req=('system',[],'','',1000,'plan',None,object())
        out=e.budget_request(req)
        self.assertEqual(out[4],1800)
        self.assertIs(e.budget_request(out),out)
        self.assertEqual(req[4],1000)

    def test_intervention_threshold(self):
        e=self.config()
        for maximum,prior in ((3800,3000),(1800,1000)):
            for delta in (-1,0,1,800):
                usage={'completion_tokens':prior+delta}
                reply={'finish_reason':'length' if delta==800 else 'stop'}
                post=e.PlanUsage(lambda body,timeout:(reply,usage))
                self.assertIsNone(post.event(True))
                self.assertEqual(post({'max_tokens':maximum},60),(reply,usage))
                event=post.event(False)
                self.assertEqual(event['kind'],'decision' if delta>=0 else 'plan-result')
                self.assertEqual(event['clipped'],delta==800)
                self.assertFalse(event['allow_actions'])

    def test_both_requests(self):
        e=self.config()
        post=e.PlanUsage(lambda body,timeout:({},dict(completion_tokens=timeout)))
        post(dict(max_tokens=3800),80)
        post(dict(max_tokens=1800),1400)
        self.assertEqual(post.event(True)['kind'],'decision')
        self.assertEqual(post.event(True)['tokens'],[80,1400])
        self.assertTrue(post.event(True)['allow_actions'])
        for usage in (None,{},dict(completion_tokens=None)):
            post=e.PlanUsage(lambda body,timeout:({},usage))
            post(dict(max_tokens=3800),80)
            self.assertIsNone(post.event(True))

    def test_separate_clients(self):
        from concurrent.futures import ThreadPoolExecutor
        from types import SimpleNamespace
        e=self.config()
        class Client:
            def _post_full(self,body,timeout):
                return {},dict(completion_tokens=3001)
            def generate(self,*args):
                self._post_full(dict(max_tokens=2000+args[4]),150)
                return args[4]
        client=Client()
        owner=SimpleNamespace(turn_events=[])
        with ThreadPoolExecutor(max_workers=1) as pool:
            target=SimpleNamespace(client=client,pool=pool,available=lambda:True,start=lambda args:args[4])
            q=e.PlanQueue(target,owner)
            self.assertTrue(q.available())
            req=('system',[],'','',1000,'plan',None,object())
            future=q.start(req)
            self.assertIs(future,target.current)
            self.assertEqual(future.result(),1800)
            self.assertEqual(len(owner.turn_events),1)
            self.assertEqual(owner.plan_usage.event(True)['kind'],'decision')
            self.assertNotIn('_post_full',vars(client))
            self.assertEqual(q.start(req[:6]),1000)
            self.assertIsNone(owner.plan_usage)
            self.assertEqual(client.generate(*req),1000)

    def test_failures(self):
        e=self.config()
        def fail(body,timeout):
            raise TimeoutError
        post=e.PlanUsage(fail)
        with self.assertRaises(TimeoutError):
            post(dict(max_tokens=3800),150)
        self.assertIsNone(post.event(False))
