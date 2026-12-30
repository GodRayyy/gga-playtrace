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

    def test_skip_drops_and_errors(self):
        e=self.config()
        c=e.DecisionClock()
        packet=dict(frame=20,tool='click',ok=True)
        step=(.6,'click','act')
        c.add(packet,32,step,1.)
        for k,v in [('ok',False),('replaced','yes'),('dropped',[{'code':'reload'}]),
                    ('error','no'),('notice','timeout'),('tool','skip')]:
            c.add({**packet,k:v},20,step,1.)
        for t in [.2,.6,6.,20.]:
            c.add(packet,20,step,t)
        self.assertFalse(c.actor)
        c.add(packet,20,step,1.)
        self.assertEqual(list(c.actor),[.4])

    def test_guidance(self):
        e=self.config()
        c=e.DecisionClock()
        c.actor.extend([.4,.6,2.2,.6])
        for a,b in [(4.,4.),(None,2.),(2.,78.)]:
            c.finish(a,b)
        self.assertFalse(c.costs())
        c.finish(2.,10.)
        c.finish(10.,22.)
        c.add(dict(frame=20,tool='skip',ok=True),20,(.8,'skip','turn-wait'),1.)
        self.assertEqual(c.costs(),(.6,10.))
        text=c.guidance(33.)
        for term in ('0.6s','10.0s','0.2s','about 3 full reviews'):
            self.assertIn(term,text)
        for left in (None,0.,-1.,'invalid',1e100):
            self.assertNotIn('full reviews',c.guidance(left))

    def test_per_episode_and_window(self):
        e=self.config()
        agent=e.ExperimentQwen()
        c=agent.clock
        for i in range(5):
            c.finish(1.,(15 if i==0 else i+4))
        self.assertEqual(list(c.advisor),[4,5,6,7])
        c.actor.extend([.6]*30)
        self.assertEqual(len(c.actor),18)
        agent._new_game()
        self.assertIsNot(c,agent.clock)
        self.assertIsNone(agent.clock_step)
        self.assertFalse(agent.clock.costs())

    def test_bypass(self):
        e=self.config()
        c=e.DecisionClock()
        for mode in ('open','ctl','commit','turn','unstick','repeat'):
            c.add(dict(frame=40,tool='click',ok=True),40,(1.4,'click',mode),2.)
        self.assertFalse(c.actor)
        self.assertEqual(c.waited,0.)
