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

    def test_window_boundaries(self):
        f=self.config().keep_playing
        for mode in ('original','visual','unknown','direct'):
            for t in (14,15,16):
                self.assertEqual(f(mode,t,15,1,10,3,True,True,False,False),mode=='direct' and t>15)

    def test_probe_due(self):
        f=self.config().keep_playing
        for i in range(25):
            self.assertEqual(f('direct',33,15,10,10,i,True,True,False,False),i%5==0)
            self.assertTrue(f('direct',33,15,9,10,i,True,True,False,False))
        for args in [(True,True,True,False),(True,True,False,True),(False,True,False,False),(True,False,False,False)]:
            self.assertFalse(f('direct',33,15,1,10,10,*args))

    def test_menu_delegation(self):
        from types import SimpleNamespace
        class Menu:
            def _menu_state(self,obs,scene):
                self.on_menu=True
                self.menu_since=16.
            def step(self,obs,tools):
                self._menu_state(obs,None)
                if self.on_menu:
                    return 'starter'
                self.gemma.turn_events=[]
                self.gemma.last_elapsed=obs.elapsed_s
                if tools:
                    raise RuntimeError('stop')
                return 'model'
        env=dict(vars(self.config()),OpeningStart=Menu,PROBE_OPEN_S=15.,START_PATIENCE_S=10.,
                 coach_reads_menu=bool)
        exec((build.HERE/'src/strategy.py').read_text(),env)
        menu=env['DirectOpening']()
        menu.steps=3
        menu.gemma=SimpleNamespace(notes='menu',turn_hold=False,ctl=None,mode='act')
        obs=SimpleNamespace(elapsed_s=18.)
        menu.route='direct'
        self.assertEqual(menu.step(obs,False),'model')
        self.assertTrue(menu.on_menu)
        self.assertEqual(menu.gemma.turn_events,[dict(kind='decision',source='stay-with-player',mode='act')])
        with self.assertRaises(RuntimeError):
            menu.step(obs,True)
        self.assertFalse(menu.direct_step)
        self.assertTrue(menu.on_menu)
        menu.route='visual'
        self.assertEqual(menu.step(obs,False),'starter')

    def test_events_reset(self):
        from types import SimpleNamespace
        agent=self.config().ExperimentQwen()
        agent.turn_events=[dict(kind='decision')]
        self.assertEqual(agent._step(SimpleNamespace(t=1.,mode='act',action='click'),None),('click',0.))
        self.assertFalse(agent.turn_events)
