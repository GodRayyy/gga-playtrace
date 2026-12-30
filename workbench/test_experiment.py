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

    def test_field(self):
        e=self.config()
        book=e.RetryBook()
        self.assertEqual(book.update('SCREEN: waiting\n**Retry:** late turn → steer early.\nACT: skip'),'added')
        self.assertIn('late turn -> steer early.',book.text())
        self.assertIsNone(book.update('RETRY: late turn  ->   STEER early'))
        self.assertEqual(book.update('RETRY: forget #1'),'removed')
        self.assertEqual(book.text(),'')
        self.assertIsNone(book.update('RETRY: forget 1'))

    def test_not_in_code(self):
        e=self.config()
        book=e.RetryBook()
        for msg in ('CODE: x\nRETRY: low -> tap', '**Code**: none\nretry: low -> tap',
                    chr(96)*3+'python\nRETRY: low -> tap', 'RETRY: none -> tap', 'RETRY: low -> ?',
                    'RETRY: none', 'RETRY: stuck -> ACT: skip', 'RETRY: x -> '+('hold '*100),
                    'RETRY: late -> slow -> danger','RETRY: unknown -> fire'):
            self.assertIsNone(book.update(msg))
        self.assertFalse(book.changed)

    def test_rollover(self):
        e=self.config()
        b=e.RetryBook()
        for i in range(30):
            self.assertEqual(b.update(f'RETRY: lost {i} -> dodge'), 'added')
            self.assertLessEqual(len(b.notes),3)
        self.assertNotIn('lost 26',b.text())
        self.assertIsNone(b.update('RETRY: forget 1'))
        self.assertEqual(b.update('RETRY: forget 29'),'removed')
        self.assertEqual(list(b.notes),[28,30])
        agent=e.ExperimentQwen()
        agent.retry=b
        agent._new_game()
        self.assertEqual(agent.retry.text(),'')

    def test_context(self):
        from types import SimpleNamespace
        e=self.config()
        for kind in ('relaunch','reload','replaced'):
            obs=SimpleNamespace(elapsed_s=4,info={'description':'new'},last_action={'dropped':[{'code':kind}]})
            self.assertEqual(e.retry_restart('new',2,obs),kind!='replaced')
            self.assertFalse(e.retry_restart('old',2,obs))
            self.assertFalse(e.retry_restart('new',9,obs))
            self.assertFalse(e.retry_restart(None,2,obs))

    def test_insertion(self):
        e=self.config()
        system='SCREEN:\nPLAN: play\nACT: tap\nCODE: none'
        amended=e.retry_system(system)
        self.assertEqual(amended.count('RETRY:'),1)
        self.assertEqual(amended.replace(e.RETRY_SPEC+'\n',''),system)
        self.assertLess(amended.index('RETRY:'),amended.index('PLAN:'))

    def test_retry_through_double_reset(self):
        from types import SimpleNamespace
        e=self.config()
        player=e.ExperimentQwen()
        player.desc='maze'
        player.last_elapsed=2.
        player.retry.update('RETRY: fell in pit -> jump earlier')
        before=player.retry
        x=SimpleNamespace(elapsed_s=7.4,last_action={'dropped':[dict(code='reload')]},info=dict(description='maze'))
        slot=e.keep_retry(None,player,2.,x)
        self.assertIs(slot[1],before)
        for _ in range(2):
            player.carry_retry=slot[1]
            player.desc=None
            player.last_elapsed=float('inf')
            player._new_game()
            player.carry_retry=None
            self.assertIs(player.retry,before)
            x.last_action={'ok':True}
            slot=e.keep_retry(slot,player,x.elapsed_s-.2,x)
            self.assertIs(slot[1],before)
        x.info['description']='garden'
        self.assertIsNone(e.keep_retry(slot,player,7.,x))
        x.info['description']='maze'
        self.assertIsNone(e.keep_retry(slot,player,9.,x))
        x.last_action={}
        self.assertIsNone(e.keep_retry(slot,player,7.4,x))
        player._new_game()
        self.assertFalse(player.retry.notes)

    def test_wrapper_retention(self):
        from types import SimpleNamespace
        e=self.config()
        path=build.HERE/'src/strategy.py'
        class Starter:
            def __init__(self):
                self.last_elapsed=1.
            def step(self,obs,tools):
                self.last_elapsed=obs.elapsed_s
                if obs.last_action.get('dropped'):
                    self.gemma.desc=None
                    self.gemma.last_elapsed=float('inf')
                    self.gemma._new_game()
                if tools:
                    self.gemma._new_game()
                    self.gemma.last_elapsed=obs.elapsed_s
                return tools
            def reset_game(self):
                self.gemma._new_game()
        env=dict(vars(e),OpeningStart=Starter)
        exec(path.read_text(),env)
        wrapper=env['RetryOpening']()
        wrapper.gemma.last_elapsed=1.
        wrapper.gemma.desc='sort'
        wrapper.gemma.retry.update('RETRY: ran out of time -> press faster')
        obs=SimpleNamespace(elapsed_s=6.4,info=dict(description='sort'),
                            last_action=dict(dropped=[dict(code='relaunch')]))
        wrapper.step(obs,False)
        self.assertTrue(wrapper.slot)
        self.assertIsNone(wrapper.gemma.carry_retry)
        obs.elapsed_s+=.4
        obs.last_action={'ok':True}
        wrapper.step(obs,True)
        self.assertTrue(wrapper.gemma.retry.notes)
        self.assertIsNone(wrapper.slot)
        self.assertIsNone(wrapper.gemma.carry_retry)
        wrapper.reset_game()
        self.assertFalse(wrapper.gemma.retry.notes)
