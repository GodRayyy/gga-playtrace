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
