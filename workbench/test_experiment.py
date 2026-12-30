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

    def policy(self):
        from types import SimpleNamespace
        env=dict(vars(offline._candidate()[0]))
        exec((build.HERE/'src/strategy.py').read_text(),env)
        return SimpleNamespace(**env)

    def test_scope(self):
        p=self.policy()
        for controls in ('Left click a tile.','Click the pieces.','tap a button.','Click and drag cards.'):
            self.assertTrue(p.click_input(dict(controls=controls)))
        for controls in (None,'','hold then click','press A','click to aim','click or release','click then steer'):
            self.assertFalse(p.click_input(dict(controls=controls)))
        self.assertFalse(p.click_input(None))

    def test_boundary(self):
        p=self.policy()
        ops=['click 256 937']*6
        for i,v in enumerate(('click 65 854','click 12 854','click 15 874')):
            ops[i]=v
            line='; '.join(ops)
            expected=(line,58-i) if i<2 else None
            self.assertEqual(p.click_window(line,56),expected)
            self.assertEqual(p.click_window(line+'; click',56),expected)
        for txt in ('',';',None,'skip','; '.join(ops[:5])):
            self.assertIsNone(p.click_window(txt,56))
        for bad in ('tap Q','click 120 1.2','click 1 1000','click 1 -5','move 65 854','clicks 65 854 2'):
            self.assertIsNone(p.click_window('; '.join(ops[:5]+[bad]),56))

    def test_single_request(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        ns=self.policy()
        six='; '.join(['click 345 123']*6)
        for limit,mode,prefix in [(56,'line',''),(60,'line',''),(56,'plan',''),(56,'line','X'),(42,'line','')]:
            raw=Mock()
            raw.generate.return_value=six+';'
            raw.ready.return_value=True
            player=SimpleNamespace(turn_events=[])
            client=ns.ClickBudget(raw,player)
            images=[object()]
            meta=object()
            reply=client.generate('s',images,'u',prefix,limit,mode,None,convo=meta)
            self.assertTrue(client.ready())
            active=(limit,mode,prefix)==(56,'line','')
            raw.generate.assert_called_once_with('s',images,'u',prefix,60 if active else limit,mode,None,convo=meta)
            self.assertEqual(reply,six if active else raw.generate.return_value)
            self.assertEqual(player.turn_events,[dict(kind='decision',source='click-budget',length=59)] if active else [])

    def test_short_replies(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        p=self.policy()
        manager=Mock()
        player=SimpleNamespace(turn_events=[])
        client=p.ClickBudget(manager,player)
        for answer in ('',None,'tap Q','click 7 6','; '.join(['click 15 12']*6),'; '.join(['click 112 312']*5)):
            manager.generate.return_value=answer
            self.assertEqual(answer,client.generate('s',[],'u','',56,'line'))
        self.assertFalse(player.turn_events)
        manager.generate.side_effect=RuntimeError('unavailable')
        with self.assertRaises(RuntimeError):
            client.generate('s',[],'u','',56,'line')

    def test_step_isolation(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        raw=Mock()
        raw.generate.return_value='; '.join(['click 460 255']*6)
        env=dict(vars(self.policy()),MANAGER=raw)
        exec("class Driver(QwenAgent):\n    def _step(self,obs,tools):\n        return MANAGER.generate('s',[],'u','',56,'line')",env)
        env['QwenAgent']=env['Driver']
        exec((build.HERE/'src/strategy.py').read_text(),env)
        bot=env['ExperimentQwen']()
        untouched=env['QwenAgent']()
        for title,active in [('click here',True),('hover',False),('tap a card',True)]:
            o=SimpleNamespace(info=dict(controls=title))
            bot._step(o,[])
            self.assertEqual(raw.generate.call_args.args[4],60 if active else 56)
            self.assertEqual(bool(bot.turn_events),active)
            untouched._step(o,[])
            self.assertEqual(raw.generate.call_args.args[4],56)
        bot._new_game()
        self.assertFalse(bot.turn_events)

    def test_extra_click(self):
        p=self.policy()
        six='; '.join(['click 50 40']*6)
        self.assertEqual(p.click_window(six+'; click 525 344',56),(six,57))
        self.assertEqual(p.click_window(six+'; click 525 4',56),None)
        seven=six+'; click 50 40'
        self.assertEqual(p.click_window(seven+'; click 3 7',56),(seven,61))
        self.assertIsNone(p.click_window(six+'; tap Space',56))
