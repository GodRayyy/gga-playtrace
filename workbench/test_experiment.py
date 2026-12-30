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


    def bot(self):
        import collections
        ns=vars(offline._candidate()[0]).copy()
        exec((build.HERE/'src/strategy.py').read_text(),ns)
        bot=ns['ExperimentQwen']()
        bot.frozen=0
        bot.turn_hold=False
        bot.noop=collections.defaultdict(set)
        bot._looping=lambda:False
        return bot

    def test_unrelated_messages_unchanged(self):
        from unittest.mock import patch
        bot=self.bot()
        bot.frozen=2
        bot.noop['elsewhere'].add('move 20 60')
        with patch.object(offline.RecordedAgent,'_warnings',lambda obj,ref,key:ref,create=True):
            for cause in ('','invalid key','screen change'):
                self.assertEqual(bot._warnings(cause,'now'),cause)
        self.assertFalse(bot.turn_events)

    def test_loop_alone(self):
        bot=self.bot()
        bot._looping=lambda:True
        text=bot._warnings('','view')
        self.assertIn('last four commands',text)
        self.assertNotIn('similar screens',text)
        self.assertNotIn('fast play',text)
        self.assertTrue(bot.turn_events[0]['repeat'])

    def test_skip_old_counter_in_turn_mode(self):
        bot=self.bot()
        bot.frozen=24
        self.assertIn('24 decisions',bot._warnings('','key'))
        bot.turn_hold=True
        text=bot._warnings('','key')
        self.assertNotIn('24',text)
        self.assertIn('Earlier fast play',text)
        self.assertEqual(bot.frozen,24)
        self.assertTrue(bot.turn_events[1]['turns'])

    def test_cap_and_sort_quiet_actions(self):
        bot=self.bot()
        bot.noop['abc']={f'tap {i}' for i in range(9)}
        bot.noop['abc'].add('click '+'3'*132)
        text=bot._warnings('','abc')
        self.assertIn('tap 0 | tap 1 | tap 2 | tap 3',text)
        self.assertNotIn('tap 4',text)
        self.assertNotIn('3'*55,text)
        self.assertEqual(bot.turn_events[0]['quiet'],5)
        self.assertEqual(len(bot.noop['abc']),10)

    def test_combined_warning_keeps_refusal(self):
        bot=self.bot()
        bot.frozen=9
        bot._looping=lambda:True
        bot.noop['view'].add('click 555 455')
        text=bot._warnings('test error','view')
        self.assertTrue(text.startswith('The game refused your previous input: test error\n'))
        self.assertIn('9 decisions',text)
        self.assertIn('last four commands',text)
        self.assertIn('click 555 455',text)
        self.assertEqual(text.count('If stuck'),1)
        self.assertNotIn('nothing',text)
        self.assertNotIn('Enter',text)
        self.assertEqual(len(bot.turn_events),1)
        bot._new_game()
        self.assertEqual(bot.turn_events,[])
