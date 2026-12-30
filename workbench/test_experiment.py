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
        ns=vars(offline._candidate()[0]).copy()
        exec((build.HERE/'src/strategy.py').read_text(),ns)
        return SimpleNamespace(**ns)

    def span(self,entries):
        return [dict(start_frame=i+5,buttons=['left'] if button else [],x=x,y=22,keys=keys)
                for i,(button,x,keys) in enumerate(entries)]

    def count(self,entries,frame=6,**changes):
        ack=dict(frame=frame,ok=True,replaced=dict(tool='sequence'))
        ack.update(changes)
        return self.config().interrupted_inputs(self.span(entries),ack,frame)

    def test_held_and_release(self):
        self.assertIsNone(self.count([(True,20,[]),(True,20,[]),(False,20,[])]))
        self.assertIsNone(self.count([(False,10,['q']),(False,20,['q']),(False,20,[])]))
        self.assertIsNone(self.count([(False,0,[]),(False,48,[])]))

    def test_edges_at_the_same_frame(self):
        entries=[(False,0,[]),(True,10,[]),(True,30,[]),(True,42,['d']),(False,42,['d'])]
        for frame,known in [(6,(1,2,1)),(7,(0,2,1)),(8,(0,1,1)),(9,None)]:
            self.assertEqual(self.count(entries,frame),known)

    def test_suppress_unreliable_markers(self):
        seq=[(False,80,[]),(True,80,[])]
        self.assertEqual(self.count(seq),(1,0,0))
        for updates in [dict(ok=False),dict(replaced=True),dict(replaced=None),dict(replaced=dict(tool='click')),
                        dict(error='x'),dict(dropped=[{'code':'reload'}]),dict(notice='late')]:
            self.assertIsNone(self.count(seq,**updates))

    def test_note(self):
        note=self.config().unfinished_note
        self.assertEqual(note((0,0,0)),'')
        self.assertEqual(note((1,0,1)),' [Interrupted before 1 mouse press, 1 key press]')
        self.assertEqual(note((3,4,2)),' [Interrupted before 3 mouse presses, 4 drag steps, 2 key presses]')

    def bot(self):
        ns=self.config()
        bot=ns.ExperimentQwen()
        bot.game_epoch=7
        bot.last_tool='sequence'
        bot.run_entry=dict(cmd='test')
        bot.log=[bot.run_entry,dict(cmd='new')]
        return bot

    def feed(self,bot,frame,ack,op):
        from types import SimpleNamespace
        program=self.span([(False,10,[]),(True,10,[]),(False,10,[])])
        o=SimpleNamespace(frame=frame,program=program,last_action=ack,
                          mode='act',t=frame/20.,action=offline.Action(op))
        self.assertEqual(bot._step(o,None),(o.action,0.))

    def test_link_receipt_then_annotate(self):
        from unittest.mock import patch
        bot=self.bot()
        self.feed(bot,4,dict(frame=4,ok=True,tool='sequence'),'click')
        self.assertIsNotNone(bot.pending_receipt)
        self.feed(bot,6,dict(frame=6,ok=True,tool='click',replaced=dict(tool='sequence')),'skip')
        self.assertIsNone(bot.pending_receipt)
        self.assertEqual(bot.run_entry['unfinished'],(1,0,0))
        self.assertFalse(bot.turn_events)
        with patch.object(offline.RecordedAgent,'_log_text',lambda agent,n:'abc\ndef',create=True):
            self.assertEqual(bot._log_text(4),'abc [Interrupted before 1 mouse press]\ndef')
        self.assertEqual(bot.turn_events,[dict(kind='decision',source='partial-input',items=1,history=4)])

    def test_drop_mismatched_acknowledgment(self):
        for setup in ('epoch','time','entry','tool'):
            bot=self.bot()
            self.feed(bot,4,dict(frame=4,ok=True,tool='sequence'),'click')
            if setup=='epoch':
                bot.game_epoch+=1
            if setup=='entry':
                bot.run_entry=dict(cmd='other')
            now=4 if setup=='time' else 6
            ack=dict(frame=now,ok=True,tool='skip' if setup=='tool' else 'click',replaced=dict(tool='sequence'))
            self.feed(bot,now,ack,'skip')
            self.assertNotIn('unfinished',bot.run_entry)
            self.assertFalse(bot.turn_events)

    def test_preserve_plain_or_ambiguous_text(self):
        from unittest.mock import patch
        bot=self.bot()
        with patch.object(offline.RecordedAgent,'_log_text',lambda agent,n:'abc\ndef',create=True):
            self.assertEqual(bot._log_text(4),'abc\ndef')
            bot.log[1]['unfinished']=(0,0,1)
            self.assertEqual(bot._log_text(1),'abc\ndef')
        self.assertFalse(bot.turn_events)

    def test_reset_clears_pending(self):
        bot=self.bot()
        self.feed(bot,4,dict(frame=4,ok=True,tool='sequence'),'click')
        self.assertIsNotNone(bot.pending_receipt)
        bot._new_game()
        self.assertIsNone(bot.pending_receipt)
        self.assertFalse(bot.turn_events)
