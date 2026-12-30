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

    def test_frame_receipt(self):
        e=self.config()
        doc=dict(frame=80,ok=True,tool='click')
        self.assertTrue(e.frame_receipt(doc,80))
        self.assertFalse(e.frame_receipt(doc,84))
        self.assertFalse(e.frame_receipt({},None))
        for k,v in [('ok',False),('dropped',[{'code':'reload'}]),('replaced',{'tool':'sequence'}),
                    ('error','invalid'),('notice','not played'),('tool','')]:
            self.assertFalse(e.frame_receipt({**doc,k:v},80))

    def test_command_correspondence(self):
        e=self.config()
        check=e.frame_action
        self.assertTrue(check('sequence',[dict(op='drag')]))
        self.assertTrue(check('press_key',[dict(op='tap',n=1)]))
        self.assertTrue(check('click',[dict(op='click')]))
        self.assertFalse(check('press_key',[dict(op='tap',n=2)]))
        self.assertFalse(check('sequence',[dict(op='clicks')]))
        self.assertFalse(check('scroll',[dict(op='click'),dict(op='scroll')]))
        self.assertFalse(check('skip',None))
        self.assertFalse(check('click',[dict(op='hold')]))

    def test_receipt_and_next_input(self):
        from types import SimpleNamespace
        e=self.config()
        bot=e.ExperimentQwen()
        bot.fbox=None
        def move(c):
            return dict(tool='click',cmd=c,crop=None,size=(400,300))
        def observe(frame,tool='click',left=0.,**kwargs):
            obs=SimpleNamespace(frame=frame,elapsed_s=frame/20,info=dict(width=400,height=300),
                                held={},program_left_s=left,image=bytes([frame]),
                                last_action=dict(frame=frame,tool=tool,ok=True,**kwargs))
            bot._record_frame(obs)
        bot.sent_move=move('a')
        observe(8,left=.1)
        self.assertIsNone(bot.review_frame)
        bot.sent_move=move('b')
        observe(16)
        self.assertEqual((bot.review_frame['cmd'],bot.review_frame['image'],bot.review_next),
                         ('a',bytes([8]),'b'))
        observe(20,'skip')
        self.assertEqual(bot.review_frame['cmd'],'b')
        self.assertIsNone(bot.review_next)
        observe(24,'skip',dropped=[dict(code='input_failed')])
        self.assertIsNone(bot.review_frame)
        self.assertIsNone(bot.action_start)
        observe(28,'skip')
        self.assertIsNone(bot.review_frame)

    def test_skip_busy_reset(self):
        from types import SimpleNamespace
        e=self.config()
        bot=e.ExperimentQwen()
        bot.fbox=None
        bot.sent_move=dict(tool='sequence',cmd='drag',crop=None,size=(400,300))
        def play(frame,tool,left,held):
            bot._record_frame(SimpleNamespace(frame=frame,elapsed_s=frame/20,held=held,
                             info=dict(width=400,height=300),image=bytes([frame]),program_left_s=left,
                             last_action=dict(frame=frame,tool=tool,ok=True)))
        play(20,'sequence',.5,{})
        play(24,'skip',.3,{})
        self.assertIsNone(bot.review_frame)
        play(32,'skip',0.,dict(buttons=['left']))
        self.assertIsNone(bot.review_frame)
        play(36,'skip',0.,{})
        self.assertEqual(bot.review_frame['cmd'],'drag')
        bot._new_game()
        self.assertIsNone(bot.action_start)
        self.assertIsNone(bot.sent_move)
        self.assertIsNone(bot.review_frame)

    def test_frame_mismatch(self):
        e=self.config()
        record=dict(t=4.,end=4.5,frame=80,crop=None,size=(480,360))
        check=lambda t,frame,crop=None,size=(480,360):e.frame_window(record,t,frame,crop,size)
        self.assertFalse(check(4.5,90))
        self.assertTrue(check(4.6,92))
        self.assertFalse(check(4.6,80))
        self.assertFalse(check(4.6,92,crop=(50,0,400,360)))
        self.assertFalse(check(4.6,92,size=(400,300)))
        self.assertFalse(check(7.,140))
