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

    def ns(self):
        env=vars(offline._candidate()[0]).copy()
        exec((build.HERE/'src/strategy.py').read_text(),env)
        return env

    def test_choices(self):
        check=self.ns()['repeatable_clicks']
        self.assertFalse(check({}))
        self.assertTrue(check(dict(controls='Click a tool, then click its destination.')))
        for text in ['Limited resources', 'Collect cards', 'Wrong moves cost time',
                     'Alternate turns on the board', 'One shot', 'Click only once']:
            self.assertFalse(check(dict(controls='Mouse only. Click the target.',description=text)))
        for text in ['Shift', 'Space', 'WASD', 'Right-click', 'press B', 'mouse wheel', 'hold for power']:
            self.assertFalse(check(dict(controls='Tap or click an icon. '+text)))

    def test_cooldown(self):
        ready=self.ns()['ready_to_play']
        self.assertTrue(ready(6.,6.,{},0.))
        self.assertTrue(ready(29.99,28.,{},0.))
        for args in [(5.9,6.,{},0.),(7.,6.,{},.1),(7.,None,{},0.),
                     (8.1,6.,{},0.),(30.,29.,{},0.),(7.,6.,{'keys':['w']},0.),
                     (7.,6.,{'buttons':['left']},0.)]:
            self.assertFalse(ready(*args))

    def test_only_taps(self):
        check=self.ns()['tap_program']
        tap=dict(op='click',b='left')
        self.assertTrue(check([tap,dict(op='clicks',n=3)]))
        for value in ([],[dict(tap,b='right')],[dict(op='hold')],[tap,dict(op='drag')],[dict(op='tap')]):
            self.assertFalse(check(value))

    def prepare_tap(self,t=8.,mode='turn'):
        bot=self.ns()['ExperimentQwen']()
        bot.turn_hold=True
        bot.ctl=bot.turn_ops=None
        bot.last_elapsed=t
        bot.mode=mode
        bot.turn_moves=1
        bot.desc=''
        bot.turn_until=t+1
        result=bot._send([dict(op='click',b='left',xy=(300,400))],1000,1000,t,b'')
        self.assertEqual(result,offline.Action('click',dict(x=300,y=400)))
        x=offline._observation(offline.Action('skip'),controls='Click or tap.',mode='turn-wait',t=t+1.)
        x.elapsed_s=x.t
        return bot,x

    def test_release_after_settling(self):
        bot,x=self.prepare_tap()
        self.assertTrue(bot.early_tap)
        for now,want in [(8.6,False),(9.,True),(9.2,False)]:
            x.t=x.elapsed_s=now
            bot._step(x,[])
            self.assertEqual(bool(bot.turn_events),want)
        self.assertFalse(bot.turn_hold)
        self.assertFalse(bot.early_tap)

    def test_pending_and_errors(self):
        for flag in ('pending','controller','handoff','refusal','dropped','different','rewind','rules'):
            with self.subTest(flag=flag):
                bot,x=self.prepare_tap()
                if flag=='pending':bot.pending_plan=object()
                if flag=='controller':bot.ctl=type('C',(),{'on':True})()
                if flag=='handoff':bot.turn_ops=[{'op':'click'}]
                if flag=='refusal':x.last_action={'ok':False}
                if flag=='dropped':x.last_action={'dropped':[{'code':'reload'}]}
                if flag=='different':x.info['description']='Next level'
                if flag=='rewind':x.t=x.elapsed_s=1.
                if flag=='rules':x.info['controls']='Click or tap. Three moves.'
                bot._step(x,[])
                self.assertFalse(bot.early_tap)
                self.assertTrue(bot.turn_hold)
                self.assertFalse(bot.turn_events)

    def test_deadline_and_reset(self):
        bot,x=self.prepare_tap(29.)
        bot._step(x,[])
        self.assertFalse(bot.early_tap)
        self.assertTrue(bot.turn_hold)
        bot,x=self.prepare_tap()
        bot._new_game()
        self.assertFalse(bot.early_tap)
        for t,mode in ((10.,'act'),(31.,'turn'),(4.,'repeat')):
            self.assertFalse(self.prepare_tap(t,mode)[0].early_tap)
