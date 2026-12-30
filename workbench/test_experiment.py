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
        ns['BIG_CHANGE']=.22
        exec((build.HERE/'src/strategy.py').read_text(),ns)
        ns['time']=SimpleNamespace(perf_counter=lambda:0.)
        return SimpleNamespace(**ns)

    def left(self,n=3):
        steps=[]
        for i in range(n):
            for j,ms in enumerate((20,50,40)):
                steps.append(dict(keys=[],buttons=['left'] if j==1 else [],x=20+i*4,y=80,duration_ms=ms))
        return dict(steps=steps+[dict(steps[-1],duration_ms=0)])

    def pending(self,frame=12,delay=5):
        press=dict(x=100,y=30,buttons=['left'],keys=[],start_frame=frame+delay,end_frame=frame+delay+1)
        up=dict(press,buttons=[],start_frame=press['end_frame'],end_frame=press['end_frame']+1)
        return [press,up]

    def test_short_left_clicks(self):
        count=self.config().click_count
        for n in range(1,7):
            self.assertEqual(count('sequence',self.left(n)),n)
        self.assertEqual(count('sequence',self.left(7)),0)
        self.assertEqual(count('click',dict(x=10,y=10)),1)
        self.assertEqual(count('click',dict(button='right',x=10,y=10)),0)
        self.assertEqual(count('skip',{}),0)
        repeated=self.left(1)
        steps=repeated['steps']
        steps[1:3]=[dict(s,duration_ms=30) for s in steps[1:3]]*5
        self.assertEqual(count('sequence',repeated),5)

    def test_exclude_focus_keys_mouse_motion_and_wheel(self):
        count=self.config().click_count
        for k,v in [('buttons',['right']),('keys',['Tab']),('x',167),('duration_ms',170),('wheel',80)]:
            params=self.left()
            params['steps'][1][k]=v
            self.assertEqual(count('sequence',params),0)
        joined=self.left()
        joined['steps'][-1:-1]=[dict(joined['steps'][-1],keys=keys,duration_ms=70)
                               for keys in (['Tab'],[],['Enter'],[])]
        self.assertEqual(count('sequence',joined),0)
        moved=self.left()
        moved['steps'][1:2]=[moved['steps'][1],dict(moved['steps'][1],x=50)]
        self.assertEqual(count('sequence',moved),0)

    def test_require_neutral_end_and_no_long_press(self):
        ns=self.config()
        for k,v in [('duration_ms',60),('buttons',['left']),('keys',['q']),('y',250)]:
            tx=self.left()
            tx['steps'][-1][k]=v
            self.assertEqual(ns.click_count('sequence',tx),0)
        press,release=self.pending()
        r=dict(frame=12,ok=True,tool='sequence')
        self.assertIsNone(ns.click_tail([press],12,r))
        self.assertIsNone(ns.click_tail([press,dict(release,x=37)],12,r))
        self.assertIsNone(ns.click_tail([press,dict(release,start_frame=100)],12,r))
        self.assertEqual(ns.click_tail([press,release],12,r),5)

    def test_check_receipt(self):
        tail=self.config().click_tail
        ack=dict(frame=12,ok=True,tool='sequence')
        self.assertEqual(tail(self.pending(),12,ack),5)
        self.assertEqual(tail(self.pending(),12,dict(ack,tool='skip')),5)
        for err in (dict(frame=13),dict(ok=False),dict(tool='click'),dict(dropped=[{}]),dict(notice='x'),dict(error='x')):
            self.assertIsNone(tail(self.pending(),12,dict(ack,**err)))

    def run_pair(self,second='click',restarted=False,changed=False,problem=None):
        from types import SimpleNamespace
        ns=self.config()
        bot=ns.ExperimentQwen()
        bot.game_epoch=8
        bot.prev_small=ns.np.zeros((54,96))
        a=SimpleNamespace(frame=8,tool='sequence',mode='ctl',t=.4,action=ns.Action('sequence',self.left()))
        self.assertEqual(bot._step(a,None),(a.action,0.))
        self.assertTrue(bot.click_chain)
        if restarted:
            bot._new_game()
            bot.game_epoch+=1
        ack=dict(dict(frame=12,ok=True,tool='sequence'),**(problem or {}))
        b=SimpleNamespace(frame=12,mode='act',t=.6,action=ns.Action(second,dict(x=66,y=30)),last_action=ack,program=self.pending())
        if changed:
            original=ns.QwenAgent._step
            def advance(agent,obs,tools):
                agent.prev_small=ns.np.ones((54,96))
                return original(agent,obs,tools)
            from unittest.mock import patch
            with patch.object(ns.QwenAgent,'_step',advance):
                result=bot._step(b,None)
        else:
            result=bot._step(b,None)
        self.assertIs(result[0],b.action)
        return bot,result[1]

    def test_agent_wait_and_clear(self):
        bot,pad=self.run_pair()
        self.assertAlmostEqual(pad,.202)
        self.assertFalse(bot.click_chain)
        self.assertEqual([e['source'] for e in bot.turn_events],['finish-click'])
        bot._new_game()
        self.assertEqual(bot.turn_events,[])

    def test_skip_continues_and_keyboard_is_never_delayed(self):
        bot,pad=self.run_pair(second='skip')
        self.assertEqual(pad,0.)
        self.assertTrue(bot.click_chain)
        self.assertEqual(self.run_pair(second='press_key')[1],0.)

    def test_reset_and_invalid_receipt(self):
        for params in (dict(restarted=True),dict(changed=True),dict(problem=dict(error='x')),
                       dict(problem=dict(dropped=['reload'])),dict(problem=dict(frame=88))):
            bot,pad=self.run_pair(**params)
            self.assertEqual(bot.turn_events,[])
            self.assertEqual(pad,0.)

    def test_minimum_delay(self):
        wait=self.config().click_wait
        self.assertAlmostEqual(wait(10,.21,.14),.402)
        self.assertAlmostEqual(wait(7,.11,.10),.202)
        self.assertEqual(wait(7,.21,.10),.10)
        self.assertEqual(wait(4,.1,.4),.4)
        self.assertEqual(wait(None,.12,.11),.11)
