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


    def setup_policy(self):
        from types import SimpleNamespace
        class Source(offline.RecordedAgent):
            def _new_game(self):
                super()._new_game()
                self.last_elapsed=0.
                self.ctl=self.fbox=self.plan_t=None
                self.turn_hold=True
                self.turn_moves=0
                self.turn_still=4
                self.turn_ops=None
            def _update_crop(self,frame,W,H):
                pass
            def _step(self,obs,tools):
                self.mode=obs.mode
                self.last_elapsed=obs.t
                self.prev_small=obs.small
                self._update_crop(None,1,1)
                if self.mode=='turn':
                    self.turn_moves+=1
                    self.turn_until=self.last_elapsed+1.4
                elif self.turn_still>=3 and self.turn_hold and self.turn_until<=self.last_elapsed and self.pending_plan is None:
                    self.plan_t=self.last_elapsed
                    self.pending_plan=True
                return obs.action,0.
        env=dict(vars(offline._candidate()[0]),QwenAgent=Source,_jpeg_of=lambda b:b)
        exec((build.HERE/'src/strategy.py').read_text(),env)
        return SimpleNamespace(**env)

    def test_accepted_turns(self):
        ok=self.setup_policy().mouse_turn
        s=dict(keys=[],buttons=['left'])
        u=dict(keys=[],buttons=[])
        self.assertTrue(ok('sequence',dict(steps=[s,u])))
        self.assertTrue(ok('click',{}))
        self.assertTrue(ok('drag',dict(button='left')))
        self.assertFalse(ok('click',dict(button='right')))
        self.assertFalse(ok('hold_keys',dict(keys=['a'])))
        for steps in ([],[u],[dict(s,keys=['e'])],[s,dict(u,wheel=23)],[dict(s,buttons=['right'])],[None]):
            self.assertFalse(ok('sequence',dict(steps=steps)))

    def test_receipts_and_final_step(self):
        ns=self.setup_policy()
        receipt=dict(tool='skip',frame=36,ok=True)
        self.assertTrue(ns.mouse_receipt(receipt,'skip',36))
        for other in (dict(ok=False),dict(tool='drag'),dict(frame=37),dict(dropped=[{'code':'reload'}]),
                      dict(replaced=True),dict(error='notice'),dict(notice='busy')):
            self.assertFalse(ns.mouse_receipt(dict(receipt,**other),'skip',36))
        free=dict(keys=[],buttons=[],pointer=[13,7])
        state=dict(keys=[],buttons=[],x=None,y=None,start_frame=34,end_frame=234)
        self.assertTrue(ns.released(36,free,0.,[state]))
        self.assertTrue(ns.released(236,free,0.,[]))
        for seq in ([state,state],[None],[dict(state,start_frame=37)],[dict(state,end_frame=36)],None):
            self.assertFalse(ns.released(36,free,0.,seq))
        self.assertFalse(ns.released(36,{},0,[]))

    def test_motion(self):
        ns=self.setup_policy()
        a=ns.np.zeros((54,96))
        self.assertTrue(ns.close_image(a,a))
        self.assertFalse(ns.close_image(a,a.T))
        self.assertFalse(ns.close_image(a,a+.002))
        for changed in (a+.002,a.copy()):
            changed[1:5,2:5]=.25
            s=ns.stable_release(None,8,a,a)
            self.assertEqual(ns.stable_release(s,12,a,changed)[2],1)
            self.assertEqual(ns.stable_release(s,12,changed,changed)[2],1)
            self.assertEqual(ns.stable_release(s,16,a,a)[2],1)
            self.assertEqual(ns.stable_release(s,12,a,a)[2],2)

    def run_frames(self,case='ok'):
        from types import SimpleNamespace
        ns=self.setup_policy()
        q=ns.ExperimentQwen()
        events=[]
        for i in range(5):
            f=20+i*4
            m='turn'if i==0 else'turn-wait'
            prev='click'if i==1 else'skip'
            act=offline.Action('click',dict(x=10,y=11))if i==0 else offline.Action('skip')
            o=SimpleNamespace(frame=f,t=f/20,mode=m,action=act,program_left_s=.1 if i==1 else 0.,
                              program=[],held=dict(keys=[],buttons=['left']if i==1 else[]),
                              frames=[b'frame',b'frame'],image=b'frame',small=ns.np.zeros((54,96)),
                              last_action=dict(tool=prev,ok=True,frame=f))
            if i==3:
                if case=='pressure':o.held['buttons']=['left']
                if case=='movement':o.small+=.02
                if case=='receipt':o.last_action['ok']=False
                if case=='crop':q.fbox=(20,25,40,45)
                if case=='missing':o.frames=[]
                if case=='busy':q.ctl=SimpleNamespace(on=True)
                if case=='reset':q._new_game()
            if i==4 and case=='settling':q.turn_still=2
            if case=='reset' and i>=3:q.turn_hold=False
            ret=q._step(o,[])
            self.assertIs(ret[0],o.action)
            self.assertIsNone(q.turn_obs)
            self.assertIsNone(q.old_until)
            events.extend(q.turn_events)
        return q,events

    def test_early_launch(self):
        q,events=self.run_frames()
        self.assertAlmostEqual(q.turn_until,2.4)
        self.assertEqual(q.plan_t,1.8)
        self.assertIsNone(q.expected_tool)
        self.assertEqual(events,[dict(kind='decision',source='settled-replan',lead_ms=600,move=1)])
        q._new_game()
        self.assertFalse(q.turn_events)
        self.assertIsNone(q.released_state)

    def test_keep_base_deadline(self):
        for case in ('pressure','movement','receipt','crop','missing','busy','settling','reset'):
            q,events=self.run_frames(case)
            self.assertFalse(events,case)
            self.assertIsNone(q.plan_t)
            if case!='reset':
                self.assertAlmostEqual(q.turn_until,2.4)
