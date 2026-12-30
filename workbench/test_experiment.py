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
        env=vars(offline._candidate()[0]).copy()
        exec((build.HERE/'src/strategy.py').read_text(),env)
        return SimpleNamespace(**env)

    def test_snapshot_removal(self):
        filter_snapshot=self.policy().filter_snapshot
        before='SCREEN: old\nLEARNED: aim high\nPLAN: continue'
        start='instructions\n'
        header='NOTES from your coach:\n'
        rest='Recent inputs (oldest first):\nprevious\nWARNING: test'
        text=start+header+before+'\n'+rest
        self.assertEqual(filter_snapshot(text,before),start+header+'LEARNED: aim high\nPLAN: continue\n'+rest)
        self.assertEqual(filter_snapshot(text,'PLAN: continue'),text)
        self.assertEqual(filter_snapshot(text+text,before),text+text)
        self.assertEqual(filter_snapshot(text.replace('\nRecent inputs','\nInputs'),before),
                         text.replace('\nRecent inputs','\nInputs'))
        short='SCREEN: old'
        self.assertEqual(filter_snapshot(start+header+short+'\n'+rest,short),start+rest)

    def test_missing_different_or_flat_frames(self):
        import numpy as np
        changed=self.policy().view_changed
        img=np.full((54,96),.3)
        for frame in [None,img,img.copy(),img[0],img[:,:4],img+.005]:
            self.assertFalse(changed(img,frame))
        self.assertTrue(changed(img,img+.03))
        patch=img.copy()
        patch[:8,:8]=.5
        self.assertTrue(changed(img,patch))
        self.assertFalse(changed(np.zeros(1),np.ones(1)))

    def actor(self):
        from unittest.mock import patch
        policy=self.policy()
        def apply(actor,out,el,*,allow_actions):
            actor.allowed=allow_actions
            if out:
                actor.notes=out.encode().decode()
        def prompt(actor,*args):
            return 'brief\nNOTES from your coach:\n'+actor.notes+'\nRecent inputs (oldest first):\nhistory'
        self.enterContextCompat(patch.object(policy.QwenAgent,'_read_advice',apply,create=True))
        self.enterContextCompat(patch.object(policy.QwenAgent,'_act_prompt',prompt,create=True))
        self.enterContextCompat(patch.object(policy.QwenAgent,'_plan_request',return_value='same',create=True))
        agent=policy.ExperimentQwen()
        agent.notes=''
        agent.prev_small=policy.np.zeros((54,96))
        return agent

    def enterContextCompat(self,ctx):
        ctx.start()
        self.addCleanup(ctx.stop)

    def test_refresh_and_return_to_previous_view(self):
        actor=self.actor()
        notes='SCREEN: old\nLEARNED: aim high\nPLAN: continue'
        self.assertEqual(actor._plan_request({},2.,''),'same')
        actor.prev_small[:]=1.
        actor._read_advice(notes,2.,allow_actions=False)
        self.assertFalse(actor.allowed)
        self.assertIsNone(actor.request_view)
        actor._plan_request({},12.,'')
        text=actor._act_prompt({},13.,'','k')
        self.assertNotIn('SCREEN: old',text)
        self.assertIn('LEARNED: aim high\nPLAN: continue',text)
        self.assertEqual(actor.notes,notes)
        self.assertEqual(actor.turn_events,[dict(kind='decision',source='transient-notes',age=11.)])
        actor.prev_small[:]=0.
        self.assertIn(notes,actor._act_prompt({},14.,'','k'))
        actor._read_advice(notes,12.)
        self.assertTrue(actor.allowed)
        self.assertNotIn('SCREEN:',actor._act_prompt({},15.,'','k'))
        actor._new_game()
        self.assertIsNone(actor.advice_view)
        self.assertFalse(actor.turn_events)

    def test_plan_identity_and_empty_reply(self):
        actor=self.actor()
        for sent,received in [(2.,3.),(4.,4.)]:
            actor._plan_request({},sent,'')
            actor._read_advice('SCREEN: old',received)
            self.assertEqual(actor.advice_view is None,sent!=received)
        ref=actor.advice_view
        actor._plan_request({},9.,'')
        actor._read_advice('',9.)
        self.assertIs(actor.advice_view,ref)
        actor._plan_request({},10.,'')
        actor._read_advice('PLAN: next',10.)
        self.assertIsNone(actor.advice_view)
        actor._plan_request({},11.,'')
        actor._new_game()
        self.assertIsNone(actor.request_view)
