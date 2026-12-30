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

    def test_delay(self):
        e=self.config()
        last=dict(frame=8,tool='click')
        reply=dict(frame=20,tool='click',ok=True)
        self.assertEqual(e.fast_receipt(last,reply,20,4),3)
        self.assertIsNone(e.fast_receipt(None,reply,20,4))
        self.assertIsNone(e.fast_receipt(last,reply,24,4))
        self.assertIsNone(e.fast_receipt(last,reply,20,0))
        for k,v in [('tool','skip'),('error','no'),('notice','stop'),('ok',False),
                    ('dropped',[dict(code='reload')]),('replaced',dict(tool='click'))]:
            self.assertIsNone(e.fast_receipt(last,{**reply,k:v},20,4))
        for i in (4,8,9,13,44):
            self.assertIsNone(e.fast_receipt(last,dict(reply,frame=i),i,4))

    def test_motion(self):
        e=self.config()
        size=(1300,850)
        a=e.np.zeros((54,96),dtype=e.np.float32)
        b=a.copy()
        b[5:14,5:14]=.3
        self.assertTrue(e.compact_view(size,a,b,3,0))
        self.assertTrue(e.compact_view(size,a,b,2,2))
        self.assertFalse(e.compact_view(size,a,b,2,0))
        self.assertFalse(e.compact_view(size,a,b,3,3))
        for c in (a,a+.001,a+.21,a+.07,b[:-1],None):
            self.assertFalse(e.compact_view(size,a,c,3,0))
        for target in ((600,480),(1200,350),(540,1600)):
            self.assertFalse(e.compact_view(target,a,b,3,0))

    def test_actor_render(self):
        from unittest.mock import patch
        e=self.config()
        with patch.object(e.QwenAgent,'_view',lambda self,frame:frame,create=True):
            p=e.ExperimentQwen()
            frame=e.Image.new('RGB',(1280,760))
            p.fbox=None
            p.mode='act'
            p.frozen=0
            p.prev_small=e.np.zeros((54,96))
            self.assertIs(p._view(frame),frame)
            p.prev_call=p.actor_call
            p.prev_small=p.prev_small.copy()
            p.prev_small[3:24,10:30]=1
            p.gap=3
            p.drawing_plan=True
            self.assertIs(p._view(frame),frame)
            p.drawing_plan=False
            p._view.__func__.__globals__['GRID_OVERLAY']=False
            self.assertEqual(p._view(frame).size,(736,437))
            self.assertEqual(len(p.turn_events),1)
            self.assertEqual(p.actor_call['streak'],1)
            p.fbox=(10,10,1200,720)
            self.assertIs(p._view(frame),frame)
            self.assertEqual(p.actor_call['streak'],0)
            p._new_game()
            self.assertIsNone(p.prev_call)
            self.assertFalse(p.turn_events)
