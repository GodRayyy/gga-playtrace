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

    def test_response_is_away_from_target(self):
        e=self.config()
        a=e.Image.new('L',(800,500),50)
        b=a.copy()
        b.paste(230,(20,30,30,42))
        self.assertEqual(e.local_delta(a,a,b,(320,240),None),(31,72,120))
        self.assertEqual(e.local_delta(a,a,b,(320,240),(10,20,410,420)),(37,40,120))
        self.assertIsNone(e.local_delta(a,a,b,(37,40),None))
        self.assertEqual(e.local_delta(a,a,b,(38,40),None),(31,72,120))
        self.assertIsNone(e.local_delta(a,a,b,(320,240),(50,50,490,450)))
        self.assertIsNone(e.local_delta(b,a,b,(320,240),None))
        self.assertIsNone(e.local_delta(a,a,b,(-1,0),None))

    def test_ignore_noise_and_large_scene_changes(self):
        e=self.config()
        a=e.Image.new('L',(400,320),30)
        b=a.copy()
        b.paste(240,(20,30,23,33))
        self.assertIsNone(e.local_delta(a,a,b,(350,290),None))
        b.paste(240,(20,30,350,230))
        self.assertIsNone(e.local_delta(a,a,b,(350,290),None))
        self.assertIsNone(e.local_delta(a,a,a,(350,290),None))
        self.assertIsNone(e.local_delta(a,a,b.resize((400,310)),(350,290),None))
        self.assertIsNone(e.local_delta(a,a,b.convert('RGB'),(350,290),None))

    def test_clicks_need_successful_receipts(self):
        e=self.config()
        ack=dict(ok=True,tool='click',frame=24)
        self.assertTrue(e.read_click(ack,24,{}))
        for k,v in (('notice','error'),('ok',False),('error','fault'),('replaced',True),
                    ('frame',12),('dropped',[1]),('tool','skip')):
            self.assertFalse(e.read_click({**ack,k:v},24,{}))
        for held in ({'keys':['w']},{'buttons':['left']}):
            self.assertFalse(e.read_click(ack,24,held))
        self.assertFalse(e.read_click(dict(ack,frame=None),None,{}))

    def test_target_and_scope_must_still_match(self):
        e=self.config()
        frame=e.Image.new('RGB',(400,300),'white')
        mark=(3.,None,(180,120),frame.convert('L'))
        ok=(4.,-20.,(182,123),frame.size,None,frame)
        self.assertTrue(e.stable_repeat(mark,*ok))
        self.assertFalse(e.stable_repeat(None,*ok))
        for index,change in ((0,2.99),(0,23.01),(1,2.01),(2,(182,124)),(3,(420,300)),(4,(0,0,400,300))):
            args=list(ok)
            args[index]=change
            self.assertFalse(e.stable_repeat(mark,*args))
        frame.paste('black',(20,0,51,130))
        self.assertTrue(e.stable_repeat(mark,*ok))
        frame.paste('black',(165,112,192,131))
        self.assertFalse(e.stable_repeat(mark,*ok))

    def test_burst_only_uses_an_ordinary_left_click(self):
        from types import SimpleNamespace
        e=self.config()
        table=SimpleNamespace(has=lambda name:True,max_steps=8,max_dur=30,
                              step_fields={'x','y','keys','buttons','duration_ms'})
        click=dict(op='click',b='left',xy=(333,440))
        for mode in ('act','repeat','controller','turn','unstick','open'):
            self.assertEqual(e.plain_click([click],mode,table),mode in ('act','repeat'))
        for ops in ([],[click,click],[dict(click,b='right')],[dict(click,op='clicks')]):
            self.assertFalse(e.plain_click(ops,'act',table))
        for k,v in (('max_steps',7),('max_dur',29),('step_fields',{'x','y'}),('has',lambda name:name=='click')):
            small=SimpleNamespace(**{**vars(table),k:v})
            self.assertFalse(e.plain_click([click],'act',small))

    def test_menu_handoff_clears_response(self):
        from types import SimpleNamespace
        e=self.config()
        q=SimpleNamespace(sent=1,response=1,applied_click=1,available=True)
        e.ExperimentQwen.clear_feedback(q)
        self.assertIsNone(q.response)
        self.assertIsNone(q.applied_click)
        self.assertIsNone(q.sent)
        self.assertFalse(q.available)

    def test_one_consumption_and_fallback_history(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        e=self.config()
        q=e.ExperimentQwen()
        q.table=SimpleNamespace(has=lambda name:True,max_steps=200,max_dur=40,
                                step_fields={'keys','buttons','x','y','duration_ms'})
        q.available=q.use_sequence=True
        q.picture=e.Image.new('RGB',(500,400),'white')
        q.mode='act'
        q.fbox=None
        q.response=(1.,None,(250,200),q.picture.convert('L'))
        op=[dict(op='click',xy=(500,500),b='left')]
        with patch.object(e.QwenAgent,'_send') as call:
            q._send(op,500,400,1.2,'test')
            self.assertEqual(call.call_args.args[0],[dict(op='clicks',xy=(500,500),n=3)])
            self.assertEqual(q.next_entry['ops'],op)
            self.assertIsNone(q.response)
            self.assertEqual(q.last_burst,1.2)
            self.assertEqual(len(q.turn_events),1)
            q._send(op,500,400,4.,'test')
            self.assertEqual(call.call_args.args[0],op)
            self.assertEqual(len(q.turn_events),1)
            q._new_game()
            self.assertIsNone(q.response)
            self.assertFalse(q.turn_events)

    def test_clear_stale_signal_before_next_click(self):
        from unittest.mock import patch
        e=self.config()
        q=e.ExperimentQwen()
        image=e.Image.new('RGB',(500,400),'white')
        mark=(1.,None,(250,200),image.convert('L'))
        with patch.object(e.QwenAgent,'_update_crop',create=True):
            for idle,active,scope in ((True,.02,None),(False,0.,None),(True,0.,(0,0,400,300))):
                q.available,q.win_active,q.fbox=idle,active,scope
                q.response=mark
                q._update_crop(image,500,400)
                self.assertIsNone(q.response)
            q.available,q.win_active,q.fbox=True,0.,None
            q.response=mark
            q._update_crop(image,500,400)
            self.assertEqual(q.response,mark)

    def test_click_at_its_application_frame(self):
        check=self.config().read_click
        receipt=dict(frame=64,ok=True,tool='click')
        held=dict(keys=[],buttons=['left'],pointer=[31,37])
        down=dict(keys=[],buttons=['left'],x=31,y=37,start_frame=64,end_frame=66)
        up=dict(keys=[],buttons=[],x=None,y=None,start_frame=66,end_frame=266)
        steps=[down,up]
        self.assertTrue(check(receipt,64,held,.1,steps))
        for patched in (dict(dropped=[dict(code='input_failed')]),dict(ok=False),dict(frame=65),dict(frame=64.),
                        dict(tool='sequence'),dict(notice='late'),dict(replaced={'tool':'click'}),dict(error='failed')):
            self.assertFalse(check({**receipt,**patched},64,held,.1,steps))
        for change in (dict(buttons=['left','right']),dict(keys=['Space']),dict(pointer=[32,37]),dict(buttons=[])):
            self.assertFalse(check(receipt,64,{**held,**change},.1,steps))
        for changed in (dict(end_frame=67),dict(x=37),dict(y=-37),dict(buttons=['middle']),
                        dict(keys=['w']),dict(start_frame=60)):
            self.assertFalse(check(receipt,64,held,.1,[{**down,**changed},up]))
        for changed in (dict(start_frame=71),dict(buttons=['left']),dict(x=2),dict(keys=['Space'])):
            self.assertFalse(check(receipt,64,held,.1,[down,{**up,**changed}]))
        for duration in (-.1,0,.05,.2,.5,None):
            self.assertFalse(check(receipt,64,held,duration,steps))
        for incomplete in ([],None,[down],[None,up],[down,up,down]):
            self.assertFalse(check(receipt,64,held,.1,incomplete))
