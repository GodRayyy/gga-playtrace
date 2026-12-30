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

    def test_only_related_warnings_are_corrected(self):
        apply=self.config().clean_warnings
        intro='The game refused your previous input: key'
        freeze='The screen has not changed for 3 replies: your inputs are not working.'
        loop='You repeated the same input 4 times with almost no effect. Change it.'
        dead='On this screen these inputs did nothing: '
        command='click 40 30'
        text='\n'.join((intro,freeze,loop,dead+command+' | click 40 300'))
        self.assertEqual(apply(text,command,1),intro+'\n'+dead+'click 40 300')
        self.assertEqual(apply(text,command,5),'\n'.join((intro,freeze,loop,dead+'click 40 300')))
        self.assertEqual(apply(dead+command,command,0),'')
        self.assertEqual(apply(dead+command,command+'0',0),dead+command)

    def test_small_changes_only_on_stable_views(self):
        e=self.config()
        a=e.Image.new('L',(1600,1000),60)
        b=a.copy()
        b.paste(80,(90,90,135,115))
        c=b.copy()
        c.paste(225,(225,30,235,40))
        self.assertIsNone(e.local_delta(a,b,c,(500,450),None,moving=True))
        self.assertTrue(e.local_delta(b,b,c,(500,450),None))
        c.paste(220,(225,30,270,70))
        self.assertTrue(e.local_delta(a,b,c,(500,450),None,moving=True))

    def test_history_lifetime_and_scope(self):
        e=self.config()
        cls=e.ExperimentQwen
        from unittest.mock import patch
        from types import SimpleNamespace
        clicked=dict(cmd='click 12 43',active=0.)
        bot=SimpleNamespace(response=(clicked,None,1.,(55,44,10)),mentioned=None,
                            fbox=None,last_elapsed=1.4,turn_events=[],log=[clicked])
        cls._log_text.__globals__['FROZEN_EPS']=.004
        with patch.object(e.QwenAgent,'_log_text',return_value='original',create=True):
            obj=object.__new__(cls)
            obj.__dict__.update(vars(bot))
            self.assertIn('55 44',obj._log_text(4))
            self.assertEqual(len(obj.turn_events),1)
            for box,now,log in (((1,1,12,12),1.4,[clicked]),(None,1.,[clicked]),
                                (None,1.5,[dict(clicked)]),(None,6.1,[clicked]),(None,2.,[clicked]+[{}]*4)):
                obj.fbox,obj.last_elapsed,obj.log=box,now,log
                self.assertEqual(obj._log_text(4),'original')
                self.assertIsNone(obj.mentioned)
            obj.clear_feedback()
            self.assertIsNone(obj.response)
            self.assertEqual(len(obj.turn_events),1)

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
