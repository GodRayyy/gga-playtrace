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


    def policy(self,**extra):
        from types import SimpleNamespace
        class Base(offline.RecordedAgent):
            def _update_crop(self,*args):
                return None
            def _plan_request(self,*args):
                return 'PLAN: decide\nCODE: none, keep, or a controller',[],'history'
            def _read_advice(self,out,el,*,allow_actions):
                return out
            def _act_prompt(self,*args):
                return 'choose'
        env=dict(vars(offline._candidate()[0]),QwenAgent=Base,Blob=lambda *args:list(args),BIG_CHANGE=.22)
        env.update(extra)
        exec((build.HERE/'src/strategy.py').read_text(),env)
        return SimpleNamespace(**env)

    def test_mark_parser(self):
        check=self.policy().read_watches
        self.assertEqual(check('**WATCH:** Box [5,0,6,20]; cow: (14,2) (47,65)\nCODE: keep'),
                         dict(box=(5,0,6,20),cow=(14,2,47,65)))
        for line in ('keep','100 200 300 400','a -4 3 4 5','a 9 0 2 3','a 1 4 1000 99',
                     'a 0 3 4 4\nWATCH: keep','_private 1 2 3 4','thing 1.1 2 3 4'):
            self.assertIsNone(check('WATCH: '+line))
        self.assertIsNone(check('CODE: keep\nWATCH: actor 0 1 2 3'))
        self.assertEqual(check('WATCH: none'),{})
        rows='a 4 8 10 10; a 1 2 3 4; b 4 5 6 7; c 1 4 7 8; d 2 3 4 5'
        self.assertEqual(check('WATCH: '+rows),dict(a=(4,8,10,10),b=(4,5,6,7),c=(1,4,7,8)))

    def test_absent_library(self):
        from unittest.mock import patch
        ns=self.policy()
        bot=ns.ExperimentQwen()
        bot.picture=ns.Image.new('RGB',(230,178))
        bot.fbox=None
        with patch.dict(ns.sprite_view.__globals__,_vision=None):
            self.assertIsNone(ns.sprite_view(bot.picture))
            self.assertNotIn('WATCH:',bot._plan_request({},0,False)[0])
            self.assertIsNone(bot.anchor)
            self.assertEqual(bot._act_prompt({},0,False,()),'choose')

    def test_bounds(self):
        ns=self.policy()
        self.assertIsNone(ns.sprite_view(ns.Image.new('RGB',(18,110))))
        plain=ns.sprite_view(ns.Image.new('RGB',(360,240)))
        for box in (None,(),(0,0,999,999),(2,3,2,3),(12,12,51,50),(-1,10,65,78),
                    (3.5,10,90,30),(False,10,100,100),(50,10,90,2000)):
            self.assertIsNone(ns.sprite_model(plain,box))
        self.assertEqual(ns.sprite_hits(plain,None),[])

    def test_color_lookup_and_shape_change(self):
        ns=self.policy()
        if ns._vision is None:
            self.skipTest('Needs OpenCV')
        photo=ns.Image.new('RGB',(300,200))
        photo.paste('orange',(20,20,39,39))
        view=ns.sprite_view(photo)
        match=ns.sprite_model(view,(66,100,128,192))
        self.assertIsNotNone(match)
        other=ns.Image.new('RGB',(300,200))
        other.paste('orange',(100,100,119,119))
        other.paste('orange',(190,120,209,139))
        other.paste('blue',(27,27,46,46))
        found=ns.sprite_hits(ns.sprite_view(other),match)
        self.assertEqual(len(found),2)
        self.assertEqual(ns.sprite_hits(ns.sprite_view(other,(0,0,200,190)),match),[])

    def test_reader_isolation_and_limits(self):
        ns=self.policy()
        counter=[0,0]
        rows=[(998,994,24,29,.9),(0,0,4,6,.8)]
        lookup=ns.watch_lookup(dict(token=rows),counter)
        self.assertEqual(lookup([]),[])
        self.assertEqual(lookup('missing'),[])
        p=lookup('Token')
        self.assertEqual(p[0][-2:],[999,999])
        self.assertEqual(p[1][5:7],[0,0])
        p[0][0]=10
        self.assertEqual(lookup('token')[0][0],998)
        self.assertEqual(counter,[3,2])
        self.assertEqual(ns.watch_text(dict(token=[])),'')
        self.assertEqual(ns.watch_text(dict(token=rows*4)).count('('),4)

    def test_lifecycle(self):
        ns=self.policy()
        if ns._vision is None:
            self.skipTest('Needs OpenCV')
        photo=ns.Image.new('RGB',(300,200))
        photo.paste('yellow',(20,20,39,39))
        data='WATCH: coin 66 100 128 192\nCODE: keep'
        for case in ('ok','late','mismatch','refused','cut','reset','crop'):
            bot=ns.ExperimentQwen()
            bot.fbox=None
            bot.last_elapsed=1.
            bot.prev_small=ns.np.zeros((4,4))
            bot._update_crop(photo,300,200)
            sent=bot._plan_request({},1.,False)
            self.assertIn('WATCH:',sent[0])
            bot.last_elapsed=38. if case=='late'else 3.
            if case=='cut':
                bot.prev_small=ns.np.ones((4,4))
            if case=='crop':
                bot.fbox=(20,20,280,180)
            if case=='reset':
                bot._new_game()
            bot._update_crop(photo,300,200)
            bot._read_advice(data,2. if case=='mismatch'else 1.,allow_actions=case!='refused')
            self.assertIsNone(bot.anchor)
            self.assertEqual(bool(bot.examples),case=='ok')
            self.assertEqual('Possible centers' in bot._act_prompt({},3.,False,()),case=='ok')
            bot.last_elapsed=45.
            bot._update_crop(photo,300,200)
            self.assertFalse(bot.examples)
            self.assertFalse(bot._watch_hits())

    def test_compiler_keeps_rejections(self):
        from unittest.mock import Mock
        deny=Mock(return_value=(None,'not allowed'))
        bot=self.policy(ctl_compile=deny).ExperimentQwen()
        self.assertEqual(bot._watch_compile('s.locate(1)'),(None,'not allowed'))
        deny.assert_called_once_with('s.locate(1)')

    def test_trial_uses_no_future_locations(self):
        from types import SimpleNamespace
        ns=self.policy(ctl_compile=lambda src:(lambda state:state.locate('item'),''))
        bot=ns.ExperimentQwen()
        bot.ctl_vnow=object()
        bot.query_count=[0,0]
        bot._watch_hits=lambda:dict(item=[(81,11,7,7,.9)])
        call,err=bot._watch_compile("s.locate('item')")
        self.assertFalse(err)
        self.assertEqual(call(SimpleNamespace(_cur=object())),[])
        self.assertEqual(bot.query_count,[0,0])
        self.assertEqual(call(SimpleNamespace(_cur=bot.ctl_vnow))[0][:2],[81,11])
        self.assertEqual(bot.query_count,[1,1])
