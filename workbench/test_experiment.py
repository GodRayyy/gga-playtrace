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

    def test_mouse_scope(self):
        e=self.config()
        for text in ('Click to play','Use the mouse','Drag and drop','Tap a tile','Touch a button'):
            self.assertEqual(e.input_scope(text),(True,True))
        self.assertEqual(e.input_scope('Press Tab then click.'),(False,True))
        self.assertEqual(e.input_scope('Click the links.'),(True,False))
        for text in ('','Press Enter','Arrow keys rotate','Space drops your token',None):
            self.assertEqual(e.scope_hint(e.input_scope(text)),'')

    def test_button_and_key_programs(self):
        from copy import deepcopy
        e=self.config()
        click=dict(op='click',b='left',xy=(30,50))
        move=dict(op='move',xy=(30,50),ms=0)
        tap=lambda k:dict(op='tap',key=k,n=1)
        hold=dict(op='hold',keys=['w','Tab'],buttons=['left'],xy=(30,50),ms=250)
        ops=[tap('Enter'),click,tap('Tab'),tap('Enter'),tap('Space'),move,hold,tap('w')]
        original=deepcopy(ops)
        self.assertEqual(e.in_game(ops,(True,True),lambda p:True),
                         ([ops[0],move,dict(hold,keys=['w'],buttons=[],xy=None),ops[-1]],4,2))
        self.assertEqual(ops,original)
        self.assertEqual(e.in_game(ops,(False,False),None),(original,0,0))
        more=[tap('Tab'),dict(op='wait',ms=20),tap('Enter')]
        self.assertEqual(e.in_game(more,(True,False),None),([],2,0))
        back=dict(op='hold',keys=['Shift','Tab'],buttons=[],xy=None,ms=100)
        refocus=[back,click,tap('Enter')]
        self.assertEqual(e.in_game(refocus,(True,False),None),([click,tap('Enter')],2,0))
        self.assertEqual(e.in_game(refocus,(True,True),lambda p: True),([],3,1))
        self.assertEqual(e.in_game([click]*3,(True,True),lambda p:False),([click]*3,0,0))

    def test_underlined_text(self):
        from PIL import Image,ImageDraw
        e=self.config()
        im=Image.new('RGB',(180,90),'white')
        draw=ImageDraw.Draw(im)
        for i in range(20,160,6):
            draw.line((i,40,i,48),fill='blue',width=2)
        self.assertFalse(e.underlined_link(im,83,42))
        draw.line((20,50,160,50),fill='blue')
        self.assertTrue(e.underlined_link(im,83,42))
        for x,y in [(-1,3),(2,7),(20,80),(83,52),(170,87),(190,110)]:
            self.assertFalse(e.underlined_link(im,x,y))
        draw.rectangle((20,40,160,50),fill='blue')
        self.assertFalse(e.underlined_link(im,83,42))

    def test_allow_keyboard_and_pointer(self):
        e=self.config()
        hold=lambda keys:dict(op='hold',keys=keys,buttons=[],xy=None,ms=150)
        action=[dict(op='tap',key='Enter',n=1),hold(['ArrowRight','Space'])]
        self.assertEqual(e.in_game(action,(True,True),lambda p:True),(action,0,0))
        for name in ('click','clicks'):
            ops=[dict(op=name,xy=(100,400))]
            self.assertEqual(e.in_game(ops,(True,True),lambda p:p==(100,400)),([],0,1))
            self.assertEqual(e.in_game(ops,(True,False),None),(ops,0,0))
