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


    def model(self):
        from types import SimpleNamespace
        env=dict(vars(offline._candidate()[0]),SYSTEM_ACT='act COMMON',COMMANDS='COMMON')
        exec((build.HERE/'src/strategy.py').read_text(),env)
        return SimpleNamespace(**env)

    def test_pointer_only(self):
        ns=self.model()
        for control in ('Click one tile. Click a second tile.',"Click Let's start, then click a button.",
                        'Press and hold the mouse button and drag. No keyboard controls.',
                        'Hold the mouse and release.', 'Mouse only. Click anywhere to start.'):
            self.assertIn('click',ns.gesture_set(dict(controls=control)),control)
        self.assertFalse(ns.gesture_set({}))

    def test_other_controls_remain_available(self):
        check=self.model().gesture_set
        prefix='Use mouse to click a tile and click again. '
        for tail in ('Press D to deal.', 'Use WASD.', 'Arrow keys.', 'Space starts', 'hold W',
                     'Press X', 'Up arrow fires', 'Use A or B', 'F toggles', 'W/S', '1-4',
                     'press Shift', 'Keyboard optional.', 'Tab to swap', 'type your name','Hold w and jump','Q boosts',
                     'Hold A then click', 'Turn ↑', 'F2 menu', 'Move with ArrowUp'):
            self.assertFalse(check(dict(controls=prefix+tail)),tail)
        for note in ('Press Enter to start','Press Q','Tap Space','Use WASD','Use Tab to stop.'):
            self.assertFalse(check(dict(controls=prefix,description=note)),note)

    def test_gestures(self):
        ns=self.model()
        both=ns.gesture_set(dict(controls='Right click or drag, scroll with the mouse.'))
        self.assertIn('drag',both)
        self.assertIn('hold',both)
        self.assertIn('scroll',both)
        self.assertIn('rclick',both)
        simple=ns.gesture_set(dict(controls="Click to play. Click an item."))
        self.assertEqual(simple,('click','move','clicks','wait'))
        text=ns.mouse_instructions(simple)
        self.assertIn('0 to 999',text)
        for name in ('tap','hold','drag','scroll','rclick'):
            self.assertNotIn(name+' ',text)

    def test_unknown_template_falls_back(self):
        ns=self.model()
        value='prefix instructions suffix'
        for pattern,choices in [('missing',('click',)),('instructions',()),('',('click',))]:
            self.assertEqual(ns.pointer_system(value,pattern,choices),value)
        actual=ns.pointer_system(value,'instructions',('click',))
        self.assertTrue(actual.startswith('prefix '))
        self.assertIn(' suffix',actual)
        self.assertNotIn('instructions',actual)

    def test_no_global_rewrite(self):
        ns=self.model()
        bot=ns.ExperimentQwen()
        target=offline.Action('skip')
        obs=offline._observation(target,controls='Mouse only. Click to play.')
        plain=offline._observation(target,controls='Click or press Space to play.')
        self.assertEqual(bot._step(obs,[])[0],target)
        local=bot.scoped.__globals__
        self.assertNotIn('COMMON',local['SYSTEM_ACT'])
        self.assertNotEqual(local['UNSTICK_AFTER'],6)
        self.assertIsNot(local,offline.RecordedAgent._step.__globals__)
        self.assertEqual(bot._step(plain,[])[0],target)
        self.assertFalse(bot.choices)
        self.assertEqual(ns.SYSTEM_ACT,'act COMMON')

    def test_keyboard_hold_preserves_mouse(self):
        ns=self.model()
        hold=dict(op='hold',keys=['w'],buttons=['left'],xy=(120,50))
        program=[dict(op='tap'),dict(op='type'),hold,dict(op='clear')]
        self.assertEqual(ns.clean_ops(program),[dict(hold,keys=[])])
        self.assertEqual(hold['keys'],['w'])
        self.assertFalse(ns.clean_ops([dict(hold,buttons=[])]))

    def test_plain_actions(self):
        ns=self.model()
        program=[dict(op=k)for k in ('drag','click','move','scroll','wait')]
        self.assertEqual(ns.clean_ops(program),program)
        self.assertEqual(ns.clean_ops([]),[])

    def test_underlined_text(self):
        from PIL import Image,ImageDraw
        e=self.model()
        im=Image.new('RGB',(180,90),'white')
        draw=ImageDraw.Draw(im)
        for i in range(20,160,6):
            draw.line((i,40,i,48),fill='blue',width=2)
        self.assertFalse(e.underlined_link(im,83,42))
        draw.line((20,50,160,50),fill='blue')
        self.assertTrue(e.underlined_link(im,83,42))
        self.assertTrue(e.underlined_link(im,83,50))
        self.assertFalse(e.underlined_link(im,83,34))
        for x,y in [(-1,3),(2,7),(20,80),(83,52),(170,87),(190,110)]:
            self.assertFalse(e.underlined_link(im,x,y))
        draw.rectangle((20,40,160,50),fill='blue')
        self.assertFalse(e.underlined_link(im,83,42))

    def test_link_instructions(self):
        e=self.model()
        self.assertTrue(e.protect_links(dict(controls='Use the mouse. Click to start.')))
        for term in ('link','Hyperlinks','URLs','website','underlined text'):
            for key in ('controls','description'):
                self.assertFalse(e.protect_links({key:'Select a '+term+'.'}))

    def test_hide_only_detected_targets(self):
        from copy import deepcopy
        e=self.model()
        hit=(50,40)
        skip=lambda p:p==hit
        first=dict(op='click',b='left',xy=hit)
        second=dict(op='clicks',n=5,xy=hit)
        safe=dict(op='click',b='left',xy=(20,40))
        move=dict(op='move',xy=hit)
        menu=dict(first,b='right')
        drag=dict(op='drag',xy=hit,xy2=(30,45))
        hold=dict(op='hold',buttons=['left'],keys=[],xy=hit,ms=90)
        wait=dict(op='wait',ms=120)
        ops=[move,first,second,menu,hold,safe,drag]
        old=deepcopy(ops)
        self.assertEqual(e.retain_targets(ops,skip),([move,menu,safe,drag],3))
        self.assertEqual(e.retain_targets([first,wait],skip),([],1))
        self.assertEqual(e.retain_targets([wait],skip),([wait],0))
        self.assertEqual(e.retain_targets(ops,lambda p:False),(ops,0))
        self.assertEqual(ops,old)
