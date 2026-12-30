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
        from unittest.mock import Mock
        class Source(offline.RecordedAgent):
            def _send(self,ops,*args):
                return ops
            def _brief(self,info):
                return str(info['controls'])
            def _time(self,info,el):
                return str(el)
            def _log_text(self,n):
                return 'click'
            def _view(self,im):
                return im
        fake=Mock()
        fake.ready.return_value=True
        fake.generate.return_value='click 600 480'
        env=dict(vars(offline._candidate()[0]),QwenAgent=Source,MANAGER=fake)
        exec((build.HERE/'src/strategy.py').read_text(),env)
        return SimpleNamespace(**env)

    def test_click_interface(self):
        check=self.policy().click_interface
        self.assertFalse(check({}))
        self.assertFalse(check(dict(controls=None)))
        for c in ('Mouse only. Click a pack.','Click a tile and click again.','Click or tap an icon.',
                  'Mouse: pick a tile type, click to build.'):
            self.assertTrue(check(dict(controls=c)),c)
            for note in ('Press A to run','WASD moves','Keyboard optional','Use Tab to pick an item',
                         'type the answer','Shift first','Right arrow to move','hold to slide',
                         'Swipe to quit','Space to jump','A or D steer','use B for more','drag'):
                self.assertFalse(check(dict(controls=c+' '+note)),note)
        for text in ('Press Enter at the menu','Use A to move','Follow the keyboard hints.'):
            self.assertFalse(check(dict(controls='Mouse: click to begin.',description=text)))

    def test_only_one_point(self):
        read=self.policy().single_option
        self.assertEqual(read('  ACT: click 104 888'),(104,888))
        self.assertEqual(read('CLICK 0 999'),(0,999))
        for s in ('wait','click 1 2; click 3 4','click -1 3','tap Enter','move 2 4',
                  'click 5 5\nclick 6 6','click 1000 99',None,'click 8.9 4'):
            self.assertIsNone(read(s))

    def fixture(self):
        ns=self.policy()
        bot=ns.ExperimentQwen()
        buf=ns.io.BytesIO()
        ns.Image.new('RGB',(420,320),'white').save(buf,'JPEG')
        bot.pointer_obs=offline._observation(offline.Action('skip'),buf.getvalue(),controls='Use mouse only. Click buttons.')
        bot.notes=''
        bot.mode='unstick'
        return ns,bot

    def test_mixed_program(self):
        ns,bot=self.fixture()
        bot.mode='turn'
        point=dict(op='click',xy=(322,281),b='left')
        keys=[dict(op='tap',key=k,n=1)for k in ('Tab','Enter','Escape')]+[dict(op='clear')]
        result=bot._send([*keys,point],420,320,1.2,None)
        self.assertEqual(result,[point])
        self.assertEqual(bot.turn_events[0]['removed'],4)
        self.assertEqual(bot.turn_events[0]['outcome'],'preserve')
        ns.MANAGER.generate.assert_not_called()

    def test_protected_and_unchanged(self):
        ns,bot=self.fixture()
        ops=[dict(op='click',xy=(220,300),b='left')]
        self.assertIs(bot._send(ops,420,320,1.2,None),ops)
        bot.pointer_obs.info['controls']='Click with mouse or use keys.'
        ops=[dict(op='tap',key='A',n=1)]
        self.assertIs(bot._send(ops,420,320,2.,None),ops)
        self.assertFalse(bot.turn_events)
        ns.MANAGER.generate.assert_not_called()

    def test_repeat_and_preserve_budget(self):
        ns,bot=self.fixture()
        move=[dict(op='tap',key='Space',n=2)]
        self.assertEqual(bot._send(move,420,320,1.,None),[dict(op='click',b='left',xy=(600,480))])
        self.assertFalse(bot._send(move,420,320,1.45,None))
        bot.pointer_obs.info['remaining_s']=.25
        self.assertFalse(bot._send(move,420,320,2.5,None))
        self.assertEqual([r['outcome']for r in bot.turn_events],['click','defer','late'])
        ns.MANAGER.generate.assert_called_once()
        self.assertEqual(ns.MANAGER.generate.call_args.args[3:],('',18,'line'))

    def test_block_invalid_repair(self):
        for value,reason in [('click 0 1','outside'),('wait','decline'),('tap Tab','decline'),(None,'decline')]:
            ns,bot=self.fixture()
            ns.MANAGER.generate.return_value=value
            self.assertFalse(bot._send([dict(op='type',text='X')],420,320,3.,None))
            self.assertEqual(bot.turn_events[0]['outcome'],reason)

    def test_model_failure(self):
        ns,bot=self.fixture()
        ns.MANAGER.generate.side_effect=TimeoutError()
        self.assertFalse(bot._send([dict(op='tap',key='Tab',n=1)],420,320,1.,None))
        self.assertEqual(bot.turn_events[0]['outcome'],'error')
        bot._new_game()
        self.assertFalse(bot.turn_events)
        self.assertLess(bot.repair_at,0)
