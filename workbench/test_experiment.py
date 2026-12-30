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
        ns=vars(offline._candidate()[0]).copy()
        exec((build.HERE/'src/strategy.py').read_text(),ns)
        return SimpleNamespace(**ns)

    def answer(self):
        return 'SCREEN: board\nSCORE: ?\nLEARNED: collect stars\nPLAN: move right\nMODE: turns\nACT: click 500 100\nCODE: none'

    def test_format(self):
        ns=self.policy()
        answer=self.answer()
        self.assertTrue(ns.complete_review(answer))
        self.assertTrue(ns.complete_review(answer.replace('turns','live')))
        for case in (answer.replace('none','def control()'),answer+'\ndef control(s): pass',answer.replace('LEARNED','OBS'),
                     answer.replace('PLAN: move right','PLAN:  '),answer.replace('turns','quick'),
                     answer+'\nACT: click 222 111','',answer.replace('SCREEN:','screen:')):
            self.assertFalse(ns.complete_review(case))

    def test_valid_fast_plan(self):
        from unittest.mock import Mock
        from copy import deepcopy
        post=Mock(return_value=({'message':{'content':self.answer()}},{'completion_tokens':87}))
        request=dict(temperature=.6,max_tokens=3000,messages=[dict(role='user',content='ready')],
                     chat_template_kwargs=dict(enable_thinking=True,preserve_thinking=True))
        before=deepcopy(request)
        review=self.policy().QuickReview(post,1000)
        self.assertEqual(review(request,150),post.return_value)
        self.assertEqual((review.result,review.tokens),('ok',87))
        outgoing=post.call_args.args[0]
        self.assertEqual(outgoing['messages'],before['messages'])
        self.assertEqual(outgoing['chat_template_kwargs'],dict(enable_thinking=False,preserve_thinking=True))
        self.assertEqual((outgoing['temperature'],outgoing['max_tokens']),(0.,1000))
        self.assertEqual(before,request)
        review(request,150)
        post.assert_called_with(before,150)

    def test_incomplete_fast_reply_uses_unmodified_request(self):
        from unittest.mock import Mock
        for content,finish in (('','stop'),('SCREEN: map','stop'),(self.answer(),'length')):
            bad=({'message':{'content':content},'finish_reason':finish},{'completion_tokens':5})
            good=({'message':{'content':self.answer()}},{})
            post=Mock(side_effect=[bad,good])
            req=dict(max_tokens=3000,chat_template_kwargs=dict(enable_thinking=True))
            review=self.policy().QuickReview(post,1000)
            self.assertEqual(review(req,150),good)
            self.assertEqual((review.result,review.tokens),('retry',5))
            self.assertEqual(post.call_count,2)
            self.assertIs(post.call_args.args[0],req)
            self.assertTrue(req['chat_template_kwargs']['enable_thinking'])

    def test_template_rejection_reuses_original_request(self):
        from unittest.mock import Mock
        from urllib.error import HTTPError
        req=dict(chat_template_kwargs=dict(enable_thinking=True))
        for status in (400,422,503):
            post=Mock(side_effect=[HTTPError('test',status,'rejected',{},None),({}, {})])
            review=self.policy().QuickReview(post,1000)
            if status==503:
                with self.assertRaises(HTTPError):
                    review(req,150)
                self.assertEqual(post.call_count,1)
            else:
                self.assertEqual(review(req,150),({}, {}))
                self.assertEqual(review.result,'format')
                self.assertIs(post.call_args.args[0],req)

    def test_schedule_and_game_reset(self):
        agent=self.policy().ExperimentQwen()
        agent.was_quick=agent.want_quick=agent.quick_disabled=True
        agent.quick=object()
        agent._new_game()
        self.assertFalse(agent.was_quick or agent.want_quick or agent.quick_disabled or agent.quick or agent.turn_events)

    def test_queue_uses_one_shared_slot(self):
        from concurrent.futures import ThreadPoolExecutor
        from types import SimpleNamespace
        from unittest.mock import Mock
        from threading import Event
        ns=self.policy()
        let_go=Event()
        class Client:
            def _post_full(self,body,timeout):
                if not let_go.wait(5):
                    raise RuntimeError('timed out')
                return reply,{}
            def generate(self,*args):
                return self._post_full(dict(chat_template_kwargs=dict(enable_thinking=True)),150)
        reply=dict(message={'content':self.answer()})
        with ThreadPoolExecutor(1) as pool:
            owner=SimpleNamespace(client=Client(),pool=pool,current=None,start=Mock())
            owner.available=lambda:owner.current is None or owner.current.done()
            bot=SimpleNamespace(turn_events=[],want_quick=True,turn_hold=True)
            q=ns.ReviewQueue(owner,bot)
            request=('system',[],'input','SCREEN:',1000,'plan',None,object())
            try:
                fut=q.start(request)
                self.assertIs(fut,owner.current)
                self.assertFalse(q.available())
                self.assertNotIn('_post_full',vars(owner.client))
                self.assertTrue(bot.was_quick)
                self.assertEqual(len(bot.turn_events),1)
                owner.start.assert_not_called()
            finally:
                let_go.set()
            self.assertEqual(fut.result(),(reply,{}))
            self.assertTrue(q.available())
            self.assertEqual(bot.quick.result,'ok')
            bot.want_quick=False
            self.assertIs(q.start(request),owner.start.return_value)
            owner.start.assert_called_once_with(request)
            self.assertFalse(bot.was_quick)
            self.assertIsNone(bot.quick)

    def test_no_fast_path_for_nonplan_requests(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        bot=SimpleNamespace(want_quick=True)
        owner=Mock()
        q=self.policy().ReviewQueue(owner,bot)
        for args in [(),('system',[],'text','',50,'line',None,object()),
                     ('system',[],'text','SCREEN:',1000,'plan',None,None)]:
            q.start(args)
            owner.start.assert_called_with(args)
            self.assertFalse(bot.was_quick)
        owner.pool.submit.assert_not_called()
