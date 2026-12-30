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

    def test_brief_clause(self):
        extract=self.policy().objective_clause
        for head in ['Score is','Scoring:','Your score equals','SCORE COUNTS','Score measures']:
            line=head+' distance; penalties also apply.'
            self.assertEqual(extract('Deliver the parcel.  '+line),line)
            self.assertEqual(extract(line),line)
        for text in ('Score is','Score is 1. Score is 2.','High score is displayed.','Win the game.',
                     'The other score is 5.',None,'Score is '+('a'*350)):
            self.assertIsNone(extract(text))

    def test_only_planner_text_changes(self):
        policy=self.policy()
        request=('SCREEN: now\nSCORE: any\nACT: move',[object()],'state','SCREEN:',1000,'plan',None,object())
        result=policy.objective_prompt(request,'Score is distance.')
        self.assertEqual(request[0],'SCREEN: now\nSCORE: any\nACT: move')
        self.assertIn('Score is distance.',result[2])
        self.assertNotIn('Score is distance.',result[0])
        self.assertEqual(result[0].count('SCORE:'),1)
        self.assertTrue(result[2].startswith(request[2]))
        self.assertIs(result[1],request[1])
        self.assertEqual(result[3:],request[3:])
        self.assertIs(policy.objective_prompt(request,None),request)
        for system in ('SCORE\nno format','SCORE: one\nSCORE: two'):
            original=(system,*request[1:])
            self.assertIs(policy.objective_prompt(original,'Score is height.'),original)

    def test_numbers_and_ambiguous_counters(self):
        parse=self.policy().reported_number
        for text in ('$900','01:50','3%','3 stars','6 km','Level 5','4/10','High score 26','2.50K',
                     '2,0','1e4','20 + 3','3.4.2','1,23,456','NaN','infinity','-inf','2e200'):
            self.assertEqual(parse('SCORE: '+text),('other',None))
        for text in ('?', '', '    ?  '):
            self.assertEqual(parse('SCORE: '+text),('unknown',None))
        self.assertEqual(parse('SCORE: -1,000.25\nPLAN: keep moving'),('number',-1000.25))
        self.assertEqual(parse('SCORE: 12\nSCORE: 3'),('missing',None))
        self.assertEqual(parse('UNSCORE: 2'),('missing',None))

    def test_clear_on_new_game(self):
        agent=self.policy().ExperimentQwen()
        agent.objective_at=35.
        agent.turn_events.append(dict(kind='decision'))
        agent._new_game()
        self.assertFalse(agent.turn_events)
        self.assertIsNone(agent.objective_at)
