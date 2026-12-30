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
        ns=vars(offline._candidate()[0]).copy()
        exec((build.HERE/'src/strategy.py').read_text(),ns)
        return SimpleNamespace(**ns)

    def call(self,params=None,fail=False):
        from unittest.mock import patch
        from types import SimpleNamespace
        env=self.config()
        player=env.ExperimentQwen()
        state=dict(frozen=8,turn_hold=True,turn_ops=None,turn_until=8.,turn_moves=3,ctl=None)
        state.update(params or {})
        for k,v in state.items():
            setattr(player,k,v)
        seen=[]
        def plan(agent,info,elapsed,refused):
            seen.append((agent.frozen,info,elapsed,refused))
            if fail:
                raise ValueError('stop')
            return 'ok'
        with patch.object(env.QwenAgent,'_plan_request',plan,create=True):
            if fail:
                with self.assertRaisesRegex(ValueError,'stop'):
                    player._plan_request({'x':1},8.,'abc')
            else:
                self.assertEqual(player._plan_request({'x':1},8.,'abc'),'ok')
        self.assertEqual({k:getattr(player,k) for k in state},state)
        self.assertEqual(len(seen),1)
        self.assertEqual(seen[0][1:],({'x':1},8.,'abc'))
        return player,seen[0][0]

    def test_warning_source(self):
        player,seen=self.call()
        self.assertEqual(seen,0)
        self.assertEqual(player.turn_events,[dict(kind='decision',source='turn-feedback',streak=8)])

    def test_unfinished_turns_and_short_stalls(self):
        for changes in (dict(frozen=2),dict(turn_ops=[{}]),dict(turn_until=None),
                        dict(turn_until=8.01),dict(turn_moves=0),dict(turn_hold=False)):
            player,seen=self.call(changes)
            self.assertEqual(player.frozen,seen)
            self.assertFalse(player.turn_events)

    def test_controller_has_priority(self):
        from types import SimpleNamespace
        for on in (True,False):
            player,seen=self.call(dict(ctl=SimpleNamespace(on=on)))
            self.assertEqual(seen,8 if on else 0)
            self.assertEqual(bool(player.turn_events),not on)

    def test_restore_on_failure(self):
        player,seen=self.call(fail=True)
        self.assertEqual(seen,0)
        self.assertEqual(player.frozen,8)
        self.assertFalse(player.turn_events)

    def test_clear_record_on_step(self):
        from types import SimpleNamespace
        player,_=self.call()
        obs=SimpleNamespace(mode='act',t=.2,action=offline.Action('click'))
        self.assertEqual(player._step(obs,None),(obs.action,0.))
        self.assertFalse(player.turn_events)

    def test_clear_record_on_reset(self):
        player,_=self.call()
        self.assertTrue(player.turn_events)
        player._new_game()
        self.assertFalse(player.turn_events)
