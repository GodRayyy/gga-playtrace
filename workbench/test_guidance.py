import sys
import types
import unittest
from unittest.mock import patch
from .src.guidance import destination_cost, guidance_cost, guide


class TestHorizon(unittest.TestCase):
    def test_turn_changes_only_after_existing_input(self):
        current=[(400,100,0,0)]*12
        target=[(550,100)]
        changes=[]
        for x in (325,400,475):
            track=current+[(x,100,0,0)]*12
            changes.append(guidance_cost(track,target,380,400,.001,12))
        self.assertGreater(changes[0],changes[1])
        self.assertLess(changes[2],changes[1])
        self.assertAlmostEqual(changes[1],0.)

    def test_recompute_nearest_pickup(self):
        path=[(10,80),(80,80)]
        supplies=[(10,80),(90,80)]
        self.assertAlmostEqual(guidance_cost(path,supplies,0,0,1,1),.02)
        self.assertEqual(guidance_cost(path,supplies,0,0,1,2),0.)
        self.assertEqual(guidance_cost(path,supplies,0,0,1,0),0.)

    def test_threat_cost_survives_replacement(self):
        class Solver:
            def _cost(self,path,threats):
                return sum(threats)
        model=types.SimpleNamespace(Solver=Solver,TURN=.2,DT=1/60,H=900,HOME_W=.001)
        module=types.SimpleNamespace(asteroid_capitalist=model)
        for pickups in ([],[(120,120)],[(670,620),(66,28)]):
            with patch.dict(sys.modules,{'solvers':module}):
                original=Solver()
                new=guide(original)
                foreign=object()
                self.assertIs(guide(foreign),foreign)
            path=[(33,40)]*12+[(43,100)]*12
            new.home_x=190
            new.powerups=pickups
            label=lambda i:destination_cost(path[i],pickups,190,450,.001)
            self.assertAlmostEqual(new._cost(path,[10,5])+label(11),15+label(23))
            self.assertEqual(original._cost(path,[10,5]),15)
