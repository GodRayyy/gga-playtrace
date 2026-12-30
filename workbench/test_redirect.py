import hashlib
import io
import unittest
from concurrent.futures import Future
from unittest.mock import patch

from PIL import Image, ImageDraw

from . import offline


class Redirect(unittest.TestCase):
    def setUp(self):
        self.ns, _ = offline._candidate()
        self.bot = self.ns.LinkRecallQwen()
        self.bot.memory_shape = (1000, 500)
        self.bot.pending_plan = (Future(),)
        self.ops = [dict(op='click', xy=(120, 0), b='left')]
        self.image = Image.new('RGB', self.bot.memory_shape, 'white')
        self.sent = []

    def evaluate(self, name='click'):
        bot = self.bot
        if name == 'link':
            draw = ImageDraw.Draw(self.image)
            draw.line((482, 104, 518, 104), fill='blue')
            for x in range(484, 517, 4):
                draw.line((x, 94, x, 102), fill='blue')
        buffer = io.BytesIO()
        self.image.save(buffer, format='PNG')
        obs = offline._observation(None, buffer.getvalue(), 'act', t=20.)
        view = hashlib.sha256(obs.image).hexdigest()[:16]
        mem = bot.memory
        target = (500, 100)
        mem.hits[target] = [(2., 'a'), (6., 'b')]
        mem.see(10, view)
        mem.remember('click', dict(x=120, y=0))
        mem.see(11, view if name != 'changed' else 'other')
        mem.see(12, view)
        if name == 'fresh':
            self.ops[0]['xy'] = (240, 0)
        elif name == 'done':
            bot.pending_plan[0].set_result(None)
        elif name == 'held':
            obs.held = {'buttons': ['left']}
        elif name == 'dropped':
            obs.last_action = {'dropped': [dict(code='replace')]}
        elif name == 'repeat':
            obs.info['description'] = 'Click repeatedly to score'
        elif name == 'busy':
            obs.program_left_s = .3
        elif name == 'stale':
            bot.coach_reply_can_act = False
        elif name == 'pending':
            mem.remember('click', dict(x=500, y=100))
        elif name == 'crop':
            bot.box = (0, 0, 400, 500)
            self.ops[0]['xy'] = (300, 0)
        elif name == 'right':
            self.ops[0]['b'] = 'right'
        elif name == 'chain':
            self.ops.append(dict(op='click', xy=(300, 0), b='left'))
        elif name == 'race':
            bot.pending_plan[0].done = iter([False, True]).__next__
        elif name == 'no-plan':
            bot.pending_plan = None
        elif name == 'already':
            bot.recalled.add(view)
        elif name == 'cooldown':
            mem.cooldown = 21
        elif name == 'weak':
            mem.hits[target] = [(2., 'a'), (6., 'a')]

        def act(parent, obs, tools):
            parent.mode, parent.last_elapsed = obs.mode, obs.t
            return parent._send(self.ops, 1000, 500, obs.t, 'key'), .25

        def send(parent, ops, w, h, now, key):
            self.sent.append((parent.mode, ops, key))
            x, y = offline.Compiler(w, h, None, None, parent.box).pix(ops[0]['xy'])
            return offline.Action('click', dict(x=x, y=y, button=ops[0]['b']))

        with patch.object(offline.RecordedAgent, '_step', act), patch.object(offline.RecordedAgent, '_send', send):
            return bot._step(obs, None)

    def test_accepted_once_before_compiling(self):
        action, pad = self.evaluate()
        self.assertEqual(self.sent, [('recall', [dict(op='click', xy=(500, 200), b='left')], 'key')])
        self.assertEqual((action.params['x'], action.params['y'], pad), (500, 100, .25))
        self.assertEqual(self.bot.memory.prior, (500, 100))
        self.assertEqual(self.bot.memory.cooldown, 28.)
        self.assertFalse(self.bot.coach_reply_can_act)
        self.assertEqual(self.bot.turn_events, [dict(kind='recall', x=500, y=100, support=2, original=[120, 0])])
        self.assertIsNone(self.bot._pending_observation)

    def test_veto_preserves_command_and_memory(self):
        for case in ('held', 'busy', 'dropped', 'repeat', 'stale', 'changed', 'weak', 'fresh', 'pending', 'crop',
                     'right', 'chain', 'link', 'done', 'race', 'no-plan', 'already', 'cooldown'):
            with self.subTest(case=case):
                self.setUp()
                self.evaluate(case)
                self.assertEqual(self.sent, [('act', self.ops, 'key')])
                self.assertEqual(self.bot.turn_events, [])
                self.assertFalse(self.bot.memory.tried)
                self.assertEqual(self.bot.memory.cooldown, 21 if case == 'cooldown' else -1.)
