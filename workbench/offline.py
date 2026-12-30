import hashlib
import io
import json
import re
import zipfile
from collections import Counter
from concurrent.futures import Future
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
CONFIG = HERE.parent / '.playtrace.json'
SOURCES = ('recall', 'agent', 'policy', 'navigation', 'link_guard')
FIXTURES = tuple(
    Path(folder) / 'gpu' / (name + '.zip')
    for folder, names in (
        ('gga-v63-20261219', ('initial', 'confirm', 'transfer')),
        ('gga-v64-20261221', ('screen1', 'screen2')),
        ('gga-v65-20261221', ('guard1', 'guard2')),
        ('gga-v66-20261221', ('recall1', 'recall1-invalid-1')),
    )
    for name in names
) + (Path('gga-v66-20261221/local-before-link.jpg'),)
FIXTURE_SHA = '5dca39e9511d319556cd2a9dff9c5cf6944d30a607f8f2e7d5187357ee77df69'
REFERENCE_SHA = '23c9616d269674dd5411841891b58fbe83ed47be576007f0318c214ba138cc02'


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _fixtures():
    config = json.loads(CONFIG.read_bytes()) if CONFIG.exists() else {}
    _require(isinstance(config, dict), 'expected an object in .playtrace.json')
    if 'fixtures' not in config:
        return None
    folder = config['fixtures']
    _require(isinstance(folder, str) and folder.strip(), 'fixtures must be a directory path')
    root = (HERE.parent / folder).resolve()
    return tuple(root / path for path in FIXTURES)


@dataclass
class Action:
    tool: str
    params: dict = field(default_factory=dict)


class Compiler:
    def __init__(self, w, h, table, pointer, box):
        self.box = box or (0, 0, w, h)

    def pix(self, xy):
        x, y, right, bottom = self.box
        return round(x + xy[0] * (right - x - 1) / 999), round(y + xy[1] * (bottom - y - 1) / 999)


class RecordedAgent:
    def __init__(self):
        self._new_game()

    def _new_game(self):
        self.table = SimpleNamespace(has=lambda tool: tool == 'click')
        self.box = self.pointer = self.pending_plan = self.prev_small = None
        self.turn_until = self.lat_est = 0.
        self.coach_reply_can_act = True
        self.next_entry = {}

    def _step(self, obs, tools):
        self.last_elapsed, self.mode = obs.t, obs.mode
        return obs.action, 0.

    def _send(self, ops, w, h, now, key):
        _require(len(ops) == 1 and ops[0]['op'] == 'click' and ops[0]['b'] == 'left', 'invalid recall')
        x, y = Compiler(w, h, self.table, self.pointer, self.box).pix(ops[0]['xy'])
        return Action('click', dict(x=x, y=y))


def _candidate():
    ns = dict(QwenAgent=RecordedAgent, Action=Action, Compiler=Compiler, Dispatch=SimpleNamespace,
              OpeningStart=SimpleNamespace, TURN_SETTLE_S=.8, _screen_key=lambda x: x,
              io=io, hashlib=hashlib, re=re, np=np, Image=Image)
    hashes = {}
    for name in SOURCES:
        path = HERE / 'src' / (name + '.py')
        code = path.read_bytes()
        hashes[name] = hashlib.sha256(code).hexdigest()
        exec(compile(code, str(path), 'exec'), ns)
    return SimpleNamespace(**ns), hashes


def _observation(action, image=b'', mode='turn', controls='Click with the mouse.', t=0.):
    w, h = Image.open(io.BytesIO(image)).size if image else (1280, 720)
    return SimpleNamespace(action=action, t=t, image=image, mode=mode, last_action={}, held={},
                           program_left_s=0., info=dict(width=w, height=h, controls=controls))


def _navigation(bot, step, label):
    original = Action(step['tool'], step['params'])
    obs = _observation(deepcopy(original), mode=step['mode'], t=step['t'])
    actual, _ = bot._step(obs, None)
    steps = original.params.get('steps', [])
    if not any('Tab' in s.get('keys', ()) for s in steps):
        return False, actual != original
    expected = deepcopy(original)
    removed = 0
    for s in expected.params['steps']:
        keys = s.get('keys', [])
        if 'Tab' in keys or removed:
            s['keys'] = [k for k in keys if k not in ('Tab', 'Enter', 'Space')]
            removed += len(keys) - len(s['keys'])
    _require(actual == expected, f'navigation keys or gesture timing: {label}')
    obs.action = deepcopy(original)
    obs.info['controls'] += ' Press Tab to inspect.'
    _require(bot._step(obs, None)[0] == original, f'declared Tab blocked: {label}')
    return True, False


def _link(ns, image, step, blocked):
    bot = ns.LinkRecallAgent().fallback.gemma
    original = Action(step['tool'], step['params'])
    obs = _observation(deepcopy(original), image, step['mode'], t=step['t'])
    expected = Action('skip') if blocked else original
    _require(bot._step(obs, None)[0] == expected, f'link decision at {step["t"]}: expected {expected}')
    if blocked:
        _require(bot.memory.prior is None, 'blocked link remembered')
        obs.mode = 'act'
        _require(bot._step(obs, None)[0] == original, 'act click blocked')
        right = Action('click', dict(original.params, button='right'))
        obs.mode, obs.action = 'turn', deepcopy(right)
        _require(bot._step(obs, None)[0] == right, 'right click blocked')


def _shadow(ns, trace):
    memory, claimed = ns.Recall(), set()
    for step in trace:
        if step['mode'] != 'open':
            now, view = step['t'], step['screen']
            memory.see(now, view)
            if view not in claimed and step.get('pending') and not step.get('events'):
                if step['mode'] == 'act' and step['tool'] == 'click' and step['params'].get('button', 'left') == 'left':
                    point = step['params']['x'], step['params']['y']
                    choice = memory.alternative(now, point)
                    if choice:
                        memory.commit(now, choice)
                        claimed.add(view)
                        yield now, choice
                if (step['mode'] == 'turn-wait' and step['tool'] == 'skip' and step.get('turn_until') is not None
                        and now >= step['turn_until'] and memory.choose(now)):
                    claimed.add(view)
            memory.remember(step['tool'], step['params'])
        if not step['ok'] or step.get('dropped') or step.get('notice'):
            memory, claimed = ns.Recall(), set()


def _replay(ns, paths):
    proposals = []
    alternatives = Counter()
    affected = traces = decisions = actions = nav = clicks = other_edits = 0
    games = Counter()
    for path in paths:
        with zipfile.ZipFile(path) as archive:
            members = archive.namelist()
            for name in sorted(n for n in members if n.endswith('/trace.json')):
                folder = name.removesuffix('trace.json')
                meta = json.loads(archive.read(folder + 'episode.json'))
                _require(meta['valid'] and meta['seconds'] == 90, f'invalid fixture {name}')
                images = {}
                for member in members:
                    if member.startswith(folder) and member.endswith('.jpg'):
                        data = archive.read(member)
                        images[hashlib.sha256(data).hexdigest()[:16]] = data
                game = meta['game']
                games[game] += 1
                memory = ns.Recall()
                bot = ns.SafeRecallQwen()
                traces += 1
                previous = len(proposals)
                trace = json.loads(archive.read(name))
                alternatives.update(game for _ in _shadow(ns, trace))
                for s in trace:
                    decisions += 1
                    now = s['t']
                    memory.see(now, s['screen'])
                    if s['mode'] == 'turn-wait' and s['tool'] == 'skip' and s.get('pending') and not s.get('events'):
                        choice = memory.choose(now)
                        if choice:
                            proposals.append((game, meta['variant'], meta['seed'], now,
                                              choice['x'], choice['y'], choice['support']))
                    memory.remember(s['tool'], s['params'])
                    if s['tool'] != 'skip':
                        actions += 1
                        guarded, changed = _navigation(bot, s, f'{path.stem}/{name} at {now}')
                        nav += guarded
                        other_edits += changed
                    if s['tool'] == 'click' and s['mode'] == 'turn' and s['screen'] in images:
                        _link(ns, images[s['screen']], s, False)
                        clicks += 1
                affected += len(proposals) > previous
    _require((traces, decisions, actions, nav, clicks) == (48, 16135, 4200, 5, 5), 'incomplete replay')
    _require(proposals, 'no recall proposals in 48 traces')
    digest = hashlib.sha256(json.dumps(sorted(proposals)).encode()).hexdigest()
    return dict(traces=traces, games=dict(games), decisions=decisions, actions=actions,
                navigation_sequences=nav, other_edits=other_edits, matched_clicks=clicks, proposals=len(proposals),
                affected_traces=affected, proposals_by_game=dict(Counter(p[0] for p in proposals)),
                proposal_sha256=digest, potential_redirects_by_game=dict(alternatives),
                changed_from_v662=bool(other_edits or alternatives) or digest != REFERENCE_SHA)


def _before_reload(path, variant):
    with zipfile.ZipFile(path) as archive:
        trace = json.loads(archive.read(f'rogue_reversal/{variant}/trace.json'))
    for previous, step in zip(trace, trace[1:]):
        if any(d['code'] == 'reload' for d in step['dropped']):
            return previous
    raise ValueError(f'no reload in {path}')


def _scenarios(ns, image):
    cases = ('click', 'held', 'busy', 'dropped', 'empty', 'stale', 'early', 'repeat', 'done', 'absent')
    for case in cases:
        bot = ns.LinkRecallAgent().fallback.gemma
        obs = _observation(Action('skip'), image, 'turn-wait', t=20.)
        w, h = obs.info['width'], obs.info['height']
        bot.memory_shape = (w, h)
        bot.pending_plan = (Future(),) if case != 'absent' else None
        bot.coach_reply_can_act = case != 'stale'
        view = hashlib.sha256(image).hexdigest()[:16]
        x, y = Compiler(w, h, None, None, None).pix((541, 355))
        for i in range(61):
            bot.memory.see(i / 5, str(i // 10) if i < 60 else view)
            if i % 10 == 8 and case != 'empty':
                bot.memory.remember('click', dict(x=x, y=y))
        if case == 'early':
            bot.turn_until = obs.t + 1
        if case == 'repeat':
            bot.recalled.add(view)
        if case == 'busy':
            obs.program_left_s = .4
        if case == 'held':
            obs.held = {'keys': ['a']}
        if case == 'dropped':
            obs.last_action = {'dropped': [{'code': 'replace'}]}
        if case == 'done':
            bot.pending_plan[0].set_result(None)
        action, _ = bot._step(obs, None)
        expected = Action('click', dict(x=x, y=y)) if case == 'click' else Action('skip')
        _require(action == expected, f'recall scenario {case}: {action}')
        if case == 'click':
            _require(not bot.coach_reply_can_act and view in bot.recalled, 'stale response still active')
        bot._new_game()
        _require(not bot.recalled and not bot.memory.hits, 'memory leaked across games')
    return len(cases)


def _synthetic(ns):
    steps = [dict(keys=keys, buttons=[], duration_ms=duration) for keys, duration in (
        (['Enter'], 60), (['Tab', 'ArrowRight'], 70), ([], 40), (['Enter', 'Space'], 90))]
    sequence = dict(tool='sequence', params=dict(steps=steps), mode='turn', t=1.)
    bot = ns.SafeRecallQwen()
    guarded, _ = _navigation(bot, sequence, 'synthetic')
    _require(guarded, 'missing Tab example')
    obs = _observation(Action('press_key', dict(key='Tab')))
    _require(bot._step(obs, None)[0] == Action('skip'), 'unlisted Tab passed through')
    frame = np.full((80, 128, 3), 255, dtype=np.uint8)
    frame[22:31, 38:74:4] = (0, 0, 225)
    click = dict(tool='click', params=dict(x=54, y=26), mode='turn', t=1.)
    for underlined in (False, True):
        if underlined:
            frame[32, 36:75] = (0, 0, 225)
        stream = io.BytesIO()
        Image.fromarray(frame).save(stream, format='PNG')
        image = stream.getvalue()
        _link(ns, image, click, underlined)
    return dict(recall=_scenarios(ns, image), navigation=2, link=2)


def run():
    paths = _fixtures()
    ns, hashes = _candidate()
    if paths is None:
        coverage = _synthetic(ns)
        return dict(mode='synthetic', model_inference=False, source_sha256=hashes, fixture_sha256=None,
                    replay=dict(traces=0), reload_cases=0, synthetic_cases=sum(coverage.values()), coverage=coverage)
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
    _require(digest.hexdigest() == FIXTURE_SHA, 'offline fixtures changed')
    replay = _replay(ns, paths[:-3])
    link, nav, jpg = paths[-3:]
    image = jpg.read_bytes()
    guarded, _ = _navigation(ns.SafeRecallQwen(), _before_reload(nav, 'v66'), 'reload')
    _require(guarded, 'missing Tab example')
    _link(ns, image, _before_reload(link, 'v661'), True)
    return dict(mode='offline-replay-v1', model_inference=False, source_sha256=hashes,
                fixture_sha256=FIXTURE_SHA, replay=replay, reload_cases=2, synthetic_cases=_scenarios(ns, image))


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
