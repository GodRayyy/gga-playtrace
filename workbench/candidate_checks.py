import json
import zipfile
from collections import Counter
from types import SimpleNamespace


def replay(ns, paths):
    traces = steps = slots = 0
    touched = Counter()
    for path in paths:
        with zipfile.ZipFile(path) as archive:
            for name in sorted(n for n in archive.namelist() if n.endswith('/trace.json')):
                traces += 1
                started = None
                count, last = 0, -100.
                for step in json.loads(archive.read(name)):
                    steps += 1
                    t = step['t']
                    if step['mode'] == 'turn':
                        count, started = 0, None
                    if step['mode'] != 'turn-wait' or not step.get('pending'):
                        started = None
                        continue
                    if started is None:
                        started = t
                    if ns.available_slot(t, step['turn_until'], started, last, count):
                        count += 1
                        last = t
                        slots += 1
                        touched[name.split('/')[-3]] += 1
    if paths:
        assert traces == 48 and steps == 16135 and slots > 0
    obs = SimpleNamespace(last_action={}, held={}, program_left_s=0.)
    assert ns.ready_input(obs)
    obs.last_action = dict(dropped=['replace'])
    assert not ns.ready_input(obs)
    obs.last_action = {}
    obs.held = dict(keys=['a'])
    assert not ns.ready_input(obs)
    obs.held = {}
    obs.program_left_s = .5
    assert not ns.ready_input(obs)
    assert not ns.available_slot(2., 2.2, 1., -100., 0)
    assert not ns.available_slot(2., 1., 1.5, -100., 0)
    assert not ns.available_slot(3., 1., 1., 1., 3)
    assert ns.available_slot(3., 1., 1., 1., 1)
    return dict(traces=traces, decisions=steps, potential_slots=slots, by_game=dict(touched), synthetic_cases=8)
