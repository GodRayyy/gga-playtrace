import io
import json
import zipfile
from collections import Counter, deque
from types import SimpleNamespace

from PIL import Image


def replay(ns, paths):
    observations = calls = paired = traces = 0
    affected = Counter()
    for path in paths:
        with zipfile.ZipFile(path) as archive:
            for name in sorted(n for n in archive.namelist() if n.endswith('/trace.json')):
                frames = deque(maxlen=48)
                traces += 1
                for step in json.loads(archive.read(name)):
                    observations += 1
                    if step['mode'] == 'open':
                        continue
                    frames.append((step['t'], step['screen']))
                    if step['mode'] != 'act':
                        continue
                    calls += 1
                    prior = ns.past_frame(frames)
                    if prior:
                        age, screen = prior
                        assert .19 <= age <= 1.21 and screen != step['screen']
                        affected[name.split('/')[-3]] += 1
                        paired += 1
    if paths:
        assert traces == 48 and observations == 16135 and paired > 0
    data = io.BytesIO()
    Image.new('RGB', (850, 520), 'blue').save(data, format='JPEG')
    current = Image.new('RGB', (800, 480), 'red')
    player = SimpleNamespace(frames=[(1., data.getvalue()), (1.6, b'new')], fbox=(50, 20, 800, 480), turn_events=[])
    manager = SimpleNamespace(generate=lambda system, images, text, *a: images, ready=lambda: True)
    actor = ns.TemporalActor(manager, player)
    assert actor.ready()
    first, last = actor.generate('system', [current], 'text', '', 56, 'line')
    assert first.width == 448 and last is current and player.turn_events[0]['age_ms'] == 600
    assert actor.generate('system', [current], 'text', '', 56, 'plan') == [current]
    assert ns.past_frame([(0., 'a'), (.6, 'a')]) is None
    assert ns.past_frame([(0., 'a'), (1.4, 'b')]) is None
    return dict(traces=traces, decisions=observations, recorded_actor_steps=calls,
                unfiltered_windows=paired, unfiltered_by_game=dict(affected), synthetic_cases=4)
