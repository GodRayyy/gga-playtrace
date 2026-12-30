import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from .session import _lost_opener


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _read(path):
    return json.loads(path.read_bytes())


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _episode(folder, cfg, row, design):
    _require(all(row[k] == v for k, v in cfg.items()), 'job mismatch')
    _require(_read(folder / 'episode.json') == row, 'episode mismatch')
    _require(row['valid'] is True and row['coach_policy'] == 'upstream', 'invalid episode or coach policy')
    for key in ('reason', 'incidents', 'reader_lost', 'observer_failures', 'refusals', 'coach_errors'):
        _require(not row[key], key)
    _trajectory(folder, cfg, row, design)


def _trajectory(folder, cfg, row, design):
    for key in ('reloads', 'relaunches', 'coach_calls'):
        _require(type(row[key]) is int and row[key] >= 0, key)
    seconds, elapsed, raw = cfg['seconds'], row['elapsed'], row['raw']
    _require(_number(elapsed) and abs(elapsed - seconds) <= 0.050001, 'duration mismatch')
    _require(_number(raw) and row['checkpoints'][str(seconds)] == raw, 'final score mismatch')
    trace = _read(folder / 'trace.json')
    late = row['late']
    _require(isinstance(trace, list) and trace and len(trace) + int(late is not None) == row['calls'],
             'decision count')
    first = hashlib.sha256((folder / 'first.jpg').read_bytes()).hexdigest()[:16]
    _require(first == row['first_hash'] == trace[0]['screen'], 'opening image mismatch')
    _require((folder / 'last.jpg').stat().st_size > 0, 'missing final image')
    if late is not None:
        _require(trace[-1]['t'] < late['t'] <= elapsed and 0 <= late['seconds'] < 90, 'late decision')
    waits, delays, changes, events = 0, [], [], Counter()
    best = None
    marks = {str(seconds): raw}
    for i, step in enumerate(trace):
        t = step['t']
        end = trace[i + 1]['t'] if i + 1 < len(trace) else elapsed
        _require(0 <= t < end and t < seconds and 0 <= step['seconds'] < 90, f'step {i} timing')
        frame, applied = step['frame'], step['applied']
        _require(type(frame) is int and frame >= 0 and (not i or trace[i - 1]['frame'] < frame)
                 and (applied is None or type(applied) is int and frame <= applied), f'step {i} frame')
        _require(step['ok'] is True and not step['refused'] and isinstance(step['tool'], str)
                 and step['tool'] and isinstance(step['params'], dict), f'step {i} action')
        if step['tool'] != 'skip':
            delays.append(step['seconds'])
        if step['mode'] == 'turn-wait':
            waits += end - t
        value = step['best']
        if value is not None:
            _require(_number(value) and (best is None or value >= best) and value <= raw, f'step {i} score')
            best = value
        for mark in (30, 45, 90, 120, 300):
            if mark < seconds and t >= mark:
                marks.setdefault(str(mark), value)
        for event in step['events']:
            kind = event['kind']
            events[kind] += 1
            if kind in design.ACTIONS or kind == 'ask':
                changes.append(dict(t=t, **event))
    _require(row['checkpoints'] == marks, 'checkpoint mismatch')
    _require(row['events'] == dict(events) and row['changes'] == changes, 'event mismatch')
    _require(row['wait_s'] == round(waits, 3), 'wait time mismatch')
    _require(delays and row['actions'] == len(delays), 'action count')
    delays.sort()
    _require(row['max_s'] == max(s['seconds'] for s in trace)
             and row['p95_s'] == delays[math.ceil(.95 * len(delays)) - 1],
             'decision latency mismatch')


def _excluded(folder, first, design):
    if not folder.exists():
        return
    dest = folder / 'initial'
    _require(list(folder.iterdir()) == [dest], 'unexpected excluded episode')
    row = _read(dest / 'episode.json')
    trace = _read(dest / 'trace.json')
    _require(_lost_opener(first, row, trace, design.BASE), 'invalid screen recovery')
    _trajectory(dest, first, row, design)


def validate(folder, phase, build, design):
    folder = Path(folder)
    context = phase
    try:
        summary = _read(folder / 'summary.json')
        _require(summary['phase'] == phase and summary['build'] == build and
                 summary['metric'] == design.METRIC, 'phase, build or metric mismatch')
        jobs = list(design.schedule(phase))
        _require(jobs and _read(folder / 'jobs.json') == jobs, 'schedule mismatch')
        _excluded(folder / 'excluded', jobs[0], design)
        rows = _read(folder / 'rows.json')
        _require(summary['complete'] is True and summary['expected'] == summary['done'] ==
                 len(rows) == len(jobs), 'incomplete phase')
        groups = {}
        for cfg, row in zip(jobs, rows):
            game, variant = cfg['game'], cfg['variant']
            context = f'{phase}/{game}/{variant}'
            group = groups.setdefault((game, cfg['seed'], cfg['seconds'], cfg['salt']), set())
            _require(cfg['phase'] == phase and variant not in group, 'duplicate or misplaced episode')
            group.add(variant)
            _episode(folder / game / variant, cfg, row, design)
        context = phase
        _require(all(group == {design.BASE, design.TEST} for group in groups.values()), 'unpaired jobs')
        pairs = design.pairs_for(rows)
        _require(len(pairs) == len(groups) and 2 * len(pairs) == len(rows), 'incomplete pairs')
        _require(summary['active'] == sum(p['active'] for p in pairs), 'active pair count')
        outcomes = Counter(p['win'] for p in pairs)
        for key, result in (('wins', 1), ('ties', 0), ('losses', -1)):
            _require(summary[key] == outcomes[result], f'{key} mismatch')
        return rows
    except (AssertionError, KeyError, TypeError, ValueError, IndexError, OSError, OverflowError) as exc:
        raise ValueError(f'{context}: {exc or "invalid data"}') from exc
