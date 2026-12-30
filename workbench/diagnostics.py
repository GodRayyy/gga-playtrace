import io
import json
import zipfile
from collections import Counter, defaultdict
from statistics import fmean

from .build import require, sha


FPS = 20
WINDOWS = ('half', 'before_last_5s', 'before_first_trigger')


def _sample(trace, cutoff):
    for i in reversed(range(len(trace))):
        step = trace[i]
        if step['frame'] >= cutoff or step['best'] is None:
            continue
        frame = step['applied']
        if frame is None and i + 1 < len(trace):
            frame = trace[i + 1]['frame']
        if frame is not None and frame <= cutoff:
            return step['best'], (cutoff - frame) / FPS
    return None


def _command_prefix(base, test, cutoff):
    def commands(trace):
        for step in trace:
            if step['frame'] >= cutoff:
                break
            if step['tool'] != 'skip':
                yield step['tool'], step['params']
    count = 0
    for count, (left, right) in enumerate(zip(commands(base), commands(test)), 1):
        if left != right:
            return count, True
    return count, False


def _pair(archive, panel, pair):
    game = pair['game']
    base, test = [json.loads(archive.read(f'{game}/{arm}/trace.json')) for arm in (panel.BASE, panel.TEST)]
    for trace in (base, test):
        require(all(abs(s['frame'] - FPS * s['t']) < 1e-5 for s in trace), 'Unexpected frame clock')
    events = [(s['frame'], e['kind']) for s in test for e in s['events'] if e['kind'] in panel.ACTIONS]
    require(len(events) == pair['events'], 'Inconsistent trigger count')
    total = pair['seconds'] * FPS
    cutoffs = (total / 2, total - 5 * FPS, events[0][0] if events else None)
    row = dict(game=game, final=pair['delta'], matched=pair['identical'], triggers=Counter(k for _, k in events))
    row['prefix'] = _command_prefix(base, test, events[0][0] if events else total)
    for key, frame in zip(WINDOWS, cutoffs):
        if frame is None:
            continue
        a, b = _sample(base, frame), _sample(test, frame)
        if a is not None and b is not None:
            row[key] = panel.compare(game, a[0], b[0])['delta']
            row[key + '_lag_s'] = max(a[1], b[1])
    if 'before_last_5s' in row:
        row['change'] = row['final'] - row['before_last_5s']
    return row


def _mean(rows, key):
    games = defaultdict(list)
    for row in rows:
        if key in row:
            games[row['game']].append(row[key])
    return fmean(fmean(values) for values in games.values()) if games else None


def _summary(rows):
    result = dict(pairs=len(rows), games=len({r['game'] for r in rows}),
                  final_delta=_mean(rows, 'final'), last_5s_change=_mean(rows, 'change'))
    result['pre_intervention_commands'] = dict(
        comparable_pairs=sum(r['prefix'][0] > 0 for r in rows),
        different_first=sum(r['prefix'] == (1, True) for r in rows),
        different_within_first_three=sum(different and n <= 3 for n, different in (r['prefix'] for r in rows)))
    for key in WINDOWS:
        valid = [r for r in rows if key in r]
        result[key + '_pairs'] = len(valid)
        result[key + '_delta'] = _mean(valid, key)
        result[key + '_max_lag_s'] = max((r[key + '_lag_s'] for r in valid), default=None)
    return result


def analyze(root, panel, report, stage):
    require(report['build'] == root.name and stage in panel.GRADES and stage in report['decisions'],
            'Review the complete stage before running diagnostics')
    games, seconds, rounds = panel.GRADES[stage]
    rows, pairs = [], []
    for phase in panel.PHASES:
        if not phase.startswith(stage):
            continue
        blob = (root / (phase + '.zip')).read_bytes()
        require(sha(blob) == report['archives'].get(phase), 'Archive changed after review')
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            group = panel.pairs_for(json.loads(archive.read('rows.json')))
            pairs.extend(group)
            rows.extend(_pair(archive, panel, p) for p in group)
    require(len(rows) == len(games) * rounds and pairs == report['pairs'][stage],
            'Diagnostic pairs differ from the reviewed stage')
    triggers = {}
    for kind in sorted(panel.ACTIONS):
        subset = [r for r in rows if r['triggers'][kind]]
        triggers[kind] = dict(_summary(subset), events=sum(r['triggers'][kind] for r in subset))
    return dict(build=root.name, stage=stage, seconds=seconds, causal=False,
                clock='applied_or_next_observation_frame', fps=FPS, aggregation='mean_per_game',
                trigger_groups_overlap=True, overall=_summary(rows),
                by_game={game: _summary([r for r in rows if r['game'] == game]) for game in games},
                by_trigger=triggers, untriggered=_summary([r for r in rows if not r['triggers']]),
                by_opening={k: _summary([r for r in rows if r['matched'] == same])
                            for k, same in (('matched', True), ('mismatched', False))})
