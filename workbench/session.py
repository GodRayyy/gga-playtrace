def _progress_shards(path):
    import re
    if not path:
        return
    try:
        with open(path, 'rb') as stream:
            end = stream.seek(0, 2)
            stream.seek(max(0, end - 131072))
            tail = stream.read(131072)
    except (OSError, TypeError, ValueError):
        return
    matches = re.findall(rb'Loading [^\r\n]{0,96}shards:[^\r\n]{0,128}?\|\s*(\d{1,6})/(\d{1,6})(?=\s)', tail, re.I)
    if matches:
        done, total = map(int, matches[-1])
        if 0 <= done <= total and total:
            return f'{done}/{total}'


def _report_startup(stop, started, clock, history=None):
    while not stop.wait(60):
        seconds = max(0, int(clock() - started))
        shards = _progress_shards(globals().get('LOG'))
        if history is not None:
            history.append((seconds, shards))
        print('GGA_STARTUP', f'wait_s={seconds}', 'shards=' + (shards or 'unknown'), flush=True)


def _shards_advancing(history, now, current):
    if not current:
        return False
    done, total = map(int, current.split('/'))
    if 3 * done < 2 * total:
        return False
    samples = [s for t, s in history if 0 <= now - t <= 600 and s]
    counts = [tuple(map(int, s.split('/'))) for s in samples] + [(done, total)]
    return (counts[0][0] < done and all(n == total for _, n in counts)
            and all(a <= b for a, b in zip(counts, counts[1:])))


def _wait_with_progress(deadline, started, history):
    for extra in range(5):
        if MANAGER.wait_until(deadline):
            return True
        if extra == 4 or getattr(MANAGER, 'relaunches', 0):
            return False
        now = max(0, int(time.monotonic() - started))
        shards = _progress_shards(globals().get('LOG'))
        if not _shards_advancing(history[:], now, shards):
            return False
        history.append((now, shards))
        deadline += 600
        print('GGA_STARTUP', f'limit_s={4200 + extra * 600}', flush=True)


def _slow_start(history, now, current):
    if not current or not 720 <= now < 780:
        return False
    samples = [(t, s) for t, s in history if 0 <= now - t <= 390]
    if len(samples) < 6 or now - samples[0][0] < 340 or any(not s for _, s in samples):
        return False
    samples.append((now, current))
    if any(not 0 <= b - a <= 85 for (a, _), (b, _) in zip(samples, samples[1:])):
        return False
    counts = [tuple(map(int, s.split('/'))) for _, s in samples]
    done, total = counts[-1]
    return (total >= 30 and done * 5 <= total and all(n == total for _, n in counts)
            and all(a <= b for (a, _), (b, _) in zip(counts, counts[1:]))
            and all(done - a <= 1 for (t, _), (a, _) in zip(samples, counts) if now - t <= 100)
            and (done - counts[0][0]) * 10 <= total)


def _await_backend():
    import threading
    elapsed = time.time() - NOTEBOOK_START_TIME
    deadline = elapsed + 3600
    stop = threading.Event()
    started, history = time.monotonic(), []
    monitor = threading.Thread(target=_report_startup, args=(stop, started, time.monotonic, history), daemon=True)
    try:
        monitor.start()
    except RuntimeError:
        return MANAGER.wait_until(deadline)
    try:
        if MANAGER.wait_until(elapsed + 720):
            return True
        now = int(time.monotonic() - started)
        current = _progress_shards(globals().get('LOG'))
        if not getattr(MANAGER, 'relaunches', 0) and _slow_start(history[:], now, current):
            print('GGA_STARTUP slow_read', f'wait_s={now}', 'shards=' + current, flush=True)
            raise RuntimeError('Model startup timed out after sustained slow shard reads')
        return _wait_with_progress(deadline, started, history)
    finally:
        stop.set()
        monitor.join(timeout=1)


def ensure_backend():
    if not __debug__ or RERUN or chromium.wait() != 0:
        raise RuntimeError('Interactive evaluation requires the practice environment')
    if not MANAGER.ready():
        if not _await_backend():
            show_log_tail()
            raise RuntimeError('Model startup timed out')
    for attempt in range(3):
        if MANAGER.backend is not None and _flash_healthy(1.5) and BACKGROUND_COACH.available():
            return
        time.sleep(1)
    raise RuntimeError('Model unavailable or coach still busy')


def _prime_requests():
    from concurrent.futures import ThreadPoolExecutor
    from time import monotonic
    from PIL import Image

    def send(client, system, planning):
        image = Image.new('RGB', (1024, 640), (42, 53, 73) if planning else (34, 47, 60))
        parts = [{'type': 'image_url', 'image_url': {'url': client._data_url(image)}},
                 {'type': 'text', 'text': 'Synthetic test. Reply OK.'}]
        opts = {'enable_thinking': planning}
        if planning:
            opts['preserve_thinking'] = True
        body = dict(model=client.model, temperature=0., top_p=1., top_k=1, max_tokens=32,
                    messages=[dict(role='system', content=system), dict(role='user', content=parts)],
                    skip_special_tokens=True, chat_template_kwargs=opts)
        if not planning:
            body['stop'] = ['\n']
        _, usage = client._post_full(body, 90)
        return int(usage.get('prompt_tokens') or 0)

    start = monotonic()
    with ThreadPoolExecutor(1) as pool:
        plan = pool.submit(send, BACKGROUND_COACH.client, SYSTEM_PLAN, True)
        actor = send(MANAGER.backend, SYSTEM_ACT, False)
        coach = plan.result()
    print('GGA_PREFLIGHT', f'seconds={monotonic() - start:.3f}', f'actor={actor}', f'coach={coach}', flush=True)


def start_session(key, cells):
    ns = globals()
    if '_gga_session' not in ns:
        if 'MANAGER' in ns or '_gga_starting' in ns:
            raise RuntimeError('Restart this kernel before changing the runtime')
        ns['_gga_starting'] = True
        for name, source in cells.items():
            exec(compile(source, name, 'exec'), ns)
        ns['_gga_session'] = key
    if ns['_gga_session'] != key:
        raise RuntimeError('Restart this kernel to load the new runtime')
    ensure_backend()
    if ns.get('_gga_primed') != (key, MANAGER.relaunches):
        _prime_requests()
        ns['_gga_primed'] = key, MANAGER.relaunches
    print('GGA_READY', key)


def gated(grade, pairs_for, kind, rows):
    import statistics
    phases = {}
    for row in rows:
        phases.setdefault(row['phase'], []).append(row)
    stats = grade(kind, rows)
    stats['by_seed_round'] = {phase: statistics.fmean(p['delta'] for p in pairs_for(group))
                              for phase, group in phases.items()}
    if kind in ('blind', 'long'):
        if stats['delta'] < .01:
            stats['problems'].append('gain_below_0.01')
        if min(stats['by_seed_round'].values()) < 0:
            stats['problems'].append('negative_seed_round')
    stats['pass_gate'] = not stats['problems']
    return stats


def _lost_opener(cfg, row, trace, base):
    if cfg.get('phase') != 'screen1' or cfg.get('variant') != base:
        return False
    if row.get('valid') is not False or row.get('reason') != 'missing or unstable reader':
        return False
    if any(row.get(k) != v for k, v in cfg.items()) or row.get('coach_policy') != 'upstream':
        return False
    if row.get('reloads') != 1 or any(row.get(k, True) for k in (
            'relaunches', 'observer_failures', 'refusals', 'coach_errors', 'incidents')):
        return False
    lost = row.get('reader_lost')
    if (not isinstance(lost, dict) or lost.get('count') != 1
            or lost.get('reason') != 'reader returned no state'):
        return False
    elapsed, at = row.get('elapsed'), lost.get('at_s')
    if (type(elapsed) not in (int, float) or not abs(elapsed - cfg['seconds']) <= .050001
            or type(at) not in (int, float) or not 0 < at <= elapsed):
        return False
    drops = [(i, d.get('code')) for i, s in enumerate(trace) for d in s.get('dropped') or ()]
    if len(drops) != 1 or drops[0][1] != 'reload':
        return False
    index = drops[0][0]
    step = trace[index]
    frame, applied = step.get('frame'), step.get('applied')
    fps, cadence, reload_seconds = 20, 4, 5
    if (type(frame) is not int or type(applied) is not int or frame % cadence or applied % cadence
            or not 0 <= frame <= at * fps or step.get('t') != frame / fps
            or not frame + fps * reload_seconds <= applied <= elapsed * fps):
        return False
    if index + 1 < len(trace) and trace[index + 1].get('frame') != applied:
        return False
    lag = applied - round(at * fps) - fps * reload_seconds
    return (-1 <= lag <= cadence + 1
            and all(s.get('ok') is True and not s.get('refused') for s in trace))


def _screen_runner(play, first, base, ready):
    import json
    available = True

    def run(cfg, dest):
        nonlocal available
        initial, available = available and cfg == first, False
        folder = dest.parent.parent
        if (not initial or cfg.get('phase') != 'screen1' or cfg.get('variant') != base
                or not (folder / 'jobs.json').is_file()
                or any(p.name != 'jobs.json' for p in folder.rglob('*') if p.is_file())
                or (folder / 'excluded').exists()):
            return play(cfg, dest)
        row = play(cfg, dest)
        if row.get('valid') is not False or not (dest / 'episode.json').is_file():
            return row
        trace = json.loads((dest / 'trace.json').read_bytes())
        if not _lost_opener(first, row, trace, base):
            return row
        excluded = folder / 'excluded'
        excluded.mkdir()
        dest.rename(excluded / 'initial')
        dest.mkdir()
        print('GGA_RECOVERY screen1 initial', flush=True)
        ready()
        return play(cfg, dest)
    return run


def run_trial(key, build, stage, cells):
    if globals().get('_gga_session') != key:
        raise RuntimeError('Run the first cell in this session')
    ensure_backend()
    ns = dict(globals(), BUILD_ID=build)
    for name, source in cells.items():
        exec(compile(source, name, 'exec'), ns)
    if ns['BUILD_ID'] != build or ns['ARMS'][ns['BASE']] is not OpeningAgent:
        raise RuntimeError('Baseline or build mismatch')
    print('GGA_TRIAL', build, stage, flush=True)
    if stage == 'screen':
        first = next(iter(ns['schedule']('screen1')))
        ns['play_one'] = _screen_runner(ns['play_one'], first, ns['BASE'], ensure_backend)
    for phase in ns['PHASES']:
        if phase.startswith(stage):
            ensure_backend()
            if not ns['run_and_export'](phase)['complete']:
                raise RuntimeError('Incomplete phase ' + phase)
    original = ns['grade']
    ns['grade'] = lambda kind, rows: gated(original, ns['pairs_for'], kind, rows)
    ns['check_grade'](stage)
