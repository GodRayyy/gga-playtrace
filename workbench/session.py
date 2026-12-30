def ensure_backend():
    if not __debug__ or RERUN or chromium.wait() != 0:
        raise RuntimeError('Interactive evaluation requires the practice environment')
    if not MANAGER.ready():
        if not MANAGER.wait_until(time.time() - NOTEBOOK_START_TIME + 3600):
            show_log_tail()
            raise RuntimeError('Model startup timed out')
    for attempt in range(3):
        if MANAGER.backend is not None and _flash_healthy(1.5) and BACKGROUND_COACH.available():
            return
        time.sleep(1)
    raise RuntimeError('Model unavailable or coach still busy')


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
    for phase in ns['PHASES']:
        if phase.startswith(stage):
            ensure_backend()
            if not ns['run_and_export'](phase)['complete']:
                raise RuntimeError('Incomplete phase ' + phase)
    original = ns['grade']
    ns['grade'] = lambda kind, rows: gated(original, ns['pairs_for'], kind, rows)
    ns['check_grade'](stage)
