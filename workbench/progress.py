import json
import re
import signal
import threading


class EndOfSample(BaseException):
    pass


def _alarm(*args):
    raise EndOfSample()


def _progress(events, build, stage, tasks):
    seen = 0
    trial = False
    failed_opener = False
    result = {'expected': len(tasks), 'observed_results': 0, 'last_marker': None}
    try:
        for event in events:
            if not isinstance(event, dict) or not isinstance(event.get('data'), str):
                continue
            for line in event['data'].splitlines():
                if line.startswith('SGLang pid ') and not trial:
                    result['last_marker'] = 'server_launched'
                if not trial:
                    limit = re.fullmatch(r'GGA_STARTUP limit_s=(4200|4800|5400|6000)', line)
                    if limit:
                        result['limit_s'] = int(limit[1])
                    start = re.fullmatch(r'GGA_STARTUP (?:slow_read )?wait_s=(\d{1,6}) shards=(unknown|\d{1,6}/\d{1,6})', line)
                    if start:
                        result.update(last_marker='loading', wait_s=int(start[1]))
                        result.pop('shards', None)
                        if start[2] != 'unknown':
                            done, total = map(int, start[2].split('/'))
                            if done <= total and total:
                                result['shards'] = start[2]
                                if line.startswith('GGA_STARTUP slow_read '):
                                    result['slow_read'] = True
                    shard = re.search(r'Loading [^|]{0,128}shards:[^|]{0,128}\|\s*(\d{1,6})/(\d{1,6})\s', line)
                    if shard and 0 <= int(shard[1]) <= int(shard[2]) and int(shard[2]):
                        result.update(last_marker='loading', shards=f'{shard[1]}/{shard[2]}')
                    ready = re.fullmatch(r'Flash-Next ready at notebook (\d{1,6})s', line)
                    if ready:
                        result.update(last_marker='ready', ready_s=int(ready[1]))
                if line.startswith('GGA_TRIAL '):
                    if line != f'GGA_TRIAL {build} {stage}' or trial:
                        return {'last_marker': 'unexpected_trial'}
                    result['last_marker'] = 'trial'
                    trial = True
                if trial and line == 'GGA_RECOVERY screen1 initial':
                    if stage != 'screen' or not failed_opener or seen != 1 or result.get('recovered'):
                        return {'last_marker': 'incomplete_log'}
                    seen = 0
                    failed_opener = False
                    result.update(last_marker='opening_recovery', observed_results=0, recovered=True)
                if trial and line.startswith(('GGA_STEP ', 'GGA_RESULT ')):
                    fields = line.split(maxsplit=4)
                    if (len(fields) < 4 or seen >= len(tasks) or
                            fields[1:3] != [tasks[seen]['game'], tasks[seen]['variant']]):
                        result['last_marker'] = 'incomplete_log'
                        return result
                    if fields[0] == 'GGA_RESULT':
                        failed_opener = seen == 0 and len(fields) == 5 and fields[4].startswith('False ')
                        seen += 1
                        result.update(last_marker='result', observed_results=seen)
                        result.pop('game_time_s', None)
                    elif re.fullmatch(r'\d{1,4}(?:\.\d{1,4})?', fields[3]):
                        result.update(last_marker='step', game_time_s=float(fields[3]))
                if 'RuntimeError: Model startup timed out' in line and not trial:
                    result['last_marker'] = 'startup_timeout'
    except EndOfSample:
        pass
    except Exception:
        result['log_unavailable'] = True
    if result['last_marker'] is None:
        return {'log_unavailable': True}
    return result


def sample(api, ref, state, build, stage, tasks, seconds=6.0):
    if state in ('QUEUED', 'NEW_SCRIPT', 'CANCEL_REQUESTED'):
        return {'last_marker': None}
    if (not hasattr(signal, 'setitimer') or threading.current_thread() is not threading.main_thread()
            or signal.getitimer(signal.ITIMER_REAL) != (0., 0.) or seconds <= 0):
        return {'log_unavailable': True}
    prior = signal.signal(signal.SIGALRM, _alarm)
    events = None
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        if state == 'RUNNING':
            events = api.kernels_logs_stream(ref)
        else:
            events = json.loads(api.kernels_logs(ref))
            if not isinstance(events, list):
                return {'log_unavailable': True}
        return _progress(events, build, stage, tasks)
    except (EndOfSample, Exception):
        return {'log_unavailable': True}
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, prior)
        if hasattr(events, 'close'):
            try:
                events.close()
            except Exception:
                pass
