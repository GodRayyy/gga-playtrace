import csv,zipfile,contextlib,io,os,time,base64,shutil
from pathlib import Path
from collections import Counter
from gga.game import Game
from gga.protocol import EpisodeEnded,validate

class PracticeGame(Game):
    def _normalized(self,value):
        if not self.spec.scoring:
            return None
        return super()._normalized(value)

ARMS={BASE:OpeningAgent,TEST:LinkRecallAgent}

def save_json(path,obj):
    part=path.with_suffix('.part')
    part.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':'),default=str))
    part.replace(path)

def fingerprint(img):
    return hashlib.sha256(img).hexdigest()[:16]

def play_one(cfg,dest):
    seconds=cfg['seconds']
    os.environ['GGA_SEED']=str(cfg['seed'])
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    assert MANAGER.ready() and BACKGROUND_COACH.available()
    stats=dict(COACH_STATS)
    setup=time.monotonic()
    game=PracticeGame(cfg['game'],video_dir=None)
    assert not game.spec.published and game.reader is not None
    bot=ARMS[cfg['variant']]()
    thinker=bot.fallback.gemma
    trace=[]
    first_img=last_img=None
    log=[]
    incidents=[]
    counts=Counter()
    shots={}
    first_model=None
    late=None
    calls=0
    error=''
    marks={}
    report_at=0
    first_hash=''
    next_shot=None
    try:
        game.initialize({'minutes':seconds/60})
        specs=game.tools()
        while not game.is_terminal():
            obs=game.get_observation()
            if obs.info['remaining_s']<=0:
                break
            assert not {'game_id','title','genre'}&obs.info.keys()
            last_img=obs.image
            if first_img is None:
                first_img=last_img
                first_hash=fingerprint(first_img)
            t=obs.elapsed_s
            out=io.StringIO()
            start=time.monotonic()
            with contextlib.redirect_stdout(out):
                action=bot.step(obs,specs)
            took=time.monotonic()-start
            calls+=1
            assert bot.solver is bot.fallback
            for msg in out.getvalue().splitlines():
                if any(tok in msg.lower() for tok in ('agent error:','solver step failed:','actor error:','coach error:','failed to load','tracker error:')):
                    incidents.append(msg[:280])
            if took>=90 or incidents:
                raise RuntimeError(incidents[-1] if incidents else 'decision timeout')
            validate(action.tool,action.params,obs.info['width'],obs.info['height'])
            reply=game.handle_tool(action.tool,action.params)
            if not reply.get('ok') and reply.get('error')=='episode is stopped' and game.is_terminal() and game.elapsed_s>=seconds-.05:
                late=dict(t=t,seconds=round(took,5),mode=thinker.mode,tool=action.tool)
                break
            fresh=thinker.last_elapsed==t
            mode=thinker.mode if fresh and thinker.mode else 'open'
            if fresh and first_model is None:
                first_model=t
            events=getattr(thinker,'turn_events',[]) if fresh else []
            if next_shot and t>=next_shot[0]+4:
                shots[next_shot[1]+'-after']=last_img
                next_shot=None
            for ev in events:
                kind=ev['kind']
                counts[kind]+=1
                if kind in ACTIONS or kind=='ask':
                    log.append(dict(t=t,**ev))
                    if kind!='early' and counts[kind]<=3:
                        key=kind+'-'+str(counts[kind])
                        shots[key]=last_img
                        next_shot=(t,key)
            entry=dict(t=t,frame=obs.frame,seconds=round(took,5),mode=mode,tool=action.tool,params=action.params,
                       ok=bool(reply.get('ok')),applied=reply.get('frame'),dropped=reply.get('dropped',[]),
                       refused=reply.get('error'),screen=fingerprint(last_img),best=game.best_value,
                       turn_until=thinker.turn_until,pending=thinker.pending_plan is not None,events=events)
            trace.append(entry)
            for mark in (30,45,90,120,300):
                if mark<seconds and mark not in marks and t>=mark:
                    marks[mark]=game.best_value
            if t>=report_at:
                print('V662_STEP',cfg['game'],cfg['variant'],round(t,1),game.best_value,dict(counts),flush=True)
                report_at+=60
    except EpisodeEnded:
        pass
    except Exception as exc:
        error=f'{type(exc).__name__} {exc}'[:300]
    finally:
        try:
            game.stop()
        except Exception as exc:
            error=error or str(exc)[:240]
        job=BACKGROUND_COACH.current
        if job is not None:
            try:
                job.result(timeout=90)
            except Exception as exc:
                error=error or f'coach {type(exc).__name__}'
        if first_img:
            shots['first']=first_img
        if last_img:
            shots['last']=last_img
        for key,img in shots.items():
            (dest/(key+'.jpg')).write_bytes(img)
        save_json(dest/'trace.json',trace)
    actual=game.elapsed_s
    raw=game.best_value
    marks[seconds]=raw
    delays=sorted(x['seconds'] for x in trace if x['tool']!='skip')
    waits=sum((trace[i+1]['t'] if i+1<len(trace) else actual)-x['t'] for i,x in enumerate(trace) if x['mode']=='turn-wait')
    refusals=sum(not x['ok'] for x in trace)
    errors=COACH_STATS['errors']-stats['errors']
    issues=[error,*incidents[:1]]
    if not trace or actual<seconds-.05 or game.wall_capped is not None:
        issues.append('short episode')
    if raw is None or not math.isfinite(raw) or game.reader_lost or game.observer_failures:
        issues.append('missing or unstable reader')
    if incidents or refusals or errors or not delays or not MANAGER.ready() or not BACKGROUND_COACH.available():
        issues.append('action or backend failure')
    reason=' | '.join(x for x in issues if x)
    record=dict(**cfg,valid=not reason,reason=reason,raw=raw,normalized=game.get_score(),checkpoints=marks,first_hash=first_hash,
                first_model=first_model,elapsed=actual,calls=calls,actions=len(delays),refusals=refusals,
                wall_s=round(time.monotonic()-setup,2),wait_s=round(waits,3),late=late,
                reader_lost=game.reader_lost,observer_failures=game.observer_failures,reloads=game.cadence_stats.get('reloads',0),
                relaunches=game.cadence_stats.get('relaunches',0),events=dict(counts),changes=log,incidents=incidents,
                max_s=max([x['seconds'] for x in trace]+[0]),p95_s=delays[math.ceil(.95*len(delays))-1] if delays else None,
                coach_calls=COACH_STATS['calls']-stats['calls'],coach_errors=errors,coach_policy='upstream')
    save_json(dest/'episode.json',record)
    print('V662_RESULT',cfg['game'],cfg['variant'],raw,record['valid'],dict(counts),reason,flush=True)
    return record

def evaluate(phase,root):
    assert phase in PHASES and MANAGER.ready()
    folder=root/BUILD_ID/phase
    folder.mkdir(parents=True,exist_ok=True)
    jobs=list(schedule(phase))
    save_json(folder/'jobs.json',jobs)
    previous=os.environ.get('GGA_SEED')
    rows=[]
    try:
        for cfg in jobs:
            dest=folder/cfg['game']/cfg['variant']
            dest.mkdir(exist_ok=True,parents=True)
            cache=dest/'episode.json'
            if cache.exists():
                row=json.loads(cache.read_text())
                assert all(row[k]==v for k,v in cfg.items())
                if not row['valid']:
                    raise RuntimeError('Invalid run preserved, inspect before retrying')
            else:
                row=play_one(cfg,dest)
            rows.append(row)
            pairs=pairs_for(rows)
            summary=dict(build=BUILD_ID,phase=phase,metric=METRIC,done=len(rows),expected=len(jobs),complete=2*len(pairs)==len(jobs),
                         active=sum(p['active'] for p in pairs),wins=sum(p['win']>0 for p in pairs),
                         ties=sum(p['win']==0 for p in pairs),losses=sum(p['win']<0 for p in pairs))
            save_json(folder/'summary.json',summary)
            save_json(folder/'rows.json',rows)
            if not row['valid']:
                raise RuntimeError('Incomplete comparison: '+row['game']+' '+row['reason'])
        print('V662_DONE',json.dumps(summary),flush=True)
        return summary
    finally:
        if previous is None:
            os.environ.pop('GGA_SEED',None)
        else:
            os.environ['GGA_SEED']=previous
        with zipfile.ZipFile(folder.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(folder.rglob('*')):
                if f.is_file() and f.suffix in ('.json','.jpg'):
                    z.write(f,f.relative_to(folder))

def run_and_export(phase):
    from IPython.display import HTML,display
    root=Path('/kaggle/working/v662-results')
    archive=root/BUILD_ID/(phase+'.zip')
    try:
        return evaluate(phase,root)
    finally:
        if archive.is_file():
            blob=archive.read_bytes()
            payload=base64.b64encode(blob).decode()
            checksum=hashlib.sha256(blob).hexdigest()
            display(HTML(f'<a download="{phase}.zip" href="data:application/zip;base64,{payload}">{phase} {checksum}</a>'))

def check_grade(kind):
    root=Path('/kaggle/working/v662-results')/BUILD_ID
    rows=[r for p in PHASES if p.startswith(kind) for r in json.loads((root/p/'rows.json').read_text())]
    result=grade(kind,rows)
    print('V662_GATE',json.dumps(result),flush=True)
    return result

def continue_test(kind):
    previous={'blind':'screen','long':'blind'}[kind]
    assert check_grade(previous)['pass_gate']
    for p in PHASES:
        if p.startswith(kind):
            run_and_export(p)
    return check_grade(kind)
