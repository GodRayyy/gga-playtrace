import collections,hashlib,json,math,random,statistics,zlib
from collections import defaultdict
from statistics import fmean

BASE='v62'
TEST='v662'
DEV=('rogue_reversal','klondike','lost_parents','unicorn_castle_defense')
BLIND=('black_hole_square','elematter','puttlab','progress_knight','bridge_the_gap','radius_raid','canvas_cruiser','roads')
LONG=('black_hole_square','elematter','klondike','roads')
GRADES={'screen':(DEV,90,2),'blind':(BLIND,120,3),'long':(LONG,600,3)}
PHASES={f'{key}{i+1}':(games,seconds,i) for key,(games,seconds,n) in GRADES.items() for i in range(n)}
REFS={'rogue_reversal':(0,20),'klondike':(0,52),'lost_parents':(0,10),'unicorn_castle_defense':(0,150),
      'black_hole_square':(0,12),'elematter':(0,20),'puttlab':(0,10),'progress_knight':(0,400),
      'bridge_the_gap':(0,3),'radius_raid':(0,40000),'canvas_cruiser':(0,5),'roads':(0,818),
      'g2048':(0,8000),'canvas_td':(0,500),'glitched_15':(1,5),'space_huggers':(100,600)}
METRIC='gga-paired-v1'
ACTIONS={'recall','navigation','link'}

def schedule(phase):
    games,seconds,i=PHASES[phase]
    salt=METRIC+'-'+phase
    for k,game in enumerate(games):
        seed=zlib.crc32(f'{salt}:{game}'.encode())&0xffffffff
        for tag in ((BASE,TEST) if (k+i)%2==0 else (TEST,BASE)):
            yield dict(phase=phase,game=game,variant=tag,salt=salt,seconds=seconds,seed=seed)

def progress_value(game,value):
    floor,ref=REFS[game]
    assert value is not None and math.isfinite(value) and ref>floor
    return min(1.,max(0.,(value-floor)/(ref-floor)))

def compare(game,a,b):
    floor,ref=REFS[game]
    x,y=progress_value(game,a),progress_value(game,b)
    ap,bp=max(0.,a-floor),max(0.,b-floor)
    return dict(base=a,test=b,base_local=x,test_local=y,delta=y-x,
                contrast=(bp-ap)/(ap+bp+.02*(ref-floor)),win=int(b>a)-int(b<a))

def pairs_for(rows):
    groups=defaultdict(dict)
    for r in rows:
        pair=groups[(r['phase'],r['game'],r['seed'])]
        assert r['variant'] in (BASE,TEST) and r['variant'] not in pair
        pair[r['variant']]=r
    pairs=[]
    for (phase,game,seed),arms in groups.items():
        if len(arms)!=2 or not all(r['valid'] for r in arms.values()):
            continue
        a,b=arms[BASE],arms[TEST]
        assert a['seconds']==b['seconds'] and not a['events']
        actual=sum(b['events'].get(k,0) for k in ACTIONS)
        pairs.append(dict(phase=phase,game=game,seed=seed,seconds=a['seconds'],
                          identical=a['first_hash']==b['first_hash'],active=bool(actual),events=actual,
                          base_wait=a['wait_s'],test_wait=b['wait_s'],base_reload=a['reloads'],test_reload=b['reloads'],
                          base_p95=a['p95_s'],test_p95=b['p95_s'],base_actions=a['actions'],test_actions=b['actions'],
                          **compare(game,a['raw'],b['raw'])))
    return pairs

def paired_stats(pairs,reps=5000):
    assert pairs
    groups=defaultdict(list)
    for p in pairs:
        groups[p['game']].append(p)
    def mean(key):
        return fmean(fmean(p[key] for p in group) for group in groups.values())
    effects={game:fmean(p['delta'] for p in ps) for game,ps in groups.items()}
    raw_effects={game:fmean(p['test']-p['base'] for p in ps) for game,ps in groups.items()}
    results=[tuple(p['delta'] for p in group) for group in groups.values()]
    rng=random.Random(641030)
    boot=[]
    for _ in range(reps):
        resampled=[rng.choice(results) for _ in results]
        boot.append(fmean(fmean(rng.choices(block,k=len(block))) for block in resampled))
    boot.sort()
    low,high=boot[int(.025*reps)],boot[min(reps-1,int(.975*reps))]
    worst=min([fmean(v for g,v in effects.items() if g!=omit) for omit in groups] if len(groups)>1 else [mean('delta')])
    return dict(pairs=len(pairs),games=len(groups),base_local=mean('base_local'),test_local=mean('test_local'),
                delta=mean('delta'),contrast=mean('contrast'),ci95=[low,high],leave_one_out_min=worst,
                effects=effects,raw_effects=raw_effects,wins=sum(p['win']>0 for p in pairs),ties=sum(not p['win'] for p in pairs),
                losses=sum(p['win']<0 for p in pairs))

def grade(kind,rows):
    games,seconds,n=GRADES[kind]
    expected=[j for phase in PHASES if phase.startswith(kind) for j in schedule(phase)]
    assert len(rows)==len(expected) and all(all(r[k]==v for k,v in j.items()) for j,r in zip(expected,rows))
    pairs=pairs_for(rows)
    assert len(pairs)==len(games)*n
    s=paired_stats(pairs)
    active=[p for p in pairs if p['active']]
    touched=sorted({p['game'] for p in active})
    problems=[]
    if len(touched)<2:
        problems.append('coverage')
    if not active or fmean(p['delta'] for p in active)<=0:
        problems.append('active')
    if s['wins']<=s['losses'] or s['delta']<=0 or s['contrast']<=0:
        problems.append('paired')
    if sum(p['test_reload']-p['base_reload'] for p in pairs)>0:
        problems.append('reloads')
    if any(r.get('reader_lost') or r.get('observer_failures') or r.get('relaunches') or r.get('incidents') or r.get('refusals') or r.get('coach_errors') or r.get('max_s',0)>=90 for r in rows):
        problems.append('runtime')
    if kind!='screen':
        if min(s['effects'].values())<0 or min(s['raw_effects'].values())<0:
            problems.append('regression')
        if s['leave_one_out_min']<=0:
            problems.append('concentration')
        if kind=='blind' and s['ci95'][0]<=0:
            problems.append('uncertainty')
        matched=[p for p in pairs if p['identical']]
        if not matched or fmean(p['delta'] for p in matched)<=0:
            problems.append('opening')
    s.update(kind=kind,active_pairs=len(active),touched=touched,matching=sum(p['identical'] for p in pairs),
             pass_gate=not problems,problems=problems)
    return s
