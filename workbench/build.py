import hashlib
import io
import sys
import json
import re
import subprocess
import tokenize
from pathlib import Path
from types import ModuleType

from . import variant
from .upstream import RUNTIME, base_cells, lab_cells, script

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PRIVATE = ROOT / '.playtrace.json'
CONFIG = json.loads(PRIVATE.read_bytes()) if PRIVATE.exists() else {}
SLUG = 'gga-playtrace'
LAB = CONFIG.get('owner', 'your-account') + '/' + SLUG
LAB_ID = CONFIG.get('kernel_id')
LIVE = ROOT / 'live' / (SLUG + '.ipynb')
BOOK = (ROOT / CONFIG.get('book', 'outputs/scorebook')).resolve()
RUNS = BOOK / 'playtrace'
AGENT = CONFIG.get('agent_python', sys.executable)
BASE_SHA = '6e69338b1854d176276c14ae0f48e68020de2b9abc4a808c2f47cb006844d2b2'
STAGES = ('screen', 'blind', 'long')
PARTS = variant.PARTS


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(value):
    return hashlib.sha256(value if isinstance(value, bytes) else value.encode()).hexdigest()


def encoded(value):
    return json.dumps(value, indent=1, ensure_ascii=False, allow_nan=False).encode() + b'\n'


def read(path):
    return json.loads(path.read_bytes())


def immutable(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == data, f'Different data already recorded in {path}')
    else:
        with path.open('xb') as f:
            f.write(data)


def code_hash(cells):
    return sha('\n\n'.join(s.strip() for s in cells.values()))


def sources(doc):
    cells = doc['cells']
    require(all(c['cell_type'] == 'code' for c in cells), 'Code cells only')
    result = {c['id']: ''.join(c['source']) for c in cells}
    require(len(result) == len(cells), 'Duplicate cell IDs')
    return result


def notebook(cells, metadata):
    rows = []
    for name, source in cells.items():
        compile(source, name, 'exec')
        rows.append(dict(cell_type='code', id=name, source=source.splitlines(True),
                         metadata={}, outputs=[], execution_count=None))
    return dict(nbformat=4, nbformat_minor=5, metadata=metadata, cells=rows)


def settings():
    cfg = read(RUNTIME / 'inputs.json')
    require(cfg['title'] == SLUG and cfg['code_file'] == LIVE.name and cfg['is_private']
            and cfg['enable_gpu'] and not cfg['enable_internet'], 'Unsafe lab configuration')
    cfg['id'] = LAB
    if LAB_ID is not None:
        cfg['id_no'] = LAB_ID
    return cfg


def design_module(source):
    module = ModuleType('panel')
    exec(compile(source, 'design', 'exec'), module.__dict__)
    return module


def offline():
    return json.loads(subprocess.check_output([AGENT, '-B', str(HERE / 'offline.py')], cwd=ROOT))


def assemble(trial):
    require(re.fullmatch(r'[a-z0-9_-]{1,20}', trial), 'Use a short trial name')
    base = base_cells()
    require(code_hash(base) == BASE_SHA, 'Pinned baseline changed')
    lab = lab_cells(base)
    lab.update(design=script('design'), benchmark=script('benchmark'))
    current = {name: (HERE / 'src' / (name + '.py')).read_text() for name in PARTS}
    refs = design_module(lab['design']).REFS
    for name, text in current.items():
        compile(text, name, 'exec')
        require(not any(t.type == tokenize.COMMENT for t in tokenize.generate_tokens(io.StringIO(text).readline)),
                f'Remove code comments in {name}')
        require(not any(k in text for k in ('game_id', 'best_value', 'GGA_SEED', 'reader', *refs)),
                f'Practice-only information in {name}')
    core = {k: s for k, s in base.items() if k not in ('select', 'oz33')}
    require(all(s == lab[k] for k, s in core.items() if k != 'oz6'), 'Lab and release cores differ')
    agent = variant.agent_name(PARTS)
    release = dict(core, **current, select=f'Agent={agent}\n', oz33=base['oz33'])
    candidate = code_hash(release)
    meta = dict(kernelspec=dict(display_name='Python 3 (ipykernel)', language='python', name='python3'),
                provenance=read(RUNTIME / 'credits.json'))
    meta['provenance']['license_text'] = (RUNTIME / 'Apache-2.0.txt').read_text()
    if PARTS == variant.SINGLE:
        provenance = meta['provenance']
        provenance['changes'] = provenance['changes'].split(' Sample solvers')[0] + (
            ' Sample solvers unchanged. The experiment uses one strategy module on the V6.2 core. ' + candidate[:12])
        provenance['role'] = 'candidate'
        provenance['original_license'] = (ROOT / 'LICENSE').read_text()
    else:
        meta['provenance']['changes'] += ' Git workbench based on V6.6.2. Candidate ' + candidate[:12] + '.'
    cold = {k: s for k, s in lab.items() if k in core or k in ('gpu_probe', 'jam')}
    session = (HERE / 'session.py').read_text()
    cfg = settings()
    key = sha(encoded([cold, session, {k: v for k, v in cfg.items() if k not in ('id', 'id_no')}]))
    test = 'wb_' + candidate[:12]
    hot = dict(current, design=variant.scoring(lab['design'], test, PARTS),
               benchmark=variant.benchmark(lab['benchmark'], PARTS).replace('v662-results', 'gga-playtrace').replace('V662_', 'GGA_'))
    panel = design_module(hot['design'])
    require(panel.TEST == test and panel.BASE == 'v62' and ('TEST:' + agent) in hot['benchmark'],
            'Review benchmark arms')
    build = sha(encoded([SLUG, key, candidate, hot, trial]))[:20]
    identity = dict(build=build, trial=trial, candidate=candidate, baseline=BASE_SHA, base_ref=CONFIG.get('base_ref'),
                    runtime=key, lab=SLUG, model_sources=cfg['model_sources'], metric=panel.METRIC,
                    version=test, sources={k: sha(s) for k, s in current.items()})
    return identity, panel, notebook(release, meta), (session, cold, hot, meta)


def render(identity, payload, stage):
    session, cold, hot, meta = payload
    key = identity['runtime']
    build = identity['build']
    cells = dict(boot=session + f'\nstart_session({key!r}, {literal(cold)})\n',
                 evaluate=f'run_trial({key!r}, {build!r}, {stage!r}, {literal(hot)})\n')
    return notebook(cells, dict(meta, gga=dict(build=build, stage=stage)))


def literal(cells):
    lines = ['{']
    for name, source in cells.items():
        lines.append(f'    {name!r}: (')
        lines.extend('        ' + repr(line) for line in source.splitlines(True))
        lines.append('    ),')
    return '\n'.join(lines + ['}'])
