import ast
import hashlib
import io
import json
import tempfile
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / 'runtime'
SOURCE = ROOT / '.cache/gga-agent-0-429.ipynb'
REF = 'ozertuu/gga-agent-0-429/22'
DIGEST = 'db9f3f0561d5f506b87dc6c257cc3241f180c9913b980fa34e1f8606a985671d'


def verify(raw):
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError('Unexpected upstream notebook. Check the version and source before changing the pin.')
    return json.loads(raw)


def download(api):
    if not SOURCE.exists():
        with tempfile.TemporaryDirectory() as tmp:
            api.kernels_pull(REF, tmp, metadata=False, quiet=True)
            raw = (Path(tmp) / SOURCE.name).read_bytes()
            verify(raw)
            SOURCE.parent.mkdir(parents=True, exist_ok=True)
            with SOURCE.open('xb') as f:
                f.write(raw)
    verify(SOURCE.read_bytes())
    return dict(upstream=REF, verified=True)


def clean(source):
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    result = tokenize.untokenize([t for t in tokens if t.type != tokenize.COMMENT])
    result = '\n'.join(s if s.strip() else '' for s in result.split('\n')).strip('\n') + '\n'
    if ast.dump(ast.parse(source)) != ast.dump(ast.parse(result)):
        raise ValueError('Source changed during normalization')
    return result


def source_cells():
    if not SOURCE.exists():
        raise ValueError('Run ./gga upstream to fetch the pinned public Kaggle notebook first')
    doc = verify(SOURCE.read_bytes())
    parts = {}
    for i, cell in enumerate(doc['cells']):
        if cell['cell_type'] != 'code':
            continue
        src = ''.join(cell['source'])
        if src.startswith('%%writefile '):
            name, body = src.split('\n', 1)
            dest = name.split(maxsplit=1)[1].strip()
            if not dest.startswith('/kaggle/working/') or '..' in dest:
                raise ValueError('Unexpected upstream path')
            code = f"Path({dest!r}).write_text({clean(body)!r},encoding='utf-8')\n"
        else:
            code = clean(src)
        parts[f'oz{i}'] = code
    return parts


def script(name):
    return (RUNTIME / (name + '.py')).read_text()


def base_cells():
    parts = source_cells()
    serve = parts.pop('oz33')
    parts.update(opening=script('opening'), select='Agent=OpeningAgent\n', oz33=serve)
    return parts


def lab_cells(base):
    cold = dict(gpu_probe=script('gpu_probe'))
    cold.update({k: s for k, s in base.items() if k not in ('select', 'oz33')})
    setup = """assert not RERUN
PACK=next(root.rglob('gga_practice/install.py')).parents[1]
harness=prepare_games(harness,PACK)
print('PRACTICE_ROOT',harness,flush=True)"""
    cold['oz6'] = script('environment') + '\n' + cold['oz6'].replace('sys.path.insert(0, str(harness))', setup)
    cold['jam'] = practice_script()
    return cold


def practice_script():
    source = script('jam')
    slot = "        src=Path(folder)/'data/extra_games'/genre/slug"
    if source.count(slot) != 1:
        raise ValueError('Practice installer changed. Review the asset staging step.')
    source = source.replace(slot, slot + '\n        src=practice_layout(harness,src,key)')
    return script('practice_styles') + '\n' + source
