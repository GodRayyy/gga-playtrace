import shutil
import tempfile
import time
from pathlib import Path

from .build import LAB, LAB_ID, LIVE, encoded, immutable, read, require, settings, sources
from .evidence import record


def client():
    from kaggle import api
    return api


def lookup(call, *args, **kwargs):
    from requests.exceptions import ConnectionError, Timeout
    for delay in (1, 3, 7, None):
        try:
            return call(*args, **kwargs)
        except (ConnectionError, Timeout):
            if delay is None:
                raise
            time.sleep(delay)


def status(api, name):
    return str(lookup(api.kernels_status, name).status).split('.')[-1]


def verify_target(api, cfg):
    state = status(api, LAB)
    require(state in ('COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED', 'NEW_SCRIPT'), f'Lab busy or unknown: {state}')
    with tempfile.TemporaryDirectory() as tmp:
        lookup(api.kernels_pull, LAB, tmp, metadata=True, quiet=True)
        remote = read(Path(tmp) / 'kernel-metadata.json')
    require(remote['id'] == LAB and int(remote['id_no']) == LAB_ID and remote['is_private']
            and not remote['enable_internet'], 'Remote lab identity or privacy changed')
    for key in ('dataset_sources', 'competition_sources', 'kernel_sources', 'model_sources'):
        require(sorted(remote[key]) == sorted(cfg[key]), 'Review changed lab inputs: ' + key)


def batch(root, stage, doc, execute):
    cfg = settings()
    folder = root / stage
    require(sources(doc) == sources(read(folder / 'lab.ipynb')), 'Unexpected notebook')
    require(not any(root.glob(stage + '*.zip')), 'Existing results. Use a new trial for a fresh run.')
    require(not (folder / 'requested.json').exists(), 'Already requested. Check the existing batch first.')
    intent = dict(lab=LAB, build=root.name, stage=stage, accelerator=cfg['machine_shape'])
    if not execute:
        return dict(intent, dry_run=True)
    api = client()
    verify_target(api, cfg)
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copyfile(folder / 'lab.ipynb', Path(tmp) / LIVE.name)
        (Path(tmp) / 'kernel-metadata.json').write_bytes(encoded(cfg))
        with (folder / 'requested.json').open('xb') as f:
            f.write(encoded(intent))
        result = api.kernels_push(tmp, acc=cfg['machine_shape'], no_run=False)
    version = result.version_number
    require(not result.error and version and int(result.kernel_id) == LAB_ID, 'Check Kaggle batch response')
    require(not any(v for k, v in result.to_dict().items() if k.startswith('invalid')), 'Invalid batch inputs')
    receipt = dict(intent, version=int(version))
    immutable(folder / 'receipt.json', encoded(receipt))
    return receipt


def fetch(root, stage, panel):
    receipt = read(root / stage / 'receipt.json')
    require(receipt['lab'] == LAB and receipt['build'] == root.name and receipt['stage'] == stage,
            'Mismatched batch receipt')
    ref = LAB + '/' + str(int(receipt['version']))
    api = client()
    state = status(api, ref)
    if state != 'COMPLETE':
        return dict(ref=ref, state=state)
    expected = {p for p in panel.PHASES if p.startswith(stage)}
    pattern = rf'^gga-playtrace/{root.name}/{stage}[0-9]+[.]zip$'
    with tempfile.TemporaryDirectory() as tmp:
        lookup(api.kernels_output, ref, tmp, file_pattern=pattern, quiet=True, force=True, page_size=100)
        results = {p.stem: p.read_bytes() for p in (Path(tmp) / 'gga-playtrace' / root.name).glob('*.zip')}
        require(set(results) == expected, 'Missing or unexpected batch files')
        return record(root, stage, panel, results.items())


def quicksave(root, stage, doc):
    from .build import PRIVATE, CONFIG, SLUG
    cfg = settings()
    require(CONFIG.get('owner') and cfg['is_private'], 'Set owner in .playtrace.json before saving')
    folder = root / stage
    path = folder / 'lab.ipynb'
    clean = read(path)
    require(sources(doc) == sources(clean) and all(not c['outputs'] for c in clean['cells']), 'Unexpected content')
    request = folder / 'save-request.json'
    receipt = folder / 'save-receipt.json'
    api = client()
    if not receipt.exists():
        require(not request.exists(), 'Previous save unconfirmed. Inspect Kaggle before retrying.')
        if LAB_ID is None:
            existing = lookup(api.kernels_list, mine=True, search=SLUG, page_size=100) or []
            require(not any(n and n.ref == LAB for n in existing), 'Notebook exists. Check its ID first.')
        else:
            verify_target(api, cfg)
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copyfile(path, Path(tmp) / LIVE.name)
            (Path(tmp) / 'kernel-metadata.json').write_bytes(encoded(cfg))
            immutable(request, encoded(dict(lab=LAB, build=root.name, stage=stage)))
            response = api.kernels_push(tmp, acc=cfg['machine_shape'], no_run=True)
        require(not response.error and response.version_number and response.kernel_id, 'Review save on Kaggle')
        require(not any(v for k, v in response.to_dict().items() if k.startswith('invalid')), 'Invalid inputs')
        immutable(receipt, encoded(dict(lab=LAB, kernel_id=int(response.kernel_id),
                                      version=int(response.version_number), no_run=True)))
    info = read(receipt)
    require(info['lab'] == LAB and (LAB_ID is None or LAB_ID == info['kernel_id']), 'Unexpected target')
    with tempfile.TemporaryDirectory() as tmp:
        ref = LAB + '/' + str(info['version'])
        lookup(api.kernels_pull, ref, tmp, metadata=True, quiet=True)
        remote = read(Path(tmp) / 'kernel-metadata.json')
        require(remote['id'] == LAB and int(remote['id_no']) == info['kernel_id'], 'Wrong notebook')
        for field in ('is_private', 'enable_gpu', 'enable_internet', 'machine_shape', 'docker_image'):
            require(remote[field] == cfg[field], 'Check remote setting ' + field)
        for field in ('dataset_sources', 'kernel_sources', 'model_sources', 'competition_sources'):
            require(sorted(remote[field]) == sorted(cfg[field]), 'Check inputs ' + field)
        require(sources(read(Path(tmp) / LIVE.name)) == sources(clean), 'Remote code mismatch')
    if LAB_ID is None:
        require(read(PRIVATE) == CONFIG, 'Private config changed')
        pending = PRIVATE.with_suffix('.part')
        pending.write_bytes(encoded(dict(CONFIG, kernel_id=info['kernel_id'])))
        pending.replace(PRIVATE)
    return dict(info, verified=True, build=root.name, stage=stage)
