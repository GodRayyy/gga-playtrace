import json
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

from .build import LAB, LAB_ID, LIVE, encoded, immutable, read, require, settings, sources, code_hash, sha
from .evidence import record, review


class StatusUnavailable(ValueError):
    def __init__(self, ref, error):
        super().__init__(str(error))
        self.ref = ref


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


def _kernel_read(api, method, name, *args, **kwargs):
    from requests.exceptions import HTTPError
    require(method in ('kernels_status', 'kernels_output', 'kernels_logs'), 'Expected a read-only operation')
    call = getattr(api, method)
    denied = f"Cannot access kernel '{name}' (Permission 'kernels.get' was denied)."

    def request():
        if method != 'kernels_output':
            return call(name, *args, **kwargs)
        attempt = tempfile.mkdtemp(dir=args[0])
        call(name, attempt, **kwargs)
        return Path(attempt)

    for delay in (2, 6, None):
        try:
            return lookup(request)
        except HTTPError as exc:
            response = exc.response
            if (delay is None or method != 'kernels_output' or response is None
                    or response.status_code != 403
                    or not (response.url or '').startswith('https://www.kaggleusercontent.com/kf/')):
                raise
        except ValueError as exc:
            if not str(exc).startswith(denied):
                raise
            if delay is None:
                if method == 'kernels_status':
                    raise StatusUnavailable(name, exc) from exc
                raise
        time.sleep(delay)


def status(api, name):
    return str(_kernel_read(api, 'kernels_status', name).status).split('.')[-1]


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
    require(not any((folder / name).exists() for name in ('requested.json', 'receipt.json')),
            'Already requested. Check the existing batch first.')
    intent = dict(lab=LAB, build=root.name, stage=stage, accelerator=cfg['machine_shape'])
    if not execute:
        return dict(intent, dry_run=True)
    api = client()
    verify_target(api, cfg)
    immutable(folder / 'inputs.json', encoded(cfg))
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


def verify_version(api, ref, kernel_id, cfg, clean):
    with tempfile.TemporaryDirectory() as tmp:
        lookup(api.kernels_pull, ref, tmp, metadata=True, quiet=True)
        remote = read(Path(tmp) / 'kernel-metadata.json')
        require(remote['id'] == LAB and int(remote['id_no']) == kernel_id, 'Wrong notebook')
        for field in ('is_private', 'enable_gpu', 'enable_internet', 'machine_shape', 'docker_image'):
            require(remote[field] == cfg[field], 'Check remote setting ' + field)
        for field in ('dataset_sources', 'kernel_sources', 'model_sources', 'competition_sources'):
            require(sorted(remote[field]) == sorted(cfg[field]), 'Check inputs ' + field)
        require(list(sources(read(Path(tmp) / LIVE.name)).items()) == list(sources(clean).items()), 'Remote code mismatch')


def batch_ref(root, stage):
    receipt = read(root / stage / 'receipt.json')
    require(receipt['lab'] == LAB and receipt['build'] == root.name and receipt['stage'] == stage,
            'Mismatched batch receipt')
    return LAB + '/' + str(int(receipt['version']))


def _latest(api):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
    request = ApiGetKernelRequest()
    request.user_name, request.kernel_slug = LAB.split('/')
    with api.build_kaggle_client() as session:
        return session.kernels.kernels_api_client.get_kernel(request)


def pending_status(root, stage):
    folder = root / stage
    require((folder / 'requested.json').is_file(), 'No receipt for this stage')
    intent = read(folder / 'requested.json')
    cfg = read(folder / 'inputs.json')
    require(intent == dict(lab=LAB, build=root.name, stage=stage, accelerator=cfg['machine_shape'])
            and cfg['id'] == LAB and cfg['id_no'] == LAB_ID and cfg['is_private']
            and cfg['enable_gpu'] and not cfg['enable_internet'], 'Mismatched batch request')
    api = client()
    response = lookup(_latest, api)
    remote = response.metadata
    require(remote.ref == LAB and remote.id == LAB_ID and remote.is_private and not remote.enable_internet,
            'Remote lab identity or privacy changed')
    version = int(remote.current_version_number)
    require(version > 0, 'Missing remote version')
    ref = LAB + '/' + str(version)
    resources = ('dataset', 'kernel', 'model', 'competition')
    settings_match = all(getattr(remote, k) == cfg[k] for k in
                         ('enable_gpu', 'enable_tpu', 'machine_shape', 'docker_image')) and all(
        sorted(getattr(remote, k + '_data_sources')) == sorted(cfg[k + '_sources']) for k in resources)
    code_match = list(sources(json.loads(response.blob.source)).items()) == list(
        sources(read(folder / 'lab.ipynb')).items())
    state = status(api, ref)
    require(not (folder / 'receipt.json').exists() and read(folder / 'requested.json') == intent,
            'Batch changed during inspection. Check again.')
    return dict(build=root.name, stage=stage, request_unconfirmed=True, latest_ref=ref,
                latest_state=state, code_match=code_match, settings_match=settings_match)


def download(api, ref, tmp, root, stage):
    pattern = rf'^gga-playtrace/{root.name}/{stage}[0-9]+[.]zip$'
    ready = _kernel_read(api, 'kernels_output', ref, tmp, file_pattern=pattern, quiet=True, force=True, page_size=100)
    for log in ready.glob('*.log'):
        log.rename(tmp / log.name)
    return {p.stem: p.read_bytes() for p in (ready / 'gga-playtrace' / root.name).glob('*.zip')}


def diagnose(folder, ref, state, reason, blobs, logs):
    output = folder / 'diagnostics' / ref.rsplit('/', 1)[1]
    for phase, blob in blobs.items():
        immutable(output / f'{phase}-{sha(blob)[:16]}.zip', blob)
    details = encoded(dict(ref=ref, state=state, reason=reason, phases=sorted(blobs)))
    immutable(output / (sha(details)[:16] + '.json'), details)
    if logs:
        immutable(output / (sha(logs)[:16] + '.log'), logs.encode())
    return dict(ref=ref, state=state, diagnostic=str(output))


def fetch(root, stage, panel):
    folder = root / stage
    ref = batch_ref(root, stage)
    expected = {p for p in panel.PHASES if p.startswith(stage)}
    verified = folder / 'verified.json'
    doc = read(folder / 'lab.ipynb')
    fingerprint = code_hash(sources(doc))
    if verified.exists():
        saved = read(verified)
        require(saved['ref'] == ref and saved['source'] == fingerprint, 'Unexpected batch evidence')
        require(set(saved['archives']) == expected and
                all(sha((root / (p + '.zip')).read_bytes()) == digest for p, digest in saved['archives'].items()),
                'Verified archives changed')
        return review(root, panel)
    api = client()
    result = _kernel_read(api, 'kernels_status', ref)
    state = str(result.status).split('.')[-1]
    if state not in ('COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED'):
        return dict(ref=ref, state=state)
    if state != 'COMPLETE':
        reason = str(getattr(result, 'failure_message', '') or state)
        blobs, logs = {}, ''
        try:
            logs = _kernel_read(api, 'kernels_logs', ref)
        except (OSError, ValueError) as err:
            reason += ' | logs unavailable: ' + type(err).__name__
        try:
            with tempfile.TemporaryDirectory() as tmp:
                blobs = download(api, ref, Path(tmp), root, stage)
        except (OSError, ValueError) as err:
            reason += ' | artifacts unavailable: ' + type(err).__name__
        return diagnose(folder, ref, state, reason, blobs, logs)
    cfg = read(folder / 'inputs.json') if (folder / 'inputs.json').exists() else settings()
    verify_version(api, ref, LAB_ID, cfg, doc)
    with tempfile.TemporaryDirectory() as tmp:
        blobs = download(api, ref, Path(tmp), root, stage)
        try:
            require(set(blobs) == expected, 'Missing or unexpected batch files')
            report = record(root, stage, panel, blobs.items())
        except (ValueError, zipfile.BadZipFile, AssertionError) as error:
            logs = ''.join(p.read_text(errors='replace') for p in Path(tmp).glob('*.log'))
            result = diagnose(folder, ref, 'INVALID', str(error), blobs, logs)
            raise ValueError(f"Batch not admitted: {error}. See {result['diagnostic']}") from error
    immutable(verified, encoded(dict(ref=ref, source=fingerprint, build=root.name,
                                      archives={p: report['archives'][p] for p in sorted(expected)})))
    return report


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
    verify_version(api, LAB + '/' + str(info['version']), info['kernel_id'], cfg, clean)
    if LAB_ID is None:
        require(read(PRIVATE) == CONFIG, 'Private config changed')
        pending = PRIVATE.with_suffix('.part')
        pending.write_bytes(encoded(dict(CONFIG, kernel_id=info['kernel_id'])))
        pending.replace(PRIVATE)
    return dict(info, verified=True, build=root.name, stage=stage)
