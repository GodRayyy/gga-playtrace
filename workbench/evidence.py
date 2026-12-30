import base64
import datetime
import io
import json
import re
import tempfile
import zipfile
from pathlib import Path

from .build import BOOK, STAGES, code_hash, encoded, immutable, read, require, sha, sources
from .validate import validate
from .session import gated


def attachments(doc):
    for cell in doc['cells']:
        for output in cell.get('outputs', []):
            html = ''.join(output.get('data', {}).get('text/html', []))
            if 'data:application/zip;base64,' not in html:
                continue
            hits = re.findall(r'download="(\w+)\.zip" href="data:application/zip;base64,([^"]+)">\1 ([0-9a-f]{64})</a>', html)
            require(hits, 'Unrecognized or truncated ZIP output. Import the downloaded files instead.')
            for phase, data, digest in hits:
                blob = base64.b64decode(data, validate=True)
                require(sha(blob) == digest, 'ZIP checksum mismatch')
                yield phase, blob


def checked(blob, phase, build, panel):
    require(phase in panel.PHASES, 'Unexpected phase')
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(io.BytesIO(blob)) as archive:
        paths = archive.namelist()
        require(0 < len(paths) <= 2000 and len(set(paths)) == len(paths), 'Invalid archive entries')
        require(sum(i.file_size for i in archive.infolist()) <= 512 * 1024**2, 'Oversized archive')
        for name in paths:
            require(re.fullmatch(r'(?:[\w-]+/){0,2}[\w-]+\.(json|jpg)', name), 'Unexpected ZIP path')
            dest = Path(tmp) / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open('xb') as file:
                file.write(archive.read(name))
        return validate(Path(tmp), phase, build, panel)


def contents(blob):
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        return {name: sha(archive.read(name)) for name in archive.namelist()}


def record(root, stage, panel, files):
    pending = {}
    for phase, blob in files:
        require(phase not in pending, 'Duplicate result ZIP')
        require(phase in panel.PHASES and phase.startswith(stage), 'Unexpected result for ' + stage)
        checked(blob, phase, root.name, panel)
        path = root / (phase + '.zip')
        if path.exists():
            original = path.read_bytes()
            require(original == blob or contents(original) == contents(blob),
                    'Conflicting evidence. Use a new trial for an independent run.')
            blob = original
        pending[phase] = blob
    for phase, blob in pending.items():
        immutable(root / (phase + '.zip'), blob)
    return review(root, panel)


def decision(panel, kind, phases):
    rows = [row for group in phases.values() for row in group]
    stats = gated(panel.grade, panel.pairs_for, kind, rows)
    return stats, panel.pairs_for(rows)


def review(root, panel):
    report = dict(build=root.name, archives={}, decisions={}, pairs={}, missing=[], eligible=False)
    for kind in STAGES:
        phases = {}
        for phase in panel.PHASES:
            if not phase.startswith(kind):
                continue
            path = root / (phase + '.zip')
            if not path.exists():
                report['missing'].append(phase)
                continue
            blob = path.read_bytes()
            phases[phase] = checked(blob, phase, root.name, panel)
            report['archives'][phase] = sha(blob)
        if report['missing']:
            break
        stats, pairs = decision(panel, kind, phases)
        report['decisions'][kind] = stats
        report['pairs'][kind] = pairs
        if not stats['pass_gate']:
            break
    report['eligible'] = len(report['decisions']) == len(STAGES) and all(
        g['pass_gate'] for g in report['decisions'].values())
    tmp = root / 'report.part'
    tmp.write_bytes(encoded(report))
    tmp.replace(root / 'report.json')
    return report


def permit(stage, report):
    for previous in STAGES[:STAGES.index(stage)]:
        require(report['decisions'].get(previous, {}).get('pass_gate'), 'Blocked by ' + previous)


def freeze(root, identity, panel, release, payload, render):
    report = review(root, panel)
    require(report['eligible'], 'Full paired evaluation has not passed')
    require(read(root / 'identity.json') == identity and read(root / 'candidate.ipynb') == release,
            'Candidate differs from the evaluated build')
    require(read(root / 'offline.json')['source_sha256'] == identity['sources'], 'Offline proof mismatch')
    labs = {}
    for stage in STAGES:
        doc = render(identity, payload, stage)
        require(read(root / stage / 'lab.ipynb') == doc, 'Evaluated lab changed')
        labs[stage] = code_hash(sources(doc))
    tag = 'GGA-' + identity['candidate'][:12]
    schema = 'paired-game-v1'
    spec = [panel.METRIC, panel.REFS, panel.PHASES, schema, 'native-sampling', 'no-published-games',
            'per-title-mean', 'unchanged-v62-solvers']
    stats = report['decisions']
    proof = dict(tag=tag, schema=schema, version=identity['version'], sha=identity['candidate'],
                 base_ref=identity['base_ref'], base_sha=identity['baseline'], build=root.name,
                 panel=sha(json.dumps(spec, sort_keys=True)), lab_sha=labs, predicted_delta=None,
                 archives=report['archives'], decisions=stats, pairs=report['pairs'],
                 **{s + '_delta': stats[s]['delta'] for s in STAGES})
    path = BOOK / 'frozen' / (tag + '.json')
    if path.exists():
        require(dict(proof, frozen_at=read(path)['frozen_at']) == read(path), 'Tag already frozen with different data')
    else:
        proof['frozen_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
        immutable(path, encoded(proof))
    return tag
