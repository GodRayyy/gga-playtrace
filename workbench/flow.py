import argparse
import contextlib
import fcntl
import json
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from . import cloud, diagnostics, upstream
from .protocol import reviewed_panel
from .build import (AGENT, LIVE, RUNS, STAGES, assemble, encoded, immutable,
                    offline, read, render, require, sha, sources)
from .evidence import attachments, freeze, permit, record, review


def current(path=None):
    doc = read(path or LIVE)
    key = doc['metadata']['gga']
    build, stage = key['build'], key['stage']
    require(re.fullmatch('[a-f0-9]{20}', build) and stage in STAGES, 'Bad notebook identifier')
    root = RUNS / build
    require(sources(doc) == sources(read(root / stage / 'lab.ipynb')),
            'Notebook edited outside the generator. Save your edits in workbench/src first.')
    info = read(root / 'identity.json')
    require(info['build'] == build and info['version'] == 'wb_' + info['candidate'][:12],
            'Identity mismatch')
    return root, stage, reviewed_panel(doc, info), doc


def check(trial):
    identity, panel, release, payload = assemble(trial)
    result = offline()
    require(identity['sources'] == result['source_sha256'], 'Candidate changed during checks')
    return identity, panel, release, payload, result


def archive_saved(root, stage, panel, doc, old):
    saved = root / stage / ('saved-' + sha(old)[:16] + '.ipynb')
    immutable(saved, old)
    try:
        record(root, stage, panel, attachments(doc))
    except (ValueError, zipfile.BadZipFile) as error:
        print(f'Unverified results preserved in {saved}. {error}', file=sys.stderr)


def save_live(new):
    old = LIVE.read_bytes() if LIVE.exists() else None
    if old:
        root, stage, panel, doc = current()
        if sources(doc) == sources(new):
            return
        if any(c.get('outputs') or c.get('execution_count') is not None for c in doc['cells']):
            archive_saved(root, stage, panel, doc, old)
        if sources(doc)['boot'] == sources(new)['boot']:
            new['cells'][0] = doc['cells'][0]
            new['metadata'].update({k: v for k, v in doc['metadata'].items()
                                    if k not in ('gga', 'provenance')})
    LIVE.parent.mkdir(parents=True, exist_ok=True)
    tmp = LIVE.with_suffix('.part')
    tmp.write_bytes(encoded(new))
    require((LIVE.read_bytes() if LIVE.exists() else None) == old, 'Notebook changed while preparing')
    tmp.replace(LIVE)


def prepare(stage, trial):
    info, panel, release, payload, result = check(trial)
    root = RUNS / info['build']
    immutable(root / 'identity.json', encoded(info))
    immutable(root / 'candidate.ipynb', encoded(release))
    immutable(root / 'offline.json', encoded(result))
    jobs = {p: list(panel.schedule(p)) for p in panel.PHASES}
    immutable(root / 'schedule.json', encoded(jobs))
    if stage != 'screen' and LIVE.exists():
        previous, kind, design, doc = current()
        if previous == root and STAGES.index(kind) < STAGES.index(stage):
            record(root, kind, design, attachments(doc))
    permit(stage, review(root, panel))
    doc = render(info, payload, stage)
    immutable(root / stage / 'lab.ipynb', encoded(doc))
    save_live(doc)
    return dict(file=str(LIVE), build=root.name, trial=trial, stage=stage, candidate=info['candidate'],
                mode=result['mode'], traces=result['replay']['traces'], gpu_started=False)


def compact(report):
    if 'decisions' not in report:
        return report
    summary = {k: report[k] for k in ('build', 'missing', 'eligible')}
    for kind, stats in report['decisions'].items():
        summary[kind] = {k: stats[k] for k in ('pairs', 'wins', 'ties', 'losses', 'base_local',
                      'test_local', 'delta', 'ci95', 'by_seed_round', 'active_pairs', 'pass_gate', 'problems')}
    return summary


def main(args):
    if args.action == 'test':
        subprocess.run([AGENT, '-B', '-m', 'unittest', 'workbench.test_flow', 'workbench.test_offline',
                        'workbench.test_protocol', 'workbench.test_batch', 'workbench.test_diagnostics',
                        'workbench.test_experiment'],
                       check=True, stdout=sys.stderr)
        return dict(tests='passed')
    if args.action == 'check':
        return offline()
    if args.action == 'upstream':
        return upstream.download(cloud.client())
    if args.action == 'prepare':
        return prepare(args.stage, args.trial)
    if args.action in ('remote', 'fetch') or (args.action == 'batch' and args.run):
        require(cloud.LAB_ID is not None, 'Connect your private Kaggle notebook in .playtrace.json')
    if args.action == 'remote':
        require(not getattr(args, 'stage', None) or getattr(args, 'build', None),
                'Use --stage with --build')
        if not getattr(args, 'progress', False):
            require(not getattr(args, 'build', None), 'Use --build with --progress')
            return dict(lab=cloud.LAB, state=cloud.status(cloud.client(), cloud.LAB))
    source = None
    if args.action in ('fetch', 'diagnose', 'remote') and args.build:
        require(re.fullmatch('[a-f0-9]{20}', args.build), 'Invalid build')
        source = RUNS / args.build / (args.stage or 'screen') / 'lab.ipynb'
    root, stage, panel, doc = current(source)
    if args.action == 'remote':
        from .progress import sample
        if not (root / stage / 'receipt.json').is_file():
            return cloud.pending_status(root, stage)
        ref = cloud.batch_ref(root, stage)
        api = cloud.client()
        state = cloud.status(api, ref)
        jobs = [job for phase in panel.PHASES if phase.startswith(stage) for job in panel.schedule(phase)]
        return dict(ref=ref, state=state, build=root.name, stage=stage,
                    log=sample(api, ref, state, root.name, stage, jobs))
    if args.action == 'diagnose':
        return diagnostics.analyze(root, panel, review(root, panel), args.stage or stage)
    if args.action == 'collect':
        files = attachments(doc) if args.folder is None else (
            (p.stem, p.read_bytes()) for p in sorted(args.folder.glob(stage + '*.zip')))
        files = list(files)
        require(files, 'No result ZIPs. Save the evaluated notebook or supply the folder containing ZIPs.')
        return compact(record(root, stage, panel, files))
    if args.action == 'fetch':
        return compact(cloud.fetch(root, stage, panel))
    progress = review(root, panel)
    info = read(root / 'identity.json')
    if args.action == 'status':
        receipt = (root / stage / 'receipt.json').exists()
        return dict(compact(progress), trial=info['trial'], stage=stage, outputs=len(list(attachments(doc))),
                    batch=cloud.batch_ref(root, stage) if receipt else None,
                    request_unconfirmed=not receipt and (root / stage / 'requested.json').is_file(),
                    verified=(root / stage / 'verified.json').is_file(),
                    current_source=assemble(info['trial'])[0] == info)
    identity, panel, release, payload, result = check(info['trial'])
    require(identity == info and sources(render(info, payload, stage)) == sources(doc),
            'Source changed. Run prepare first.')
    permit(stage, progress)
    if args.action == 'save':
        return cloud.quicksave(root, stage, doc)
    if args.action == 'batch':
        require(not list(attachments(doc)), 'Collect current results first')
        return cloud.batch(root, stage, doc, args.run)
    return dict(tag=freeze(root, info, panel, release, payload, render), submission=False)


def cli():
    parser = argparse.ArgumentParser(description='GGA 私有实验工作台，所有命令均不会正式提交比赛')
    modes = parser.add_subparsers(dest='action', required=True)
    modes.add_parser('check', help='离线回放当前源码')
    modes.add_parser('upstream', help='下载并校验指定版本的公开上游代码')
    modes.add_parser('test', help='运行工作流和策略回归测试')
    prep = modes.add_parser('prepare', help='本地验证并更新固定 Notebook')
    prep.add_argument('stage', choices=STAGES, nargs='?', default='screen')
    prep.add_argument('--trial', default='main', help='独立复测编号')
    modes.add_parser('status', help='显示已归档进度及当前源码状态')
    diagnose = modes.add_parser('diagnose', help='按动作生效帧核对时长和干预，保留原始评分规则')
    diagnose.add_argument('--build', help='分析已归档的构建编号')
    diagnose.add_argument('--stage', choices=STAGES, help='默认使用当前阶段，指定构建后默认初筛')
    collect = modes.add_parser('collect', help='校验并归档 Notebook 或目录里的结果')
    collect.add_argument('folder', nargs='?', type=Path)
    modes.add_parser('save', help='仅私有快存到 Kaggle，不启动 GPU')
    remote = modes.add_parser('remote', help='只读检查实验 Notebook 的批处理状态')
    remote.add_argument('--progress', action='store_true', help='按回执查看模型启动与已记录局数')
    remote.add_argument('--build', help='配合 --progress 查看指定构建')
    remote.add_argument('--stage', choices=STAGES, help='配合 --build 指定阶段，默认初筛')
    batch = modes.add_parser('batch', help='预览私有后台评测')
    batch.add_argument('--run', action='store_true', help='实际启动一次 Kaggle GPU 实验，会消耗配额')
    fetch = modes.add_parser('fetch', help='按已记录的 Kaggle 版本号取回评测结果')
    fetch.add_argument('--wait', type=int, default=0, metavar='MINUTES', help='在本地限时等待并取回同一批次')
    fetch.add_argument('--build', help='指定之前排队的构建编号')
    fetch.add_argument('--stage', choices=STAGES, default='screen', help='搭配 --build 指定阶段')
    modes.add_parser('freeze', help='全阶段通过后写入本地台账')
    args = parser.parse_args()
    require(__debug__, 'Python assertions required')
    RUNS.mkdir(parents=True, exist_ok=True)
    if args.action == 'fetch' and args.wait:
        require(0 < args.wait <= 720, 'Wait must be 1–720 minutes')
        if not args.build:
            root, args.stage, _, _ = current()
            args.build = root.name
    with contextlib.redirect_stdout(sys.stderr):
        result = monitor(args, getattr(args, 'wait', 0) * 60)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def monitor(args, seconds):
    if getattr(args, 'action', None) == 'remote':
        return main(args)
    deadline = time.monotonic() + seconds
    last = None
    confirmed = None
    misses = 0
    while True:
        unavailable = None
        with (RUNS / '.lock').open('a') as lock:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    left = deadline - time.monotonic()
                    if getattr(args, 'action', None) != 'fetch' or left <= 0:
                        raise
                    time.sleep(min(1., left))
            if confirmed:
                require(cloud.batch_ref(RUNS / args.build, args.stage) == confirmed, 'Batch receipt changed while waiting')
            try:
                result = main(args)
            except cloud.StatusUnavailable as exc:
                if not confirmed or confirmed != exc.ref or misses >= 2:
                    raise
                unavailable = exc
        remaining = deadline - time.monotonic()
        if unavailable:
            if remaining <= 45:
                raise unavailable
            misses += 1
            print(confirmed, 'status unavailable, checking again in 45 seconds', file=sys.stderr, flush=True)
            time.sleep(45)
            if time.monotonic() >= deadline:
                raise unavailable
            continue
        misses = 0
        state = result.get('state')
        if remaining <= 0 or state not in ('QUEUED', 'RUNNING', 'NEW_SCRIPT', 'CANCEL_REQUESTED'):
            return result
        if getattr(args, 'action', None) == 'fetch' and getattr(args, 'build', None):
            confirmed = result['ref']
        if state != last:
            print(result['ref'], state, file=sys.stderr, flush=True)
            last = state
        time.sleep(min(45, remaining))


def error_text(exc):
    return re.sub(r'https?://\S+|/kf/\S+', '[URL omitted]', str(exc), flags=re.I)


if __name__ == '__main__':
    try:
        cli()
    except (ValueError, OSError, KeyError, zipfile.BadZipFile, subprocess.CalledProcessError) as exc:
        sys.exit('GGA stopped: ' + error_text(exc))
