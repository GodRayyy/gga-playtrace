import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

SAMPLES = ('asteroid_capitalist', 'blarglike', 'cavebots', 'off_line')
DEVELOP = ('g2048', 'black_hole_square', 'radius_raid', 'elematter', 'canvas_cruiser', 'progress_knight', 'space_huggers')
HOLDOUT = ('puttlab', 'zero_volt_x', 'klondike', 'canvas_td')
DIAGNOSTIC = ('a_dark_room', 'bounce_back', 'pulsegrid')
PACK_HASHES = {
    '__init__.py': 'e72f438195a58e8c90abac9d48c6a8b21c151201f450100eef06c84edc8676d3',
    'install.py': '3d7c212a5f72305f5a83e45232ed9595cbc7d7697ca3dd43b5443eab55b6d753',
    'readers.py': '129ddd06a74c801448bb978fb34adb2dd566771b5b5b5d4a1cd9537550960407',
    'readers.json': 'bcbd00abe69b49ca57bbea1be3d4fda66584a0b62d165daa31b83b0f606c5d77'
}

def prepare_games(harness, pack):
    harness, pack = Path(harness).resolve(), Path(pack).resolve()
    for name, expected in PACK_HASHES.items():
        if hashlib.sha256((pack / 'gga_practice' / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError('Practice pack version changed, review ' + name)
    if 'gga' in sys.modules:
        root = Path(sys.modules['gga'].__file__).resolve().parents[1]
        if (root / 'lab.ready').is_file() and os.environ.get('GGA_ROOT') == str(root):
            return root
        raise RuntimeError('Run the lab setup before importing gga in a fresh Python session')
    base = Path(tempfile.mkdtemp(prefix='gga-lab-'))
    minimal = base / 'original'
    minimal.mkdir()
    shutil.copytree(harness / 'gga', minimal / 'gga', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copyfile(harness / 'games.json', minimal / 'games.json')
    (minimal / 'assets').symlink_to(harness / 'assets', target_is_directory=True)
    sys.path.insert(0, str(pack))
    from gga_practice import install
    root = install(harness=minimal, target=base / 'combined', as_hidden=True)
    from gga.readers import READERS
    registry = json.loads((root / 'games.json').read_text())['games']
    expected = set(DEVELOP + HOLDOUT + DIAGNOSTIC)
    if not expected.issubset(READERS) or set(SAMPLES) & set(READERS):
        raise RuntimeError('Practice reader registration failed')
    for name in SAMPLES + DEVELOP + HOLDOUT + DIAGNOSTIC:
        if not (root / 'assets' / registry[name]['entry']).is_file():
            raise FileNotFoundError(name)
    (root / 'lab.ready').touch()
    return root
