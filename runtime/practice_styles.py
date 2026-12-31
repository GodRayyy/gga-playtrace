import hashlib
import shutil
import tempfile
from pathlib import Path


PRACTICE_STYLES={
    'rogue_reversal':(
        '17b91b7a9962f91874e982da6c4f37a38e66f32ffb69622d7e4b07e97326927c',
        '2d6f09db859aa12062dd38c65d5eba4235cf31979b619d114f0e5b34c2c41f7c'
    )
}


def practice_layout(harness,src,key):
    if key not in PRACTICE_STYLES:
        return src
    root=Path(harness).resolve()
    source=Path(src).resolve()
    if (not (root/'lab.ready').is_file() or root==source
            or source in root.parents or root in source.parents):
        raise RuntimeError('Expected separate practice harness and read-only inputs')
    index=source/'index.html'
    style=source/'css/game.css'
    required=source/'css/game.min.css'
    for p,digest in zip((index,style),PRACTICE_STYLES[key]):
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
            raise ValueError('Practice assets changed, check the stylesheet for '+key)
    if required.exists() or required.is_symlink() or b'css/game.min.css' not in index.read_bytes():
        raise ValueError('Review the practice HTML and CSS before applying the local fix')
    cache=root/'.practice-layout'
    if cache.is_symlink():
        raise ValueError('Expected a private layout directory')
    cache.mkdir(exist_ok=True)
    dest=cache/key
    if dest.is_symlink():
        raise ValueError('Expected a private game directory')
    if not dest.exists():
        if any(p.is_symlink() for p in source.rglob('*')):
            raise ValueError('Unexpected link inside the practice game')
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            copy=Path(tmp)/key
            shutil.copytree(source,copy)
            shutil.copyfile(copy/'css/game.css',copy/'css/game.min.css')
            copy.rename(dest)
    files={p.relative_to(source):p for p in source.rglob('*') if p.is_file()}
    files[Path('css/game.min.css')]=style
    current={p.relative_to(dest):p for p in dest.rglob('*') if p.is_file()}
    if (any(p.is_symlink() for p in dest.rglob('*')) or set(files)!=set(current)
            or any(s.read_bytes()!=current[k].read_bytes() for k,s in files.items())):
        raise ValueError('Practice assets differ from the verified source')
    return dest
