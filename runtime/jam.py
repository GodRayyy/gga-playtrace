import ast,hashlib,json
from pathlib import Path

JAM=('glitched_15','roads','bridge_the_gap','cat_out','pulse','unicorn_castle_defense','rogue_reversal','lost_parents')
JAM_CODE='d572e1dbb0b5605fd312cecfb4180635c8fdc9f3782b4b6b82114d5aef2d36a1'
JAM_REG='a55cb7835c967495d3cda169749455651034f631c9785e1c1feaef50f4c9d7d4'

def jam_files(folder):
    d=Path(folder)/'data/extra_games'
    raw=(d/'games_extra.json').read_bytes()
    script=(Path(folder)/'tools/extra_games.py').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==JAM_REG and hashlib.sha256(script).hexdigest()==JAM_CODE
    registry=json.loads(raw)
    hooks={}
    for node in ast.parse(script).body:
        if not isinstance(node,ast.Expr) or not isinstance(node.value,ast.Call):
            continue
        call=node.value
        if not isinstance(call.func,ast.Name) or call.func.id!='_reader':
            continue
        name=ast.literal_eval(call.args[0])
        if name not in JAM:
            continue
        path=ast.literal_eval(call.args[1])
        body=call.args[2]
        if isinstance(body,ast.JoinedStr):
            tokens=[]
            for part in body.values:
                if isinstance(part,ast.FormattedValue):
                    assert part.value.id=='_PLAY'
                    tokens.append("state: 'playing'")
                else:
                    tokens.append(ast.literal_eval(part))
            js=''.join(tokens)
        else:
            js=ast.literal_eval(body)
        fields={kw.arg:ast.literal_eval(kw.value) for kw in call.keywords}
        assert set(fields)<= {'replace'} and name not in hooks
        assert Path(path).parts[:2]==Path(registry['games'][name]['entry']).parts[:2]
        hooks[name]=(path,js,fields.get('replace',()))
    assert set(hooks)==set(JAM)
    return registry,hooks

def install_jam(harness,folder,pins):
    from gga.readers import READERS
    from gga.state import Hook,Reader,instrument,reader_js
    registry,hooks=jam_files(folder)
    dest=harness/'games.json'
    saved=json.loads(dest.read_text())
    for key in JAM:
        row=registry['games'][key]
        assert not row.get('trivial')
        path,js,changes=hooks[key]
        genre,slug=Path(path).parts[:2]
        link=harness/'assets'/genre/slug
        link.parent.mkdir(exist_ok=True)
        src=Path(folder)/'data/extra_games'/genre/slug
        if not link.exists():
            link.symlink_to(src,target_is_directory=True)
        assert link.resolve()==src.resolve() and (harness/'assets'/row['entry']).is_file()
        reader=Reader(key,(Hook(path,pins[key],replace=changes,append=reader_js(js)),))
        instrument(reader,harness/'assets')
        READERS[key]=reader
        saved['games'][key]={**row,'published':False,'viewport':row.get('viewport',registry['default_viewport'])}
    dest.write_text(json.dumps(saved))

JAM_PINS={'bridge_the_gap': '517e8042dc2da7010cc81f864af8edd3bfc5860d489fb82821a6ce6c03cc43f3', 'roads': '482b214037c2d7ef508bd6bc9388c54c7c47e4b8c717733c64d3ed7632091f85', 'cat_out': '6ed7c076d27a13570b3ba3c417e53c8bf46bf5b96c6e2bc6de5a42a065f3a0bf', 'glitched_15': 'e8035bdd10171622187f1128ab1236b2b76d4daf98b14ef4376516fb2dbba03f', 'unicorn_castle_defense': 'bd2b57bf605fb86cb8907ca1d4e00bb9b29af30a2ff477b4f3a7d7f14c1df38b', 'lost_parents': 'da2d6c4e9c90a1326d7791e6a5e060cc05ca5d1ff019b80184844018565139a6', 'rogue_reversal': 'a4db43a61c5d20fa844f7f42d7d9385e04f97ffabb52db8a01a1574ae0eeedba', 'pulse': '89ddea418e94faf206afcd7eefb34c16c49c0b854c5176a5b676043f438b2028'}
install_jam(harness,next(root.rglob('games_extra.json')).parents[2],JAM_PINS)
