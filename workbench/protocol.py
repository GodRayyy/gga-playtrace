import ast
import inspect
import re

from . import build, session, upstream, variant


def _payload(statement, function, identifiers):
    call = statement.value if isinstance(statement, ast.Expr) else None
    build.require(isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                  and call.func.id == function and not call.keywords
                  and len(call.args) == len(identifiers) + 1, f'Invalid {function} call')
    for arg, expected in zip(call.args, identifiers):
        build.require(isinstance(arg, ast.Constant) and arg.value == expected, f'{function} identity mismatch')
    mapping = call.args[-1]
    build.require(isinstance(mapping, ast.Dict), f'Missing {function} code')
    payload = {}
    for key, value in zip(mapping.keys, mapping.values):
        build.require(isinstance(key, ast.Constant) and isinstance(key.value, str)
                      and isinstance(value, ast.Constant) and isinstance(value.value, str)
                      and key.value not in payload, f'Invalid {function} code')
        payload[key.value] = value.value
    return payload


def _arms(source):
    bindings = [node for node in ast.parse(source).body if isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == 'ARMS' for t in node.targets)]
    build.require(len(bindings) == 1, 'Ambiguous benchmark arms')
    return ast.dump(bindings[0])


def reviewed_panel(doc, info):
    try:
        source = build.sources(doc)
        build.require(list(source) == ['boot', 'evaluate'], 'Unexpected lab cells')
        meta = doc['metadata']['gga']
        build.require(meta['build'] == info['build'] and meta['stage'] in build.STAGES, 'Wrong experiment')
        build.require(re.fullmatch('[0-9a-f]{64}', info['candidate']), 'Invalid candidate hash')
        version = 'wb_' + info['candidate'][:12]
        build.require(version == info['version'], 'Wrong candidate arm')
        boot = ast.parse(source['boot']).body
        _payload(boot[-1], 'start_session', [info['runtime']])
        build.require(all(isinstance(n, ast.FunctionDef) for n in boot[:-1]), 'Unexpected boot code')
        gates = [ast.dump(n) for n in boot[:-1] if n.name == 'gated']
        trusted_gate = ast.parse(inspect.getsource(session.gated)).body[0]
        build.require(gates == [ast.dump(trusted_gate)], 'Gate changed')
        evaluation = ast.parse(source['evaluate']).body
        build.require(len(evaluation) == 1, 'Unexpected evaluation code')
        hot = _payload(evaluation[0], 'run_trial', [info['runtime'], info['build'], meta['stage']])
        parts = tuple(info.get('sources', variant.LEGACY))
        build.require(parts in (variant.LEGACY, variant.SINGLE), 'Unknown policy profile')
        if 'sources' in info:
            build.require(list(hot) == [*parts, 'design', 'benchmark'] and all(
                build.sha(hot[k]) == info['sources'][k] for k in parts), 'Candidate source drift')
        trusted = variant.scoring(upstream.script('design'), version, parts)
        build.require(ast.dump(ast.parse(hot['design'])) == ast.dump(ast.parse(trusted)),
                      'Scoring or schedule changed')
        build.require(_arms(hot['benchmark']) == _arms(variant.benchmark(upstream.script('benchmark'), parts)), 'Benchmark arms changed')
        panel = build.design_module(trusted)
        build.require(panel.BASE == 'v62' and panel.TEST == version and panel.METRIC == info['metric'],
                      'Baseline, candidate or metric mismatch')
        return panel
    except (KeyError, IndexError, SyntaxError, TypeError, ValueError, OSError) as exc:
        raise ValueError(f'Cannot verify the evaluation protocol. Restore the matching Git revision. {exc}') from exc
