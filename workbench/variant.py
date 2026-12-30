from pathlib import Path

LEGACY = ('recall', 'agent', 'policy', 'navigation', 'link_guard')
SINGLE = ('strategy',)
PARTS = SINGLE if (Path(__file__).parent / 'src/strategy.py').is_file() else LEGACY


def agent_name(parts):
    return 'ExperimentAgent' if tuple(parts) == SINGLE else 'LinkRecallAgent'


def scoring(source, version, parts):
    source = source.replace("TEST='v662'", f'TEST={version!r}')
    if tuple(parts) == SINGLE:
        source = source.replace("ACTIONS={'recall','navigation','link'}", "ACTIONS={'decision'}")
    return source


def benchmark(source, parts):
    return source.replace('TEST:LinkRecallAgent', 'TEST:' + agent_name(parts))
