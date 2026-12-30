import zipfile
import json
from itertools import product


def replay(ns,paths):
    traces=decisions=0
    for path in paths:
        with zipfile.ZipFile(path)as z:
            for file in sorted(n for n in z.namelist()if n.endswith('/trace.json')):
                trace=json.loads(z.read(file))
                traces+=1
                decisions+=len(trace)
    if paths:
        assert (traces,decisions)==(48,16135)
    cases=0
    for button,drag,scroll,hold,other in product(('Click','Right click'),(False,True),(False,True),
                                               (False,True),('','Press 1.','WASD.','Arrow keys.','Type text.')):
        controls=[button+' your mouse.']
        if drag:
            controls.append('Drag to draw.')
        if scroll:
            controls.append('Scroll the wheel.')
        if hold:
            controls.append('Hold the mouse to aim.')
        controls.append(other)
        choices=ns.gesture_set(dict(controls=' '.join(controls)))
        if other:
            assert not choices
        else:
            assert ('rclick'in choices)==button.startswith('Right')
            assert ('drag'in choices)==drag
            assert ('scroll'in choices)==scroll
            assert ('hold'in choices)==(hold or drag)
            assert all(ns.GESTURES[k]in ns.mouse_instructions(choices)for k in choices)
        cases+=1
    return dict(traces=traces,decisions=decisions,synthetic_cases=cases)
