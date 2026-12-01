"""Deterministic SFT targets: an observation paragraph generated from the state, the <state> block, the answer.

No model-generated text is used, so every physical statement in a target agrees with the simulator log. The answer
is the dataset's own train-split answer.
"""
from .prompts import COMPHY_VIDEO_PREFIX, TRAIN_SYSTEM_PROMPT, USER_SUFFIX

TREND_TXT = {'speeding up': 'speeds up over the clip', 'slowing down': 'slows down over the clip',
             'steady': 'keeps a steady speed', 'static': 'does not move'}
PROP_TXT = {'heavy': 'is heavy: it barely slows down and pushes other things hard',
            'light': 'is light: it is easily stopped or deflected',
            'charged': 'is charged: it attracts or repels other charged objects without touching them',
            'neutral': 'is neutral: it does not attract or repel other objects'}


def _pairs(cols):
    return '; '.join(f"({c['pair'][0]}, {c['pair'][1]})@{c['t']}s" for c in cols)


def state_block(st):
    objs = st['objects']
    lines = ['<state>',
             'objects: ' + '; '.join(o['name'] for o in objs),
             'speed@start: ' + '; '.join(f"{o['name']}={o['speed'][0]}" for o in objs),
             'speed@end: ' + '; '.join(f"{o['name']}={o['speed'][2]}" for o in objs),
             'trend: ' + '; '.join(f"{o['name']}={o['trend']}" for o in objs),
             'collisions: ' + (_pairs(st['collisions']) or 'none'),
             'events: ' + ('; '.join(f"{e['name']} {e['kind']}@{e['t']}s" for e in st.get('events', [])) or 'none')]
    if any(o.get('property') for o in objs):
        lines.append('property: ' + '; '.join(f"{o['name']}={', '.join(o['property'])}" for o in objs if o.get('property')))
    if 'future' in st:
        fut = st['future']
        lines.append('future speed(+1s): ' + ('; '.join(f'{n}={c}' for n, c in fut['speed'].items()) or 'none'))
        lines.append('future collisions(+1s): ' + (_pairs(fut['collisions']) or 'none'))
    lines.append('</state>')
    return '\n'.join(lines)


def completion(item):
    st = item['state']
    obs = []
    for o in st['objects']:
        if o['trend'] == 'static':
            obs.append(f"The {o['name']} stays still.")
        else:
            obs.append(f"The {o['name']} is {o['speed'][0]} at the start and {o['speed'][2]} at the end, "
                       f"so it {TREND_TXT[o['trend']]}.")
    for o in st['objects']:
        if o.get('property'):
            src = 'the reference videos' if item.get('videos') else 'the first part of the video'
            obs.append(f"From {src}, the {o['name']} " + ' and '.join(PROP_TXT[x] for x in o['property']) + '.')
    for e in st.get('events', []):
        obs.append(f"The {e['name']} {'enters the scene' if e['kind'] == 'enters' else 'leaves the scene'} at about {e['t']}s.")
    if 'future' in st:
        fut = st['future']
        if fut['speed']:
            obs.append('One second after the video ends, ' + ', '.join(f"the {n} will be {c}" for n, c in fut['speed'].items()) + '.')
        if fut['collisions']:
            obs.append('In that second, ' + '; '.join(f"the {c['pair'][0]} and the {c['pair'][1]} will touch at about {c['t']}s"
                                                      for c in fut['collisions']) + '.')
        else:
            obs.append('No new collision is expected in that second.')
    if st['collisions']:
        obs.append('Collisions: ' + '; '.join(f"the {c['pair'][0]} and the {c['pair'][1]} touch at about {c['t']}s"
                                              for c in st['collisions']) + '.')
    else:
        obs.append('No two objects collide in the clip.')
    return (f"<thinking>{' '.join(obs)}\n{state_block(st)}\nBased on these states, the answer is {item['answer']}."
            f"</thinking><answer>{item['answer']}</answer>")


def user_turn(item):
    prefix = COMPHY_VIDEO_PREFIX if item.get('videos') else '<video>'
    return f"{prefix}\n{item['question']}\n{item['hint']}\n{USER_SUFFIX}"


def videos_of(item):
    return item['videos'] if 'videos' in item else [item['clip']]


def sft_row(item, videos):
    return {'messages': [{'role': 'system', 'content': TRAIN_SYSTEM_PROMPT},
                         {'role': 'user', 'content': user_turn(item)},
                         {'role': 'assistant', 'content': completion(item)}],
            'videos': videos, 'id': item['id']}


def rl_row(item, videos):
    return {'messages': [{'role': 'system', 'content': TRAIN_SYSTEM_PROMPT},
                         {'role': 'user', 'content': user_turn(item)}],
            'videos': videos,
            'solution': [{'answer': item['answer'], 'answer_kind': item['answer_kind'], 'state': item['state']}],
            'id': item['id']}
