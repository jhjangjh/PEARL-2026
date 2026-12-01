"""PEARL rewards (ms-swift GRPO external plugin).

    R = 0.10 R_format + 0.35 R_acc + 0.40 R_state + 0.15 R_faith          (override: PEARL_REWARD_WEIGHTS)

R_format  0.5 for <thinking>/<answer> tags + 0.4 for a parsable <state> block + 0.1 for a well-typed answer
R_acc     1 if the <answer> matches the dataset answer (normalised exact match)
R_state   slot-wise agreement of the <state> block with the simulator state (pearl/state.py), weights
          objects F1 0.15 | speed@start/end 0.25 | trend 0.15 | collision-pair F1 (+-0.3 s) 0.15 | event F1 (+-0.5 s) 0.10
          | property 0.15 | future speed 0.10 | future-collision F1 (+-0.5 s) 0.10,
          renormalised over the slots present in the ground truth
R_faith   1 if a frozen, text-only verifier (the SFT model served with vLLM) given only the policy's <state> block and
          the question reaches the policy's answer (PEARL_VERIFIER_URL, PEARL_VERIFIER_MODEL)

Registered reward names (--reward_funcs): pearl_format pearl_acc pearl_state pearl_faith
Dataset column used: solution = [{'answer': ..., 'answer_kind': 'yesno' | 'open', 'state': {...}}]
"""
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # ms-swift loads this file by path
from pearl.prompts import FAITH_SYSTEM  # noqa: E402
from pearl.text import norm_text  # noqa: E402

WEIGHTS = {'format': 0.10, 'acc': 0.35, 'state': 0.40, 'faith': 0.15}
for _kv in os.environ.get('PEARL_REWARD_WEIGHTS', '').split(','):
    if '=' in _kv:
        _k, _v = _kv.split('=')
        WEIGHTS[_k.strip()] = float(_v)

COLORS = ('gray', 'red', 'blue', 'green', 'brown', 'purple', 'cyan', 'yellow')
SHAPES = ('airliner', 'articulated', 'chopper', 'cruiser', 'dirtbike', 'double', 'fighter', 'jet', 'minivan',
          'mountain', 'school', 'scooter', 'sedan', 'suv', 'tandem', 'truck', 'utility', 'wagon',  # DynSuperCLEVR
          'cube', 'sphere', 'cylinder')  # ComPhy
MATERIALS = ('metal', 'rubber')  # ComPhy objects are "<color> <material> <shape>"; the material is part of the key
SPEED_SYN = {'static': 'static', 'stationary': 'static', 'still': 'static', 'notmoving': 'static', 'stopped': 'static',
             'slow': 'slow', 'slowly': 'slow', 'movingslowly': 'slow', 'moderate': 'slow',
             'fast': 'fast', 'movingfast': 'fast', 'quick': 'fast', 'rapid': 'fast'}
TREND_SYN = {'speedingup': 'speeding up', 'accelerating': 'speeding up', 'acceleration': 'speeding up',
             'slowingdown': 'slowing down', 'decelerating': 'slowing down', 'deceleration': 'slowing down',
             'steady': 'steady', 'constant': 'steady', 'uniform': 'steady', 'same': 'steady', 'unchanged': 'steady',
             'static': 'static', 'stationary': 'static', 'notmoving': 'static', 'still': 'static'}
PROP_SYN = {'heavy': 'heavy', 'heavier': 'heavy', 'massive': 'heavy', 'highmass': 'heavy',
            'light': 'light', 'lighter': 'light', 'lightweight': 'light', 'lowmass': 'light',
            'charged': 'charged', 'positive': 'charged', 'negative': 'charged', 'positivelycharged': 'charged',
            'negativelycharged': 'charged', 'neutral': 'neutral', 'uncharged': 'neutral', 'nocharge': 'neutral',
            'notcharged': 'neutral'}
SLOT_WEIGHTS = {'objects': 0.15, 'speed': 0.25, 'trend': 0.15, 'collisions': 0.15, 'events': 0.10,
                'property': 0.15, 'future_speed': 0.10, 'future_collisions': 0.10}


# ------------------------------------------------------------------------------------------------- parsing
def obj_key(name):
    """'red double-decker bus #2' -> ('red', 'double', '2'): colour + canonical shape (+ duplicate tag)."""
    n = name.lower()
    tag = re.search(r'#\s*(\d+)', n)
    t = norm_text(re.sub(r'#\s*\d+', '', n))
    color = next((c for c in COLORS if c in t), None)
    shape = next((sh for sh in sorted(SHAPES, key=len, reverse=True) if sh in t), None)
    if shape is None:  # unknown object type: exact normalised name
        return (color or '', t, tag.group(1) if tag else None)
    material = next((m for m in MATERIALS if m in t), None)
    if material:
        shape = f'{material} {shape}'
    return (color, shape, tag.group(1) if tag else None)


def _pk(name):  # (colour, shape) key used for pairs, events and the inventory; unknown parts -> ''
    c, sh, _ = obj_key(name)
    return (c or '', sh or '')


def canon(d, syn, multi=False):
    """{object key: canonical value}; multi=True keeps a set of values ("heavy, charged")."""
    out = {}
    for k, v in d.items():
        key = obj_key(k)
        if not key[1]:
            continue
        if multi:
            vals = {syn[norm_text(x)] for x in re.split(r'[,+/&]| and ', v) if norm_text(x) in syn}
            if vals:
                out[key] = vals
        else:
            val = syn.get(norm_text(v), None)
            if val:
                out[key] = val
    return out


def parse_state(completion):
    m = re.search(r'<state>(.*?)</state>', completion, re.DOTALL | re.IGNORECASE)
    if not m:
        return None
    st = {'speed_start': {}, 'speed_end': {}, 'trend': {}, 'collisions': [], 'property': {},
          'objects': None, 'events': [], 'future_speed': {}, 'future_collisions': []}
    for line in m.group(1).splitlines():
        if ':' not in line:
            continue
        key, val = line.split(':', 1)
        key, val = key.strip().lower(), val.strip()
        if key in ('speed@start', 'speed@end', 'trend', 'property'):
            d = st[{'speed@start': 'speed_start', 'speed@end': 'speed_end', 'trend': 'trend', 'property': 'property'}[key]]
            for part in val.split(';'):
                if '=' in part:
                    k, v = part.split('=', 1)
                    d[k.strip().lower()] = v.strip().lower()
        elif key == 'collisions':
            for a, b, t in re.findall(r'\(([^,()]+),([^,()]+)\)\s*@\s*([\d.]+)\s*s?', val):
                st['collisions'].append((a.strip().lower(), b.strip().lower(), float(t)))
        elif key == 'objects':
            st['objects'] = [x.strip().lower() for x in val.split(';') if x.strip() and x.strip().lower() != 'none']
        elif key == 'events':
            for name, kind, t in re.findall(r'([^;@]+?)\s+(enters|exits|enter|exit|appears|disappears|leaves)\s*@\s*([\d.]+)\s*s?', val, re.I):
                k = 'enters' if kind.lower() in ('enters', 'enter', 'appears') else 'exits'
                st['events'].append((name.strip().lower(), k, float(t)))
        elif key.startswith('future') and 'speed' in key:
            for part in val.split(';'):
                if '=' in part:
                    k, v = part.split('=', 1)
                    st['future_speed'][k.strip().lower()] = v.strip().lower()
        elif key.startswith('future') and 'collision' in key:
            for a, b, t in re.findall(r'\(([^,()]+),([^,()]+)\)\s*@\s*([\d.]+)\s*s?', val):
                st['future_collisions'].append((a.strip().lower(), b.strip().lower(), float(t)))
    return st


def answer_of(completion):
    m = re.search(r'<answer>(.*?)</answer>', completion, re.DOTALL | re.IGNORECASE)
    return (m.group(1) if m else '').strip()


def state_text(completion):
    m = re.search(r'<state>.*?</state>', completion, re.DOTALL | re.IGNORECASE)
    return m.group(0) if m else None


# ------------------------------------------------------------------------------------------------- scores
def _f1(tp, n_pred, n_gt):
    prec = tp / n_pred if n_pred else 0.0
    rec = tp / n_gt if n_gt else 0.0
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def _match_f1(pred, gt, same, tol):
    """Greedy one-to-one matching of (key, time) items within +-tol seconds; F1 (1.0 when both are empty)."""
    if not gt and not pred:
        return 1.0
    used, tp = set(), 0
    for p in pred:
        for j, g in enumerate(gt):
            if j not in used and same(p, g) and abs(g[-1] - p[-1]) <= tol:
                used.add(j)
                tp += 1
                break
    return _f1(tp, len(pred), len(gt))


def state_score(st, target):
    """[0, 1]: weighted slot agreement, renormalised over the slots present in the target."""
    if st is None:
        return 0.0
    objs = target['objects']
    n = max(len(objs), 1)
    s0, s1 = canon(st['speed_start'], SPEED_SYN), canon(st['speed_end'], SPEED_SYN)
    trd = canon(st['trend'], TREND_SYN)

    def lookup(d, name):  # exact (colour, shape, #tag) first, then (colour, shape) when the target has no duplicate
        k = obj_key(name)
        return d.get(k) if k in d else (d.get((k[0], k[1], None)) if k[2] is None else None)

    parts = {'speed': sum((lookup(s0, o['name']) == o['speed'][0]) + (lookup(s1, o['name']) == o['speed'][2])
                          for o in objs) / (2 * n),
             'trend': sum(lookup(trd, o['name']) == o['trend'] for o in objs) / n}
    pairs = lambda cols: [(tuple(sorted(_pk(x) for x in c['pair'])), c['t']) for c in cols]  # noqa: E731
    pred_pairs = lambda cols: [(tuple(sorted((_pk(a), _pk(b)))), t) for a, b, t in cols if _pk(a)[1] and _pk(b)[1]]  # noqa: E731
    same_pair = lambda p, g: p[0] == g[0]  # noqa: E731
    parts['collisions'] = _match_f1(pred_pairs(st['collisions']), pairs(target['collisions']), same_pair, 0.3)

    gt_set = {_pk(o['name']) for o in objs}
    if st.get('objects') is None:
        parts['objects'] = 0.0
    else:
        pr_set = {_pk(x) for x in st['objects'] if _pk(x)[1]}
        parts['objects'] = (2 * len(gt_set & pr_set) / (len(gt_set) + len(pr_set))) if (gt_set or pr_set) else 1.0

    gt_ev = [(_pk(e['name']), e['kind'], e['t']) for e in target.get('events', [])]
    pr_ev = [(_pk(nm), k, t) for nm, k, t in st['events'] if _pk(nm)[1]]
    parts['events'] = _match_f1(pr_ev, gt_ev, lambda p, g: p[0] == g[0] and p[1] == g[1], 0.5)

    w = {k: SLOT_WEIGHTS[k] for k in ('objects', 'speed', 'trend', 'collisions', 'events')}
    pobjs = [o for o in objs if o.get('property')]
    if pobjs:
        pd = canon(st.get('property', {}), PROP_SYN, multi=True)

        def prop_score(o):
            gt = set(o['property'])
            return len(gt & (lookup(pd, o['name']) or set())) / len(gt)
        parts['property'] = sum(prop_score(o) for o in pobjs) / len(pobjs)
        w['property'] = SLOT_WEIGHTS['property']
    if 'future' in target:
        fut = target['future']
        fs = canon(st['future_speed'], SPEED_SYN)
        parts['future_speed'] = (sum(lookup(fs, nm) == c for nm, c in fut['speed'].items()) / len(fut['speed'])
                                 if fut['speed'] else 1.0)
        parts['future_collisions'] = _match_f1(pred_pairs(st['future_collisions']), pairs(fut['collisions']),
                                               same_pair, 0.5)
        w['future_speed'] = SLOT_WEIGHTS['future_speed']
        w['future_collisions'] = SLOT_WEIGHTS['future_collisions']
    return sum(w[k] * parts[k] for k in w) / sum(w.values())


def typed_ok(ans, kind):
    a = norm_text(ans)
    return bool(a) and (a in ('yes', 'no') if kind == 'yesno' else a not in ('yes', 'no'))


def format_score(completion, kind):
    has_think = bool(re.search(r'<thinking>.*?</thinking>', completion, re.DOTALL))
    has_ans = bool(re.search(r'<answer>.*?</answer>', completion, re.DOTALL))
    s = 0.5 if (has_think and has_ans) else 0.0
    st = parse_state(completion)
    if st is not None and (st['speed_start'] or st['speed_end'] or st['trend'] or st['collisions']):
        s += 0.4
    if has_ans and typed_ok(answer_of(completion), kind):
        s += 0.1
    return s


def acc_score(completion, answer):
    return 1.0 if norm_text(answer_of(completion)) == norm_text(str(answer)) else 0.0


def _sol(solution):
    return solution[0] if isinstance(solution, list) else solution


def scores(completion, sol):
    """(format, acc, state), each in [0, 1], unweighted."""
    sol = _sol(sol)
    kind = sol.get('answer_kind', 'open')
    return format_score(completion, kind), acc_score(completion, sol['answer']), state_score(parse_state(completion), sol['state'])


# --------------------------------------------------------------------------------------------- faithfulness
def question_of(messages):
    """The user question of a training row (video placeholders and the reference-video prefix removed)."""
    user = next((m['content'] for m in messages if m.get('role') == 'user'), '')
    if isinstance(user, list):
        user = ' '.join(x.get('text', '') for x in user if isinstance(x, dict))
    user = user.replace('<video>', '').replace('Reference videos showing the same objects:', '').replace('Target video:', '')
    lines = [l.strip() for l in user.splitlines() if l.strip() and not l.strip().startswith('Output the thinking process')]
    return '\n'.join(lines)


def faith_answers(states, questions, url, model, timeout=60):
    """State-only answers from the verifier (vLLM OpenAI-compatible server); None on failure."""
    import json
    from concurrent.futures import ThreadPoolExecutor
    from urllib import request

    def one(args):
        st, q = args
        if not st:
            return None
        body = json.dumps({'model': model, 'temperature': 0, 'max_tokens': 48, 'messages': [
            {'role': 'system', 'content': FAITH_SYSTEM},
            {'role': 'user', 'content': f'State description:\n{st}\n\nQuestion:\n{q}'}]}).encode()
        try:
            req = request.Request(url.rstrip('/') + '/v1/chat/completions', data=body,
                                  headers={'Content-Type': 'application/json'})
            with request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())['choices'][0]['message']['content']
        except Exception as e:  # noqa: BLE001 - a verifier hiccup must not crash training
            print(f'[pearl_faith] verifier call failed: {e}', flush=True)
            return None
    with ThreadPoolExecutor(16) as ex:
        return list(ex.map(one, zip(states, questions)))


def faith_score(completion, verifier_answer):
    if verifier_answer is None:
        return 0.0
    a, b = answer_of(completion), answer_of(verifier_answer) or verifier_answer.strip()
    return 1.0 if norm_text(a) and norm_text(a) == norm_text(b) else 0.0


# ----------------------------------------------------------------------------------------- ms-swift plugin
try:
    from swift.rewards.orm import ORM, orms  # ms-swift >= 4.x

    class PearlFormatReward(ORM):
        def __call__(self, completions, solution, **kwargs):
            return [WEIGHTS['format'] * format_score(c, _sol(s).get('answer_kind', 'open'))
                    for c, s in zip(completions, solution)]

    class PearlAccReward(ORM):
        def __call__(self, completions, solution, **kwargs):
            return [WEIGHTS['acc'] * acc_score(c, _sol(s)['answer']) for c, s in zip(completions, solution)]

    class PearlStateReward(ORM):
        def __call__(self, completions, solution, **kwargs):
            return [WEIGHTS['state'] * state_score(parse_state(c), _sol(s)['state'])
                    for c, s in zip(completions, solution)]

    class PearlFaithReward(ORM):
        def __call__(self, completions, solution, messages=None, **kwargs):
            url = os.environ.get('PEARL_VERIFIER_URL', 'http://127.0.0.1:8010')
            model = os.environ.get('PEARL_VERIFIER_MODEL', 'verifier')
            qs = [question_of(m) for m in (messages or [[]] * len(completions))]
            va = faith_answers([state_text(c) for c in completions], qs, url, model)
            return [WEIGHTS['faith'] * faith_score(c, v) for c, v in zip(completions, va)]

    orms['pearl_format'] = PearlFormatReward
    orms['pearl_acc'] = PearlAccReward
    orms['pearl_state'] = PearlStateReward
    orms['pearl_faith'] = PearlFaithReward
except ImportError:  # importable without ms-swift (data tools, tests)
    pass
