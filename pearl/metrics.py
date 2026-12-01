"""Scoring (identical answer parsing for every model).

yesno -> first 'yes'/'no' (also 'true'/'false') token of the <answer> span
open  -> normalised exact match (pearl.text.norm_text)
ComPhy also reports the paper's per-question accuracy (all options of a multiple-choice question correct); it is only
meaningful when every option of a question was evaluated (not on the --limit subset).
"""
import collections
import re

from .text import norm_text


def final_answer(raw):
    """The <answer> span; a response cut off inside <thinking> counts as unparsed."""
    m = re.search(r'<answer>(.*?)(</answer>|$)', raw, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1)
    for close, open_ in (('</thinking>', '<thinking>'), ('</think>', '<think>')):
        if close in raw:
            tail = raw.split(close)[-1]
            return '' if open_ in tail else tail
    return '' if ('<think>' in raw or '<thinking>' in raw) else raw


def parse(raw, kind):
    raw = final_answer(raw)
    if not raw.strip():
        return None
    t = raw.strip().lower()
    if kind == 'yesno':
        m = re.search(r'\b(yes|no|true|false)\b', t)
        return {'true': 'yes', 'false': 'no'}.get(m.group(1), m.group(1)) if m else None
    return norm_text(t)


def judge(r):
    pred = parse(r['raw'], r['answer_kind'])
    return pred, pred == (r['answer'] if r['answer_kind'] != 'open' else norm_text(r['answer']))


def acc(rows):
    return round(100 * sum(r['correct'] for r in rows) / len(rows), 2) if rows else None


def breakdown(rows, key):
    groups = collections.defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    return {k: {'acc': acc(v), 'n': len(v)} for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1]))}


def score(dataset, rows):
    for r in rows:
        r['pred'], r['correct'] = judge(r)
    res = {'n_items': len(rows), 'unparsed': sum(r['pred'] is None for r in rows), 'overall_item_acc': acc(rows)}
    res['by_qtype'] = {k: v for k, v in breakdown(rows, lambda r: r['meta']['qtype']).items()}
    if dataset == 'ComPhy':
        fact = [r for r in rows if r['meta']['qtype'] == 'factual']
        per_q = collections.defaultdict(list)
        for r in rows:
            if r['meta']['qtype'] != 'factual':
                per_q[(r['meta']['qtype'], r['meta']['question_key'])].append(r['correct'])
        for qt in ('predictive', 'counterfactual'):
            qs = [all(v) for (t, _), v in per_q.items() if t == qt]
            res.setdefault('per_question_acc', {})[qt] = round(100 * sum(qs) / len(qs), 2) if qs else None
        res['by_factual_family'] = breakdown(fact, lambda r: r['meta']['family'])
    else:
        res['by_final_op'] = breakdown(rows, lambda r: r['meta']['final_op'])
    yn = [r for r in rows if r['answer_kind'] == 'yesno']
    if yn:
        res['yes_rate'] = {'pred': acc([{'correct': r['pred'] == 'yes'} for r in yn]),
                           'ground_truth': acc([{'correct': r['answer'] == 'yes'} for r in yn])}
    return res
