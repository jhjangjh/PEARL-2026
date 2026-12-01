"""Evaluation sets (official validation splits) and the frames shown to the model.

DynSuperCLEVR  1,155 questions (val scenes 1000-1099; super_clevr_1000 ships only 4 of 120 frames and is skipped).
               8 frames per video, uniformly sampled from the observation window of the paper: 120 frames (60 fps),
               or only the first 30 for predictive questions. The question keeps the paper's answer-choice list.
ComPhy         the official validation set (21,850 yes/no or open items: each multiple-choice option is one yes/no
               item); input = the 4 reference videos + the target video, 8 frames each (the paper's setting).

item = {'id', 'dataset', 'answer', 'answer_kind': 'yesno' | 'open',
        'content': [{'type': 'video', 'frames' | 'path', 'fps'?, 'nframes'} | {'type': 'text', 'text'}], 'meta'}
"""
import json
from pathlib import Path

import numpy as np

from .text import YESNO_HINT, hint_for, kind_of, norm_answer

NFRAMES = 8
DYN_INCOMPLETE_SCENES = {'super_clevr_1000'}
DYN_CHOICES = ('airliner, articulated bus, back, blue, brown, chopper motorcycle, cruiser, cyan, dirtbike, double bus, '
               'down, false, fighter aircraft, front, gray, green, jet, left, minivan, mountain bike, purple, red, '
               'right, school bus, scooter, sedan, suv, tandem bike, truck, true, up, utility bike, wagon, yellow')
DYN_CHOICE_TEXT = f'Choose the final answer from these choices: {DYN_CHOICES}.'


def dynsuperclevr(root, split='val'):
    root = Path(root)
    for qtype in ('factual', 'predictive', 'counterfactual'):
        qs = json.load(open(root / f'questions/{split}/questions_physics_{qtype}.json'))['questions']
        n_obs = 30 if qtype == 'predictive' else 120
        for i, q in enumerate(qs):
            if q['image_filename'] in DYN_INCOMPLETE_SCENES:
                continue
            scene = root / 'videos/frames' / q['image_filename']
            ans = norm_answer(q['answer'])
            video = {'type': 'video', 'frames': [str(scene / f'rgba_{t:05d}.png') for t in range(n_obs)], 'fps': 60,
                     'nframes': NFRAMES}
            yield {'id': f'{qtype}_{i}', 'dataset': 'DynSuperCLEVR', 'answer': ans, 'answer_kind': kind_of(ans),
                   'content': [video, {'type': 'text', 'text': f"{q['question']}\n{DYN_CHOICE_TEXT}"}],
                   'meta': {'qtype': qtype, 'final_op': q['program'][-1]['type'], 'question': q['question'],
                            'scene': q['image_filename']}}


def comphy(root, split='val'):
    root = Path(root)
    for scene in json.load(open(root / f'{split}.json')):
        sid = scene['scene_index']
        group = f'video_{sid // 1000 * 1000:05d}_{sid // 1000 * 1000 + 1000:05d}'
        refs = [{'type': 'video', 'path': str(root / f'reference/{group}/{sid:05d}/{k}.mp4'), 'nframes': NFRAMES}
                for k in range(4)]
        target = {'type': 'video', 'path': str(root / f'target/{group}/{sid:05d}.mp4'), 'nframes': NFRAMES}
        prefix = [{'type': 'text', 'text': 'Reference videos showing the same objects:'}, *refs,
                  {'type': 'text', 'text': 'Target video:'}, target]
        for q in scene['questions']:
            qid = f"{sid}_{q['question_id']}"
            if 'choices' not in q:
                ans = norm_answer(q['answer'])
                yield {'id': qid, 'dataset': 'ComPhy', 'answer': ans, 'answer_kind': kind_of(ans),
                       'content': [*prefix, {'type': 'text', 'text': f"{q['question']}\n{hint_for(ans)}"}],
                       'meta': {'qtype': 'factual', 'family': q['question_family'], 'question': q['question']}}
                continue
            qtype = q['question_type'].replace('_multiple_choice', '')
            for k, c in enumerate(q['choices']):  # positional ids: ComPhy reuses choice_id inside some questions
                text = f"{q['question']}\nStatement: {c['choice']}\nIs this statement correct? {YESNO_HINT}"
                yield {'id': f'{qid}_c{k}', 'dataset': 'ComPhy', 'answer': norm_answer(c['answer']),
                       'answer_kind': 'yesno', 'content': [*prefix, {'type': 'text', 'text': text}],
                       'meta': {'qtype': qtype, 'question_key': qid, 'question': q['question'], 'choice': c['choice']}}


LOADERS = {'DynSuperCLEVR': dynsuperclevr, 'ComPhy': comphy}


# ------------------------------------------------------------------------------------------------- frames
def frame_indices(total, n):
    if total <= n:
        return np.arange(total)
    return np.linspace(0, total - 1, n).round().astype(int)


def read_video(ele):
    """(PIL frames, frame indices, total frames, fps) of a video element, uniformly sampled."""
    import cv2
    from PIL import Image

    if 'frames' in ele:
        paths = ele['frames']
        idx = frame_indices(len(paths), ele['nframes'])
        return [Image.open(paths[i]).convert('RGB') for i in idx], idx, len(paths), float(ele['fps'])
    cap = cv2.VideoCapture(ele['path'])
    total, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 30.0
    idx = frame_indices(total, ele['nframes'])
    want, frames = set(idx.tolist()), []
    for i in range(int(idx.max()) + 1 if len(idx) else 0):  # sequential decode: seeking is unreliable
        ok, f = cap.read()
        if not ok:
            break
        if i in want:
            frames.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    cap.release()
    if not frames:
        raise RuntimeError('cannot decode ' + ele['path'])
    return frames, idx, total, float(fps)
