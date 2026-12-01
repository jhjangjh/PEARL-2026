"""Training items from the official TRAIN splits: one item per question (ComPhy: per multiple-choice option),
with the clip(s) the model sees and the simulator ground-truth state (pearl/state.py).

  python tools/build_items.py dynsuperclevr --root $DYN_ROOT    --out $WORK/items/dynsuperclevr
  python tools/build_items.py comphy        --root $COMPHY_ROOT --out $WORK/items/comphy

Clips (written to <out>/clips, H.264):
  DynSuperCLEVR  16 frames of the full 120-frame video, or 8 frames of the first 30 frames for predictive questions,
                 uniformly sampled, 640x480, at real-time fps.
  ComPhy         each of the 4 reference videos and the target video as an 8-frame clip at real timing.
Items go to <out>/items.jsonl with clip paths relative to <out>. The validation splits are never touched.
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pearl.prompts import COMPHY_VIDEO_PREFIX  # noqa: E402
from pearl.state import COMPHY_FPS, DYN_FPS, comphy_state, dynsuperclevr_state  # noqa: E402
from pearl.text import OPEN_HINT, YESNO_HINT, kind_of, norm_answer  # noqa: E402


def to_h264(path):
    """Re-encode an OpenCV mp4v clip in place to H.264 (MPEG-4 part 2 clips can crash concurrent decoders)."""
    tmp = path.with_suffix('.h264tmp.mp4')
    cmd = ['ffmpeg', '-v', 'error', '-y', '-i', str(path), '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264',
           '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p', '-an', str(tmp)]
    if subprocess.run(cmd, stdin=subprocess.DEVNULL).returncode == 0 and tmp.exists() and tmp.stat().st_size:
        os.replace(tmp, path)
    else:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f'ffmpeg failed on {path}')


def write_frames(frames, fps, dst):
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()
    to_h264(dst)


# ----------------------------------------------------------------------------------------------- DynSuperCLEVR
DYN_HINT = {'yesno': YESNO_HINT, 'open': OPEN_HINT}


def dyn_clip(scene_dir, lo, hi, n, dst):
    if dst.exists():
        return
    idx = np.linspace(lo, hi - 1, n).round().astype(int)
    frames = [cv2.resize(cv2.imread(str(scene_dir / f'rgba_{t:05d}.png')), (640, 480), interpolation=cv2.INTER_AREA)
              for t in idx]
    write_frames(frames, n / ((hi - lo) / DYN_FPS), dst)


def build_dynsuperclevr(args):
    root, out = Path(args.root), Path(args.out)
    (out / 'clips').mkdir(parents=True, exist_ok=True)
    qs = [(t, q) for t in ('factual', 'predictive', 'counterfactual')
          for q in json.load(open(root / f'questions/train/questions_physics_{t}.json'))['questions']]
    window = lambda t: (0, 30) if t == 'predictive' else (0, 120)  # noqa: E731  (the paper's observation windows)
    windows = sorted({(q['image_index'], window(t)) for t, q in qs})
    print(f'{len(qs)} questions, {len(windows)} clips', flush=True)
    scene = lambda s: root / 'videos/frames' / f'super_clevr_{s}'  # noqa: E731
    clip = lambda s, lo, hi: Path('clips') / f'super_clevr_{s}_{lo}_{hi}.mp4'  # noqa: E731
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(lambda w: dyn_clip(scene(w[0]), *w[1], 8 if w[1][1] == 30 else 16, out / clip(w[0], *w[1])), windows))
    states = {}
    for s, (lo, hi) in windows:
        d = scene(s)
        states[(s, lo, hi)] = dynsuperclevr_state(json.load(open(d / 'metadata.json')),
                                                  json.load(open(d / 'events.json'))['collisions'], lo, hi)
    with open(out / 'items.jsonl', 'w') as f:
        for t, q in qs:
            lo, hi = window(t)
            ans = norm_answer(q['answer'])
            kind = kind_of(ans)
            f.write(json.dumps({
                'id': f"{t}_{q['image_index']}_{q['question_index']}", 'qtype': t,
                'final_op': q['program'][-1]['type'], 'scene': q['image_index'],
                'clip': str(clip(q['image_index'], lo, hi)), 'question': q['question'], 'hint': DYN_HINT[kind],
                'answer': ans, 'answer_kind': kind, 'state': states[(q['image_index'], lo, hi)]}) + '\n')
    print(f'{len(qs)} items -> {out / "items.jsonl"}', flush=True)


# ------------------------------------------------------------------------------------------------------ ComPhy
COMPHY_CLIP_FRAMES = 8
_ROOT = _OUT = None


def comphy_clip(src, dst):
    cap = cv2.VideoCapture(str(src))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if dst.exists():
        cap.release()
        return dst, n
    idx = set(np.linspace(0, n - 1, COMPHY_CLIP_FRAMES).round().astype(int).tolist())
    frames, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i in idx:
            frames.append(f)
        i += 1
    cap.release()
    if not frames:
        return None, n
    write_frames(frames, COMPHY_CLIP_FRAMES / (n / COMPHY_FPS), dst)
    return dst, n


def comphy_scene(scene):
    sid = scene['scene_index']
    g = f'video_{sid // 1000 * 1000:05d}_{sid // 1000 * 1000 + 1000:05d}'
    ann_path = _ROOT / f'target_annotation/annotation_{g[6:]}/{sid:05d}.json'
    if not ann_path.exists():
        return []
    target, n_frames = comphy_clip(_ROOT / f'target/{g}/{sid:05d}.mp4', _OUT / 'clips' / f'{sid:05d}_t.mp4')
    refs = [comphy_clip(_ROOT / f'reference/{g}/{sid:05d}/{k}.mp4', _OUT / 'clips' / f'{sid:05d}_r{k}.mp4')[0]
            for k in range(4)]
    if target is None or any(r is None for r in refs):
        return []
    state = comphy_state(json.load(open(ann_path)), n_frames)
    videos = [str(p.relative_to(_OUT)) for p in (*refs, target)]
    base = {'scene': sid, 'videos': videos, 'video_prefix': COMPHY_VIDEO_PREFIX, 'state': state}
    items = []
    for q in scene['questions']:
        qid = f"{sid}_{q['question_id']}"
        if 'choices' not in q:
            ans = norm_answer(q['answer'])
            items.append({'id': qid, 'qtype': 'comphy_factual', 'final_op': q['question_family'], **base,
                          'question': q['question'], 'hint': YESNO_HINT if kind_of(ans) == 'yesno' else OPEN_HINT,
                          'answer': ans, 'answer_kind': kind_of(ans)})
        else:
            qtype = 'comphy_' + q['question_type'].replace('_multiple_choice', '')
            for k, c in enumerate(q['choices']):  # positional: ComPhy reuses choice_id inside some questions
                items.append({'id': f'{qid}_c{k}', 'qtype': qtype, 'final_op': qtype, **base,
                              'question': f"{q['question']}\nStatement: {c['choice']}\nIs this statement correct?",
                              'hint': YESNO_HINT, 'answer': norm_answer(c['answer']), 'answer_kind': 'yesno'})
    return items


def _init(root, out):
    global _ROOT, _OUT
    _ROOT, _OUT = Path(root), Path(out)


def build_comphy(args):
    out = Path(args.out)
    (out / 'clips').mkdir(parents=True, exist_ok=True)
    scenes = json.load(open(Path(args.root) / 'train.json'))
    val_ids = {s['scene_index'] for s in json.load(open(Path(args.root) / 'val.json'))}
    assert not {s['scene_index'] for s in scenes} & val_ids, 'train/val overlap'
    n = 0
    with open(out / 'items.jsonl', 'w') as f, Pool(args.workers, initializer=_init, initargs=(args.root, out)) as pool:
        for k, items in enumerate(pool.imap(comphy_scene, scenes, chunksize=4)):
            for it in items:
                f.write(json.dumps(it) + '\n')
            n += len(items)
            if (k + 1) % 500 == 0:
                print(f'{k + 1}/{len(scenes)} scenes, {n} items', flush=True)
    print(f'{n} items from {len(scenes)} scenes -> {out / "items.jsonl"}', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('dataset', choices=['dynsuperclevr', 'comphy'])
    p.add_argument('--root', required=True, help='dataset root (see README: Data)')
    p.add_argument('--out', required=True)
    p.add_argument('--workers', type=int, default=16)
    args = p.parse_args()
    (build_dynsuperclevr if args.dataset == 'dynsuperclevr' else build_comphy)(args)


if __name__ == '__main__':
    main()
