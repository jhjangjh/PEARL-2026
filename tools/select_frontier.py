"""Learnable-frontier selection (optional: data/rl_frontier_ids.txt already holds the set used for the release).

Samples k completions per candidate prompt from the SFT model with vLLM, scores answer accuracy with the PEARL reward,
and keeps prompts whose pass rate is strictly between --lo and --hi (all-correct and all-wrong prompts give zero GRPO
advantage). The release used 4,000 candidates (seed 0), k = 8, (0.2, 0.8) -> 2,012 prompts. vLLM sampling is not
bit-reproducible, so a re-run selects a similar but not identical set.

  CUDA_VISIBLE_DEVICES=0 python tools/select_frontier.py --model $WORK/sft/merged \
      --data $WORK/datasets/rl_pool.jsonl --out $WORK/datasets/rl_frontier_recomputed.jsonl --max-prompts 4000
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pearl.reward import scores  # noqa: E402


def read_clip(path):
    """(T, H, W, 3) uint8 RGB frames + the metadata vLLM's Qwen3-VL parser needs for pre-sampled videos."""
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 2.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(frames) % 2:  # temporal patch size 2
        frames.append(frames[-1])
    return np.stack(frames), {'fps': float(fps), 'total_num_frames': len(frames),
                              'frames_indices': list(range(len(frames))), 'do_sample_frames': False}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--k', type=int, default=8)
    p.add_argument('--lo', type=float, default=0.2)
    p.add_argument('--hi', type=float, default=0.8)
    p.add_argument('--max-prompts', type=int, default=4000)
    p.add_argument('--max-tokens', type=int, default=1024)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    os.environ.setdefault('FPS_MAX_FRAMES', '32')
    from vllm import LLM, SamplingParams

    rows = [json.loads(l) for l in open(a.data)]
    random.Random(a.seed).shuffle(rows)
    rows = rows[:a.max_prompts] if a.max_prompts else rows
    llm = LLM(model=a.model, limit_mm_per_prompt={'video': 5}, max_model_len=8192, gpu_memory_utilization=0.85,
              dtype='bfloat16', seed=a.seed)
    tok = llm.get_tokenizer()
    inputs = []
    for r in rows:
        msgs = []
        for m in r['messages']:
            if m['role'] != 'user':
                msgs.append(m)
                continue
            content, vi = [], 0
            for i, txt in enumerate(m['content'].split('<video>')):
                if i > 0:
                    content.append({'type': 'video', 'video': r['videos'][vi], 'max_pixels': 602112})
                    vi += 1
                if txt.strip():
                    content.append({'type': 'text', 'text': txt.strip('\n')})
            msgs.append({'role': 'user', 'content': content})
        inputs.append({'prompt': tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True),
                       'multi_modal_data': {'video': [read_clip(v) for v in r['videos']]}})
    outs = llm.generate(inputs, SamplingParams(n=a.k, temperature=1.0, top_p=1.0, max_tokens=a.max_tokens))
    kept, rates = [], []
    with open(a.out.replace('.jsonl', '.passrates.jsonl'), 'w') as f:
        for r, o in zip(rows, outs):
            sc = [scores(c.text, r['solution']) for c in o.outputs]
            pr = sum(s[1] for s in sc) / len(sc)
            f.write(json.dumps({'id': r['id'], 'pass_rate': pr, 'state': sum(s[2] for s in sc) / len(sc)}) + '\n')
            rates.append(pr)
            if a.lo < pr < a.hi:
                kept.append(r)
    with open(a.out, 'w') as f:
        for r in kept:
            f.write(json.dumps(r) + '\n')
    print(f'{len(rates)} prompts: all wrong {sum(x == 0 for x in rates)}, all correct {sum(x == 1 for x in rates)}, '
          f'frontier ({a.lo}, {a.hi}) {len(kept)} -> {a.out}')


if __name__ == '__main__':
    main()
