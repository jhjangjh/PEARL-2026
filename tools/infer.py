"""Evaluation inference of PEARL (or any Qwen3-VL checkpoint) on DynSuperCLEVR / ComPhy.

  CUDA_VISIBLE_DEVICES=0 python tools/infer.py --model <hf id or dir> --dataset DynSuperCLEVR --root $DYN_ROOT \
      --out results/pearl
  CUDA_VISIBLE_DEVICES=0 python tools/infer.py --model ... --dataset ComPhy --root $COMPHY_ROOT --limit 2000 \
      --out results/pearl
  python tools/score.py results/pearl

Setup of the reported numbers: transformers 4.57.0, bf16, sdpa attention; each video passed to the Qwen3-VL processor
as 8 uniformly sampled frames with their timestamps; sampling with the checkpoint's generation_config (temperature 0.7,
top-p 0.8, top-k 20), torch seed = --seed + item index, at most 4,096 new tokens; --prompt report (EVAL_SYSTEM_PROMPT).
--limit N evaluates every (len/N)-th item (ComPhy: N = 2000 gives the reported subset). Re-running resumes.
"""
import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pearl.benchmarks import LOADERS, read_video  # noqa: E402
from pearl.prompts import EVAL_SYSTEM_PROMPT, TRAIN_SYSTEM_PROMPT, USER_SUFFIX  # noqa: E402

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
PROMPTS = {'report': EVAL_SYSTEM_PROMPT, 'train': TRAIN_SYSTEM_PROMPT}


def patch_conv3d_patch_embed():
    """Qwen3-VL's patch embedding is a Conv3d whose kernel equals its input volume, i.e. a linear map. On some
    torch/cuDNN builds this Conv3d is extremely slow; F.linear is equivalent up to bf16 rounding. The reported
    numbers were produced with this patch (disable with --no-patch)."""
    import torch.nn.functional as F
    from transformers.models.qwen3_vl import modeling_qwen3_vl as m

    def forward(self, hidden_states):
        w = self.proj.weight
        hidden_states = hidden_states.view(hidden_states.shape[0], -1).to(dtype=w.dtype)
        return F.linear(hidden_states, w.view(w.shape[0], -1), self.proj.bias)

    m.Qwen3VLVisionPatchEmbed.forward = forward


def build_conversation(item, system):
    last_text = max(i for i, e in enumerate(item['content']) if e['type'] == 'text')
    content, videos, metas = [], [], []
    for i, ele in enumerate(item['content']):
        if ele['type'] == 'text':
            text = f"{ele['text'].rstrip()}\n{USER_SUFFIX}" if i == last_text else ele['text']
            content.append({'type': 'text', 'text': text})
            continue
        frames, idx, total, fps = read_video(ele)
        videos.append(np.stack([np.asarray(f) for f in frames]))
        metas.append({'fps': fps, 'frames_indices': [int(k) for k in idx], 'total_num_frames': int(total)})
        content.append({'type': 'video'})
    conv = [{'role': 'system', 'content': [{'type': 'text', 'text': system}]}, {'role': 'user', 'content': content}]
    return conv, videos, metas


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, help='Hugging Face id or local directory')
    p.add_argument('--dataset', required=True, choices=list(LOADERS))
    p.add_argument('--root', required=True, help='dataset root')
    p.add_argument('--out', required=True, help='results directory')
    p.add_argument('--prompt', default='report', choices=list(PROMPTS))
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--max-new-tokens', type=int, default=4096)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--greedy', action='store_true')
    p.add_argument('--no-patch', action='store_true')
    p.add_argument('--workers', type=int, default=3, help='CPU threads preparing upcoming items')
    a = p.parse_args()

    items = list(LOADERS[a.dataset](a.root))
    if a.limit:
        items = items[::max(1, len(items) // a.limit)][:a.limit]
    out = Path(a.out) / f'{a.dataset}.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)['id'] for l in open(out)} if out.exists() else set()
    todo = [(i, it) for i, it in enumerate(items) if it['id'] not in done]
    print(f'{len(todo)} items to run ({len(done)} done) -> {out}', flush=True)
    if not todo:
        return

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    if not a.no_patch:
        patch_conv3d_patch_embed()
    model = Qwen3VLForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation='sdpa',
                                                            device_map='cuda').eval()
    processor = AutoProcessor.from_pretrained(a.model)
    gen_kwargs = {'max_new_tokens': a.max_new_tokens}
    if a.greedy:
        gen_kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
    system = PROMPTS[a.prompt]

    def prepare(it):
        conv, videos, metas = build_conversation(it, system)
        text = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
        return processor(text=[text], videos=videos, video_metadata=metas, do_sample_frames=False, return_tensors='pt')

    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as pool, open(out, 'a') as f:
        futures = [pool.submit(prepare, it) for _, it in todo[:a.workers + 1]]
        for j, (i, it) in enumerate(todo):
            if j + a.workers + 1 < len(todo):
                futures.append(pool.submit(prepare, todo[j + a.workers + 1][1]))
            rec = {'id': it['id'], 'answer': it['answer'], 'answer_kind': it['answer_kind'], 'meta': it['meta']}
            try:
                inputs = futures[j].result().to('cuda')
                futures[j] = None
                torch.manual_seed(a.seed + i)
                with torch.no_grad():
                    gen = model.generate(**inputs, **gen_kwargs)
                rec['raw'] = processor.batch_decode(gen[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True,
                                                    clean_up_tokenization_spaces=False)[0].strip()
            except Exception as e:  # noqa: BLE001 - keep going; the item counts as unparsed
                traceback.print_exc()
                rec['raw'], rec['error'] = '', repr(e)[:500]
                torch.cuda.empty_cache()
            f.write(json.dumps(rec) + '\n')
            f.flush()
            if j < 3 or (j + 1) % 50 == 0:
                el = time.time() - t0
                print(f'[{j + 1}/{len(todo)}] {el / (j + 1):.1f}s/it  gt={it["answer"]!r}  raw={rec["raw"][-120:]!r}',
                      flush=True)


if __name__ == '__main__':
    main()
