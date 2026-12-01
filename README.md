# PEARL: Physical Event-Aware Reinforcement Learning for Multi-Object Dynamic Causal Understanding

[![Hugging Face model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-PEARL-yellow)](https://huggingface.co/jhjangjh/PEARL)

## News

- **2026.12** 🤗 The PEARL model weights are released on Hugging Face: [jhjangjh/PEARL](https://huggingface.co/jhjangjh/PEARL).

## Overview

PEARL trains a video LLM to understand **who hits whom, when, how fast, why, and what happens next** in videos of
multiple colliding objects. Before answering, the model writes a structured **physical-state block**: the objects,
their speeds and speed trends, every collision with its time, objects entering or leaving the scene, latent
properties (mass, charge), and a one-second-ahead prediction. Reinforcement learning then rewards the model for
states that **agree with the physics simulator's logs**, not only for correct final answers.

- No human labels and no external LLM: training targets and rewards are computed from simulator logs.
- At test time the model needs only the video.
- 🤗 Model: [`jhjangjh/PEARL`](https://huggingface.co/jhjangjh/PEARL) (Qwen3-VL-8B architecture, bf16).

## Method

<p align="center">
  <img src="assets/PEARL.png" alt="PEARL overview" width="100%">
</p>

*(a) Ground-truth physical states are computed from simulator logs, without human labels. (b) Stage 1 teaches the
model to write the state block before answering. (c) Stage 2 runs GRPO; the physical-state reward checks each
response's state block against the simulator state.*

**Physical-state block.** A real target from the DynSuperCLEVR training data:

```
<state>
objects: brown school; cyan airliner; green utility; red utility
speed@start: brown school=static; cyan airliner=fast; green utility=fast; red utility=fast
speed@end: brown school=slow; cyan airliner=fast; green utility=fast; red utility=fast
trend: brown school=speeding up; cyan airliner=speeding up; green utility=slowing down; red utility=steady
collisions: (red utility, brown school)@0.63s; (brown school, green utility)@0.74s; (red utility, green utility)@0.76s
events: cyan airliner exits@1.33s; red utility exits@1.67s
</state>
```

On ComPhy the block also carries `property:` (heavy/light, charged/neutral, revealed by four reference videos) and,
for both datasets, `future speed(+1s):` / `future collisions(+1s):` when part of the simulation is hidden from the
model. The block is a text form of a dynamic causal graph: objects are nodes, timed collisions are edges, events
change the node set, properties are latent node attributes, and future slots are predicted edges.

**Stage 1: state-grounded SFT.** LoRA SFT of [MLLM-4D-RFT-1.0](https://github.com/GVCLab/MLLM-4D) on 7,810
deterministic targets: an observation paragraph generated from the state, the state block, and the dataset's answer.

**Stage 2: GRPO with simulator-verified rewards** ([pearl/reward.py](pearl/reward.py)), 16 completions per prompt:

| Reward | Weight | Definition |
|---|---|---|
| Format | 0.10 | tags (0.5), a parsable state block (0.4), a well-typed answer (0.1) |
| Answer | 0.35 | exact match with the dataset answer |
| Physical state | 0.40 | slot-wise agreement with the simulator state: object F1, speed and trend accuracy, collision-pair F1 (±0.3 s), event F1 (±0.5 s), property accuracy, future speed accuracy and future-collision F1 (±0.5 s), renormalised over the slots present |
| Faithfulness | 0.15 | a frozen text-only copy of the SFT model, given only the policy's state block and the question, reaches the same answer |

The 2,012 RL prompts are those, among 4,000 sampled candidates, that the SFT model answers correctly in more than
20% and less than 80% of 8 samples (prompts it always or never solves give no GRPO signal). Token-level importance ratio, clip ε = 0.2 / 0.28, KL β = 0.05 to the SFT model,
dynamic sampling (up to 3 resamples), learning rate 2e-5, 1,000 steps; the released model is checkpoint 900.

## Results

Accuracy (%) on DynSuperCLEVR (all 1,155 validation questions) and a fixed 2,000-item subset of the ComPhy
validation set (every 10th item). F = factual, P = predictive, CF = counterfactual.

| Model | DynSuperCLEVR | F | P | CF | ComPhy | F | P | CF |
|---|---|---|---|---|---|---|---|---|
| Qwen3-VL-8B-Instruct | 54.3 | 55.2 | 52.0 | 53.6 | 55.7 | 59.4 | 61.2 | 53.2 |
| MLLM-4D-RFT-1.0 (starting point) | 55.5 | 56.9 | 52.0 | 53.6 | 49.1 | 48.4 | 55.7 | 48.4 |
| + state-grounded SFT (stage 1) | 63.8 | 69.9 | 52.4 | 46.4 | 64.0 | 69.9 | 79.1 | 58.9 |
| **PEARL** (+ GRPO, stage 2) | **67.2** | **73.0** | **54.2** | **56.7** | **68.2** | **71.9** | **81.1** | **64.6** |

- Decoding is sampled (temperature 0.7, fixed seeds); standard errors are about 1.4 points (DynSuperCLEVR) and
  1.1 points (ComPhy). DynSuperCLEVR CF has only 97 questions.
- ComPhy P and CF are per-option accuracy: each multiple-choice option is judged as a yes/no item, and the subset
  rarely contains all options of a question.
- Baselines use their official prompts. PEARL is evaluated with `EVAL_SYSTEM_PROMPT`, a shorter earlier version of
  the state-block prompt ([pearl/prompts.py](pearl/prompts.py)); the model was trained with `TRAIN_SYSTEM_PROMPT`.
- Per-type results: [results/PEARL/summary.json](results/PEARL/summary.json). Training logs: [results/logs](results/logs).

## Quick start

```bash
git clone https://github.com/jhjangjh/PEARL-2026.git && cd PEARL-2026
pip install -r requirements/eval.txt
```

```python
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from qwen_vl_utils import process_vision_info
from pearl.prompts import TRAIN_SYSTEM_PROMPT, USER_SUFFIX

model = Qwen3VLForConditionalGeneration.from_pretrained("jhjangjh/PEARL", dtype="bfloat16", device_map="auto")
processor = AutoProcessor.from_pretrained("jhjangjh/PEARL")
messages = [
    {"role": "system", "content": [{"type": "text", "text": TRAIN_SYSTEM_PROMPT}]},
    {"role": "user", "content": [
        {"type": "video", "video": "clip.mp4", "nframes": 8},
        {"type": "text", "text": f"Is there a collision between two objects?\nAnswer yes or no.\n{USER_SUFFIX}"}]},
]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
images, videos, video_kwargs = process_vision_info(messages, image_patch_size=16, return_video_kwargs=True,
                                                   return_video_metadata=True)
videos, metadata = zip(*videos)
inputs = processor(text=[text], videos=list(videos), video_metadata=list(metadata), do_resize=False,
                   return_tensors="pt", **video_kwargs).to(model.device)
out = model.generate(**inputs, max_new_tokens=1024)
print(processor.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0])
```

Run from the repository root (or add it to `PYTHONPATH`) so that `pearl.prompts` can be imported.

**Evaluate the released model** (reproduces the table, see [Reproducibility](#reproducibility)):

```bash
bash scripts/5_eval.sh jhjangjh/PEARL results/eval   # set DYN_ROOT / COMPHY_ROOT in scripts/config.sh first
```

## Reproducing the training

### Environments

| Step | Requirements | Python |
|---|---|---|
| Data building | [requirements/data.txt](requirements/data.txt) + `ffmpeg` with libx264 | 3.9+ |
| SFT, GRPO, merging | [requirements/train.txt](requirements/train.txt) (ms-swift 4.5.3, vLLM 0.11.0, transformers 4.57.0) | 3.10 |
| Evaluation | [requirements/eval.txt](requirements/eval.txt) (transformers 4.57.0) | 3.12 |

### Data and base model

We do not redistribute dataset videos or annotations. Download:

- **DynSuperCLEVR** ([Hugging Face](https://huggingface.co/datasets/RyanWW/DynSuperCLEVR)), laid out as
  `questions/{train,val}/questions_physics_{factual,predictive,counterfactual}.json` and
  `videos/frames/super_clevr_<i>/{rgba_00000.png ..., metadata.json, events.json}`.
- **ComPhy** ([project page](https://comphyreasoning.github.io/)), laid out as `train.json`, `val.json`,
  `target/video_<a>_<b>/<id>.mp4`, `reference/video_<a>_<b>/<id>/{0..3}.mp4`,
  `target_annotation/annotation_<a>_<b>/<id>.json`.
- **MLLM-4D-RFT-1.0**, the starting checkpoint ([Hugging Face](https://huggingface.co/flow666/MLLM-4D), folder `MLLM-4D-RFT-1.0`).

Set the three paths and the GPU ids in [scripts/config.sh](scripts/config.sh).

### Steps

| Script | What it does | Release hardware / time |
|---|---|---|
| `scripts/1_build_data.sh` | items, clips and ground-truth states from the train splits; SFT and RL datasets | CPU |
| `scripts/2_sft.sh` | stage 1 SFT (LoRA r64/α128, 1 epoch, 489 steps), merged | 2× A100 80GB, 1 h 40 min |
| `scripts/3_grpo.sh` | stage 2 GRPO, 1,000 steps (starts the faithfulness verifier) | 2× A100 80GB, 12 h 49 min |
| `scripts/4_merge.sh` | merges checkpoint 900 into `$WORK/pearl` | 1 GPU |
| `scripts/5_eval.sh` | DynSuperCLEVR + ComPhy subset, scored | 1 GPU |

`tools/select_frontier.py` recomputes the RL prompt set (pass@8 of the SFT model, about 3.4 h on one A100). It is
optional: [data/rl_frontier_ids.txt](data/rl_frontier_ids.txt) holds the set used for the release.

### Reproducibility

- **Datasets.** [data/](data) lists the ids of the SFT rows, RL candidates and RL training prompts in their original
  order, so `1_build_data.sh` rebuilds the released training files row for row. Use opencv 4.10 and ffmpeg 4.4
  (`requirements/data.txt`) for clips identical to ours.
- **Training** follows the released recipe exactly, but GRPO is not bit-deterministic (vLLM sampling, CUDA kernels),
  so a retrained model can differ within the noise level above.
- **Evaluation** of the released model with `requirements/eval.txt` reproduces our outputs exactly: generation is seeded
  per item (`--seed` + item index).

## Repository structure

```
pearl/            prompts, simulator states, SFT templates, rewards (ms-swift plugin), benchmarks, metrics
tools/            build_items.py, build_datasets.py, select_frontier.py, infer.py, score.py
scripts/          config.sh and the numbered pipeline
data/             id lists of the released training data
results/          summary of the reported evaluation, SFT and GRPO training logs
requirements/     data / train / eval environments
docs/             model card for the Hugging Face release
assets/           method figure
```

## Built on

[MLLM-4D](https://github.com/GVCLab/MLLM-4D) ([arXiv:2603.00515](https://arxiv.org/abs/2603.00515)),
[Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [ms-swift](https://github.com/modelscope/ms-swift),
[DynSuperCLEVR](https://xingruiwang.github.io/projects/DynSuperCLEVR/) ([arXiv:2406.00622](https://arxiv.org/abs/2406.00622))
and [ComPhy](https://comphyreasoning.github.io/). Please cite them if you use this repository.

## License

The code is released under the [Apache 2.0 license](LICENSE). The model weights are derived from MLLM-4D-RFT-1.0,
which is built on Qwen3-VL-8B-Instruct (Apache 2.0); use them in accordance with the terms of those models.
DynSuperCLEVR and ComPhy are subject to their own licenses and terms.

## Acknowledgements

This work was supported by Institute of Information & communications Technology Planning & Evaluation (IITP) grant funded by the Korea government(MSIT) (No.RS-2021-II211381, Development of Causal AI through Video Understanding and Reinforcement Learning, and Its Applications to Real Environments).
