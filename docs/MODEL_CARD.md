---
library_name: transformers
pipeline_tag: video-text-to-text
base_model: flow666/MLLM-4D
tags:
- video-question-answering
- physical-reasoning
- reinforcement-learning
- grpo
- qwen3-vl
---

# PEARL

**PEARL: Physical Event-Aware Reinforcement Learning for Multi-Object Dynamic Causal Understanding.**
Code, training recipe and evaluation: [github.com/jhjangjh/PEARL-2026](https://github.com/jhjangjh/PEARL-2026).

<p align="center">
  <img src="https://huggingface.co/jhjangjh/PEARL/resolve/main/assets/PEARL.png" alt="PEARL overview" width="100%">
</p>

PEARL is a video LLM (Qwen3-VL-8B architecture) for questions about videos of multiple colliding objects. Before
answering, it writes a physical-state block (objects, speeds, speed trends, timed collisions, enter/exit events,
mass and charge, a one-second-ahead prediction). It was trained from MLLM-4D-RFT-1.0 in two stages: SFT on
deterministic targets computed from simulator logs, then GRPO whose reward checks the state block against the
simulator (weights: format 0.10, answer 0.35, physical state 0.40, faithfulness 0.15). Training data come from the
DynSuperCLEVR and ComPhy train splits; no human labels or external LLMs were used.

## Results

| | DynSuperCLEVR (1,155) | ComPhy (2,000-item subset) |
|---|---|---|
| Qwen3-VL-8B-Instruct | 54.3 | 55.7 |
| MLLM-4D-RFT-1.0 | 55.5 | 49.1 |
| **PEARL** | **67.2** | **68.2** |

Validation splits, sampled decoding with fixed seeds; ComPhy predictive/counterfactual items are scored per option.
Per-type results and the evaluation code are in the GitHub repository.

## Usage

Use the system prompt and the user suffix from `pearl/prompts.py` in the GitHub repository; see its Quick start.
Input videos are fed as 8 uniformly sampled frames per video (ComPhy: 4 reference videos + the target video).

## Training data and limitations

- Trained only on synthetic simulator videos (DynSuperCLEVR, ComPhy); behaviour on real videos is untested.
- The state block is trained to match simulator logs, but its accuracy at test time was not measured directly.
- The reported numbers use a shorter state-block prompt (`EVAL_SYSTEM_PROMPT`) than the training prompt.

## License

Derived from MLLM-4D-RFT-1.0, which is built on Qwen3-VL-8B-Instruct (Apache 2.0); use in accordance with the terms
of those models.

## Acknowledgements

This work was supported by Institute of Information & communications Technology Planning & Evaluation (IITP) grant funded by the Korea government(MSIT) (No.RS-2021-II211381, Development of Causal AI through Video Understanding and Reinforcement Learning, and Its Applications to Real Environments).
