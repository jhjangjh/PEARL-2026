# Paths and GPUs for the numbered scripts. Edit, then run the scripts from the repository root.
export DYN_ROOT=${DYN_ROOT:-/path/to/DynSuperCLEVR}        # huggingface.co/datasets/RyanWW/DynSuperCLEVR
export COMPHY_ROOT=${COMPHY_ROOT:-/path/to/ComPhy}         # comphyreasoning.github.io
export BASE_MODEL=${BASE_MODEL:-/path/to/MLLM-4D-RFT-1.0}  # huggingface.co/flow666/MLLM-4D (MLLM-4D-RFT-1.0/)
export WORK=${WORK:-$PWD/work}                             # items, clips, datasets, checkpoints (~900 MB + models)

export SFT_GPUS=${SFT_GPUS:-0,1}         # SFT: data parallel over two GPUs (the release used 2x A100 80GB)
export GRPO_GPU=${GRPO_GPU:-0}           # GRPO policy + colocated vLLM rollouts (1x A100 80GB)
export VERIFIER_GPU=${VERIFIER_GPU:-1}   # text-only faithfulness verifier (vLLM server)
export EVAL_GPU=${EVAL_GPU:-0}

export FPS_MAX_FRAMES=32 MAX_PIXELS=602112   # qwen-vl-utils video limits used in training
