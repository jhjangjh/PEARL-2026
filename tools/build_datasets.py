"""ms-swift datasets from the training items, in the exact order used to train the released model.

  python tools/build_datasets.py --items $WORK/items/dynsuperclevr $WORK/items/comphy --out $WORK/datasets

data/sft_ids.txt          7,810 SFT rows (DynSuperCLEVR 3,485 + ComPhy 4,325, question-type balanced)
data/rl_pool_ids.txt      9,822 RL candidate prompts (per-type cap, yes/no balanced)
data/rl_frontier_ids.txt  2,012 RL training prompts: the candidates whose pass@8 under the SFT model was in (0.2, 0.8)
                          (tools/select_frontier.py recomputes this set)
Outputs: sft.jsonl, rl_pool.jsonl, rl_frontier.jsonl with absolute clip paths.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from pearl.templates import rl_row, sft_row, videos_of  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--items', nargs='+', required=True, help='item directories written by tools/build_items.py')
    p.add_argument('--out', required=True)
    p.add_argument('--ids', default=str(REPO / 'data'))
    a = p.parse_args()
    items = {}
    for d in map(Path, a.items):
        for line in open(d / 'items.jsonl'):
            it = json.loads(line)
            items[it['id']] = (it, [str((d / v).resolve()) for v in videos_of(it)])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, make in (('sft', sft_row), ('rl_pool', rl_row), ('rl_frontier', rl_row)):
        ids = open(Path(a.ids) / f'{name}_ids.txt').read().split()
        missing = [i for i in ids if i not in items]
        if missing:
            sys.exit(f'{len(missing)} {name} ids are missing from the items (e.g. {missing[:3]}): rebuild the items')
        with open(out / f'{name}.jsonl', 'w') as f:
            for i in ids:
                f.write(json.dumps(make(*items[i])) + '\n')
        print(f'{len(ids)} rows -> {out / f"{name}.jsonl"}')


if __name__ == '__main__':
    main()
