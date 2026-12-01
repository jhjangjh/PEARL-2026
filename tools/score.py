"""Scores the outputs of tools/infer.py: python tools/score.py results/pearl  -> results/pearl/summary.json"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pearl.metrics import score  # noqa: E402


def main():
    d = Path(sys.argv[1])
    summary = {}
    for f in sorted(d.glob('*.jsonl')):
        if f.stem not in ('DynSuperCLEVR', 'ComPhy'):
            continue
        rows = [json.loads(l) for l in open(f)]
        summary[f.stem] = score(f.stem, rows)
        s = summary[f.stem]
        print(f"{f.stem}: n={s['n_items']} acc={s['overall_item_acc']} "
              + ' '.join(f"{k}={v['acc']}" for k, v in s['by_qtype'].items()) + f" unparsed={s['unparsed']}")
    (d / 'summary.json').write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
