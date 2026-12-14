"""Count all registered and trainable parameters in the model constructors."""
import argparse
import csv
from pathlib import Path
from models import MODELS, build_model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['all', *MODELS], default='all')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    rows = []
    for name in MODELS if args.model == 'all' else [args.model]:
        try:
            model = build_model(name)
        except ImportError as exc:
            if name != 'rgmnet' or args.model != 'all':
                raise
            print(f'{name}: unavailable ({exc})')
            continue
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        row = dict(model=name, total_params=total, trainable_params=trainable, params_M=total/1e6)
        rows.append(row)
        print(f'{name:12s} {total:10,d}  ({total/1e6:.6f} M)')
    if args.output and rows:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    main()
