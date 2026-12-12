# Mit OpenAI Codex erstellt.
# Samis Bildansichten mit dem Residual-CNN aus Versuch 12 verbinden.
"""Use Sami's views with the project residual CNN, without pretrained weights."""
import argparse
import torch

from src.residual_cnn import Config, ROOT, run
from .views import VIEW_NAMES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--view', required=True, choices=VIEW_NAMES)
    parser.add_argument('--fold',type=int,choices=range(5),default=0)
    parser.add_argument('--size',type=int,choices=(224,384),default=224)
    parser.add_argument('--device', choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    cfg = Config(view=args.view, size=args.size, fold=args.fold, smoke=args.smoke,
                 epochs=2 if args.smoke else 100, batch=7 if args.smoke else 32)
    folder = ROOT/'checkpoints'/f'sami_{args.size}'/('smoke' if args.smoke else 'training')
    history, best, score = run(cfg,folder/args.view/f'fold_{args.fold}',device=args.device)
    if args.smoke:
        print('Smoke test passed')
    else:
        print(f'{len(history)} epochs, best epoch {best}, held-out Macro-F1 {score:.2%}')


if __name__ == '__main__':
    main()
