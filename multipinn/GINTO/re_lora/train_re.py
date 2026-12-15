"""Train one configuration on the fixed collocation set (one GPU, full batch).

Same protocol as ``train_ginto.py``: every epoch visits all points of all 12
training bodies, gradients are accumulated, one Adam step per epoch. Every
point carries its own Reynolds number, so each step covers the whole range.

    python GINTO/re_lora/train_re.py --name base --epochs 20000              # Re=50
    python GINTO/re_lora/train_re.py --name lora_r4 --init base \
        --cond gate --lora gated --rank 4 --train new --epochs 5000          # Re from 1 to 50

The configurations of the study are listed in ``experiments.py``.
"""
import argparse
import csv
import json
import time
import torch
from torch.nn import functional as F

import common
from common import RANGES, RE0, RUNS, SEED, TRAIN_IDS, seed_everything
from model_re import GINTORe, GROUPS, count_parameters
from physics_re import losses
import points


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--name', required=True, help='run directory under results_relora/runs')
    parser.add_argument('--cond', choices=['none', 'gate', 'input'], default='none')
    parser.add_argument('--lora', choices=['none', 'static', 'gated'], default='none')
    parser.add_argument('--rank', type=int, default=4)
    parser.add_argument('--groups', default=','.join(GROUPS), help='adapted layer groups: enc,attn,ff,proj')
    parser.add_argument('--free', action='store_true', help='gates are not forced to zero at Re=50')
    parser.add_argument('--geo-lora', action='store_true', help='static LoRA on the geometry stream')
    parser.add_argument('--pressure-step', action='store_true',
                        help='explicit Re-dependent pressure drop across the obstacle')
    parser.add_argument('--range', choices=list(RANGES), default='re1-50',
                        help='Reynolds range, i.e. which fixed collocation set is used')
    parser.add_argument('--train', choices=['all', 'new'], default='all',
                        help="'new': the base network is frozen, only added parameters train")
    parser.add_argument('--init', default=None, help='name of the run whose base weights are loaded')
    parser.add_argument('--re', default=None,
                        help="'range': per-point Re from the fixed set; a number: this Re everywhere; "
                             "default: 50 without conditioning, 'range' with it")
    parser.add_argument('--epochs', type=int, default=5000)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--base-lr', type=float, default=None,
                        help='learning rate of the pre-trained base weights (default: --lr)')
    parser.add_argument('--resume-optimizer', action='store_true',
                        help='base weights keep the Adam moments of the --init run')
    parser.add_argument('--warmup', type=int, default=0, help='epochs of linear learning-rate warm-up')
    parser.add_argument('--lr-ratio', type=float, default=1 / 30, help='final lr / initial lr')
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--save-every', type=int, default=1000)
    args = parser.parse_args(argv)
    if args.re is None:
        args.re = 'range' if args.cond != 'none' else str(RE0)
    assert args.re == 'range' or args.cond == 'none', 'a conditioned model trains on the Re range'
    return args


def build_model(config):
    return GINTORe(cond=config['cond'], lora=config['lora'], rank=config['rank'],
                   groups=tuple(config['groups'].split(',')), anchored=not config['free'],
                   geo_lora=config['geo_lora'], pressure_step=config['pressure_step'])


def load_run(name, device, allow_unfinished=False):
    """Model of a finished run, in eval mode."""
    run = RUNS / name
    config = json.loads((run / 'config.json').read_text())
    model = build_model(config).to(device)
    checkpoint = torch.load(run / 'last.pth', map_location=device, weights_only=True)
    assert allow_unfinished or checkpoint['epoch'] == config['epochs'], f'{name} is not finished'
    model.load_state_dict(checkpoint['model'])
    return model.eval(), config


def train(args):
    seed_everything(args.seed)
    device = torch.device(args.device)
    run = RUNS / args.name
    run.mkdir(parents=True, exist_ok=True)

    model = build_model(vars(args)).to(device)
    if args.init:
        source = torch.load(RUNS / args.init / 'last.pth', map_location=device, weights_only=True)
        init_epochs = json.loads((RUNS / args.init / 'config.json').read_text())['epochs']
        assert source['epoch'] == init_epochs, f'{args.init} is not finished'
        base = {k[len('base.'):]: v for k, v in source['model'].items() if k.startswith('base.')}
        model.base.load_state_dict(base)
    params = model.set_trainable(args.train)
    total, trainable = count_parameters(model)

    bodies, sha = points.load(args.range, device, TRAIN_IDS)
    for body in bodies.values():
        body['component'] = F.one_hot(body['ind'], 3).float()
        if args.re != 'range':          # one Reynolds number for all points
            scale = float(args.re) / RE0
            body['s_dom'] = torch.full_like(body['s_dom'], scale)
            body['s_bnd'] = torch.full_like(body['s_bnd'], scale)
        if args.cond == 'none' and args.re != 'range' and float(args.re) == RE0:
            body['s_dom'] = body['s_bnd'] = None      # the original Re=50 objective

    if args.base_lr is not None:      # pre-trained weights move slower than the added ones
        base_ids = {id(p) for p in model.base.parameters()}
        params = [dict(params=[p for p in params if id(p) in base_ids], lr=args.base_lr),
                  dict(params=[p for p in params if id(p) not in base_ids], lr=args.lr)]
    optimizer = torch.optim.Adam(params, lr=args.lr, betas=(0.99, 0.999))
    if args.resume_optimizer:         # continue the base run instead of restarting Adam
        saved = source['optimizer']['state']
        base_params = [p for p in model.base.parameters() if p.requires_grad]
        assert len(saved) == len(base_params), 'the --init run must have trained exactly the base weights'
        for index, p in enumerate(base_params):
            assert saved[index]['exp_avg'].shape == p.shape
            optimizer.state[p] = {k: v.clone() for k, v in saved[index].items()}
    gamma = args.lr_ratio ** (1 / args.epochs)
    if args.warmup:
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda e: gamma ** e * min(1.0, (e + 1) / args.warmup))
    else:
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)

    config = dict(vars(args), points_sha256=sha, parameters=total, trainable=trainable, gamma=gamma,
                  torch=torch.__version__, gpu=torch.cuda.get_device_name(device))
    start_epoch, elapsed = 1, 0.0
    if (run / 'last.pth').exists():      # continue an interrupted run exactly
        state = torch.load(run / 'last.pth', map_location=device, weights_only=True)
        saved = json.loads((run / 'config.json').read_text())
        assert all(saved[k] == config[k] for k in saved if k != 'device'), 'run exists with another config'
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        start_epoch, elapsed = state['epoch'] + 1, state['elapsed']
        rows = list(csv.reader((run / 'history.csv').open()))[:start_epoch]
        csv.writer((run / 'history.csv').open('w', newline='')).writerows(rows)
    else:
        (run / 'config.json').write_text(json.dumps(config, indent=2))
        csv.writer((run / 'history.csv').open('w', newline='')).writerow(['epoch', 'pde', 'bc', 'total', 'lr'])
    print(f'{args.name}: parameters {total}, trainable {trainable}, points {sha[:12]}, '
          f'epochs {start_epoch}..{args.epochs}', flush=True)

    started = time.time()
    with (run / 'history.csv').open('a', newline='') as history:
        writer = csv.writer(history)
        for epoch in range(start_epoch, args.epochs + 1):
            optimizer.zero_grad(set_to_none=True)
            totals = torch.zeros(2, device=device)
            for body in bodies.values():
                pde, bc = losses(model, model.geometry(body['obs']), body['dom'], body['s_dom'],
                                 body['bnd'], body['val'], body['component'], body['s_bnd'])
                ((pde + bc) / len(bodies)).backward()
                totals += torch.stack([pde.detach(), bc.detach()]) / len(bodies)
            optimizer.step()
            scheduler.step()

            pde, bc = totals.tolist()
            writer.writerow([epoch, pde, bc, pde + bc, optimizer.param_groups[-1]['lr']])
            if epoch == 1 or epoch % 100 == 0 or epoch == args.epochs:
                history.flush()
                rate = (time.time() - started) / (epoch - start_epoch + 1)
                print(f'epoch={epoch} pde={pde:.6g} bc={bc:.6g} {rate:.2f}s/epoch', flush=True)
            if epoch % args.save_every == 0 or epoch == args.epochs:
                history.flush()
                torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                scheduler=scheduler.state_dict(), epoch=epoch,
                                elapsed=elapsed + time.time() - started), run / 'last.pth')
    if args.cond == 'none':     # also in the format of GINTO/evaluate.py
        torch.save(dict(state_dict=model.base.state_dict(), epoch=args.epochs, seed=args.seed),
                   run / 'ginto_format.pth')


if __name__ == '__main__':
    train(arguments())
