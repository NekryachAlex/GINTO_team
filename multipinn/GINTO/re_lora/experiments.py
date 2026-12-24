"""All configurations of the study and a sequential worker for one GPU.

    python GINTO/re_lora/experiments.py --list
    python GINTO/re_lora/experiments.py --gpu 0 base                  # train + evaluate one run
    python GINTO/re_lora/experiments.py --gpu 1 --all                 # everything not yet taken

Workers on different GPUs can share one list: a run is taken by creating its
directory, finished runs are skipped, an interrupted run continues from its
last checkpoint. Every run uses the fixed collocation set of its Reynolds range
and seed 256 (except the two runs that vary the adapter seed).
"""
import argparse
import subprocess
import sys

import common
from common import HERE, RUNS

ADAPT = '--init base --epochs 5000'                         # start from the base network (Re=50)
RELORA = f'{ADAPT} --cond gate --lora gated --train new'    # Re-gated LoRA, base frozen
FINETUNE = f'{ADAPT} --cond input --train all'              # Re as an input, all weights trained
WIDE = '--range re10-150'

SECTIONS = {
    'Base network (Re=50) and networks with Re as an input trained from scratch': {
        'base': '--epochs 20000',
        'scratch_input': '--cond input --train all --epochs 25000',
        'scratch_input_5k': '--cond input --train all --epochs 5000',
    },
    'Re-LoRA on the frozen base, Re 1-50: rank, budget, learning rate, adapter seed': {
        'lora_r1': f'{RELORA} --rank 1',
        'lora_r2': f'{RELORA} --rank 2',
        'lora_r4': f'{RELORA} --rank 4',
        'lora_r8': f'{RELORA} --rank 8',
        'lora_r16': f'{RELORA} --rank 16',
        'lora_r4_e10k': f'{RELORA} --rank 4 --epochs 10000',
        'lora_r4_lr3e-4': f'{RELORA} --rank 4 --lr 3e-4',
        'lora_r4_seed257': f'{RELORA} --rank 4 --seed 257',
        'lora_r4_seed258': f'{RELORA} --rank 4 --seed 258',
    },
    'Design of the adapter (rank 4)': {
        'lora_r4_free': f'{RELORA} --rank 4 --free',                 # not switched off at Re=50
        'lora_r4_attn': f'{RELORA} --rank 4 --groups attn',          # which layers are adapted
        'lora_r4_ff': f'{RELORA} --rank 4 --groups ff',
        'lora_r4_encproj': f'{RELORA} --rank 4 --groups enc,proj',
        'lora_r4_geo': f'{RELORA} --rank 4 --geo-lora',              # + static LoRA of the geometry stream
        'lora_r4_pstep': f'{RELORA} --rank 4 --pressure-step',       # + explicit pressure drop at the body
        'lora_r4_unfrozen': f'{ADAPT} --cond gate --lora gated --rank 4 --train all --base-lr 3e-5',
        'lora_r4_unfrozen_resume': f'{ADAPT} --cond gate --lora gated --rank 4 --train all '
                                   '--base-lr 3.3e-5 --resume-optimizer',
        'input_static_r4': f'{ADAPT} --cond input --lora static --rank 4 --train new',   # no Re gate
        'input_only': f'{ADAPT} --cond input --train new',
    },
    'Fine-tuning of all weights with Re as an input': {
        'ft_input': FINETUNE,
        'ft_input_lr3e-4': f'{FINETUNE} --lr 3e-4',
        'ft_input_lr1e-4': f'{FINETUNE} --lr 1e-4',
        'ft_input_lr3e-5': f'{FINETUNE} --lr 3e-5',
        'ft_input_mix': f'{FINETUNE} --lr 1e-3 --base-lr 1e-4',
        'ft_input_warm': f'{FINETUNE} --lr 1e-4 --warmup 500',
        'ft_input_resume': f'{FINETUNE} --lr 1e-3 --base-lr 3.3e-5 --resume-optimizer',
    },
    'Solutions for a single Reynolds number': {
        'expert_re10': f'{ADAPT} --re 10 --lr 1e-4',                 # the whole network moved to one Re
        'expert_re30': f'{ADAPT} --re 30 --lr 1e-4',
        'expert_re30_resume': f'{ADAPT} --re 30 --lr 3.3e-5 --resume-optimizer',
        'lora_static_re10': f'{ADAPT} --lora static --rank 4 --train new --re 10',   # ordinary LoRA
        'lora_static_re30': f'{ADAPT} --lora static --rank 4 --train new --re 30',
    },
    'Re 10-150': {
        're150_lora_r4': f'{RELORA} --rank 4 {WIDE}',
        're150_lora_r8': f'{RELORA} --rank 8 {WIDE}',
        're150_lora_r16': f'{RELORA} --rank 16 {WIDE}',
        're150_lora_r8_e10k': f'{RELORA} --rank 8 --epochs 10000 {WIDE}',
        're150_scratch_input': f'--cond input --train all --epochs 25000 {WIDE}',
    },
}
EXPERIMENTS = {name: args for section in SECTIONS.values() for name, args in section.items()}


def finished(name):
    return (RUNS / name / 'metrics.csv').exists()


def run(name, gpu):
    """Train (or continue) one configuration, then evaluate it."""
    log = (RUNS / name / 'log.txt').open('a')
    for script, args in (('train_re.py', ['--name', name, *EXPERIMENTS[name].split()]),
                         ('evaluate_re.py', [name])):
        command = [sys.executable, str(HERE / script), *args, '--device', f'cuda:{gpu}']
        log.write(' '.join(command) + '\n')
        log.flush()
        if subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode:
            print(f'[gpu {gpu}] {name}: {script} FAILED, see {log.name}', flush=True)
            return          # keep the queue going; rerun the run by name later


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('names', nargs='*')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--list', action='store_true')
    args = parser.parse_args()
    if args.list:
        for title, section in SECTIONS.items():
            print(f'\n{title}')
            for name, value in section.items():
                print(f"  {'done ' if finished(name) else '     '}{name:24s} {value}")
        return
    RUNS.mkdir(parents=True, exist_ok=True)
    for name in (list(EXPERIMENTS) if args.all else args.names):
        try:
            (RUNS / name).mkdir()          # atomic: one worker takes the run
        except FileExistsError:
            if finished(name) or not args.names:
                continue                   # done, or another worker has it
        print(f'[gpu {args.gpu}] {name}', flush=True)
        run(name, args.gpu)


if __name__ == '__main__':
    main()
