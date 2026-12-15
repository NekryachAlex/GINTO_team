"""Tables and figures of the study from the finished runs.

    python GINTO/re_lora/report.py            # results_relora/tables.md, re_lora/figures/*.png

All errors are relative L2 norms against the FEM reference on the uniform grid,
averaged over the bodies of a split (1-12 training, 13-15 unseen).
"""
import argparse
import csv
import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

import common
from common import HERE, RE0, RESULTS, RUNS, TEST_IDS
from bodies import list_bodies, load_vertices
from evaluate_re import evaluate
from experiments import EXPERIMENTS
from fem_reference import load_reference
import points
from train_re import arguments, build_model, load_run

FIGURES = HERE / 'figures'
INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
BLUE, ORANGE, AQUA, YELLOW = '#257de0', '#f47230', '#00b894', '#f2a600'
BLUES = LinearSegmentedColormap.from_list('blues', ['#ffffff', '#cce3fd', '#6aabf1', '#257de0', '#0e3d7e'])
ORANGES = LinearSegmentedColormap.from_list('oranges', ['#ffffff', '#fbd3bd', '#f47230', '#8f3a10'])
plt.rcParams.update({
    'font.size': 10, 'axes.edgecolor': GRID, 'axes.labelcolor': MUTED, 'text.color': INK,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.grid': True, 'grid.color': GRID,
    'grid.linewidth': 0.8, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.titlesize': 10, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
    'legend.frameon': False, 'figure.dpi': 150, 'savefig.bbox': 'tight', 'lines.linewidth': 2,
})

LABELS = {
    'base': 'Базовая сеть без адаптации',
    'scratch_input': 'Re на входе, обучение с нуля',
    'scratch_input_5k': 'Re на входе, с нуля, 5000 эпох',
    'lora_r1': 'Re-LoRA, ранг 1', 'lora_r2': 'Re-LoRA, ранг 2', 'lora_r4': 'Re-LoRA, ранг 4',
    'lora_r8': 'Re-LoRA, ранг 8', 'lora_r16': 'Re-LoRA, ранг 16',
    'lora_r4_e10k': 'Re-LoRA r4, 10 000 эпох',
    'lora_r4_lr3e-4': 'Re-LoRA r4, lr 3e-4',
    'lora_r4_seed257': 'Re-LoRA r4, seed 257',
    'lora_r4_seed258': 'Re-LoRA r4, seed 258',
    'lora_r4_free': 'Re-LoRA r4 без привязки к Re=50',
    'lora_r4_attn': 'Re-LoRA r4, только attention',
    'lora_r4_ff': 'Re-LoRA r4, только dense-слои',
    'lora_r4_encproj': 'Re-LoRA r4, только энкодер и выход',
    'lora_r4_geo': 'Re-LoRA r4 + LoRA геометрии',
    'lora_r4_pstep': 'Re-LoRA r4 + явный перепад давления на теле',
    'lora_r4_unfrozen': 'Re-LoRA r4 + разморожена база (lr 3e-5)',
    'lora_r4_unfrozen_resume': 'Re-LoRA r4 + разморожена база, состояние Adam базы',
    'input_static_r4': 'Re на входе + статическая LoRA r4',
    'input_only': 'Re на входе, обучается только вход',
    'ft_input': 'Re на входе, все веса, lr 1e-3',
    'ft_input_lr3e-4': 'Re на входе, все веса, lr 3e-4',
    'ft_input_lr1e-4': 'Re на входе, все веса, lr 1e-4',
    'ft_input_lr3e-5': 'Re на входе, все веса, lr 3e-5',
    'ft_input_mix': 'Re на входе, все веса, lr 1e-4 (новые 1e-3)',
    'ft_input_warm': 'Re на входе, все веса, lr 1e-4 с прогревом 500 эпох',
    'ft_input_resume': 'Re на входе, все веса, состояние Adam базы, lr 3.3e-5',
    'expert_re10': 'Перенос всей сети на один Re=10',
    'expert_re30': 'Перенос всей сети на один Re=30',
    'expert_re30_resume': 'Перенос всей сети на Re=30, состояние Adam базы',
    'lora_static_re10': 'Отдельная LoRA r4 только для Re=10',
    'lora_static_re30': 'Отдельная LoRA r4 только для Re=30',
    're150_lora_r4': 'Re-LoRA r4', 're150_lora_r8': 'Re-LoRA r8', 're150_lora_r16': 'Re-LoRA r16',
    're150_lora_r8_e10k': 'Re-LoRA r8, 10 000 эпох',
    're150_scratch_input': 'Re на входе, с нуля, 25 000 эпох',
}
LOW = (1, 5, 10, 20, 30, 40)       # "Re<50" of the Re 1-50 tables
SPLITS = (('test', 'новые тела 13–15'), ('train', 'обучающие тела 1–12'))


# ---- numbers ----------------------------------------------------------------
def run_config(name):
    return json.loads((RUNS / name / 'config.json').read_text())


def load_metrics(name, re_range=None):
    """Rows of ``metrics.csv`` (or of the metrics on the reference of another range)."""
    native = re_range in (None, run_config(name)['range'])
    with (RUNS / name / ('metrics.csv' if native else f'metrics_{re_range}.csv')).open() as handle:
        return [{k: (v if k == 'split' else float(v)) for k, v in row.items()} for row in csv.DictReader(handle)]


def mean(rows, key, split, reynolds):
    return float(np.mean([r[key] for r in rows if r['split'] == split and r['re'] in reynolds]))


def final_loss(name):
    return float((RUNS / name / 'history.csv').read_text().strip().splitlines()[-1].split(',')[3])


def thousands(n):
    return f'{n:,}'.replace(',', ' ')


def percent(rows, split, reynolds):
    return ' / '.join(f"{100 * mean(rows, f'err_{f}', split, reynolds):.1f}" for f in 'uvp')


# ---- Re from 1 to 50 --------------------------------------------------------
def summarize():
    """One row of averaged errors per finished run of the Re 1-50 range."""
    summary = {}
    for name in EXPERIMENTS:
        if not (RUNS / name / 'metrics.csv').exists() or run_config(name)['range'] != 're1-50':
            continue
        rows, config = load_metrics(name), run_config(name)
        row = dict(name=name, trainable=config['trainable'], epochs=config['epochs'], final_loss=final_loss(name))
        for split, _ in SPLITS:
            for key in ('err_u', 'err_v', 'err_p', 'pde', 'bc'):
                row[f'{split}_{key}_low'] = mean(rows, key, split, LOW)
                row[f'{split}_{key}_50'] = mean(rows, key, split, [RE0])
            for re in sorted({r['re'] for r in rows}):
                for key in ('err_u', 'err_v', 'err_p'):
                    row[f'{split}_{key}_re{int(re)}'] = mean(rows, key, split, [re])
        summary[name] = row
    return summary


def best_finetune(summary):
    """The full fine-tuning run with the lowest final training loss (no reference data involved)."""
    runs = [n for n in summary if n.startswith('ft_input')]
    return min(runs, key=lambda n: summary[n]['final_loss']) if runs else None


GROUPS = (
    ('Основное сравнение', ['base', 'lora_r4', 'BEST_FT', 'scratch_input']),
    ('Re-LoRA: ранг', ['lora_r1', 'lora_r2', 'lora_r4', 'lora_r8', 'lora_r16']),
    ('Бюджет обучения', ['scratch_input_5k', 'lora_r4', 'lora_r4_e10k', 'scratch_input']),
    ('Re-LoRA: какие слои адаптировать (ранг 4)', ['lora_r4', 'lora_r4_attn', 'lora_r4_ff', 'lora_r4_encproj',
                                                  'lora_r4_geo']),
    ('Форма адаптера (база заморожена, кроме отмеченного)', ['lora_r4', 'lora_r4_free', 'lora_r4_unfrozen',
                                                            'lora_r4_unfrozen_resume', 'input_static_r4',
                                                            'input_only', 'lora_r4_pstep']),
    ('Re-LoRA r4: шаг обучения и seed инициализации адаптера', ['lora_r4', 'lora_r4_lr3e-4', 'lora_r4_seed257',
                                                              'lora_r4_seed258']),
    ('Дообучение всех весов от базы', ['ft_input', 'ft_input_lr3e-4', 'ft_input_lr1e-4', 'ft_input_lr3e-5',
                                      'ft_input_mix', 'ft_input_warm', 'ft_input_resume']),
)


def tables_narrow(summary):
    def pct(x):
        return f'{100 * x:.1f}'

    def row(name, split):
        r = summary[name]
        trainable = '0 (новых)' if name == 'base' else thousands(r['trainable'])
        return (f"| {LABELS[name]} | {trainable} | {r['epochs']} | {r['final_loss']:.1e} | "
                + ' | '.join(pct(r[f'{split}_err_{f}_{part}']) for part in ('low', '50') for f in 'uvp') + ' |')

    head = ['| Вариант | Обуч. параметров | Эпох | loss | u, Re<50 | v, Re<50 | p, Re<50 | u, Re=50 | v, Re=50 | p, Re=50 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    best = best_finetune(summary)
    out = []
    for title, names in GROUPS:
        names = [n for n in (best if n == 'BEST_FT' else n for n in names) if n in summary]
        for split, where in (SPLITS if title.startswith('Основное') else SPLITS[:1]):
            out += [f'\n### {title}: {where}, относительная L2-ошибка в %\n', *head, *(row(n, split) for n in names)]
    main = [n for n in ('base', 'lora_r4', best, 'scratch_input') if n in summary]

    seeds = [n for n in ('lora_r4', 'lora_r4_seed257', 'lora_r4_seed258') if n in summary]
    out += ['\n### Разброс Re-LoRA r4 по seed инициализации адаптера (новые тела, Re<50, %)\n',
            '| Поле | min | max |', '|---|---:|---:|']
    for f in 'uvp':
        values = [100 * summary[n][f'test_err_{f}_low'] for n in seeds]
        out.append(f'| {f} | {min(values):.1f} | {max(values):.1f} |')

    out += ['\n### Одна сеть для всех Re против отдельных решений для одного Re (новые тела, ошибка в % на этом Re)\n',
            '| Re | Вариант | Обуч. параметров | u | v | p |', '|---:|---|---:|---:|---:|---:|']
    for re in (10, 30):
        for name in (f'lora_static_re{re}', f'expert_re{re}', f'expert_re{re}_resume', *main):
            if name in summary:
                trainable = '0 (новых)' if name == 'base' else thousands(summary[name]['trainable'])
                out.append(f"| {re} | {LABELS[name]} | {trainable} | "
                           + ' | '.join(pct(summary[name][f'test_err_{f}_re{re}']) for f in 'uvp') + ' |')

    reynolds = sorted(int(k.rsplit('re', 1)[1]) for k in summary['base'] if k.startswith('test_err_u_re'))
    out += ['\n### Ошибка по числам Рейнольдса (новые тела, %, u / v / p)\n',
            '| Вариант | ' + ' | '.join(f'Re={re}' for re in reynolds) + ' |', '|---|' + '---:|' * len(reynolds)]
    for name in main:
        out.append(f'| {LABELS[name]} | ' + ' | '.join(
            ' / '.join(pct(summary[name][f'test_err_{f}_re{re}']) for f in 'uvp') for re in reynolds) + ' |')
    out += ['\n### Невязки на независимых точках (обучающие тела / новые тела, среднее по Re<50)\n',
            '| Вариант | PDE | ГУ |', '|---|---:|---:|']
    for name in main:
        r = summary[name]
        out.append(f"| {LABELS[name]} | {r['train_pde_low']:.1e} / {r['test_pde_low']:.1e} | "
                   f"{r['train_bc_low']:.1e} / {r['test_bc_low']:.1e} |")
    return '\n'.join(out)


# ---- Re from 10 to 150 ------------------------------------------------------
WIDE_PARTS = (('Re 10–40', (10, 20, 30, 40)), ('Re=50', (50,)), ('Re 75–150', (75, 100, 125, 150)))
WIDE_RUNS = ('base', 'lora_r4', 're150_lora_r4', 're150_lora_r8', 're150_lora_r16', 're150_lora_r8_e10k',
             're150_scratch_input')
WIDE_LABELS = {**LABELS, 'lora_r4': 'Re-LoRA r4, обучена на Re 1–50'}


def wide_metrics(device):
    """{run: rows} on the Re 10-150 reference; runs of the other range are evaluated on it if needed."""
    data = {}
    for name in WIDE_RUNS:
        if not (RUNS / name / 'metrics.csv').exists():
            continue
        if run_config(name)['range'] != 're10-150' and not (RUNS / name / 'metrics_re10-150.csv').exists():
            evaluate(name, device, re_range='re10-150')
        data[name] = load_metrics(name, 're10-150')
    return data


def tables_wide(data):
    out = []
    for split, where in SPLITS:
        out += [f'\n### Re 10–150, {where}: относительная L2-ошибка u / v / p в %\n',
                '| Вариант | Обуч. параметров | Эпох | ' + ' | '.join(name for name, _ in WIDE_PARTS) + ' |',
                '|---|---:|---:|' + '---|' * len(WIDE_PARTS)]
        for name, rows in data.items():
            config, trained = run_config(name), name.startswith('re150_')
            out.append(f"| {WIDE_LABELS[name]} | " + (thousands(config['trainable']) if trained else '—')
                       + f" | {config['epochs'] if trained else '—'} | "
                       + ' | '.join(percent(rows, split, reynolds) for _, reynolds in WIDE_PARTS) + ' |')
    reynolds = sorted({r['re'] for r in next(iter(data.values()))})
    out += ['\n### Ошибка по числам Рейнольдса (новые тела, %, u / v / p)\n',
            '| Вариант | ' + ' | '.join(f'Re={int(re)}' for re in reynolds) + ' |', '|---|' + '---:|' * len(reynolds)]
    for name, rows in data.items():
        out.append(f'| {WIDE_LABELS[name]} | ' + ' | '.join(percent(rows, 'test', [re]) for re in reynolds) + ' |')
    high = WIDE_PARTS[2][1]
    out += ['\n### Невязки на независимых точках (обучающие / новые тела, среднее по Re 75–150)\n',
            '| Вариант | PDE | ГУ |', '|---|---:|---:|']
    for name, rows in data.items():
        out.append(f"| {WIDE_LABELS[name]} | {mean(rows, 'pde', 'train', high):.1e} / {mean(rows, 'pde', 'test', high):.1e} | "
                   f"{mean(rows, 'bc', 'train', high):.1e} / {mean(rows, 'bc', 'test', high):.1e} |")
    return '\n'.join(out)


# ---- cost and size ----------------------------------------------------------
# Runs that had a GPU to themselves, so that their wall time is the training cost.
TIMED = ('base', 'scratch_input', 'scratch_input_5k', 'ft_input', 'lora_r4', 'lora_r4_e10k',
         're150_lora_r4', 're150_lora_r8', 're150_lora_r16', 're150_lora_r8_e10k', 're150_scratch_input')


def cost_table():
    out = ['\n### Время обучения на одной видеокарте\n',
           '| Запуск | Обуч. параметров | Эпох | Часы | Секунд на эпоху |', '|---|---:|---:|---:|---:|']
    for name in TIMED:
        if (RUNS / name / 'metrics.csv').exists():
            config = run_config(name)
            seconds = torch.load(RUNS / name / 'last.pth', map_location='cpu', weights_only=True)['elapsed']
            out.append(f"| `{name}` | {thousands(config['trainable'])} | {config['epochs']} | {seconds / 3600:.1f} | "
                       f"{seconds / config['epochs']:.2f} |")
    return '\n'.join(out) + f"\n\nВидеокарта: {run_config('base')['gpu']}."


def parameter_table():
    """Parameters of every part of the network in every configuration (built from the registry)."""
    def count(module_or_params):
        params = module_or_params.parameters() if hasattr(module_or_params, 'parameters') else module_or_params
        return sum(p.numel() for p in params)

    def cell(n):
        return thousands(n) if n else '—'

    base = build_model(vars(arguments(['--name', 'x']))).base
    blocks = base.cross_attn_blocks
    parts = [('энкодер координат query-точек', count(base.pos_encoder)),
             ('энкодер точек препятствия', count(base.boundary_pos_encoder)),
             ('attention: проекции запроса и выхода, 3 блока', sum(count(b.attn.q_projs) + count(b.attn.out_proj) for b in blocks)),
             ('attention: ключи и значения (геометрия), 3 блока', sum(count(b.attn.k_projs) + count(b.attn.v_projs) for b in blocks)),
             ('dense-слои, 3 блока', sum(count(b.ff) for b in blocks)),
             ('выходной MLP', count(base.projector))]
    out = ['\n### Параметры базовой сети (одинаковы во всех запусках)\n', '| Часть | Параметров |', '|---|---:|']
    out += [f'| {name} | {cell(n)} |' for name, n in parts] + [f'| **всего** | **{cell(count(base))}** |']
    out += ['\n### Добавленные параметры и что обучается\n',
            '| Запуск | База (313 603) | LoRA: энкодер | LoRA: attention | LoRA: dense | LoRA: выход | '
            'LoRA: геометрия | Вентиль по Re | Перепад давления | Вход Re | Всего в сети | Обучается |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name, value in EXPERIMENTS.items():
        args = arguments(['--name', name, *value.split()])
        model = build_model(vars(args))
        trainable = count(model.set_trainable(args.train))
        group = lambda prefix: sum(count(a) for key, a in model.adapters.items() if key.startswith(prefix))
        extra = lambda attribute: count(getattr(model, attribute)) if hasattr(model, attribute) else 0
        out.append(f"| `{name}` | {'обучается' if args.train == 'all' else 'заморожена'} | "
                   + ' | '.join(cell(n) for n in (
                       group('enc'), group('attn'), group('ff'), group('proj'), group('geo'),
                       extra('gates'), extra('pressure_step'), extra('s_linear'), count(model), trainable)) + ' |')
    return '\n'.join(out)


# ---- figures ----------------------------------------------------------------
def series(ax, x, y, color, label, marker='o', **kwargs):
    ax.plot(x, y, color=color, marker=marker, markersize=7, markeredgecolor='white',
            markeredgewidth=1.5, label=label, **kwargs)


def percent_log_axis(ax):
    """Log scale with plain tick labels (1, 2, 5, 10, ...)."""
    ax.set_yscale('log')
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'))
    ax.yaxis.set_minor_formatter(NullFormatter())


def reference_line(ax, y, text):
    ax.axhline(y, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    ax.annotate(text, (0, y), xycoords=('axes fraction', 'data'), xytext=(4, -3),
                textcoords='offset points', ha='left', va='top', fontsize=8, color=MUTED)


def figure_error(curve, reynolds, arms, file, title, ticks, singles=(), legend_columns=4):
    """Error against Re. ``curve(run, split, field)`` gives the errors in % at ``reynolds``;
    ``arms``: (run, color, marker, label); ``singles``: (run, Re, label) drawn as separate points."""
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True)
    for row, (split, where) in enumerate(SPLITS):
        for col, field in enumerate('uvp'):
            ax = axes[row, col]
            ax.plot(reynolds, curve('base', split, field), color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)),
                    marker='x', markersize=6, label=LABELS['base'])
            for name, color, marker, label in arms:
                series(ax, reynolds, curve(name, split, field), color, label, marker)
            for index, (name, re, label) in enumerate(singles):
                ax.plot([re], [curve(name, split, field)[reynolds.index(re)]], linestyle='none', marker='D',
                        markersize=7, color=INK, markeredgecolor='white', markeredgewidth=1.5, zorder=5,
                        label=None if index else label)
            percent_log_axis(ax)
            ax.set_title(f'{where[0].upper()}{where[1:]}: {field}')
            ax.set_xticks(ticks)
            if row == 1:
                ax.set_xlabel('Re')
            if col == 0:
                ax.set_ylabel('относительная L2-ошибка, %')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    rows = -(-len(labels) // legend_columns)
    fig.legend(handles, labels, loc='lower center', ncol=legend_columns, bbox_to_anchor=(0.5, -0.045 * rows))
    fig.suptitle(title, x=0.01, ha='left', fontweight='bold')
    fig.tight_layout()
    fig.savefig(FIGURES / file)
    plt.close(fig)


def figure_rank(summary):
    ranks = [r for r in (1, 2, 4, 8, 16) if f'lora_r{r}' in summary]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, field in zip(axes, 'uvp'):
        key = f'test_err_{field}_low'
        values = [100 * summary[f'lora_r{r}'][key] for r in ranks]
        series(ax, ranks, values, BLUE, 'Re-LoRA')
        values.append(100 * summary['scratch_input'][key])
        reference_line(ax, values[-1], f'обучение с нуля, 25 000 эпох: {values[-1]:.1f}')
        ax.set_xscale('log', base=2)
        ax.set_xticks(ranks, [str(r) for r in ranks])
        ax.set_ylim(0, 1.25 * max(values))
        ax.set_title(f'{field}: новые тела, Re<50')
        ax.set_xlabel('ранг адаптера')
    axes[0].set_ylabel('относительная L2-ошибка, %')
    fig.tight_layout()
    fig.savefig(FIGURES / 'rank.png')
    plt.close(fig)


def figure_training(summary):
    arms = [(n, c) for n, c in (('lora_r4', BLUE), (best_finetune(summary), ORANGE), ('input_static_r4', AQUA),
                                ('input_only', YELLOW)) if n in summary]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ends = []
    for name, color in arms:
        history = np.loadtxt(RUNS / name / 'history.csv', delimiter=',', skiprows=1)
        ax.plot(history[:, 0], history[:, 3], color=color, label=LABELS[name])
        ends.append((history[-1, 3], history[-1, 0]))
    ends.sort()
    for i, (value, epoch) in enumerate(ends):      # end labels; nudge apart when lines end close together
        shift = 5 if i and value < 1.5 * ends[i - 1][0] else -5 if i + 1 < len(ends) and ends[i + 1][0] < 1.5 * value else 0
        ax.annotate(f'{value:.1e}', (epoch, value), xytext=(4, shift), textcoords='offset points',
                    va='center', fontsize=8, color=INK)
    ax.set_yscale('log')
    ax.set_xlabel('эпоха адаптации')
    ax.set_ylabel('loss (PDE + ГУ), Re от 1 до 50')
    ax.set_title('Обучение на диапазоне Re, старт с базовой сети')
    fig.legend(*ax.get_legend_handles_labels(), loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.16))
    fig.savefig(FIGURES / 'training.png')
    plt.close(fig)


@torch.no_grad()
def model_fields(name, body_id, grid, re, device):
    """u, v, p of a run at points of one body."""
    model, _ = load_run(name, device)
    context = model.geometry(points.obstacles(device, [body_id])[body_id])
    pts = torch.as_tensor(grid, dtype=torch.float32, device=device)
    out = model.query(pts, context, torch.full((len(pts),), re / RE0, device=device))
    out[:, 2] /= min(re / RE0, 1.0)
    return out.cpu().numpy()


def figure_fields(runs, device, file, re_range, reynolds, x_max, body_id=13):
    """u for one unseen body: FEM, the first run, and absolute errors of all runs and of the base.

    ``runs``: list of (run name, short label).
    """
    names, short = [n for n, _ in runs], dict(runs)
    outline = load_vertices(list_bodies()[body_id - 1])
    grid, reference, ref_re = load_reference(body_id, re_range)
    window = (grid[:, 0] > -2) & (grid[:, 0] < x_max)
    x, y = grid[window, 0], grid[window, 1]
    columns = ['FEM: u'] + [f'{short[n]}: u' for n in names[:1]] + [f'|Δu|: {short[n]}' for n in names] \
        + ['|Δu|: без адаптации']
    fig, axes = plt.subplots(len(reynolds), len(columns), squeeze=False,
                             figsize=(0.33 * (x_max + 2) * len(columns), 1.9 * len(reynolds)))
    for row, re in enumerate(reynolds):
        truth = reference[ref_re.index(float(re))][window, 0]
        preds = {n: model_fields(n, body_id, grid[window], re, device)[:, 0] for n in names + ['base']}
        panels = [(truth, BLUES, -0.2, 1.3)] + [(preds[n], BLUES, -0.2, 1.3) for n in names[:1]] \
            + [(np.abs(preds[n] - truth), ORANGES, 0, 0.1) for n in names + ['base']]
        for col, (values, cmap, low, high) in enumerate(panels):
            ax = axes[row, col]
            image = ax.tripcolor(x, y, values, cmap=cmap, vmin=low, vmax=high, shading='gouraud', rasterized=True)
            if cmap is BLUES:
                ax.tricontour(x, y, values, levels=[0.0], colors=INK, linewidths=0.8)
            ax.fill(outline[:, 0], outline[:, 1], color='#d9d9d9', zorder=3)
            ax.set_aspect('equal')
            ax.set_xlim(-2, x_max)
            ax.set_ylim(-2.5, 2.5)
            ax.grid(False)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(columns[col], fontsize=9)
            if col == 0:
                ax.set_ylabel(f'Re = {re}', color=INK)
            if row == len(reynolds) - 1 and col in (0, len(columns) - 1):
                bar = fig.colorbar(image, ax=axes[:, :2] if col == 0 else axes[:, 2:], orientation='horizontal',
                                   fraction=0.04, pad=0.03, aspect=50)
                bar.outline.set_visible(False)
                bar.set_label('u (чёрная линия: u = 0, граница зоны возврата)' if col == 0 else '|Δu| относительно FEM')
    fig.suptitle(f'Новое тело {body_id}: продольная скорость u', x=0.01, ha='left', fontweight='bold')
    fig.savefig(FIGURES / file)
    plt.close(fig)


def recirculation_length(x, u):
    """Distance from x[0] to the downstream end of the reversed flow (last change of u from
    negative to positive); 0 if u is never negative."""
    crossing = np.where((u[:-1] < 0) & (u[1:] >= 0))[0]
    if len(crossing) == 0:
        return 0.0 if (u[1:] >= 0).all() else float('nan')
    i = crossing[-1]
    return float(x[i] - u[i] * (x[i + 1] - x[i]) / (u[i + 1] - u[i]) - x[0])


def figure_recirculation(runs, device, file, re_range, dense, reach):
    """Length of the reversed-flow zone behind each unseen body along y = 0.05.

    ``runs``: list of (run name, color, label). Returns the table as markdown.
    """
    fig, axes = plt.subplots(1, len(TEST_IDS), figsize=(11, 3.4), sharey=True)
    table = []
    for ax, body_id in zip(axes, TEST_IDS):
        x_rear = load_vertices(list_bodies()[body_id - 1])[:, 0].max()
        grid, reference, ref_re = load_reference(body_id, re_range)
        on_line = np.isclose(grid[:, 1], 0.05) & (grid[:, 0] > x_rear)
        fem = [recirculation_length(np.r_[x_rear, grid[on_line, 0]], np.r_[-1e-9, reference[i][on_line, 0]])
               for i in range(len(ref_re))]
        steps = np.arange(x_rear + 0.005, x_rear + reach, 0.01)
        line = np.column_stack([steps, np.full(len(steps), 0.05)])

        def length(name, re):
            return recirculation_length(np.r_[x_rear, line[:, 0]],
                                        np.r_[-1e-9, model_fields(name, body_id, line, re, device)[:, 0]])
        for name, color, label in runs:
            ax.plot(dense, [length(name, re) for re in dense], color=color, label=label)
            table.append((body_id, label, [length(name, re) for re in ref_re]))
        ax.plot(ref_re, fem, linestyle='none', marker='o', markersize=7, color=INK, markeredgecolor='white',
                markeredgewidth=1.5, label='FEM', zorder=5)
        table.append((body_id, 'FEM', fem))
        ax.set_title(f'Новое тело {body_id}')
        ax.set_xlabel('Re')
    axes[0].set_ylabel('длина зоны возвратного течения')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(labels), bbox_to_anchor=(0.5, -0.08))
    fig.suptitle('Длина зоны возвратного течения за телом (y = 0.05)', x=0.01, ha='left', fontweight='bold')
    fig.tight_layout()
    fig.savefig(FIGURES / file)
    plt.close(fig)
    lines = ['\n### Длина зоны возвратного течения за новыми телами\n',
             '| Тело | Источник | ' + ' | '.join(f'Re={int(re)}' for re in ref_re) + ' |',
             '|---:|---|' + '---:|' * len(ref_re)]
    lines += [f"| {body} | {label} | " + ' | '.join(f'{v:.2f}' for v in values) + ' |'
              for body, label, values in table]
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--no-fields', action='store_true', help='skip the figures that need network inference')
    args = parser.parse_args()
    device = torch.device(args.device)
    FIGURES.mkdir(exist_ok=True)

    # Re from 1 to 50
    summary = summarize()
    finetune = best_finetune(summary)
    narrow = ['## Re от 1 до 50', tables_narrow(summary)]
    reynolds = sorted(int(k.rsplit('re', 1)[1]) for k in summary['base'] if k.startswith('test_err_u_re'))
    figure_error(lambda name, split, field: [100 * summary[name][f'{split}_err_{field}_re{re}'] for re in reynolds],
                 reynolds, [('lora_r4', BLUE, 'o', LABELS['lora_r4']), (finetune, ORANGE, 's', LABELS[finetune]),
                            ('scratch_input', AQUA, '^', LABELS['scratch_input'])],
                 'error_re1-50.png', 'Re от 1 до 50: ошибка относительно FEM', reynolds,
                 singles=[('lora_static_re10', 10, 'Отдельная LoRA r4 на один Re'), ('lora_static_re30', 30, '')],
                 legend_columns=3)
    figure_rank(summary)
    figure_training(summary)

    # Re from 10 to 150; the adapter with the lowest final training loss is shown in the figures
    data = wide_metrics(device)
    wide = ['## Re от 10 до 150', tables_wide(data)]
    adapter = min((n for n in data if n.startswith('re150_lora')), key=final_loss)
    reynolds = sorted({int(r['re']) for r in data['base']})
    figure_error(lambda name, split, field: [100 * mean(data[name], f'err_{field}', split, [re]) for re in reynolds],
                 reynolds, [(adapter, BLUE, 'o', WIDE_LABELS[adapter]), ('lora_r4', ORANGE, 's', WIDE_LABELS['lora_r4']),
                            ('re150_scratch_input', AQUA, '^', WIDE_LABELS['re150_scratch_input'])],
                 'error_re10-150.png', 'Re от 10 до 150: ошибка относительно стационарного FEM',
                 [10, 30, 50, 75, 100, 125, 150], legend_columns=2)

    if not args.no_fields:
        figure_fields([('lora_r4', 'Re-LoRA r4'), (finetune, 'дообучение всех весов')], device,
                      'fields_re1-50.png', 're1-50', reynolds=(5, 20, 40), x_max=8.0)
        narrow.append(figure_recirculation(
            [('lora_r4', BLUE, LABELS['lora_r4']), ('scratch_input', AQUA, LABELS['scratch_input'])],
            device, 'recirculation_re1-50.png', 're1-50', dense=np.arange(1, 51), reach=8.0))
        figure_fields([(adapter, WIDE_LABELS[adapter]), ('re150_scratch_input', 'с нуля')], device,
                      'fields_re10-150.png', 're10-150', reynolds=(75, 150), x_max=12.0)
        wide.append(figure_recirculation(
            [(adapter, BLUE, WIDE_LABELS[adapter]),
             ('re150_scratch_input', AQUA, WIDE_LABELS['re150_scratch_input'])],
            device, 'recirculation_re10-150.png', 're10-150', dense=np.arange(10, 151, 5), reach=10.0))

    text = '\n'.join([*narrow, '', *wide, '', '## Стоимость и размер', cost_table(), parameter_table()])
    (RESULTS / 'tables.md').write_text(text + '\n')
    with (RESULTS / 'summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(next(iter(summary.values()))))
        writer.writeheader()
        writer.writerows(summary.values())
    print(text)


if __name__ == '__main__':
    main()
