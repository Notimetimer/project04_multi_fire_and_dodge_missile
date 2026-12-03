'''
绘制对手池中历史策略（NN 快照）的"满员被踢出"概率分布，按 Elo 升序排列。

概率模型与训练端完全一致（CombatMAPPO_parall_homo_growing.py 的精英池维护段）：
    P_kick(i) = softmax( -(e_i - mean(e)) / T )
    - e 只取 NN 快照（actor_rein*），Rule_* 常驻不参与淘汰，__ 开头的是元数据键
    - 均值基准取"含新候选的最新池"；离池均值越远（越弱）被踢概率越高，强者概率也非零

用法：
    python plot_pool_kick_distribution.py                     # 默认取最近的"递增"训练目录
    python plot_pool_kick_distribution.py <run_dir>           # 指定训练目录
    python plot_pool_kick_distribution.py <run_dir> --T 300   # 指定温度
'''
import os
import glob
import json
import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEFAULT_T = 300.0  # 与训练脚本 pool_kick_temperature 默认值保持一致 踢出概率温度 300


def find_run_dir(root, keyword='递增'):
    """在 logs/combat 下找含 elite_elo_ratings.json 的最近训练目录，优先匹配关键字"""
    cands = [d for d in glob.glob(os.path.join(root, '*-run-*'))
             if os.path.exists(os.path.join(d, 'elite_elo_ratings.json'))]
    if not cands:
        raise FileNotFoundError(f'No run dir with elite_elo_ratings.json under: {root}')
    preferred = [d for d in cands if keyword in os.path.basename(d)] or cands
    return max(preferred, key=os.path.getmtime)


def load_pool(run_dir):
    path = os.path.join(run_dir, 'elite_elo_ratings.json')
    with open(path, 'r', encoding='utf-8') as f:
        raw = json.load(f)
    # 与训练端淘汰口径一致：剔除元数据键与常驻规则对手
    pool = {k: float(v) for k, v in raw.items()
            if not k.startswith('__') and not k.startswith('Rule')}
    if not pool:
        raise ValueError(f'No NN opponent in pool: {path}')
    return raw, pool


def kick_probabilities(elos, temperature):
    centered = elos - elos.mean()
    logits = -centered / float(temperature)
    logits -= logits.max()          # softmax 数值稳定
    probs = np.exp(logits)
    return probs / probs.sum()


def main():
    parser = argparse.ArgumentParser(description='Plot kick probability vs Elo rank for the opponent pool')
    parser.add_argument('run_dir', nargs='?', default=None, help='training run dir (default: latest 递增 run)')
    parser.add_argument('--T', type=float, default=DEFAULT_T, help=f'softmax temperature (default {DEFAULT_T:g})')
    parser.add_argument('--root', default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                       '..', '..', 'logs', 'combat'),
                        help='logs/combat root used when run_dir is omitted')
    args = parser.parse_args()

    run_dir = args.run_dir or find_run_dir(os.path.abspath(args.root))
    raw, pool = load_pool(run_dir)

    names = sorted(pool, key=lambda k: pool[k])
    elos = np.array([pool[k] for k in names], dtype=np.float64)
    probs = kick_probabilities(elos, args.T)
    ranks = np.arange(1, len(names) + 1)

    print(f'Run dir : {run_dir}')
    print(f'Pool    : {len(pool)} NN + {sum(k.startswith("Rule") for k in raw)} Rule (Rule excluded from kick)')
    print(f'T       : {args.T:g}    mean Elo: {elos.mean():.1f}')
    print(f'Weakest : {names[0]} (Elo {elos[0]:.0f})  p={probs[0]:.4f}')
    print(f'Strongest: {names[-1]} (Elo {elos[-1]:.0f})  p={probs[-1]:.4f}')
    print(f'Ratio   : {probs[0] / probs[-1]:.2f} : 1')
    print('\nrank  name             Elo     kick_p')
    for r, n, e, p in zip(ranks, names, elos, probs):
        print(f'{r:4d}  {n:<15s} {e:7.1f}  {p:.4f}')

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                                   gridspec_kw={'height_ratios': [1, 1.4]})
    ax1.plot(ranks, elos, marker='o', ms=4, lw=1.2, color='tab:blue')
    ax1.axhline(elos.mean(), ls='--', lw=1, color='gray', label=f'pool mean {elos.mean():.0f}')
    ax1.set_ylabel('Elo')
    ax1.set_title(f'Opponent pool kick probability (T={args.T:g}, N={len(pool)} NN, sorted by Elo asc)')
    ax1.legend(loc='upper left')
    ax1.grid(alpha=0.3)

    ax2.bar(ranks, probs, color='tab:red', alpha=0.75, width=0.8)
    ax2.axhline(1.0 / len(pool), ls=':', lw=1, color='black',
                label=f'uniform {1.0 / len(pool):.4f}')
    ax2.set_xlabel('Elo rank (1 = weakest, N = strongest)')
    ax2.set_ylabel('Kick probability')
    ax2.set_xlim(0.5, len(pool) + 0.5)

    for r, p, txt in ((1, probs[0], f'weakest {probs[0]:.3f}'),
                      (len(pool), probs[-1], f'strongest {probs[-1]:.3f}')):
        ax2.annotate(txt, xy=(r, p), xytext=(0, 6), textcoords='offset points',
                     ha='left' if r == 1 else 'right', fontsize=9)
    ax2.legend(loc='upper right')
    ax2.grid(alpha=0.3, axis='y')

    fig.tight_layout()
    out_path = os.path.join(run_dir, 'pool_kick_distribution.png')
    fig.savefig(out_path, dpi=150)
    print(f'\nSaved: {out_path}')


if __name__ == '__main__':
    main()
