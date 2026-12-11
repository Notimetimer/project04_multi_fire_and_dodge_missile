"""
就地测试并写测试结果.py

只覆盖这一条调用链（不修改任何被调用文件）：
    多机空战同构训练MAPPO.py      产出 logs/combat/<run>/actor_rein{batch}.pt（同构单份权重）
    VsBaseline_MA_with_homo_test.py  单点测试入口（本脚本沿用其测试协议）
    VsBaseline_MA.py              test_worker（本脚本直接调用）

用途：训练期每 test_interval_dp 才测一次，点太稀；本脚本从权重目录里等间距抽
N_SAMPLED 个 checkpoint，批量对规则智能体测试，补齐曲线。

输入常量：
1、初始队形列表（双方一致），wall / v / wedge，默认 ['wall']
2、dt_maneuver，默认 0.5
3、每组重复测试轮次，默认 5
4、等间距抽取的版本数，默认 50（不足则全取，必含最早与最新）
5、测试代号，本脚本只实现 orig（对应 VsBaseline_MA.py）；unooc / center 属于其它调用链
输入变量（命令行或文件内常量覆盖）：
1、规则对手列表，默认 [1, 3]
2、对战规模（双方一致）列表，默认 [2,3,4,6] # [2, 4, 6]
3、加载网络参数的目录，运行前在文件内 RUN_DIR 写死（参考 多机空战同构训练MAPPO.py），不自动搜索
未提到的（弹药挂载、场地顶点、温度等）一律按常量处理。

输出（全部落在权重目录，log 目录不参与 git 同步）：
1、{code}_{formation}_dense_test_records.csv  逐点明细：checkpoint × 规模 × 规则一行
2、{code}_{formation}_dense_test_summary.csv  按 checkpoint × 规模聚合（跨规则平均）
3、{code}_{formation}_dense_test_curve.png    胜率-决策步曲线，每规模一个 subplot
4、重跑时按 (batch, scale, rules_num, formation) 自动跳过已成功测过的点

用法示例：
    python TrainAndTests/Combats/就地测试并写测试结果.py --run-dir logs/combat/<run> --samples 30
"""

import os
import sys
import csv
import glob
import re
import json
import time
import argparse
import datetime
import traceback
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (PROJECT_ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _context import load_init_states, load_obs_dims

# ============================== 输入常量 ==============================
TEST_CODE = 'orig'                 # 只实现 orig：VsBaseline_MA.py 的 test_worker
SUPPORTED_CODES = {'orig': 'VsBaseline_MA.py'}   # unooc / center 属于其它调用链，本脚本不支持
FORMATIONS = ['wall', 'v']              # 初始队形（红蓝一致）
DT_MANEUVER = 0.4                  # 决策/机动步长（秒）
N_EPISODES = 5                     # 每个测试点重复场次
N_SAMPLED = 50                    # 等间距抽取的 checkpoint 数
PARALLEL_WORKERS = 20              # 并行进程数（= 同时在跑的测试点数）
TEMPERATURE = 0.3                  # 采样温度（与 VsBaseline_MA_with_homo_test.py 一致）

# ============================== 输入变量默认值 ==============================
RULE_IDS = [1, 3]                  # 规则对手编号
SCALES = [4, 6] # [2, 4, 6]     # 对战规模（双方一致）
# 指定加载网络参数的目录（显式写死，不自动搜索）。切换实验时注释掉一段、放开另一段即可。
RUN_DIR = os.path.join(r"D:\3_Machine_Learning_in_Python\project04_multi_fire_and_dodge_missile\logs\combat",
    r"4APPO_homo_SLA_1_blackboard_1_specR_1-run-20261208-153424")
"""
4APPO_homo_SLA_1_blackboard_1_specR_1-run-20261208-153424
4APPO_homo_SLA_1_blackboard_1_specR_1-run-20261209-092841
"""
# 2V2训练出的结果，可以部署但在6V6下难堪大用
# """
# 2APPO_homo_SLA_1_blackboard_1-run-20261119-210736
# 2APPO_homo_SLA_1_blackboard_1-run-20261121-001044
# 2APPO_homo_SLA_1_blackboard_1-run-20261121-223540
# 2APPO_homo_SLA_1_blackboard_1-run-20261127-222955
# 2APPO_homo_SLA_1_blackboard_1-run-20261201-194743

# 2APPO_homo_SLA_1_blackboard_1-run-20261127-222955
# """

# ============================== 其它固定量 ==============================
DT_MOVE = 0.07
MIN_ALT_SAFE = 2000
MAX_EPISODE_LEN = 15 * 60
R_CAGE = 62.00e3

_CSV_FIELDS = ['formation', 'code', 'batch', 'dec_steps', 'scale', 'rules_num',
               'episodes', 'wins', 'loses', 'draws', 'score', 'kill_count',
               'die_count', 'kd', 'perish_togethers', 'status', 'error',
               'ckpt_path', 'timestamp']


# ----------------------------------------------------------------------
# 权重目录与 checkpoint 抽取
# ----------------------------------------------------------------------
def _resolve_run_dir(cli_run_dir=None):
    """优先命令行 --run-dir，其次文件内常量 RUN_DIR；两者都没有时直接报错。

    这里刻意不做自动搜索：logs/combat 下同时存在 MAPPO / MLP1 / HANATTN 等目录，
    任何模糊匹配都可能选到别的算法权重（"MAPPO_homo" 里含 "APPO_homo"），
    导致 strict load_state_dict 全部失败。目录请按 多机空战同构训练MAPPO.py 的写法显式写死。"""
    run_dir = cli_run_dir or RUN_DIR
    if not run_dir:
        raise FileNotFoundError(
            '未指定权重目录：请改文件内 RUN_DIR，或用 --run-dir 显式指定（本脚本不自动搜索）')
    return os.path.abspath(run_dir)


def _list_checkpoints(run_dir):
    """只认同构命名 actor_rein{batch}.pt；actor_rein{batch}_{id}.pt 因锚定结尾天然排除。"""
    items = []
    for f in glob.glob(os.path.join(run_dir, 'actor_rein*.pt')):
        m = re.match(r'^actor_rein(\d+)\.pt$', os.path.basename(f))
        if m:
            items.append((int(m.group(1)), f))
    items.sort(key=lambda x: x[0])
    return items


def _sample_evenly(items, n):
    """等间距抽 n 个（必含首尾）；n 为 None 或 >= len 时全取。"""
    if not items:
        return []
    if n is None or n <= 0 or n >= len(items):
        return list(items)
    if n == 1:
        return [items[-1]]
    idx = []
    for i in range(n):
        j = round(i * (len(items) - 1) / (n - 1))
        if not idx or j != idx[-1]:
            idx.append(j)
    return [items[j] for j in idx]


def _load_dec_steps(run_dir):
    """读取训练期落盘的 save_point_steps.json：{actor_rein{batch}: 决策步数}。"""
    path = os.path.join(run_dir, 'save_point_steps.json')
    if not os.path.exists(path):
        print('[WARN] 未找到 save_point_steps.json，曲线横轴回退为 checkpoint batch')
        return {}
    try:
        with open(path, 'r', encoding='utf-8') as f:
            raw = json.load(f)
        out = {}
        for k, v in raw.items():
            m = re.match(r'^actor_rein(\d+)$', str(k))
            if m:
                out[int(m.group(1))] = int(v)
        return out
    except Exception as e:
        print(f'[WARN] 解析 save_point_steps.json 失败，横轴回退为 batch：{e}')
        return {}


def _enm_chosen_from_dir(run_dir):
    """训练目录名里带 blackboard_{0|1} 时按它覆盖支路开关；否则跟随 mask_config.json。"""
    m = re.search(r'blackboard_(\d+)', os.path.basename(run_dir))
    return int(m.group(1)) if m else None


def _preflight(ckpt_path, enm_chosen_override=None):
    """开跑前用抽样里的最新 checkpoint 试载 ActorWrapper，提前暴露权重结构不匹配。
    只比对键名与形状，不做前向；不一致时打印缺失/多余/形状不符的具体键并退出。
    这样“选错目录 / 网络结构已变更”只需要失败一次，而不是每个测试点各失败一次。"""
    import torch
    from Algorithms.ActorWithATTN import ActorWrapper

    fixed_dim, enm_shape, ally_shape = load_obs_dims()
    actor = ActorWrapper(fixed_dim=fixed_dim, enm_shape=enm_shape, ally_shape=ally_shape,
                         device=torch.device('cpu'), enm_chosen_override=enm_chosen_override)
    model_sd = actor.state_dict()
    try:
        ckpt_sd = torch.load(ckpt_path, map_location='cpu')
    except Exception as e:
        raise SystemExit(f'[预检失败] 无法读取 checkpoint {ckpt_path}\n  {type(e).__name__}: {e}')
    if not isinstance(ckpt_sd, dict) or not all(torch.is_tensor(v) for v in ckpt_sd.values()):
        raise SystemExit(f'[预检失败] {ckpt_path} 不是单份 state_dict（同构链要求 dict[str, Tensor]）')

    model_keys, ckpt_keys = set(model_sd), set(ckpt_sd)
    missing = sorted(model_keys - ckpt_keys)
    unexpected = sorted(ckpt_keys - model_keys)
    shape_bad = [(k, tuple(model_sd[k].shape), tuple(ckpt_sd[k].shape))
                 for k in sorted(model_keys & ckpt_keys)
                 if tuple(model_sd[k].shape) != tuple(ckpt_sd[k].shape)]
    if not (missing or unexpected or shape_bad):
        print(f'[预检通过] {os.path.basename(ckpt_path)} 与当前 ActorWrapper 完全一致'
              f'（{len(model_sd)} 个张量）')
        return

    def _brief(items, fmt, n=10):
        lines = ['    ' + fmt(x) for x in items[:n]]
        if len(items) > n:
            lines.append(f'    ...（还有 {len(items) - n} 条）')
        return '\n'.join(lines)

    msg = [f'[预检失败] checkpoint 与当前 ActorWrapper 不匹配：{ckpt_path}',
           f'  权重张量 {len(ckpt_sd)} 个，模型张量 {len(model_sd)} 个']
    if missing:
        msg += [f'  缺失键 {len(missing)} 个：', _brief(missing, lambda k: k)]
    if unexpected:
        msg += [f'  多余键 {len(unexpected)} 个：', _brief(unexpected, lambda k: k)]
    if shape_bad:
        msg += [f'  形状不符 {len(shape_bad)} 个：',
                _brief(shape_bad, lambda t: f'{t[0]}  模型{t[1]} vs 权重{t[2]}')]
    # 常见原因：键数远少于当前网络 → 多半是把别的算法目录当成了 APPO 同构目录
    if missing and len(ckpt_sd) < len(model_sd) // 2:
        msg.append('  提示：权重明显少于当前网络，通常是把其它算法目录（如 MAPPO/MLP1/HANATTN）'
                   '误当成 APPO 同构目录，请用 --run-dir 显式指定 2APPO_homo_* 目录。')
    raise SystemExit('\n'.join(msg))


# ----------------------------------------------------------------------
# 单点测试（子进程内执行；所有入参可 pickle，权重路径在子进程里再 load）
# ----------------------------------------------------------------------
def _run_one(task):
    # 子进程限单线程，避免 20 个进程互相抢超线程导致整体变慢
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    import torch
    torch.set_num_threads(1)

    from VsBaseline_MA import test_worker

    # env_args 只用到 max_episode_len / R_cage，用轻量命名空间即可
    class _EnvArgs:
        pass

    env_args = _EnvArgs()
    env_args.max_episode_len = task['max_episode_len']
    env_args.R_cage = task['r_cage']

    row = {
        'formation': task['formation'], 'code': task['code'],
        'batch': task['batch'], 'dec_steps': task['dec_steps'],
        'scale': task['scale'], 'rules_num': task['rules_num'],
        'episodes': task['episodes'], 'ckpt_path': task['ckpt_path'],
        'timestamp': datetime.datetime.now().isoformat(sep=' ', timespec='seconds'),
        'status': 'failed', 'error': '',
        'wins': 0, 'loses': 0, 'draws': 0, 'score': 0.0,
        'kill_count': 0, 'die_count': 0, 'kd': float('nan'), 'perish_togethers': 0,
    }
    try:
        state_dict = torch.load(task['ckpt_path'], map_location='cpu')
        scale = int(task['scale'])
        stats = test_worker(
            state_dict, int(task['rules_num']), env_args,
            device_name='cpu', num_runs=int(task['episodes']),
            vertices=task['vertices'],
            save_record=False,          # 必须 False：否则会清空/写 acmi_records，并行时互相踩
            use_tacview=0,
            dt_move=task['dt_move'], dt_maneuver=task['dt_maneuver'],
            action_cycle_multiplier=1, min_alt_safe=task['min_alt_safe'],
            red_init_num=scale, blue_init_num=scale,
            red_init_ammo=task['red_init_ammo'], blue_init_ammo=task['blue_init_ammo'],
            red_alive_num=scale, blue_alive_num=scale,
            red_init_formation=task['formation'], blue_init_formation=task['formation'],
            temperature=task['temperature'],
            enm_chosen_override=task['enm_chosen_override'],
        )
        row.update({
            'status': 'ok',
            'wins': int(stats['wins']), 'loses': int(stats['loses']), 'draws': int(stats['draws']),
            'score': float(stats['result']),
            'kill_count': int(stats['kill_count']), 'die_count': int(stats['die_count']),
            'perish_togethers': int(stats['perish_togethers']),
        })
        row['kd'] = (row['kill_count'] / row['die_count']) if row['die_count'] > 0 else float('nan')
    except Exception as e:
        row['error'] = f'{type(e).__name__}: {e}'
        row['traceback'] = traceback.format_exc()
    return row


# ----------------------------------------------------------------------
# CSV 读写（只由主进程写，避免并发写同一文件）
# ----------------------------------------------------------------------
def _records_path(run_dir, formation):
    return os.path.join(run_dir, f'{TEST_CODE}_{formation}_dense_test_records.csv')


def _load_done(path):
    """已成功测过的 (batch, scale, rules_num, formation)；失败行会在重跑时自动重试。"""
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, 'r', newline='', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r.get('status') != 'ok':
                continue
            try:
                done.add((int(r['batch']), int(r['scale']), int(r['rules_num']), r['formation']))
            except (KeyError, ValueError):
                continue
    return done


def _record_key(row):
    """记录唯一键：(batch, scale, rules_num, formation) 相同即视为同一条。"""
    return (int(row['batch']), int(row['scale']), int(row['rules_num']), row['formation'])


def _row_priority(row):
    """同键去重优先级：status=ok 永远优先于 failed；同状态取时间戳更晚的一行。"""
    ok = 1 if row.get('status') == 'ok' else 0
    return (ok, str(row.get('timestamp', '')))


def _load_rows_indexed(path):
    """按唯一键索引已有记录：同键多行时 ok 优先、其次取时间戳更晚的，
    避免已有的成功结果被后来的失败行覆盖（续测时也就不会重复跑已完成的组）。"""
    idx = {}
    for r in _read_all_rows(path):
        try:
            key = _record_key(r)
        except (KeyError, ValueError):
            continue
        old = idx.get(key)
        if old is None or _row_priority(r) >= _row_priority(old):
            idx[key] = r
    return idx


def _write_rows(path, idx):
    """整表重写（非追加）：键相同的旧行被新结果覆盖，其余行保持原相对顺序。"""
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=_CSV_FIELDS, extrasaction='ignore')
        w.writeheader()
        w.writerows(idx.values())
        f.flush()
    os.replace(tmp, path)


def _read_all_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, 'r', newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def _fmt_duration(seconds):
    """秒 -> 'Xh Ym Zs'（时/分/秒全显式，秒保留一位小数）。"""
    seconds = max(0.0, float(seconds))
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f'{h}h {m}m {s:.1f}s'


# ----------------------------------------------------------------------
# 汇总与绘图
# ----------------------------------------------------------------------
def _write_summary(run_dir, formation):
    """把明细按 (batch, scale) 跨规则聚合，写 *_dense_test_summary.csv。"""
    rows = [r for r in _read_all_rows(_records_path(run_dir, formation)) if r.get('status') == 'ok']
    if not rows:
        return None
    groups = {}
    for r in rows:
        key = (int(r['batch']), int(r['scale']))
        g = groups.setdefault(key, {'steps': int(r['dec_steps']) if r['dec_steps'] not in ('', 'None') else -1,
                                    'episodes': 0, 'wins': 0, 'loses': 0, 'draws': 0,
                                    'kill': 0, 'die': 0, 'perish': 0})
        g['episodes'] += int(r['episodes'])
        g['wins'] += int(r['wins']); g['loses'] += int(r['loses']); g['draws'] += int(r['draws'])
        g['kill'] += int(r['kill_count']); g['die'] += int(r['die_count'])
        g['perish'] += int(r['perish_togethers'])

    out_path = os.path.join(run_dir, f'{TEST_CODE}_{formation}_dense_test_summary.csv')
    fields = ['batch', 'dec_steps', 'scale', 'episodes', 'wins', 'loses', 'draws',
              'score', 'kill_count', 'die_count', 'kd']
    with open(out_path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for (batch, scale), g in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            n = max(g['episodes'], 1)
            w.writerow({
                'batch': batch, 'dec_steps': g['steps'], 'scale': scale, 'episodes': g['episodes'],
                'wins': g['wins'], 'loses': g['loses'], 'draws': g['draws'],
                'score': round((g['wins'] + 0.5 * g['draws']) / n, 4),
                'kill_count': g['kill'], 'die_count': g['die'],
                'kd': round(g['kill'] / g['die'], 3) if g['die'] > 0 else 'inf',
            })
    return out_path


def _plot_curves(run_dir, formation, scales):
    """每个规模一个 subplot：横轴决策步，纵轴综合得分率（跨规则平均）。输出 PNG。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    summary_path = os.path.join(run_dir, f'{TEST_CODE}_{formation}_dense_test_summary.csv')
    if not os.path.exists(summary_path):
        print('[WARN] 没有 summary，跳过绘图')
        return None
    with open(summary_path, 'r', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None

    fig, axes = plt.subplots(len(scales), 1, figsize=(9, 2.6 * len(scales)), squeeze=False, sharey=True)
    for ax, scale in zip(axes[:, 0], scales):
        pts = [(float(r['dec_steps']) if r['dec_steps'] not in ('', '-1') else float(r['batch']),
                float(r['score'])) for r in rows if int(r['scale']) == scale]
        pts.sort()
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker='o', ms=3, lw=1.2)
        ax.axhline(0.5, color='gray', ls='--', lw=0.8)
        ax.set_ylim(0, 1)
        ax.set_ylabel('score')
        ax.set_title(f'{scale}v{scale} vs rules {RULE_IDS}', fontsize=9)
        ax.grid(alpha=0.3)
    axes[-1, 0].set_xlabel('decision steps')
    fig.suptitle(f'{TEST_CODE} / formation={formation} / dense test', fontsize=11)
    fig.tight_layout()
    out = os.path.join(run_dir, f'{TEST_CODE}_{formation}_dense_test_curve.png')
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser('就地测试并写测试结果（主方法 MAPPO 同构链）')
    parser.add_argument('--run-dir', default=None, help='临时覆盖文件内 RUN_DIR；不自动搜索')
    parser.add_argument('--formations', nargs='+', default=None, help='初始队形列表')
    parser.add_argument('--scales', nargs='+', type=int, default=None, help='对战规模列表')
    parser.add_argument('--rules', nargs='+', type=int, default=None, help='规则对手编号')
    parser.add_argument('--episodes', type=int, default=None, help='每点重复场次')
    parser.add_argument('--samples', type=int, default=None, help='等间距抽取的 checkpoint 数')
    parser.add_argument('--workers', type=int, default=None, help='并行进程数')
    parser.add_argument('--dt-maneuver', type=float, default=None, help='决策步长（秒）')
    parser.add_argument('--no-plot', action='store_true', help='只写 CSV，不画图')
    args = parser.parse_args()

    if TEST_CODE not in SUPPORTED_CODES:
        raise ValueError(f'不支持的测试代号 {TEST_CODE}，仅支持 {list(SUPPORTED_CODES)}')

    run_dir = _resolve_run_dir(args.run_dir)
    formations = args.formations or FORMATIONS
    scales = args.scales or SCALES
    rule_ids = args.rules or RULE_IDS
    episodes = args.episodes if args.episodes is not None else N_EPISODES
    n_samples = args.samples if args.samples is not None else N_SAMPLED
    workers = args.workers if args.workers is not None else PARALLEL_WORKERS
    dt_maneuver = args.dt_maneuver if args.dt_maneuver is not None else DT_MANEUVER

    cfg = load_init_states()
    vertices = cfg['vertices']
    enm_chosen = _enm_chosen_from_dir(run_dir)

    ckpts = _list_checkpoints(run_dir)
    if not ckpts:
        raise FileNotFoundError(f'{run_dir} 下没有同构 actor_rein{{batch}}.pt')
    picked = _sample_evenly(ckpts, n_samples)
    dec_steps_map = _load_dec_steps(run_dir)

    # 先打印完整测试条件表
    print('=' * 78)
    print('就地测试条件')
    print('=' * 78)
    print(f'  权重目录        : {run_dir}')
    print(f'  测试代号        : {TEST_CODE} -> {SUPPORTED_CODES[TEST_CODE]}')
    print(f'  可用 checkpoint : {len(ckpts)} 个（batch {ckpts[0][0]}..{ckpts[-1][0]}）')
    print(f'  抽样            : {len(picked)} 个 -> batch {[b for b, _ in picked]}')
    print(f'  队形            : {formations}')
    print(f'  规模            : {scales}')
    print(f'  规则对手        : {rule_ids}')
    print(f'  每点场次        : {episodes}')
    print(f'  dt_maneuver     : {dt_maneuver}s   temperature={TEMPERATURE}')
    print(f'  enm_chosen 覆盖 : {enm_chosen}（目录名 blackboard_*；None 则跟随 mask_json）')
    print(f'  并行进程        : {workers}')
    print('=' * 78)

    # 开跑前预检：用最新 checkpoint 试载一次，结构不匹配就直接退出
    _preflight(picked[-1][1], enm_chosen)

    # 组装任务，并按已成功记录跳过
    total_tasks, skipped = [], 0
    for formation in formations:
        done = _load_done(_records_path(run_dir, formation))
        for batch, path in picked:
            for scale in scales:
                for rule in rule_ids:
                    if (batch, scale, rule, formation) in done:
                        skipped += 1
                        continue
                    total_tasks.append({
                        'ckpt_path': path, 'batch': batch, 'scale': scale, 'rules_num': rule,
                        'formation': formation, 'code': TEST_CODE, 'episodes': episodes,
                        'dec_steps': dec_steps_map.get(batch, batch),
                        'vertices': vertices,
                        'dt_move': DT_MOVE, 'dt_maneuver': dt_maneuver,
                        'min_alt_safe': MIN_ALT_SAFE,
                        'max_episode_len': MAX_EPISODE_LEN, 'r_cage': R_CAGE,
                        'red_init_ammo': cfg['red_init_ammo'], 'blue_init_ammo': cfg['blue_init_ammo'],
                        'temperature': TEMPERATURE, 'enm_chosen_override': enm_chosen,
                    })
    print(f'待测 {len(total_tasks)} 个点（已跳过 {skipped} 个已成功记录）')
    print(f'预计 {len(total_tasks) * episodes} 场对抗\n')

    t_start = time.time()
    if total_tasks:
        t0 = time.time()
        t_test = 0.0
        # 同时最多 workers 个点在跑；结果按到达顺序落盘，Ctrl+C 中断不丢已完成结果
        writers = {f: _records_path(run_dir, f) for f in formations}
        for p in writers.values():
            if not os.path.exists(p):
                with open(p, 'w', newline='', encoding='utf-8-sig') as f:
                    csv.DictWriter(f, fieldnames=_CSV_FIELDS).writeheader()
        # 已有记录按唯一键建索引，新结果同键覆盖，不再追加重复行
        row_idx = {f: _load_rows_indexed(p) for f, p in writers.items()}
        ctx = mp.get_context('spawn')
        try:
            with ctx.Pool(processes=max(1, min(workers, len(total_tasks)))) as pool:
                for i, row in enumerate(pool.imap_unordered(_run_one, total_tasks, chunksize=1), 1):
                    _fm = row['formation']
                    row_idx[_fm][_record_key(row)] = row
                    _write_rows(writers[_fm], row_idx[_fm])
                    tag = 'OK ' if row['status'] == 'ok' else 'ERR'
                    extra = f"score={row['score']:.2f}" if row['status'] == 'ok' \
                        else row['error'][:200].replace('\n', ' ')
                    print(f'[{i}/{len(total_tasks)}] {tag} batch={row["batch"]} '
                          f'{row["scale"]}v{row["scale"]} rule={row["rules_num"]} {extra} '
                          f'({time.time() - t0:.0f}s)')
        finally:
            # 即使 Ctrl+C 中断也记下已跑的耗时
            t_test = time.time() - t0
    else:
        t_test = 0.0
        print('没有需要新测的点（全部命中已有记录）')

    # 汇总 + 绘图
    for formation in formations:
        s = _write_summary(run_dir, formation)
        if s:
            print(f'汇总已写入：{s}')
        if not args.no_plot:
            p = _plot_curves(run_dir, formation, scales)
            if p:
                print(f'曲线已写入：{p}')

    # 测试总耗时（小时/分钟/秒）：打印并落一份 json 供事后反查
    total_seconds = time.time() - t_start
    timing = {
        'run_dir': run_dir,
        'started_at': datetime.datetime.fromtimestamp(t_start).isoformat(sep=' ', timespec='seconds'),
        'finished_at': datetime.datetime.now().isoformat(sep=' ', timespec='seconds'),
        'total_seconds': round(total_seconds, 1),
        'total_hms': _fmt_duration(total_seconds),
        'test_seconds': round(t_test, 1),
        'test_hms': _fmt_duration(t_test),
        'tasks_run': len(total_tasks),
        'tasks_skipped': skipped,
        'episodes_per_point': episodes,
        'formations': formations,
        'scales': scales,
        'rules': rule_ids,
        'sampled_checkpoints': len(picked),
    }
    timing_path = os.path.join(run_dir, f'{TEST_CODE}_dense_test_timing.json')
    with open(timing_path, 'w', encoding='utf-8') as f:
        json.dump(timing, f, ensure_ascii=False, indent=2)

    print('\n' + '=' * 78)
    print(f'测试总耗时：{_fmt_duration(total_seconds)}'
          f'（其中实际仿真测试 {_fmt_duration(t_test)}；'
          f'本批 {len(total_tasks)} 点，跳过 {skipped} 点）')
    print(f'耗时记录已写入：{timing_path}')
    print('=' * 78)


if __name__ == '__main__':
    mp.freeze_support()
    main()
