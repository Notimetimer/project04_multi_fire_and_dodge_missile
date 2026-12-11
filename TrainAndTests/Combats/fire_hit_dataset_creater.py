"""fire_hit_dataset_creater.py

用途：为开火头（BCE 监督）离线采集 D_f 数据集，供 HanSAC / MAPPO-HANATTN 训练启动时预填充。

场景与协议：
  - 4V4（red_init_num=4, blue_init_num=4），回合上限 15 min；
  - 红方：随机策略 = 每架红机一个随机初始化、不加载权重的 ActorWrapper（同 BasicRules_Homo带Actor测试.py）；
  - 蓝方：basic_rules，规则按回合轮转 1->2->3->4->5（rule0 除外）；
  - 弹药：红方满弹（RED_AMMO），蓝方不挂弹（blue_init_ammo=0），红方不会被击落，一局可打满弹药；
    [2026-12-10 变更] 蓝方同样满弹（BLUE_AMMO=4）：规则蓝方照常开火，红蓝双方的有效开火记录都入库。
  - 记录：每回合收集"已结算"的开火记录（hit_record ∈ {0,1}；None=导弹仍在途，终局由环境删除），
    [2026-12-10 变更] 采集对象为红蓝双方（各用自身视角的 fire_obs，与同构共享权重兼容）；
    单条记录与训练器 fire buffer 完全同构：
        {'fire_obs': agent_input 快照(dict: fixed/enm/ally/...), 'enm_idx': int, 'hit_record': 0/1}
  - 停止：累计样本数 >= TARGET_TOTAL 且命中数 >= TARGET_HITS；或达到 MAX_EPISODES 上限。

输出目录：TrainAndTests/Combats/Fire_Hit_Datasets/
  fire_hit_dataset_4v4_<total>s_<hits>h_<ts>.pkl   最终数据集（pickle: list[dict]，含未命中与命中）
  fire_hit_dataset_4v4_<...>_meta.json             采集配置与统计（可追溯）
  fire_hit_partial_<ts>.pkl                        每回合覆盖的中间快照（防中断丢数据）
"""

import numpy as np
from math import *
import torch
import argparse
import sys
import os
import copy
import pickle
import json
import time
import random

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_root)

from Envs.Tasks.ChooseStrategyEnv_terminate_and_reward import *  # noqa: F401,F403
from Math_calculates.sub_of_angles import *  # noqa: F401,F403
from BasicRules_Homo import basic_rules
from Algorithms.ActorWithATTN import ActorWrapper
from _context import take_some_of_rule_inputs, load_obs_dims, stack_field, load_init_states  # noqa: F401

# 是否考虑视野限制
POMDP = 1
# 时间步长（与训练链路一致）
DT_MOVE = 0.07
DT_MANEUVER = 1
# 采集阶段不做可视化（0=关闭；2=静默写 acmi，会产生大量文件且拖慢速度）
USE_TACVIEW = 0

# 采集规模与目标
RED_NUM = 4
BLUE_NUM = 4
RED_AMMO = 4          # 红方满弹
# [2026-12-10] 蓝方也挂弹：规则蓝方同样会产生有效开火记录，红蓝双方记录都进数据集（同构观测，权重共享）
BLUE_AMMO = 4         # 蓝方满弹（原为 0）
BLUE_RULES = [1, 2, 3, 4, 5]   # rule0 除外，其余轮转
TARGET_TOTAL = 1000   # 有效开火样本总数
TARGET_HITS = 100     # 其中命中样本下限
MAX_EPISODES = 800    # 回合上限（兜底，防止无限跑）

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Fire_Hit_Datasets')


def creat_initial_state():
    """红蓝初始出生状态（与 BasicRules_Homo带Actor测试.py 完全一致）。"""
    blue_height = 9000
    red_height = 9000
    red_psi = pi / 2
    blue_psi = -red_psi
    red_N = 0
    red_E = -55e3
    blue_N = red_N
    blue_E = -red_E
    DEFAULT_RED_BIRTH_STATE = {'position': np.array([red_N, red_height, red_E]), 'psi': red_psi}
    DEFAULT_BLUE_BIRTH_STATE = {'position': np.array([blue_N, blue_height, blue_E]), 'psi': blue_psi}
    return DEFAULT_RED_BIRTH_STATE, DEFAULT_BLUE_BIRTH_STATE


def collect_resolved_fire_records(env, uav_ids):
    """取走并清空指定飞机的已结算开火记录，只保留与训练器 fire buffer 同构的三个字段。

    [2026-12-10] 传入 env.UAV_ids 即可同时采集红蓝双方记录：
    记录里的 fire_obs/enm_idx 都是射击者自身视角，与同构共享权重兼容。
    返回 (records, side_counts)，side_counts 只用于统计，不写入数据集。
    """
    out = []
    side_counts = {'r': 0, 'b': 0}
    for rid in uav_ids:
        uav = env.find_uav_with_id(rid)
        for r in getattr(uav, 'fire_hit_records', []):
            if r.get('hit_record') is None:
                continue
            out.append({
                'fire_obs': copy.deepcopy(r['fire_obs']),
                'enm_idx': int(r['enm_idx']),
                'hit_record': int(r['hit_record']),
            })
            side_counts[uav.side] = side_counts.get(uav.side, 0) + 1
        uav.fire_hit_records = []   # 收集后清空，防止 reset 未重建对象时下一场重复收集
    return out, side_counts


def save_dataset(records, hits, episodes, rule_hist, ts, partial=False, side_totals=None):
    """落盘：返回写出的文件路径。partial=True 时写中间快照。"""
    os.makedirs(OUT_DIR, exist_ok=True)
    if partial:
        path = os.path.join(OUT_DIR, f'fire_hit_partial_{ts}.pkl')
    else:
        path = os.path.join(OUT_DIR, f'fire_hit_dataset_4v4_{len(records)}s_{hits}h_{ts}.pkl')
    with open(path, 'wb') as f:
        pickle.dump(records, f, protocol=4)
    if not partial:
        meta = {
            'created_at': ts,
            'scene': {'red_num': RED_NUM, 'blue_num': BLUE_NUM,
                      'red_ammo': RED_AMMO, 'blue_ammo': BLUE_AMMO,
                      'blue_rules': BLUE_RULES, 'rule_rotation': True,
                      'pomdp': POMDP, 'dt_move': DT_MOVE, 'dt_maneuver': DT_MANEUVER},
            'red_policy': 'random-init ActorWithATTN (no pretrained weights)',
            'blue_policy': 'basic_rules (fires when gate passes; both sides recorded)',
            'side_totals': side_totals if side_totals is not None else {},
            'targets': {'total': TARGET_TOTAL, 'hits': TARGET_HITS, 'max_episodes': MAX_EPISODES},
            'stats': {'total': len(records), 'hits': int(hits), 'misses': int(len(records) - hits),
                      'hit_rate': float(hits / max(1, len(records))), 'episodes': int(episodes),
                      'episodes_by_rule': {str(k): int(v) for k, v in rule_hist.items()}},
            'record_schema': {'fire_obs': 'agent_input dict (fixed/enm/ally/...)',
                              'enm_idx': 'int, 目标敌机在 enm 槽位中的下标',
                              'hit_record': 'int, 1=命中 0=脱靶'},
        }
        with open(path.replace('.pkl', '_meta.json'), 'w', encoding='utf-8') as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser("fire-hit dataset creator")
    parser.add_argument('--target-total', type=int, default=TARGET_TOTAL, help='有效开火样本总数目标')
    parser.add_argument('--target-hits', type=int, default=TARGET_HITS, help='命中样本下限')
    parser.add_argument('--max-episodes', type=int, default=MAX_EPISODES, help='回合数上限（兜底）')
    parser.add_argument('--seed', type=int, default=0, help='随机种子（红方初始化/初始位置/规则轮转起点）')
    cli = parser.parse_args()

    random.seed(cli.seed)
    np.random.seed(cli.seed)
    torch.manual_seed(cli.seed)

    print("\n根目录为：", project_root, "\n")
    args = argparse.Namespace()
    args.max_episode_len = 15 * 60
    args.R_cage = 62.00e3

    vertices = load_init_states()['vertices']
    env = ChooseStrategyEnv(args, tacview_show=USE_TACVIEW, vertices=vertices)
    env.dt_move = DT_MOVE
    env.dt_maneuver = DT_MANEUVER
    env.min_alt_safe = 2000
    device = torch.device("cpu")

    dataset = []          # list[dict]，与训练器 fire buffer 同构
    hit_total = 0
    side_totals = {'r': 0, 'b': 0}   # 红/蓝各自贡献的有效记录数（仅统计用）
    rule_hist = {r: 0 for r in BLUE_RULES}
    ts = time.strftime('%Y%m%d-%H%M%S')
    t_bias = 0
    actor_dict = None
    red_ids = []

    print(f"采集目标：总数≥{cli.target_total}，命中≥{cli.target_hits}，"
          f"红方{RED_NUM}机满弹{RED_AMMO}枚，蓝方{BLUE_NUM}机满弹{BLUE_AMMO}枚（双方记录均入库）")

    try:
        for i_episode in range(cli.max_episodes):
            if len(dataset) >= cli.target_total and hit_total >= cli.target_hits:
                break

            # 蓝方规则按回合轮转 1->2->3->4->5
            blue_rule = BLUE_RULES[i_episode % len(BLUE_RULES)]
            rule_hist[blue_rule] += 1

            ep_start = time.time()
            red_birth, blue_birth = creat_initial_state()
            env.reset(
                red_birth_state=red_birth, blue_birth_state=blue_birth,
                red_init_num=RED_NUM, blue_init_num=BLUE_NUM,
                red_init_ammo=RED_AMMO, blue_init_ammo=BLUE_AMMO,
            )
            red_ids = [i for i in env.UAV_ids if env.find_uav_with_id(i).side == 'r']

            # 首场 reset 后为每架红机建一个独立随机初始化的 ActorWrapper（不加载权重）
            if actor_dict is None:
                actor_dict = {}
                fixed_dim, enm_shape, ally_shape = load_obs_dims()
                for rid in red_ids:
                    actor_dict[rid] = ActorWrapper(
                        fixed_dim=fixed_dim, enm_shape=enm_shape, ally_shape=ally_shape, device=device,
                    )

            maneuver_cmds_all = {}
            target_index_all = {}
            done = False

            steps_of_this_eps = -1
            for count in range(round(args.max_episode_len / env.dt_maneuver)):
                steps_of_this_eps += 1
                if env.running == False or done:
                    break

                # 观测
                agent_inputs_ = {}
                mask_inputs_ = {}
                prim_rule_inputs_ = {}
                for id in env.UAV_ids:
                    # 蓝方也开火后红方可能被击落；死亡机不再取观测/下指令（否则观测与操纵会失效）
                    if env.find_uav_with_id(id).dead:
                        continue
                    agent_input, mask_input, rule_input = env.get_obs(id, pomdp=POMDP)
                    agent_inputs_[id] = agent_input
                    mask_inputs_[id] = mask_input
                    prim_rule_inputs_[id] = copy.deepcopy(rule_input)

                # 智能体决策（每步一次决策：dt_maneuver=1，action_cycle_multiplier=1）
                for id in env.UAV_ids:
                    UAV = env.find_uav_with_id(id)
                    if id not in agent_inputs_:
                        continue
                    if UAV.side == 'r':
                        rule_sub = take_some_of_rule_inputs(prim_rule_inputs_[id])
                        actor_rule = stack_field([rule_sub])
                        with torch.no_grad():
                            actor_out = actor_dict[id].get_action(agent_inputs_[id], mask_inputs_[id], actor_rule)
                        vert = int(actor_out['vert_idx'].item())
                        hor = int(actor_out['hor_idx'].item())
                        fire = int(actor_out['fire'].item())
                        enm_idx = int(actor_out['enm_idx'].item())
                        maneuver_cmds_all[id] = [vert, hor]
                        target_index_all[id] = enm_idx
                        fire_target = enm_idx
                        fire_flag = bool(fire)
                    else:
                        fly_action, fire_action, radar_action = basic_rules(
                            prim_rule_inputs_[id], mask_inputs_[id], rules_num=blue_rule)
                        maneuver_cmds_all[id] = fly_action['do']
                        target_index_all[id] = int(fly_action['at'])
                        fire_target = int(fire_action['at'])
                        fire_flag = bool(fire_action['do'])

                    if fire_flag:
                        try:
                            env.fire_120(id, fire_target, tabu=0)
                        except ValueError as e:
                            # 虚目标/越界索引（规则智能体的 null_token）或无弹时环境抛错，跳过即可
                            print(f"[fire_120 跳过] id={id} {e}")
                    # 雷达全程开
                    env.radar_action(id, 1)

                # 环境更新
                flight_cmds = {}
                for id in env.UAV_ids:
                    # maneuver_cmds_all 跨步保留，死机会留下上一步的旧指令；
                    # 同时要求本步有观测（prim_rule_inputs_ 只在存活机里生成），避免 KeyError
                    if id not in maneuver_cmds_all or id not in prim_rule_inputs_:
                        continue
                    try:
                        flight_cmds[id] = env.maneuver_for_1_enm(
                            id, target_index_all[id], maneuver_cmds_all[id], prim_rule_inputs_[id])
                    except ValueError as e:
                        print(f"[maneuver 跳过] id={id} {e}")
                        flight_cmds[id] = [0.0, 0.0, 0.0]
                env.step(flight_cmds.values())

                # 结算与观测刷新（命中/脱靶在这些调用里回填到 fire_hit_records）
                for id in env.UAV_ids:
                    d, _ = env.combat_terminate_and_reward(id=id, action_cycle_multiplier=1)
                    done = bool(done) or bool(d)
                    if env.find_uav_with_id(id).dead:
                        continue
                    agent_input, mask_input, rule_input = env.get_obs(id, pomdp=POMDP)
                    agent_inputs_[id] = agent_input
                    mask_inputs_[id] = mask_input
                    prim_rule_inputs_[id] = copy.deepcopy(rule_input)

                env.render(t_bias=t_bias)

            # 回合结束：收取本回合新增记录（红蓝双方；记录已按射击者自身视角保存）
            _all_ids = list(env.UAV_ids)
            new_recs, _side_new = collect_resolved_fire_records(env, _all_ids)
            dataset.extend(new_recs)
            new_hits = sum(1 for r in new_recs if r['hit_record'] == 1)
            hit_total += new_hits
            for _k in side_totals:
                side_totals[_k] += int(_side_new.get(_k, 0))

            env.clear_render(t_bias=t_bias)
            t_bias += env.t

            # 中间快照（每回合覆盖，防止长时间采集被中断后全部丢失）
            save_dataset(dataset, hit_total, i_episode + 1, rule_hist, ts, partial=True,
                         side_totals=side_totals)

            print(f"[ep {i_episode + 1}] rule={blue_rule} 本回合 {len(new_recs)} 条"
                  f"（红 {_side_new.get('r', 0)} / 蓝 {_side_new.get('b', 0)}，命中 {new_hits}）"
                  f"| 累计 {len(dataset)}/{cli.target_total}"
                  f"，命中 {hit_total}/{cli.target_hits} | 耗时 {time.time() - ep_start:.1f}s")

    except KeyboardInterrupt:
        print("\n检测到 KeyboardInterrupt，保存已有数据后退出")

    finally:
        env.end_render()
        if dataset:
            final_path = save_dataset(dataset, hit_total, i_episode + 1, rule_hist, ts, partial=False,
                                      side_totals=side_totals)
            print(f"\n数据集已保存：{final_path}")
            print(f"总数 {len(dataset)}（命中 {hit_total}，脱靶 {len(dataset) - hit_total}）"
                  f"，命中率 {hit_total / max(1, len(dataset)):.3f}"
                  f"，红方贡献 {side_totals.get('r', 0)} / 蓝方贡献 {side_totals.get('b', 0)}")
            if len(dataset) < cli.target_total or hit_total < cli.target_hits:
                print(f"[警告] 未达目标（总数<{cli.target_total} 或 命中<{cli.target_hits}），"
                      f"可增大 --max-episodes 后重跑")
        else:
            print("\n未采集到任何有效开火记录")
