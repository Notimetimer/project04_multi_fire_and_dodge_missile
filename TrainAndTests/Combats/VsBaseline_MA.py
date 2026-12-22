"额外输出双杀率"
"""
多智能体基线测试：红方神经网络（ActorWrapper，采样决策） vs 蓝方规则（basic_rules）
以 BasicRules_Homo带Actor测试.py 为蓝本，流程向 BasicRules_Homo.py 靠拢：
测试不存经验池，每帧每机只调一次 get_obs；沿用 test worker(model_state_dict, ...) 接口，
函数内把 state_dict load 到各红机独立的 ActorWrapper；主程序以随机初始化网络传入。

支持同构/异构两种输入：
- 同构：model_state_dict 为单份 state_dict，所有红机共享同一份权重；
- 异构：model_state_dict 为 {id: state_dict}，每架红机按 id 加载各自的权重。
"""

import os
import sys
import numpy as np
import torch
import argparse
import glob
import csv
import time
import random
import re
import pickle
import copy
from math import *

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_root)

from Envs.Tasks.ChooseStrategyEnv_terminate_and_reward import *
from Math_calculates.sub_of_angles import *
from BasicRules_Homo import basic_rules
# from Algorithms.ActorWithATTN_sep_cool import ActorWrapper
from Algorithms.ActorWithATTN import ActorWrapper
from _context import take_some_of_rule_inputs, load_obs_dims, stack_field, load_init_states, append_experience
from _context import load_obs_dims, load_init_states

USE_TACVIEW = 2 # 1 动态显示 2 静默写入 acmi_records

# 是否考虑视野限制
POMDP = 1

def creat_initial_state():
    # 飞机出生状态指定
    blue_height = 9000
    red_height = 9000
    red_psi = pi/2
    blue_psi = - red_psi
    red_N = 0
    red_E = - 55e3
    blue_N = red_N
    blue_E = -red_E
    if np.random.uniform(0, 1) < 0.5: # 随机换边（与 CombatMAPPO_parall_homo 初始状态一致）
        red_E = - red_E
        blue_E = - blue_E
        red_psi = - red_psi
        blue_psi = - blue_psi
    DEFAULT_RED_BIRTH_STATE = {'position': np.array([red_N, red_height, red_E]),
                        'psi': red_psi
                        }
    DEFAULT_BLUE_BIRTH_STATE = {'position': np.array([blue_N, blue_height, blue_E]),
                                'psi': blue_psi
                                }
    return DEFAULT_RED_BIRTH_STATE, DEFAULT_BLUE_BIRTH_STATE


# 初始数量/挂载：显式传参优先，否则统一从 init_states.json 读取
init_cfg = load_init_states()

# ==========================================
# 多智能体测试 Worker：红方神经网络 vs 蓝方规则
# ==========================================
def test_worker(model_state_dict, rules_num,
                env_args, device_name='cpu', num_runs=3,
                vertices=None, save_record=False, use_tacview=USE_TACVIEW,
                dt_move=0.07,
                dt_maneuver=0.2,
                action_cycle_multiplier=1,
                min_alt_safe=2000,
                red_init_num=init_cfg['red_init_num'], blue_init_num=init_cfg['blue_init_num'],
                red_init_ammo=init_cfg['red_init_ammo'], blue_init_ammo=init_cfg['blue_init_ammo'],
                red_alive_num=None, blue_alive_num=None,
                red_init_formation = 'wall', blue_init_formation = 'wall', # 初始队形
                temperature=1.0,  # 玻尔兹曼采样温度，仅本测试函数使用；训练 worker_process 不传此参数
                enm_chosen_override=None,  # enm_chosen 支路开关覆盖：None 跟随 mask_config.json，0/1 直接生效
                mask_availability_setting={'banzai': 1, 'warning': 1},  # 规则强制掩码开关，须与训练端同源
                
                ):
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    """
    红方各机独立 ActorWrapper（共享同一份 model_state_dict），蓝方统一 basic_rules。
    胜负直接读环境端导出的 r_outcome（1 胜 / -1 负 / 0 平，红方视角）。
    """
    device = torch.device(device_name)

    # 防止传入None
    if None in [red_init_num, blue_init_num]:
        red_init_num = init_cfg['red_init_num']
        blue_init_num = init_cfg['blue_init_num']
    
    # save_record=False 时不向硬盘写任何东西：tacview 强制关闭、不清空也不生成 pkl/csv
    test_env = ChooseStrategyEnv(env_args, tacview_show=use_tacview if save_record else 0, vertices=vertices)
    test_env.dt_move = dt_move

    # 启动仿真前清空上次遗留的pkl和csv
    if save_record:
        event_log_dir = os.path.join(project_root, 'acmi_records')
        os.makedirs(event_log_dir, exist_ok=True)
        for pattern in ('*.pkl', '*.csv'):
            for f in glob.glob(os.path.join(event_log_dir, pattern)):
                os.remove(f)

    # 红方每架飞机各用一个独立 actor（加载同一份权重），按 id 索引；蓝方保持规则
    actor_dict = None

    # save_record=True 时的完整经验采集：LocalTrans 跨场次累积，回合末张量化落盘 pkl
    LocalTrans = {}
    fire_hits_log = {}
    last_Actions = {}
    Rewards = {}

    wins = 0
    loses = 0
    draws = 0
    perish_togethers = 0
    episode_times = []  # 记录每场耗时
    t_bias = 0
    R_kill_count = 0
    B_kill_count = 0
    
    try:
        for i_episode in range(num_runs):
            ep_start = time.time()
            print(f"开始第{i_episode+1}场对抗")
            DEFAULT_RED_BIRTH_STATE, DEFAULT_BLUE_BIRTH_STATE = creat_initial_state()
            test_env.reset(
                red_birth_state=DEFAULT_RED_BIRTH_STATE, blue_birth_state=DEFAULT_BLUE_BIRTH_STATE,
                red_init_num=red_init_num, blue_init_num=blue_init_num,
                red_init_ammo=red_init_ammo, blue_init_ammo=blue_init_ammo,
                red_alive_num=red_alive_num, blue_alive_num=blue_alive_num,
                # 红蓝各自独立的位置打乱种子（np.random 已在函数入口固定，序列可复现且场间不同）
                seed=(int(np.random.randint(0, 2**31 - 1)), int(np.random.randint(0, 2**31 - 1))),
                red_init_formation = red_init_formation, blue_init_formation = blue_init_formation, # 初始队形
                )
            # 初始存活的飞机数量
            init_alive_r_in_json = len(test_env.alive_r_uavs)
            init_alive_b_in_json = len(test_env.alive_b_uavs)

            # 首个 episode 按 reset 后的 UAV_ids 初始化各 id 独立的经验池
            if save_record and not LocalTrans:
                for _id in test_env.UAV_ids:
                    LocalTrans[_id] = {'obs': [], 'states': [], 'actions': [],
                                       'next_states': [], 'rewards': [], 'dones': [], 'active_masks': []}
                last_Actions = {id: None for id in test_env.UAV_ids}
                Rewards = {id: None for id in test_env.UAV_ids}

            # 首场 reset 后为每架红机各建一个独立 ActorWrapper 并加载权重，按 id 索引
            if actor_dict is None:
                actor_dict = {}
                red_ids = [i for i in test_env.UAV_ids if test_env.find_uav_with_id(i).side == 'r']
                # 网络维度统一从 env_obs_dims.json 读取（由 读取环境参数并存json.py 生成）
                fixed_dim, enm_shape, ally_shape = load_obs_dims()
                # 支持异构输入：model_state_dict 可以是单份 state_dict（同构，所有红机共享）
                # 或 {id: state_dict}（异构，每架红机加载自己的权重）
                _is_single_sd = isinstance(model_state_dict, dict) and \
                    all(isinstance(v, torch.Tensor) for v in model_state_dict.values())
                for rid in red_ids:
                    actor = ActorWrapper(
                        fixed_dim=fixed_dim, enm_shape=enm_shape, ally_shape=ally_shape, device=device,
                        enm_chosen_override=enm_chosen_override,
                        mask_availability_setting=mask_availability_setting,
                    )
                    if _is_single_sd:
                        # 同构：所有红机共享同一份权重
                        actor.load_state_dict(model_state_dict)
                    else:
                        # 异构：{id: state_dict}，按 id 加载；缺省则用第一份权重兜底
                        if rid in model_state_dict:
                            actor.load_state_dict(model_state_dict[rid])
                        else:
                            actor.load_state_dict(next(iter(model_state_dict.values())))
                    actor.eval()
                    actor_dict[rid] = actor

            # 每场重置“本轮已选敌机”集合；队长=本队 id 最小者，它做决策时开启新一轮并清空记录
            red_enm_index_chosen = set()
            blue_enm_index_chosen = set()
            # red_leader_id = min(test_env.RUAV_ids) if test_env.RUAV_ids else None
            # blue_leader_id = min(test_env.BUAV_ids) if test_env.BUAV_ids else None

            # 各机上一决策步的动作缓存（按 id 保存，供执行阶段逐机取用）
            maneuver_cmds_all = {}
            target_index_all = {}

            # save_record 采集用：上一决策步的 obs/states 快照与导弹计时记录
            Last_Obs = {id: None for id in test_env.UAV_ids}
            Last_States = {id: None for id in test_env.UAV_ids}
            Curr_States = {id: None for id in test_env.UAV_ids}
            Obs = {id: None for id in test_env.UAV_ids}
            attacking_records = {id: [] for id in test_env.UAV_ids}
            tfly_records = {id: [] for id in test_env.UAV_ids}

            done = False

            test_env.dt_move = dt_move
            test_env.dt_maneuver = dt_maneuver
            test_env.min_alt_safe = min_alt_safe

            # 每架飞机逐帧观测记录，mask调试信息合并到事件csv（save_record=False 时不记录）
            agent_obs_records = {
                _id: {
                    'agent_input': [],
                    'mask_input': [],
                    'rule_input': []
                } for _id in test_env.UAV_ids
            } if save_record else None

            # 环境运行一轮的情况
            steps_of_this_eps = -1

            # 一轮仿真开始
            for count in range(round(env_args.max_episode_len / test_env.dt_maneuver)):
                # 回合结束判断
                steps_of_this_eps += 1
                if test_env.running == False or done:
                    # print('回合结束，时间为：', test_env.t, 's')
                    break
                # 获取观测信息（测试不存经验池，每帧每机只调一次 get_obs）
                agent_inputs_ = {}
                mask_inputs_ = {}
                rule_inputs_ = {}

                for id in test_env.UAV_ids:
                    agent_input, mask_input, rule_input = test_env.get_obs(id, pomdp=POMDP)
                    agent_inputs_[id] = agent_input
                    mask_inputs_[id] = mask_input
                    rule_inputs_[id] = rule_input
                    if save_record and steps_of_this_eps % action_cycle_multiplier == 0:
                        agent_obs_records[id]['agent_input'].append(agent_input)
                        agent_obs_records[id]['mask_input'].append(mask_input)
                        agent_obs_records[id]['rule_input'].append(rule_input)
                        # Critic 全局状态 + 决策快照（仅采集模式多调一次 get_obs）
                        Curr_States[id], _, _ = test_env.get_obs(id, reward_fn=1)
                        Obs[id] = copy.deepcopy({"agent_input": agent_input, "mask_input": mask_input,
                                                 "rule_input": take_some_of_rule_inputs(rule_input)})

                # --- 智能体决策 ---
                # 判断是否到达了决策点（每 10 步）
                if steps_of_this_eps % action_cycle_multiplier == 0:
                    for id in test_env.UAV_ids:
                        UAV = test_env.find_uav_with_id(id)

                        # 经验池：上一决策步的 obs/action 配当前 states/reward（上一帧结算得到）
                        if save_record and Last_Obs[id] is not None and steps_of_this_eps > 0:
                            LocalTrans[id] = append_experience(LocalTrans[id], Last_Obs[id], Last_States[id],
                                                               last_Actions[id], Rewards[id], Curr_States[id],
                                                               done=0, active_mask=not UAV.dead)

                        # 决策前把“本轮已被队友选中的敌机”写进本机观测；队长决策时先清空本轮记录

                        # Agent 产生动作：红方走 actor（采样），蓝方走规则
                        if UAV.side == 'r':
                            # rule_inputs 用 take_some_of_rule_inputs 取子集后单样本堆叠成
                            # selector 期望的 dict-of-array（[B=1]）格式
                            actor_rule = stack_field([take_some_of_rule_inputs(rule_inputs_[id])])
                            with torch.no_grad():
                                actor_out = actor_dict[id].get_action(
                                    agent_inputs_[id], mask_inputs_[id], actor_rule,
                                    temperature=temperature)
                            vert = int(actor_out['vert_idx'].item())
                            hor = int(actor_out['hor_idx'].item())
                            fire = int(actor_out['fire'].item())
                            enm_idx = int(actor_out['enm_idx'].item())
                            log_prob_enm = float(actor_out['log_prob_enm'].item())
                            log_prob_act = float(actor_out['log_prob_act'].item())
                            maneuver_cmds_all[id] = [vert, hor]
                            target_index_all[id] = enm_idx
                            fire_target = enm_idx
                            fire_flag = bool(fire)
                        else:
                            # 如果类型是规则智能体而非神经网络
                            fly_action, fire_action, radar_action = basic_rules(rule_inputs_[id], mask_inputs_[id], rules_num=rules_num)
                            vert = int(fly_action["do"][0])
                            hor = int(fly_action["do"][1])
                            fire = int(bool(fire_action["do"]))
                            enm_idx = int(fly_action["at"])
                            log_prob_enm = -1e-6
                            log_prob_act = -1e-6
                            maneuver_cmds_all[id] = fly_action['do']
                            target_index_all[id] = int(fly_action['at'])
                            fire_target = int(fire_action['at'])
                            fire_flag = bool(fire_action['do'])

                        # # 选完改变后续观测，表示有些目标已经被选了，后续决策的时候能看到对应位置的enm_chosen发生变化
                        # # enm_idx 可能等于 enm_num（规则智能体的虚目标/null_token 槽位），越界的不计入
                        # if not UAV.dead and 0 <= enm_idx < len(enm_chosen_vec):
                        #     our_enm_index_chosen.add(enm_idx)
                        
                        # # 【调试】检查状态
                        # if steps_of_this_eps % (10 * action_cycle_multiplier)==0:
                        #     print("ID:", id)
                        #     print("环境侧记录选取结果", test_env.allocatedIDs_r2b if UAV.side == 'r' else test_env.allocatedIDs_b2r)
                        #     print("enm_index_chosen:", red_enm_index_chosen if UAV.side == 'r' else blue_enm_index_chosen)
                        #     print()
                            
                        # 不考虑同时攻击多个目标
                        if fire_flag:
                            try:
                                test_env.fire_120(id, fire_target, tabu=0)
                            except ValueError as e:
                                # 环境端对虚目标/越界索引抛错，这里仅打印不中断（规则智能体会输出 null_token 索引）
                                print(f"[fire_120 警告] {e}")

                        # 雷达全程开
                        test_env.radar_action(id, 1)

                        # 决策瞬间快照，供下一决策步 append_experience 使用
                        if save_record:
                            Last_Obs[id] = copy.deepcopy(Obs[id])
                            Last_States[id] = copy.deepcopy(Curr_States[id])
                            last_Actions[id] = copy.deepcopy({
                                "vert": vert, "hor": hor, "fire": fire, "enm_idx": enm_idx,
                                "log_prob_enm": log_prob_enm, "log_prob_act": log_prob_act,
                            })

                    # 记录本决策时刻各机的导弹攻击计时（get_obs 已逐机刷新这两个属性）
                    if save_record:
                        for id in test_env.UAV_ids:
                            UAV = test_env.find_uav_with_id(id)
                            attacking_records[id].append((test_env.t, dict(getattr(UAV, 'attacking_id2times', {}))))
                            tfly_records[id].append((test_env.t, list(getattr(UAV, 't_fly_list', []))))

                # 循环调用底层控制器，环境更新
                flight_cmds = {}
                for id in test_env.UAV_ids:
                    maneuver_cmds = maneuver_cmds_all[id]
                    target_index = target_index_all[id]
                    try:
                        flight_cmds[id] = test_env.maneuver_for_1_enm(id, target_index, maneuver_cmds, rule_inputs_[id])
                    except ValueError as e:
                        # 环境端对虚目标/越界索引抛错，规则智能体全灭时会输出 null_token 索引，用默认平飞指令兜底
                        print(f"[maneuver_for_1_enm 警告] {e}")
                        flight_cmds[id] = [0.0, 0.0, 0.0]
                test_env.step(flight_cmds.values())  # 环境统一更新

                for id in test_env.UAV_ids: # 每架飞机都调用一遍，保证各自的周期事件都被积累
                    done, reward_dict = test_env.combat_terminate_and_reward(id=id, action_cycle_multiplier=action_cycle_multiplier)
                    if save_record:
                        # 结算后刷新 obs/states，作为下一决策步的 next_states 与快照来源
                        Rewards[id] = sum(reward_dict.values())
                        agent_input, mask_input, rule_input = test_env.get_obs(id, pomdp=POMDP)
                        Curr_States[id], _, _ = test_env.get_obs(id, reward_fn=1)
                        agent_inputs_[id] = agent_input
                        mask_inputs_[id] = mask_input
                        rule_inputs_[id] = rule_input
                        Obs[id] = copy.deepcopy({"agent_input": agent_input, "mask_input": mask_input,
                                                 "rule_input": take_some_of_rule_inputs(rule_input)})

                '''显示运行轨迹'''
                # 可视化
                test_env.render(t_bias=t_bias)

            # 回合结束：补一条 done=1 的终止经验（Last_Obs 为 None 说明本场未产生决策，跳过）
            if save_record:
                for id in test_env.UAV_ids:
                    UAV = test_env.find_uav_with_id(id)
                    if Last_Obs[id] is not None:
                        LocalTrans[id] = append_experience(LocalTrans[id], Last_Obs[id], Last_States[id],
                                                           last_Actions[id], Rewards[id], Curr_States[id],
                                                           done=1, active_mask=not UAV.dead)

            # 结果统计（红方视角）：直接读环境端导出的 r_outcome（1 胜 / -1 负 / 0 平）；
            # 平局且在时限前结束视为双杀（双方同归于尽），超时按剩余机数判 0 也是平
            outcome = test_env.r_outcome if test_env.r_outcome is not None else 0
            if outcome > 0:
                wins += 1
            elif outcome < 0:
                loses += 1
            else:
                draws += 1
            perish_togethers += all(uav.dead for uav in test_env.UAVs) and test_env.t <= env_args.max_episode_len - 10

            # 记录测试方击杀/死亡数
            test_env.update_entity_alives() # 更新存活表
            R_kill_count += init_alive_b_in_json - len(test_env.alive_b_uavs)
            B_kill_count += init_alive_r_in_json - len(test_env.alive_r_uavs)
            
            # 仿真残余清理
            test_env.clear_render(t_bias=t_bias)
            t_bias += test_env.t

            # 时间记录
            ep_cost = time.time() - ep_start
            episode_times.append(ep_cost)
            print(f"第{i_episode+1}场对抗耗时：{ep_cost:.1f}s, 仿真倍率：{test_env.t/ep_cost:.1f}")

            if save_record:
                # 保存本回合各机的事件日志和mask调试信息，每架飞机一个csv
                for uav in test_env.UAVs:
                    events = getattr(uav, 'cycle_events', [])
                    if not events:
                        continue
                    masks = agent_obs_records[uav.id]['mask_input']
                    event_rows = []
                    for index, event in enumerate(events):
                        mask = masks[index] if index < len(masks) else {}
                        mask_ally = np.asarray(mask.get('ally', [])).tolist()
                        mask_enm = np.asarray(mask.get('enm', [])).tolist()
                        event_rows.append((*event, mask_ally, mask_enm))
                    csv_path = os.path.join(event_log_dir, f'uav_{uav.id}_events.csv')
                    write_header = not os.path.exists(csv_path)
                    with open(csv_path, 'a', newline='', encoding='utf-8-sig') as f:
                        writer = csv.writer(f)
                        if write_header:
                            writer.writerow(['time', 'id', 'dense_reward', 'end_reward', 'event_reward', 'event',
                                            'mask_ally', 'mask_enm'])
                        writer.writerows(event_rows)

                # 保存本回合各机的导弹攻击计时（每个决策时刻一行），每架飞机两个csv
                # t_fly_list 的列序与对侧 id 表一致（id2index 即敌机 id 在表中的位置）
                for id in test_env.UAV_ids:
                    if not attacking_records[id]:
                        continue
                    uav = test_env.find_uav_with_id(id)
                    enemy_ids = test_env.BUAV_ids if uav.side == 'r' else test_env.RUAV_ids
                    for tag, records, get_row in (
                        ('Attacking_time_counts', attacking_records[id], lambda rec: [rec.get(tid, '') for tid in enemy_ids]),
                        ('T_fly_list', tfly_records[id], lambda rec: list(rec)),
                    ):
                        csv_path = os.path.join(event_log_dir, f'{tag}{id}.csv')
                        write_header = not os.path.exists(csv_path)
                        with open(csv_path, 'a', newline='', encoding='utf-8-sig') as f:
                            writer = csv.writer(f)
                            if write_header:
                                writer.writerow(['time'] + [f'target_{tid}' for tid in enemy_ids])
                            for t_rec, rec in records:
                                writer.writerow([t_rec] + get_row(rec))

                # 保存各 agent 的 LocalTrans 张量化版本（增量覆盖，累积所有 episode）
                for id in test_env.UAV_ids:
                    lt = LocalTrans[id]
                    if not lt['obs']:
                        continue
                    tensor_lt = {k: stack_field(lt[k]) for k in lt}
                    save_path = os.path.join(event_log_dir, f'agent{id}_local_trans.pkl')
                    with open(save_path, 'wb') as f:
                        pickle.dump(tensor_lt, f)
                    _obs_enm = tensor_lt['obs'].get('agent_input', {}).get('enm')
                    _act_hor = tensor_lt['actions'].get('hor')
                    print(f"[LocalTrans] 已保存: {save_path} "
                          f"(obs {len(lt['obs'])} 步, "
                          f"obs.enm {getattr(_obs_enm, 'shape', '?')}, "
                          f"actions.hor {getattr(_act_hor, 'shape', '?')})")

                # 收集并保存各机开火-命中记录（增量覆盖，累积所有 episode）
                # fire_obs 为开火瞬间的 agent_input 快照，hit_record 1=命中 0=脱靶
                for id in test_env.UAV_ids:
                    UAV = test_env.find_uav_with_id(id)
                    new_records = getattr(UAV, 'fire_hit_records', [])
                    if new_records:
                        fire_hits_log.setdefault(id, []).extend(new_records)
                        UAV.fire_hit_records = []  # 收集后清空，防止 reset 未重建对象时下一场重复收集
                    records = fire_hits_log.get(id)
                    if not records:
                        continue
                    tensor_fh = stack_field(records)
                    save_path = os.path.join(event_log_dir, f'agent{id}_fire_hits.pkl')
                    with open(save_path, 'wb') as f:
                        pickle.dump(tensor_fh, f)

        result = (wins + 0.5 * draws) / num_runs
        return {
            'rules_num': rules_num,
            'result': result,
            'wins': wins,
            'loses': loses,
            'draws': draws,
            'perish_togethers': perish_togethers,
            'kill_count': R_kill_count,
            'die_count': B_kill_count,
        }

    except KeyboardInterrupt:
        print("\n检测到 KeyboardInterrupt")
        result = (wins + 0.5 * draws) / max(len(episode_times), 1)
        return {
            'rules_num': rules_num,
            'result': result,
            'wins': wins,
            'loses': loses,
            'draws': draws,
            'perish_togethers': perish_togethers,
            'kill_count': R_kill_count,
            'die_count': B_kill_count,
        }
    finally:
        test_env.end_render() # 停止发送


if __name__=='__main__':
    print("\n根目录为：", project_root, "\n")
    parser = argparse.ArgumentParser("UAV swarm confrontation")
    args = parser.parse_args()

    # 测试配置
    RULES_NUM = 5      # 蓝方规则编号
    N_EPISODES = 3    # 测试场次  10
    TEMPERATURE = 0.3  # 采样温度：<1更贪婪（机动/目标选取决策趋于确定）

    args.max_episode_len = 15*60
    args.R_cage = 62.00e3

    # 构建场地边界，南北长54km，东西宽100km的长方形边界
    vertices = load_init_states()['vertices']

    # 加载指定训练目录下最新一批 actor（异构：每架红机一份权重，打包为 {id: state_dict}）
    upper_log_dir = r"D:\3_Machine_Learning_in_Python\project04_multi_fire_and_dodge_missile\logs\combat"
    LOG_DIR = os.path.join(upper_log_dir, 
                           "MAPPO_hetero-run-20261018-001650"
                           )
    actor_files = glob.glob(os.path.join(LOG_DIR, "actor_rein*_*.pt"))
    if not actor_files:
        raise FileNotFoundError(f"未在 {LOG_DIR} 找到 actor_rein*_*.pt")
    # 文件名形如 actor_rein{batch}_{id}.pt，解析出 (batch, id) 后取最大 batch 的一批
    parsed = []
    for f in actor_files:
        m = re.match(r'actor_rein(\d+)_(\d+)\.pt', os.path.basename(f))
        if m:
            parsed.append((int(m.group(1)), int(m.group(2)), f))
    latest_batch = max(b for b, _, _ in parsed)
    
    # 加载的版本号
    loaded_version = latest_batch
    
    model_state_dict = {
        uid: torch.load(path, map_location='cpu')
        for b, uid, path in parsed if b == loaded_version
    }
    print(f"加载最新 actor：batch={loaded_version}，红机 id={sorted(model_state_dict.keys())}")

    stats = test_worker(
        model_state_dict, RULES_NUM, args, num_runs=N_EPISODES, vertices=vertices,
        save_record=True, temperature=TEMPERATURE)

    print(f"\n红方(神经网络) vs 蓝方(规则{stats['rules_num']})，共{N_EPISODES}场：")
    print(f"胜 {stats['wins']} / 负 {stats['loses']} / 平 {stats['draws']}，综合得分率 {stats['result']:.2%}，死光 {stats['perish_togethers']} 场")
