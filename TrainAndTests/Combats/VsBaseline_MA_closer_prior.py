"""
v1/v2 方案（已在 v3 中移除，仅留档）：
手段：直接修改enm_mask，首先把敌机按照:
[未被选中的由近到远，被选中的由近到远]顺序排序
"选中"是逐id做的，不仅是"目标被导弹占用"，还有"前面有队友选了这个敌机"
随后在mask_inputs中只保留存活的2个（也就是训练规模）的敌机，
其余将mask_input设为0，当作其它敌机死了，在有限的排序下执行决策

v3 改动（当前）：
- 删除"按距离排序 + 只保留训练规模敌机"的截断，改为独占配额掩码：
  本轮同队前序机已选的敌机槽位在 mask_inputs_[id]['enm'] 中置 0，
  直到已选数量达到 quota = min(存活红, 存活蓝)；
- quota 满表示较小一方已被全覆盖，此后不再打掩码，允许对同一目标重复饱和攻击；
- 掩码只写 0，其余槽位保持 get_obs 原值（死亡敌机仍为 0，不会被复活）；
- 敌机可见数不再对齐训练规模，除死亡/被独占外全部可选。

v2 改动：
- 红队内决策顺序不再按 id，改为按每架机的 dist2enm 升序（近者先动）；
  蓝队不排序（保持原序），但过滤掉 dead/ammo==0 的无效机；
- 前序机的目标选择通过 agent_inputs_[id]['enm_chosen'] 的 numpy 数组原地置 1
  传递给同队内后续机（软信号叠加，只改槽位值、不换引用、不改 dict 键）；
- 每 action_cycle 开头 clear() 一次 intent_slots，跨步清零；
- 彻底删除意图污染物理 allocatedIDs 的链路；物理口径纯净，
  意图口径只走 enm_chosen 软信号，两条通路各自独立。

v4 改动（当前生效，覆盖 v2 中 enm_chosen 相关条目）：
- 不再向 agent_inputs_[id]['enm_chosen'] 写入意图；enm_chosen 恢复
  "导弹对敌机的占用（occupied）"原本语义，由 get_obs 产出后保持不变，
  仍作为 actor 的 enm_chosen 残差支路输入保留；
- 同队前序机的目标分配意图只通过 mask_inputs_[id]['enm'] 的独占配额掩码传递。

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
from math import *

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_root)

from Envs.Tasks.ChooseStrategyEnv_terminate_and_reward import *
from Math_calculates.sub_of_angles import *
from BasicRules_Homo import basic_rules
from Algorithms.ActorWithATTN import ActorWrapper
from _context import take_some_of_rule_inputs, load_obs_dims, stack_field, load_init_states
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
                dt_maneuver=0.5,
                action_cycle_multiplier=1,
                min_alt_safe=2000,
                red_init_num=init_cfg['red_init_num'], blue_init_num=init_cfg['blue_init_num'],
                red_init_ammo=init_cfg['red_init_ammo'], blue_init_ammo=init_cfg['blue_init_ammo'],
                red_alive_num=None, blue_alive_num=None,
                red_init_formation = 'wall', blue_init_formation = 'wall', # 初始队形
                temperature=1.0,  # 玻尔兹曼采样温度，仅本测试函数使用；训练 worker_process 不传此参数
                enm_chosen_override=None,  # enm_chosen 支路开关覆盖：None 跟随 mask_config.json，0/1 直接生效
                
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
    if None in [red_init_num, blue_init_num, red_alive_num, blue_alive_num]:
        red_init_num = init_cfg['red_init_num']
        blue_init_num = init_cfg['blue_init_num']
        red_alive_num = init_cfg['red_alive_num']
        blue_alive_num = init_cfg['blue_alive_num']
    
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
            episode_initial_alive_r = len(test_env.alive_r_uavs)
            episode_initial_alive_b = len(test_env.alive_b_uavs)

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

            # 每场重置"本轮已意图占用"槽位集合（slot index，非实体 id）；
            # 每 action_cycle 开头 clear() 一次，只在当前 cycle 内有效
            red_intent_slots = set()
            blue_intent_slots = set()

            # 各机上一决策步的动作缓存（按 id 保存，供执行阶段逐机取用）
            maneuver_cmds_all = {}
            target_index_all = {}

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

                # --- 智能体决策 ---
                # 判断是否到达了决策点（每 10 步）
                if steps_of_this_eps % action_cycle_multiplier == 0:
                    # ① 每 action_cycle 开头清空意图集合（跨步清零）
                    red_intent_slots.clear()
                    blue_intent_slots.clear()

                    # ② 红队：过滤 dead/ammo<=0 的无效机 + 按 dist2enm 升序排序（近者先动）；
                    #    蓝队：同样过滤无效机，但保留 BUAV_ids 原序（不排序）
                    r_dist_dict = {}
                    for uid in test_env.RUAV_ids:
                        uav = test_env.find_uav_with_id(uid)
                        if uav.dead or uav.ammo <= 0:
                            continue
                        r_dist_dict[uid] = uav.dist2enm
                    r_id_order = [uid for uid, _ in sorted(r_dist_dict.items(), key=lambda kv: kv[1])]

                    b_id_order = []
                    for uid in test_env.BUAV_ids:
                        uav = test_env.find_uav_with_id(uid)
                        if uav.dead or uav.ammo <= 0:
                            continue
                        b_id_order.append(uid)

                    # 红蓝先后随机（42 号种子下固定先红后蓝；多场次因 reset 不同而漂移）
                    dec_order = r_id_order + b_id_order if np.random.randn() > 0 else b_id_order + r_id_order

                    # ③ 独占配额：min(存活红, 存活蓝)。
                    # 已选敌机数未达配额时锁掉本轮同队已选的敌机（独占）；
                    # 达到配额说明较小一方已被全覆盖，此后放开掩码允许重复饱和攻击。
                    # 用实时存活数计数：alive_*_uavs 只在 reset/回合末尾刷新，循环中是过期值。
                    alive_r_now = sum(1 for u in test_env.RUAVs if not u.dead)
                    alive_b_now = sum(1 for u in test_env.BUAVs if not u.dead)
                    exclusive_quota = min(alive_r_now, alive_b_now)

                    for id in dec_order:
                        UAV = test_env.find_uav_with_id(id)

                        # 运行时兜底过滤（红/蓝交叉期间极小概率被对方导弹打掉）
                        if UAV.dead or UAV.ammo <= 0:
                            continue

                        # 敌机掩码：配额未满时把同队前序机已选的槽位置 0；
                        # 只写 0、其余槽位保持 get_obs 原值，避免复活死亡敌机
                        side_intent = red_intent_slots if UAV.side == 'r' else blue_intent_slots
                        if len(side_intent) < exclusive_quota:
                            enm_mask_now = mask_inputs_[id]['enm']
                            for slot in side_intent:
                                if 0 <= slot < len(enm_mask_now):
                                    enm_mask_now[slot] = 0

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
                            maneuver_cmds_all[id] = [vert, hor]
                            target_index_all[id] = enm_idx
                            fire_target = enm_idx
                            fire_flag = bool(fire)
                        else:
                            # 如果类型是规则智能体而非神经网络
                            fly_action, fire_action, radar_action = basic_rules(rule_inputs_[id], mask_inputs_[id], rules_num=rules_num)
                            maneuver_cmds_all[id] = fly_action['do']
                            target_index_all[id] = int(fly_action['at'])
                            fire_target = int(fire_action['at'])
                            fire_flag = bool(fire_action['do'])

                        # ⑤ 意图写回：本架机决策执行后，把它的目标槽位写进同队的 intent_slots，
                        #    供后续同队内机器读取。只存 slot index，不转实体 id，
                        #    彻底不污染物理 allocatedIDs 口径
                        if not UAV.dead and UAV.ammo > 0:
                            slot = fire_target if fire_flag else target_index_all[id]
                            if 0 <= slot < len(mask_inputs_[id]['enm']):
                                (red_intent_slots if UAV.side == 'r' else blue_intent_slots).add(slot)

                        # 不考虑同时攻击多个目标
                        if fire_flag:
                            try:
                                test_env.fire_120(id, fire_target, tabu=0)
                            except ValueError as e:
                                # 环境端对虚目标/越界索引抛错，这里仅打印不中断（规则智能体会输出 null_token 索引）
                                print(f"[fire_120 警告] {e}")

                        # 雷达全程开
                        test_env.radar_action(id, 1)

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

                '''显示运行轨迹'''
                # 可视化
                test_env.render(t_bias=t_bias)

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
            R_kill_count += episode_initial_alive_b - len(test_env.alive_b_uavs)
            B_kill_count += episode_initial_alive_r - len(test_env.alive_r_uavs)
            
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
    COMBAT_SCALE = 6 # 2~6
    INIT_FORMATION = 'wedge'  # 初始队形 wall, wedge, v
    
    # 构建场地边界，南北长54km，东西宽100km的长方形边界
    vertices = load_init_states()['vertices']

    # 加载指定训练目录下最新一批 actor（异构：每架红机一份权重，打包为 {id: state_dict}）
    upper_log_dir = r"D:\3_Machine_Learning_in_Python\project04_multi_fire_and_dodge_missile\logs\combat"
    LOG_DIR = os.path.join(upper_log_dir, 
                           "2APPO_homo_SLA_1_blackboard_1-run-20261127-222955"
                           )
    # 文件名形如 actor_rein{batch}_{id}.pt（异构）或 actor_rein{batch}.pt（同构），两种都要认：
    # 先按异构解析，若一条都没有（例如同构训练产出的目录）再退回单份权重。
    actor_files = glob.glob(os.path.join(LOG_DIR, "actor_rein*.pt"))
    if not actor_files:
        raise FileNotFoundError(f"未在 {LOG_DIR} 找到 actor_rein*.pt")
    parsed = []
    for f in actor_files:
        m = re.match(r'actor_rein(\d+)_(\d+)\.pt$', os.path.basename(f))
        if m:
            parsed.append((int(m.group(1)), int(m.group(2)), f))
    if parsed:
        loaded_version = max(b for b, _, _ in parsed)
        model_state_dict = {
            uid: torch.load(path, map_location='cpu')
            for b, uid, path in parsed if b == loaded_version
        }
        print(f"加载最新 actor：batch={loaded_version}，红机 id={sorted(model_state_dict.keys())}")
    else:
        homo = []
        for f in actor_files:
            m = re.match(r'actor_rein(\d+)\.pt$', os.path.basename(f))
            if m:
                homo.append((int(m.group(1)), f))
        if not homo:
            raise FileNotFoundError(
                f"未在 {LOG_DIR} 找到可解析的 actor_rein{{batch}}.pt 或 actor_rein{{batch}}_{{id}}.pt")
        loaded_version = max(b for b, _ in homo)
        model_state_dict = torch.load(next(p for b, p in homo if b == loaded_version), map_location='cpu')
        print(f"加载最新同构 actor：batch={loaded_version}（单份权重，所有红机共享）")
    stats = test_worker(
        model_state_dict, RULES_NUM, args, num_runs=N_EPISODES, vertices=vertices,
        dt_maneuver=0.5,
        red_init_num=COMBAT_SCALE, blue_init_num=COMBAT_SCALE,
        red_alive_num=COMBAT_SCALE, blue_alive_num=COMBAT_SCALE,
        red_init_formation = INIT_FORMATION, blue_init_formation = INIT_FORMATION, # 初始队形 wall, wedge, v
        save_record=True, temperature=TEMPERATURE)

    print(f"\n红方(神经网络) vs 蓝方(规则{stats['rules_num']})，共{N_EPISODES}场：")
    print(f"胜 {stats['wins']} / 负 {stats['loses']} / 平 {stats['draws']}，综合得分率 {stats['result']:.2%}，死光 {stats['perish_togethers']} 场")
