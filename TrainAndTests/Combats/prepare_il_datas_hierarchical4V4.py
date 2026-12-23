# 4V4 同构规则示范数据采集（rule3 vs rule3）
# 产出字段与在线训练经验池一致：obs/states/actions/next_states/rewards/dones/active_masks，
# 额外多一列蒙特卡洛回报 returns，落盘到同目录 IL/，文件名带 4V4 后缀
import os
import pickle
import argparse
import time
import numpy as np

# 必须先 import _context（它把项目根目录加进 sys.path），再 import 环境与算法模块
from _context import (load_init_states, take_some_of_rule_inputs, stack_field,
                      append_experience, merge_transition_tree)
from Envs.Tasks.ChooseStrategyEnv_terminate_and_reward import ChooseStrategyEnv
from BasicRules_Homo import basic_rules
from Math_calculates.sub_of_angles import sub_of_radian
from Algorithms.Utils import compute_monte_carlo_returns


# 与 CombatMAPPO_parall_homo_with_pre_train.py 中 create_initial_state_worker 保持一致，
# 保证示范数据的开局分布与在线训练同源
def create_initial_state_worker(randomized=0):
    blue_height = np.random.uniform(6000.0, 9000.0) * int(randomized) + \
                8000.0 * (1-int(randomized))
    if np.random.uniform(0, 1) < 0.2 and int(randomized):  # 以很低概率在更大的范围随机初始高度
        blue_height = np.random.uniform(4000.0, 12000.0)
    red_height = blue_height

    init_North = np.random.uniform(-20e3, 20e3) * int(randomized)
    # 红方初始化
    red_N = init_North
    red_E = - 55e3
    red_psi = sub_of_radian(np.pi/2 + np.random.uniform(-np.pi*1/4, np.pi*1/4))
    if np.random.uniform(0, 1) < 0.2:  # 以低概率随机初始距离
        red_E = np.random.uniform(-40e3, -55e3)
    # 蓝方对称初始化
    blue_N = init_North
    blue_E = - red_E
    blue_psi = sub_of_radian(-np.pi/2 + np.random.uniform(-np.pi*1/4, np.pi*1/4))
    if np.random.uniform(0, 1) < 0.5:  # 随机换边
        red_E = - red_E
        blue_E = - blue_E
        red_psi = - red_psi
        blue_psi = - blue_psi

    DEFAULT_RED_BIRTH_STATE = {'position': np.array([red_N, red_height, red_E]),
                               'psi': red_psi}
    DEFAULT_BLUE_BIRTH_STATE = {'position': np.array([blue_N, blue_height, blue_E]),
                                'psi': blue_psi}
    return DEFAULT_RED_BIRTH_STATE, DEFAULT_BLUE_BIRTH_STATE


def run_rules(gamma=0.995, rules_num=3, num_episodes=5, dt_move=0.07, dt_maneuver=0.2,
              max_episode_duration=15*60, action_cycle_multiplier=1, pomdp=1,
              init_foramtion_shape='wall', randomized_birth=1, seed=42,
              special_reward_included=1, RL_with_bern=1, il_filename="il_transitions_combat_4V4.pkl"):
    """红蓝双方都用同一套规则（默认 rule3）打 4V4，只记录红方 4 架的经验。

    经验的组织方式与在线训练完全对齐：
      obs          -> {'agent_input', 'mask_input', 'rule_input'(已裁剪)}
      states       -> env.get_obs(id, reward_fn=1) 的 information_output（critic 输入）
      actions      -> {'vert','hor','fire','enm_idx','log_prob_enm','log_prob_act'}
      next_states / rewards / dones / active_masks -> 与在线池同义
    额外字段：
      returns      -> 折扣蒙特卡洛回报 G_t = r_t + gamma * G_{t+1} * (1 - done_t)
    """
    np.random.seed(seed)
    import random
    random.seed(seed)

    parser = argparse.ArgumentParser("UAV swarm confrontation")
    parser.add_argument("--max-episode-len", type=float, default=max_episode_duration,
                        help="maximum episode time length")
    parser.add_argument("--R-cage", type=float, default=62.00e3, help="")
    args = parser.parse_args()

    init_cfg = load_init_states()  # 初始数量/挂载/场地统一从 init_states.json 读取
    env = ChooseStrategyEnv(args, tacview_show=0, vertices=init_cfg['vertices'])
    env.dt_move = dt_move
    env.dt_maneuver = dt_maneuver

    # 扁平数据集：字段与在线经验池逐键相同，额外一列 returns
    dataset = {'obs': None, 'states': None, 'actions': None, 'next_states': None,
               'rewards': None, 'dones': None, 'active_masks': None, 'returns': None}

    ep_cost_list = []
    try:
        for i_episode in range(num_episodes):
            ep_start = time.time()

            rb, bb = create_initial_state_worker(randomized_birth)
            # 每回合独立生成红蓝位置打乱种子，与在线训练 settings 同口径
            env.reset(red_birth_state=rb, blue_birth_state=bb,
                      red_init_num=init_cfg['red_init_num'],
                      blue_init_num=init_cfg['blue_init_num'],
                      red_init_ammo=init_cfg['red_init_ammo'],
                      blue_init_ammo=init_cfg['blue_init_ammo'],
                      red_init_formation=init_foramtion_shape,
                      blue_init_formation=init_foramtion_shape,
                      seed=(int(np.random.randint(0, 2**31 - 1)),
                            int(np.random.randint(0, 2**31 - 1))))

            # 只采红方（学生侧）经验：同构共享策略，蓝方仅作为同规则对手
            student_ids = [uid for uid in env.UAV_ids if env.find_uav_with_id(uid).side == 'r']
            LocalTrans = {uid: {'obs': [], 'states': [], 'actions': [], 'next_states': [],
                                'rewards': [], 'dones': [], 'active_masks': []}
                          for uid in student_ids}
            Last_Obs = {uid: None for uid in student_ids}
            Last_States = {uid: None for uid in student_ids}
            Last_Actions = {uid: None for uid in student_ids}
            Rewards = {uid: 0.0 for uid in student_ids}  # 两个决策点之间的累计奖励

            maneuver_cmds_all = {}
            target_index_all = {}
            Curr_States = {}
            done = False
            count = 0

            for count in range(round(args.max_episode_len / dt_maneuver)):
                if not env.running or done:
                    break

                agent_inputs_, mask_inputs_, rule_inputs_ = {}, {}, {}
                Curr_States = {}
                for uid in env.UAV_ids:
                    agent_input, mask_input, rule_input = env.get_obs(uid, pomdp=pomdp)
                    agent_inputs_[uid] = agent_input
                    mask_inputs_[uid] = mask_input
                    rule_inputs_[uid] = rule_input
                    # critic 状态与在线采样同一调用口径
                    Curr_States[uid], _, _ = env.get_obs(uid, reward_fn=1)

                # 决策点
                if count % action_cycle_multiplier == 0:
                    for uid in env.UAV_ids:
                        UAV = env.find_uav_with_id(uid)
                        is_student = UAV.side == 'r'

                        # 先结算上一条决策的样本：状态是上一步的，next_state 是当前帧状态
                        if is_student and Last_Obs[uid] is not None and count > 0:
                            LocalTrans[uid] = append_experience(
                                LocalTrans[uid], Last_Obs[uid], Last_States[uid],
                                Last_Actions[uid], Rewards[uid], Curr_States[uid],
                                done=0, active_mask=not UAV.dead)
                            Rewards[uid] = 0.0

                        # 红蓝都走同一套规则（默认 rule3 vs rule3）
                        fly_action, fire_action, _ = basic_rules(
                            rule_inputs_[uid], mask_inputs_[uid], rules_num=rules_num)
                        maneuver_cmds_all[uid] = fly_action['do']
                        target_index_all[uid] = int(fly_action['at'])
                        fire_target = int(fire_action['at'])
                        fire_flag = bool(fire_action['do'])

                        # 记录决策瞬间的观测/状态/动作（仅红方）
                        if is_student:
                            Last_Obs[uid] = {
                                'agent_input': agent_inputs_[uid],
                                'mask_input': mask_inputs_[uid],
                                'rule_input': take_some_of_rule_inputs(rule_inputs_[uid]),
                            }
                            Last_States[uid] = Curr_States[uid]
                            # 规则动作没有行为策略概率，log_prob 字段填 0 占位（与在线池逐键一致）
                            Last_Actions[uid] = {
                                'vert': int(fly_action['do'][0]),
                                'hor': int(fly_action['do'][1]),
                                'fire': int(fire_action['do']),
                                'enm_idx': int(fly_action['at']),
                                'log_prob_enm': 0.0,
                                'log_prob_act': 0.0,
                            }

                        if fire_flag:
                            try:
                                env.fire_120(uid, fire_target, tabu=0)
                            except ValueError:
                                # 规则智能体可能给出虚目标/越界槽位，环境端抛错时忽略本次开火
                                pass
                        env.radar_action(uid, 1)

                # 执行机动
                flight_cmds = {}
                for uid in env.UAV_ids:
                    try:
                        flight_cmds[uid] = env.maneuver_for_1_enm(
                            uid, target_index_all[uid], maneuver_cmds_all[uid], rule_inputs_[uid])
                    except ValueError:
                        flight_cmds[uid] = [0.0, 0.0, 0.0]
                env.step(flight_cmds.values())

                # 奖励结算：每架飞机都要调，回报只累计红方
                for uid in env.UAV_ids:
                    done, reward_dict = env.combat_terminate_and_reward(
                        id=uid, action_cycle_multiplier=action_cycle_multiplier,
                        RL_with_bern=RL_with_bern)
                    if uid in Rewards:
                        Rewards[uid] += sum(reward_dict[k] for k in ["event", "end", "shaping"]) + \
                            special_reward_included * reward_dict["shaping_special"]

                # 记录当前状态（作为下一帧的 next_state）
                for uid in env.UAV_ids:
                    Curr_States[uid], _, _ = env.get_obs(uid, reward_fn=1)

            # 最后一帧样本补 done=1：每架红机各自收尾，首尾相接时不会跨机串回报
            for uid in student_ids:
                UAV = env.find_uav_with_id(uid)
                if Last_Obs[uid] is None:
                    continue
                LocalTrans[uid] = append_experience(
                    LocalTrans[uid], Last_Obs[uid], Last_States[uid],
                    Last_Actions[uid], Rewards[uid],
                    Curr_States.get(uid, Last_States[uid]),
                    done=1, active_mask=not UAV.dead)

            # 逐机堆叠 + 逐机计算蒙特卡洛回报，再拼进数据集
            ep_samples = 0
            for uid in student_ids:
                lt = LocalTrans[uid]
                if len(lt['dones']) == 0:
                    continue
                block = {k: stack_field(v) for k, v in lt.items()}
                # 机内序列的 done 已在末尾置 1，回报不会跨机泄漏
                block['returns'] = np.asarray(
                    compute_monte_carlo_returns(gamma, block['rewards'], block['dones']),
                    dtype=np.float32)
                for k in dataset:
                    dataset[k] = merge_transition_tree(dataset[k], block[k])
                ep_samples += len(lt['dones'])

            ep_cost = time.time() - ep_start
            ep_cost_list.append(ep_cost)
            print(f"[Episode {i_episode + 1}/{num_episodes}] 红方样本 {ep_samples} 条, "
                  f"仿真时长 {env.t:.1f}s, 耗时 {ep_cost:.1f}s, 累计样本 "
                  f"{0 if dataset['dones'] is None else len(dataset['dones'])}")

    finally:
        env.end_render()

    if dataset['dones'] is None or len(dataset['dones']) == 0:
        print("未采集到任何样本，跳过保存")
        return

    # 保存到脚本同目录的 IL/ 下，文件名带 4V4 后缀
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    il_dir = os.path.join(cur_dir, "IL")
    os.makedirs(il_dir, exist_ok=True)
    il_pkl_path = os.path.join(il_dir, il_filename)
    # 训练环境（conda 38）是 numpy 1.x，若本脚本用 numpy 2.x 运行，
    # pickle 会把数组重建函数记成 numpy._core.*，训练端 unpickle 会报
    # ModuleNotFoundError: No module named 'numpy._core'；这里改写回 1.x 的模块路径
    try:
        import numpy._core.numeric as _np_numeric
        import numpy._core.multiarray as _np_multiarray
        _np_numeric._frombuffer.__module__ = 'numpy.core.numeric'
        _np_multiarray._reconstruct.__module__ = 'numpy.core.multiarray'
    except ImportError:
        pass  # numpy 1.x 本来就是旧路径，无需处理
    with open(il_pkl_path, "wb") as f:
        pickle.dump(dataset, f, protocol=pickle.HIGHEST_PROTOCOL)

    n = len(dataset['dones'])
    print(f"\nSaved IL dataset ({n} samples, gamma={gamma}, rules_num={rules_num}) to: {il_pkl_path}")
    print(f"  rewards: mean={float(np.mean(dataset['rewards'])):.4f}, "
          f"sum={float(np.sum(dataset['rewards'])):.2f}")
    print(f"  returns: mean={float(np.mean(dataset['returns'])):.4f}, "
          f"max={float(np.max(dataset['returns'])):.4f}")
    print("  fields:", list(dataset.keys()))


if __name__ == '__main__':
    run_rules()
