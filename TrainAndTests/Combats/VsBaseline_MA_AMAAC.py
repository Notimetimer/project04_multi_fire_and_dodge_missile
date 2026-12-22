def test_worker_amaac(model_state_dict, rules_num,
                env_args, device_name='cpu', num_runs=3,
                vertices=None, save_record=False, use_tacview=2,
                dt_move=0.07,
                dt_maneuver=0.2,
                action_cycle_multiplier=1,
                min_alt_safe=2000,
                red_init_num=None, blue_init_num=None,
                red_init_ammo=None, blue_init_ammo=None,
                red_alive_num=None, blue_alive_num=None,
                temperature=1.0,  # 玻尔兹曼采样温度，仅本测试函数使用；训练 worker_process 不传此参数
                actor_wrapper_cls=None,  # 红方 actor 类：None 时用 AMAACWrapper.AMAACActorWrapper（原 AMAAC）；
                                         # 传类时用之（如 PureTDM 变体传 AMAACWrapperPureTDM.AMAACActorWrapper），
                                         # 使同一评测骨架可加载不同结构的 checkpoint
                ):
    # ---- 骨架说明：本函数逐行复制自 VsBaseline_MA.test_worker（统一评测只读，未改原件），
    # ---- 唯一实质差异：红方网络类 ActorWithATTN.ActorWrapper -> AMAACActorWrapper；
    # ---- 采样/评测协议（temperature 玻尔兹曼采样、胜负读取、指标口径）与主方法完全一致。
    # ---- actor_wrapper_cls 为可选注入：变体（PureTDM 等） checkpoint 结构不同时由调用方传入对应类，
    # ---- 原 AMAAC 调用方不传该参数，行为与此前完全一致。
    import csv
    import glob
    import random
    import os
    import re
    import time
    import numpy as np
    import torch
    from Envs.Tasks.ChooseStrategyEnv_terminate_and_reward import ChooseStrategyEnv
    from BasicRules_Homo import basic_rules
    if actor_wrapper_cls is None:
        from Algorithms.AMAACWrapper import AMAACActorWrapper as ActorWrapper
    else:
        ActorWrapper = actor_wrapper_cls
    from _context import take_some_of_rule_inputs, load_obs_dims, stack_field, load_init_states
    from VsBaseline_MA import creat_initial_state
    init_cfg = load_init_states()
    USE_TACVIEW = 2  # 1 动态显示 2 静默写入 acmi_records
    POMDP = 1
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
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
    
    if red_init_ammo is None:
        red_init_ammo = init_cfg['red_init_ammo']
    if blue_init_ammo is None:
        blue_init_ammo = init_cfg['blue_init_ammo']
    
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
                )
            # 初始存活的飞机数量
            init_alive_r_in_json = len(test_env.alive_r_uavs)
            init_alive_b_in_json = len(test_env.alive_b_uavs)

            # 首场 reset 后为每架红机各建一个独立 ActorWrapper 并加载权重，按 id 索引
            if actor_dict is None:
                actor_dict = {}
                red_ids = [i for i in test_env.UAV_ids if test_env.find_uav_with_id(i).side == 'r']
                # 网络维度统一从 env_obs_dims.json 读取（由 读取环境参数并存json.py 生成）
                fixed_dim, enm_shape, ally_shape = load_obs_dims()
                # 部署规模自适应：敌机槽位=本局蓝方机数，队友槽位=本局红方机数-1。
                # 只改变 mask/fire_gate 的槽位 reshape；网络参数是逐 token 的，2v2 权重可直接用于 4v4/6v6。
                enm_shape = (len(test_env.BUAVs), enm_shape[1])
                ally_shape = (max(len(test_env.RUAVs) - 1, 0), ally_shape[1])
                # 支持异构输入：model_state_dict 可以是单份 state_dict（同构，所有红机共享）
                # 或 {id: state_dict}（异构，每架红机加载自己的权重）
                _is_single_sd = isinstance(model_state_dict, dict) and \
                    all(isinstance(v, torch.Tensor) for v in model_state_dict.values())
                for rid in red_ids:
                    actor = ActorWrapper(
                        fixed_dim=fixed_dim, enm_shape=enm_shape, ally_shape=ally_shape, device=device,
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
                    for id in test_env.UAV_ids:
                        UAV = test_env.find_uav_with_id(id)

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
                            maneuver_cmds_all[id] = [vert, hor]
                            target_index_all[id] = enm_idx
                            # PureTDM 使用独立 fire_target；旧 AMAACWrapper 无此键时保持原来的 enm_idx 口径。
                            fire_target = int(actor_out.get('fire_target', actor_out['enm_idx']).item())
                            fire_flag = bool(fire)
                        else:
                            # 如果类型是规则智能体而非神经网络
                            fly_action, fire_action, radar_action = basic_rules(rule_inputs_[id], mask_inputs_[id], rules_num=rules_num)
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


if __name__ == '__main__':
    # 独立评测入口：加载 PureTDM 最新 checkpoint，调用同一 test_worker_amaac 写 Tacview。
    import argparse
    import glob
    import os
    import re
    import torch
    from _context import load_init_states
    from Algorithms.AMAACWrapperPureTDM import AMAACActorWrapper

    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    print("\n根目录为：", project_root, "\n")
    parser = argparse.ArgumentParser("UAV swarm confrontation")
    args = parser.parse_args()

    # 与 VsBaseline_MA_HANATTN.py 入口保持同一评测配置。
    RULES_NUM = 5
    N_EPISODES = 3
    TEMPERATURE = 0.3
    COMBAT_SCALE = 3
    args.max_episode_len = 15 * 60
    args.R_cage = 62.00e3
    vertices = load_init_states()['vertices']

    LOG_DIR = os.path.join(
        project_root, 'logs', 'combat',
        '4v4AMAAC_PureTDM_homo_SLA_1_specR_1-run-20261213-123238')
    actor_files = glob.glob(os.path.join(LOG_DIR, 'actor_rein*.pt'))
    if not actor_files:
        raise FileNotFoundError(f"未在 {LOG_DIR} 找到 actor_rein*.pt")

    # 同时兼容 actor_rein<N>.pt（同构）与 actor_rein<N>_<id>.pt（异构）。
    parsed = []
    for path in actor_files:
        match = re.fullmatch(r'actor_rein(\d+)(?:_(\d+))?\.pt', os.path.basename(path))
        if match:
            uid = None if match.group(2) is None else int(match.group(2))
            parsed.append((int(match.group(1)), uid, path))
    if not parsed:
        raise FileNotFoundError(f"未在 {LOG_DIR} 找到可解析的 actor_rein 权重")
    loaded_version = max(batch for batch, _, _ in parsed)

    homo_files = [path for batch, uid, path in parsed
                  if batch == loaded_version and uid is None]
    hetero_files = [(uid, path) for batch, uid, path in parsed
                    if batch == loaded_version and uid is not None]
    if homo_files:
        model_state_dict = torch.load(homo_files[0], map_location='cpu', weights_only=True)
        print(f"加载 actor（同构）：batch={loaded_version}，所有红机共享同一份权重")
    elif hetero_files:
        model_state_dict = {
            uid: torch.load(path, map_location='cpu', weights_only=True)
            for uid, path in hetero_files
        }
        print(f"加载 actor（异构）：batch={loaded_version}，红机 id={sorted(model_state_dict)}")
    else:
        raise FileNotFoundError(f"未在 {LOG_DIR} 找到 batch={loaded_version} 的 actor_rein 权重")

    stats = test_worker_amaac(
        model_state_dict, RULES_NUM, args, num_runs=N_EPISODES, vertices=vertices,
        dt_maneuver=0.5,
        red_init_num=COMBAT_SCALE, blue_init_num=COMBAT_SCALE,
        red_alive_num=COMBAT_SCALE, blue_alive_num=COMBAT_SCALE,
        save_record=True, temperature=TEMPERATURE,
        actor_wrapper_cls=AMAACActorWrapper)

    print(f"\n红方(AMAAC PureTDM) vs 蓝方(规则{stats['rules_num']})，共{N_EPISODES}场：")
    print(f"胜 {stats['wins']} / 负 {stats['loses']} / 平 {stats['draws']}，"
          f"综合得分率 {stats['result']:.2%}，死光 {stats['perish_togethers']} 场")
    print(f"Tacview/事件记录目录：{os.path.join(project_root, 'acmi_records')}")
