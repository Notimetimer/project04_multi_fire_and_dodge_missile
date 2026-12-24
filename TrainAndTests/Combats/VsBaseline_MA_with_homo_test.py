"同构基线测试 main：红方全队共享同一份 actor 权重（单份 state_dict），蓝方规则"
"""
复用 VsBaseline_MA.test_worker：其 _is_single_sd 检测到传入为单份 state_dict 时，
所有红机共享同一份权重。checkpoint 来自 CombatMAPPO_parall_homo：actor_rein{batch}.pt（无 _id 后缀）。
异构测试（actor_rein{batch}_{id}.pt）见 VsBaseline_MA.py 的 main。
"""

import os
import sys
import csv
import torch
import argparse
import glob
import re
import numpy as np
import matplotlib.pyplot as plt

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_root)

from VsBaseline_MA import test_worker
from _context import load_init_states
from Envs.Tasks.PlotMcReturn import plot_uav_mc_return

if __name__=='__main__':
    print("\n根目录为：", project_root, "\n")
    parser = argparse.ArgumentParser("UAV swarm confrontation")
    args = parser.parse_args()

    # 测试配置
    RULES_NUM = 3      # 蓝方规则编号 5
    N_EPISODES = 3    # 测试场次  10
    TEMPERATURE = 0.3  # 采样温度：<1更贪婪（机动/目标选取决策趋于确定）
    USE_TACVIEW = 2 # 可视化方式 1 2
    # enm_chosen 支路独立开关：None 跟随 mask_config.json；0/1 直接覆盖 json（优先级更高）
    ENM_CHOSEN_OVERRIDE = 1 # None 0
    ACTION_MASK = 1 # 正常情况下是1
    
    args.max_episode_len = 15*60
    args.R_cage = 62.00e3
    COMBAT_SCALE = 5 # 2~6
    INIT_FORMATION = 'wall'  # 初始队形 wall, wedge, v
    
    # 构建场地边界，南北长54km，东西宽100km的长方形边界
    vertices = load_init_states()['vertices']

    # 加载同构训练目录下的单份 actor（CombatMAPPO_parall_homo 产出：actor_rein{batch}.pt）
    upper_log_dir = r"D:\3_Machine_Learning_in_Python\project04_multi_fire_and_dodge_missile\logs\combat"
    LOG_DIR = os.path.join(upper_log_dir, 
                           "4APPO_homo_SLA_1_blackboard_1_specR_1_AM_0-run-20261223-083527"
                           )
    actor_files = glob.glob(os.path.join(LOG_DIR, "actor_rein*.pt"))
    if not actor_files:
        raise FileNotFoundError(f"未在 {LOG_DIR} 找到 actor_rein*.pt")
    # 只保留同构文件名 actor_rein{batch}.pt；异构 actor_rein{batch}_{id}.pt 因 _id 后缀不匹配
    homo = {}
    for f in actor_files:
        m = re.match(r'actor_rein(\d+)\.pt', os.path.basename(f))
        if m:
            homo[int(m.group(1))] = f
    if not homo:
        raise FileNotFoundError(f"未在 {LOG_DIR} 找到同构 actor_rein{{batch}}.pt（该目录只有异构命名）")
    latest_batch = max(homo.keys())

    # 加载的版本号
    loaded_version = latest_batch  # 可手动指定，如 422 # 

    # 单份 state_dict：test_worker 检测到后所有红机共享同一份权重
    model_state_dict = torch.load(homo[loaded_version], map_location='cpu')
    print(f"加载同构 actor：batch={loaded_version}（单份，全队共享）")

    stats = test_worker(
        model_state_dict, RULES_NUM, args, num_runs=N_EPISODES, vertices=vertices,
        save_record=True, use_tacview=USE_TACVIEW, dt_maneuver=0.5, action_cycle_multiplier=1,
        red_init_num=COMBAT_SCALE, blue_init_num=COMBAT_SCALE,
        red_alive_num=COMBAT_SCALE, blue_alive_num=COMBAT_SCALE,
        red_init_formation = INIT_FORMATION, blue_init_formation = INIT_FORMATION, # 初始队形
        temperature=TEMPERATURE,
        enm_chosen_override=ENM_CHOSEN_OVERRIDE,
        mask_availability_setting={'banzai': ACTION_MASK, 'warning': ACTION_MASK},  # 规则强制掩码开关，须与训练端同源
        )

    print(f"\n红方(神经网络) vs 蓝方(规则{stats['rules_num']})，共{N_EPISODES}场：")
    print(f"胜 {stats['wins']} / 负 {stats['loses']} / 平 {stats['draws']}，综合得分率 {stats['result']:.2%}，死光 {stats['perish_togethers']} 场")

    # 红、蓝方 1 号奖励的折扣蒙特卡洛回报曲线（数据来自 test_worker 落盘的 uav_{id}_events.csv）
    # plt.subplots 每次调用都会新建窗口：红方 1 号是 Figure 1，蓝方 1 号（id 从 201 起）是 Figure 2
    event_log_dir = os.path.join(project_root, 'acmi_records')
    plot_uav_mc_return(event_log_dir, uav_id=1, gamma=0.95, side_label='红方')
    plot_uav_mc_return(event_log_dir, uav_id=201, gamma=0.95, side_label='蓝方')
    
    plt.show()
