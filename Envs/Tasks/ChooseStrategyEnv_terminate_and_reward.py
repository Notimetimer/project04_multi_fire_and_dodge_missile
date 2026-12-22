'''

'''

import numpy as np
from random import random
import random
import copy
import jsbsim
import sys
import os
import importlib
import copy
from math import *
import torch

# sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# 获取project目录
def get_current_file_dir():
    return os.path.dirname(os.path.abspath(__file__))


current_dir = get_current_file_dir()
sys.path.append(os.path.dirname(os.path.dirname(current_dir)))

from Envs.BattleHomo import *
from .ChooseStrategyEnv_action_spaces import ChooseStrategyEnv as BaseChooseStrategyEnv

# 通过继承构建观测空间、奖励函数和终止条件
# 通过类的组合获取各子策略的观测量裁剪

def sigmoid(x):
    return 1/(1+np.exp(-x))
def arcsigmoid(x):
    return -np.log(1/(x)-1)
def softplus(x):
    return np.log(1+np.exp(x))

class ChooseStrategyEnv(BaseChooseStrategyEnv):
    def combat_terminate_and_reward(self, id, action_cycle_multiplier=1, RL_with_bern=1):
        self.update_entity_alives() # 更新所有飞机和导弹存活情况
        # 奖励权重预置
        DENSE_REWARD_WEIGHT = 0.2   # 密集奖励参考值
        DIST_SCALE = 2              # 追踪/射后脱离奖励的距离缩放尖锐程度（与奖励模板一致）
        END_REWARD_WEIGHT = 10 # 30   # 结果奖励
        # 事件奖励
        DIE_WEIGHT = -10            # 被击杀
        KILL_WEIGHT = 10            # 拿到击杀
        MSL_LOCK_WEIGHT = 5         # 导弹锁定
        MISS_WEIGHT = -3 # -5            # 脱靶
        ESCAPE_ONCE_WEIGHT = 5      # 逃脱一次
        FOX3 = -5                   # 开火惩罚
        MSL_IN_4KM_WEIGHT = 3       # 导弹首次进入4km（按枚计）
        
        # 各个分项总奖励
        reward_dict = {
            "event": 0,
            "end": 0,
            "shaping": 0,
            "shaping_special": 0,
            "event_record": 0,
        }
        # --- [新增] 态势记录 ---
        # 计算是否到达记录周期
        cycle_time = self.dt_maneuver * action_cycle_multiplier
        step_idx = round(self.t / cycle_time)
        # 我是谁
        ego = self.find_uav_with_id(id)
        side = ego.side
        # 过程事件奖励是否允许输出(时间戳保护：每架飞机各自记账，同一周期内只结算一次)
        event_reward_available = 0
        if abs(self.t - step_idx * cycle_time) < 1e-4 and \
                (self.t - getattr(ego, 'last_cycle_t', -1e9)) > (cycle_time * 0.5):
            event_reward_available = 1
            ego.last_cycle_t = self.t
            self.last_record_t = self.t

        # 瞬时事件标志逐帧并入整周期缓存（这些标志在每次step开头被清零，必须每帧都读）
        if getattr(ego, 'escape_once', 0):   ego.whole_cycle_escape_once = 1
        if getattr(ego, 'got_a_miss', 0):    ego.whole_cycle_got_a_miss = 1
        if getattr(ego, 'got_a_kill', 0):    ego.whole_cycle_got_a_kill = 1
        if getattr(ego, 'can_let_go', 0):    ego.whole_cycle_can_let_go = 1

        # 本机导弹首次进入4km：逐帧捕获上升沿（get_in_4km 锁存），已进入的和已死的不记录
        # 放在逐帧段而不是结算段：导弹进入4km后可能在同一决策周期内命中而死，结算段按存活过滤会漏计
        for msl in ego.launched_aim120s:
            if msl.get_in_4km == 1:
                continue
            if msl.min_distance < 4e3:
                msl.get_in_4km = 1

        # 当下状态，合并红蓝双方写法
        if side == 'r':
            # 同侧
            egoside_alive_uavs =      self.alive_r_uavs
            egoside_alive_msls =      self.alive_r_missiles
            egoside_unused_msl_num =  self.unused_r_missile_num
            ego_uav_avg_pos_ =        self.alive_r_uav_avg_pos_
            alive_ally_missiles =     self.alive_r_missiles
            our_prim_visable =        self.prim_r2b_visable
            # 对手侧
            enmside_alive_uavs =      self.alive_b_uavs
            enmside_alive_msls =      self.alive_b_missiles
            enmside_unused_msl_num =  self.unused_b_missile_num
            enm_allocatedIDs =        self.allocatedIDs_r2b
            last_surround_angle =     self.last_r2b_surround_angle
            enm_uav_avg_pos_ =        self.alive_b_uav_avg_pos_
        else: # 'b'
            # 同侧
            egoside_alive_uavs =      self.alive_b_uavs
            egoside_alive_msls =      self.alive_b_missiles
            egoside_unused_msl_num =  self.unused_b_missile_num
            ego_uav_avg_pos_ =        self.alive_b_uav_avg_pos_
            alive_ally_missiles =     self.alive_b_missiles
            our_prim_visable =        self.prim_b2r_visable
            # 对手侧
            enmside_alive_uavs =      self.alive_r_uavs
            enmside_alive_msls =      self.alive_r_missiles
            enmside_unused_msl_num =  self.unused_r_missile_num
            enm_allocatedIDs =        self.allocatedIDs_b2r
            last_surround_angle =     self.last_b2r_surround_angle
            enm_uav_avg_pos_ =        self.alive_r_uav_avg_pos_

        # 能直接看到几个敌机
        same_side_ids = self.RUAV_ids if side == 'r' else self.BUAV_ids
        idx_in_my_team = same_side_ids.index(id)
        sighted_enm_num = 0
        for vis in our_prim_visable[idx_in_my_team, :]:
            sighted_enm_num += 1 if vis==2 else 0
        
        
        # 胜负平续判决
        self.close_range_kill() # 允许跑刀
        if getattr(self, 'last_shoot_9x_t', None) != self.t: # 同一帧内多机重复调用只执行一次
            self.last_shoot_9x_t = self.t
            self.close_range_shoot() # 近距格斗弹自动发射（规则控制）
        
        # 胜1 平0 负-1 续None
        done = 0
        outcome = None # 默认继续
        if len(egoside_alive_uavs) + len(enmside_alive_uavs) == 0:
            outcome = 0 # 平
            done = 1
        # 我方飞机和导弹全死，敌方飞机有剩下
        elif len(egoside_alive_uavs) + len(egoside_alive_msls) == 0 and\
            len(enmside_alive_uavs) > 0:
            outcome = -1 # 输
            done = 1
        # 敌方飞机和导弹全死，我方飞机有剩下
        elif len(enmside_alive_uavs) + len(enmside_alive_msls) == 0 and\
            len(egoside_alive_uavs) > 0:
            outcome = 1 # 赢
            done = 1
        # 超时
        elif self.t >= self.game_time_limit:
            # 超时，按剩余飞机数量判别胜负
            outcome = np.sign(len(egoside_alive_uavs) - len(enmside_alive_uavs))
            done = 1
        # 时间内，而且双方飞机都有剩
        else:
            outcome = None # 继续
            done = 0
        
        # 回填开火记录的命中/脱靶结果 ---
        # 每次调用都扫描本侧全部已发射导弹（不论死活）；hit 优先于 dead（命中导弹同时 dead=1）
        fire_hit_records = getattr(ego, 'fire_hit_records', None)
        if fire_hit_records:
            msl_table = {m.id: m for m in ego.launched_aim120s}
            for rec in fire_hit_records:
                if rec['hit_record'] is not None:
                    continue
                m = msl_table.get(rec['msl_id'])
                if m is None:
                    continue
                # 导弹攻击的目标死了没
                target=self.find_uav_with_id(m.target_id)
                if m.hit_supposed:
                    rec['hit_record'] = 1
                elif m.dead and not target.dead:
                    rec['hit_record'] = 0
                # 如果目标比导弹先死，那就保持为None，丢弃这条数据
        # 终局强制结算：done=1 时仍未分辨命中/脱靶的记录整行删除
        if done and fire_hit_records:
            ego.fire_hit_records = [rec for rec in fire_hit_records if rec['hit_record'] is not None]


        # 事件结算 + 奖励：周期边界 或 终局（防止最后一个不完整周期里的事件丢失）
        # 每架飞机在各自的调用里只结算自己，last_cycle_t 防止同一时刻重复结算
        if event_reward_available or \
            (done and getattr(ego, 'last_cycle_t', -1e9) != self.t):
            ego.last_cycle_t = self.t
            t_now = (int(self.t/60), int(self.t%60))
            # 密集奖励
            r_shaping = 0
            r_shaping_special = 0
            # 获取信息
            agent_input , mask_output, ego_full_state = self.get_obs(id, reward_fn=1)
            RWR_infos = ego_full_state["RWR_infos"]
            warning = RWR_infos["warning"]
            cos_threat_delta_psi = RWR_infos["cos_threat_delta_psi"]
            threat_theta = RWR_infos["threat_theta"]
            weapon_infos = ego_full_state["weapon_infos"]
            missile_t_fly = weapon_infos["missile_t_fly"]
            missile_in_mid_term = weapon_infos["mid_term"]
            cos_msl_delta_psi = weapon_infos["cos_msl_delta_psi"]
            ammo = ego.ammo
            
            enm_infos = ego_full_state["enm_infos"]
            ally_infos = ego_full_state["ally_infos"]
            
            ego_has_lock = any(temp["enm_locked"] for temp in enm_infos)
            ego_is_locked = any(temp["locked_by_enm"] for temp in enm_infos)
            # 死敌在观测里是填充值（enm_ATA=0，等价于"机头正对敌机"），会把 cos 顶到最大值；
            # 这里按 mask 把死敌抬到 pi（cos=-1，最差），并保持 ata_list 与 dist_list 下标对应
            ata_list = [max(temp["enm_ATA"], (1 - m) * pi) for temp, m in zip(enm_infos, mask_output['enm'])]
            dist_list = [temp["enm_dist"] for temp in enm_infos]
            # 追踪/射后脱离奖励的逐敌机量（模板见 Envs/Tasks/追踪奖励函数调试.py 与 射后脱离奖励函数调试.py）
            enm_alive_ = np.asarray(mask_output['enm'], dtype=float)   # 存活：死敌为 0
            enm_dist_ = np.asarray(dist_list, dtype=float)
            enm_occupied_ = np.asarray([temp["occupied"] for temp in enm_infos], dtype=float)  # 已被队友占用
            enm_k_dist_ = 2.0 ** (-enm_dist_ * DIST_SCALE / 100e3)     # 距离越近越重要，系数非负
                
            # 最近距离和索引
            min_enm_dist = min(dist_list)
            closest_enm_index = dist_list.index(min_enm_dist)
            # 速度奖励（常驻）
            mach = ego.mach
            r_shaping += (mach-1.0)*2 * DENSE_REWARD_WEIGHT/2

            # 贴边界方向引导奖励（常驻）：距边界 ≤30km 时向远离边界的一侧压坡度
            border_info = ego_full_state.get("border", None)
            if border_info is None and hasattr(ego, 'current_state'):
                border_info = ego.current_state.get("border", None)
            if border_info is not None:
                d_hor = float(border_info.get("d_hor2border", 999e3))
                border_LR = float(border_info.get("border_LR", 0))
                # border_LR 为连续值 [-1,1]：航向偏右为负（边界在左），鼓励 sin(φ)>0 即右滚远离左边界；
                # 航向偏左为正（边界在右），鼓励 -sin(φ)>0 即左滚远离右边界；
                # 幅值越大表示航向越偏离"指向中心"方向，压坡度奖励越强
                if d_hor <= 30e3:
                    # r_shaping += np.sign(-border_LR) * sin(ego.phi) * DENSE_REWARD_WEIGHT
                    r_shaping += -border_LR * sin(ego.phi) * DENSE_REWARD_WEIGHT

            # 队友间距（直接取观测中已算好的 ally_dist，即本机到各队友的相对距离，无需再自算）差分缓存：每周期都更新，保证差分跨度恰好为一个周期
            # 死队友在观测里是填充值（ally_dist=100e3），用 mask_output['ally'] 剔除；全部阵亡则 teammate_dist 取 None
            alive_ally_dists = [temp["ally_dist"] for temp, m in zip(ally_infos, mask_output['ally']) if temp and m > 0.5]
            if len(alive_ally_dists) > 0:
                teammate_dist = float(min(alive_ally_dists))
            else:
                teammate_dist = None
            teammate_dist_prev = getattr(ego, 'last_teammate_dist', None)
            if teammate_dist is not None:
                ego.last_teammate_dist = teammate_dist
            
            # 受到威胁时
            if warning:
                # 下高引导
                r_shaping += (-ego.vu/100) * np.sign(threat_theta-(-pi/4)) * DENSE_REWARD_WEIGHT
                # 置尾引导
                abs_threat_delta_psi = np.arccos(cos_threat_delta_psi * 0.999)
                if abs_threat_delta_psi > pi/2:
                    r_shaping += DENSE_REWARD_WEIGHT
                else:
                    r_shaping -= DENSE_REWARD_WEIGHT
                # r_shaping += (abs_threat_delta_psi-pi/2)/(pi/2) * DENSE_REWARD_WEIGHT
            else:
                # 锁定/被锁定
                if missile_t_fly >= 30: # 开火后短时间内豁免保持锁定的需要
                    # 探测有效性奖励
                    r_shaping += (ego_has_lock - ego_is_locked) * DENSE_REWARD_WEIGHT * 0.75 # * 1
                    # 探测数量奖励
                    # r_shaping += (sighted_enm_num - ego_is_locked) * DENSE_REWARD_WEIGHT * 0.75 # * 1
                
                if ego.i_can_guide_msl:
                    r_shaping += 0.15 * DENSE_REWARD_WEIGHT  # 我可以为导弹提供中制导
                
                # if not ego_is_locked and not ego.dead:
                #     r_shaping += 0.75 * DENSE_REWARD_WEIGHT  # （隐蔽奖励）
                
                # 漏选/未选取目标惩罚：全队扣分
                enm_allocateIDs4missile = [missile.target_id for missile in alive_ally_missiles]
                selected_enm_id = [enm.id for enm in enmside_alive_uavs if \
                                    (enm.id in enm_allocatedIDs) or (enm.id in enm_allocateIDs4missile)]
                # 可避免漏选数：友机可覆盖上限 min(N_B, N_R) 减去已选中敌机数，非负截断
                # 蓝方多于红方时选不全属正常，不计入漏选
                ignored_enm_num = max(
                    min(len(egoside_alive_uavs), len(enmside_alive_uavs)) - len(selected_enm_id), 0)
                r_shaping_special += - DENSE_REWARD_WEIGHT * 0.15 * ignored_enm_num  # 每架可避免漏选的敌机扣 0.03
                
                if side == 'r':
                    self.r_ignored_enm_num = ignored_enm_num
                else:
                    self.b_ignored_enm_num = ignored_enm_num
                
                # 制导时
                if missile_t_fly < 40:
                    # 开火后下高
                    r_shaping_special += (-ego.vu/100) * DENSE_REWARD_WEIGHT
                    # 开火后不要继续指着敌机飞了：射后脱离奖励（只算存活敌机，指向 30° 内为负，按最大距离重要度归一）
                    extend_k_ = enm_alive_ * enm_k_dist_
                    extend_ata_ = np.asarray(ata_list, dtype=float)   # 死敌已填充为 pi
                    extend_raw_ = enm_alive_ * extend_k_ * (extend_ata_ < pi/6) * -1 + (1 - enm_alive_) * 0
                    extend_scale_ = extend_k_.max() if extend_k_.max() > 0 else 1e8
                    r_shaping_special += (extend_raw_.min() / extend_scale_) * DENSE_REWARD_WEIGHT

                # 计算当下包围角，需要双方至少存活一架才算有效
                if len(egoside_alive_uavs)>0 and len(enmside_alive_uavs)>0:
                    f2f_line_ = enm_uav_avg_pos_ - ego_uav_avg_pos_
                    avg_surround_angle = 0
                    for uav in egoside_alive_uavs:
                        uav2enm_center_ = enm_uav_avg_pos_ - uav.pos_
                        avg_surround_angle += 1/len(egoside_alive_uavs) * \
                                np.arccos(np.dot(f2f_line_, uav2enm_center_)/(norm(f2f_line_) * norm(uav2enm_center_)) * 0.999)
                else:
                    avg_surround_angle = 0
                
                # 根据我机“包围敌机”的程度变化率给奖励
                if last_surround_angle is not None:
                    delta_last_surr_angle = avg_surround_angle - last_surround_angle  # 计算变化量
                else:
                    delta_last_surr_angle = 0
                
                # 疏开奖励
                r_shaping_special += 0.4 * np.sign(delta_last_surr_angle) * DENSE_REWARD_WEIGHT
                
                # 复制到上一步记录中
                if side == 'r':
                    self.last_r2b_surround_angle = avg_surround_angle
                else:
                    self.last_b2r_surround_angle = avg_surround_angle
                
                # 队友间距分区引导（阶跃，无威胁时）：<40km 鼓励分离，>50km 鼓励靠近，40~50km 不介入，力度为标准密集奖励的 1/3
                if teammate_dist is not None and teammate_dist_prev is not None and missile_t_fly < 40:
                    if teammate_dist < 40e3:
                        # 过近：距离扩大给正奖励，收缩给惩罚
                        r_shaping += (1.0 if teammate_dist >= teammate_dist_prev else -1.0) * DENSE_REWARD_WEIGHT * 0.75 #/1.2
                    # elif teammate_dist > 60e3:
                    #     # 过远：距离收缩给正奖励，扩大给惩罚
                    #     r_shaping += (1.0 if teammate_dist <= teammate_dist_prev else -1.0) * DENSE_REWARD_WEIGHT * 0.75 #/1.2
                
                # 进入不可逃逸区只有banzai
                # 已改为 pilot 内的硬锁定规则（ActorWithATTN.pilot._banzai），不再用奖励引导
                # if min_enm_dist <= 18e3:
                #     ATA_closet = ata_list[closest_enm_index]
                #     r_shaping += np.clip(1 - ATA_closet/(pi/3), -1, 1) * DENSE_REWARD_WEIGHT * 3
                
                # 没有导弹处于中制导阶段
                if (not missile_in_mid_term):
                    # if min_enm_dist <= 18e3:
                    #     current_ATA = ata_list[closest_enm_index]
                    # # 还有段距离就追视线中心附近的目标
                    # else:
                    #     current_ATA = min_enm_ATA
                    
                    # 追踪奖励：只奖励指向未被占用的存活目标（按最大距离重要度归一），死敌按 pi 计
                    track_avail_ = enm_alive_ * (1 - enm_occupied_)
                    track_k_ = track_avail_ * enm_k_dist_
                    track_ata_ = np.asarray(ata_list, dtype=float)   # 死敌已填充为 pi
                    track_raw_ = track_avail_ * track_k_ * np.cos(track_ata_) + (1 - track_avail_) * -1
                    track_scale_ = track_k_.max() if track_k_.max() > 0 else 1e8
                    r_shaping_special += (track_raw_.max() / track_scale_) * DENSE_REWARD_WEIGHT
                    if ammo > 0: # 有弹药，爬高争取发射机会
                        # r_shaping += (ego.vu/100) * DENSE_REWARD_WEIGHT  # 【意外，漏了把这个改成special了】
                        r_shaping_special += (ego.vu/100) * DENSE_REWARD_WEIGHT
                    else: # 没有弹药，不给上升率奖励
                        pass # r_shaping += (-ego.vu/100) * np.sign(ego.alt-5000) * DENSE_REWARD_WEIGHT
            
            
            reward_dict["shaping"] = r_shaping
            reward_dict["shaping"] *= (1-ego.dead) # 死了没有密集奖励
            
            reward_dict["shaping_special"] = r_shaping_special * (1-ego.dead)

            # 结果奖励
            if outcome is not None:
                reward_dict["end"] = outcome * END_REWARD_WEIGHT
            # 事件奖励+调试输出
            events_this_cycle = []
            # 本周期内刚死（last_dead只在此处更新，上一周期结束时已死的不重复记录）
            if ego.dead and not ego.last_dead:
                events_this_cycle.append('被击杀')
                reward_dict["event"] += DIE_WEIGHT
            ego.last_dead = bool(ego.dead)
            # 整周期内出现过的瞬时事件
            if getattr(ego, 'whole_cycle_can_let_go', 0):
                events_this_cycle.append('导弹锁定目标')
                reward_dict["event"] += MSL_LOCK_WEIGHT
            if getattr(ego, 'whole_cycle_got_a_kill', 0):
                events_this_cycle.append('导弹命中目标')
                reward_dict["event"] += KILL_WEIGHT
            if getattr(ego, 'whole_cycle_got_a_miss', 0):
                events_this_cycle.append('导弹脱靶')
                reward_dict["event"] += MISS_WEIGHT * max(0.3, 1-(1-0.3)/(4-1)*ego.ammo)
            if getattr(ego, 'whole_cycle_escape_once', 0):
                events_this_cycle.append('逃脱导弹攻击')
                reward_dict["event"] += ESCAPE_ONCE_WEIGHT
            if outcome == 1:
                events_this_cycle.append('获胜')
            if outcome == -1:
                events_this_cycle.append('落败')
            if outcome == 0:
                events_this_cycle.append('平局')
            
            ego.whole_cycle_escape_once = 0
            ego.whole_cycle_got_a_miss = 0
            ego.whole_cycle_got_a_kill = 0
            ego.whole_cycle_can_let_go = 0

            # 导弹首次进入4km：统计本机全部已发射导弹的锁存标志（含本周期内命中/已死的弹）
            # 时间戳保护同一时刻只结算一次；累计数不清零，用已结算值差分出本周期新增
            if ego.msl_in_4km_t != self.t:
                total_msl_4km = sum(msl.get_in_4km for msl in ego.launched_aim120s)
                new_msl_4km = total_msl_4km - ego.msl_in_4km_count
                if new_msl_4km > 0:
                    events_this_cycle.append('导弹进入4km')
                    reward_dict["event"] += MSL_IN_4KM_WEIGHT * new_msl_4km
                ego.msl_in_4km_t = self.t
                ego.msl_in_4km_count = total_msl_4km
            
            reward_dict["event_record"] = reward_dict["event"] # 数值处理
            
            # 开火奖励/惩罚，通过弹药下降沿判断
            # RL_with_bern=1（默认）：开火惩罚 -5 × ammo 缩放，适合开火-机动同时用RL训练的场景
            # RL_with_bern=0：开火奖励 +5 无缩放，适合不使用RL训练开火的场景
            if ego.ammo < ego.last_ammo_whole_cycle:
                current_target_id = ego.launched_aim120s[-1].target_id
                events_this_cycle.append(f'向{current_target_id}开火')
                # 为主方法设计的开火惩罚(同时也是奖励统计口径)
                fire_punishment_in_design = FOX3 * max(0.3, 1-(1-0.3)/(4-1)*ego.ammo)
                # 按照主方法确定奖励统计口径
                reward_dict["event_record"] += fire_punishment_in_design
                # 如果RL训练开火，就惩罚开火
                if RL_with_bern:
                    reward_dict["event"] += fire_punishment_in_design
                # 如果RL不训练开火，就不惩罚开火，甚至奖励
                else:
                    reward_dict["event"] += abs(FOX3) / 4  # / 2
                ego.last_ammo_whole_cycle = ego.ammo

                 # [新增] 开火记录：快照当前观测，登记最新发射的导弹，等待命中/脱靶回填
                if not hasattr(ego, 'fire_hit_records'):
                    ego.fire_hit_records = []
                if len(ego.launched_aim120s) > 0:
                    newest_msl = ego.launched_aim120s[-1]
                    # 死亡清仓惩罚等 shoot>=1 但本步并无新弹发射的情形，避免重复登记同一枚导弹
                    if all(rec['msl_id'] != newest_msl.id for rec in ego.fire_hit_records):
                        # TODO 即时获取一次瞬时观测，需要适配环境
                        ego.fire_hit_records.append({
                            "msl_id": newest_msl.id,
                            "init_enm_id": self.id2index(ego.id, newest_msl.target_id),
                            "fire_obs": copy.deepcopy(agent_input),
                            "enm_idx": copy.deepcopy(self.id2index(ego.id, newest_msl.target_id)),
                            "hit_record": None,
                        })

            # 每个结算时间点只写一行：无事件时事件栏为空，三类奖励如实记0
            ego.cycle_events.append((t_now, ego.id,
                                     reward_dict["shaping"], reward_dict["end"], reward_dict["event"],
                                     ';'.join(events_this_cycle)))
            
            # 胜负结果可导出
            if side == 'r':
                self.r_outcome = outcome
                if outcome is not None:
                    self.b_outcome = - outcome
            else:
                self.b_outcome = outcome
                if outcome is not None:
                    self.r_outcome = - outcome
        return done, reward_dict