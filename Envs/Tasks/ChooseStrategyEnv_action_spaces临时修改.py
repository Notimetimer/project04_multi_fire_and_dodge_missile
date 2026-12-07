'''

'''

import numpy as np
from random import random
import random
from gym import spaces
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


# 通过继承构建观测空间、奖励函数和终止条件
# 通过类的组合获取各子策略的观测量裁剪

class ChooseStrategyEnv(Battle):
    def __init__(self, args, tacview_show=0, vertices=None):
        super().__init__(args, tacview_show, vertices=vertices)
        self.fly_act_dim = [5, 7] # [5,7] 14
        self.fire_dim = 1
        
        # [新增] 初始化 last_obs 属性，用于记录上一帧状态以计算瞬时奖励
        self.last_obs = None

    """
    需要区分目标死活、填充未发射的导弹信息和死掉的敌机/队友信息，
    1、简单起见，告警信息机械筛选距离最近的，武器信息也用机械筛选时间最近的
    2、只有敌机和队友用变长度序列交给两组注意力机制处理
    3、输出不再是一维数组，仍然是字典包list
    
    
    keys:  fixed, ally[list], enm[list], ally_mask(定长度序列), enm_mask(定长度序列)
    1) 观测变量保持维度一致，并提供mask信息表示是否为填充值
    2) 掩码必须显式给出，交给注意力机制去忽略
    3) 算法包装器需要null_token,不在环境端做处理
    4) mask也必须存入经验池。        
    """
    def get_obs(self, id, pomdp=0, reward_fn=0):
        full_obs = self.base_obs(id, pomdp, reward_fn)
        full_state = self.unscale_state(full_obs)

        ego = self.find_uav_with_id(id)
        side = ego.side
        
        ego_side_num = self.Rnum if side =='r' else self.Bnum
        enm_side_num = self.Bnum if side =='r' else self.Rnum
        
        # 队友mask没有自己
        ally_num = ego_side_num - 1
        mask_ally = np.ones(ally_num)
        # 敌人mask包含了全部敌人
        mask_enm = np.ones(enm_side_num)
        
        information_output = {'fixed':[], 'ally':[], 'enm':[]}
        mask_output = {'ego':1, 'ally':None, 'enm':None}

        # 只缓存一次 scaled_init_mod 以兼顾性能和合法性（组装为dict进行缩放）
        if not hasattr(self, 'scaled_init_mod'):
            self.scaled_init_mod = {}
            for key, array_key in zip(
                ["enm_info", "ally_info", "weapon_info", "RWR_info"],
                ["enm_infos", "ally_infos", "weapon_infos", "RWR_infos"]
                ):
                temp_dict = {array_key: [self.state_init_mod[key]]}
                self.scaled_init_mod[key] = self.scale_state(temp_dict)[array_key][0]

        # 敌机/队友的存活信息不进观测字典，由实体本身判断（与get_state中的排序一致）
        enm_uavs = self.BUAVs if side == 'r' else self.RUAVs
        ally_uavs = [u for u in (self.RUAVs if side == 'r' else self.BUAVs) if u.id != id]

        # 处理自己，如果死了，那就mask=0
        if ego.dead:
            mask_output["ego"] = 0
        else:
            mask_output["ego"] = 1

        # 处理敌人，对死掉的敌人写mask，没有死的敌人计算平均距离
        avg_dist = []
        for i, enm in enumerate(enm_uavs):
            # 死掉的敌人，加mask和填充，仅仅看不到敌人不会用默认值填充
            if enm.dead:
                mask_enm[i] = 0
                full_obs["enm_infos"][i] = copy.deepcopy(self.scaled_init_mod["enm_info"])
            else:
                avg_dist.append(full_state["enm_infos"][i]["enm_dist"])
        ego.dist2enm = 300e3 if (not avg_dist) else np.mean(avg_dist)
        # 处理队友，对死掉的队友写mask，
        for i, ally in enumerate(ally_uavs):
            # 死掉的队友，加mask和填充
            if ally.dead:
                mask_ally[i] = 0
                full_obs["ally_infos"][i] = copy.deepcopy(self.scaled_init_mod["ally_info"])

        # 处理武器（取最新发射的武器）
        if len(full_obs["weapon_infos"]) == 0: # 空列表
            full_obs["weapon_infos"] = copy.deepcopy(self.scaled_init_mod["weapon_info"])
        else:
            # 提取最近的发射
            min_launch_time = 120
            closest_weapon_info = None
            for weapon_info in full_state["weapon_infos"]:
                launch_time = weapon_info["missile_t_fly"]
                if launch_time < min_launch_time:
                    min_launch_time = launch_time
                    closest_weapon_info = weapon_info

            if closest_weapon_info is not None:
                full_obs["weapon_infos"] = self.scale_state({"weapon_infos": [closest_weapon_info]})["weapon_infos"][0]
            else:
                full_obs["weapon_infos"] = copy.deepcopy(self.scaled_init_mod["weapon_info"])

        # 处理威胁（取最近的威胁）
        if len(full_obs["RWR_infos"]) == 0:
            full_obs["RWR_infos"] = copy.deepcopy(self.scaled_init_mod["RWR_info"])
        else:
            # 提取最近的威胁
            min_dist = 100e3
            closest_RWR_info = None
            for RWR_info in full_state["RWR_infos"]:
                dist = RWR_info["threat_distance"]
                if dist < min_dist:
                    min_dist = dist
                    closest_RWR_info = RWR_info

            if closest_RWR_info is not None:
                full_obs["RWR_infos"] = self.scale_state({"RWR_infos": [closest_RWR_info]})["RWR_infos"][0]
            else:
                full_obs["RWR_infos"] = copy.deepcopy(self.scaled_init_mod["RWR_info"])

        # 变长序列在神经网络输入边界展平为 (N, 特征数) 数组
        ally_array = dicts2array(full_obs["ally_infos"], ALLY_KEYS)
        enm_array  = dicts2array(full_obs["enm_infos"], ENM_KEYS)

        # 拼接fixed（FIXED_OBS_SPEC 规定了各dict子字段的展平顺序）
        information_output['fixed'] = flatten_fixed_obs(full_obs)
        information_output['ally'] = ally_array
        information_output['enm'] = enm_array
        # 占位符，真正填入数据只能在主循环里
        # information_output['enm_chosen'] = np.zeros(len(enm_array))
        # 现在环境可以直接给出目标是否有分配导弹
        information_output['enm_chosen'] = np.array([temp["occupied"] for temp in full_obs["enm_infos"]])

        # [新增] 同步维护“本方在途导弹的攻击目标集合”，供 combat_terminate_and_reward 的漏选惩罚使用：
        # 原先由主循环在决策步末尾写入 env.allocatedIDs_*，现在随 get_obs 每次调用直接覆盖，
        # 取本方全部在途导弹的 target_id（与 enm_chosen 的 occupied 同一口径）
        if id in self.RUAV_ids:
            our_alive_msl = self.alive_r_missiles
            self.allocatedIDs_r2b = set([msl.target_id for msl in our_alive_msl])
        else:
            our_alive_msl = self.alive_b_missiles
            self.allocatedIDs_b2r = set([msl.target_id for msl in our_alive_msl])
        
        
        mask_output['ally'] = mask_ally
        mask_output['enm'] = mask_enm

        full_obs_unscaled = self.unscale_processed_obs(full_obs)
        return information_output, mask_output, full_obs_unscaled
    
    # 不做策略蒸馏，删除反扁平化处理
    
    # 被压缩的观测信息反缩放需要适配原先unscale的格式
    def unscale_processed_obs(self, obs_input):

        s = copy.deepcopy(obs_input)
        # 单个dict封装为list以适配 unscale_state 的遍历结构
        if "weapon_infos" in s:
            s["weapon_infos"] = [s["weapon_infos"]]
        if "RWR_infos" in s:
            s["RWR_infos"] = [s["RWR_infos"]]

        s1 = self.unscale_state(s)
        if "weapon_infos" in s1:
            s1["weapon_infos"]=s1["weapon_infos"][0]
        if "RWR_infos" in s1:
            s1["RWR_infos"]=s1["RWR_infos"][0]
        return s1
    
    # 雷达动作(只有开关)
    def radar_action(self, id, action):
        ego = self.find_uav_with_id(id)
        if action and (not ego.dead):
            ego.radar_on = 1
        else:
            ego.radar_on = 0
        return ego.radar_on

    # 发射9x
    def fire_9x(self, source_id, enm_index):
        ego = self.find_uav_with_id(source_id)
        ego_side = ego.side
        if ego_side =='r':
            enm_side = 'b'
            ego_num = self.Rnum
            enm_num = self.Bnum
        else:
            enm_side = 'r'
            ego_num = self.Bnum
            enm_num = self.Rnum
        
        # 输入动作与动力运动学状态
        max_enm_index = enm_num + 1 # 预留多一个槽位给null_token
        # 环境端不静默吞掉虚目标/越界索引，直接抛错暴露 source_id 与 enm_index，便于定位 actor 输出问题
        if enm_index >= enm_num:
            raise ValueError(
                f"[fire_9x] source_id={source_id} 收到越界/虚目标索引 enm_index={enm_index}, "
                f"enm_num={enm_num} (合法范围 0~{enm_num - 1})"
            )
        can_fire = 1

        new_missile_id = None
        ego = self.find_uav_with_id(source_id)
        enm_id = self.index2id(source_id, enm_index, relation='enm')
        enm = self.find_uav_with_id(enm_id)
        ego_state = self.get_state(source_id)
        
        # tabu 自变量
        enm_locked = ego_state["enm_infos"][enm_index]["enm_locked"]
        ATA = ego_state["enm_infos"][enm_index]["enm_ATA"]
        distance = ego_state["enm_infos"][enm_index]["enm_dist"]
        cos_AA_hor = ego_state["enm_infos"][enm_index]["cos_enm_AA"]

        # 绝对禁止开火条件
        # 1. 我死了
        case1 = ego.dead
        # 2. 没有弹药
        case2 = (ego.ammo_9x == 0)

        # 绝对禁止开火情况
        if case1 or case2 :
            return None

        # 部分禁止开火条件
        # tabu1. 未锁定目标
        tabu_case1 = not enm_locked
        # tabu2. 目标已死
        tabu_case2 = enm.dead

        if (tabu_case1 or tabu_case2):
            can_fire = 0
        
        # 发射导弹
        if can_fire:
            # 调用唯一注册入口，严禁直接修改self.Rmissiles或self.Bmissiles
            new_missile_id = self.launch_9x(source_id, enm_id)



    # 开火动作,这个函数一次只处理一枚导弹的发射
    def fire_120(self, source_id, enm_index, tabu=0):
        ego = self.find_uav_with_id(source_id)
        ego_side = ego.side
        if ego_side =='r':
            enm_side = 'b'
            ego_num = self.Rnum
            enm_num = self.Bnum
        else:
            enm_side = 'r'
            ego_num = self.Bnum
            enm_num = self.Rnum
        
        # 输入动作与动力运动学状态
        max_enm_index = enm_num + 1 # 预留多一个槽位给null_token
        # 环境端不静默吞掉虚目标/越界索引，直接抛错暴露 source_id 与 enm_index，便于定位 actor 输出问题
        if enm_index >= enm_num:
            raise ValueError(
                f"[fire_120] source_id={source_id} 收到越界/虚目标索引 enm_index={enm_index}, "
                f"enm_num={enm_num} (合法范围 0~{enm_num - 1})"
            )
        can_fire = 1

        new_missile_id = None
        ego = self.find_uav_with_id(source_id)
        enm_id = self.index2id(source_id, enm_index, relation='enm')
        enm = self.find_uav_with_id(enm_id)
        ego_state = self.get_state(source_id)
        
        # tabu 自变量
        enm_locked = ego_state["enm_infos"][enm_index]["enm_locked"]
        ATA = ego_state["enm_infos"][enm_index]["enm_ATA"]
        distance = ego_state["enm_infos"][enm_index]["enm_dist"]
        cos_AA_hor = ego_state["enm_infos"][enm_index]["cos_enm_AA"]

        # 绝对禁止开火条件
        # 1. 我死了
        case1 = ego.dead
        # 2. 没有弹药
        case2 = (ego.ammo == 0)

        # 绝对禁止开火情况
        if case1 or case2 :
            return None

        # 部分禁止开火条件
        # tabu1. 未锁定目标
        tabu_case1 = not enm_locked
        # tabu2. 目标已死
        tabu_case2 = enm.dead
        # tabu3. 冷却时间（不建议放在环境端）

        if tabu and (tabu_case1 or tabu_case2):
            can_fire = 0
        
        # 发射导弹
        if can_fire:
            # 调用唯一注册入口，严禁直接修改self.Rmissiles或self.Bmissiles
            new_missile_id = self.launch_120(source_id, enm_id)
            print(f"{ego.id}向{enm_id}发射一枚中距弹")
        return new_missile_id

    # 只针对一个敌机的动作空间（不考虑队友也不考虑综合情况）
    "动作空间留多一个槽位，用来接住null_token输出的index"
    def maneuver_for_1_enm(self, id, enm_index, action, full_obs_at_the_moment):
        ego = self.find_uav_with_id(id)
        ego_side = ego.side
        if ego_side =='r':
            enm_side = 'b'
            ego_num = self.Rnum
            enm_num = self.Bnum
        else:
            enm_side = 'r'
            ego_num = self.Bnum
            enm_num = self.Rnum
        
        # 动作空间也需要知道智能体“看到什么”
        # 导弹的信息和威胁的信息被压缩
        vice_uav_states = self.unscale_processed_obs(full_obs_at_the_moment)

        # 输入动作与动力运动学状态
        max_enm_index = enm_num + 1 # 预留多一个槽位给null_token
        # 环境端不静默吞掉虚目标/越界索引，直接抛错暴露 id 与 enm_index
        if enm_index >= enm_num:
            raise ValueError(
                f"[maneuver_for_1_enm] id={id} 收到越界/虚目标索引 enm_index={enm_index}, "
                f"enm_num={enm_num} (合法范围 0~{enm_num - 1})"
            )
        # 执行动作前筛选目标
        vice_uav_states["enm_infos"] = vice_uav_states["enm_infos"][enm_index]
        ego.current_target_id = self.index2id(ego.id, enm_index, relation='enm') # 根据index找到id
        enm_info = vice_uav_states["enm_infos"]

        # 队友的方位没有考虑在动作空间里，暂不做压缩
        
        # 敌机信息
        cos_delta_psi = enm_info["cos_enm_delta_psi"]
        sin_delta_psi = enm_info["sin_enm_delta_psi"]
        delta_theta = enm_info["enm_delta_theta"]
        distance = enm_info["enm_dist"]
        speed = vice_uav_states["ego_main"]["v_ego"]
        alt = vice_uav_states["ego_main"]["h_ego"]
        d_hor = vice_uav_states["border"]["d_hor2border"]
        leftright = vice_uav_states["border"]["border_LR"]
        d2center = vice_uav_states["border"]["dist_from_center"]
        delta_psi = atan2(sin_delta_psi, cos_delta_psi)
        delta_psi_threat = atan2(vice_uav_states["RWR_infos"]["sin_threat_delta_psi"], vice_uav_states["RWR_infos"]["cos_threat_delta_psi"])

        warning = vice_uav_states["RWR_infos"]["warning"]

        # 动作空间正交化
        action_v, action_h = action
        # 速度指令，锁定340
        speed_cmd = 340
        
        # 垂直方向指令
        theta = ego.theta
        if action_v == 0: # 比目标高50°
            theta_desired = np.clip(theta+delta_theta+np.radians(30), -pi/2, pi/2)
        if action_v == 1: # 比目标高20°
            theta_desired = np.clip(theta+delta_theta+np.radians(1), -pi/2, pi/2)
        if action_v == 2:
            theta_desired = np.clip(theta+delta_theta+np.radians(-45), -pi/2, pi/2)

        #     theta_desired = np.clip(theta+delta_theta+np.radians(20), -pi/2, pi/2)
        # if action_v == 2: # 纯追踪
        #     theta_desired = np.clip(theta+delta_theta+np.radians(1), -pi/2, pi/2)
        # if action_v == 3: # 比目标低30°
        #     theta_desired = np.clip(theta+delta_theta+np.radians(-30), -pi/2, pi/2)
        # if action_v == 4: # 急速下降
        #     theta_desired = np.radians(-75)
        
        # 水平方向指令：
        # 追踪
        if action_h == 0:
            delta_psi_cmd = np.clip(delta_psi, -pi/2, pi/2)
        # 左crank
        if action_h == 1:
            delta_psi_cmd = sub_of_radian(delta_psi - 55 * pi/180, 0)
            theta_desired = np.clip(theta_desired, -pi/4, pi/4) # 防止无效crank
        # 右crank
        if action_h == 5:
            delta_psi_cmd = sub_of_radian(delta_psi + 55 * pi/180, 0)
            theta_desired = np.clip(theta_desired, -pi/4, pi/4) # 防止无效crank
        # 3线
        if action_h == 2:
            delta_psi_temp = delta_psi_threat if warning else delta_psi
            delta_psi_cmd = sub_of_radian(delta_psi_temp - pi/2, 0)
        # 9线
        if action_h == 4:
            delta_psi_temp = delta_psi_threat if warning else delta_psi
            delta_psi_cmd = sub_of_radian(delta_psi_temp + pi/2, 0)
        # 置尾机动
        if action_h == 3:
            delta_psi_temp = delta_psi_threat if warning else delta_psi
            delta_psi_cmd = np.clip(sub_of_radian(delta_psi_temp, pi), -pi/2, pi/2)

        # 回中心(连续动作空间离散化禁止使用)
        if action_h == 6:
            line2center = np.array([self.horizontal_center[0]-ego.pos_[0], self.horizontal_center[1]-ego.pos_[2]])
            psi2center = np.arctan2(line2center[1], line2center[0])
            dist2center = norm(line2center)
            delta_psi_cmd = sub_of_radian(psi2center, ego.psi) * dist2center/self.R_cage

        # 给对比算法新增的韩浩然TIM动作
        # 直飞
        if action_h == 7:
            delta_psi_cmd = 0
        # 左转
        if action_h == 8:
            delta_psi_cmd = -pi/2
        # 右转
        if action_h == 9:
            delta_psi_cmd = pi/2
        # 半筋斗前半段
        if action_h == 10:
            delta_psi_cmd = pi
            theta_desired = np.radians(80)
        # 破S前半段
        if action_h == 11:
            delta_psi_cmd = pi
            theta_desired = -np.radians(80)
            
        # 处理指令，让crank的时候依然能够保持锁定
        target_delta_point_ = np.array([
            cos(theta + delta_theta) * cos(delta_psi),
            sin(theta + delta_theta),
            cos(theta + delta_theta) * sin(delta_psi)
        ])
        desired_point_ = np.array([
            cos(theta_desired) * cos(delta_psi_cmd),
            sin(theta_desired),
            cos(theta_desired) * sin(delta_psi_cmd)
        ])
        
        ATA_estimated = np.arccos(np.dot(desired_point_, target_delta_point_)*0.999)
        if ATA_estimated > np.radians(59):
            axis_ = np.cross(target_delta_point_, desired_point_)
            axis_ = axis_ / (norm(axis_) + 1e-6)
            target_delta_point_ = RodRot(target_delta_point_, axis_, np.radians(59))
            
            if action_h in[1,5]:
                theta_desired = np.arcsin(target_delta_point_[1])
                delta_psi_cmd = np.arctan2(target_delta_point_[2], target_delta_point_[0])

        
        # 不能出安全高度范围
        delta_height_cmd = np.clip(theta_desired/pi*2*5000, 
                                   self.min_alt_safe-ego.alt, 
                                   self.max_alt_safe-ego.alt)

        return np.array([delta_height_cmd, delta_psi_cmd, speed_cmd])

    # 进攻动作针对单个敌机，防御动作针对敌机方位的分布均值
    def maneuver_for_many_enm(self, id, enm_index, action, full_obs_at_the_moment):
        ego = self.find_uav_with_id(id)
        ego_side = ego.side
        if ego_side =='r':
            enm_side = 'b'
            ego_num = self.Rnum
            enm_num = self.Bnum
        else:
            enm_side = 'r'
            ego_num = self.Bnum
            enm_num = self.Rnum
        
        # 动作空间也需要知道智能体“看到什么”
        # 导弹的信息和威胁的信息被压缩
        vice_uav_states = self.unscale_processed_obs(full_obs_at_the_moment)

        # 输入动作与动力运动学状态
        max_enm_index = enm_num + 1 # 预留多一个槽位给null_token
        # 环境端不静默吞掉虚目标/越界索引，直接抛错暴露 id 与 enm_index
        if enm_index >= enm_num:
            raise ValueError(
                f"[maneuver_for_1_enm] id={id} 收到越界/虚目标索引 enm_index={enm_index}, "
                f"enm_num={enm_num} (合法范围 0~{enm_num - 1})"
            )
        # 执行动作前筛选目标
        vice_uav_states["enm_infos"] = vice_uav_states["enm_infos"][enm_index]
        ego.current_target_id = self.index2id(ego.id, enm_index, relation='enm') # 根据index找到id
        enm_info = vice_uav_states["enm_infos"]

        # 队友的方位没有考虑在动作空间里，暂不做压缩
        
        # 敌机信息
        cos_delta_psi = enm_info["cos_enm_delta_psi"]
        sin_delta_psi = enm_info["sin_enm_delta_psi"]
        delta_theta = enm_info["enm_delta_theta"]
        distance = enm_info["enm_dist"]
        speed = vice_uav_states["ego_main"]["v_ego"]
        alt = vice_uav_states["ego_main"]["h_ego"]
        d_hor = vice_uav_states["border"]["d_hor2border"]
        leftright = vice_uav_states["border"]["border_LR"]
        d2center = vice_uav_states["border"]["dist_from_center"]
        delta_psi = atan2(sin_delta_psi, cos_delta_psi)
        delta_psi_threat = atan2(vice_uav_states["RWR_infos"]["sin_threat_delta_psi"], vice_uav_states["RWR_infos"]["cos_threat_delta_psi"])

        warning = vice_uav_states["RWR_infos"]["warning"]

        # 可观测的敌机相对方位列表
        cos_delta_psi_list = [vice_uav_states["enm_infos"][i]["cos_enm_delta_psi"] for i in enm_num if vice_uav_states["enm_observable"] > 0]
        sin_delta_psi_list = [vice_uav_states["enm_infos"][i]["sin_enm_delta_psi"] for i in enm_num if vice_uav_states["enm_observable"] > 0]
        if (not cos_delta_psi_list) or (not sin_delta_psi_list):
            cos_delta_psi_list = [1]
            sin_delta_psi_list = [0]
        avg_delta_psi = atan2(sum(sin_delta_psi_list), sum(cos_delta_psi_list))
        
        # 动作空间正交化
        action_v, action_h = action
        # 速度指令，锁定340
        speed_cmd = 340
        
        # 垂直方向指令
        theta = ego.theta
        if action_v == 0: # 比目标高50°
            theta_desired = np.clip(theta+delta_theta+np.radians(30), -pi/2, pi/2)
        if action_v == 1: # 比目标高20°
            theta_desired = np.clip(theta+delta_theta+np.radians(1), -pi/2, pi/2)
        if action_v == 2:
            theta_desired = np.clip(theta+delta_theta+np.radians(-45), -pi/2, pi/2)

        #     theta_desired = np.clip(theta+delta_theta+np.radians(20), -pi/2, pi/2)
        # if action_v == 2: # 纯追踪
        #     theta_desired = np.clip(theta+delta_theta+np.radians(1), -pi/2, pi/2)
        # if action_v == 3: # 比目标低30°
        #     theta_desired = np.clip(theta+delta_theta+np.radians(-30), -pi/2, pi/2)
        # if action_v == 4: # 急速下降
        #     theta_desired = np.radians(-75)
        
        # 水平方向指令：
        # 追踪
        if action_h == 0:
            delta_psi_cmd = np.clip(delta_psi, -pi/2, pi/2)
        # 左crank
        if action_h == 1:
            delta_psi_cmd = sub_of_radian(delta_psi - 55 * pi/180, 0)
            theta_desired = np.clip(theta_desired, -pi/4, pi/4) # 防止无效crank
        # 右crank
        if action_h == 5:
            delta_psi_cmd = sub_of_radian(delta_psi + 55 * pi/180, 0)
            theta_desired = np.clip(theta_desired, -pi/4, pi/4) # 防止无效crank
        # 3线
        if action_h == 2:
            delta_psi_temp = delta_psi_threat if warning else avg_delta_psi # delta_psi
            delta_psi_cmd = sub_of_radian(delta_psi_temp - pi/2, 0)
        # 9线
        if action_h == 4:
            delta_psi_temp = delta_psi_threat if warning else avg_delta_psi # delta_psi
            delta_psi_cmd = sub_of_radian(delta_psi_temp + pi/2, 0)
        # 置尾机动
        if action_h == 3:
            delta_psi_temp = delta_psi_threat if warning else avg_delta_psi # delta_psi
            delta_psi_cmd = np.clip(sub_of_radian(delta_psi_temp, pi), -pi/2, pi/2)

        # 回中心(连续动作空间离散化禁止使用)
        if action_h == 6:
            line2center = np.array([self.horizontal_center[0]-ego.pos_[0], self.horizontal_center[1]-ego.pos_[2]])
            psi2center = np.arctan2(line2center[1], line2center[0])
            dist2center = norm(line2center)
            delta_psi_cmd = sub_of_radian(psi2center, ego.psi) * dist2center/self.R_cage

        # 给对比算法新增的韩浩然TIM动作
        # 直飞
        if action_h == 7:
            delta_psi_cmd = 0
        # 左转
        if action_h == 8:
            delta_psi_cmd = -pi/2
        # 右转
        if action_h == 9:
            delta_psi_cmd = pi/2
        # 半筋斗前半段
        if action_h == 10:
            delta_psi_cmd = pi
            theta_desired = np.radians(80)
        # 破S前半段
        if action_h == 11:
            delta_psi_cmd = pi
            theta_desired = -np.radians(80)
            
        # 处理指令，让crank的时候依然能够保持锁定
        target_delta_point_ = np.array([
            cos(theta + delta_theta) * cos(delta_psi),
            sin(theta + delta_theta),
            cos(theta + delta_theta) * sin(delta_psi)
        ])
        desired_point_ = np.array([
            cos(theta_desired) * cos(delta_psi_cmd),
            sin(theta_desired),
            cos(theta_desired) * sin(delta_psi_cmd)
        ])
        
        ATA_estimated = np.arccos(np.dot(desired_point_, target_delta_point_)*0.999)
        if ATA_estimated > np.radians(59):
            axis_ = np.cross(target_delta_point_, desired_point_)
            axis_ = axis_ / (norm(axis_) + 1e-6)
            target_delta_point_ = RodRot(target_delta_point_, axis_, np.radians(59))
            
            if action_h in[1,5]:
                theta_desired = np.arcsin(target_delta_point_[1])
                delta_psi_cmd = np.arctan2(target_delta_point_[2], target_delta_point_[0])

        
        # 不能出安全高度范围
        delta_height_cmd = np.clip(theta_desired/pi*2*5000, 
                                   self.min_alt_safe-ego.alt, 
                                   self.max_alt_safe-ego.alt)

        return np.array([delta_height_cmd, delta_psi_cmd, speed_cmd])


    # 综合动作空间（考虑队友和综合情况）
    def go_back(self, id, full_obs_at_the_moment):
        pass
                            
    # 近距杀方法，多对多也能用（加了print）
    def close_range_kill(self,):
        gun_shot_distance = 2e3
        gun_shot_angle = np.radians(15) # pi / 3
        for ruav in self.RUAVs:
            if ruav.dead:
                continue
            for buav in self.BUAVs:
                if buav.dead:
                    continue
                elif norm(ruav.pos_ - buav.pos_) >= gun_shot_distance: # 8e3:
                    continue
                else:
                    Lbr_ = ruav.pos_ - buav.pos_
                    Lrb_ = buav.pos_ - ruav.pos_
                    dist = norm(Lbr_)
                    # 求解hot-cold关系
                    cos_ATA_r = np.dot(Lrb_, ruav.vel_) / (dist * ruav.speed)
                    cos_ATA_b = np.dot(Lbr_, buav.vel_) / (dist * buav.speed)
                    # # 双杀
                    # if cos_ATA_r >= cos(gun_shot_angle) and cos_ATA_b >= cos(gun_shot_angle):
                    #     ruav.dead = True
                    #     buav.dead = True
                    #     ruav.got_hit = True
                    #     buav.got_hit = True
                    #     print('近距双杀')
                    # 单杀
                    # 红杀蓝
                    if cos_ATA_r >= cos(gun_shot_angle) and cos_ATA_b < cos(pi-gun_shot_angle):
                        buav.dead = True
                        buav.got_hit = True
                        print('红枪杀蓝')
                    # 蓝杀红
                    if cos_ATA_r < cos(pi-gun_shot_angle) and cos_ATA_b >= cos(gun_shot_angle):
                        ruav.dead = True
                        ruav.got_hit = True
                        print('蓝枪杀红')

    # 近距格斗弹自动发射，多对多也能用（规则控制，不需要RL）
    def close_range_shoot(self, fire_range=10e3, fire_angle=np.radians(50), cooldown=10): # pi/3
        # fire_angle只能比导弹允许角度小
        if aim9x.sight_angle_max < fire_angle:
            fire_angle = aim9x.sight_angle_max
        for uav in self.UAVs:
            if uav.dead:
                continue
            # 9x 弹药与开火冷却检查（冷却只在 uav.launch_9x 内部查，这里提前拦截防崩）
            if uav.ammo_9x <= 0 or self.t - uav.last_9x_launch_time < cooldown:
                continue
            enemies = self.BUAVs if uav.red else self.RUAVs
            # 找最近的存活敌机
            target, min_dist = None, fire_range
            for enm in enemies:
                if enm.dead:
                    continue
                dist = norm(enm.pos_ - uav.pos_)
                if dist < min_dist:
                    target, min_dist = enm, dist
            if target is None:
                continue
            # 角度条件：目标位于本机速度方向的离轴锥角内
            L_ = target.pos_ - uav.pos_
            cos_ATA = np.dot(uav.vel_, L_) / (uav.speed * min_dist + 1e-8)
            if cos_ATA < cos(fire_angle):
                continue
            # 调用唯一注册入口，严禁直接修改self.Rmissiles或self.Bmissiles
            new_missile = self.launch_9x(uav.id, target.id)
            if new_missile is not None:
                print(f'{uav.side}侧{uav.id}格斗弹发射')
