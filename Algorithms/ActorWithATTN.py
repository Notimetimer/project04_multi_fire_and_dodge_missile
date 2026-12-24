"""
使用残差路径直接把enm_chosen特征作用到自注意力输入前
"""

import os
from math import *
import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli, Categorical
import torch.nn.functional as F

VERT_DIM = 3                      # 垂直动作维度
HOR_DIM = 7                       # 水平动作维度
_MASK_VAL = 1e8                   # 掩码填充值（-inf 量级，保证 softmax 后概率为 0）

# 规避模式（warning=True）下，仅允许水平动作索引 {2,3,4}，其余维度置为 -1e8
# hor顺序： 前，右前，右，后，左，左前，巡逻
_EVADE_HOR_MASK = torch.tensor([-1, -1, 0, 0, 0, -1, -1], dtype=torch.float32) * _MASK_VAL

# banzai 锁定：所选目标距离 < BANZAI_DIST（不可逃逸区）、所选目标存在锁定关系（我锁它 / 它锁我）、
# 且最近一枚导弹已发射超过 BANZAI_COOLDOWN_T 秒（或从未发射）时，
# 直接锁定 水平=追踪(0) / 垂直=直指目标(1)：先打出去才能脱离，告警与否不参与判断
BANZAI_DIST = 18e3  # 设置为0可以关闭强制banzai
BANZAI_HOR_IDX = 0
BANZAI_VERT_IDX = 1
BANZAI_COOLDOWN_T = 50   # 开火后释放窗口：刚开过火先不强制，冷却结束后才重新进入 banzai，
# 设置为1e9可以关闭强制banzai

# # 废弃接口：通过json控制开火是否受SLA控制
# import json
# with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mask_config.json'),
#               'r', encoding='utf-8') as _f:
#         _FIRE_INCLUDED_IN_RL = bool(json.load(_f).get('fire_included_in_RL', 1))

import json

# enm_chosen 残差支路的开关（mask_config.json 的 "enm_chosen"）：
# 构造网络时读取一次，之后 forward 不再读盘；缺省/读取失败时按关闭处理（只有 1 才启用）
_MASK_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mask_config.json')


def load_mask_config(override=None):
    # 只关心 enm_chosen；ver/hor 是过时的接口字段，不再读取
    cfg = {'enm_chosen': 0}
    try:
        with open(_MASK_CONFIG_PATH, 'r', encoding='utf-8') as f:
            cfg['enm_chosen'] = int(json.load(f).get('enm_chosen', 0))
    except Exception as e:
        print(f"[mask_config] 加载 {_MASK_CONFIG_PATH} 失败，enm_chosen 默认关闭。错误: {e}")
    if override and 'enm_chosen' in override:
        cfg['enm_chosen'] = int(override['enm_chosen'])
    return cfg

# 单头交叉注意力模块：query 来自自身状态，key/value 来自实体序列。
# 签名不再单独接收 embed_dim，强制 embed_dim == entity_dim。
# 仅产生分数（供调用方采样选谁），不负责特征投影；调用方从原值切片。
class PointerNetAttention(nn.Module):
    def __init__(self, query_dim, entity_dim):
        super().__init__()
        self.embed_dim = entity_dim
        self.scale = entity_dim ** -0.5
        self.query_proj = nn.Linear(query_dim, entity_dim)
        self.key_proj = nn.Linear(entity_dim, entity_dim)

    def forward(self, query_state, entity_seq, mask=None):
        # query_proj / key_proj 仅用于算 score（query 与 key 的点积），
        # 第二个返回值不再使用：调用方直接从原值 gather
        query = self.query_proj(query_state)         # (B, E)
        keys = self.key_proj(entity_seq)              # (B, N, E)
        scores = torch.einsum('be,bne->bn', query, keys) * self.scale
        if mask is not None:
            scores = scores.masked_fill(~mask, -_MASK_VAL)
        return scores


# 单头 QKV 交叉注意力聚合模块：query 来自本机状态，key/value 来自实体序列，
# 输出 softmax 权重对 value 的加权求和，将实体序列池化为单一嵌入 (B, E)。
# 与 PointerNetAttention（指针网络，输出打分供离散采样）不同，本模块只聚合特征，不产生选择分布。
# 约定：entity_seq 原值直接作为 values，禁止对 values 做任何投影；
# embed_dim 强制等于 entity_dim，所以 __init__ 不再单独接收 embed_dim 参数。
class CrossAttentionPooling(nn.Module):
    def __init__(self, query_dim, entity_dim):
        super().__init__()
        self.embed_dim = entity_dim                          # 强制 embed_dim == entity_dim
        self.scale = entity_dim ** -0.5
        self.query_proj = nn.Linear(query_dim, entity_dim)   # 投到 entity_dim
        self.key_proj = nn.Linear(entity_dim, entity_dim)    # 仅用于 score 计算，与 values 无关

    def forward(self, query_state, entity_seq, mask=None):
        query = self.query_proj(query_state)              # (B, E)
        keys = self.key_proj(entity_seq)                  # (B, N, E)
        values = entity_seq                               # (B, N, E)，原值不动，禁止投影
        scores = torch.einsum('be,bne->bn', query, keys) * self.scale
        if mask is not None:
            scores = scores.masked_fill(~mask, -_MASK_VAL)
        weights = torch.softmax(scores, dim=-1)           # (B, N)，掩码槽位权重为 0
        return torch.einsum('bn,bne->be', weights, values)  # (B, E)，加权平均 entity_seq 原值


# 异构自注意力模块：fixed / enm / ally 三类实体各自持有独立的 Q/K/V 投影，
# 拼接成统一序列后做一次 scaled dot-product 自注意力，再按原 seq 切分回三类。
# key 侧支持 enm / ally 掩码（fixed 槽位始终有效，保证每行 softmax 不退化）。
class HeterogeneousSelfAttention(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim
        self.scale = embed_dim ** -0.5
        # fixed 类独立投影
        self.w_q_f = nn.Linear(embed_dim, embed_dim)
        self.w_k_f = nn.Linear(embed_dim, embed_dim)
        self.w_v_f = nn.Linear(embed_dim, embed_dim)
        # enm 类独立投影
        self.w_q_e = nn.Linear(embed_dim, embed_dim)
        self.w_k_e = nn.Linear(embed_dim, embed_dim)
        self.w_v_e = nn.Linear(embed_dim, embed_dim)
        # ally 类独立投影
        self.w_q_a = nn.Linear(embed_dim, embed_dim)
        self.w_k_a = nn.Linear(embed_dim, embed_dim)
        self.w_v_a = nn.Linear(embed_dim, embed_dim)

    def forward(self, e_f, e_e, e_a, enm_mask=None, ally_mask=None):
        # e_f: (B, 1, D), e_e: (B, Ne, D), e_a: (B, Na, D)
        Q_f = self.w_q_f(e_f)
        K_f = self.w_k_f(e_f)
        V_f = self.w_v_f(e_f)
        
        Q_e = self.w_q_e(e_e)
        K_e = self.w_k_e(e_e)
        V_e = self.w_v_e(e_e)
        
        Q_a = self.w_q_a(e_a)
        K_a = self.w_k_a(e_a)
        V_a = self.w_v_a(e_a)

        # 沿 seq 维拼接为统一序列 s = 1 + Ne + Na
        Q = torch.cat((Q_f, Q_e, Q_a), dim=1)   # (B, s, D)
        K = torch.cat((K_f, K_e, K_a), dim=1)
        V = torch.cat((V_f, V_e, V_a), dim=1)

        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # (B, s, s)

        # key 侧掩码：fixed 槽位始终有效，enm / ally 按各自 mask 屏蔽
        if enm_mask is not None or ally_mask is not None:
            B, s, _ = Q.shape
            N_e = e_e.shape[1]
            N_a = e_a.shape[1]
            key_valid = torch.ones(B, s, dtype=torch.bool, device=Q.device)
            if enm_mask is not None:
                key_valid[:, 1:1 + N_e] = enm_mask
            if ally_mask is not None:
                key_valid[:, 1 + N_e:1 + N_e + N_a] = ally_mask
            scores = scores.masked_fill(~key_valid.unsqueeze(1), -_MASK_VAL)

        attn = torch.softmax(scores, dim=-1)
        e_prime = torch.matmul(attn, V)  # (B, s, D)

        # 按原 seq 切回三类
        N_e = e_e.shape[1]
        N_a = e_a.shape[1]
        e_f_prime = e_prime[:, 0:1, :]                      # (B, 1, D)
        e_e_prime = e_prime[:, 1:1 + N_e, :]                # (B, Ne, D)
        e_a_prime = e_prime[:, 1 + N_e:1 + N_e + N_a, :]    # (B, Na, D)
        return e_f_prime, e_e_prime, e_a_prime



# 选择器网络：用两个独立的交叉注意力模块分别压缩 enm / ally 的 seq_len 维度，
# 选出一个敌机一个队友，把它们的嵌入与 fixed 拼接后交给 pilot。
class selector(nn.Module):
    def __init__(self, fixed_dim, enm_shape, ally_shape, embed_dim=64, enm_chosen_override=None):
        super().__init__()
        self.fixed_dim = fixed_dim
        self.enm_shape = enm_shape
        self.ally_shape = ally_shape
        self.enm_num = enm_shape[0]
        self.ally_num = ally_shape[0]
        self.embed_dim = embed_dim

        # 三类输入各自的 embedding 层，投影到统一的 embed_dim
        self.fixed_embed = nn.Linear(fixed_dim, embed_dim)
        self.enm_embed = nn.Linear(enm_shape[1], embed_dim)
        self.ally_embed = nn.Linear(ally_shape[1], embed_dim)
        # enm_chosen 残差支路的嵌入参数 (1, d)：零初始化使支路初始输出为 0，初始前向行为与原计算图一致
        self.enm_chosen_embed = nn.Parameter(torch.zeros(1, embed_dim))
        # 支路开关：mask_config.json 的 enm_chosen==1 时才启用（构造时读一次）；
        # 关闭时参数仍保留在 state_dict 中以兼容旧权重，但不参与前向。
        # 调用方传入 enm_chosen_override（0/1）时优先级高于 json；None 表示沿用 json
        if enm_chosen_override is None:
            self.use_enm_chosen = bool(load_mask_config().get('enm_chosen', 0))
        else:
            self.use_enm_chosen = bool(int(enm_chosen_override))

        # 异构自注意力模块：让 fixed/enm/ally 在统一维度上交互
        self.het_attn = HeterogeneousSelfAttention(embed_dim)

        # 敌机与友机各自独立的交叉注意力模块：query/key 投影参数互不共享
        # query 来自 e_f' (embed_dim)，entity 来自 e_e'/e_a' (embed_dim)
        self.enm_attn = PointerNetAttention(embed_dim, embed_dim)
        self.ally_attn = CrossAttentionPooling(embed_dim, embed_dim)

    def forward(self, agent_inputs, mask_inputs, rule_inputs, enm_idx=None, temperature=1.0,
                return_enm_logits=False):
        fixed = agent_inputs['fixed'] # 应该是(batch, fixed_dim)
        enm = agent_inputs['enm'] # 应该是(batch, enm_num, enm_shape[1])
        ally = agent_inputs['ally'] # 应该是(batch, ally_num, ally_shape[1])
        enm_mask = mask_inputs.get('enm') # 应该是(batch, enm_num)
        ally_mask = mask_inputs.get('ally') # 应该是(batch, ally_num)

        # 三类输入各自 embedding 到统一维度 d；fixed 补 seq 维以便与实体序列对齐
        e_f = self.fixed_embed(fixed.unsqueeze(1))   # (B, 1, d)
        e_e = self.enm_embed(enm)                     # (B, Ne, d)
        e_a = self.ally_embed(ally)                   # (B, Na, d)

        # enm_chosen 残差支路：存在时 (B, Ne, 1) * (1, d) 广播为 (B, Ne, d) 叠加到 e_e；
        # 放在 het_attn 之前，让“已被队友选中”经由 Q/K/V 参与实体间交互；缺省走原计算图
        enm_chosen = agent_inputs.get('enm_chosen')
        if self.use_enm_chosen and enm_chosen is not None:
            e_e = e_e + enm_chosen * self.enm_chosen_embed

        # 异构自注意力：三类实体在统一序列上交互，输出 e_f'/e_e'/e_a'
        e_f, e_e, e_a = self.het_attn(e_f, e_e, e_a, enm_mask, ally_mask)

        # e_f' 作为两路交叉注意力的 query（squeeze seq 维），e_e'/e_a' 分别作为 key/value 源
        query_state = e_f.squeeze(1)  # (B, d)
        # 池化层只负责产生分数，调用方直接从原值切片
        enm_scores = self.enm_attn(query_state, e_e, enm_mask)
        # 队友信息需要本机query（QKV 交叉注意力加权聚合为单一嵌入，不做离散选取）
        e_ally = self.ally_attn(query_state, e_a, ally_mask)

        # 敌人选取分布和队友选取分布（temperature 仅测试时调节采样平滑度，默认1不改变分布）
        # 缩放后重新铺掩码兜底：掩码槽位统一用 -_MASK_VAL（有限值），温度缩放不会溢出为 -inf
        enm_scores = enm_scores / temperature
        if enm_mask is not None:
            enm_scores = enm_scores.masked_fill(~enm_mask, -_MASK_VAL)
        enm_dist = Categorical(logits=enm_scores)

        if enm_idx is None:
            enm_idx = enm_dist.sample()

        log_prob_enm = enm_dist.log_prob(enm_idx)

        # 两个选择分布的熵（mask 槽位 logits=-inf，p=0 对熵无贡献），供 evaluate 组装 H(enm)+H(ally)
        ent_enm = enm_dist.entropy()

        # 直接从原值 gather（不再从 key_proj 投影后的值 gather）
        e_enm = e_e.gather(1, enm_idx.reshape(-1, 1, 1).expand(-1, 1, self.embed_dim)).squeeze(1)

        # selected_info: concat((B, d), (B, d), (B, d)) -> (B, 3*d)
        # e_f' 直接输出给 pilot，e_e'/e_a' 经交叉注意力选中后切片输出给 pilot
        selected_info = torch.cat((query_state, e_enm, e_ally), dim=-1)
        
        # rule_inputs 处理：按 enm_idx 抽取对应敌机信息，组装 mini_rule_inputs
        # 输入 rule_inputs 维度结构（张量化后）：
        #   {'ammo': [B], 'enm_infos': {key: [B, n_enm]}, 'RWR_infos': {key: [B]}, 'weapon_infos': {key: [B]}}
        # 输出 mini_rule_inputs 中 enm_info 已从 [B, n_enm] 按 enm_idx 抽取为 [B]
        mini_rule_inputs = {}
        mini_rule_inputs['ammo'] = rule_inputs.get('ammo')
        mini_rule_inputs['RWR_infos'] = rule_inputs.get('RWR_infos')
        mini_rule_inputs['weapon_infos'] = rule_inputs.get('weapon_infos')
        enm_infos = rule_inputs.get('enm_infos', {})  # dict{key: [B, n_enm]}，每个 key 是所有敌机的某项属性
        enm_idx_col = enm_idx.unsqueeze(1)  # (B,) -> (B, 1) for gather along dim=1
        mini_rule_inputs['enm_info'] = {}
        for k, v in enm_infos.items():
            v_t = torch.as_tensor(v, device=enm_idx.device)
            mini_rule_inputs['enm_info'][k] = v_t.gather(1, enm_idx_col).squeeze(1).detach().cpu().numpy()  # (B,)
            # 输出[b, 0] = v_t[b, enm_idx_col[b, 0]] = v_t[b, enm_idx[b]]
        # 供模仿学习算“选目标”头的软化交叉熵时需要完整槽位 logits（默认不改变返回值个数）
        if return_enm_logits:
            return selected_info, enm_idx, mini_rule_inputs, log_prob_enm, ent_enm, enm_scores
        return selected_info, enm_idx, mini_rule_inputs, log_prob_enm, ent_enm


# 飞行员网络：接收 selector 选出的信息，输出 vert/hor/fire 三路逻辑值。
# 规则掩码以 -1e8 偏移量的形式
# 汇流到对应 logits 上，由 actorWrapper 负责后续的采样与 log_prob 计算。
class pilot(nn.Module):
    def __init__(self, input_dim, hidden_dims=(256, 256)):
        super().__init__()
        layers = []
        prev = input_dim
        for hidden in hidden_dims:
            layers.extend((nn.Linear(prev, hidden), nn.ReLU()))
            prev = hidden
        self.backbone = nn.Sequential(*layers)

        self.vert_head = nn.Linear(prev, VERT_DIM)
        self.hor_head = nn.Linear(prev, HOR_DIM)
        self.fire_head = nn.Linear(prev, 1)

    @staticmethod
    def _extract_flag(mini_rule_inputs, key, batch_size, device, default=False):
        if isinstance(mini_rule_inputs, list):
            vals = [bool((r or {}).get(key, default)) for r in mini_rule_inputs]
        elif isinstance(mini_rule_inputs, dict):
            vals = [bool((mini_rule_inputs or {}).get(key, default))] * batch_size
        else:
            vals = [bool(default)] * batch_size
        return torch.tensor(vals, dtype=torch.bool, device=device)

    def _warning(self, mini_rule_inputs, batch_size, device):
        # 向量化：按 sin_threat_delta_psi 符号批量生成 hor delta 掩码
        RWR = mini_rule_inputs.get('RWR_infos') or {}
        warning = np.asarray(RWR.get('warning', np.zeros(batch_size, dtype=bool))).reshape(-1).astype(bool)
        sin_dp = np.asarray(RWR.get('sin_threat_delta_psi', np.zeros(batch_size))).reshape(-1)
        delta = np.zeros((batch_size, HOR_DIM), dtype=np.float32)
        if warning.any():
            sign = np.sign(sin_dp)
            # hor顺序：前，右前，右，后，左，左前，巡逻
            for s, m in {1: [-1, -1, 0, 0, -1, -1, -1],
                         0: [-1, -1, 0, 0,  0, -1, -1],
                         -1: [-1, -1, -1, 0, 0, -1, -1]}.items():
                sel = (sign == s) & warning
                if sel.any():
                    delta[sel] = np.array(m, dtype=np.float32) * _MASK_VAL
        return (torch.as_tensor(warning, dtype=torch.bool, device=device),
                torch.as_tensor(delta, dtype=torch.float32, device=device))

    def _enm_in_range(self, mini_rule_inputs, batch_size, device):
        # 向量化：批量判断敌机是否在可攻击区，不可攻击时禁火
        enm = mini_rule_inputs.get('enm_info') or {}
        eo = np.asarray(enm.get('enm_observable', np.zeros(batch_size))).reshape(-1)
        cdp = np.asarray(enm.get('cos_enm_delta_psi', np.zeros(batch_size))).reshape(-1)
        el = np.asarray(enm.get('enm_locked', np.zeros(batch_size))).reshape(-1).astype(bool)
        edt = np.asarray(enm.get('enm_delta_theta', np.zeros(batch_size))).reshape(-1)
        ed = np.asarray(enm.get('enm_dist', np.zeros(batch_size))).reshape(-1)
        in_range = (eo > 0) & (cdp > np.cos(np.radians(40))) & el & (edt < np.radians(15)) & (ed < 100e3)
        out_range = (~in_range)
        delta_fire = ((~in_range).astype(np.float32) * (-_MASK_VAL)).reshape(-1, 1)
        return (torch.as_tensor(out_range, dtype=torch.bool, device=device),
                torch.as_tensor(delta_fire, dtype=torch.float32, device=device))

    def _just_fired(self, mini_rule_inputs, batch_size, device):
        # 向量化：missile_t_fly < 30 视为刚发射，禁火
        weapon = mini_rule_inputs.get('weapon_infos') or {}
        t_fly = np.asarray(weapon.get('missile_t_fly', np.full(batch_size, 1e9))).reshape(-1)
        just_fired = (t_fly < 30)
        delta_fire = (just_fired.astype(np.float32) * (-_MASK_VAL)).reshape(-1, 1)
        return (torch.as_tensor(just_fired, dtype=torch.bool, device=device),
                torch.as_tensor(delta_fire, dtype=torch.float32, device=device))
    
    def _has_ammo(self, mini_rule_inputs, batch_size, device):
        # 向量化：ammo <= 0 时无弹可用，禁火
        ammo_arr = mini_rule_inputs.get('ammo', None)
        if ammo_arr is None:
            no_ammo = np.zeros(batch_size, dtype=bool)
        else:
            no_ammo = (np.asarray(ammo_arr).reshape(-1) <= 0)
        delta_fire = (no_ammo.astype(np.float32) * (-_MASK_VAL)).reshape(-1, 1)
        return (torch.as_tensor(no_ammo, dtype=torch.bool, device=device),
                torch.as_tensor(delta_fire, dtype=torch.float32, device=device))

    def _banzai(self, mini_rule_inputs, batch_size, device):
        # 向量化：不可逃逸区 + 所选目标存在锁定关系（enm_locked 我锁它 / locked_by_enm 它锁我）
        # 告警不参与判断（以命换命）；释放只看开火后的时间，打出去才能走
        enm = mini_rule_inputs.get('enm_info') or {}
        # RWR = mini_rule_inputs.get('RWR_infos') or {}
        # warning = np.asarray(RWR.get('warning', np.zeros(batch_size))).reshape(-1).astype(bool)
        weapon = mini_rule_inputs.get('weapon_infos') or {}
        ed = np.asarray(enm.get('enm_dist', np.full(batch_size, np.inf))).reshape(-1)
        el = np.asarray(enm.get('enm_locked', np.zeros(batch_size))).reshape(-1).astype(bool)
        lb = np.asarray(enm.get('locked_by_enm', np.zeros(batch_size))).reshape(-1).astype(bool)
        
        # get_obs 已把 weapon_infos 截断为最近发射的一枚；刚开过火（冷却未到）时先不强制，交给策略做射后脱离
        t_fly = np.asarray(weapon.get('missile_t_fly', np.full(batch_size, 1e9))).reshape(-1)
        not_gonna_hit = (t_fly >= BANZAI_COOLDOWN_T)
        banzai = (ed < BANZAI_DIST) & (el | lb) & not_gonna_hit

        delta_hor = np.zeros((batch_size, HOR_DIM), dtype=np.float32)
        delta_vert = np.zeros((batch_size, VERT_DIM), dtype=np.float32)
        if banzai.any():
            delta_hor[banzai] = -_MASK_VAL
            delta_hor[banzai, BANZAI_HOR_IDX] = 0
            delta_vert[banzai] = -_MASK_VAL
            delta_vert[banzai, BANZAI_VERT_IDX] = 0
        return (torch.as_tensor(banzai, dtype=torch.bool, device=device),
                torch.as_tensor(delta_hor, dtype=torch.float32, device=device),
                torch.as_tensor(delta_vert, dtype=torch.float32, device=device))
        
    def forward(self, selected_info, mini_rule_inputs, mask_availability_setting=None):
        features = self.backbone(selected_info)

        # 主干输出三路原始 logits
        vert_logits = self.vert_head(features)           # (B, vert_num)
        pre_hor_logits = self.hor_head(features)         # (B, HOR_DIM)
        fire_logits = self.fire_head(features)           # (B, 1)

        B = selected_info.shape[0]
        device = selected_info.device

        # 规则掩码开关：'banzai'/'warning' 为 0 时跳过对应强制掩码，仅保留策略自身输出；
        # 三源禁火（不可攻击区/刚发射/无弹）始终生效，模仿学习侧只在未禁火样本上
        # 计算 fire 损失（见 compute_il_loss），因此不需要为禁火单独设开关
        if mask_availability_setting is None:
            mask_cfg = {'banzai': 1, 'warning': 1}
        else:
            mask_cfg = mask_availability_setting

        if mask_cfg.get('warning', 1):
            warning_flag, delta_hor_evade = self._warning(mini_rule_inputs, B, device)
        else:
            warning_flag = torch.zeros(B, dtype=torch.bool, device=device)
            delta_hor_evade = torch.zeros_like(pre_hor_logits)
        out_range_flag, delta_fire_out_range = self._enm_in_range(mini_rule_inputs, B, device)
        just_fired_flag, delta_fire_recent = self._just_fired(mini_rule_inputs, B, device)
        no_ammo_flag, delta_fire_noammo = self._has_ammo(mini_rule_inputs, B, device)
        if mask_cfg.get('banzai', 1):
            banzai_flag, delta_hor_banzai, delta_vert_banzai = self._banzai(mini_rule_inputs, B, device)
        else:
            banzai_flag = torch.zeros(B, dtype=torch.bool, device=device)

        # 第一处汇流：hor_logits = pre_hor_logits + delta_evade
        # delta_evade 由 _warning 按威胁方向动态生成；
        hor_logits = pre_hor_logits + delta_hor_evade

        # banzai 锁定优先级最高：整行替换，仅保留 追踪/直指目标
        if banzai_flag.any():
            hor_logits = torch.where(banzai_flag.unsqueeze(1), delta_hor_banzai, hor_logits)
            vert_logits = torch.where(banzai_flag.unsqueeze(1), delta_vert_banzai, vert_logits)

        # 第二处汇流：fire_logits += 多源禁火叠加
        fire_logits = fire_logits + delta_fire_out_range + delta_fire_recent + delta_fire_noammo  # (B, 1)

        # 第三处汇流：打包为 logits 字典，由 actorWrapper 采样并计算 log_prob
        return {
            'hor': hor_logits,
            'vert': vert_logits,
            'fire': fire_logits,
            'fire_mask': 1 - (out_range_flag | just_fired_flag | no_ammo_flag).long(),
        }


# 统筹 selector 与 pilot 的 ActorWrapper：
# 对外接口只有 (agent_inputs, mask_inputs, rule_inputs) → 完整动作与概率。
class ActorWrapper(nn.Module):
    def __init__(self, fixed_dim, enm_shape, ally_shape,
                 embed_dim=64, hidden_dims=(256, 256), device='cpu', RL_with_bern=1,
                 enm_chosen_override=None, mask_availability_setting=None):
        super().__init__()
        self.fixed_dim = fixed_dim
        # fire_included_in_rl=0 时 RL 的动作 log_prob 与策略熵都不含 fire 分支，
        # PPO 损失对 pilot.fire_head 无依赖（梯度自然切断），开火头只由有监督链路（evaluate_fire）更新
        self.fire_included_in_rl = bool(RL_with_bern)
        # 规则掩码开关做成 actor 自带属性：采样与 evaluate_actions 共用同一份，口径不会不一致
        # banzai/warning 为 0 跳过对应机动掩码，缺键按 1；三源禁火始终生效
        if mask_availability_setting is None:
            self.mask_availability_setting = {'banzai': 1, 'warning': 1}
        else:
            self.mask_availability_setting = dict(mask_availability_setting)
        self.enm_shape = enm_shape
        self.ally_shape = ally_shape
        self.enm_num = enm_shape[0]
        self.ally_num = ally_shape[0]
        # selector 输出：e_f'(d) + 选中 e_e'(d) + 选中 e_a'(d) = 3*d
        self.input_dim = 3 * embed_dim

        self.selector = selector(fixed_dim, enm_shape, ally_shape, embed_dim,
                                 enm_chosen_override=enm_chosen_override).to(device)
        self.pilot = pilot(self.input_dim, hidden_dims).to(device)

    @property
    def device(self):
        return next(self.parameters()).device

    def _to_tensor(self, value, dtype, shape):
        tensor = torch.as_tensor(value, dtype=dtype, device=self.device)
        if tensor.ndim == len(shape):
            tensor = tensor.unsqueeze(0)
        return tensor

    def pack_inputs(self, agent_inputs, mask_inputs):
        fixed = self._to_tensor(agent_inputs['fixed'], torch.float32, (self.fixed_dim,))
        enm = self._to_tensor(agent_inputs['enm'], torch.float32, self.enm_shape)
        ally = self._to_tensor(agent_inputs['ally'], torch.float32, self.ally_shape)
        # enm_chosen: (N,) -> (B, N, 1)，与 enm_chosen_embed 的 (1, d) 广播成 (B, N, d)；
        # 环境未提供时用全 0 兜底，此时残差支路输出恒为 0，与原计算图等价
        # 按实际 enm 序列长度构造，避免与 self.enm_num 不一致
        enm_chosen = np.asarray(
            agent_inputs.get('enm_chosen', np.zeros(enm.shape[1], dtype=np.float32)), dtype=np.float32
        ).reshape(-1)
        enm_chosen = torch.as_tensor(enm_chosen, dtype=torch.float32, device=self.device)
        enm_chosen = enm_chosen.reshape(1, -1, 1).expand(fixed.shape[0], -1, 1)

        enm_mask = np.asarray(mask_inputs.get('enm', []), dtype=bool).reshape(-1)
        if enm_mask.size == 0:
            enm_mask = np.ones(enm.shape[1], dtype=bool)
        enm_mask = torch.as_tensor(enm_mask, dtype=torch.bool, device=self.device)
        if enm_mask.ndim == 1:
            enm_mask = enm_mask.unsqueeze(0).expand(fixed.shape[0], -1)

        ally_mask = np.asarray(mask_inputs.get('ally', []), dtype=bool).reshape(-1)
        if ally_mask.size == 0:
            ally_mask = np.ones(ally.shape[1], dtype=bool)
        ally_mask = torch.as_tensor(ally_mask, dtype=torch.bool, device=self.device)
        if ally_mask.ndim == 1:
            ally_mask = ally_mask.unsqueeze(0).expand(fixed.shape[0], -1)

        return (
            {'fixed': fixed, 'enm': enm, 'ally': ally, 'enm_chosen': enm_chosen},
            {'enm': enm_mask, 'ally': ally_mask},
        )

    def get_action(self, agent_inputs, mask_inputs, rule_inputs, h=None, temperature=1.0, enm_idx=None):
        # temperature：玻尔兹曼采样温度，仅测试时使用；训练采样走默认值1，分布不变
        # enm_idx：外部集中指派的敌机槽位，仅部署/测试使用；为 None 时由 selector 自行采样（训练路径必须保持 None）
        # 规则掩码开关取自 self.mask_availability_setting，与 evaluate_actions 共用同一份
        packed_agent, packed_mask = self.pack_inputs(agent_inputs, mask_inputs)
        if enm_idx is not None:
            enm_idx = torch.as_tensor(enm_idx, dtype=torch.long, device=self.device).reshape(-1)
        selected_info, enm_idx, mini_rule_inputs, log_prob_enm, _ = self.selector(
            packed_agent, packed_mask, rule_inputs, enm_idx=enm_idx #, temperature=temperature,
        )
        pilot_logits = self.pilot(selected_info, mini_rule_inputs,
                                  mask_availability_setting=self.mask_availability_setting)

        vert_dist = Categorical(logits=pilot_logits['vert'] / temperature)
        hor_dist = Categorical(logits=pilot_logits['hor'] / temperature)
        fire_dist = Bernoulli(logits=pilot_logits['fire'].squeeze(-1))

        vert_idx = vert_dist.sample()
        hor_idx = hor_dist.sample()
        fire = fire_dist.sample().to(torch.long)

        # fire_included_in_RL=0 时采样端 log_prob_act 同步剔除 fire，与 evaluate_actions 口径保持一致
        log_prob_act = (
            vert_dist.log_prob(vert_idx)
            + hor_dist.log_prob(hor_idx)
            + (fire_dist.log_prob(fire.to(torch.float32)) if self.fire_included_in_rl else 0.0)
        )

        return {
            'enm_idx': enm_idx,
            'fire': fire,
            'hor_idx': hor_idx,
            'vert_idx': vert_idx,
            'fire_mask': pilot_logits['fire_mask'],
            'log_prob_enm': log_prob_enm,
            'log_prob_act': log_prob_act,
        }

    def evaluate_actions(self, agent_inputs, mask_inputs, rule_inputs, actions, h=None, max_std=None):
        # 训练接口：严格传入回放中的批量观测/掩码/规则输入与已采样动作，不做 sample，
        # 只重算"新策略"在这些动作上的 log_prob 与策略熵，供 PPO 新旧策略比使用。
        # 规则掩码开关取自 self.mask_availability_setting，与采样端 get_action 共用同一份，比率不会失真
        device = self.device

        # 回放数据自带 batch 维（fixed:[B,*], enm:[B,N,*]），直接转 tensor；
        # 不能走 pack_inputs：其中的 reshape(-1) 是单样本路径，会把 [B,N] 掩码摊平
        fixed = torch.as_tensor(agent_inputs['fixed'], dtype=torch.float32, device=device)
        enm = torch.as_tensor(agent_inputs['enm'], dtype=torch.float32, device=device)
        ally = torch.as_tensor(agent_inputs['ally'], dtype=torch.float32, device=device)
        enm_mask = torch.as_tensor(np.asarray(mask_inputs['enm']), dtype=torch.bool, device=device)
        ally_mask = torch.as_tensor(np.asarray(mask_inputs['ally']), dtype=torch.bool, device=device)
        packed_agent = {'fixed': fixed, 'enm': enm, 'ally': ally}
        packed_mask = {'enm': enm_mask, 'ally': ally_mask}

        # 回放同样要带上 enm_chosen（B, N），否则采样时有残差支路、更新时没有，新旧策略比率会失真
        enm_chosen = agent_inputs.get('enm_chosen') if isinstance(agent_inputs, dict) else None
        if enm_chosen is not None:
            if not torch.is_tensor(enm_chosen):
                enm_chosen = torch.as_tensor(np.asarray(enm_chosen), dtype=torch.float32, device=device)
            enm_chosen = enm_chosen.to(device=device, dtype=torch.float32)
            if enm_chosen.ndim == 1:
                enm_chosen = enm_chosen.unsqueeze(0)
            packed_agent['enm_chosen'] = enm_chosen.unsqueeze(-1)  # (B, N, 1)

        # 回放动作键：vert / hor / fire / enm_idx（与采集脚本 last_Actions 一致）
        enm_idx = torch.as_tensor(actions['enm_idx'], dtype=torch.long, device=device)
        vert_idx = torch.as_tensor(actions['vert'], dtype=torch.long, device=device)
        hor_idx = torch.as_tensor(actions['hor'], dtype=torch.long, device=device)
        fire = torch.as_tensor(actions['fire'], dtype=torch.long, device=device)

        # selector 传入回放中的 enm_idx：只算这两个已选样本的 log_prob 与选定 embedding，
        # ent_enm 是遍历全部槽位的 Categorical 熵 H(enm)
        selected_info, _, mini_rule_inputs, log_prob_enm, ent_enm = self.selector(
            packed_agent, packed_mask, rule_inputs, enm_idx=enm_idx,
        )

        # pilot 在"给定敌人与队友选取"下重放三路分布（条件策略 act|enm_idx, o）
        pilot_logits = self.pilot(selected_info, mini_rule_inputs,
                                  mask_availability_setting=self.mask_availability_setting)
        vert_dist = Categorical(logits=pilot_logits['vert'])
        hor_dist = Categorical(logits=pilot_logits['hor'])
        fire_dist = Bernoulli(logits=pilot_logits['fire'].squeeze(-1))

        log_prob_vert = vert_dist.log_prob(vert_idx)
        log_prob_hor = hor_dist.log_prob(hor_idx)
        # fire_included_in_RL=0 时 fire 不计入动作 log_prob：PPO 新旧比率与火动作解耦，fire_head 收不到 RL 梯度
        log_prob_fire = fire_dist.log_prob(fire.to(torch.float32)) if self.fire_included_in_rl else torch.zeros_like(log_prob_vert)
        log_prob_act = log_prob_vert + log_prob_hor + log_prob_fire

        # H(act|enm_idx, o)：三路动作条件熵之和；
        # fire_mask=0 的样本开火被规则禁死，Bernoulli 退化，不贡献火动作熵
        fire_mask = pilot_logits['fire_mask'].to(torch.float32)
        ent_vert = vert_dist.entropy()
        ent_hor = hor_dist.entropy()
        # fire_included_in_RL=0 时火动作熵不并入策略熵，entropy_details['fire'] 同步置 0
        ent_fire = fire_dist.entropy() * fire_mask if self.fire_included_in_rl else torch.zeros_like(ent_vert)
        ent_act = ent_vert + ent_hor + ent_fire

        # 统计未被禁火样本的开火概率极值（仅记录用，无梯度，mini_batch 级标量）
        with torch.no_grad():
            fire_prob = torch.sigmoid(pilot_logits['fire'].squeeze(-1))
            fire_allowed = fire_mask.bool()
            if fire_allowed.any():
                fire_prob_max = fire_prob[fire_allowed].max().item()
                fire_prob_min = fire_prob[fire_allowed].min().item()
            else:
                fire_prob_max = float('nan')
                fire_prob_min = float('nan')

        # 联合策略：H = H(enm) + H(act|enm_idx, o)
        entropy = ent_enm + ent_act
        # 联合 log_prob：PPO 新旧策略比的分子（分母用回放中存的旧 log_prob_*）
        log_prob = log_prob_enm + log_prob_act

        return {
            'log_prob': log_prob,
            'log_prob_enm': log_prob_enm,
            'log_prob_act': log_prob_act,
            'entropy': entropy,
            'entropy_details': {
                'enm': ent_enm,
                'vert': ent_vert,
                'hor': ent_hor,
                'fire': ent_fire,
                'act': ent_act,
            },
            'fire_prob_max': fire_prob_max,
            'fire_prob_min': fire_prob_min,
        }

    def _pack_batch(self, agent_inputs, mask_inputs):
        # 回放数据自带 batch 维，只做转 tensor，不做 pack_inputs 的 reshape(-1) 摊平
        device = self.device
        packed_agent = {
            'fixed': torch.as_tensor(agent_inputs['fixed'], dtype=torch.float32, device=device),
            'enm': torch.as_tensor(agent_inputs['enm'], dtype=torch.float32, device=device),
            'ally': torch.as_tensor(agent_inputs['ally'], dtype=torch.float32, device=device),
        }
        enm_chosen = agent_inputs.get('enm_chosen') if isinstance(agent_inputs, dict) else None
        if enm_chosen is not None:
            enm_chosen = torch.as_tensor(np.asarray(enm_chosen), dtype=torch.float32, device=device)
            if enm_chosen.ndim == 1:
                enm_chosen = enm_chosen.unsqueeze(0)
            packed_agent['enm_chosen'] = enm_chosen.unsqueeze(-1)  # (B, N, 1)
        packed_mask = {
            'enm': torch.as_tensor(np.asarray(mask_inputs['enm']), dtype=torch.bool, device=device),
            'ally': torch.as_tensor(np.asarray(mask_inputs['ally']), dtype=torch.bool, device=device),
        }
        return packed_agent, packed_mask

    @staticmethod
    def _smoothed_ce(logits, target, label_smoothing):
        """软化交叉熵（对应 PPOHybrid23_0.compute_il_loss 的 pre_training 分支）。

        被规则掩码压到 -1e8 的槽位不参与软化分布，否则平滑项乘上 -1e8 的 log_prob
        会把 loss 放大到无意义的量级；有效槽位只有 1 个时退化为纯 one-hot CE。
        """
        valid = logits > -1e7
        log_p = torch.log_softmax(logits, dim=-1)
        n_valid = valid.float().sum(dim=-1, keepdim=True)
        one_hot = torch.zeros_like(log_p).scatter_(1, target.reshape(-1, 1), 1.0)
        smooth = one_hot * (1.0 - label_smoothing) + \
            (1.0 - one_hot) * valid.float() * (label_smoothing / (n_valid - 1.0).clamp(min=1.0))
        return -(smooth * log_p.masked_fill(~valid, 0.0)).sum(dim=-1)

    def compute_il_loss(self, agent_inputs, mask_inputs, rule_inputs, demo_actions,
                        label_smoothing=0.3, heads=('vert', 'hor', 'enm_idx', 'fire')):
        """模仿学习逐样本 loss（带梯度），语义对齐 PPOHybrid23_0.compute_il_loss。

        heads 指定参与模仿的动作头：
          - 'enm_idx'：selector 的选目标分布（软化 CE，掩码槽位不计入软化）
          - 'vert'/'hor'：pilot 的机动分布（软化 CE）
          - 'fire'：开火头（BCE，target 按老代码锁在 sigmoid(±3) 之间）
        返回 (B,) 张量，权重与折扣由上层 MARWIL_update 施加。
        """
        device = self.device
        packed_agent, packed_mask = self._pack_batch(agent_inputs, mask_inputs)
        demo_enm = torch.as_tensor(np.asarray(demo_actions['enm_idx']), dtype=torch.long, device=device).reshape(-1)
        demo_vert = torch.as_tensor(np.asarray(demo_actions['vert']), dtype=torch.long, device=device).reshape(-1)
        demo_hor = torch.as_tensor(np.asarray(demo_actions['hor']), dtype=torch.long, device=device).reshape(-1)
        demo_fire = torch.as_tensor(np.asarray(demo_actions['fire']), dtype=torch.float32, device=device).reshape(-1)

        selected_info, _, mini_rule_inputs, _, _, enm_logits = self.selector(
            packed_agent, packed_mask, rule_inputs, enm_idx=demo_enm, return_enm_logits=True,
        )
        pilot_logits = self.pilot(selected_info, mini_rule_inputs,
                                  mask_availability_setting=self.mask_availability_setting)

        loss = torch.zeros(demo_vert.shape[0], device=device)
        if 'enm_idx' in heads:
            loss = loss + self._smoothed_ce(enm_logits, demo_enm, label_smoothing)
        if 'vert' in heads:
            loss = loss + self._smoothed_ce(pilot_logits['vert'], demo_vert, label_smoothing)
        if 'hor' in heads:
            loss = loss + self._smoothed_ce(pilot_logits['hor'], demo_hor, label_smoothing)
        if 'fire' in heads:
            # 开火头保持硬标签但锁在 sigmoid(±3)，与老代码一致
            target = demo_fire.clamp(min=float(torch.sigmoid(torch.tensor(-3.0))),
                                     max=float(torch.sigmoid(torch.tensor(3.0))))
            fire_loss = F.binary_cross_entropy_with_logits(
                pilot_logits['fire'].squeeze(-1), target, reduction='none')
            # 只在未被禁火的样本上模仿开火：禁火状态下开火决策由规则接管，无需模仿；
            # 而且禁火把 logits 压到 -1e8，配合上面锁 sigmoid(±3) 的软目标（负例为
            # 0.0474 而非 0），BCE 会变成 1e8*0.0474 量级，一条就毒化整个 batch。
            # "示范要开火却被禁火"的冲突样本也因此被自动跳过
            allowed = pilot_logits['fire_mask'].squeeze(-1) > 0.5
            loss = loss + fire_loss * allowed.float()
        return loss

    def compute_il_monitor(self, agent_inputs, mask_inputs, rule_inputs, demo_actions,
                           heads=('vert', 'hor', 'enm_idx', 'fire')):
        """[监控用] 全量数据上逐头的 NLL / 熵 / 准确率，全程 no_grad，不参与更新。"""
        device = self.device
        metrics = {}
        with torch.no_grad():
            packed_agent, packed_mask = self._pack_batch(agent_inputs, mask_inputs)
            demo_enm = torch.as_tensor(np.asarray(demo_actions['enm_idx']), dtype=torch.long, device=device).reshape(-1)
            demo_vert = torch.as_tensor(np.asarray(demo_actions['vert']), dtype=torch.long, device=device).reshape(-1)
            demo_hor = torch.as_tensor(np.asarray(demo_actions['hor']), dtype=torch.long, device=device).reshape(-1)
            demo_fire = torch.as_tensor(np.asarray(demo_actions['fire']), dtype=torch.float32, device=device).reshape(-1)

            selected_info, _, mini_rule_inputs, _, _, enm_logits = self.selector(
                packed_agent, packed_mask, rule_inputs, enm_idx=demo_enm, return_enm_logits=True,
            )
            pilot_logits = self.pilot(selected_info, mini_rule_inputs,
                                      mask_availability_setting=self.mask_availability_setting)

            for name, logits, target in (('enm_idx', enm_logits, demo_enm),
                                         ('vert', pilot_logits['vert'], demo_vert),
                                         ('hor', pilot_logits['hor'], demo_hor)):
                if name not in heads:
                    continue
                valid = logits > -1e7
                log_p = torch.log_softmax(logits, dim=-1).masked_fill(~valid, 0.0)
                nll = -log_p.gather(1, target.reshape(-1, 1)).squeeze(1)
                metrics[f'nll_{name}'] = nll.mean().item()
                metrics[f'entropy_{name}'] = Categorical(logits=logits).entropy().mean().item()
                metrics[f'accuracy_{name}'] = (logits.argmax(dim=-1) == target).float().mean().item()

            if 'fire' in heads:
                fire_logits = pilot_logits['fire'].squeeze(-1)
                # 与 compute_il_loss 同口径：只在未禁火样本上统计 NLL，
                # 示范开火却被禁火的冲突样本单独计数
                allowed = pilot_logits['fire_mask'].squeeze(-1) > 0.5
                conflict = (demo_fire > 0.5) & (~allowed)
                nll = F.binary_cross_entropy_with_logits(fire_logits, demo_fire, reduction='none')
                metrics['nll_fire'] = float((nll * allowed.float()).sum() / allowed.float().sum().clamp(min=1.0))
                metrics['fire_conflict_frac'] = conflict.float().mean().item()
                metrics['entropy_fire'] = Bernoulli(logits=fire_logits).entropy().mean().item()
                # 准确率同样只看未禁火样本（禁火样本策略被规则接管，不计入拟合优度）
                hit = ((torch.sigmoid(fire_logits) > 0.5).float() == demo_fire).float()
                metrics['accuracy_fire'] = float((hit * allowed.float()).sum() / allowed.float().sum().clamp(min=1.0))
        return metrics


    def evaluate_fire(self, agent_inputs, enm_idx, hit,
                      mask_inputs=None, rule_inputs=None, reduction='mean'):
        """有监督开火头：按历史观测 + 当时选中的敌机，重算开火概率并与命中标签取交叉熵。

        每条样本的原子输入是 (obs, enm_idx)，标签是 hit（命中=1 / 脱靶=0）。
        返回值是**带梯度**的二元交叉熵损失张量，梯度会经 fire_head 一路回传到
        selected_info，因此调用方可自行决定冻结哪些模块。

        mask_inputs / rule_inputs 缺省时的处理：
          - mask_inputs=None：认为所有敌机/队友槽位都有效（阵容占位槽位也会参与注意力）；
          - rule_inputs=None：跳过 pilot 的三条禁火规则。监督样本都取自"真实开火"时刻，
            此刻 不可攻击/刚发射/无弹 三条规则的 delta 恒为 0，故原始 logit 与部署时等价。
        """
        device = self.device
        fixed = torch.as_tensor(agent_inputs['fixed'], dtype=torch.float32, device=device)
        enm = torch.as_tensor(agent_inputs['enm'], dtype=torch.float32, device=device)
        ally = torch.as_tensor(agent_inputs['ally'], dtype=torch.float32, device=device)
        # 单样本输入自动补 batch 维，保持与 evaluate_actions 一致的批量语义
        if fixed.ndim == 1:
            fixed = fixed.unsqueeze(0)
        if enm.ndim == 2:
            enm = enm.unsqueeze(0)
        if ally.ndim == 2:
            ally = ally.unsqueeze(0)
        batch_size = fixed.shape[0]

        enm_idx = torch.as_tensor(np.asarray(enm_idx), dtype=torch.long, device=device).reshape(-1)
        hit = torch.as_tensor(np.asarray(hit), dtype=torch.float32, device=device).reshape(-1)
        if enm_idx.numel() != batch_size or hit.numel() != batch_size:
            raise ValueError('enm_idx/hit 长度必须等于观测 batch：%d/%d vs %d'
                             % (enm_idx.numel(), hit.numel(), batch_size))

        if mask_inputs is None:
            # 按实际观测中的敌机/队友数构造全 1 掩码，避免与 self.enm_num/ally_num 不一致
            enm_mask = torch.ones(batch_size, enm.shape[1], dtype=torch.bool, device=device)
            ally_mask = torch.ones(batch_size, ally.shape[1], dtype=torch.bool, device=device)
        else:
            enm_mask = torch.as_tensor(np.asarray(mask_inputs['enm']), dtype=torch.bool, device=device)
            ally_mask = torch.as_tensor(np.asarray(mask_inputs['ally']), dtype=torch.bool, device=device)
            if enm_mask.ndim == 1:
                enm_mask = enm_mask.unsqueeze(0).expand(batch_size, -1)
            if ally_mask.ndim == 1:
                ally_mask = ally_mask.unsqueeze(0).expand(batch_size, -1)

        rule_inputs = {} if rule_inputs is None else rule_inputs

        # 复用 evaluate_actions 路径：enm_idx 由外部给定、不重新采样，保证"当时选了谁"可回放
        selected_info, _, mini_rule_inputs, _, _ = self.selector(
            {'fixed': fixed, 'enm': enm, 'ally': ally},
            {'enm': enm_mask, 'ally': ally_mask},
            rule_inputs, enm_idx=enm_idx,
        )

        if rule_inputs:
            fire_logits = self.pilot(selected_info, mini_rule_inputs)['fire'][:, 0]
        else:
            # 只走 fire 分支，不构造 vert/hor 分布，省掉无用计算
            fire_logits = self.pilot.fire_head(self.pilot.backbone(selected_info))[:, 0]

        return F.binary_cross_entropy_with_logits(fire_logits, hit, reduction=reduction)
    
    def save(self, path='actor.pt'):
        torch.save({
            'selector': self.selector.state_dict(),
            'pilot': self.pilot.state_dict(),
        }, path)

    def load(self, path='actor.pt', device=None):
        target = device or self.device
        checkpoint = torch.load(path, map_location=target)
        self.selector.load_state_dict(checkpoint['selector'])
        self.pilot.load_state_dict(checkpoint['pilot'])
