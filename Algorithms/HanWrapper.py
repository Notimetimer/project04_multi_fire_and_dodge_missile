"""HanWrapper：按 Han et al. (2026) JPO 路线实现的异构 Transformer 策略-价值一体网络。

论文对照（Addressing Hybrid Action of BVR Engagement With Joint Policy Optimization, IEEE TAES 2026）：
- 式(9)：fixed(ego)/enm/ally 三类实体各自独立的嵌入矩阵；
- 式(11)-(13)：每层 9 个类型专属 Q/K/V 投影；
- 式(15)：阵亡/无效敌机在注意力 key 侧掩码；
- 式(16)：残差 + LayerNorm；实验部分为 2 层、E=32；
- 式(17)：ego 嵌入经 MLP 出 TIM 策略/Q 头（目标无关机动）；
- 式(18)：每个敌机嵌入经共享 MLP 出 TDM logits、开火 logit、TDM Q；
- 式(21)：TIM ∪ TDM 拼接为扁平 logits，带 mask 的单一 softmax（一次性采样，
  不做"先选敌机再选机动"的自回归分解）；
- 式(19)(20)(26)：开火 = 每敌机 sigmoid 命中概率，训练/测试均 Bernoulli 采样
  （不设开火阈值，与 PPO 测试口径一致）。
- 论文实验超参：2 层注意力 E=32；MLP 头 2 隐层×128；kI=kD=0.8；ξ=1.5；Ω̄1=0.8。

动作空间（[PureTDM·2026-12-16] 起改为纯 TDM，与 Algorithms/ActorWithHANATTNPureTDM.py 同构）：
- 每个敌机 N_ACT = VERT_DIM×HOR_DIM = 3×7 = 21 个元动作，动作分数与目标无关（参数共享）；
- 联合分数 score(j,k) = t_j + m_k，扁平索引 a = j*21 + vert*7 + hor，单一 masked softmax；
- 开火：逐敌机 logit + 手工禁火门控，开火目标恒为 j* = argmax_j πF,j，与机动目标解耦；
- 机动规则掩码与 PPO 的 PureTDM 逐位一致：warning 只压 hor（按 sin_threat_delta_psi
  符号取 {2,3}/{2,3,4}/{3,4}，广播到全部敌机块）；banzai 逐敌机块整块替换为 (vert=1,hor=0)，
  且优先于 warning。
- 下文的 TIM/TDM 旧动作空间仅作为历史与 *原始动作空间.py 对比脚本的 import 兼容保留，
  主路径不再使用。

旧动作空间（TIM/TDM，保留供对比脚本 import）：
- TIM（目标无关机动，全局共享组，11 个）：(vert,hor) ∈ {0,1,2}×{7,8,9} ∪ {(1,10),(1,11)}；
- TDM（目标相关机动，每个敌机一份，6 个）：vert 固定为平飞 1，hor ∈ 0~5；
- TIM/TDM 组合互不重叠，(vert,hor) ↔ idx 双向唯一；
- 扁平机动动作数 A = N_TIM + N_enm × N_TDM（2V2 时 11 + 2×6 = 23）；
- 开火门控与 ActorWithATTN/PPO 一致：可观测、40°锥、锁定、俯仰<15°、距离<100km、
  30s 冷却、弹药>0、敌机存活。

已声明偏差（declared_deviations）：
1) 论文式(19)(26) 的开火目标恒为 argmax_j πF,j 的 j*，与机动动作解耦；[PureTDM] 已与论文/
   ActorWithHANATTNPureTDM 完全一致（旧 TIM/TDM 版的 enm_idx 绑定语义作废）。
（开火门控不再是偏差：与 ActorWithATTN/PPO 完全一致的 8 条限制。）

接口约定与 Algorithms/ActorWithATTN.py 保持一致：
- get_action(agent_inputs, mask_inputs, rule_inputs, temperature=...) 返回
  {'enm_idx','vert_idx','hor_idx','fire',...} 张量字典，供 Combat worker 直接消费；
- rule_inputs 为 stack_field([take_some_of_rule_inputs(rule_input)]) 之后的 batched dict。
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli, Categorical
import torch.nn.functional as F

_MASK_VAL = 1e8  # 掩码填充值（-inf 量级），与 ActorWithATTN 口径一致

# [PureTDM·2026-12-16] 垂直/水平维度与 warning/banzai 阈值直接取自 ActorWithATTN，
# 保证与 PPO 的 PureTDM actor 逐位一致（单一事实来源，不复制数值）
from Algorithms.ActorWithATTN import (VERT_DIM, HOR_DIM,
                                      BANZAI_DIST, BANZAI_HOR_IDX,
                                      BANZAI_VERT_IDX, BANZAI_COOLDOWN_T)
N_ACT = VERT_DIM * HOR_DIM   # 每个敌机的元动作数 = 21

# warning 时按 sin_threat_delta_psi 符号生成的 hor 掩码表（与 ActorWithATTN._warning 逐位一致）
# hor 顺序：前，右前，右，后，左，左前，巡逻；0=允许，-1=禁止
_WARNING_HOR_TABLE = {
    1: [-1, -1, 0, 0, -1, -1, -1],
    0: [-1, -1, 0, 0, 0, -1, -1],
    -1: [-1, -1, -1, 0, 0, -1, -1],
}

# 对比环境 maneuver_for_1_enm 支持的水平动作索引范围：[0, 12)
HOR_DIM_FULL = 12

# ---- 旧动作空间常量（TIM/TDM）----
# 主路径（PureTDM）已不再使用；保留仅供 ActorWithHANATTN / AMAACWrapper 与
# *原始动作空间.py 对比脚本 import（原件不动、单一事实来源）

# TIM（目标无关机动）：全局共享组，共 11 个 (vert, hor)
TIM_ACTIONS = (
    (0, 7), (0, 8), (0, 9),
    (1, 7), (1, 8), (1, 9),
    (2, 7), (2, 8), (2, 9),
    (1, 10), (1, 11),
)
N_TIM = len(TIM_ACTIONS)

# TDM（目标相关机动）：action_v 固定为平飞 1，hor 0~5，每个敌机一份，共 6 个
TDM_ACTIONS = tuple((1, h) for h in range(6))
N_TDM = len(TDM_ACTIONS)

assert not (set(TIM_ACTIONS) & set(TDM_ACTIONS)), 'TIM/TDM 动作组合必须互斥'
assert len(set(TIM_ACTIONS)) == N_TIM and len(set(TDM_ACTIONS)) == N_TDM, '动作组合必须唯一'

# 兼容旧名（ActorWithHANATTN / AMAACWrapper 只读引用这两组常量，保持单一事实来源）
JPO_TIM_ACTIONS = TIM_ACTIONS
N_JPO_TIM = N_TIM
JPO_TDM_ACTIONS = TDM_ACTIONS
N_JPO_TDM = N_TDM


@dataclass(frozen=True)
class NetworkOutput:
    """与预留抽象接口对齐的输出束：统一动作顺序下的策略 logits / 双 Q / 有效动作掩码。"""
    policy_logits: Any   # (B, A) 扁平机动 logits（已掩码）
    q1: Any              # (B, A) 第 1 套 Q（仅 A_BFM；去开火维后不再是 2A）
    q2: Any              # (B, A) 第 2 套 Q（仅 A_BFM）
    valid_actions: Any   # (B, A) bool 机动掩码


# 异构自注意力层：fixed/enm/ally 三类实体各自持有独立的 Q/K/V 投影（每层 9 个矩阵，式 11-13），
# 拼接成统一序列做 scaled dot-product 自注意力，key 侧按 enm/ally 掩码（式 15），
# 输出按类型切回后做残差 + 类型专属 LayerNorm（式 16）。
class HetAttnLayer(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim
        self.scale = embed_dim ** -0.5
        self.w_q_f = nn.Linear(embed_dim, embed_dim)
        self.w_k_f = nn.Linear(embed_dim, embed_dim)
        self.w_v_f = nn.Linear(embed_dim, embed_dim)
        self.w_q_e = nn.Linear(embed_dim, embed_dim)
        self.w_k_e = nn.Linear(embed_dim, embed_dim)
        self.w_v_e = nn.Linear(embed_dim, embed_dim)
        self.w_q_a = nn.Linear(embed_dim, embed_dim)
        self.w_k_a = nn.Linear(embed_dim, embed_dim)
        self.w_v_a = nn.Linear(embed_dim, embed_dim)
        # 式(16)：LayerNorm(e + ζV)，按类型各一份
        self.ln_f = nn.LayerNorm(embed_dim)
        self.ln_e = nn.LayerNorm(embed_dim)
        self.ln_a = nn.LayerNorm(embed_dim)

    def forward(self, e_f, e_e, e_a, enm_mask=None, ally_mask=None):
        # e_f: (B,1,E), e_e: (B,Ne,E), e_a: (B,Na,E)；mask: (B,Ne)/(B,Na) bool
        Q = torch.cat((self.w_q_f(e_f), self.w_q_e(e_e), self.w_q_a(e_a)), dim=1)
        K = torch.cat((self.w_k_f(e_f), self.w_k_e(e_e), self.w_k_a(e_a)), dim=1)
        V = torch.cat((self.w_v_f(e_f), self.w_v_e(e_e), self.w_v_a(e_a)), dim=1)

        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # (B,s,s)
        B, s, _ = Q.shape
        N_e, N_a = e_e.shape[1], e_a.shape[1]
        if enm_mask is not None or ally_mask is not None:
            key_valid = torch.ones(B, Q.shape[1], dtype=torch.bool, device=Q.device)
            if enm_mask is not None:
                key_valid[:, 1:1 + N_e] = enm_mask
            if ally_mask is not None:
                key_valid[:, 1 + N_e:1 + N_e + N_a] = ally_mask
            scores = scores.masked_fill(~key_valid.unsqueeze(1), -_MASK_VAL)

        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, V)  # (B,s,E)

        # 残差 + LayerNorm（式 16）
        e_f_new = self.ln_f(e_f + out[:, 0:1, :])
        e_e_new = self.ln_e(e_e + out[:, 1:1 + N_e, :])
        e_a_new = self.ln_a(e_a + out[:, 1 + N_e:1 + N_e + N_a, :])
        return e_f_new, e_e_new, e_a_new


def _mlp(in_dim, hidden, out_dim):
    """论文实验配置：MLP 头含两个隐层、每层 hidden 节点（默认 128）。"""
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, out_dim))


def _mlp_backbone(in_dim, hidden):
    """[PureTDM] 特征提取主干（两层隐层、不含输出层），与 ActorWithHANATTNPureTDM 同构。"""
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU())


class EntityBackbone(nn.Module):
    """式(9)(11)-(16)：三类实体独立嵌入 + n_layers 层异构自注意力。"""

    def __init__(self, fixed_dim, enm_dim, ally_dim, embed_dim=32, n_layers=2):
        super().__init__()
        self.fixed_embed = nn.Linear(fixed_dim, embed_dim)
        self.enm_embed = nn.Linear(enm_dim, embed_dim)
        self.ally_embed = nn.Linear(ally_dim, embed_dim)
        self.attn_layers = nn.ModuleList([HetAttnLayer(embed_dim) for _ in range(n_layers)])

    def forward(self, fixed, enm, ally, enm_mask, ally_mask):
        e_f = self.fixed_embed(fixed.unsqueeze(1))  # (B,1,E)
        e_e = self.enm_embed(enm)                   # (B,Ne,E)
        e_a = self.ally_embed(ally)                 # (B,Na,E)
        for layer in self.attn_layers:
            e_f, e_e, e_a = layer(e_f, e_e, e_a, enm_mask, ally_mask)
        return e_f.squeeze(1), e_e  # (B,E), (B,Ne,E)


class HanWrapper(nn.Module):
    """异构 Transformer 骨干 + 扁平混合动作头 + 双 Q + 独立开火头。

    已声明偏差（declared_deviations）：
    1) 策略与价值各自持有独立骨干、参数完全不共享（标准 SAC 口径）；论文式(35)
       为共享骨干一次反传。
    2) 双 Q 覆盖"机动 × 开火"联合动作（2A 个），开火进入 soft value 与策略损失，
       使 RL 梯度能更新开火头；论文式(19)(28) 把开火排除在 RL 梯度之外。
    3) 开火 BCE 监督只更新独立 fire_head（backbone 侧 detach），与 PPO 的
       supervised_fire_update 同口径；论文式(28) 未指定冻结范围。
    4) [A方案·2026-11-18] 开火头不再由 RL 更新：actor 步把 pi_joint 中的开火概率
       detach，fire_head 仅由 BCE 更新（等价 MAPPO 的 RL_with_bern=0）；上面第 2 条
       描述的是旧口径，保留作历史对照。
    5) [去开火维·2026-12-09] 第 2 条的 2A 联合 Q 已撤销：双 Q 只覆盖 A_BFM（论文式 23），
       与论文的行为一致；因此与原实现的偏差只剩"开火由 BCE + 硬门控决定"这一项。
    6) [PureTDM·2026-12-16] 动作空间改为纯 TDM（与 ActorWithHANATTNPureTDM 同构）：删除
       TIM 头与 TIM/TDM 分组，改为 21 个目标无关元动作 + 逐敌机目标分数（可加分解
       score(j,k)=t_j+m_k，扁平索引 a=j*21+vert*7+hor）；warning/banzai 机动掩码同步实现；
       开火目标恒为 j*、与机动目标解耦。旧 TIM/TDM checkpoint 与新网络不兼容。
    其余结构（式 9-18）与论文一致。
    """
    def __init__(self, fixed_dim, enm_shape, ally_shape,
                 embed_dim=64, n_layers=2, head_hidden=128, device='cpu', **_unused):
        super().__init__()
        self.fixed_dim = fixed_dim
        self.enm_shape = tuple(enm_shape)
        self.ally_shape = tuple(ally_shape)
        self.enm_num = self.enm_shape[0]
        self.ally_num = self.ally_shape[0]
        self.embed_dim = embed_dim
        # [PureTDM·2026-12-16] 联合机动动作数 A = N_enm × N_ACT（每个敌机 21 个元动作）
        self.n_maneuver = self.enm_num * N_ACT

        # 式(9)-(16) 策略骨干：采样、部署、开火监督都只走这一条
        self.actor_backbone = EntityBackbone(fixed_dim, self.enm_shape[1], self.ally_shape[1],
                                             embed_dim, n_layers)
        # critic 独立骨干：与策略骨干不共享参数，避免策略梯度移动 critic 的输入表征
        self.critic_backbone = EntityBackbone(fixed_dim, self.enm_shape[1], self.ally_shape[1],
                                              embed_dim, n_layers)

        # [PureTDM] 策略头：ego → 21 个目标无关元动作分数 m_k；逐敌机 → 目标分数 t_j；
        # 联合 logits = t_j + m_k（可加分解）；开火头读逐敌机主干，与 PPO 的 fire_head 同口径。
        # 旧式(17)(18) 的 TIM/TDM 双头已移除（历史见类 docstring 与文件头）。
        self.self_backbone = _mlp_backbone(embed_dim, head_hidden)
        self.act_head = nn.Linear(head_hidden, N_ACT)
        self.opp_backbone = _mlp_backbone(embed_dim, head_hidden)
        self.target_head = nn.Linear(head_hidden, 1)
        self.fire_head = nn.Linear(head_hidden, 1)
        # [结构同步·2026-12-18] embed_dim 32→64，与 MAPPO 的 ActorWithHANATTNPureTDM
        # （embed_dim=64/attn_layers=2/mlp_hidden=128）完全一致；此前仅此一项不同。
        # 开火头零初始化：初始 logit 恒为 0 → p_fire = 0.5，对齐 MAPPO 的初始 0.5±0.015。
        # 若用默认随机初始化，w·f（f 为 128 维全正 ReLU 特征）会带来约 -1.5 的系统偏移，
        # 导致"一出生 p≈0.17"，让 min/max 曲线与 MAPPO 不可比。
        nn.init.zeros_(self.fire_head.weight)
        nn.init.zeros_(self.fire_head.bias)

        # 双 Q 只覆盖机动联合动作（开火不进 Q，论文式(23)）：ego 特征广播到每个敌机后
        # 与其 token 拼接（2·embed_dim），逐 (j,k) 打分，输出 (B, Ne*N_ACT)
        self.q1_head = _mlp(2 * embed_dim, head_hidden, N_ACT)
        self.q2_head = _mlp(2 * embed_dim, head_hidden, N_ACT)
        self.n_joint = self.n_maneuver  # 联合动作数（式 23：仅 A_BFM，不含开火位）

        self.to(device)

    @property
    def device(self):
        return next(self.parameters()).device

    # ------------------------------------------------------------------ 输入整理
    def _pack(self, agent_inputs, mask_inputs):
        """接受单样本（无 batch 维）或批量输入，统一成 (B, ...) 张量。"""
        device = self.device
        fixed = torch.as_tensor(np.asarray(agent_inputs['fixed']), dtype=torch.float32, device=device)
        enm = torch.as_tensor(np.asarray(agent_inputs['enm']), dtype=torch.float32, device=device)
        ally = torch.as_tensor(np.asarray(agent_inputs['ally']), dtype=torch.float32, device=device)
        if fixed.ndim == 1:
            fixed = fixed.unsqueeze(0)
        if enm.ndim == 2:
            enm = enm.unsqueeze(0)
        if ally.ndim == 2:
            ally = ally.unsqueeze(0)
        B = fixed.shape[0]

        def _mask(key, n):
            m = None if mask_inputs is None else mask_inputs.get(key)
            if m is None or np.asarray(m).size == 0:
                return torch.ones(B, n, dtype=torch.bool, device=device)
            m = torch.as_tensor(np.asarray(m), dtype=torch.bool, device=device)
            if m.ndim == 1:
                m = m.unsqueeze(0).expand(B, -1)
            return m.reshape(B, -1)   # 宽度随实际实体数变化（任意规模共用同一套参数）

        # 实体数取本批输入张量的实际宽度，而不是构造时 env_obs_dims.json 的快照值
        enm_mask = _mask('enm', enm.shape[1])
        ally_mask = _mask('ally', ally.shape[1])
        return fixed, enm, ally, enm_mask, ally_mask

    # ------------------------------------------------------------------ 参数分组（actor/critic 独立优化）
    def actor_parameters(self):
        """策略侧参数：策略骨干 + 元动作头 + 目标分数头（开火头由独立 BCE 优化器更新）。"""
        # [A方案] fire_head 已从 RL 侧移除：上方旧口径已停用，开火头只由 BCE 优化器更新。
        # [PureTDM] TIM/TDM 双头已换成 self_backbone/act_head/target_head。
        return list(self.actor_backbone.parameters()) + list(self.self_backbone.parameters()) \
            + list(self.act_head.parameters()) + list(self.opp_backbone.parameters()) \
            + list(self.target_head.parameters())

    def fire_parameters(self):
        """开火监督专用参数：只有独立 fire_head（BCE 不回流骨干，与 PPO 口径一致）。"""
        return list(self.fire_head.parameters())

    def critic_parameters(self):
        """价值侧参数：critic 骨干 + 逐动作双 Q 头。"""
        return list(self.critic_backbone.parameters()) \
            + list(self.q1_head.parameters()) + list(self.q2_head.parameters())

    # ------------------------------------------------------------------ 手工禁火门控
    def _fire_gate(self, rule_inputs, enm_mask, B, device):
        """返回 (B,N) bool：True=允许开火。规则一条不少：
        可观测、40°锥、已锁定、仰角<15°、距离<100km、30s 冷却、弹药>0、敌机存活。"""
        if not rule_inputs:
            return torch.ones(B, enm_mask.shape[1], dtype=torch.bool, device=device) & enm_mask

        ne = enm_mask.shape[1]   # 当前批的敌机数（任意规模自适应）
        def _arr(x, default):
            return np.asarray(x if x is not None else default)

        enm_infos = rule_inputs.get('enm_infos', {}) or {}
        weapon = rule_inputs.get('weapon_infos', {}) or {}
        eo = _arr(enm_infos.get('enm_observable'), np.zeros((B, ne))).reshape(B, ne)
        cdp = _arr(enm_infos.get('cos_enm_delta_psi'), np.full((B, ne), -1.0)).reshape(B, ne)
        el = _arr(enm_infos.get('enm_locked'), np.zeros((B, ne))).reshape(B, ne)
        edt = _arr(enm_infos.get('enm_delta_theta'), np.full((B, ne), np.pi)).reshape(B, ne)
        ed = _arr(enm_infos.get('enm_dist'), np.full((B, ne), 1e9)).reshape(B, ne)
        t_fly = _arr(weapon.get('missile_t_fly'), np.full(B, 1e9)).reshape(B)
        ammo = _arr(rule_inputs.get('ammo'), np.zeros(B)).reshape(B)

        in_range = (eo > 0) & (cdp > np.cos(np.radians(40))) & (el > 0) \
            & (edt < np.radians(15)) & (ed < 100e3)                       # (B,N)
        global_ok = (t_fly >= 30) & (ammo > 0)                            # (B,)
        gate = in_range & global_ok[:, None]
        gate = torch.as_tensor(gate, dtype=torch.bool, device=device) & enm_mask
        return gate

    # ------------------------------------------------------------------ 机动规则掩码（PureTDM）
    def _warning_delta(self, rule_inputs, B, device):
        """RWR 告警下的水平动作掩码 (B, HOR_DIM)：禁止位为 -1e8，允许位为 0。

        与 ActorWithATTN._warning / ActorWithHANATTNPureTDM 逐位一致：只压 hor、不压 vert，
        按 sin_threat_delta_psi 符号查表，无告警的样本整行为 0。
        """
        RWR = (rule_inputs or {}).get('RWR_infos', {}) or {}
        warning = np.asarray(RWR.get('warning', np.zeros(B))).reshape(-1).astype(bool)
        sin_dp = np.asarray(RWR.get('sin_threat_delta_psi', np.zeros(B))).reshape(-1)
        delta = np.zeros((B, HOR_DIM), dtype=np.float32)
        if warning.any():
            sign = np.sign(sin_dp)
            for s, table in _WARNING_HOR_TABLE.items():
                sel = (sign == s) & warning
                if np.any(sel):
                    delta[sel] = np.array(table, dtype=np.float32) * _MASK_VAL
        return torch.as_tensor(delta, dtype=torch.float32, device=device)

    def _banzai_hit(self, rule_inputs, enm_mask, B, ne, device):
        """逐敌机 banzai 判定 (B, Ne)：dist<18km 且 (我锁它 | 它锁我) 且最近发射≥50s。

        与 ActorWithATTN._banzai 同阈值；联合动作空间里"目标"尚未采样，故按敌机逐架判定，
        阵亡/无效敌机不参与。
        """
        if not rule_inputs:
            return torch.zeros(B, ne, dtype=torch.bool, device=device)
        enm_infos = rule_inputs.get('enm_infos', {}) or {}
        weapon = rule_inputs.get('weapon_infos', {}) or {}
        ed = np.asarray(enm_infos.get('enm_dist', np.full((B, ne), np.inf))).reshape(B, ne)
        el = np.asarray(enm_infos.get('enm_locked', np.zeros((B, ne)))).reshape(B, ne).astype(bool)
        lb = np.asarray(enm_infos.get('locked_by_enm', np.zeros((B, ne)))).reshape(B, ne).astype(bool)
        t_fly = np.asarray(weapon.get('missile_t_fly', np.full(B, 1e9))).reshape(-1)
        not_gonna_hit = (t_fly >= BANZAI_COOLDOWN_T)                       # (B,)
        banzai = (ed < BANZAI_DIST) & (el | lb) & not_gonna_hit[:, None]
        return torch.as_tensor(banzai, dtype=torch.bool, device=device) & enm_mask

    # ------------------------------------------------------------------ 核心前向（可微，SAC 训练与采样共用）
    def _policy_heads(self, e_f, e_e, enm_mask, rule_inputs, B, detach_fire=False):
        """[PureTDM] ego → 21 个元动作分数；敌机 → 目标分数与开火 logit。

        扁平顺序：a = j*N_ACT + k（k = vert*HOR_DIM + hor），敌机 j 的 N_ACT 个槽位随该敌机
        有效掩码一并屏蔽（式 21 的 mask）。机动掩码与 PPO 的 PureTDM 逐位一致：
        warning 只压 hor（广播到全部敌机块），banzai 逐敌机块整块替换为 (vert=1,hor=0)。
        开火门控作为硬 mask 叠到逐敌机 logit 上；开火目标恒为 j*=argmax πF,j，与机动解耦。
        detach_fire=True 时开火概率只提供数值、不向 fire_head 回传梯度（A 方案）。
        """
        device = self.device
        ne = enm_mask.shape[1]   # 当前批的敌机数（任意规模自适应）
        # [PureTDM] ego → 21 个目标无关元动作分数；敌机 → 目标分数与开火 logit
        act_logits = self.act_head(self.self_backbone(e_f))         # (B, N_ACT)
        opp_feat = self.opp_backbone(e_e)                           # (B, Ne, head_hidden)
        target_logits = self.target_head(opp_feat).squeeze(-1)      # (B, Ne)
        fire_logits_raw = self.fire_head(opp_feat).squeeze(-1)      # (B, Ne)

        # 可加分解 score(j,k) = t_j + m_k；随后叠 warning（广播）与 banzai（逐敌机块替换）
        base_joint = target_logits.unsqueeze(-1) + act_logits.unsqueeze(1)   # (B, Ne, N_ACT)
        delta_hor = self._warning_delta(rule_inputs, B, device)              # (B, HOR_DIM)
        logits_warned = (base_joint.reshape(B, ne, VERT_DIM, HOR_DIM)
                         + delta_hor.view(B, 1, 1, HOR_DIM)).reshape(B, ne, N_ACT)
        banzai = self._banzai_hit(rule_inputs, enm_mask, B, ne, device)      # (B, Ne)
        if banzai.any():
            # 整行替换（与主方法一致）：只留 (vert=1,hor=0)，且取未叠 warning 的原始分数，
            # 避免 warning 把 hor=0 压成 -1e8 后整块全被掩码
            slot = BANZAI_VERT_IDX * HOR_DIM + BANZAI_HOR_IDX
            logits_banzai = torch.full_like(base_joint, -_MASK_VAL)
            logits_banzai[..., slot] = base_joint[..., slot]
            joint_logits = torch.where(banzai.unsqueeze(-1), logits_banzai, logits_warned)
        else:
            joint_logits = logits_warned

        # 仅目标掩码：敌机 j 的 N_ACT 个槽位随敌机存活/有效掩码整块开关
        maneuver_mask = enm_mask.unsqueeze(-1).expand(
            B, ne, N_ACT).reshape(B, -1)                             # (B, Ne*N_ACT)

        logits_flat = joint_logits.reshape(B, -1)                  # (B, Ne*N_ACT)
        logits_flat_masked = logits_flat.masked_fill(~maneuver_mask, -_MASK_VAL)
        log_pi = logits_flat_masked - torch.logsumexp(logits_flat_masked, dim=-1, keepdim=True)
        pi_man = torch.softmax(logits_flat_masked, dim=-1)   # 局部名避开 math.pi 的潜在遮蔽

        # 开火：手工门控作为硬 mask 叠加到 logit 上（sigmoid 后≈0）
        fire_gate = self._fire_gate(rule_inputs, enm_mask, B, device)
        fire_logits = fire_logits_raw.masked_fill(~fire_gate, -_MASK_VAL)
        p_fire = torch.sigmoid(fire_logits).masked_fill(~enm_mask, 0.0)   # (B, Ne)
        if detach_fire:
            p_fire = p_fire.detach()   # [A方案] 火控不进 RL：pi_joint 只取开火概率的数值

        # 开火目标：恒为 j*=argmax πF,j，与机动目标解耦（PureTDM）
        j_star = p_fire.argmax(dim=-1)                                   # (B,)
        p_star = p_fire.gather(1, j_star.unsqueeze(1)).squeeze(1)        # (B,)

        # [去开火维·2026-12-09] 联合分布 π(a,f) 与 a·2+f 索引一并撤销：按论文式(29)，
        # 策略/价值只在 A_BFM 上求和，开火由式(28) 的 BCE 独立给出，不参与 Q 加权。
        pi_joint = pi_man                                                 # (B, A)

        out = {
            'logits_flat_masked': logits_flat_masked,  # (B, A)
            'log_pi': log_pi, 'pi_man': pi_man,            # (B, A)
            'pi_joint': pi_joint,                      # (B, A) 机动分布（Q/熵用，开火不进 Q）
            'maneuver_mask': maneuver_mask,            # (B, A)
            'fire_logits': fire_logits,                # (B, Ne) 已掩码
            'fire_logits_raw': fire_logits_raw,        # (B, Ne) 未掩码（供 BCE）
            'fire_prob': p_fire,                       # (B, Ne) 已掩码+死亡置零
            'fire_gate': fire_gate,
            'enm_mask': enm_mask,
        }
        return out

    def _forward_policy(self, agent_inputs, mask_inputs, rule_inputs):
        """策略部分前向：扁平机动 logits、掩码与开火门控；不算 Q 与分组熵。"""
        fixed, enm, ally, enm_mask, ally_mask = self._pack(agent_inputs, mask_inputs)
        e_f, e_e = self.actor_backbone(fixed, enm, ally, enm_mask, ally_mask)
        out = self._policy_heads(e_f, e_e, enm_mask, rule_inputs, fixed.shape[0])
        return out, e_f, e_e

    def forward_actor(self, agent_inputs, mask_inputs, rule_inputs):
        """部署/采样专用：只算策略分布与开火门控，不计算 Q 与分组熵。"""
        out, _, _ = self._forward_policy(agent_inputs, mask_inputs, rule_inputs)
        return out

    def forward_sac(self, agent_inputs, mask_inputs, rule_inputs, detach_fire=False,
                    critic_inputs=None, critic_mask_inputs=None):
        """返回联合机动分布、双 Q、分组熵等全部训练所需量（带梯度）。
        detach_fire=True 时 pi_joint 中的开火概率按常数处理（A 方案：fire_head 只由 BCE 更新）。

        [修复2·2026-12-17] 非对称 actor-critic：critic_inputs 非空时，双 Q 改用该组观测
        （采样端传入 reward_fn=1 的全状态），actor 侧仍用 POMDP 观测。默认 None 退化为同源观测。

        [PureTDM·2026-12-16] 扁平机动顺序：a = j*N_ACT + k，敌机块连续排列；
        双 Q 宽度 = Ñ·N_ACT（论文式(23)，开火不进 Q）。
        分组：pr_g[j] 为敌机 j 的目标质量（pr_g[:,0] 恒为第 0 架，保留旧返回形状 (B,Ne)）；
        条件熵按块计算，H_I 为块内条件熵均值（等价于元动作熵），H_D 为**目标熵**。
        """
        fixed, enm, ally, enm_mask, ally_mask = self._pack(agent_inputs, mask_inputs)
        B = fixed.shape[0]
        e_f, e_e = self.actor_backbone(fixed, enm, ally, enm_mask, ally_mask)
        out = self._policy_heads(e_f, e_e, enm_mask, rule_inputs, B, detach_fire=detach_fire)
        pi_man, log_pi = out['pi_man'], out['log_pi']
        enm_mask = out['enm_mask']
        eps = 1e-8

        # critic 走独立骨干（参数不共享）：Q 只依赖 critic 自己的表征。
        # [修复2] 传入 critic_inputs 时使用全状态（privileged）观测；实体数仍与 actor 侧一致。
        c_inputs = agent_inputs if critic_inputs is None else critic_inputs
        c_masks = mask_inputs if critic_mask_inputs is None else critic_mask_inputs
        c_fixed, c_enm, c_ally, c_enm_mask, c_ally_mask = self._pack(c_inputs, c_masks)
        e_f_c, e_e_c = self.critic_backbone(c_fixed, c_enm, c_ally, c_enm_mask, c_ally_mask)
        ne = enm_mask.shape[1]   # 当前批的敌机数（任意规模自适应）
        # 逐 (j,k) 打分：ego 特征广播到每个敌机后与其 token 拼接
        ego_b = e_f_c.unsqueeze(1).expand(B, ne, -1)
        h_c = torch.cat((ego_b, e_e_c), dim=-1)                             # (B,Ne,2H)
        q1 = self.q1_head(h_c).reshape(B, -1)                               # (B, Ne*N_ACT)
        q2 = self.q2_head(h_c).reshape(B, -1)

        # 联合分布按敌机块拆分：pr_g[j] = 目标质量，块内条件熵 = 元动作熵（banzai 时逐块退化）
        pi_blk = pi_man.reshape(B, ne, N_ACT)
        log_pi_blk = log_pi.reshape(B, ne, N_ACT)
        pr_g = pi_blk.sum(-1)                                              # (B, Ne)
        pr_g_safe = pr_g.clamp(min=eps)
        log_cond = log_pi_blk - torch.log(pr_g_safe).unsqueeze(-1)         # (B,Ne,N_ACT)

        # 联合熵 H_J（全部 Ñ·N_ACT 个槽位，不含开火位）
        H_J = -(pi_man * log_pi).sum(-1)                                              # (B,)
        # H^I：块内条件熵（元动作熵）；对存活敌机取均值，退化为"目标无关动作熵"
        cond_H = -(pi_blk * log_cond).sum(-1) / pr_g_safe                  # (B,Ne)
        enm_mask_f = enm_mask.to(torch.float32)
        n_surv = enm_mask_f.sum(-1).clamp(min=1.0)
        H_I = (cond_H * enm_mask_f).sum(-1) / n_surv                       # (B,)
        # H^D_j：逐敌机块内条件熵（保留旧返回形状，供日志/兼容）
        H_Dj = cond_H                                                       # (B,Ne)
        # H^D：[PureTDM] 语义改为"目标熵"（在存活敌机上的目标分布熵）
        p_tgt = pr_g.clamp_min(eps)
        H_D = -(p_tgt * torch.log(p_tgt)).sum(-1)                           # (B,)

        out.update({
            'q1': q1, 'q2': q2,                        # (B, Ne*N_ACT)
            'log_cond': log_cond,                      # (B, Ne, N_ACT) 块内条件 log prob
            'pr_g': pr_g,                              # (B, Ne) 目标质量
            'H_J': H_J, 'H_I': H_I, 'H_D': H_D, 'H_Dj': H_Dj,
        })
        return out

    def forward(self, context: Any) -> NetworkOutput:
        """与预留抽象接口对齐：context = (agent_inputs, mask_inputs, rule_inputs)。"""
        agent_inputs, mask_inputs, rule_inputs = context
        out = self.forward_sac(agent_inputs, mask_inputs, rule_inputs)
        # 抽象接口的 valid_actions 与双 Q 同宽（联合动作：每个机动槽位 × 2 个开火位）
        # [去开火维·2026-12-09] 双 Q 宽度恢复为 A，掩码不再按开火位 interleave
        joint_mask = out['maneuver_mask']
        return NetworkOutput(out['logits_flat_masked'], out['q1'], out['q2'], joint_mask)

    # ------------------------------------------------------------------ 动作解码
    def get_action(self, agent_inputs, mask_inputs, rule_inputs, h=None,
                   temperature=1.0, deterministic=None):
        """[PureTDM] 一次联合采样：在 Ñ·N_ACT 上单一 softmax 采 (目标, 元动作)；
        开火一律 Bernoulli 概率采样（不设阈值）。

        解码：enm_idx = flat_idx // N_ACT；k = flat_idx % N_ACT；vert = k // HOR_DIM；
        hor = k % HOR_DIM；开火目标恒为 j*，与机动目标解耦。
        deterministic=None 默认 False：测试通路统一用 temperature=0.3 的 Categorical 采样，
        不再把 temperature<1 推断成 argmax；开火在训练/测试都用 Bernoulli 采样（与 PPO 测试一致）。
        deterministic=True 仅保留给需要严格 argmax 的调试用途。
        """
        if deterministic is None:
            deterministic = False
        with torch.no_grad():
            out = self.forward_actor(agent_inputs, mask_inputs, rule_inputs)
            logits = out['logits_flat_masked']

            if deterministic:
                flat_idx = logits.argmax(dim=-1)  # 扁平分布 argmax
            else:
                flat_idx = Categorical(logits=logits / max(temperature, 1e-3)).sample()

            # 解码扁平索引 → (目标, vert, hor)：a = j*N_ACT + vert*HOR_DIM + hor
            enm_idx = torch.div(flat_idx, N_ACT, rounding_mode='floor')
            k = flat_idx % N_ACT
            vert_idx = torch.div(k, HOR_DIM, rounding_mode='floor')
            hor_idx = k % HOR_DIM

            # 开火：逐敌机概率取 j*=argmax πF,j，与机动目标解耦
            p_all = out['fire_prob'].masked_fill(~out['enm_mask'], 0.0)
            j_star = p_all.argmax(dim=-1)
            p_primary = p_all.gather(1, j_star.unsqueeze(1)).squeeze(1)

            # 开火一律按 Bernoulli 采样：开火头由 BCE 监督、概率校准到真实命中率，
            # 用固定阈值（如 0.8）会让部署时几乎不开火（导致测试恒 0 胜、0 击杀）。
            fire = Bernoulli(probs=p_primary.clamp(0.0, 1.0)).sample().to(torch.long)

        return {
            'enm_idx': enm_idx,
            'vert_idx': vert_idx,
            'hor_idx': hor_idx,
            'fire': fire,
            'fire_target': j_star,
            'flat_idx': flat_idx,
            'fire_prob_primary': float(p_primary.mean().item()) if p_primary.numel() else float('nan'),
        }

    # ------------------------------------------------------------------ 开火监督（式 28，梯度只到独立 fire_head）
    def evaluate_fire(self, agent_inputs, fire_target_idx, hit,
                      mask_inputs=None, reduction='mean'):
        """Lf：历史开火时刻观测 → 当前网络对该敌机的开火 logit → BCE-with-logits。

        监督样本都取自真实开火时刻（门控当时已通过），故用未掩码 raw logit；
        mask_inputs 缺省视为全部槽位有效（记录中不含 mask）。
        梯度切断：backbone 输出 detach，只有独立 fire_head 收 BCE 梯度
        （与 PPO 的 supervised_fire_update 冻结其余参数同口径）；
        开火头本身仍由 SAC 的联合 Q 策略梯度正常更新。
        [A方案] 上面最后一句已停用：actor 步已 detach 开火概率，fire_head 只由本函数（BCE）更新。
        """
        fixed, enm, ally, enm_mask, ally_mask = self._pack(agent_inputs, mask_inputs)
        e_f, e_e = self.actor_backbone(fixed, enm, ally, enm_mask, ally_mask)
        # 共享主干按冻结口径处理（no_grad）：BCE 只更新 fire_head，与 HANATTN 的
        # supervised_fire_update（冻结其余参数、只放行 fire_head）数值等价。
        with torch.no_grad():
            opp_feat = self.opp_backbone(e_e.detach())
        fire_logits = self.fire_head(opp_feat).squeeze(-1)      # (B, Ne) raw，梯度止于 fire_head

        B = fixed.shape[0]
        idx = torch.as_tensor(np.asarray(fire_target_idx), dtype=torch.long, device=self.device).reshape(B)
        hit = torch.as_tensor(np.asarray(hit), dtype=torch.float32, device=self.device).reshape(B)
        logit_star = fire_logits.gather(1, idx.unsqueeze(1)).squeeze(1)
        return F.binary_cross_entropy_with_logits(logit_star, hit, reduction=reduction)

    # ------------------------------------------------------------------ 存取
    def save(self, path='han_actor.pt'):
        torch.save(self.state_dict(), path)

    def load(self, path='han_actor.pt', device=None):
        self.load_state_dict(torch.load(path, map_location=device or self.device))
