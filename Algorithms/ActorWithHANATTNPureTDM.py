"""ActorWithHANATTNPureTDM：Han 异构自注意力 encoder + 纯 TDM（21 个元动作）的 PPO actor。

与 Algorithms/ActorWithHANATTN.py 的唯一结构差异在动作侧：删除全部 TIM 动作，机动只剩
vert(3) × hor(7) = 21 个 TDM 元动作；目标与元动作以可加方式合成一个联合分布，仍是一次
masked softmax（与 Algorithms/AMAACWrapperPureTDM.py 同一套动作语义）。

结构：
- encoder：三类实体（ego / enm / ally）各自独立 Q/K/V → 统一序列做 scaled dot-product
  自注意力 → 按类型残差 + LayerNorm，可堆叠 attn_layers 层；embed_dim 默认 64。
- 动作头：
  * 21 个元动作分数 m_k 由 ego token 出（目标无关，跨敌机共享一套参数）；
  * 目标分数 t_j 由逐敌机 token 出；
  * 联合 logits = t_j + m_k，扁平索引 a = j*21 + vert*7 + hor，单一 masked softmax；
  * 开火：逐敌机 logit + 手工禁火门控，开火目标恒为 j* = argmax_j πF,j。
- 机动掩码（与 ActorWithATTN 同语义、同阈值）：
  * warning：仅当 agent 收到 RWR 告警时，按 sin_threat_delta_psi 符号压水平位，
    允许集合分别为 {2,3} / {2,3,4} / {3,4}，vert 3 个全保留；对全部敌机块均匀广播；
  * banzai：逐敌机判定（dist<18km 且与我/它锁定 且 最近发射≥50s），命中者该敌机块的
    21 个动作只留 (vert=1,hor=0)，其余置 -1e8；优先于 warning（整块替换）。

已声明偏差（declared_deviations，合并/写结论前须同步进 run_config.json）：
1. 队友 token 参与自注意力编码，但动作头只读 ego（21 个元动作）与 enm（目标分数/开火），
   不把队友嵌入引出到动作空间（与原 HAN actor 一致）。
2. 机动掩码已按 ActorWithATTN 实现，但 banzai 的作用域做了联合动作空间适配：主方法对
   "已选中的单个目标"整行强制 (vert=1,hor=0)，本实现改为"逐敌机块限制"——哪个敌机满足
   banzai 条件就只保留它的 (1,0)，其余敌机块仍按 warning 后的集合可选，从而保留目标自由度。
   该适配会破坏 logits 的可加分解（仅存在于 banzai 命中的状态）。
3. 无 TIM 动作：动作空间 = N_enm × 21，21 个元动作与目标无关（ego token），目标分数逐敌机
   （e_enm token），二者相加后一次 softmax；原 ActorWithHANATTN 为 TIM(11) + 逐敌机 TDM(6)。
4. 开火目标与机动目标解耦：fire_target 恒为 j*（训练/部署同口径），机动目标由扁平分布的
   敌机块索引决定，二者可不同。
5. 论文用 hybrid SAC 优化；本实现只保留 PPO 侧（采样 + evaluate_actions 重算），不含任何
   SAC/双 Q/目标网络逻辑。
6. 无 MHP 命中预测模型与阈值开火（论文 §III-A、算法1）：开火为本仓库统一的学习型
   Bernoulli 头 + 规则硬门控。
7. 温度只缩放机动联合 logits；开火目标的选取与开火 Bernoulli 的 logit 都不做温度缩放，
   采样端与 evaluate_actions 端口径一致。
8. 开火是否进 PPO 目标由开关 RL_with_bern 门控（默认关闭）：joint log_prob 与策略熵只含
   机动分支，pilot.fire_head 的唯一梯度来源是 MAPPOHybrid.supervised_fire_update 的 BCE；
   显式传 1 可恢复开火参与策略梯度与熵奖励。

接口约定与 Algorithms/ActorWithATTN.py / ActorWithHANATTN.py 保持一致（可被 MAPPOHybrid 直接驱动）：
- get_action(agent_inputs, mask_inputs, rule_inputs, temperature=..., enm_idx=...) →
  {'enm_idx','fire_target','vert_idx','hor_idx','fire','fire_mask','flat_idx',
   'log_prob_enm','log_prob_act'}；
  enm_idx 为机动目标（扁平块索引 = 敌机号），fire_target 为开火目标 j*，二者可以不同；
  log_prob_enm = log π_flat，log_prob_act = log p_fire（fire_included_in_rl 为 True 时）否则 0。
- evaluate_actions(agent_inputs, mask_inputs, rule_inputs, actions) →
  {'log_prob','log_prob_enm','log_prob_act','entropy','entropy_details',
   'fire_prob_max','fire_prob_min'}；actions 键与采集侧 Last_Actions 一致（vert/hor/fire/enm_idx）。
- evaluate_fire(agent_inputs, enm_idx, hit) → BCE-with-logits（带梯度），并暴露
  actor.pilot.fire_head 供 MAPPOHybrid.supervised_fire_update 冻结/优化。
- rule_inputs 为 stack_field([take_some_of_rule_inputs(rule_input)]) 之后的 batched dict。
"""

import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli, Categorical
import torch.nn.functional as F

# 垂直/水平动作维度直接 import 自 ActorWithATTN（单一事实来源，保证与主方法动作空间逐位一致；
# 仅只读引用，不修改 ActorWithATTN）；banzai 阈值同样从主方法引入，避免两处漂移
from Algorithms.ActorWithATTN import (
    VERT_DIM, HOR_DIM,
    BANZAI_DIST, BANZAI_HOR_IDX, BANZAI_VERT_IDX, BANZAI_COOLDOWN_T,
)

_MASK_VAL = 1e8  # 掩码填充值（-inf 量级），与 ActorWithATTN/ActorWithHANATTN 口径一致

# warning 时按 sin_threat_delta_psi 符号生成的 hor 掩码表（与 ActorWithATTN._warning 逐位一致）
# hor 顺序：前，右前，右，后，左，左前，巡逻；0=允许，-1=禁止
_WARNING_HOR_TABLE = {
    1: [-1, -1, 0, 0, -1, -1, -1],
    0: [-1, -1, 0, 0, 0, -1, -1],
    -1: [-1, -1, -1, 0, 0, -1, -1],
}

# 每个敌机的联合动作数：vert × hor 扁平展开（组内索引 = vert*HOR_DIM + hor）
N_ACT = VERT_DIM * HOR_DIM


def _mlp(in_dim, hidden):
    """动作头前置 MLP：两个隐层 + ReLU（与 ActorWithHANATTN._mlp 一致）。"""
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
    )


class HeterogeneousSelfAttention(nn.Module):
    """异构自注意力层（保留 ActorWithHANATTN 的结构）：

    - ego / ally / enm 三类实体各自持有独立的 Q/K/V 投影（不同权重矩阵）；
    - 沿 seq 维拼接为统一序列 (ego, enm*, ally*) 做一次 scaled dot-product 自注意力；
    - key 侧按 enm / ally 掩码屏蔽阵亡/无效实体，ego 槽位恒有效（保证 softmax 不退化）；
    - 按类型切回后各做残差 + LayerNorm。
    """

    def __init__(self, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim
        self.scale = embed_dim ** -0.5
        # ego 类独立投影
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
        # LayerNorm(e + ζV)，按类型各一份
        self.ln_f = nn.LayerNorm(embed_dim)
        self.ln_e = nn.LayerNorm(embed_dim)
        self.ln_a = nn.LayerNorm(embed_dim)

    def forward(self, e_f, e_e, e_a, enm_mask=None, ally_mask=None):
        # e_f: (B, 1, D), e_e: (B, Ne, D), e_a: (B, Na, D)；mask: (B, Ne)/(B, Na) bool
        Q = torch.cat((self.w_q_f(e_f), self.w_q_e(e_e), self.w_q_a(e_a)), dim=1)  # (B, s, D)
        K = torch.cat((self.w_k_f(e_f), self.w_k_e(e_e), self.w_k_a(e_a)), dim=1)
        V = torch.cat((self.w_v_f(e_f), self.w_v_e(e_e), self.w_v_a(e_a)), dim=1)

        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # (B, s, s)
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

        out = torch.matmul(torch.softmax(scores, dim=-1), V)        # (B, s, D)
        N_e = e_e.shape[1]
        N_a = e_a.shape[1]
        e_f_new = self.ln_f(e_f + out[:, 0:1, :])                          # (B, 1, D)
        e_e_new = self.ln_e(e_e + out[:, 1:1 + N_e, :])                    # (B, Ne, D)
        e_a_new = self.ln_a(e_a + out[:, 1 + N_e:1 + N_e + N_a, :])        # (B, Na, D)
        return e_f_new, e_e_new, e_a_new


class HANEntityEncoder(nn.Module):
    """观测-实体编码器：类型专属线性嵌入 → n_layers 层 HeterogeneousSelfAttention。

    序列顺序 (ego, enm*, ally*)，三类实体都参与注意力；动作头只读 ego 与 enm。
    """

    def __init__(self, fixed_dim, enm_dim, ally_dim, embed_dim=64, attn_layers=2):
        super().__init__()
        self.fixed_embed = nn.Linear(fixed_dim, embed_dim)
        self.enm_embed = nn.Linear(enm_dim, embed_dim)
        self.ally_embed = nn.Linear(ally_dim, embed_dim)
        self.layers = nn.ModuleList(
            [HeterogeneousSelfAttention(embed_dim) for _ in range(attn_layers)])

    def forward(self, fixed, enm, ally, enm_mask=None, ally_mask=None):
        # fixed: (B, F), enm: (B, Ne, De), ally: (B, Na, Da)；mask: (B, Ne)/(B, Na) bool
        e_f = self.fixed_embed(fixed.unsqueeze(1))   # (B, 1, E)
        e_e = self.enm_embed(enm)                    # (B, Ne, E)
        e_a = self.ally_embed(ally)                  # (B, Na, E)
        for layer in self.layers:
            e_f, e_e, e_a = layer(e_f, e_e, e_a, enm_mask, ally_mask)
        return e_f.squeeze(1), e_e, e_a


class PureTDMPilot(nn.Module):
    """动作头束（纯 TDM 联合动作）：

    - self_backbone → act_head：ego token 出 21 个目标无关元动作分数 m_k；
    - opp_backbone → target_head：逐敌机 token 出 1 个目标分数 t_j；
    - 联合 logits 由可加分解得到 score(j,k) = t_j + m_k；
    - fire_head：逐敌机 token 出 1 个开火 logit，独立成层供 supervised_fire_update 单独优化。
    """

    def __init__(self, embed_dim, mlp_hidden=128):
        super().__init__()
        self.self_backbone = _mlp(embed_dim, mlp_hidden)   # 元动作分支（目标无关）
        self.act_head = nn.Linear(mlp_hidden, N_ACT)
        self.opp_backbone = _mlp(embed_dim, mlp_hidden)    # 逐敌机共享（目标分数/开火）
        self.target_head = nn.Linear(mlp_hidden, 1)
        self.fire_head = nn.Linear(mlp_hidden, 1)

    def forward(self, e_self, e_enm):
        act_logits = self.act_head(self.self_backbone(e_self))     # (B, 21)
        opp_feat = self.opp_backbone(e_enm)                        # (B, Ne, H)
        target_logits = self.target_head(opp_feat).squeeze(-1)     # (B, Ne)
        fire_logits = self.fire_head(opp_feat).squeeze(-1)         # (B, Ne)
        return {'act': act_logits, 'target': target_logits, 'fire': fire_logits}


class ActorWrapper(nn.Module):
    """HAN 注意力 actor（异构自注意力 encoder + 纯 TDM 21 元动作头），PPO 接口。

    对外契约与 ActorWithATTN.ActorWrapper / ActorWithHANATTN.ActorWrapper 一致。
    """

    def __init__(self, fixed_dim, enm_shape, ally_shape,
                 embed_dim=64, attn_layers=2, mlp_hidden=128,
                 device='cpu', RL_with_bern=0, **_unused):
        super().__init__()
        self.fixed_dim = fixed_dim
        self.enm_shape = tuple(enm_shape)
        self.ally_shape = tuple(ally_shape)
        self.enm_num = self.enm_shape[0]
        self.ally_num = self.ally_shape[0]
        self.n_maneuver = self.enm_num * N_ACT
        # 开火是否进入 PPO 的 log_prob/熵：默认关闭 → fire_head 仅由 BCE 训练
        self.fire_included_in_rl = bool(RL_with_bern)

        self.encoder = HANEntityEncoder(
            fixed_dim, self.enm_shape[1], self.ally_shape[1], embed_dim, attn_layers)
        self.pilot = PureTDMPilot(embed_dim, mlp_hidden)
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

        def _mask(key, default_num):
            m = None if mask_inputs is None else mask_inputs.get(key)
            if m is None or np.asarray(m).size == 0:
                return torch.ones(B, default_num, dtype=torch.bool, device=device)
            out = torch.as_tensor(np.asarray(m), dtype=torch.bool, device=device)
            if out.ndim == 1:
                out = out.unsqueeze(0).expand(B, -1)
            return out.reshape(B, -1)   # 宽度随实际实体数变化（课程 2v2/3v3/4v4 共用同一套参数）

        # 实体数取本批输入张量的实际宽度，而不是构造时 env_obs_dims.json 里的快照值
        enm_mask = _mask('enm', enm.shape[1])
        ally_mask = _mask('ally', ally.shape[1])
        return fixed, enm, ally, enm_mask, ally_mask

    # ------------------------------------------------------------------ 手工禁火门控
    # 与 ActorWithHANATTN._fire_gate / ActorWithATTN 的禁火规则一致（一条不少，阈值一致）
    def _fire_gate(self, rule_inputs, enm_mask, B, device):
        """返回 (B,Ne) bool：True=允许开火。可观测、40°锥、已锁定、仰角<15°、
        距离<100km、30s 冷却、弹药>0、敌机存活。"""
        if not rule_inputs:
            return torch.ones(B, enm_mask.shape[1], dtype=torch.bool, device=device) & enm_mask

        ne = enm_mask.shape[1]   # 当前批的敌机数（随课程规模变化）
        def _arr(x, default):
            return np.asarray(x if x is not None else default)

        enm_infos = rule_inputs.get('enm_infos', {}) or {}
        weapon = rule_inputs.get('weapon_infos', {}) or {}
        eo = _arr(enm_infos.get('enm_observable'), np.zeros((B, ne))).reshape(B, ne)
        cdp = _arr(enm_infos.get('cos_enm_delta_psi'),
                   np.full((B, ne), -1.0)).reshape(B, ne)
        el = _arr(enm_infos.get('enm_locked'), np.zeros((B, ne))).reshape(B, ne)
        edt = _arr(enm_infos.get('enm_delta_theta'),
                   np.full((B, ne), np.pi)).reshape(B, ne)
        ed = _arr(enm_infos.get('enm_dist'),
                  np.full((B, ne), 1e9)).reshape(B, ne)
        t_fly = _arr(weapon.get('missile_t_fly'), np.full(B, 1e9)).reshape(B)
        ammo = _arr(rule_inputs.get('ammo'), np.zeros(B)).reshape(B)

        in_range = (eo > 0) & (cdp > np.cos(np.radians(40))) & (el > 0) \
            & (edt < np.radians(15)) & (ed < 100e3)                       # (B,Ne)
        global_ok = (t_fly >= 30) & (ammo > 0)                            # (B,)
        gate = in_range & global_ok[:, None]
        gate = torch.as_tensor(gate, dtype=torch.bool, device=device) & enm_mask
        return gate

    # ------------------------------------------------------------------ 机动规则掩码
    def _warning_delta(self, rule_inputs, B, device):
        """RWR 告警下的水平动作掩码 (B, HOR_DIM)：禁止位为 -1e8，允许位为 0。

        与 ActorWithATTN._warning 逐位一致：只压 hor，不压 vert；按 sin_threat_delta_psi
        符号选表，无告警的样本整行为 0。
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

        与 ActorWithATTN._banzai 同阈值；区别是这里按敌机逐架判定（联合动作空间里
        "目标"尚未采样），阵亡/无效敌机不参与。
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

    # ------------------------------------------------------------------ 核心前向
    def _policy_logits(self, agent_inputs, mask_inputs, rule_inputs):
        """encoder 编码 → 联合机动 logits（masked）与逐敌机开火 logits（raw/masked）。

        联合扁平顺序：[敌机0 的 21 个动作, 敌机1 的 21 个动作, ...]，
        索引 a = j*21 + vert*7 + hor；score(j,k) = t_j + m_k，
        m_k 由 ego token 出且跨敌机共享，动作语义与目标无关。
        """
        device = self.device
        fixed, enm, ally, enm_mask, ally_mask = self._pack(agent_inputs, mask_inputs)
        B = fixed.shape[0]

        e_self, e_enm, _ = self.encoder(fixed, enm, ally, enm_mask, ally_mask)
        heads = self.pilot(e_self, e_enm)

        ne = enm.shape[1]   # 当前批的敌机数（随课程规模变化）
        # 联合 logits：可加分解 score(j,k) = t_j + m_k（动作分数不随目标变化）
        base_joint = heads['target'].unsqueeze(-1) + heads['act'].unsqueeze(1)    # (B, Ne, 21)

        # warning：只压 hor，广播到全部敌机块与 vert（保留可加分解的形状）
        delta_hor = self._warning_delta(rule_inputs, B, device)                    # (B, 7)
        logits_warned = (base_joint.reshape(B, ne, VERT_DIM, HOR_DIM)
                         + delta_hor.view(B, 1, 1, HOR_DIM)).reshape(B, ne, N_ACT)

        # banzai：与主方法一致做"整行替换"——命中块只留 (vert=1,hor=0)，且该位置取
        # 未叠 warning 的原始分数，避免 warning 把 hor=0 压成 -1e8 后整块全被掩码
        banzai = self._banzai_hit(rule_inputs, enm_mask, B, ne, device)            # (B, Ne)
        if banzai.any():
            slot = BANZAI_VERT_IDX * HOR_DIM + BANZAI_HOR_IDX
            logits_banzai = torch.full_like(base_joint, -_MASK_VAL)
            logits_banzai[..., slot] = base_joint[..., slot]
            logits_joint = torch.where(banzai.unsqueeze(-1), logits_banzai, logits_warned)
        else:
            logits_joint = logits_warned

        # 仅目标掩码：敌机 j 的 21 个动作随敌机存活/有效掩码整体开关
        maneuver_mask = enm_mask.unsqueeze(-1).expand(
            B, ne, N_ACT).reshape(B, -1)                                   # (B, Ne*21)

        logits_flat = logits_joint.reshape(B, -1)                          # (B, A)
        logits_flat_masked = logits_flat.masked_fill(~maneuver_mask, -_MASK_VAL)

        # 开火：手工门控作为硬 mask 叠到逐敌机 logit 上（sigmoid 后≈0）
        fire_gate = self._fire_gate(rule_inputs, enm_mask, B, device)
        fire_logits_masked = heads['fire'].masked_fill(~fire_gate, -_MASK_VAL)

        return {
            'logits_flat_masked': logits_flat_masked,
            'maneuver_mask': maneuver_mask,
            'fire_logits_masked': fire_logits_masked,
            'fire_gate': fire_gate,
            'enm_mask': enm_mask,
        }

    def _fire_target(self, fire_probs, enm_mask):
        """开火目标 j* = argmax_j π_F,j（门控/阵亡已把对应 logit 压成 p=0，不会被选中）。"""
        return fire_probs.masked_fill(~enm_mask, 0.0).argmax(dim=-1)

    def _decode_flat(self, flat_idx):
        """联合扁平索引 → (enm_idx, vert, hor)：a = j*21 + vert*7 + hor。"""
        enm_idx = torch.div(flat_idx, N_ACT, rounding_mode='floor')
        r = flat_idx % N_ACT
        vert_idx = torch.div(r, HOR_DIM, rounding_mode='floor')
        hor_idx = r % HOR_DIM
        return enm_idx, vert_idx, hor_idx

    def _encode_flat(self, vert_idx, hor_idx, enm_idx):
        """回放动作 (vert,hor,enm_idx) → 扁平索引（evaluate_actions 用）。"""
        if ((vert_idx < 0) | (vert_idx >= VERT_DIM)).any() or \
           ((hor_idx < 0) | (hor_idx >= HOR_DIM)).any():
            raise ValueError('回放动作 (vert,hor) 不在 21 元动作空间内，无法重编码')
        return enm_idx * N_ACT + vert_idx * HOR_DIM + hor_idx

    # ------------------------------------------------------------------ 采样接口
    def get_action(self, agent_inputs, mask_inputs, rule_inputs, h=None,
                   temperature=1.0, enm_idx=None):
        """一次 masked softmax 采样联合机动 + 对开火目标 j* 的 π_F 做 Bernoulli 采样。

        温度只缩放机动分布；开火目标恒为 j*（训练/部署同一口径）。
        enm_idx：外部指派目标槽位（仅部署/测试），把动作限制到该敌机块并同时作为开火目标。
        """
        with torch.no_grad():
            out = self._policy_logits(agent_inputs, mask_inputs, rule_inputs)
            logits = out['logits_flat_masked']
            fire_target = None

            if enm_idx is not None:
                enm_idx = torch.as_tensor(enm_idx, dtype=torch.long,
                                          device=self.device).reshape(-1)
                B, A = logits.shape
                ne = A // N_ACT   # 敌机块数
                restrict = torch.ones(B, A, dtype=torch.bool, device=self.device)
                for j in range(ne):
                    sl = slice(j * N_ACT, (j + 1) * N_ACT)
                    restrict[:, sl] = (enm_idx == j).unsqueeze(-1)
                logits = logits.masked_fill(~restrict, -_MASK_VAL)
                # 外部指派了目标时，开火也跟着走该目标
                fire_target = enm_idx

            temp = max(temperature, 1e-3)
            maneuver_dist = Categorical(logits=logits / temp)
            flat_idx = maneuver_dist.sample()
            log_prob_maneuver = maneuver_dist.log_prob(flat_idx)

            fire_probs = torch.sigmoid(out['fire_logits_masked'])
            enm_idx, vert_idx, hor_idx = self._decode_flat(flat_idx)
            if fire_target is None:
                fire_target = self._fire_target(fire_probs, out['enm_mask'])

            # 对开火目标 j* 的开火分布（gate 已掩码到 logit 上，被禁火时 p≈0）
            fire_logit_sel = out['fire_logits_masked'].gather(
                1, fire_target.unsqueeze(1)).squeeze(1)
            fire_dist = Bernoulli(logits=fire_logit_sel)
            fire = fire_dist.sample().to(torch.long)
            log_prob_fire = fire_dist.log_prob(fire.to(torch.float32)) \
                if self.fire_included_in_rl else torch.zeros_like(log_prob_maneuver)

        return {
            'enm_idx': enm_idx,
            'fire_target': fire_target,
            'vert_idx': vert_idx,
            'hor_idx': hor_idx,
            'fire': fire,
            'fire_mask': out['fire_gate'].to(torch.long),
            'flat_idx': flat_idx,
            'log_prob_enm': log_prob_maneuver,
            'log_prob_act': log_prob_fire,
        }

    # ------------------------------------------------------------------ PPO 评估接口
    def evaluate_actions(self, agent_inputs, mask_inputs, rule_inputs, actions,
                         h=None, max_std=None):
        """重放批量观测/动作，重算新策略的联合 log_prob 与策略熵（供 PPO 新旧策略比）。

        actions 键与采集侧 Last_Actions 一致：vert / hor / fire / enm_idx；
        (vert,hor,enm_idx) 重编码为扁平索引后取 log π_flat。
        开火是否计入由 self.fire_included_in_rl（RL_with_bern）门控。
        """
        device = self.device
        out = self._policy_logits(agent_inputs, mask_inputs, rule_inputs)

        vert_idx = torch.as_tensor(np.asarray(actions['vert']), dtype=torch.long, device=device).reshape(-1)
        hor_idx = torch.as_tensor(np.asarray(actions['hor']), dtype=torch.long, device=device).reshape(-1)
        enm_idx = torch.as_tensor(np.asarray(actions['enm_idx']), dtype=torch.long, device=device).reshape(-1)
        fire = torch.as_tensor(np.asarray(actions['fire']), dtype=torch.long, device=device).reshape(-1)

        flat_idx = self._encode_flat(vert_idx, hor_idx, enm_idx)
        maneuver_dist = Categorical(logits=out['logits_flat_masked'])
        log_prob_enm = maneuver_dist.log_prob(flat_idx)
        ent_maneuver = maneuver_dist.entropy()

        # 开火目标 j* 当场重算（Last_Actions 未存 fire_target，与 get_action 同口径）
        fire_probs = torch.sigmoid(out['fire_logits_masked'])
        fire_target = self._fire_target(fire_probs, out['enm_mask'])
        fire_logit_sel = out['fire_logits_masked'].gather(1, fire_target.unsqueeze(1)).squeeze(1)
        fire_dist = Bernoulli(logits=fire_logit_sel)
        fire_gate_sel = out['fire_gate'].gather(1, fire_target.unsqueeze(1)).squeeze(1)
        log_prob_fire = fire_dist.log_prob(fire.to(torch.float32)) \
            if self.fire_included_in_rl else torch.zeros_like(log_prob_enm)
        ent_fire = fire_dist.entropy() * fire_gate_sel.to(torch.float32) \
            if self.fire_included_in_rl else torch.zeros_like(ent_maneuver)

        log_prob_act = log_prob_fire
        entropy = ent_maneuver + ent_fire

        # 未被禁火样本的开火概率极值（仅记录，MAPPOHybrid 按 mini_batch 收集）
        with torch.no_grad():
            fire_prob = torch.sigmoid(out['fire_logits_masked'])
            allowed = out['fire_gate']
            if allowed.any():
                fire_prob_max = fire_prob[allowed].max().item()
                fire_prob_min = fire_prob[allowed].min().item()
            else:
                fire_prob_max = float('nan')
                fire_prob_min = float('nan')

        return {
            'log_prob': log_prob_enm + log_prob_act,
            'log_prob_enm': log_prob_enm,
            'log_prob_act': log_prob_act,
            'entropy': entropy,
            'entropy_details': {
                'maneuver': ent_maneuver,
                'fire': ent_fire,
            },
            'fire_prob_max': fire_prob_max,
            'fire_prob_min': fire_prob_min,
        }

    def evaluate_fire(self, agent_inputs, enm_idx, hit,
                      mask_inputs=None, reduction='mean'):
        """有监督开火头：按历史观测 + 当时选中的敌机，重算开火概率并与命中标签取交叉熵。

        返回带梯度的 BCE-with-logits；对原始（未门控）fire logit 计算——监督样本取自
        真实开火时刻，此时门控 delta 恒为 0。
        """
        device = self.device
        fixed, enm, ally, enm_mask, ally_mask = self._pack(agent_inputs, mask_inputs)
        B = fixed.shape[0]
        enm_idx = torch.as_tensor(np.asarray(enm_idx), dtype=torch.long, device=device).reshape(-1)
        hit = torch.as_tensor(np.asarray(hit), dtype=torch.float32, device=device).reshape(-1)
        if enm_idx.numel() != B or hit.numel() != B:
            raise ValueError('enm_idx/hit 长度必须等于观测 batch')

        e_self, e_enm, _ = self.encoder(fixed, enm, ally, enm_mask, ally_mask)
        opp_feat = self.pilot.opp_backbone(e_enm)                    # (B,Ne,H)
        feat_sel = opp_feat.gather(
            1, enm_idx.view(-1, 1, 1).expand(-1, 1, opp_feat.shape[-1])).squeeze(1)
        fire_logit = self.pilot.fire_head(feat_sel).squeeze(-1)      # (B,)
        return F.binary_cross_entropy_with_logits(fire_logit, hit, reduction=reduction)

    # ------------------------------------------------------------------ 存档
    def save(self, path='actor.pt'):
        torch.save({
            'encoder': self.encoder.state_dict(),
            'pilot': self.pilot.state_dict(),
        }, path)

    def load(self, path='actor.pt', device=None):
        target = device or self.device
        checkpoint = torch.load(path, map_location=target)
        self.encoder.load_state_dict(checkpoint['encoder'])
        self.pilot.load_state_dict(checkpoint['pilot'])
