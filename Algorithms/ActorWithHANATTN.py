"""ActorWithHANATTN：Han 异构自注意力 encoder + TIM/TDM 混合动作头的 PPO actor。

论文对照（Addressing Hybrid Action of BVR Engagement With Joint Policy Optimization,
Han et al., IEEE TAES 2026）：
- 式(9)(11)-(16)：观测被重组为 (ego, enm*, ally*) 三类实体序列；self / teammate /
  opponent 各自持有独立的 Q/K/V 投影，拼接为统一序列做掩码缩放点积自注意力，
  残差 + LayerNorm；论文实验为 2 层注意力，本实现层数由 attn_layers 控制、默认 2。
  队友（ally）token 与其余实体一样参与注意力交互，但动作头不读取它（见偏差 2）。
- 式(17)(18)：ego 嵌入经 MLP 出 TIM logits；每个敌机嵌入经共享 MLP 出 TDM logits
  与开火 logit（式 18 的 MLP_F / MLP_D 共享前置处理器，输出头独立）。
- 式(21)：TIM logits 与各敌机 TDM logits 拼接为一个扁平动作向量，带 mask 的单一
  softmax，即"一次性带 mask 采样"，不做自回归选敌机 → 选机动。
- 式(19)(20)(26)：开火目标恒为 j* = argmax_j πF,j，训练与部署同一口径；对 j* 的 πF 做
  Bernoulli 采样得到开火比特（不设阈值），手工禁火规则作为硬 mask 叠到 logit 上
  （8 条：可观测、40°锥、锁定、俯仰<15°、距离<100km、30s 冷却、弹药>0、敌机存活），
  被掩码的敌机 πF≈0，不会成为 j*。开火目标与机动目标解耦（式(19) 与式(21)(22) 两步独立）。

与 Algorithms/AMAACWrapper.py 的动作空间完全一致（直接 import HanWrapper 的
JPO_TIM_ACTIONS / JPO_TDM_ACTIONS / N_JPO_TIM / N_JPO_TDM，单一事实来源）：
- TIM（目标无关机动，11 个）：(vert,hor) ∈ {0,1,2}×{7,8,9} ∪ {(1,10),(1,11)}；
- TDM（目标相关机动，每敌机 6 个）：vert=1 平飞，hor ∈ 0~5；
- 扁平机动动作数 A = N_TIM + N_enm × N_TDM（2V2 时 11 + 2×6 = 23）。

已声明偏差（declared_deviations，合并/写结论前须同步进 run_config.json）：
1. 交叉注意力（PointerNetAttention / CrossAttentionPooling）整体删除：敌机选取由
   扁平 masked softmax 一并完成，不再有独立的指针网络目标分布。
2. 队友 token 参与自注意力编码（与本机、敌机一样持有独立 Q/K/V 与 LayerNorm），
   但动作头只读本机 token（TIM）与敌机 token（TDM/开火），不把队友嵌入引出到动作空间。
3. 开火目标与机动目标解耦：开火目标恒为 j* = argmax_j πF,j（训练/部署同口径，式19），
   机动目标由扁平 TIM/TDM 分布单独决定（式21）；与 ActorWithATTN/AMAACWrapper 把开火
   目标绑到机动目标的口径不同，故 get_action 额外返回 fire_target，enm_idx 只表示机动目标。
4. 未使用 RWR 规避掩码（与 AMAACWrapper 一致）。原因：TIM 的 hor 索引 7~11 不在
   ActorWithATTN/ HanWrapper 的规避放行集合 {2,3,4} 内，照搬会把 TIM 整体禁死，
   与"TIM/TDM 混合动作空间"不对称，故不做该掩码。
5. 论文用 hybrid SAC 优化（熵调节、双 Q、离策略）；本实现按需求只保留 PPO 侧：
   get_action 采样、evaluate_actions 重算新策略 log_prob/熵，优化器逻辑在
   MAPPOHybrid，本文件不含任何 SAC/双 Q/目标网络逻辑。
6. 无 MHP 命中预测模型与阈值开火（论文 §III-A、算法1）：开火为本仓库统一的学习型
   Bernoulli 头 + 规则硬门控。
7. 温度只缩放机动 logits（扁平 TIM/TDM 分布），开火目标的选取与开火 Bernoulli 的 logit
   都不做温度缩放；采样端与 evaluate_actions 端口径一致。
8. 开火是否进 PPO 目标由开关 RL_with_bern 门控（与 ActorWithATTN/AMAACWrapper 同口径），
   默认关闭（RL_with_bern=0）：joint log_prob 与策略熵只含机动分支，pilot.fire_head 的
   唯一梯度来源是 MAPPOHybrid.supervised_fire_update 的 BCE（式28）；显式传 1 可恢复
   开火参与策略梯度与熵奖励。

接口约定与 Algorithms/ActorWithATTN.py / AMAACWrapper.py 保持一致（可被
MAPPOHybrid 直接驱动）：
- get_action(agent_inputs, mask_inputs, rule_inputs, temperature=..., enm_idx=...) →
  {'enm_idx','fire_target','vert_idx','hor_idx','fire','fire_mask','flat_idx',
   'log_prob_enm','log_prob_act'}；
  enm_idx 为机动目标（TDM 组号；TIM 取 j*），fire_target 为开火目标 j*，二者可以不同；
  log_prob_enm = log π_flat（含 TDM 目标绑定），log_prob_act = log p_fire（fire_included_in_rl
  为 True 时）否则为 0；默认关闭开关时联合动作 log_prob 即 log_prob_enm。
- evaluate_actions(agent_inputs, mask_inputs, rule_inputs, actions) →
  {'log_prob','log_prob_enm','log_prob_act','entropy','entropy_details',
   'fire_prob_max','fire_prob_min'}；actions 键与采集侧 Last_Actions 一致
  （vert / hor / fire / enm_idx）；fire 是否计入 log_prob/熵由 RL_with_bern 开关门控
  （默认关闭）。
- evaluate_fire(agent_inputs, enm_idx, hit) → BCE-with-logits（带梯度），并暴露
  actor.pilot.fire_head 供 MAPPOHybrid.supervised_fire_update 冻结/优化。
- rule_inputs 为 stack_field([take_some_of_rule_inputs(rule_input)]) 之后的 batched dict。
"""

import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli, Categorical
import torch.nn.functional as F

# TIM/TDM 动作空间常量直接 import 自 HanWrapper（单一事实来源，保证与 AMAACWrapper
# 逐位一致；仅只读引用，不修改 HanWrapper）
from Algorithms.HanWrapper import (JPO_TIM_ACTIONS as TIM_ACTIONS,
                                   JPO_TDM_ACTIONS as TDM_ACTIONS,
                                   N_JPO_TIM as N_TIM, N_JPO_TDM as N_TDM)

_MASK_VAL = 1e8  # 掩码填充值（-inf 量级），与 ActorWithATTN/AMAACWrapper/HanWrapper 口径一致

# (vert,hor) 取值范围由动作表推出，不硬编码 3/12
_VERT_DIM = max(v for v, _ in tuple(TIM_ACTIONS) + tuple(TDM_ACTIONS)) + 1
_HOR_DIM_FULL = max(h for _, h in tuple(TIM_ACTIONS) + tuple(TDM_ACTIONS)) + 1

# (vert,hor) -> 组内 idx 的反向查找表（evaluate_actions 回放动作重编码用）
_TIM_LUT = np.full((_VERT_DIM, _HOR_DIM_FULL), -1, dtype=np.int64)
for _i, (_v, _h) in enumerate(TIM_ACTIONS):
    _TIM_LUT[_v, _h] = _i
_TDM_LUT = np.full((_VERT_DIM, _HOR_DIM_FULL), -1, dtype=np.int64)
for _i, (_v, _h) in enumerate(TDM_ACTIONS):
    _TDM_LUT[_v, _h] = _i


def _mlp(in_dim, hidden):
    """论文 Table：动作头 MLP 含两个隐层、ReLU 激活；输出头单独定义。"""
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
    )


class HeterogeneousSelfAttention(nn.Module):
    """异构自注意力层（式 11-13、15、16），保留原有 HanAttention 的核心结构：

    - ego / ally / enm 三类实体各自持有独立的 Q/K/V 投影（不同权重矩阵）；
    - 沿 seq 维拼接为统一序列 (ego, enm*, ally*) 做一次 scaled dot-product 自注意力；
    - key 侧按 enm / ally 掩码屏蔽阵亡/无效实体，ego 槽位恒有效（保证 softmax 不退化）；
    - 按类型切回后各做残差 + LayerNorm（式 16），使同类层可堆叠到 2 层。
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
        # 式(16)：LayerNorm(e + ζV)，按类型各一份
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

    def __init__(self, fixed_dim, enm_dim, ally_dim, embed_dim=32, attn_layers=2):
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


class HANPilot(nn.Module):
    """异构动作头（式 17-18 适配到 TIM/TDM 离散混合动作）：

    - TIM 头：ego token → MLP(2×hidden) → N_TIM 个 logits（目标无关机动）；
    - TDM / 开火头：逐敌机 token → 共享 MLP(2×hidden) → N_TDM 个 TDM logits
      + 1 个开火 logit（每敌机一组，共享前置处理器、输出头独立）。
    fire_head 独立成层：MAPPOHybrid.supervised_fire_update 只优化 pilot.fire_head。
    """

    def __init__(self, embed_dim, mlp_hidden=128):
        super().__init__()
        self.tim_backbone = _mlp(embed_dim, mlp_hidden)
        self.tim_head = nn.Linear(mlp_hidden, N_TIM)
        self.opp_backbone = _mlp(embed_dim, mlp_hidden)   # 逐敌机共享
        self.tdm_head = nn.Linear(mlp_hidden, N_TDM)
        self.fire_head = nn.Linear(mlp_hidden, 1)

    def forward(self, e_self, e_enm):
        tim_logits = self.tim_head(self.tim_backbone(e_self))      # (B, N_TIM)
        opp_feat = self.opp_backbone(e_enm)                        # (B, Ne, H)
        tdm_logits = self.tdm_head(opp_feat)                       # (B, Ne, N_TDM)
        fire_logits = self.fire_head(opp_feat).squeeze(-1)         # (B, Ne)
        return {'tim': tim_logits, 'tdm': tdm_logits, 'fire': fire_logits}


class ActorWrapper(nn.Module):
    """HAN 注意力 actor（2 层异构自注意力 encoder + TIM/TDM 扁平混合动作头），PPO 接口。

    对外契约与 ActorWithATTN.ActorWrapper / AMAACWrapper.AMAACActorWrapper 一致。
    """

    def __init__(self, fixed_dim, enm_shape, ally_shape,
                 embed_dim=32, attn_layers=2, mlp_hidden=128,
                 device='cpu', RL_with_bern=0, **_unused):
        super().__init__()
        self.fixed_dim = fixed_dim
        self.enm_shape = tuple(enm_shape)
        # 队友作为第三类实体进入自注意力；其输出不接入动作头（见模块 docstring 偏差 2）
        self.ally_shape = tuple(ally_shape)
        self.enm_num = self.enm_shape[0]
        self.ally_num = self.ally_shape[0]
        self.n_maneuver = N_TIM + self.enm_num * N_TDM
        # 开火是否进入 PPO 的 log_prob/熵（与 ActorWithATTN/AMAACWrapper 同口径门控）：
        # 默认关闭（RL_with_bern=0）→ fire_head 仅由 supervised_fire_update 的 BCE 训练（式28）；
        # 显式传 1 可恢复"开火也参与 PPO 策略梯度与熵奖励"。
        self.fire_included_in_rl = bool(RL_with_bern)

        self.encoder = HANEntityEncoder(
            fixed_dim, self.enm_shape[1], self.ally_shape[1], embed_dim, attn_layers)
        self.pilot = HANPilot(embed_dim, mlp_hidden)

        # (vert,hor)->组内 idx 反向查找与正向动作表（非参数、不入 state_dict）
        self.register_buffer('_tim_lut', torch.as_tensor(_TIM_LUT), persistent=False)
        self.register_buffer('_tdm_lut', torch.as_tensor(_TDM_LUT), persistent=False)
        self.register_buffer('_tim_table', torch.as_tensor(np.asarray(TIM_ACTIONS), dtype=torch.long),
                             persistent=False)
        self.register_buffer('_tdm_table', torch.as_tensor(np.asarray(TDM_ACTIONS), dtype=torch.long),
                             persistent=False)
        self.to(device)

    @property
    def device(self):
        return next(self.parameters()).device

    # ------------------------------------------------------------------ 输入整理
    def _pack(self, agent_inputs, mask_inputs):
        """接受单样本（无 batch 维）或批量输入，统一成 (B, ...) 张量。

        读取 fixed / enm / ally 与 enm / ally 掩码；三类实体都参与自注意力编码，
        其中 ally 只进入 encoder，不进入动作头。
        """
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
    # 与 AMAACWrapper._fire_gate / HanWrapper._fire_gate 完全相同的手工禁火规则
    # （一条不少，阈值一致），拷贝而非 import 以保持同目录 baseline 各自实现独立。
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

    # ------------------------------------------------------------------ 核心前向
    def _policy_logits(self, agent_inputs, mask_inputs, rule_inputs):
        """encoder 编码 → TIM/TDM 扁平机动 logits（masked）与逐敌机开火 logits（raw/masked）。

        扁平顺序：[TIM(N_TIM)] + [敌机0 的 TDM(N_TDM), 敌机1 的 TDM(N_TDM), ...]；
        TIM 槽位恒有效，敌机 j 的 TDM 槽位随该敌机的有效掩码一并屏蔽（式 21 的 mask）。
        """
        device = self.device
        fixed, enm, ally, enm_mask, ally_mask = self._pack(agent_inputs, mask_inputs)
        B = fixed.shape[0]

        e_self, e_enm, _ = self.encoder(fixed, enm, ally, enm_mask, ally_mask)
        heads = self.pilot(e_self, e_enm)

        ne = enm.shape[1]   # 当前批的敌机数（随课程规模变化）
        tdm_mask = enm_mask.unsqueeze(-1).expand(
            B, ne, N_TDM).reshape(B, -1)                                   # (B, Ne*N_TDM)
        maneuver_mask = torch.cat(
            (torch.ones(B, N_TIM, dtype=torch.bool, device=device), tdm_mask), dim=-1)

        logits_flat = torch.cat(
            (heads['tim'], heads['tdm'].reshape(B, -1)), dim=-1)          # (B, A)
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
        """式(19)：开火目标 j* = argmax_j π_F,j（门控/阵亡已把对应 logit 压成 p=0，不会被选中）。"""
        return fire_probs.masked_fill(~enm_mask, 0.0).argmax(dim=-1)

    def _decode_flat(self, flat_idx, fire_probs, enm_mask):
        """一次性采样的扁平索引 → (vert, hor, enm_idx)。

        TIM：目标无关，交互目标取开火目标 j*（与 AMAACWrapper 同口径）；
        TDM：目标绑定所属敌机组。 (vert,hor) 查 TIM/TDM 动作表。
        注意 enm_idx 只是机动目标，开火目标由 _fire_target 另行给出（偏差 3）。
        """
        tim_table, tdm_table = self._tim_table, self._tdm_table
        is_tim = flat_idx < N_TIM
        tim_idx = flat_idx.clamp(max=N_TIM - 1)
        r = (flat_idx - N_TIM).clamp(min=0)
        tdm_enm = torch.div(r, N_TDM, rounding_mode='floor')
        tdm_idx = r % N_TDM

        j_star = self._fire_target(fire_probs, enm_mask)

        enm_idx = torch.where(is_tim, j_star, tdm_enm)
        vert_idx = torch.where(is_tim, tim_table[tim_idx, 0], tdm_table[tdm_idx, 0])
        hor_idx = torch.where(is_tim, tim_table[tim_idx, 1], tdm_table[tdm_idx, 1])
        return enm_idx, vert_idx, hor_idx

    def _encode_flat(self, vert_idx, hor_idx, enm_idx):
        """回放动作 (vert,hor,enm_idx) → 扁平机动索引（evaluate_actions 用）。

        (vert,hor) ∈ TIM 表 → TIM 组内 idx；∈ TDM 表 → N_TIM + enm_idx*N_TDM + 组内 idx。
        两组互斥，映射唯一；越界组合直接报错（说明回放数据不是本动作空间采的）。
        """
        tim_hit = self._tim_lut[vert_idx, hor_idx]
        tdm_hit = self._tdm_lut[vert_idx, hor_idx]
        is_tim = tim_hit >= 0
        if ((~is_tim) & (tdm_hit < 0)).any():
            raise ValueError('回放动作 (vert,hor) 不在 TIM/TDM 动作空间内，无法重编码')
        return torch.where(is_tim, tim_hit, N_TIM + enm_idx * N_TDM + tdm_hit.clamp(min=0))

    # ------------------------------------------------------------------ 采样接口
    def get_action(self, agent_inputs, mask_inputs, rule_inputs, h=None,
                   temperature=1.0, enm_idx=None):
        """一次性 masked softmax 采样机动 + 对开火目标 j* 的 π_F 做 Bernoulli 采样（PPO 行为策略）。

        开火目标恒为 j* = argmax_j π_F,j（式19，训练/部署同一口径，不受 temperature 影响），
        temperature 只缩放机动分布；enm_idx 是机动目标，fire_target 是开火目标，两者可不同。
        enm_idx：外部指派目标槽位（仅部署/测试），把 TDM 组限制到该敌机并同时作为开火目标；
        训练必须为 None。
        """
        with torch.no_grad():
            out = self._policy_logits(agent_inputs, mask_inputs, rule_inputs)
            logits = out['logits_flat_masked']
            fire_target = None

            if enm_idx is not None:
                enm_idx = torch.as_tensor(enm_idx, dtype=torch.long,
                                          device=self.device).reshape(-1)
                B, A = logits.shape
                ne = (A - N_TIM) // N_TDM   # TDM 组数 = 当前敌机数
                restrict = torch.ones(B, A, dtype=torch.bool, device=self.device)
                for j in range(ne):
                    sl = slice(N_TIM + j * N_TDM, N_TIM + (j + 1) * N_TDM)
                    restrict[:, sl] = (enm_idx == j).unsqueeze(-1)
                logits = logits.masked_fill(~restrict, -_MASK_VAL)
                # 外部指派了目标时，开火也跟着走该目标（否则该指派对发射无意义）
                fire_target = enm_idx

            temp = max(temperature, 1e-3)
            maneuver_dist = Categorical(logits=logits / temp)
            flat_idx = maneuver_dist.sample()
            log_prob_maneuver = maneuver_dist.log_prob(flat_idx)

            fire_probs = torch.sigmoid(out['fire_logits_masked'])
            # enm_idx 解出来的是机动目标；开火目标单独取 j*（训练/部署同口径，偏差 3）
            enm_idx, vert_idx, hor_idx = self._decode_flat(
                flat_idx, fire_probs, out['enm_mask'])
            if fire_target is None:
                fire_target = self._fire_target(fire_probs, out['enm_mask'])

            # 对开火目标 j* 的开火分布（gate 已掩码到 logit 上，被禁火时 p≈0，采样必为 0）
            # 温度只作用于机动分布：开火 logit 不做温度缩放
            fire_logit_sel = out['fire_logits_masked'].gather(
                1, fire_target.unsqueeze(1)).squeeze(1)
            fire_dist = Bernoulli(logits=fire_logit_sel)
            fire = fire_dist.sample().to(torch.long)
            # 门控开关：fire_included_in_rl=0（默认）时开火不进 PPO 的行为 log_prob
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
        (vert,hor,enm_idx) 重编码为扁平机动索引后取 log π_flat。
        开火是否计入由 self.fire_included_in_rl（RL_with_bern，默认关闭）门控：
        关闭时 log_prob_act=0、熵只含机动（fire_head 仅受 BCE 训练，式28）；
        开启时 fire 也参与策略梯度与熵奖励。开火目标 j* 由策略当场重算（与 get_action 同口径）。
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
        # 门控：关闭时开火不进 log_prob 与熵（与 ActorWithATTN/AMAACWrapper 口径一致）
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

        返回带梯度的 BCE-with-logits；与 AMAACWrapper 同口径：对原始（未门控）fire logit
        计算——监督样本取自真实开火时刻，此时门控 delta 恒为 0。
        调用方（MAPPOHybrid.supervised_fire_update）只放行 pilot.fire_head 的梯度。
        """
        device = self.device
        fixed, enm, ally, enm_mask, ally_mask = self._pack(agent_inputs, mask_inputs)
        B = fixed.shape[0]
        enm_idx = torch.as_tensor(np.asarray(enm_idx), dtype=torch.long, device=device).reshape(-1)
        hit = torch.as_tensor(np.asarray(hit), dtype=torch.float32, device=device).reshape(-1)
        if enm_idx.numel() != B or hit.numel() != B:
            raise ValueError('enm_idx/hit 长度必须等于观测 batch')

        _, e_enm, _ = self.encoder(fixed, enm, ally, enm_mask, ally_mask)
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
