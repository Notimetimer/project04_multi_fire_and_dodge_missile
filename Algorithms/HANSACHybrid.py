"""HANSACHybrid：按 Han et al. (2026) JPO 路线的离策略混合 SAC 智能体。

论文对照：
- 式(29)-(30)：联合目标 J^J = Σ πJ·Q + αJ·H^J；TIM/TDM 目标在其上加组内条件熵项
  （本实现把 αI·H^I 与 αD·H^D 直接并入软值函数与策略损失）；
  [PureTDM·2026-12-16] 动作空间改为 21 元动作 × Ñ 敌机的联合分布后，三类温度的语义重映射为：
  αI → 元动作条件熵（块内条件熵均值，目标熵目标 log N_ACT），
  αD → 目标熵（存活敌机上的目标分布熵，目标熵目标 log Ñ），
  αJ → 联合熵（目标熵目标 log Ñ + log N_ACT）；
  熵目标只覆盖机动，开火位不进入熵目标，开火只由联合 Q 期望与 Lf(BCE) 驱动；
- 式(31)-(33)：双 Q 的 TD 目标，软值含联合熵与分组熵，target 网络软更新（式 39，τ 由调用方设定）；
- 式(34)：策略损失 Lπ；式(35)：本实现不沿用论文的共享骨干单次联合反传，改为
  actor / critic 各自独立骨干与独立优化器、分步反传（标准 SAC 口径，见类 docstring 偏差声明）；
  （更新节奏：Q 每次更新都反传，π/温度每 actor_update_every 次更新反传一次，
   Lf 每 fire_update_every 次更新反传一次，各自在自己的参数上裁剪梯度。）
- 式(36)-(38)：αI/αD/αJ 三个温度自动调节；目标熵按 PureTDM 的自然分解设定：
  Ḅ^I = kI·log(N_ACT)、Ḅ^D = kD·log(Ñ)、Ḅ^J(Ñ) = Ḅ^I + Ḅ^D；
  （旧式(48) 的固定 logit ratio ξ 口径随 TIM/TDM 分组一并停用。）
- 经验回放：D_BFM（机动转移，容量 1e5）与 D_f（开火命中记录，容量 1e3，批 128）；
- 开火进 RL 梯度（已声明偏差）：双 Q 覆盖"机动 × 开火"联合动作，开火位进入 soft value 与
  策略损失（不进入熵目标），因此 RL 梯度可以更新独立 fire_head；Lf（式 28）只做 BCE 且 backbone
  已 detach，梯度只落在 fire_head（与 PPO 的 supervised_fire_update 同口径）。
- [A 方案·2026-11-18] 开火头已从 RL 策略梯度中移除：actor 步对 pi_joint 中的开火概率 detach，
  fire_head 只由 Lf(BCE) 更新（等价 MAPPO 的 RL_with_bern=0 口径）；上面一段为旧口径。
- [去开火维·2026-12-09] 按论文式(23) 回归论文口径：双 Q 只覆盖 A_BFM，开火不再进入 soft value
  与策略损失；TD 索引即机动 flat_idx。上面两段中"双 Q 覆盖机动×开火"的表述随之作废。

数据约定（与 CombatHanSAC_parall_homo.worker_process_han 对齐）：
单步 transition = {
  'obs':  {'agent_input','mask_input','rule_input',
           'state','state_mask'},   # 前三个 actor(POMDP)；后两个 critic 全状态（修复2）
  'action': {'flat_idx': int, ...},                    # 扁平机动动作索引
  'reward': float, 'next_obs': {...}, 'active_mask': 0/1,
  'terminated': 0/1,   # 回合级终结（胜负已分，next_obs 同时缺失）：TD 目标不 bootstrap
  'dead': 0/1,         # 该机本步阵亡（逐机提前终止）：TD 目标不 bootstrap
  'truncated': 0/1,    # 时限截断：TD 目标照常 bootstrap（time-limit aware）
}
开火记录 = {'fire_obs': agent_input, 'enm_idx': int, 'hit_record': 0/1}（环境端回填）。
末端门控：回放池中末端转移（terminated / dead / truncated）累计不足 min_terminal_samples 时不做梯度更新。

[修复4·2026-12-17] 掩码语义（与 CombatHanSAC_parall_homo 的 master 侧一致）：
- 'active_mask' = **决策时刻**是否存活 → 该行是否为合法可训练转移。本步阵亡那一行仍为 1，
  因此 DIE/落败携带的 −10 会进入 Q 与策略损失；早已阵亡的后续行为 0，整条排除。
- 'terminated' / 'dead' 分工（[命名修正·2026-12-22] 原先两者被 OR 进同一个 'terminated'，
  诊断与损失共用一词极易混淆）：'terminated' 只表示整回合终结，'dead' 只表示本步阵亡；
  TD 目标按 (1−terminated)(1−dead) 切断 bootstrap，二者任一为 1 都不再自举。
  旧口径下阵亡行 active=0 被整条丢弃、−10 永远学不到，是本修复针对的问题。
"""

import copy
import random
from collections import deque
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from dataclasses import dataclass

from Algorithms.HanWrapper import HanWrapper, N_ACT


@dataclass(frozen=True)
class TransitionBatch:
    """与预留抽象接口对齐的批结构（本实现内部使用 dict 形式，此结构仅供外部调用方参考）。"""
    context: Any
    action: Any
    reward: Any
    next_context: Any
    terminated: Any
    truncated: Any


@dataclass(frozen=True)
class UpdateResult:
    metrics: Mapping[str, float]


# 与 _context.stack_field 同语义的递归堆叠（Algorithms 包内自带一份，避免依赖训练侧 _context）
def _stack_field(field_list):
    sample = next((v for v in field_list if v is not None), None)
    if sample is None:
        return None
    if isinstance(sample, dict):
        keys = set()
        for item in field_list:
            if item is not None:
                keys.update(item.keys())
        return {k: _stack_field([item.get(k) if item is not None else None
                                 for item in field_list]) for k in keys}
    return np.array(field_list)


def _tree_index(tree, i):
    """递归取 dict-of-arrays 的第 i 个样本（stack_field 的逆操作）。"""
    if isinstance(tree, dict):
        return {k: _tree_index(v, i) for k, v in tree.items()}
    return tree[i]


class ReplayBuffer:
    """D_BFM：机动转移回放池，容量 1e5（论文规模），随机均匀采样。"""

    def __init__(self, capacity=int(1e5)):
        self.capacity = int(capacity)
        self.storage = []
        self.pos = 0
        self.n_terminated = 0    # 累计入池的末端帧数（回合终结或逐机阵亡，末端门控用）
        self.n_truncated = 0     # 累计入池的时限截断帧数（末端门控用）

    @property
    def n_ended(self):
        return self.n_terminated + self.n_truncated

    def push(self, transition):
        if len(self.storage) < self.capacity:
            self.storage.append(transition)
        else:
            self.storage[self.pos] = transition
        self.pos = (self.pos + 1) % self.capacity

    def push_stacked(self, stacked_trans):
        """把 worker 堆叠好的 dict-of-arrays 拆成单步转移逐条写入（键名归一化为单数）。"""
        key_map = {'actions': 'action', 'rewards': 'reward',
                   'terminateds': 'terminated', 'deads': 'dead',
                   'truncateds': 'truncated',
                   'active_masks': 'active_mask',
                   'next_states': 'next_obs'}
        n = len(stacked_trans['terminateds'])
        for i in range(n):
            single = _tree_index(stacked_trans, i)
            # 末端门控沿用旧口径（回合终结 or 本步阵亡都算"末端转移"），不因命名拆分改变门控节奏
            self.n_terminated += int(bool(single['terminateds']) or bool(single.get('deads', 0)))
            self.n_truncated += int(single['truncateds'])
            self.push({key_map.get(k, k): v for k, v in single.items()})

    def sample(self, batch_size):
        return random.sample(self.storage, min(batch_size, len(self.storage)))

    def __len__(self):
        return len(self.storage)


class HANSACHybrid:
    """离策略混合 SAC：双 Q + 目标网络 + 温度自动调节（αD/per-Ñ αJ）+ 开火 BCE 监督。

    已声明偏差：
    1) actor 与 critic 各自持有独立骨干、独立优化器（标准 SAC 口径），取代论文式(35)
       的共享骨干单次反传；
    2) 双 Q 覆盖"机动 × 开火"联合动作，开火进入 policy/Q，但不参与熵目标（熵只约束机动）；
    3) Lf 只更新独立 fire_head，backbone 侧 detach（与 PPO 的 supervised_fire_update 同口径）。
    4) [A 方案·2026-11-18] 开火头不参与 RL 更新：actor 步 detach 开火概率，fire_head 仅由
       Lf(BCE) 更新；双 Q 仍覆盖"机动 × 开火"联合动作，但开火位不再回传策略梯度。
    5) [PureTDM·2026-12-16] 动作空间改为纯 TDM（与 ActorWithHANATTNPureTDM 同构）：双 Q 宽度
       = Ñ·N_ACT（21 个元动作 × 敌机数），π 为可加分解 t_j + m_k 的单一联合 softmax；
       三类温度语义重映射为 αI→元动作条件熵、αD→目标熵、αJ→联合熵，旧 ξ 式(48) 口径停用。
    温度：αI（元动作）、αD（目标）、αJ（按存活敌机数 Ñ 分桶的联合熵）三类。"""

    def __init__(self, networks: HanWrapper,
                 lr=1e-4, alpha_lr=None, gamma=0.9, tau=0.05, batch_size=128,
                 buffer_size=int(1e5),
                 fire_buffer_size=1000, fire_batch_size=128, fire_min_samples=100,
                 min_terminal_samples=32,
                 kI=0.4, kD=0.4, xi=1.5, alpha_init=0.2, alpha_min=0.02, max_grad_norm=5.0,
                 device='cpu',
                 actor_update_every=5, fire_update_every=1):
        self.ac = networks
        self.ac_target = copy.deepcopy(networks)
        self.ac_target.eval()
        for p in self.ac_target.parameters():
            p.requires_grad_(False)
        self.enm_num = int(networks.enm_num)

        self.gamma = gamma          # 论文 γ=0.9
        self.tau = tau              # 式(39) τ=0.05
        self.batch_size = batch_size
        self.device = device
        self.max_grad_norm = max_grad_norm

        # critic 与 actor 各自独立参数、独立优化器（标准 SAC 口径，取代式(35) 的共享反传）
        self.critic_optimizer = torch.optim.Adam(self.ac.critic_parameters(), lr=lr)
        self.actor_optimizer = torch.optim.Adam(self.ac.actor_parameters(), lr=lr)
        # 开火 BCE 专用优化器：只优化独立 fire_head；backbone 在 evaluate_fire 内已 detach，
        # 因此 Lf 不会改动机动表征（与 PPO 的 supervised_fire_update 同口径）
        self.fire_optimizer = torch.optim.Adam(self.ac.fire_parameters(), lr=lr)

        # 温度的 log 参数：αI（式36 全样本）、αD（式37 Ñ>0）、αJ（式38 按 Ñ 分桶，每桶独立）
        # 温度单独给 lr：α 只在 actor 步（每 actor_update_every 次）更新一次，有效步数远少于网络，
        # 与网络共用 lr 会让 α 几乎不动（H_J 长期高于目标熵）；alpha_lr=None 时退回 lr。
        self.log_alpha_I = torch.tensor(np.log(alpha_init), device=device, requires_grad=True)
        self.log_alpha_D = torch.tensor(np.log(alpha_init), device=device, requires_grad=True)
        self.log_alpha_J = torch.tensor(np.full(self.enm_num + 1, np.log(alpha_init)),
                                        device=device, requires_grad=True)
        self.alpha_optimizer = torch.optim.Adam(
            [self.log_alpha_I, self.log_alpha_D, self.log_alpha_J],
            lr=lr if alpha_lr is None else float(alpha_lr))
        # 温度下界：α 会沿"熵高于目标→降 α"一路降到 0，导致组内/联合熵项彻底失效。
        # 每次 α 步后把 log α 夹到 ln(alpha_min)，保证熵正则始终在场。
        self.alpha_min = float(alpha_min)

        # [PureTDM·2026-12-16] 期望熵按自然分解设定：ḄI = kI·log(N_ACT)（元动作条件熵）、
        #   ḄD(Ñ) = kD·log(Ñ)（目标熵，Ñ 为存活敌机数）、ḄJ(Ñ) = ḄI + ḄD(Ñ)（联合熵）；
        #   Ñ=0 时联合熵退化为 ḄI。旧式(48) 的 ξ 口径随 TIM/TDM 分组停用；
        #   熵目标只覆盖机动，开火位不计入。
        self.B_I = float(kI * np.log(N_ACT))
        self.kD = float(kD)
        self.B_D_table = [float(self.kD * np.log(max(n, 1))) for n in range(self.enm_num + 1)]
        self.xi = float(xi)          # 仅保留入参兼容，PureTDM 口径不再使用
        self.xi_bar = float('nan')   # 同上
        self.B_J_table = [float(self.B_I + self.B_D_table[n]) for n in range(self.enm_num + 1)]

        self.buffer = ReplayBuffer(buffer_size)                    # D_BFM
        self.fire_buffer = deque(maxlen=int(fire_buffer_size))     # D_f
        self.fire_batch_size = int(fire_batch_size)
        self.fire_min_samples = int(fire_min_samples)
        self.min_terminal_samples = int(min_terminal_samples)

        # 更新节奏（对齐 PPO 的等效总更新次数后，critic:actor 至少 5:1）
        # actor_update_every=5 → 每 5 次 critic 反传才做 1 次 actor+温度反传；
        # fire_update_every=1 → 每次 critic 更新同时做 1 次开火 BCE 监督。
        self.actor_update_every = max(1, int(actor_update_every))
        self.fire_update_every = max(1, int(fire_update_every))
        self._last_loss_pi = 0.0     # 最近一次 actor 步的策略损失（非 actor 步沿用，供日志）
        self._last_loss_fire = 0.0   # 最近一次开火步的 BCE 损失（同上）

        self.update_count = 0

    # ------------------------------------------------------------------ 数据写入
    def push_stacked(self, stacked_trans):
        self.buffer.push_stacked(stacked_trans)

    def push_fire_records(self, records):
        self.fire_buffer.extend(records)

    # ------------------------------------------------------------------ 内部量
    def _soft_value_terms(self, out, alpha_I, alpha_D, alpha_J):
        """给定 forward_sac 输出，返回 (ΣπQmin 所需 qmin, 熵加权和)（式 32 目标口径）。
        alpha_J 为 per-Ñ 温度向量 (Ne+1,)，按存活敌机数取值；
        [PureTDM·2026-12-16] 熵项直接相加（不再按组概率加权）：
        αJ·H_J（联合）+ αI·H_I（元动作条件熵）+ αD·H_D（目标熵）。"""
        qmin = torch.min(out['q1'], out['q2'])
        n_surv = out['enm_mask'].sum(-1).long()                    # (B,)
        alpha_J_n = alpha_J[n_surv]                                # (B,)
        ent = alpha_J_n * out['H_J'] + alpha_I * out['H_I'] + alpha_D * out['H_D']
        return qmin, ent

    # ------------------------------------------------------------------ 主更新
    def update(self, batch: Any = None, n_updates=1) -> UpdateResult:
        """执行 n_updates 次梯度更新；batch 参数仅为抽象接口兼容（数据来自内部回放池）。
        末端门控：回放池不满一批、或末端转移（terminated / dead / truncated）不足 min_terminal_samples 时不更新。"""
        if len(self.buffer) < self.batch_size or self.buffer.n_ended < self.min_terminal_samples:
            return UpdateResult({})
        metrics_acc = {}
        metrics_cnt = {}   # 各标量指标的有效计数（NaN 不计入，避免全禁火批次污染均值）
        n_done = 0
        for _ in range(int(n_updates)):
            if len(self.buffer) < self.batch_size:
                break
            m = self._update_once()
            n_done += 1
            for k, v in m.items():
                if isinstance(v, (int, float)):
                    if isinstance(v, float) and not np.isfinite(v):
                        continue   # 例如 fire_prob_max/min：本批全被禁火时无有效值
                    metrics_acc[k] = metrics_acc.get(k, 0.0) + v
                    metrics_cnt[k] = metrics_cnt.get(k, 0) + 1
                else:
                    metrics_acc[k] = v  # 非标量指标（如 alpha_J_each 列表）取最近一次
        if n_done == 0:
            return UpdateResult({})
        return UpdateResult({k: (v / metrics_cnt.get(k, n_done) if isinstance(v, (int, float)) else v)
                             for k, v in metrics_acc.items()})

    def _update_once(self):
        device = self.device
        ac, ac_t = self.ac, self.ac_target

        # ---------------- 采样 D_BFM ----------------
        trans = self.buffer.sample(self.batch_size)
        obs = _stack_field([t['obs'] for t in trans])
        next_obs = _stack_field([t['next_obs'] for t in trans])
        flat_idx = torch.as_tensor(np.array([t['action']['flat_idx'] for t in trans]),
                                   dtype=torch.long, device=device)
        # [去开火维·2026-12-09] 论文式(23) 的 Q 只覆盖 A_BFM：索引退化为机动 flat_idx，
        # fire_bit 不再参与 TD（开火仍由下方 Lf/BCE 与本步奖励体现）
        joint_idx = flat_idx
        reward = torch.as_tensor(np.array([t['reward'] for t in trans], dtype=np.float32),
                                 dtype=torch.float32, device=device)
        terminated = torch.as_tensor(np.array([t['terminated'] for t in trans], dtype=np.float32),
                                     dtype=torch.float32, device=device)
        active = torch.as_tensor(np.array([t['active_mask'] for t in trans], dtype=np.float32),
                                 dtype=torch.float32, device=device)
        # [命名修正·2026-12-22] 'dead' = 该机本步阵亡（与回合级 'terminated' 分开）：
        # 既用于切断该行 bootstrap，也用于直接观测"−10 死亡目标有没有被 Q 学到"。
        # 旧回放池只有 'died_now'（等价语义），按 False 兜底。
        dead = torch.as_tensor(np.array([bool(t.get('dead', t.get('died_now', False))) for t in trans],
                                        dtype=np.float32),
                               dtype=torch.float32, device=device)
        act_sum = active.sum().clamp(min=1.0)

        alpha_I = self.log_alpha_I.exp().detach()
        alpha_D = self.log_alpha_D.exp().detach()
        alpha_J = self.log_alpha_J.exp().detach()

        # ---------------- 在线/目标网络前向 ----------------
        # [修复2·2026-12-17] 非对称 actor-critic：Q 用全状态（privileged）观测，
        # actor 仍用 POMDP 观测；缺失 'state' 键时退化为同源观测（兼容旧回放池）。
        critic_obs = obs.get('state')
        critic_masks = obs.get('state_mask')
        out = ac.forward_sac(obs['agent_input'], obs['mask_input'], obs['rule_input'],
                             critic_inputs=critic_obs, critic_mask_inputs=critic_masks)
        with torch.no_grad():
            out_t = ac_t.forward_sac(next_obs['agent_input'], next_obs['mask_input'],
                                     next_obs['rule_input'],
                                     critic_inputs=next_obs.get('state'),
                                     critic_mask_inputs=next_obs.get('state_mask'))

        # 开火概率统计（仅记录、无梯度）：[口径对齐·2026-12-18] 改为与 MAPPO 的
        # ActorWithHANATTNPureTDM.evaluate_actions 完全相同的取样集合——所有"开火门控放行"的
        # (样本, 敌机) 槽位，最多 B×Ne 个；不再取每样本 argmax 敌机（那会把 min 系统抬高、
        # max 系统压低，与 MAPPO 不可比）。无有效样本时记 NaN。
        with torch.no_grad():
            fire_prob = torch.sigmoid(out['fire_logits'])       # (B, Ne) 已按 fire_gate 掩码
            allowed = out['fire_gate']                          # (B, Ne) 逐(样本,敌机)布尔
            if allowed.any():
                v = fire_prob[allowed]
                fire_prob_max = float(v.max().cpu())
                fire_prob_min = float(v.min().cpu())
                fire_prob_mean = float(v.mean().cpu())
                fire_prob_std = float(v.std(unbiased=False).cpu())
            else:
                fire_prob_max = float('nan')
                fire_prob_min = float('nan')
                fire_prob_mean = float('nan')
                fire_prob_std = float('nan')

        # ---------------- [诊断·2026-12-17] 终止行诊断 ----------------
        # 修复4 的金标准：
        #   q_died      → "本步阵亡"行的 Q(s,a) 应从 0 逐步逼近 −10（DIE 事件）；
        #   q_term_alive→ 回合末仍存活行的 Q(s,a)，应逼近 +10（胜）/ −10（负）/ 0（平）；
        #   died_row_ratio → 阵亡行在可训练样本中的占比（长期≈0 说明这些行没真正进 batch）。
        with torch.no_grad():
            qdiag = torch.min(out['q1'].gather(1, joint_idx.unsqueeze(1)).squeeze(1),
                              out['q2'].gather(1, joint_idx.unsqueeze(1)).squeeze(1))
            w_died = dead * active
            w_term_alive = terminated * (1.0 - dead) * active
            n_died = float(w_died.sum().cpu())
            n_term_alive = float(w_term_alive.sum().cpu())
            died_row_ratio = n_died / float(act_sum.cpu())
            q_died = float((qdiag * w_died).sum().cpu()) / n_died if n_died > 0 else float('nan')
            q_term_alive = float((qdiag * w_term_alive).sum().cpu()) / n_term_alive \
                if n_term_alive > 0 else float('nan')

        # ---------------- 双 Q 的 TD 损失（式 31-33） ----------------
        with torch.no_grad():
            qmin_t, ent_t = self._soft_value_terms(out_t, alpha_I, alpha_D, alpha_J)
            V_t = (out_t['pi_joint'] * qmin_t).sum(-1) + ent_t
            # 逐机阵亡行不 bootstrap（否则会拿死机占位观测的 V 自举）；截断帧照常 bootstrap
            y = reward + self.gamma * (1.0 - terminated) * (1.0 - dead) * V_t

        q1_taken = out['q1'].gather(1, joint_idx.unsqueeze(1)).squeeze(1)
        q2_taken = out['q2'].gather(1, joint_idx.unsqueeze(1)).squeeze(1)
        LQ1 = (((q1_taken - y) ** 2) * active).sum() / act_sum
        LQ2 = (((q2_taken - y) ** 2) * active).sum() / act_sum

        # ---------------- critic 步（每次更新都做）：双 Q 反传（式 31-33） ----------------
        # 更新节奏对齐 PPO 等效总更新次数后，Q 每次更新都反传；
        # 策略/温度/开火按下面的节奏降频（critic:actor ≥ 5:1 的 delayed policy update）。
        self.critic_optimizer.zero_grad()
        (LQ1 + LQ2).backward()
        torch.nn.utils.clip_grad_norm_(self.ac.critic_parameters(), self.max_grad_norm)
        self.critic_optimizer.step()

        n_surv_now = out['enm_mask'].sum(-1).long()               # (B,)
        # 指标用 Q 均值：反传后计算图已释放，这里只读数值
        with torch.no_grad():
            qmin_metric, _ = self._soft_value_terms(out, alpha_I, alpha_D, alpha_J)

        # ---------------- actor 步（每 actor_update_every 次更新做一次） ----------------
        # 策略损失（式 34：−J；熵项不加组概率权重）
        # Q 反传已释放计算图，这里对同一批数据重新前向一次，供策略/温度反传使用。
        if (self.update_count + 1) % self.actor_update_every == 0:
            # [A方案] 火控不进 RL：开火概率 detach，Lpi 只更新机动骨干与 TIM/TDM 头
            out_pi = ac.forward_sac(obs['agent_input'], obs['mask_input'], obs['rule_input'],
                                    detach_fire=True,
                                    critic_inputs=critic_obs, critic_mask_inputs=critic_masks)
            qmin, _ = self._soft_value_terms(out_pi, alpha_I, alpha_D, alpha_J)
            qmin = qmin.detach()   # actor/critic 分步更新：策略梯度不回传进 critic
            n_surv_pi = out_pi['enm_mask'].sum(-1).long()
            # [PureTDM] 联合熵 + 元动作条件熵 + 目标熵（与 _soft_value_terms 同口径）
            ent_pi = alpha_J[n_surv_pi] * out_pi['H_J'] + alpha_I * out_pi['H_I'] \
                + alpha_D * out_pi['H_D']
            Lpi = (-((out_pi['pi_joint'] * qmin).sum(-1) + ent_pi) * active).sum() / act_sum

            self.actor_optimizer.zero_grad()
            Lpi.backward()
            torch.nn.utils.clip_grad_norm_(self.ac.actor_parameters(), self.max_grad_norm)
            self.actor_optimizer.step()
            self._last_loss_pi = float(Lpi.detach().cpu())

            # ---------------- 温度更新（式 36-38，熵全部 detach；与 actor 同步） ----------------
            # 式(36)：TIM 熵用全部样本；式(37)：TDM 熵只统计 Ñ>0 的样本；
            # 式(38)：联合熵按存活敌机数 Ñ 分桶，每桶独立温度，期望值查 B_J_table（式 48 的 ξ 口径）
            L_alpha_I = (self.log_alpha_I * ((out_pi['H_I'] - self.B_I) * active).detach().sum() / act_sum)
            surv = out_pi['enm_mask'].any(-1).to(torch.float32)          # Ñ>0 过滤
            n_surv_cnt = out_pi['enm_mask'].sum(-1).to(torch.float32)    # 每样本存活敌机数
            # [PureTDM] 目标熵的目标值随 Ñ 变化：ḄD(Ñ) = kD·log(Ñ)（Ñ=0 的样本已被 surv 过滤）
            B_D_n = self.kD * torch.log(n_surv_cnt.clamp(min=1.0))
            n_surv = (surv * active).sum().clamp(min=1.0)
            L_alpha_D = (self.log_alpha_D * ((out_pi['H_D'] - B_D_n) * active * surv).detach().sum() / n_surv)
            laj_terms = []
            for n in range(self.enm_num + 1):
                mask_n = ((n_surv_now == n).to(torch.float32) * active)
                if mask_n.sum().item() > 0:
                    laj_terms.append(self.log_alpha_J[n]
                                     * ((out_pi['H_J'] - self.B_J_table[n]) * mask_n).detach().sum()
                                     / mask_n.sum())
            L_alpha_J = torch.stack(laj_terms).sum()
            alpha_loss = L_alpha_I + L_alpha_D + L_alpha_J
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            with torch.no_grad():
                self.log_alpha_I.clamp_(min=float(np.log(self.alpha_min)))
                self.log_alpha_D.clamp_(min=float(np.log(self.alpha_min)))
                self.log_alpha_J.clamp_(min=float(np.log(self.alpha_min)))

        # ---------------- 开火监督 Lf（式 28，只更新独立 fire_head；每 fire_update_every 次做一次） ----------------
        if (self.update_count + 1) % self.fire_update_every == 0 \
                and len(self.fire_buffer) >= self.fire_min_samples:
            fire_batch = random.sample(list(self.fire_buffer),
                                       min(self.fire_batch_size, len(self.fire_buffer)))
            fire_obs = _stack_field([r['fire_obs'] for r in fire_batch])
            fire_idx = np.array([r['enm_idx'] for r in fire_batch])
            fire_hit = np.array([r['hit_record'] for r in fire_batch], dtype=np.float32)
            Lf = self.ac.evaluate_fire(fire_obs, fire_idx, fire_hit)
            self.fire_optimizer.zero_grad()
            Lf.backward()
            torch.nn.utils.clip_grad_norm_(self.ac.fire_parameters(), self.max_grad_norm)
            self.fire_optimizer.step()
            self._last_loss_fire = float(Lf.detach().cpu())

        # ---------------- 目标网络软更新（式 39） ----------------
        with torch.no_grad():
            for p, tp in zip(self.ac.parameters(), self.ac_target.parameters()):
                tp.mul_(1 - self.tau).add_(p, alpha=self.tau)

        self.update_count += 1
        return {
            'loss_q': float((LQ1 + LQ2).detach().cpu()),
            'loss_pi': self._last_loss_pi,
            'loss_fire': self._last_loss_fire,
            'H_J': float(out['H_J'].mean().detach().cpu()),
            'H_I': float(out['H_I'].mean().detach().cpu()),
            'H_D': float(out['H_D'].mean().detach().cpu()),
            'alpha_I': float(alpha_I), 'alpha_D': float(alpha_D),
            'alpha_J': float(alpha_J.mean()), 'alpha_J_each': [float(a) for a in alpha_J],
            'B_J': float(np.mean([self.B_J_table[n] for n in n_surv_now.tolist()])),
            'q_mean': float(qmin_metric.mean().detach().cpu()),
            'fire_buffer': float(len(self.fire_buffer)),
            'fire_prob_max': fire_prob_max,
            'fire_prob_min': fire_prob_min,
            'fire_prob_mean': fire_prob_mean,
            'fire_prob_std': fire_prob_std,
            'replay_size': float(len(self.buffer)),
            'buffer_ended': float(self.buffer.n_ended),
            # [诊断·2026-12-17] 终止行诊断（无终止样本时为 NaN，聚合时自动跳过）
            'died_row_ratio': died_row_ratio,
            'q_died': q_died,
            'q_term_alive': q_term_alive,
        }

    # ------------------------------------------------------------------ 存取（断点续训）
    def state_dict(self):
        return {
            'ac': self.ac.state_dict(),
            'ac_target': self.ac_target.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'alpha_optimizer': self.alpha_optimizer.state_dict(),
            # [续训·2026-11-20] 补 fire_optimizer：此前缺失会让 BCE 头的 Adam 动量在续训时丢失
            'fire_optimizer': self.fire_optimizer.state_dict(),
            'log_alpha_I': float(self.log_alpha_I.detach().cpu()),
            'log_alpha_D': float(self.log_alpha_D.detach().cpu()),
            'log_alpha_J': [float(a) for a in self.log_alpha_J.detach().cpu()],
            'update_count': self.update_count,
            # [续训·2026-11-20] 记录影响权重/目标的超参，续训时据此校验一致性
            'hyper': {
                'gamma': float(self.gamma), 'tau': float(self.tau),
                'batch_size': int(self.batch_size), 'buffer_size': int(self.buffer.capacity),
                'alpha_min': float(self.alpha_min),
                'B_I': float(self.B_I), 'kD': float(self.kD),
            },
        }

    def load_state_dict(self, state):
        self.ac.load_state_dict(state['ac'])
        self.ac_target.load_state_dict(state['ac_target'])
        self.critic_optimizer.load_state_dict(state['critic_optimizer'])
        self.actor_optimizer.load_state_dict(state['actor_optimizer'])
        self.alpha_optimizer.load_state_dict(state['alpha_optimizer'])
        # [续训·2026-11-20] fire_optimizer 为后加字段，旧 checkpoint 无此项时跳过
        if state.get('fire_optimizer') is not None:
            self.fire_optimizer.load_state_dict(state['fire_optimizer'])
        # [续训·2026-12-08] log_alpha 构造时是 float64（np.log → np.float64），但 state_dict 存盘时
        # 转成了 Python float；torch.tensor(float) 默认 float32，会让参数变 float32 而 alpha_optimizer
        # 的 exp_avg 仍是 float64，导致 alpha_optimizer.step() 在 lerp_ 处报 dtype 不匹配。
        # 这里强制对齐到参数自身的 dtype（float64）。
        self.log_alpha_I.data = torch.tensor(state['log_alpha_I'],
                                             dtype=self.log_alpha_I.dtype, device=self.device)
        self.log_alpha_D.data = torch.tensor(state['log_alpha_D'],
                                             dtype=self.log_alpha_D.dtype, device=self.device)
        self.log_alpha_J.data = torch.tensor(state['log_alpha_J'],
                                             dtype=self.log_alpha_J.dtype, device=self.device)
        self.update_count = state.get('update_count', 0)

    # [续训·2026-11-20] 回放池持久化：避免续训后空池让末端门控长期关闭、却仍产出 checkpoint
    def buffer_state_dict(self):
        b = self.buffer
        return {'storage': list(b.storage), 'pos': int(b.pos),
                'capacity': int(b.capacity),
                'n_terminated': int(b.n_terminated), 'n_truncated': int(b.n_truncated)}

    def load_buffer_state_dict(self, state):
        b = self.buffer
        b.storage = list(state['storage'])
        b.pos = int(state['pos'])
        b.n_terminated = int(state.get('n_terminated', 0))
        b.n_truncated = int(state.get('n_truncated', 0))
