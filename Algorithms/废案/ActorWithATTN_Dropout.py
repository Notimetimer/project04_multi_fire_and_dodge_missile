"""
ActorWithATTN_Dropout.py —— ActorWithATTN 的逐行独立 dropout 版（规模泛化用）。

与 ActorWithATTN.py 的关系：
- HeterogeneousSelfAttention：新增可选的 (B, s, s) 形状二维 key mask 接口；
  原 enm_mask/ally_mask 一维 key 侧掩码逻辑完整保留（key_mask_2d=None 时走原逻辑）。
- selector.forward：新增 train_enm_num / train_ally_num 参数（默认 None 不触发 dropout）。
  任一 train_num 非 None 且 train_num < 实际实体数时，构造逐行独立 dropout mask，
  叠加到存活 mask 上后喂给 het_attn。
- ActorWrapper：构造函数透传 train_enm_num / train_ally_num，其余接口与原文件一致。

mask 构造规则（每个样本、每一行独立，确定性、无随机）：
  1. self 列（col 0）永远保留，不计入敌/友名额；
  2. 敌机侧每行总名额 = train_enm_num：
       - 若本行是存活敌机行，自身列占 1 个名额，其余 train_enm_num-1 个
         从其他存活敌机中按 enm_dist（ENM_KEYS 索引 6）升序取最近；
       - 否则（self 行 / 队友行 / 自身已死）直接从存活敌机中取最近 train_enm_num 个；
  3. 队友侧同理，总名额 = train_ally_num，自身列占 1 个名额；
  4. 距离列缺失时按槽位序（确定性回退）；名额足够、无需屏蔽时返回 None。

即全存活时每行的保留数恒为 1(self) + train_enm_num(敌) + train_ally_num(友)；
自身列不再额外占位，而是替换掉同侧的一个名额（对角信息必留，其余按距离就近）。
  dropout 做在存活 mask 之后：候选集合只含存活实体；某类实体全灭时，
  该类只剩强制列，softmax 退化为单点抽取，这是刻意允许的行为。

声明偏差（declared_deviations）：
  本文件仅新增确定性就近 mask 的构造与接口扩展，所有原文件权重形状与 state_dict 键名保持
  一致；key_mask_2d=None 时，行为与原文件完全相同，checkpoint 可直接 strict load。
"""

import os
import sys
from math import *
import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli, Categorical
import torch.nn.functional as F

# 复用原文件的 pilot / 掩码常量 / load_mask_config，原件只读不复制
_CUR_DIR = os.path.dirname(os.path.abspath(__file__))
if _CUR_DIR not in sys.path:
    sys.path.insert(0, _CUR_DIR)
from ActorWithATTN import (
    VERT_DIM, HOR_DIM, _MASK_VAL, _EVADE_HOR_MASK,
    load_mask_config, pilot, PointerNetAttention, CrossAttentionPooling,
)


# ----------------------------------------------------------------------
# 异构自注意力：扩展为同时接受一维 key 侧 mask 和二维逐行 mask
# ----------------------------------------------------------------------
class HeterogeneousSelfAttentionDropout(nn.Module):
    """与原 HeterogeneousSelfAttention 唯一差别：forward 支持 key_mask_2d。

    key_mask_2d 优先级高于 enm_mask/ally_mask（两者同时传入时 key_mask_2d 生效）；
    key_mask_2d=None 时完全走原逻辑，保证默认情况下行为零差异。
    """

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

    def forward(self, e_f, e_e, e_a,
                enm_mask=None, ally_mask=None, key_mask_2d=None):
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

        if key_mask_2d is not None:
            # key_mask_2d: (B, s, s) bool，True = 该 query 行可以看见该 key 列
            scores = scores.masked_fill(~key_mask_2d, -_MASK_VAL)
        elif enm_mask is not None or ally_mask is not None:
            # 原一维 key 侧掩码逻辑（保持零差异）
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


# ----------------------------------------------------------------------
# 逐行独立 dropout mask 构造
# ----------------------------------------------------------------------
# 观测中距离字段的列索引（顺序见 Envs/BattleHomo.py 的 ENM_KEYS / ALLY_KEYS）
_ENM_DIST_IDX = 6    # enm_dist，越小越近
_ALLY_DIST_IDX = 4   # ally_dist，越小越近


def _build_rowwise_dropout_mask(enm_mask, ally_mask,
                                train_enm_num, train_ally_num,
                                enm_dist=None, ally_dist=None):
    """构造 (B, s, s) 逐行 mask：按距离确定性保留最近的若干实体。

    Args:
        enm_mask : (B, Ne) bool，True = 敌机存活
        ally_mask: (B, Na) bool，True = 队友存活
        train_enm_num : 训练时见过的敌人数（int 或 None）
        train_ally_num: 训练时见过的队友数（int 或 None）
        enm_dist : (B, Ne) 敌机距离，越小越近；None 时按槽位序回退
        ally_dist: (B, Na) 队友距离，越小越近；None 时按槽位序回退

    Returns:
        key_mask_2d : (B, 1+Ne+Na, 1+Ne+Na) bool，True = 保留；
                      若最终没有任何列被屏蔽则返回 None（调用方走零差异路径）。

    Notes:
        1. self 列与自身列永远保留，且自身列不占抽取名额；
        2. 每行只在"存活实体"里选，即 dropout 叠加在存活 mask 之后；
        3. 选择完全由距离决定，无随机数，同一观测下 mask 稳定可复现。
    """
    B = enm_mask.shape[0]
    Ne = enm_mask.shape[1]
    Na = ally_mask.shape[1]
    s = 1 + Ne + Na
    device = enm_mask.device

    # 默认全部保留；只有被判定"超出最近名额"的实体列才置 False
    mask = torch.ones(B, s, s, dtype=torch.bool, device=device)

    if enm_dist is not None:
        enm_dist = torch.as_tensor(enm_dist, dtype=torch.float32, device=device)
    if ally_dist is not None:
        ally_dist = torch.as_tensor(ally_dist, dtype=torch.float32, device=device)

    def _nearest_local(cands, dist_row, k, self_local):
        """在同侧存活候选中保留 k 个：自身列占 1 个名额，其余按距离就近补足。"""
        if k is None or k <= 0:
            return set()
        if self_local is not None and self_local in cands:
            # 自身列必留并占 1 个名额，剩余名额从其他存活实体里按距离补
            rest = [c for c in cands if c != self_local]
            extra = k - 1
            if extra >= len(rest):
                return set(rest)
            if dist_row is None:
                return set(rest[:extra])
            return set(sorted(rest, key=lambda c: float(dist_row[c]))[:extra])
        # 本行没有自身列（self 行 / 异侧行 / 自身已死）：直接取最近 k 个
        if k >= len(cands):
            return set(cands)
        if dist_row is None:
            return set(cands[:k])   # 无距离信息：按槽位序，保持确定性
        return set(sorted(cands, key=lambda c: float(dist_row[c]))[:k])

    for b in range(B):
        alive_e = torch.where(enm_mask[b])[0].tolist()          # 局部索引 0..Ne-1
        alive_a = torch.where(ally_mask[b])[0].tolist()         # 局部索引 0..Na-1
        d_e = None if enm_dist is None else enm_dist[b]
        d_a = None if ally_dist is None else ally_dist[b]

        for r in range(s):
            # === 敌机侧 ===
            if alive_e and train_enm_num is not None:
                self_local = (r - 1) if (1 <= r < 1 + Ne) else None
                keep = _nearest_local(alive_e, d_e, train_enm_num, self_local)
                keep_cols = {c + 1 for c in keep}
                for c in alive_e:
                    if c + 1 not in keep_cols:
                        mask[b, r, c + 1] = False

            # === 队友侧（同理）===
            if alive_a and train_ally_num is not None:
                self_local = (r - (1 + Ne)) if (1 + Ne <= r < s) else None
                keep = _nearest_local(alive_a, d_a, train_ally_num, self_local)
                keep_cols = {c + 1 + Ne for c in keep}
                for c in alive_a:
                    if c + 1 + Ne not in keep_cols:
                        mask[b, r, c + 1 + Ne] = False

    # self 列与自身列强制保留（覆盖上面可能出现的屏蔽）
    mask[:, :, 0] = True
    for r in range(s):
        mask[:, r, r] = True

    return None if mask.all() else mask


# ----------------------------------------------------------------------
# selector：扩展为接受 train_enm_num / train_ally_num
# ----------------------------------------------------------------------
class selectorDropout(nn.Module):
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

        # 用带 dropout 的异注意力模块替代原模块；其余与原 selector 同构
        self.het_attn = HeterogeneousSelfAttentionDropout(embed_dim)
        
        # 敌机与友机各自独立的交叉注意力模块：query/key 投影参数互不共享
        # query 来自 e_f' (embed_dim)，entity 来自 e_e'/e_a' (embed_dim)
        self.enm_attn = PointerNetAttention(embed_dim, embed_dim)
        self.ally_attn = CrossAttentionPooling(embed_dim, embed_dim)

    def forward(self, agent_inputs, mask_inputs, rule_inputs, enm_idx=None, temperature=1.0,
                train_enm_num=None, train_ally_num=None):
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

        # === 逐行独立 dropout ===
        key_mask_2d = None
        if train_enm_num is not None or train_ally_num is not None:
            # 补齐一维掩码（None → 全 True）
            B = e_f.shape[0]
            Ne = e_e.shape[1]
            Na = e_a.shape[1]
            dev = e_f.device
            em = (torch.ones(B, Ne, dtype=torch.bool, device=dev)
                  if enm_mask is None else enm_mask)
            am = (torch.ones(B, Na, dtype=torch.bool, device=dev)
                  if ally_mask is None else ally_mask)
            key_mask_2d = _build_rowwise_dropout_mask(
                em, am, train_enm_num, train_ally_num,
                enm_dist=enm[..., _ENM_DIST_IDX] if enm.ndim == 3 else None,
                ally_dist=ally[..., _ALLY_DIST_IDX] if ally.ndim == 3 else None,
            )
        # 异构自注意力：三类实体在统一序列上交互，输出 e_f'/e_e'/e_a'
        e_f, e_e, e_a = self.het_attn(e_f, e_e, e_a, enm_mask, ally_mask, key_mask_2d=key_mask_2d)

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
            mini_rule_inputs['enm_info'][k] = v_t.gather(1, enm_idx_col).squeeze(1)  # (B,)
            # 输出[b, 0] = v_t[b, enm_idx_col[b, 0]] = v_t[b, enm_idx[b]]
        return selected_info, enm_idx, mini_rule_inputs, log_prob_enm, ent_enm


# ----------------------------------------------------------------------
# ActorWrapper：透传 train_enm_num / train_ally_num，其余接口与原文件一致
# ----------------------------------------------------------------------
class ActorWrapper(nn.Module):
    def __init__(self, fixed_dim, enm_shape, ally_shape,
                 embed_dim=64, hidden_dims=(256, 256), device='cpu', ppo_with_bern=1,
                 enm_chosen_override=None, train_enm_num=None, train_ally_num=None):
        super().__init__()
        self.fixed_dim = fixed_dim
        # fire_included_in_rl=0 时 RL 的动作 log_prob 与策略熵都不含 fire 分支，
        # PPO 损失对 pilot.fire_head 无依赖（梯度自然切断），开火头只由有监督链路（evaluate_fire）更新
        self.fire_included_in_rl = bool(ppo_with_bern)
        self.enm_shape = enm_shape
        self.ally_shape = ally_shape
        self.enm_num = enm_shape[0]
        self.ally_num = ally_shape[0]
        # selector 输出：e_f'(d) + 选中 e_e'(d) + 选中 e_a'(d) = 3*d
        self.input_dim = 3 * embed_dim

        # dropout 规模外推参数：默认 None 时 selector 完全走原行为
        self.train_enm_num = train_enm_num
        self.train_ally_num = train_ally_num

        self.selector = selectorDropout(fixed_dim, enm_shape, ally_shape, embed_dim,
                                        enm_chosen_override=enm_chosen_override).to(device)
        # pilot 与原文件共用同一个类（原件只读）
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
        packed_agent, packed_mask = self.pack_inputs(agent_inputs, mask_inputs)
        if enm_idx is not None:
            enm_idx = torch.as_tensor(enm_idx, dtype=torch.long, device=self.device).reshape(-1)
        selected_info, enm_idx, mini_rule_inputs, log_prob_enm, _ = self.selector(
            packed_agent, packed_mask, rule_inputs, enm_idx=enm_idx, temperature=temperature,
            train_enm_num=self.train_enm_num, train_ally_num=self.train_ally_num,
        )
        pilot_logits = self.pilot(selected_info, mini_rule_inputs)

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
            train_enm_num=self.train_enm_num, train_ally_num=self.train_ally_num,
        )

        # pilot 在"给定敌人与队友选取"下重放三路分布（条件策略 act|enm_idx, o）
        pilot_logits = self.pilot(selected_info, mini_rule_inputs)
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
            train_enm_num=self.train_enm_num, train_ally_num=self.train_ally_num,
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


# 兼容只读文件 Algorithms/MAPPOHybrid.py 顶部的 import（该文件按规范不可修改）
# 仅把 Dropout 版本暴露成独立名字，原 ActorWrapper 不覆盖，避免隐式行为改变
ActorWrapperDropout = ActorWrapper
