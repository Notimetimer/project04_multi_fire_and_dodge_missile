# 核对记录：HanSAC 与 MAPPO_HANATTN 行为差异（"懦夫策略"归因）

- 记录时间：2026-12-22 22:11
- 代码版本：`main` @ `217b448bcd8b1e8e7c4bcfb818288e7d93b16ead`（2026-12-22 20:55:54 +0800）
- 工作区状态：**非干净**（`git status` 有 8 个已修改文件与 4 个未跟踪文件，主要是 `Algorithms/HANSACHybrid.py`、
  `Algorithms/HanWrapper.py`、`Algorithms/MAPPOHybrid.py`、`TrainAndTests/Combats/CombatHanSAC_parall_homo.py`、
  `TrainAndTests/Combats/多机空战同构训练HANSAC.py`）。本记录的所有结论都以**工作区内容**为准，不对应任何已提交快照。
- 目的：固定"为什么 MAPPO_HANATTN 能前压开火、HanSAC 变成绕圈懦夫"的归因结论，并留下可复核的数值证据，
  避免下次从零读码、重复同样的误判。

---

## 1. 核对方法（可复现）

按数据流而不是按结构相似度核对，顺序如下：

1. **对齐两侧 actor**：`Algorithms/ActorWithHANATTNPureTDM.py` vs `Algorithms/HanWrapper.py`，逐模块比较
   encoder 层数、Q/K/V 头、`_encode_flat`、`_fire_target`、`_warning_delta`/`_banzai_hit` 掩码、`evaluate_actions` 的熵构成。
2. **读 master 侧转移构造**：`TrainAndTests/Combats/CombatHanSAC_parall_homo.py:1014-1044`，逐字段追问
   "这个值是哪一刻的快照"。
3. **读 update 里掩码乘在哪**：`Algorithms/HANSACHybrid.py:339-357`、`372-411`。
4. **用 tfevents 数值核对**（不靠结构推断）：

```bash
cd d:/3_Machine_Learning_in_Python/project04_multi_fire_and_dodge_missile
python -c "
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator as E
import glob
f = sorted(glob.glob('logs/combat/<RUN_DIR>/events.out.tfevents.*'))[-1]
ea = E(f, size_guidance={'scalars': 0}); ea.Reload()
for t in ea.Tags()['scalars']:
    s = ea.Scalars(t)
    print(t, '| last', round(s[-1].value, 4), '@', s[-1].step)
"
```

> 没有写任何中间脚本落盘，也没有读取任何"既有经验记录"——本记录是第一次把结论落盘。

---

## 2. 已确认的错误与修正状态

| 编号 | 错误 | 现状 | 代码位置 |
|---|---|---|---|
| E1 | `active_mask` 取的是**决策后**存活（`alive_after`），导致阵亡那一行（带 −10）被整条剔除出 Q 损失 | **已修复**（`修复4`）：`active_masks` 改用决策时刻快照 `alive_before` | `CombatHanSAC_parall_homo.py:228-231`（快照）、`1019-1039`（组装） |
| E2 | Q/critic 只用 POMDP 观测，与 actor 同源，预测的却是不可观测事件（导弹在飞/锁定/入 4km） | **已修复**（`修复2`）：`obs`/`next_obs` 增加 `state`/`state_mask`（`reward_fn=1` 全状态），`forward_sac` 用其作为 `critic_inputs` | `CombatHanSAC_parall_homo.py:145-159`、`325-335`；`HANSACHybrid.py:300-310` |
| E3 | 口头结论"熵目标差三个数量级 / 等效动作数 8.2 vs 2.5 / 先压 α" | **错误，已更正**（见第 3、4 节） | — |
| E4 | 同一个 `terminated` 既表示**回合级终结**又表示**本步阵亡**（二者被 OR 进同一键），诊断与损失共用一词 | **已修复**（`命名修正·2026-12-22`）：拆成 `terminated`（回合级）与 `dead`（逐机阵亡），TD 目标改按 `(1−terminated)(1−dead)` 切断 bootstrap；末端门控计数仍按"二者之一"以保持旧节奏 | `CombatHanSAC_parall_homo.py:1019-1039`；`HANSACHybrid.py:28-46`、`121-133`、`289-296`、`345-359` |

续训兼容：`replay_buffer.pt` 里的旧转移没有 `dead` 键、且 `terminated` 已含阵亡。
`HANSACHybrid` 用 `t.get('dead', t.get('died_now', False))` 兜底，两种口径下 `(1−terminated)(1−dead)`
对同一行给出相同结果，因此**不需要拒绝旧池、也不需要重训**。

验证记录（本次实际执行）：
- `python -m py_compile Algorithms/HANSACHybrid.py TrainAndTests/Combats/CombatHanSAC_parall_homo.py` → 通过。
- `ReplayBuffer.push_stacked` 冒烟测试：输入 `terminateds=0, deads=1`，落池后键为
  `['action','active_mask','dead','next_obs','obs','reward','terminated','truncated']`，
  `dead=1 / terminated=0 / n_terminated=1` —— 键映射与门控计数均符合预期。

---

## 3. 数值证据（实测，非推断）

**Run A：HanSAC** `logs/combat/HanSAC_homo_JPO_specR_1-run-20261217-215929`
（event 文件 `events.out.tfevents.1797516334.TXB760M.5476.0`，最后记录 460230 决策点）

| 指标 | 值 |
|---|---|
| `train/9 H_J` / `H_I` / `H_D` | 1.3303 / 0.8556 / 0.3448 |
| `train/9 B_J`（目标联合熵） | 1.1899 |
| `train/10 alpha_I` / `alpha_J` / `alpha_D` | 0.0188 / 0.0320 / 0.0017 |
| `train/16 q_died` | **−8.07** |
| `train/16 q_term_alive` | **+8.91** |
| `train/16 died_row_ratio` | 0.0039 |
| `train/12 max_fire_prob` / `min` / `mean` / `std` | 0.9323 / 0.0 / 0.0136 / 0.0866 |
| `train/7 loss_q` / `train/8 loss_pi` / `supervised_fire_loss` | 3.5737 / −6.1484 / 0.3975 |
| `behavior/fire_count_id2,3,4` | 1.093 / 1.072 / 1.072（每回合） |
| `behavior/hit_rate_id2,3,4` | 0.596 / 0.576 / 0.721 |
| `behavior/abs_threat_delta_psi_id2,3,4` | 97.1° / 98.1° / 99.7° |
| `behavior/out_of_bounds_rate` / `ammo_exhausted_rate` | 0.0 / 0.01~0.04 |
| `Elo/Main_Agent_Raw`；`Latest_vs_Rule_0/1/2/3` | 1371.55；+195.2 / +27.9 / **−34.1** / +65.7 |

**Run B：MAPPO_HANATTN** `logs/combat/4MAPPO_homo_HANATTN_SLA_1_PPO_fire_0_specR_1-run-20261215-121438`
（`events.out.tfevents.1797514295.TXB760M.37308.0`）

| 指标 | 值 |
|---|---|
| `train/9 entropy` | 首个记录点 2.167 @ 296574；最后 **0.900 @ 1003510**（共 211 点） |

读数口径（重要）：`tanh` 熵在 MAPPO 侧为 `Categorical(logits_flat_masked).entropy() + fire Bernoulli 熵`，
其中 `flat_idx = _encode_flat(vert, hor, enm)` **已把目标选择并进同一分布**
（`Algorithms/ActorWithHANATTNPureTDM.py:466-486`）。因此它与 HanSAC 的 `H_J`（联合熵）同口径，
**不能**与 `H_I`（仅元动作的边际熵）直接比较。

---

## 4. 由数值得出的三条更正

1. **熵差被夸大了**：联合熵 **1.33 vs 0.90**（差 0.43 nats，≈1.5 倍等效动作数），不是此前说的 2.10 vs 0.93（≈3.3 倍）。
2. **"熵奖励与密集奖励同量级"的机制判断要保留，但幅度要下调**：
   `α_I·H_I + α_D·H_D + α_J·H_J ≈ 0.0188×0.856 + 0.0017×0.345 + 0.032×1.330 ≈ 0.061`/决策步，
   对照 `DENSE_REWARD_WEIGHT=0.2`（`Envs/Tasks/ChooseStrategyEnv_terminate_and_reward.py:43`）约 30%，不是 50%+。
3. **"先压 α"是错的方向**。自动调温的工作就是把 `H_J` 拉到 `B_J`：实测 `H_J=1.33` 已贴住 `B_J=1.19`，
   且 `α` 已被压到 0.002~0.03（`alpha_D` 甚至贴底）。把 `alpha_min` 调小，调温器只会把 α 抬回去继续维持 `B_J`。
   **要降熵必须降目标熵本身**：`B_I = kI·ln(21)`、`B_D(Ñ) = kD·ln(Ñ)`
   （`Algorithms/HANSACHybrid.py:196-205`），即改 `kI/kD`（当前脚本 0.4/0.4）。
   `B_J=1.19` 明显低于 `kI=0.4` 推出的 `B_I=0.4·ln21=1.218` → 该 run 的 `kI` 与当前脚本不完全一致（见第 7 节）。

---

## 5. 仍然成立的差异（按可信度排序）

1. **目标熵锁**：`B_J≈1.19` 把策略定在"每步仍保留 ≈1.5 倍于 MAPPO 的动作可能性"的位置，
   其中 `H_D=0.34` 是**目标选择**的随机性（MAPPO 的目标选择已被并进 `flat` 联合分布并压到接近确定性）。
   4v4 下目标乱跳在观感上就是"不朝一个方向压"。
2. **1-step TD vs GAE**：MAPPO `γ=0.97, λ=0.985`（等效视界 ≈22.5 dp）；HanSAC `γ=0.97` 纯自举（视界 33 dp），
   中间要穿过一个 POMDP+非线性 Q 的目标网络，稀疏事件（+10 命中 / −10 阵亡）回传噪声更大。
3. **宽度**：`embed_dim` 默认 32（`Algorithms/HanWrapper.py:175`）vs 64（`Algorithms/ActorWithHANATTNPureTDM.py:154`），
   两者都未被训练脚本覆盖。

已**不再作为**差异的项：critic 是否 privileged（E2 已修）、阵亡 −10 是否进 Q（E1 已修）。

---

## 6. 顺序依赖但"当前恰好正确"的四处（潜在回归点）

| 编号 | 位置 | 现状为何正确 | 什么改动会静默打破它 |
|---|---|---|---|
| O1 | `CombatHanSAC_parall_homo.py:306-335`：`next_obs` 在奖励结算**之后**读取 | 结算首行 `update_entity_alives()`（`ChooseStrategyEnv_terminate_and_reward.py:40-41`）会置 `dead`，死机行 `next_obs` 是占位观测；因 `deads` 逐机切断 bootstrap，占位观测不被使用 | 只改 `active_masks` 不改 `deads`（或反之）——`active_masks`/`deads`/`next_obs` 三者是一套，必须成套改 |
| O2 | `CombatHanSAC_parall_homo.py:308-316`：`done` 在 `for id` 循环里被覆盖 | `done` 是**全局**量（`ChooseStrategyEnv_terminate_and_reward.py:139-156` 判全局存活数），覆盖无副作用 | 奖励函数改成逐机判定 `done` 后，`ep['done']` 会静默等于"最后一个 UAV 的返回值" |
| O3 | `:236` 每帧调用 `_read_obs_all()`，而 `base_obs` 会写 `ego.current_state/last_state`（`Envs/BattleHomo.py:1565-1574`） | 靠 `abs(self.t - ego.current_state['t']) > 0.5*dt_maneuver` 的时间戳保护才幂等 | 提高观测读取频率、把读取挪到 `env.step` 之后、或改 `t` 更新时机 → `last_state` 被污染，影响记忆外推输入 |
| O4 | `:226-234`：`last_reward` 按帧累加，`next_obs` 只在周期末取一次 | 当前 `dt_decide=dt_maneuver=2` → `action_cycle_multiplier=1`，每个 STEP 只有一帧，`frame>0` 分支不触发 | 一旦按论文改成 1 s 决策 / 2 s 机动（multiplier=2），中途 `done` 提前 `break` 会造成"奖励只覆盖部分帧、`next_obs` 已到周期末" |

结论：**"懦夫"的根因不是保存顺序**，而是掩码语义（E1）与 critic 观测（E2）；顺序问题只影响 O1~O4 的健壮性。

---

## 7. 可追溯性缺口（违反 `AGENTS.md` 第 2 条）

- `logs/combat/HanSAC_homo_JPO_specR_1-run-20261217-215929/` **没有** `run_config.json`、`trial_meta.json`、
  `status.json`、`stdout.log`，只有 checkpoint、tfevents、`test_vs_rules_*.csv`、`available_opps.json`。
  → 该 run 的 `kI/kD/alpha_min/embed_dim` **无法从产物反查**；本记录第 3 节的数值只能与该 run 的
  tfevents 对齐，超参只能间接推断（例如 `alpha_D=0.0017 < 0.02` 说明该 run 的 `alpha_min` 不是当前脚本的 0.02）。
- 对照：`4MAPPO_homo_HANATTN...run-20261215-121438/` 有 `run_config.json`、`trial_meta.json`、`status.json`、
  `stdout.log`、`declared_deviations.md`，符合规范。
- 因此：本记录的数值结论可复核，但**"是哪套超参跑出来的"不可复核**。后续凡进入结论的 run 必须补齐这 4 个文件。

---

## 8. 引用位置汇总

| 文件 | 行 |
|---|---|
| `TrainAndTests/Combats/CombatHanSAC_parall_homo.py` | 145-159（privileged 观测）、228-231（存活快照）、306-335（结算与 next_obs）、337-346（消息）、1019-1039（转移组装，含 E4 拆分）、1046-1048（lane_obs 滚动） |
| `Algorithms/HANSACHybrid.py` | 34-46（转移键语义，E4 拆分后）、199-208（熵目标）、287-298（取样与 dead 张量）、306-316（privileged 前向）、344-359（TD 与掩码）、377-416（actor/温度）、452-456（指标） |
| `Algorithms/ActorWithHANATTNPureTDM.py` | 154（embed_dim=64）、466-486（熵构成） |
| `Algorithms/HanWrapper.py` | 175（embed_dim=32） |
| `Algorithms/MAPPOHybrid.py` | 43-192（PPO 更新；`k_entropy` 由入口传 0.001） |
| `Envs/Tasks/ChooseStrategyEnv_terminate_and_reward.py` | 40-41（结算入口）、43-53（奖励权重）、139-156（胜负判定）、374-391（事件结算） |
| `Envs/BattleHomo.py` | 1558-1611（base_obs / pomdp 记忆 / state 快照） |
| `TrainAndTests/Combats/多机空战同构训练HANSAC.py` | 46-48（lr/alpha_min）、104（kI/kD） |

---

## 9. 追加：死后击杀奖励回传（2026-12-23）

> 本节取代第 2 节 E4 的语义定义与"续训兼容"结论。记录时仍为**工作区内容**，未对应已提交快照。

### 9.1 要解决的问题

E1/E4 修完后仍残留一个缺口：**"射击 → 自己阵亡 → 导弹命中敌机"这条链上的 +10 杀敌奖励进不了 Q**。

旧口径下：
- `deads` 只在阵亡那一帧为 1（瞬间量），死后各行 `deads=0`；
- 但死后各行 `active_mask=0`，Q 损失乘 `active` → **整条被排除**；
- 于是死后命中奖励既进不了本行 Q，也没有第二条通道回传死前（SAC 是一步 TD，无 GAE）。

这正是用户提出的"射击-死亡-杀敌"回传缺口。

### 9.2 三处改动

**(1) `deads` 从瞬间量改为状态位** —— `CombatHanSAC_parall_homo.py:1019-1038`

```python
'deads': int(not alive_after),   # 状态位：next_state 已死（非瞬间），死后每行持续为 1
```

`died_now` 变量删除；`alive_before` 只保留给 `active_masks`。
附带性质：`dead × active ≡ 本步阵亡瞬间` 在新语义下**依然成立**，因此 `q_died`、
`died_row_ratio` 的取样公式无需改动。

**(2) Q 回归不再乘 `active`** —— `HANSACHybrid.py:371-373`

```python
LQ1 = ((q1_taken - y) ** 2).mean()
LQ2 = ((q2_taken - y) ** 2).mean()
```

`mean` 即**全样本均值**（含死后行），不再使用 `act_sum`（若只对分子去 `active` 而保留
`active.sum()` 作分母，会按 `1/存活比例` 放大 Q 损失）。`active` 仍保留在 actor、α 等
"只对存活者有意义"的损失中。

**(3) `dead` 只切熵、不切 Q** —— `HANSACHybrid.py:358-362`

```python
y = reward + self.gamma * (1.0 - terminated) * (
    (out_t['pi_joint'] * qmin_t).sum(-1) + ent_t * (1.0 - dead))
```

`dead = not alive_after` 标记的正是 **next_state** 的死亡状态，因此用它切 `ent_t`（下一状态熵）
在时间上天然对齐。回合级 `terminated` 仍整体切断 bootstrap；截断帧照常 bootstrap。

### 9.3 公式自检（本次实际执行，非训练实测）

取 `γ=0.97`、`(π·qmin)=2.0`、`ent=0.5`：

| 行 | 新 y | 旧 y |
|---|---|---|
| 死前正常行 | +2.425 | +2.425（不变） |
| 本步阵亡行（r=−10） | **−8.060** | −10.000 |
| 死后行（击杀 +10） | **+11.940** | +10.000 |

验证命令：`python -m py_compile Algorithms/HANSACHybrid.py TrainAndTests/Combats/CombatHanSAC_parall_homo.py` → 通过；
另跑了上述三行的公式对照脚本确认语义。

### 9.4 对前文结论的更正

| 前文位置 | 原结论 | 现在的状态 |
|---|---|---|
| 第 2 节 E4 | "`dead` 只表示本步阵亡；TD 按 `(1−terminated)(1−dead)` 切断 bootstrap" | **作废**。`dead` 是状态位（`not alive_after`），只切熵；Q 的 TD 传播不再被它切断 |
| 第 2 节末"续训兼容" | "两种口径下结果相同，不需要拒绝旧池、不需要重训" | **作废**。旧池的 `died_now` 是瞬间语义，与新 `dead` **不等价**，新旧池不可混用续训（读取处已加警告注释） |
| 第 3 节 `q_died` 判据 | "应从 0 逼近 −10" | **改为** `−10 + γ·(死后余留价值)`。若死后平均还有 +2 命中期望，停在 −8 附近是**正确**的，不要误判为没学到 |
| 第 5 节第 3 条"宽度" | "`embed_dim` 32 vs 64，两者都未被脚本覆盖" | **已过时**。HanSAC 侧已改为 64 与 MAPPO 对齐（见 9.6），且因此旧 checkpoint 全部不兼容 |
| 第 6 节 O1 | "`deads` 逐机切断 bootstrap，故死机占位观测不被使用" | **部分过时**。占位观测现在**会**进入 Q 前向并参与回归（这是修复的前提），不再是"不被使用" |

### 9.5 副作用与待办

1. **末端门控基本失效**：`HANSACHybrid.py:133` 的 `n_terminated += terminated or dead` 现在被死后每一行填充，
   `min_terminal_samples=32` 很快满足。若需保留门控意义，应改为只统计 `terminateds`（**未改，待定**）。
2. **杀敌回传是统计平均而非精确归因**：死后行的观测是占位符（不含在飞导弹信息），Q 学到的是
   "死后平均还能拿多少"，再折现回死前。方向正确，但不区分"这一发快中了"与"弹药已空"。
   若要精确归因需让死机观测保留武器/RWR 通道 —— 属于环境文件改动，按 `AGENTS.md` 另行处理。
3. **Q 目标量级会变**：死前状态的 V 会被抬高约 `γ·死后余留价值`，与旧 run 的 `q_mean`/`loss_q`
   不可直接比较。

### 9.6 期间其它已落地变更（2026-12-18 ~ 12-23，供反查）

| 变更 | 位置 | 影响 |
|---|---|---|
| `embed_dim` 32 → 64（与 MAPPO 结构同步） | `HanWrapper.py:212-213` | **旧 checkpoint 全部形状不兼容**，必须新目录重训 |
| `fire_head` 零初始化 | `HanWrapper.py:237-245` | 初始 `p_fire = 0.5`（旧随机初始化在 128 维 ReLU 特征上产生约 −1.7 的系统偏移，p 出生即 ≈0.17） |
| 开火统计口径改 B×Ne 全门控槽位 | `HANSACHybrid.py:318-330` | 与 MAPPO 同口径，`min/max_fire_prob` 可叠图；旧口径"每样本 argmax"会抬高 min、压低 max |
| 新增采样侧回报曲线 | `CombatHanSAC_parall_homo.py:851-852, 1054-1056, 1100-1110` | `train/1 sampler_avg_episode_return`，只统计已完成回合；旧的 `train/1 avg_episode_return` 实为**评估窗口**（3 局）回报，与 MAPPO 的采样回报不同源 |
| 降速：`lr` 1e-4→5e-5、`alpha_lr`→5e-5、`update_rounds` 5→3 | `多机空战同构训练HANSAC.py:49-55, 73-81` | 每 dp 梯度步 0.333→0.200（−40%）；快照 150 个 / 测试 50 轮的密度不变 |
| 开火监督降频与扩容 | 同上：`fire_update_every=5`、`fire_buffer_size=5000` | 对齐 MAPPO 的 1/15 dp；缓冲驻留期约 185 dp，抑制 p_fire 饱和 |
| `points_per_update` 标注为非约束旋钮 | 同上：73-80 | `num_workers=15` 时该值 ≤15 均等价"每步触发"；**注释掉会回落默认 128，更新频率反降 15 倍** |

### 9.7 吞吐实测（2026-12-23，解释"为何 HanSAC 跑 1M 更慢"）

用 tfevents 的 step/wall_time 直接测量：

| Run | dp/s | 1M dp 预计 |
|---|---|---|
| MAPPO `...-20261215-170421` | **16.7** | ~16.6 h |
| HanSAC `...-20261223-000128` | **8.6** | ~32 h |

主因（按贡献排序）：
1. **同步锁步**：MAPPO 的回合循环在 worker 内部、一局只 `pipe.send` 一次（全文件 2 处），15 worker 全异步；
   HanSAC master 每 dp 与 15 worker ping-pong 并等全部回齐（`CombatHanSAC_parall_homo.py:920-932, 982`），
   每步墙钟 = 最慢 worker。
2. **动作推理压在 master 串行**：`ac.get_action` 每步算 60 个样本（`:965`）；MAPPO 在 worker 内并行。
3. **每 dp 的 IPC 载荷**：含 `state`/`state_mask`（修复2 引入）后双向传输量翻倍。
4. **存档 I/O**：`replay_buffer.pt` 实测 **1.19 GB**，每个测试窗口整份落盘（`:1315-1316`），1M dp 约 50 次 ≈ 60 GB。
5. **UtD 梯度量**：HanSAC ≈205 sample-grads/dp vs MAPPO ≈16（约 17 倍），但被环境物理掩盖，只体现为 GPU 占用升高。
