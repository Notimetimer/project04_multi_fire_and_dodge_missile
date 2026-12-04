import numpy as np
from math import pi, cos, sin, tan
import matplotlib
import matplotlib.pyplot as plt

# 中文标签与负号显示（与项目其他绘图脚本保持一致）
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def sub_of_radian(input1, input2):
    # 计算两个弧度的差值，范围为[-pi, pi]
    diff = input1 - input2
    diff = (diff + pi) % (2 * pi) - pi
    return diff

# delta_psi的范围是-pi
n = 100
psi_ = np.linspace(-pi, pi, n)

# 随机产生N_enm个敌人，死活随机，delta_psi随机in[-pi,pi]、distance随机in[20e3, 100e3]，
# 计算追踪奖励大小并绘制(delta_psis_, y)曲线和(方位, 距离)散点图，黑色为活，灰色为死
N_enm = 6
alive_Num = 5 # 存活几个
assigned_Num = 1 # 存活的里面占用几个

DIST_SCALE = 2 # 随距离缩放的尖锐程度
# 随机产生距离
distance_ = np.random.uniform(low=20e3, high=100e3, size=N_enm)
# 随机产生方位
enm_psi_ = np.random.uniform(low=-pi/2, high=pi/2, size=N_enm)
# 随机产生死活
alive_ = np.random.choice([0,1], size=N_enm)
# alive_Num 非 None 时，强制“恰好存活 alive_Num 架”：先全置 0，再随机挑 alive_Num 个位置置 1
if alive_Num is not None:
    alive_Num = int(np.clip(alive_Num, 0, N_enm))
    alive_ = np.zeros(N_enm, dtype=int)
    alive_[np.random.choice(N_enm, size=alive_Num, replace=False)] = 1

# 存活的里面随机产生占用
assinged_ = np.zeros(N_enm)
alive_idx_ = np.flatnonzero(alive_ == 1) # 存活敌机的下标
if assigned_Num is None:
    for i in alive_idx_:
        assinged_[i] = np.random.choice([0,1])
else:
    # assigned_Num 非 None 时，从存活敌机里恰好挑 assigned_Num 架标记为已占用（不会标到死机上）
    requested_Num = int(assigned_Num)
    assigned_Num = int(np.clip(requested_Num, 0, len(alive_idx_)))
    if requested_Num != assigned_Num:
        print('assigned_Num=%d 超过存活数 %d，已裁剪为 %d'
              % (requested_Num, len(alive_idx_), assigned_Num))
    assinged_[np.random.choice(alive_idx_, size=assigned_Num, replace=False)] = 1

# 未占用情况
unassigned_ = 1-assinged_

# A 只奖励攻击存活的还是只奖励攻击存活且未被占用的
# assinged_ 是 float（0.0/1.0），alive_ 是 int，直接 & 会触发 bitwise_and 类型错误，
# 这里先各自转成 bool 再与
available_ = (alive_ == 1) & (unassigned_ > 0.5)


# B 距离越近越重要(重要度系数非负)，死了的重要度系数为0
delta_psi_ = np.zeros([N_enm, n])
k_dist_ = np.zeros([N_enm, n]) # 距离引起的缩放系数
ATA_ = np.zeros([N_enm, n])
for i in range(N_enm):
    delta_psi_[i,:] = sub_of_radian(enm_psi_[i], psi_)
    k_dist_[i,:] = available_[i] * 2**(-distance_[i]*DIST_SCALE/100e3) +\
                   (1-available_[i]) * 0
    for j in range(n):
        ATA_[i,j] = max(abs(delta_psi_[i,j]), (1-available_[i]) * pi) # 死了的填充为pi，活的不影响非负特性

# C 按存活飞机里最大重要度系数缩放奖励，如果敌机死光，追踪奖励不需要给，设置为0
# 先绘制一个最简单的追踪奖励函数，不考虑死活
rewards_ = np.zeros([N_enm,n])
rewards = np.zeros(n)
for j in range(n): # 本机航向角遍历
    for i in range(N_enm): # 敌机遍历
        rewards_[i,j] = available_[i] * k_dist_[i,j] * cos(ATA_[i,j]) + \
                        (1-available_[i]) * -1
    # 每30s只能打一个目标，所以这里适合用max而不是sum，同一个方向上有多个目标也不能同时发射，所以对攻击的有效性来说没有区别，
    # 除非冷却时间变成enm_wise的形式（没有这个计划），到时候再用sum
    scale_factor = max(k_dist_[:,j]) if max(k_dist_[:,j]) > 0 else 1e8  # 缩放系数，如果敌机全都死了，应该给奖励0
    rewards[j] = np.max(rewards_[:,j]) / scale_factor


# ===== plot出目标机的分布 =====
# 两个 subplot 上下排布并共用 x 轴（ψ 角），上图把敌机画在它自己的方位上，
# 下图的奖励曲线峰值同样出现在“本机航向=该敌机方位”处，因此两者天然竖直对齐
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.0, 8.6), sharex=True,
                               gridspec_kw={'height_ratios': [1.0, 1.25]})
deg_psi_ = np.degrees(psi_)        # 本机航向角（奖励曲线的横轴）
deg_enm_ = np.degrees(enm_psi_)    # 敌机方位
cmap = plt.get_cmap('tab10')

# 每架存活敌机拉一条竖参考线，贯穿两个子图，方便核对“峰值是否正对该机方位”
for i in range(N_enm):
    if alive_[i]:
        for ax in (ax1, ax2):
            ax.axvline(deg_enm_[i], color=cmap(i % 10), linestyle=':', linewidth=0.9,
                       alpha=0.65, zorder=1)

for i in range(N_enm):
    # 黑=活，灰=死
    color = 'black' if alive_[i] else '0.72'
    ax1.scatter(deg_enm_[i], distance_[i] / 1e3, s=70, color=color,
                marker='o', zorder=3 if alive_[i] else 2)
    # 已被我方导弹占用的目标：空心红方块套在原点上
    if alive_[i] and assinged_[i] > 0:
        ax1.scatter(deg_enm_[i], distance_[i] / 1e3, s=170, facecolors='none',
                    edgecolors='#c0392b', marker='s', linewidths=1.2, zorder=4)

# 图例用空点占位，避免每个敌机单独占一条
ax1.scatter([], [], s=70, color='black', label='存活')
ax1.scatter([], [], s=70, color='0.72', label='已死')
ax1.scatter([], [], s=170, facecolors='none', edgecolors='#c0392b',
            marker='s', label='已被占用')
ax1.set_ylim(0, 110)
ax1.set_xticks(np.arange(-180, 181, 60))
ax1.set_xlim(-180, 180)
ax1.set_ylabel('距离 (km)')
ax1.set_title('本机为原点：敌机方位—距离分布')
ax1.grid(alpha=0.25, linewidth=0.5)
ax1.legend(fontsize=8, loc='upper right')

# plot出每个分奖励函数和合并奖励函数（用一张图，分奖励函数用颜色区分，合并奖励函数比其他的都要粗）
for i in range(N_enm):
    ax2.plot(deg_psi_, rewards_[i], color=cmap(i % 10), linewidth=1.0, alpha=0.85,
             label='敌机%d（%s，d=%.1f km，ψ=%.0f°）'
                   % (i, '活' if alive_[i] else '死', distance_[i] / 1e3, deg_enm_[i]))
# 合并奖励用更粗的黑线压在分奖励之上
ax2.plot(deg_psi_, rewards, color='black', linewidth=3.0, label='合并奖励 R_track')

ax2.set_xticks(np.arange(-180, 181, 60))
ax2.set_xlim(-180, 180)
ax2.set_xlabel('ψ (deg)：上图=目标方位，下图=本机航向（同一刻度，峰值正对目标）')
ax2.set_ylabel('追踪奖励')
ax2.set_title('追踪奖励：分奖励与合并奖励（峰值正对目标方位）')
ax2.grid(alpha=0.25, linewidth=0.5)
ax2.legend(fontsize=8, loc='lower center', ncol=2)

# 控制台核对极值：R(0) 应高于 R(±180)，否则说明距离/归一化把奖励压平了
print('合并奖励：R(0)=%.4f，R(-180)=%.4f，R(+180)=%.4f'
      % (rewards[n // 2], rewards[0], rewards[-1]))
print('存活:', alive_, '占用:', assinged_, '距离(km):', np.round(distance_ / 1e3, 1))

fig.tight_layout()
plt.show()


