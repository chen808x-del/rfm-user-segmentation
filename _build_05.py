# -*- coding: utf-8 -*-
"""构建 05_三层验证.ipynb（与项目现有 _build_* 脚本风格一致）。"""
import json
from pathlib import Path

BASE = Path(r"C:/Users/ASUS/Desktop/项目1")
cells = []


def md(text):
    cells.append({
        "cell_type": "markdown",
        "id": f"cell-{len(cells):02d}",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    })


def code(text):
    cells.append({
        "cell_type": "code",
        "id": f"cell-{len(cells):02d}",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    })


md(r'''# 第五步 · 三层验证（从"演示级"到"交付级"的关键一步）

前四步已经完成：预处理 → 特征工程 → EDA → 15 类分层（`data/users_segments.csv`）。
本步回答三个问题，每个都给出**可复核的数字**，而不是一句"结果稳定"：

| 层次 | 要回答的问题 | 方法 | 判读线 |
|---|---|---|---|
| 1. 切点敏感度 | 40/60 切点挪一挪，标签会翻吗？ | R/F/M 三维各取 −5 / 0 / +5，共 27 组扰动，与原标签比对一致率 | ≥85% 稳定，70~85% 基本可用，<70% 碰运气 |
| 2. 权重扰动 | 0.2/0.3/0.5 权重改一改，核心人群还是那批人吗？ | 多组权重下 RFM 前 20% 成员重合率 | ≥80% 稳健，60~80% 一般，<60% 敏感 |
| 3. ROI 敏感性 | "优化方案 B"到底要什么条件才成立？ | 解盈亏平衡准确率 a*，并做提升率敏感性 | a* > 100% → 当前假设下方案不成立 |

> **口径前置声明**：EDA 已用两组独立证据判定本数据为模拟生成（消费分布偏度 0.003、高收入低消费群体仅 1.11 倍随机水平）。因此以下验证的结果口径统一降级为**"方法演示 + 临界值推导"**——它们证明的是分析框架可用、假设边界可算，不是真实业务效果的证据。这一条必须原样写进报告。

> **不做的验证**（数据条件不具备，写进局限）：① 分层的预测有效性（需 T+1 期行为数据）；② 券的真实因果效果（需 A/B 实验）。''')

code(r'''# ============ 0. 环境与基准数据 ============
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE = Path(r"C:/Users/ASUS/Desktop/项目1")
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(BASE / "data" / "users_segments.csv")
BASE_LABEL = df["User_Segment"].copy()
FRICTION_Q60 = df["Friction"].quantile(0.60)

print("样本:", len(df), "人 | 字段:", df.shape[1])
print("基准标签类别数:", BASE_LABEL.nunique())
print("摩擦度 q60 门槛:", round(FRICTION_Q60, 2))
print("客单价 AOV 实测:", round(df["Average_Order_Value"].mean(), 2), "元")''')

md(r'''## 1. 切点敏感度：27 组扰动的一致率

**为什么不是"两半交叉检验"**：原方案用分位数切点，两半各估一次切点再交叉贴标签，测的是"切点估计误差"。现在价值维改用固定分值 40/60，切点不再从数据里估，这一步自然失效。改测**切点位置敏感度**——把 R/F/M 三个维度的 40/60 整体平移 −5 / 0 / +5 分，各维度同时取值，共 3×3×3 = 27 组，每组重新打标并与原 15 类标签比对。

**扰动口径（必须写清）**：
- 平移只作用于**基础层 R/F/M 的三档切点**（40 / 60），以及补丁规则中引用同一分档判断的阈值（如 `f<40`、`r<40`、`m<40`）；
- 补丁里的**业务专属阈值固定不动**：`I>60/70/80`、`M>50/70`、`F>70`、`I<40`、`Friction>q60`；
- 补丁规则的**执行顺序固定**为第四步记录的顺序（顺序敏感已在那一步量化：14 人、187/200 次打乱会变标签）。

这样测出的数字只反映"分档切点位置"的影响，不混入其他因素。''')

code(r'''# ============ 1.1 参数化分类器：与第四步 classify_user 完全等价 ============
def make_classifier(lo_r=40, hi_r=60, lo_f=40, hi_f=60, lo_m=40, hi_m=60, friction_q60=None):
    """返回一个打标函数。分档切点可平移；业务专属阈值保持第四步原值。"""
    q60 = FRICTION_Q60 if friction_q60 is None else friction_q60

    def classify(x):
        r, f, m, i = x["R_Score"], x["F_Score"], x["M_Score"], x["I_Score"]
        inc, fr = x["Income_Level"], x["Friction"]

        if r > hi_r and f > hi_f and m > hi_m:
            base = "重要价值用户"
        elif r > hi_r and m > hi_m and f < lo_f:
            base = "重要发展用户"
        elif r < lo_r and f > hi_f and m > hi_m:
            base = "重要保持用户"
        elif r < lo_r and m > hi_m:
            base = "重要挽留用户"
        elif r > hi_r and f > lo_f and m < lo_m:
            base = "一般发展用户"
        elif r > hi_r and f < lo_f and m < lo_m:
            base = "一般维持用户"
        elif r < lo_r and f < lo_f and m < lo_m:
            base = "低价值用户"
        else:
            base = "一般用户"

        if base in ["低价值用户", "一般维持用户"] and inc == "High" and i > 60:
            return "高潜沉睡用户"
        if inc == "High" and i > 70 and f < lo_f and m < 50:
            return "纠结土豪"
        if base in ["一般维持用户", "一般发展用户"] and i > 80 and fr > q60:
            return "犹豫型潜力用户"
        if inc == "Low" and i > 70 and f < lo_f:
            return "隐形活跃者"
        if inc == "High" and r < lo_r and m > 50:
            return "高潜流失客"
        if m > 70 and f > 70 and i > 60:
            return "核心VIP"
        if inc == "Low" and i < 40 and m < lo_m:
            return "羊毛党/低值"
        return base

    return classify


# 自检：默认参数必须 100% 复现第四步的标签，否则后面的扰动没有意义
reproduced = df.apply(make_classifier(), axis=1)
assert (reproduced == BASE_LABEL).all(), "参数化分类器未复现第四步标签"
print("自检通过：默认参数 100% 复现第四步 15 类标签")''')

code(r'''# ============ 1.2 27 组扰动 ============
deltas = [-5, 0, 5]
rows = []
for dr, df_, dm in itertools.product(deltas, repeat=3):
    lab = df.apply(make_classifier(
        lo_r=40 + dr, hi_r=60 + dr,
        lo_f=40 + df_, hi_f=60 + df_,
        lo_m=40 + dm, hi_m=60 + dm,
    ), axis=1)
    agree = float((lab == BASE_LABEL).mean())
    changed = int((lab != BASE_LABEL).sum())
    rows.append({
        "R平移": dr, "F平移": df_, "M平移": dm,
        "一致率": agree, "变标签人数": changed,
        "组合": f"R{dr:+d}/F{df_:+d}/M{dm:+d}",
    })

sens = pd.DataFrame(rows)
non_base = sens[(sens["R平移"] != 0) | (sens["F平移"] != 0) | (sens["M平移"] != 0)]

print("【27 组切点扰动 · 与原 15 类标签的一致率】")
print(f"  基准组 (0/0/0)        : {sens.loc[(sens['R平移']==0)&(sens['F平移']==0)&(sens['M平移']==0), '一致率'].iloc[0]:.1%}")
print(f"  其余 26 组一致率      : 均值 {non_base['一致率'].mean():.1%} | "
      f"中位 {non_base['一致率'].median():.1%} | "
      f"最低 {non_base['一致率'].min():.1%} | 最高 {non_base['一致率'].max():.1%}")
worst = non_base.loc[non_base["一致率"].idxmin()]
print(f"  最差组合              : {worst['组合']} → {worst['一致率']:.1%}（{worst['变标签人数']} 人变标签）")

mean_agree = non_base["一致率"].mean()
if mean_agree >= 0.85:
    verdict_1 = "切点位置稳定（≥85%）"
elif mean_agree >= 0.70:
    verdict_1 = "切点位置基本可用（70~85%）"
else:
    verdict_1 = "切点位置碰运气（<70%）"
print(f"  判读                  : {verdict_1}")''')

code(r'''# ============ 1.3 图：27 组一致率 + 单维扰动效应 ============
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))

order = sens.sort_values(["R平移", "F平移", "M平移"]).reset_index(drop=True)
colors = ["#c0392b" if x == 1 else "#4a90d9" if x >= 0.85 else "#e67e22" for x in order["一致率"]]
axes[0].bar(range(len(order)), order["一致率"], color=colors, width=0.8)
axes[0].axhline(0.85, color="#555", ls="--", lw=1, label="85% 稳定线")
axes[0].axhline(0.70, color="#999", ls=":", lw=1, label="70% 可用线")
axes[0].set_xticks(range(len(order)))
axes[0].set_xticklabels(order["组合"], rotation=90, fontsize=7)
axes[0].set_ylim(0, 1.05)
axes[0].set_ylabel("与原标签一致率")
axes[0].set_title("27 组切点扰动（红=基准组）")
axes[0].legend(fontsize=8)

for dim, marker, color in [("R平移", "o", "#c0392b"), ("F平移", "s", "#27ae60"), ("M平移", "^", "#8e44ad")]:
    other = [c for c in ["R平移", "F平移", "M平移"] if c != dim]
    sub = sens[(sens[other[0]] == 0) & (sens[other[1]] == 0)].sort_values(dim)
    axes[1].plot(sub[dim], sub["一致率"], marker=marker, color=color, label=f"只动 {dim[0]} 维")
axes[1].axhline(0.85, color="#555", ls="--", lw=1)
axes[1].set_xticks(deltas)
axes[1].set_xlabel("切点平移（分）")
axes[1].set_ylabel("与原标签一致率")
axes[1].set_ylim(0, 1.05)
axes[1].set_title("单维扰动：哪一维最敏感")
axes[1].legend(fontsize=9)

fig.tight_layout()
fig.savefig(OUT / "05_threshold_sensitivity.png", dpi=150, bbox_inches="tight")
plt.show()
print("已保存:", OUT / "05_threshold_sensitivity.png")''')

md(r'''**判读要点**：27 组里基准组必然是 100%，要看的是其余 26 组的均值与最低值。右图把三维拆开，能看出标签体系对哪一维的切点最敏感——这一维后续跨期复用时要优先固定口径。

## 2. 权重扰动：核心人群还是那批人吗

综合得分 `RFM_Score = 0.2×R + 0.3×F + 0.5×M`，权重是业务判断（已花的钱最确定，故 M 最高），不是统计拟合结果。这里对权重做多组扰动，观察 **RFM 得分前 20%（200 人）** 的成员重合率。重合率高说明结论不依赖具体权重取值。''')

code(r'''# ============ 2.1 权重扰动：前 20% 成员重合率 ============
def build_rfm_score(data, w_r=0.2, w_f=0.3, w_m=0.5):
    return w_r * data["R_Score"] + w_f * data["F_Score"] + w_m * data["M_Score"]

# 自检：函数与第四步落盘的 RFM_Score 完全一致
assert np.allclose(build_rfm_score(df), df["RFM_Score"]), "权重函数与落盘得分不一致"

N_TOP = int(len(df) * 0.20)
base_top = set(df.nlargest(N_TOP, "RFM_Score")["User_ID"])
print("核心人群规模（RFM 前 20%）:", N_TOP, "人")

weight_sets = [
    (0.2, 0.3, 0.5, "基准 0.2/0.3/0.5"),
    (0.3, 0.3, 0.4, "偏重 R 0.3/0.3/0.4"),
    (0.1, 0.4, 0.5, "降 R 升 F 0.1/0.4/0.5"),
    (0.4, 0.2, 0.4, "重 R 轻 F 0.4/0.2/0.4"),
    (0.2, 0.4, 0.4, "重 F 轻 M 0.2/0.4/0.4"),
    (0.3, 0.2, 0.5, "R/F 互换 0.3/0.2/0.5"),
]

wrows = []
for w_r, w_f, w_m, name in weight_sets:
    score = build_rfm_score(df, w_r, w_f, w_m)
    top = set(df.assign(_s=score).nlargest(N_TOP, "_s")["User_ID"])
    overlap = len(base_top & top) / N_TOP
    wrows.append({"权重组合": name, "重合率": overlap, "重合人数": len(base_top & top)})

wsens = pd.DataFrame(wrows)
non_base_w = wsens.iloc[1:]
print()
print(wsens.to_string(index=False, formatters={"重合率": "{:.1%}".format}))
print()
print(f"  非基准组重合率      : 均值 {non_base_w['重合率'].mean():.1%} | "
      f"最低 {non_base_w['重合率'].min():.1%} | 最高 {non_base_w['重合率'].max():.1%}")

mean_overlap = non_base_w["重合率"].mean()
if mean_overlap >= 0.80:
    verdict_2 = "核心人群对权重不敏感（≥80%）"
elif mean_overlap >= 0.60:
    verdict_2 = "核心人群对权重一般敏感（60~80%）"
else:
    verdict_2 = "核心人群对权重高度敏感（<60%）"
print(f"  判读                  : {verdict_2}")''')

code(r'''# ============ 2.2 图：权重扰动重合率 ============
fig, ax = plt.subplots(figsize=(9, 4.2))
colors = ["#c0392b" if i == 0 else "#4a90d9" for i in range(len(wsens))]
bars = ax.barh(wsens["权重组合"][::-1], wsens["重合率"][::-1], color=colors[::-1])
ax.axvline(0.80, color="#555", ls="--", lw=1, label="80% 稳健线")
ax.set_xlim(0, 1.02)
ax.set_xlabel("与基准前 20% 用户的成员重合率")
ax.set_title("权重扰动：核心人群是否稳定")
for b, v in zip(bars, wsens["重合率"][::-1]):
    ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.1%}", va="center", fontsize=9)
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "05_weight_sensitivity.png", dpi=150, bbox_inches="tight")
plt.show()
print("已保存:", OUT / "05_weight_sensitivity.png")''')

md(r'''## 3. ROI 敏感性：假设的边界在哪

### 3.0 先把两个模型的差异说清

这一步的 A/B 对比，本质是**两种选人模型**的对比：

| | 旧模型（方案 A 的选人依据） | 新模型（方案 B 的选人依据） |
|---|---|---|
| 打分公式 | `RFM_Score = 0.2R+0.3F+0.5M` | `Final_Score = RFM_Score × (1+I/500)` |
| I 的角色 | 不参与 | **乘数加成，改变所有人的排序**（最多 +20%） |
| 选人方式 | 按分数取前 20%（200 人） | I 加权重排 + 两个不进权重的参数做规则筛选 |

**关键澄清 1：I 不是"潜力指标"**。I（意向深度 = 0.5×停留时长 + 0.5×浏览页数）是加进总分、影响所有人排序的。真正把人筛成"核心 / 潜力"的，是另外两个**不参与权重计算**的参数：
- `Income_Level`（收入三分档，q33 / q66）
- `Friction`（摩擦度 = 浏览页数 /(购买次数+1)，q60 切点）

它们和 R/F/M 一起写进第 4 步的补丁规则，才产出"核心VIP / 纠结土豪 / 犹豫型潜力"等标签。

**关键澄清 2：准确率 a 衡量新模型整体选人**。a 不是只给潜力用户打折——新模型选出的**核心用户和潜力用户都乘 a**，因为两者都是新模型的输出。旧模型按确定性规则取前 20%，不引入这个折扣。

### 3.1 人群映射（取自第 4 步的 15 类标签）

**核心用户（109 人）**——本来就会买，发券锦上添花：

| 标签 | 人数 | 依据 |
|---|---|---|
| 重要价值用户 | 47 | R/F/M 全高 |
| 核心VIP | 23 | M>70、F>70、I>60 |
| 重要保持用户 | 39 | F/M 高、近期略疏 |

**潜力用户（73 人）**——有成长信号，推一把就转化：

| 标签 | 人数 | 依据 |
|---|---|---|
| 重要发展用户 | 48 | R/M 高但 F 低 |
| 高潜沉睡用户 | 12 | 高收入 + I>60 |
| 纠结土豪 | 6 | 高收入 + I>70 + F 低 |
| 犹豫型潜力用户 | 7 | I>80 + 摩擦度>q60 |

合计 **182 人 < 200 人**（方案 A 的规模），体现"用模型做减法"。

### 3.2 提升率假设与推导

| 参数 | 取值 | 来源 |
|---|---|---|
| 客单价 AOV | ¥104.04 | **数据实测** |
| 核心用户提升率（A、B 共用） | +10% | 假设 |
| 潜力用户提升率（仅 B） | +19% | 假设，敏感性主角 |
| 新模型选人准确率 a | 变量 0~100% | **核心与潜力都折扣** |

```
收益A = N_A × 核心提升率 × AOV
收益B(a) = a × (N_core×核心提升率 + N_pot×潜力提升率) × AOV
ROI_A = 收益A / 成本A    ROI_B(a) = 收益B(a) / 成本B
令 ROI_B(a*) = ROI_A → 解出 a*
判读：a* < 100% → 方案 B 成立；a* > 100% → 不成立
```

**成本口径**：只计券面成本，未计触达、客服与品牌折损（写进局限）。''')

code(r'''# ============ 3.1 ROI 与盈亏平衡准确率 ============
AOV = float(df["Average_Order_Value"].mean())   # 实测
COUPON = 10.0                                   # 假设
LIFT_CORE = 0.10                                # 核心提升率（A、B 共用，假设）
LIFT_POT = 0.19                                 # 潜力提升率（仅 B，假设，敏感性主角）

# 人群映射：直接取自第 4 步落盘的 15 类标签
CORE_LABELS = ["重要价值用户", "核心VIP", "重要保持用户"]
POT_LABELS  = ["重要发展用户", "高潜沉睡用户", "纠结土豪", "犹豫型潜力用户"]
N_CORE = int(df["User_Segment"].isin(CORE_LABELS).sum())
N_POT  = int(df["User_Segment"].isin(POT_LABELS).sum())
N_A    = int(len(df) * 0.20)                    # 方案 A：RFM 前 20% = 200 人

# 自检：标签映射与预期人数一致
assert (N_CORE, N_POT) == (109, 73), f"人群映射人数变化：核心{N_CORE} 潜力{N_POT}"
assert N_CORE + N_POT < N_A, "方案 B 人数应少于方案 A"

cost_a = N_A * COUPON
cost_b = (N_CORE + N_POT) * COUPON
gain_a = N_A * LIFT_CORE * AOV
roi_a = gain_a / cost_a

def roi_b(a, lift_pot=LIFT_POT):
    # 准确率 a 对新模型选出的核心与潜力都打折
    gain = a * (N_CORE * LIFT_CORE + N_POT * lift_pot) * AOV
    return gain / cost_b

a_star = roi_a * cost_b / ((N_CORE * LIFT_CORE + N_POT * LIFT_POT) * AOV)

print("【参数】")
print(f"  AOV 实测 {AOV:.2f} 元 | 券面 {COUPON:.0f} 元")
print(f"  核心提升率 {LIFT_CORE:.0%}（A/B 共用）| 潜力提升率 {LIFT_POT:.0%}（仅 B，假设）")
print(f"  方案A {N_A} 人 / 成本 {cost_a:.0f} | 方案B 核心 {N_CORE} + 潜力 {N_POT} = {N_CORE+N_POT} 人 / 成本 {cost_b:.0f}")
print()
print("【结果】")
print(f"  方案 A 收益 {gain_a:.0f} 元 → ROI_A = {roi_a:.3f}")
print(f"  方案 B 在 a=100% 时 ROI_B = {roi_b(1.0):.3f}  {'≥' if roi_b(1.0)>=roi_a else '<'} ROI_A")
print(f"  盈亏平衡准确率 a* = {a_star:.1%}（核心与潜力均按 a 折扣）")

if a_star <= 1:
    verdict_3 = f"当前假设下方案 B 成立（a*={a_star:.0%} ≤ 100%）"
else:
    verdict_3 = f"当前假设下方案 B 不成立（需 a*={a_star:.0%} > 100%）"
print("  判读:", verdict_3)''')

code(r'''# ============ 3.2 提升率敏感性：潜力提升率是假设，扫一遍看边界 ============
lift_grid = [0.10, 0.15, 0.19, 0.25, 0.30]
crit = []
for lift in lift_grid:
    a_need = roi_a * cost_b / ((N_CORE * LIFT_CORE + N_POT * lift) * AOV)
    crit.append({"潜力提升率": lift, "盈亏平衡准确率 a*": a_need,
                 "可行性": "可行" if a_need <= 1 + 1e-9 else "不可行"})
crit_df = pd.DataFrame(crit)
print(crit_df.to_string(index=False, formatters={
    "潜力提升率": "{:.0%}".format,
    "盈亏平衡准确率 a*": "{:.0%}".format,
}))

# 求 a*=100% 时所需的潜力提升率临界值
lift_break = (roi_a * cost_b / AOV - N_CORE * LIFT_CORE) / N_POT
print(f"\n  a*=100% 时潜力提升率临界值 = {lift_break:.1%}")
print(f"  → 当前假设 19% > {lift_break:.0%}，方案 B 成立；"
      f"只有潜力提升率低于 {lift_break:.0%} 时方案 B 才不成立")''')

code(r'''# ============ 3.3 图：ROI 随准确率变化 + 提升率临界值 ============
a_grid = np.linspace(0, 1, 201)
roi_grid = np.array([roi_b(a) for a in a_grid])

fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))

axes[0].axhline(roi_a, color="#777", ls="--", lw=1.5, label=f"方案 A（ROI={roi_a:.2f}）")
ok = roi_grid >= roi_a
axes[0].plot(a_grid[ok], roi_grid[ok], color="#2980b9", lw=2.5)
axes[0].plot(a_grid[~ok], roi_grid[~ok], color="#c0392b", lw=2.5)
if a_star <= 1:
    axes[0].axvline(a_star, color="#333", ls=":", lw=1)
    axes[0].text(a_star + 0.02, roi_a + 0.05, f"a*={a_star:.0%}", fontsize=10)
else:
    axes[0].annotate(f"a*={a_star:.0%} > 100%\n当前假设下不成立",
                     xy=(1, roi_b(1)), xytext=(0.42, roi_a + 0.55),
                     arrowprops=dict(arrowstyle="->", color="#333"), fontsize=11)
axes[0].set_xlim(0, 1)
axes[0].set_ylim(0, max(roi_grid.max(), roi_a) * 1.15 + 0.1)
axes[0].set_xlabel("模型选人准确率 a")
axes[0].set_ylabel("ROI（收益 / 成本）")
axes[0].set_title("方案 B 的 ROI 随准确率变化（蓝=优于A，红=劣于A）")
axes[0].legend(loc="upper left")

colors = ["#c0392b" if x > 1 + 1e-9 else "#27ae60" for x in crit_df["盈亏平衡准确率 a*"]]
bars = axes[1].bar([f"{x:.0%}" for x in crit_df["潜力提升率"]],
                   crit_df["盈亏平衡准确率 a*"], color=colors)
axes[1].axhline(1.0, color="#333", ls="--", lw=1.5, label="100% 准确率上限")
axes[1].set_ylim(0, max(crit_df["盈亏平衡准确率 a*"].max(), 1) * 1.2)
axes[1].set_xlabel("潜力用户边际提升率（假设）")
axes[1].set_ylabel("所需盈亏平衡准确率 a*")
axes[1].set_title("提升率敏感性：a* 何时升到 100% 以上")
for b, v in zip(bars, crit_df["盈亏平衡准确率 a*"]):
    axes[1].text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.0%}", ha="center", fontsize=9)
axes[1].legend(loc="upper right")

fig.tight_layout()
fig.savefig(OUT / "05_roi_sensitivity.png", dpi=150, bbox_inches="tight")
plt.show()
print("已保存:", OUT / "05_roi_sensitivity.png")''')

md(r'''## 4. 三层验证汇总

下面把三个数字和判读一次性落盘，供 README 与 BI 看板直接引用。汇总文件里每个数字都标注来源（实测 / 假设 / 推导）。''')

code(r'''# ============ 4.1 汇总落盘 ============
summary = pd.DataFrame([
    {"层次": "切点敏感度", "指标": "27 组扰动平均一致率（非基准）", "数值": f"{mean_agree:.1%}",
     "来源": "推导", "判读": verdict_1},
    {"层次": "切点敏感度", "指标": "最差组合一致率", "数值": f"{non_base['一致率'].min():.1%}",
     "来源": "推导", "判读": f"最差组合 {worst['组合']}"},
    {"层次": "权重扰动", "指标": "前 20% 成员平均重合率（非基准）", "数值": f"{mean_overlap:.1%}",
     "来源": "推导", "判读": verdict_2},
    {"层次": "权重扰动", "指标": "最低重合率", "数值": f"{non_base_w['重合率'].min():.1%}",
     "来源": "推导", "判读": "最敏感的一组权重"},
    {"层次": "ROI 敏感性", "指标": "方案 A ROI（实测 AOV + 假设提升）", "数值": f"{roi_a:.2f}",
     "来源": "推导", "判读": "收益 / 成本"},
    {"层次": "ROI 敏感性", "指标": "方案 B 在 a=100% 时 ROI", "数值": f"{roi_b(1.0):.2f}",
     "来源": "推导", "判读": "低于方案 A" if roi_b(1.0) < roi_a else "高于方案 A"},
    {"层次": "ROI 敏感性", "指标": "盈亏平衡准确率 a*", "数值": f"{a_star:.0%}",
     "来源": "推导", "判读": verdict_3},
    {"层次": "ROI 敏感性", "指标": "a*=100% 的潜力提升率临界值", "数值": f"{lift_break:.0%}",
     "来源": "推导", "判读": f"当前假设 19% {'>' if LIFT_POT>lift_break else '<'} 临界值"},
    {"层次": "口径声明", "指标": "数据性质", "数值": "模拟数据",
     "来源": "EDA 实测", "判读": "结论降级为方法演示 + 临界值推导"},
])
summary_path = OUT / "05_validation_summary.csv"
summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
print(summary.to_string(index=False))
print("\n已保存:", summary_path)''')

md(r'''### 4.2 本步小结（数字自动生成，可直接写进报告）''')

code(r'''# ============ 4.2 小结：数字自动回填，避免手写占位符 ============
print("=" * 72)
print("第五步 · 三层验证小结")
print("=" * 72)
print(f"1. 切点敏感度：27 组扰动下（非基准）平均一致率 {mean_agree:.1%}，"
      f"最差 {non_base['一致率'].min():.1%} → {verdict_1}。")
print(f"2. 权重扰动  ：前 20% 核心成员在非基准权重下平均重合率 {mean_overlap:.1%}，"
      f"最低 {non_base_w['重合率'].min():.1%} → {verdict_2}。")
print(f"3. ROI 敏感性：方案 A（旧模型 RFM 前 20%）ROI = {roi_a:.2f}；"
      f"方案 B（新模型 RFM+I，核心{N_CORE}+潜力{N_POT}={N_CORE+N_POT}人）在 a=100% 时 ROI = {roi_b(1.0):.2f}。")
print(f"               准确率 a 对新模型选出的核心与潜力都打折；盈亏平衡 a* = {a_star:.0%} → {verdict_3}。")
print(f"               潜力提升率临界值 {lift_break:.0%}：当前假设 19% {'高于' if LIFT_POT>lift_break else '低于'}临界值。")
print()
print("模型差异口径：I 是乘数加成影响所有人排序，不是潜力指标；"
      "潜力由不进权重的收入档 + 摩擦度按规则筛出。")
print("提升率来源：核心 +10% / 潜力 +19% 均为假设，AOV 104.04 元为实测。")
print()
print("下一步建议：先做 500 人规模试点 A/B 实测真实提升率与选人准确率，再决定放量；")
print("            未拿到实测前，不得把 +19% 当成既成事实。")
print()
print("口径声明：本步结论为「方法演示 + 临界值推导」，不是真实业务效果证据。")
print("          数据为模拟生成；ROI 参数多为假设；成本口径未计触达与客服成本；")
print("          分层规则顺序敏感（14 人）。以上限制必须原样进入报告局限声明。")''')

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3.13 (项目1 .venv)",
            "language": "python",
            "name": "rfm-project",
        },
        "language_info": {"name": "python", "version": "3.13.14"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

target = BASE / "05_三层验证.ipynb"
with open(target, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("已生成:", target, "| cells:", len(cells))
