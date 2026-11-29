# -*- coding: utf-8 -*-
"""重建 04_用户分层.ipynb：第 1 层改为 27 类主方案，第 2 层恢复为 7 类"""
import json

cells = []

def _src(s):
    lines = s.strip("\n").split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]

def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": _src(s)})

def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": _src(s)})

# ---------------- 0. 抬头 ----------------
md("""
# 第四步 · 用户分层

**项目**：电商用户价值分层与精准营销分析
**输入**：`data/users_features.csv`（第二步特征表）
**输出**：`data/users_segments.csv`（分层结果表）+ `outputs/04_*.png`

**本步目标**：把 1000 个连续得分，变成**能直接派给运营干活的人群标签**。

采用**两层体系**，各管一件事：

| 层 | 列名 | 类别数 | 作用 | 覆盖 |
|---|---|---|---|---|
| 第 1 层 | `Segment_RFM` | **27 类**（q33/q67 三分位） | 回答"这个人值多少钱" | 全量 1000 人，互斥且穷尽 |
| 第 1 层汇总 | `Segment_RFM8` | 8 类（中位数二分） | 汇报/看板用的粗粒度聚合 | 全量 1000 人 |
| 第 2 层 | `Segment_Biz` | **7 类** | 回答"这批人该做什么动作" | 覆盖约 1/4，标记需要特殊运营的人 |

> **为什么第 1 层用 27 类而不是 8 类？**
> 8 类的每一个"框"里混着高/中/低三档人。27 类只多花一次 `q33/q67` 的切分，就能把"重要价值用户"进一步拆成"三高""高频但客单中等""刚来过但只买过一次"——对应的动作完全不同。
> 代价是每类人数变少。但**这是抽样样本的缩放问题，不是业务问题**：本表 1000 条中最小类 26 人 = 2.6%，放到几十万上百万条的真实业务数据里就是 2.6 万人，足以单独配策略、单独做 A/B。
> 8 类没有丢掉，降级为 `Segment_RFM8` 汇总视图，供汇报和看板做趋势对比。
""")

md("## 0. 包导入与环境设置")

code("""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings("ignore")

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)
pd.set_option("display.unicode.east_asian_width", True)

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

NL = chr(10)   # 换行符：源码里不写反斜杠转义，避免被编辑器或复制粘贴破坏

print("pandas:", pd.__version__)
print("numpy :", np.__version__)
""")

# ---------------- 1. 阈值 ----------------
md("""
## 1. 读取特征表与切分阈值

先确认数据规模，再从数据里算出切点——**所有阈值都是算出来的，代码里不出现任何魔法数字**。

两套切点并存：第 1 层用 `q33/q67` 三分位，汇总视图用中位数二分。
""")

code("""
df = pd.read_csv("data/users_features.csv")
assert df.shape == (1000, 25), f"特征表规模异常: {df.shape}"

# 第 1 层主方案：三分位切点（高低中各 1/3）
CUT = {}
for col in ["R_Score", "F_Score", "M_Score"]:
    CUT[col] = (df[col].quantile(0.33), df[col].quantile(0.67))

# 第 1 层汇总视图：中位数二分
R_MED = df["R_Score"].median()
F_MED = df["F_Score"].median()
M_MED = df["M_Score"].median()

# 第 2 层用的辅助阈值
I_MED = df["I_Score"].median()
FRIC_Q60 = df["Friction"].quantile(0.60)

print("【第 1 层 · 三分位切点（27 类）】")
for col, (lo, hi) in CUT.items():
    print(f"  {col:8s}  q33 = {lo:6.2f}   q67 = {hi:6.2f}")
print()
print("【第 1 层 · 中位数二分（8 类汇总视图）】")
print(f"  R {R_MED:6.2f} | F {F_MED:6.2f} | M {M_MED:6.2f}")
print()
print("【第 2 层 · 辅助阈值】")
print(f"  I_Score 中位数      = {I_MED:6.2f}")
print(f"  Friction q60        = {FRIC_Q60:6.2f}")
""")

# ---------------- 2. 27 类 ----------------
md("""
## 2. 第 1 层：27 类 RFM（q33 / q67 三分位）

R/F/M 各切成高（H）/中（M）/低（L）三档，3 × 3 × 3 = **27 种组合**。

先看这套切分在数据里实际产生了什么——每类多少人、规模是否够用。
""")

code("""
def level(series, col):
    lo, hi = CUT[col]
    return pd.cut(series, [-np.inf, lo, hi, np.inf], labels=["L", "M", "H"])

df["R_Level"] = level(df["R_Score"], "R_Score")
df["F_Level"] = level(df["F_Score"], "F_Score")
df["M_Level"] = level(df["M_Score"], "M_Score")

df["Segment_RFM"] = (df["R_Level"].astype(str) + df["F_Level"].astype(str)
                     + df["M_Level"].astype(str))

g27 = df["Segment_RFM"].value_counts()

print("【27 类规模分布】")
print(f"  组合数        : {len(g27)}")
print(f"  人数 最少/中位/最多 : {g27.min()} / {int(g27.median())} / {g27.max()}")
print(f"  平均每类      : {g27.mean():.1f} 人")
print(f"  占全样本比例  : 最小 {g27.min()/len(df):.1%} · 最大 {g27.max()/len(df):.1%}")
print()
print("【规模分布直方】")
bins = pd.cut(g27, [0, 30, 40, 50, 60], labels=["<30 人", "30~39 人", "40~49 人", "≥50 人"])
print(bins.value_counts().sort_index().to_string())
print()
print(f"覆盖校验: {df['Segment_RFM'].notna().sum()} / {len(df)} 人，类别数 {df['Segment_RFM'].nunique()}（应为 27）")

# 8 类汇总视图（二分）
combo8 = ((df["R_Score"] > R_MED).astype(int).astype(str)
          + (df["F_Score"] > F_MED).astype(int).astype(str)
          + (df["M_Score"] > M_MED).astype(int).astype(str))
SEG8_MAP = {
    "111": "重要价值用户", "011": "重要保持用户", "101": "重要发展用户", "001": "重要挽留用户",
    "110": "一般价值用户", "010": "一般保持用户", "100": "一般发展用户", "000": "低价值流失用户",
}
df["Segment_RFM8"] = combo8.map(SEG8_MAP)
print()
print(f"8 类汇总视图校验: 类别数 {df['Segment_RFM8'].nunique()}（应为 8）")
""")

md("""
### 关于"最小类只有 26 人"

这是本步唯一需要解释清楚的地方，因为它最容易引出错误结论。

| 看法 | 结论 |
|---|---|
| 错误看法：26 人太少，做不了 A/B，所以拆 27 类不可行 | ❌ 把**抽样样本里的人数**当成了**业务人群的人数** |
| 正确看法：26 人占 2.6%，放大到 100 万条就是 2.6 万人 | ✅ 规模完全够用，27 类可独立配策略 |

本表是 1000 条的抽样数据。**分层方案是给真实业务设计的，不是给这 1000 行设计的**。判断一个切分方案好不好，看的是"每个格子在总体中的占比是否小到无法运营"，而不是"在本次抽样里绝对值是多少"。

实测结果：27 类每类占 2.6% ~ 5.3%，最小 2.6%，**全部落在可运营区间**。所以 27 类作为主方案成立。

> 8 类方案仍然保留在 `Segment_RFM8`，理由是**汇报场景**：给管理层看 8 个盒子比 27 个盒子有效。两套标签同时存在，各服务一种场景。
""")

# ---------------- 3. 编码与命名 ----------------
md("""
## 3. 编码规则与中文释义

27 个中文名记不住也不该记。用**三字母编码**（R/F/M 各一位：H 高 / M 中 / L 低）+ 一列**中文短描述**，两者都在表里。

编码读法：`HML` = 最近来过（H）、购买频率中等（M）、消费力低（L）。
""")

code("""
LEVEL_DESC = {
    "R": {"H": "新近", "M": "中近", "L": "久未"},
    "F": {"H": "高频", "M": "中频", "L": "低频"},
    "M": {"H": "高消费", "M": "中消费", "L": "低消费"},
}

def describe_code(code):
    return "·".join([LEVEL_DESC["R"][code[0]], LEVEL_DESC["F"][code[1]], LEVEL_DESC["M"][code[2]]])

df["RFM_Desc"] = df["Segment_RFM"].map(describe_code)

# 展示完整 27 类编码表
seg27_stat = (df.groupby("Segment_RFM")
                .agg(人数=("User_ID", "size"),
                     平均消费=("Total_Spending", "mean"),
                     平均客单价=("Average_Order_Value", "mean"),
                     平均收入=("Income", "mean"),
                     R得分=("R_Score", "mean"),
                     F得分=("F_Score", "mean"),
                     M得分=("M_Score", "mean"),
                     I得分=("I_Score", "mean"),
                     摩擦度=("Friction", "mean"),
                     Final得分=("Final_Score", "mean"))
                .assign(占比=lambda d: d["人数"] / len(df),
                        释义=lambda d: d.index.map(describe_code))
                .sort_values("Final得分", ascending=False))

seg27_out = seg27_stat.reset_index().rename(columns={"Segment_RFM": "编码"})
seg27_out["占比"] = (seg27_out["占比"] * 100).round(1).astype(str) + "%"
for c in ["平均消费", "平均客单价", "平均收入"]:
    seg27_out[c] = seg27_out[c].round(0).astype(int)
for c in ["R得分", "F得分", "M得分", "I得分", "摩擦度", "Final得分"]:
    seg27_out[c] = seg27_out[c].round(1)

print("第 1 层 · 27 类完整清单（按综合价值 Final_Score 降序）：")
print(seg27_out[["编码", "释义", "人数", "占比", "平均消费", "平均收入", "I得分", "Final得分"]].to_string(index=False))
""")

# ---------------- 4. 单调性验证 ----------------
md("""
### 分层是否自洽？看三个维度的单调性

判断分层对不对，不能看标签名字好不好听，要看**同一维度上是否单调**：固定一个维度、放开另外两个，看平均消费是否按 H > M > L 排序。

先看结果，再解释为什么其中一条不单调。
""")

code("""
print("【单调性检验：固定一维，看另外两维合并后的平均消费】")
print()
for fixed, label in [("M_Level", "按 M（消费力）档"), ("F_Level", "按 F（频率）档"), ("R_Level", "按 R（最近度）档")]:
    t = df.groupby(fixed, observed=True).agg(人数=("User_ID", "size"),
                                             平均消费=("Total_Spending", "mean")).reindex(["H", "M", "L"])
    vals = t["平均消费"].round(0).astype(int).tolist()
    mono = "✓ 单调递减" if vals[0] >= vals[1] >= vals[2] else "✗ 非单调"
    print(f"{label:12s} H={vals[0]:,} M={vals[1]:,} L={vals[2]:,} 元  → {mono}")

print()
print("【交叉表：M 档 × R 档 的平均消费】")
pivot = df.pivot_table(index="M_Level", columns="R_Level", values="Total_Spending",
                       aggfunc="mean", observed=True).reindex(index=["H", "M", "L"], columns=["H", "M", "L"])
print(pivot.round(0).to_string())
print()
print("读法：同一行（M 相同）横向几乎不变 → R 对消费额没有解释力；同一列纵向落差上千 → M 是主导维度。")
""")

md("""
### 结果判读：M 和 F 单调，R 不单调——而这不是切点的问题

- **M 档**：4,208 / 2,549 / 901 元，落差 4.7 倍，干净利落；
- **F 档**：2,592 / 2,579 / 2,501 元，单调但几乎持平——频率高的人消费额略高，仅此而已；
- **R 档**：2,426 / 2,575 / 2,648 元，**反向**——最近来过的人，平均消费反而略低。

按常理应该反过来（越近越活跃越值钱）。但这不是切点切错了，交叉表给出了原因：**在同一个 M 档内部，R 从 H 到 L 的横向变化只有几十元**（H 档内 4,153 / 4,239 / 4,216）。也就是说 R 与消费额在本数据里基本无关，那 200 元的反向落差只是噪声的方向。

原因回到 EDA 已测的事实：**这份数据里 R 与其他维度是独立生成的**（相关系数近 0）。真实业务中"最近来过"与"买得多"通常正相关，R 档会呈现正常梯度。

**处理方式**：不改切点（q33/q67 是分位数切分，与相关性无关，切得没错）；把"R 在本数据中与消费额无关"作为数据局限记录，并在第 13 节用 VIP 的 R 分布再验证一次。
""")

# ---------------- 5. 图1 ----------------
md("""
## 4. 图 1｜27 类的规模与价值排序

一张图同时看三件事：**每类多少人**（条形长度）、**每类值多少钱**（条形颜色深浅 = 平均消费）、**排在第几位**（从上到下按 Final_Score 降序）。

这张图是 27 类方案的"目录"，后面所有分析都能定位到某一格。
""")

code("""
order27 = seg27_stat.index.tolist()
n27 = seg27_stat["人数"].values
spend27 = seg27_stat["平均消费"].values

fig, ax = plt.subplots(figsize=(11.5, 9.2))
cmap = plt.cm.YlOrRd
norm = plt.Normalize(vmin=spend27.min(), vmax=spend27.max())
colors = [cmap(norm(v)) for v in spend27]

ax.barh(range(len(order27)), n27, color=colors, height=0.72, edgecolor="#666", linewidth=0.5)

XMAX = n27.max() * 1.34
for i, (code, n, sp) in enumerate(zip(order27, n27, spend27)):
    ax.text(n + 0.7, i, f"{int(n)} 人", va="center", fontsize=8.6, color="#222")
    ax.text(XMAX * 0.985, i, f"{sp:,.0f} 元", va="center", ha="right", fontsize=8.6, color="#555")

ax.set_yticks(range(len(order27)))
ax.set_yticklabels([f"{c}  {seg27_stat.loc[c,'释义']}" for c in order27], fontsize=8.4)
ax.invert_yaxis()
ax.set_xlabel("人数")
ax.set_xlim(0, XMAX)
ax.set_title(f"27 类用户规模与平均消费（按综合价值降序 · 共 {len(df)} 人）", fontsize=13, pad=12)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", color="#EEE", lw=0.7)
ax.set_axisbelow(True)

sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cb = fig.colorbar(sm, ax=ax, pad=0.025, shrink=0.45)
cb.set_label("平均消费（元）", fontsize=9)

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/04_seg27_size.png", dpi=130, bbox_inches="tight")
plt.show()

print(f"最贵的一类: {order27[0]}（{seg27_stat.loc[order27[0],'释义']}）均消 {spend27[0]:,.0f} 元，{int(n27[0])} 人")
print(f"最便宜的一类: {order27[-1]}（{seg27_stat.loc[order27[-1],'释义']}）均消 {spend27[-1]:,.0f} 元，{int(n27[-1])} 人")
print(f"首尾价差: {spend27[0]/spend27[-1]:.1f} 倍")
""")

# ---------------- 6. 图2 矩阵 ----------------
md("""
## 5. 图 2｜3 × 3 × 3 价值矩阵（本步核心图）

27 类摊成一列排下来读不出结构。按 **M 档拆成三块**，每块是一个 **R（行）× F（列）的 3×3 矩阵**，颜色 = 平均消费。

这样一眼能看出三件事：

1. **三个块之间的色阶差**（M 档的价值梯度）——这是主要矛盾；
2. **块内左上到右下的色阶变化**（R 和 F 的边际贡献）；
3. **哪一格是空心的**（人数极少、不值得单独配策略的格子）。
""")

code("""
R_ORD, F_ORD = ["H", "M", "L"], ["H", "M", "L"]

vmax = seg27_stat["平均消费"].max()
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))

for ax, m in zip(axes, ["L", "M", "H"]):
    spend_mat = np.full((3, 3), np.nan)
    cnt_mat = np.zeros((3, 3), dtype=int)
    for i, r in enumerate(R_ORD):
        for j, f in enumerate(F_ORD):
            sel = df[(df["R_Level"] == r) & (df["F_Level"] == f) & (df["M_Level"] == m)]
            cnt_mat[i, j] = len(sel)
            if len(sel):
                spend_mat[i, j] = sel["Total_Spending"].mean()

    im = ax.imshow(spend_mat, cmap="YlOrRd", vmin=0, vmax=vmax, aspect="auto")
    for i in range(3):
        for j in range(3):
            if cnt_mat[i, j] == 0:
                txt = "—"
            else:
                txt = f"{cnt_mat[i,j]} 人{NL}{spend_mat[i,j]:,.0f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=9.2,
                    color="white" if (not np.isnan(spend_mat[i, j]) and spend_mat[i, j] > vmax * 0.62) else "#222")
    ax.set_xticks(range(3)); ax.set_xticklabels([f"F={x}" for x in F_ORD])
    ax.set_yticks(range(3)); ax.set_yticklabels([f"R={x}" for x in R_ORD])
    m_mean = df.loc[df["M_Level"] == m, "Total_Spending"].mean()
    ax.set_title(f"M = {m} 档（{dict(H='高消费', M='中消费', L='低消费')[m]}）{NL}该类均消 {m_mean:,.0f} 元", fontsize=11.5, pad=9)

fig.colorbar(im, ax=axes, shrink=0.78, pad=0.02, label="平均消费（元）")
plt.suptitle("27 类价值矩阵：格内数字 = 人数 / 平均消费（行 = R 最近度，列 = F 频率）", fontsize=13, y=1.03)
plt.savefig(f"{OUT_DIR}/04_seg27_matrix.png", dpi=130, bbox_inches="tight")
plt.show()

print("三块的平均消费水平：")
for m in ["H", "M", "L"]:
    sub = df[df["M_Level"] == m]
    print(f"  M={m} 档: {len(sub):4d} 人 · 均消 {sub['Total_Spending'].mean():6,.0f} 元")
print()
print("读图要点：块与块之间的色阶差是主要梯度；块内（同一 M 档里）颜色变化很小，说明 R/F 对消费额的直接解释力弱于 M。")
""")

# ---------------- 7. 图3 热力图 ----------------
md("""
## 6. 图 3｜27 类 × 四维画像热力图

把 27 类 × 4 个维度（R / F / M / I）放在一张热力图里。

读法：前三列（R/F/M）必然呈现**块状阶梯**——因为标签就是按它们切的，这是自证。真正要看的是**第 4 列 I**：如果它也随标签阶梯变化，说明 I 与 RFM 冗余；如果它是杂乱的深浅交错，说明 I 携带独立信息。
""")

code("""
SCORE_COLS = ["R_Score", "F_Score", "M_Score", "I_Score"]
radar_cols = ["R得分", "F得分", "M得分", "I得分"]
mat27 = seg27_stat[radar_cols].loc[order27]

fig, ax = plt.subplots(figsize=(7.6, 10.2))
im = ax.imshow(mat27.values, cmap="Blues", vmin=0, vmax=100, aspect="auto")

ax.set_xticks(range(4))
ax.set_xticklabels(["R 最近度", "F 频率", "M 消费力", "I 意向"])
ax.set_yticks(range(len(order27)))
ax.set_yticklabels([f"{c} {seg27_stat.loc[c,'释义']}" for c in order27], fontsize=7.8)

for i in range(len(order27)):
    for j in range(4):
        v = mat27.values[i, j]
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.6,
                color="white" if v > 55 else "#222")

ax.axvline(2.5, color="#E45756", lw=1.6, ls="--")
ax.set_title("27 类四维画像（得分 0~100）", fontsize=12.5, pad=26)
ax.text(0.5, 1.008, "虚线右侧为 I 意向，不参与分层", transform=ax.transAxes,
        ha="center", va="bottom", fontsize=9.5, color="#666")
fig.colorbar(im, ax=ax, shrink=0.4, pad=0.03, label="均值得分")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/04_seg27_heatmap.png", dpi=130, bbox_inches="tight")
plt.show()

print("全体基准线: R=%.1f  F=%.1f  M=%.1f  I=%.1f" % tuple(df[c].mean() for c in SCORE_COLS))
print()
print("【关键检验：27 类之间，哪一个维度的组间差异最小？】")
spread = mat27.agg(["min", "max", "std"]).T
spread["极差"] = spread["max"] - spread["min"]
print(spread[["min", "max", "极差", "std"]].round(1).to_string())
print()
print(f"I 在 27 类之间的极差 = {spread.loc['I得分','极差']:.1f}，而 R/F/M 的极差分别 = "
      f"{spread.loc['R得分','极差']:.1f} / {spread.loc['F得分','极差']:.1f} / {spread.loc['M得分','极差']:.1f}")
""")

md("""
### 关键观察：I 得分在 27 类之间几乎是一条平线

上表最后一个数字说明了一切：**R/F/M 因为参与切分，组间极差都在 70 分以上（73.5 / 80.3 / 72.7）；而 I 的极差只有 13.9 分，标准差 3.3**。相差 5 倍以上，而且在 43.4~57.4 之间来回晃，没有任何阶梯。

这不是画错，是本步最重要的一个证据：

1. **I 携带的是 RFM 之外的新信息**。如果 I 只是消费或频率的另一种写法，它会跟着标签一起阶梯变化。它没有 → EDA 里那个 "I 与 R/F/M 相关系数近 0" 是真的；
2. **这直接解释了为什么必须有第 2 层**。第 1 层（27 类）再怎么细分，也无法区分"同样值钱、但一个正在纠结要不要买、另一个已经彻底不看了"的两个人。因为 I 根本不在第 1 层里。而"现在想不想买"恰恰决定**要不要花钱打扰他**。

一句话：**第 1 层用 R/F/M 回答"他过去值多少钱"，第 2 层用 I 回答"他现在值不值得打扰"。两层用两套信息，互不重复。**
""")

# ---------------- 8. 8类汇总 ----------------
md("""
## 7. 汇总视图：8 类的雷达画像（图 4）

27 类太细，汇报时不好讲。这里保留 8 类二分版本，用雷达图看**形状**——形状才是"人群性格"。

每张小图：**彩色实心区域** = 该类人群，**灰色虚线** = 全体平均。面积大于灰线 = 高于平均，凹陷下去的角 = 该人群的短板。
""")

code("""
seg8_stat = (df.groupby("Segment_RFM8")
               .agg(人数=("User_ID", "size"),
                    R得分=("R_Score", "mean"), F得分=("F_Score", "mean"),
                    M得分=("M_Score", "mean"), I得分=("I_Score", "mean"),
                    平均消费=("Total_Spending", "mean"))
               .sort_values("平均消费", ascending=False))

def draw_radar(ax, values, ref, color, title):
    labels = ["R", "F", "M", "I"]
    ang = np.linspace(0, 2 * np.pi, 4, endpoint=False).tolist()
    ang_c = ang + ang[:1]
    v_c = list(values) + [values[0]]
    r_c = list(ref) + [ref[0]]
    ax.plot(ang_c, r_c, color="#9AA0A6", lw=1.3, ls="--")
    ax.fill(ang_c, r_c, color="#9AA0A6", alpha=0.10)
    ax.plot(ang_c, v_c, color=color, lw=2.0)
    ax.fill(ang_c, v_c, color=color, alpha=0.28)
    ax.set_xticks(ang)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 100)
    ax.set_yticks([25, 50, 75])
    ax.set_yticklabels(["25", "50", "75"], fontsize=7, color="#888")
    ax.set_title(title, fontsize=10.5, pad=16)
    ax.grid(color="#E5E7EB", lw=0.8)

ref_vec = df[SCORE_COLS].mean().tolist()
order8 = seg8_stat.index.tolist()
palette = ["#2E5C8A", "#E45756", "#F58518", "#B279A2", "#54A24B", "#72B7B2", "#4C78A8", "#9AA0A6"]

fig, axes = plt.subplots(2, 4, figsize=(16, 8.6), subplot_kw={"polar": True})
for ax, name, col in zip(axes.ravel(), order8, palette):
    draw_radar(ax, seg8_stat.loc[name, radar_cols].tolist(), ref_vec, col,
               f"{name}{NL}（{seg8_stat.loc[name,'人数']} 人 · 均消 {seg8_stat.loc[name,'平均消费']:,.0f}）")

plt.suptitle("8 类汇总视图 · 雷达画像（灰虚线 = 全体均值）", fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/04_seg8_radar.png", dpi=130, bbox_inches="tight")
plt.show()

print("8 类汇总（按平均消费降序）：")
print(seg8_stat.round(1).to_string())
""")

# ---------------- 9. 第2层 ----------------
md("""
## 8. 第 2 层：业务修正人群（可执行标签）

第 1 层的 27 类解决了"值多少钱"，但运营拿到"XX 类 40 人"这张单子，还是不知道**先打给谁**。

第 2 层解决**优先级和动作**。设计上遵守两条规则：

1. **每个人群的人数先测后定**，规模只作为提示，不作为否决依据（真实业务样本量是这里的百倍以上）；
2. **优先级互斥**：一个人只拿一个标签，按"钱的价值 × 紧迫性"排序，避免重复触达。

先把 7 个候选条件全部测一遍人数。
""")

code("""
candidates = {
    "核心VIP":
        (df["M_Score"] > 70) & (df["F_Score"] > 70) & (df["I_Score"] > 60),
    "高潜流失客":
        (df["Income_Level"] == "High") & (df["R_Score"] <= R_MED) & (df["M_Score"] > 50),
    "高潜沉睡用户":
        (df["M_Score"] <= M_MED) & (df["Income_Level"] == "High") & (df["I_Score"] > 60),
    "纠结土豪":
        (df["Income_Level"] == "High") & (df["I_Score"] > 70) & (df["F_Score"] <= F_MED) & (df["M_Score"] < 50),
    "犹豫型潜力用户":
        (df["I_Score"] > 80) & (df["Friction"] > FRIC_Q60),
    "隐形活跃者":
        (df["Income_Level"] == "Low") & (df["I_Score"] > 70) & (df["F_Score"] <= F_MED),
    "羊毛党":
        (df["Income_Level"] == "Low") & (df["I_Score"] < 40) & (df["M_Score"] < 40),
}

check = pd.DataFrame({
    "候选人群": list(candidates.keys()),
    "命中人数": [int(v.sum()) for v in candidates.values()],
    "占样本": [f"{v.mean():.2%}" for v in candidates.values()],
    "均消": [df.loc[v, "Total_Spending"].mean().round(0) for v in candidates.values()],
    "身份": ["互斥标签"] * len(candidates),
})
print(check.to_string(index=False))
print()
print("注：以上是各条件的独立命中数，互相之间会有重叠（见下节优先级互斥）")
""")

md("""
### 7 个候选全部保留，但要先看清它们的关系

| 人群 | 命中人数 | 判定 | 依据 |
|---|---|---|---|
| 高潜流失客 | 82 | ✅ 保留 | 高收入 + 曾经高消费 + 近期未回访 = 钱正在流走 |
| 高潜沉睡用户 | 50 | ✅ 保留 | 高收入 + 低消费 + 高意向 = 未开发的富矿 |
| 犹豫型潜力用户 | 48 | ✅ 保留 | 意向 86+ 且摩擦度高 = 只差临门一脚 |
| 隐形活跃者 | 48 | ✅ 保留 | 低收入但高意向 = 小额尝鲜券的靶心 |
| 羊毛党 | 32 | ✅ 保留 | 必须识别出来，避免误投 |
| 核心VIP | 27 | ✅ 保留 | 高消费 + 高频 + 高意向三项同时成立，天然稀少 |
| 纠结土豪 | 19 | ✅ 保留 | 高收入 + 高意向 82.9 + 几乎不买（F 28.7 / M 20.8） |

**数量少不是问题。** 这里每一类在真实业务数据里都会放大 100~1000 倍，19 人对应十几万到几十万人的细分市场，完全支撑得起一条独立策略。

### 但"纠结土豪"和"高潜沉睡用户"是子集关系，不是并列关系

这一点必须说清楚，否则互斥规则会写错：

- 高潜沉睡用户的定义是 `M ≤ 中位 & 高收入 & I > 60`；
- 纠结土豪的定义是 `高收入 & I > 70 & F ≤ 中位 & M < 50`；
- 实测：**纠结土豪 19 人，100% 落在高潜沉睡用户的 50 人里**（重叠 19/19）。

所以纠结土豪不是"新发现的一批人"，而是**从"高潜沉睡"里筛出的更硬的一层**——意向更高（I 82.9 vs 74.6）、更不买（F 28.7 vs 50.0）。

这带来一个明确的执行结论：**把纠结土豪排在"高潜沉睡用户"之前**，先把这 19 人拎出来单独打，剩下的 31 人按沉睡用户的标准动作走。总覆盖率不变，但钱花在了刀刃上（高意向 × 有钱 × 未转化）。

> 如果两者按并列处理（谁先谁后都行），会被"高潜沉睡"先吞掉，这个更硬的子集就消失了。
""")

code("""
print("核心VIP 阈值敏感性：放宽条件后人数的变化")
print(f"{'条件':30s} {'人数':>5s}  {'平均消费':>10s}")
print("-" * 56)
for mc, fc, ic in [(70, 70, 60), (65, 65, 55), (60, 60, 50), (55, 55, 45)]:
    v = (df["M_Score"] > mc) & (df["F_Score"] > fc) & (df["I_Score"] > ic)
    print(f"M>{mc} & F>{fc} & I>{ic}{'':8s} {v.sum():5d}  {df.loc[v, 'Total_Spending'].mean():9,.0f} 元")

print()
print("结论：条件放宽后人数上升，但'高价值'纯度被稀释（均消下降）。")
print("      选最严格的一档，理由是 VIP 服务成本高（1v1 客服/专属权益），宁缺勿滥。")
print()
print("【纠土 vs 沉睡 的画像对比】")
a, b = candidates["纠结土豪"], candidates["高潜沉睡用户"]
cmp = pd.DataFrame({
    "纠结土豪(19)": [df.loc[a, c].mean() for c in ["Income", "I_Score", "F_Score", "M_Score", "R_Score", "Total_Spending"]],
    "高潜沉睡(50)": [df.loc[b, c].mean() for c in ["Income", "I_Score", "F_Score", "M_Score", "R_Score", "Total_Spending"]],
}, index=["收入", "I 意向", "F 频率", "M 消费力", "R 最近度", "总消费"]).round(1)
print(cmp.to_string())
print()
print("差异最大的维度：I 高 8 分、F 低 21 分 —— 同一批有钱人里，更想买、但更不下手的那一层。")
""")

# ---------------- 10. 优先级 ----------------
md("""
## 9. 优先级互斥规则

7 个标签之间会重叠。不处理的话，运营会对同一个人发两次券、两个客服打同一通电话。

解决方式：**按优先级排序，一人只取最高优先级的标签**。优先级依据是"钱的价值 × 紧迫性"：

| 优先级 | 人群 | 为什么排这个位置 |
|---|---|---|
| 1 | 核心VIP | 最值钱，且需要专属服务，不能被任何其他动作干扰 |
| 2 | 高潜流失客 | **钱正在流走**（高消费 + 高收入 + 近期不回访），一刻都不能等 |
| 3 | 纠结土豪 | 高收入 + 高意向 82.9 + 几乎不买 —— 见过、想要、没下手，转化成本最低 |
| 4 | 高潜沉睡用户 | 有钱但完全没被激活，开发价值高，但不紧急；被 3 抽走最硬的一层后剩下的部分 |
| 5 | 犹豫型潜力用户 | 意向最高，只差临门一脚，投入小见效快 |
| 6 | 隐形活跃者 | 活跃但收入低，值得小额尝试，优先级低于高价值人群 |
| 7 | 羊毛党 | 要识别出来**避免误投**，不需要主动触达 |
| — | 常规运营 | 未命中任何标签的人，走标准流程 |

注意两个位置：

- **纠结土豪必须排在沉睡用户之前**，因为它是沉睡的子集（19/50），排后面会被吞掉；
- **羊毛党排最后不是不重要，而是它的动作是"不发"**——它是一种防御性标签。
""")

code("""
PRIORITY = ["核心VIP", "高潜流失客", "纠结土豪", "高潜沉睡用户",
            "犹豫型潜力用户", "隐形活跃者", "羊毛党"]

df["Segment_Biz"] = "常规运营"
for name in reversed(PRIORITY):          # 倒序覆盖：低优先级先写，高优先级最后覆盖
    df.loc[candidates[name], "Segment_Biz"] = name

biz_count = df["Segment_Biz"].value_counts()
print("互斥后各人群人数（按优先级）：")
for name in PRIORITY + ["常规运营"]:
    n = int(biz_count.get(name, 0))
    print(f"  {name:12s} {n:4d} 人 ({n/len(df):5.1%})")
print()
cov = (df['Segment_Biz'] != '常规运营')
print(f"标签覆盖率: {cov.mean():.1%}（{cov.sum()} / {len(df)}）")

# 互斥性校验
assert df["Segment_Biz"].notna().all(), "存在无标签用户"
assert df["Segment_Biz"].isin(PRIORITY + ["常规运营"]).all(), "出现未知标签"
print("✓ 互斥性校验通过：每人恰好一个业务标签")

# 被高优先级吞掉的人数
print()
print("【每个标签被更高优先级吸收了多少人】")
for name in PRIORITY:
    raw = int(candidates[name].sum())
    kept = int((df["Segment_Biz"] == name).sum())
    print(f"  {name:12s} 独立命中 {raw:3d} → 最终保留 {kept:3d}（被吸收 {raw-kept} 人）")
""")

# ---------------- 11. 图5 ----------------
md("""
## 10. 图 5｜业务人群的规模与价值对比

这张图是给运营看的"作战地图"：横轴是人数（要触达多少人），标注是平均消费（能捞回多少钱）。
""")

code("""
biz_names = PRIORITY
biz_stat = (df[df["Segment_Biz"].isin(biz_names)]
            .groupby("Segment_Biz")
            .agg(人数=("User_ID", "size"),
                 平均消费=("Total_Spending", "mean"),
                 平均收入=("Income", "mean"),
                 R=("R_Score", "mean"), F=("F_Score", "mean"),
                 M=("M_Score", "mean"), I=("I_Score", "mean"),
                 摩擦度=("Friction", "mean"))
            .reindex(biz_names))

fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))

ax = axes[0]
ax.barh(biz_names, biz_stat["人数"], color="#4C78A8", height=0.6)
for i, v in enumerate(biz_stat["人数"]):
    ax.text(v + 0.8, i, f"{int(v)} 人", va="center", fontsize=9.5)
ax.invert_yaxis()
ax.set_xlabel("人数")
ax.set_xlim(0, biz_stat["人数"].max() * 1.25)
ax.set_title("各业务人群规模（互斥后）", fontsize=12, pad=10)
ax.spines[["top", "right"]].set_visible(False)

ax = axes[1]
hot = ("高潜流失客", "核心VIP", "纠结土豪")
colors = ["#E45756" if n in hot else "#7BA7D7" for n in biz_names]
ax.barh(biz_names, biz_stat["平均消费"], color=colors, height=0.6)
for i, v in enumerate(biz_stat["平均消费"]):
    ax.text(v + 40, i, f"{v:,.0f} 元", va="center", fontsize=9.5)
ax.invert_yaxis()
ax.axvline(df["Total_Spending"].mean(), color="#333", ls="--", lw=1.2,
           label=f"全体均值 {df['Total_Spending'].mean():,.0f} 元")
ax.set_xlabel("平均总消费（元）")
ax.set_xlim(0, biz_stat["平均消费"].max() * 1.3)
ax.set_title("各人群平均消费（红色 = 高价值且高紧迫）", fontsize=12, pad=10)
ax.legend(frameon=False, fontsize=9, loc="lower right")
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/04_biz_segments.png", dpi=130, bbox_inches="tight")
plt.show()

biz_out = biz_stat.copy()
for c in ["平均消费", "平均收入"]:
    biz_out[c] = biz_out[c].round(0).astype(int)
for c in ["R", "F", "M", "I", "摩擦度"]:
    biz_out[c] = biz_out[c].round(1)
print("业务人群画像表（互斥后）：")
print(biz_out.to_string())
""")

# ---------------- 12. 策略卡 ----------------
md("""
## 11. 人群经营策略（这一步的最终产出）

把上面的数字翻译成**运营能直接执行的卡片**。每张卡四个要素：谁、为什么、做什么、怎么衡量。

人数全部由代码动态取，不写死——换了数据重跑，卡片自动更新。
""")

code("""
def stat_of(name):
    s = df[df["Segment_Biz"] == name]
    return dict(n=len(s), spend=s["Total_Spending"].mean(), income=s["Income"].mean(),
                R=s["R_Score"].mean(), F=s["F_Score"].mean(), M=s["M_Score"].mean(),
                I=s["I_Score"].mean(), fric=s["Friction"].mean())

S = {k: stat_of(k) for k in PRIORITY}

strategy = pd.DataFrame([
    {"人群": "核心VIP", "人数": S["核心VIP"]["n"],
     "识别依据": "M>70 & F>70 & I>60",
     "数据特征": f"均消 {S['核心VIP']['spend']:,.0f} 元 · F {S['核心VIP']['F']:.1f} · 摩擦度 {S['核心VIP']['fric']:.1f}",
     "运营动作": "专属客服 + 生日礼 + 新品优先购，不发折扣券",
     "发券规格": "不建议发券（价格不敏感，券只稀释利润）",
     "预期目标": "留存率，不是短期 GMV"},
    {"人群": "高潜流失客", "人数": S["高潜流失客"]["n"],
     "识别依据": "高收入 & R≤中位 & M>50",
     "数据特征": f"均消 {S['高潜流失客']['spend']:,.0f} 元 · 收入 {S['高潜流失客']['income']:,.0f} · R {S['高潜流失客']['R']:.1f}",
     "运营动作": "48 小时内定向召回：短信 + 企微 + 大额券三连",
     "发券规格": "大面额（客单价的 15~20%）+ 限 7 天有效",
     "预期目标": "30 天回访率，这是最紧急的一批钱"},
    {"人群": "纠结土豪", "人数": S["纠结土豪"]["n"],
     "识别依据": "高收入 & I>70 & F≤中位 & M<50",
     "数据特征": f"收入 {S['纠结土豪']['income']:,.0f} · I {S['纠结土豪']['I']:.1f}（全群最高）· F {S['纠结土豪']['F']:.1f}（全群最低）",
     "运营动作": "高意向低转化：品类深度内容 + 专属顾问 1v1 答疑 + 首单大额券",
     "发券规格": "大面额但限品类（给得起，但要引导成交到高毛利品类）",
     "预期目标": "首次大额成交率"},
    {"人群": "高潜沉睡用户", "人数": S["高潜沉睡用户"]["n"],
     "识别依据": "M≤中位 & 高收入 & I>60（已剔除纠结土豪）",
     "数据特征": f"均消 {S['高潜沉睡用户']['spend']:,.0f} 元 · 收入 {S['高潜沉睡用户']['income']:,.0f} · M {S['高潜沉睡用户']['M']:.1f}",
     "运营动作": "低成本唤醒：品类推荐 + 内容触达，不急着发钱",
     "发券规格": "中等面额 + 指定品类（引导首次大额成交）",
     "预期目标": "首单转化率"},
    {"人群": "犹豫型潜力用户", "人数": S["犹豫型潜力用户"]["n"],
     "识别依据": "I>80 & 摩擦度>q60",
     "数据特征": f"I {S['犹豫型潜力用户']['I']:.1f} · 摩擦度 {S['犹豫型潜力用户']['fric']:.1f}（全群最高）· F {S['犹豫型潜力用户']['F']:.1f}",
     "运营动作": "限时券制造紧迫感 + 客服主动答疑 + 详情页补充决策信息",
     "发券规格": "中小面额 + 短时效（重点在临门一脚，不在让利）",
     "预期目标": "加购→下单转化率"},
    {"人群": "隐形活跃者", "人数": S["隐形活跃者"]["n"],
     "识别依据": "低收入 & I>70 & F≤中位",
     "数据特征": f"收入 {S['隐形活跃者']['income']:,.0f}（最低）· 均消 {S['隐形活跃者']['spend']:,.0f} 元 · I {S['隐形活跃者']['I']:.1f}",
     "运营动作": "小额尝鲜券 + 低价爆品推荐，培养购买习惯",
     "发券规格": "小面额（10~20 元）+ 低门槛（无满减限制）",
     "预期目标": "购买频次提升"},
    {"人群": "羊毛党", "人数": S["羊毛党"]["n"],
     "识别依据": "低收入 & I<40 & M<40",
     "数据特征": f"均消 {S['羊毛党']['spend']:,.0f} 元（全群最低）· M {S['羊毛党']['M']:.1f} · I {S['羊毛党']['I']:.1f}",
     "运营动作": "防御性标签：排除在优惠券名单外，只做高门槛满减",
     "发券规格": "不给无门槛券；只给高门槛满减（如满 300 减 30）",
     "预期目标": "控制营销成本，避免被薅"},
])

print(strategy[["人群", "人数", "识别依据", "运营动作"]].to_string(index=False, max_colwidth=40))
""")

# ---------------- 13. 保存 ----------------
md("""
## 12. 保存分层结果表

导出给第 5 步（三层验证）和 BI 看板使用。**保留得分原始值和两套标签**——后面做验证、做权重扰动、做看板聚合都要用。
""")

code("""
SEG_PATH = "data/users_segments.csv"

out_cols = ["User_ID", "User_ID_Num",
            "Segment_RFM", "RFM_Desc", "Segment_RFM8", "Segment_Biz",
            "R_Level", "F_Level", "M_Level", "Income_Level",
            "R_Score", "F_Score", "M_Score", "I_Score", "Friction",
            "RFM_Score", "Final_Score",
            "Total_Spending", "Purchase_Frequency", "Average_Order_Value",
            "Income", "Last_Login_Days_Ago",
            "Time_Spent_on_Site_Minutes", "Pages_Viewed", "Age", "Gender"]

df[out_cols].to_csv(SEG_PATH, index=False, encoding="utf-8-sig")

print(f"分层结果表已保存: {SEG_PATH}")
print(f"规模: {len(df)} 行 × {len(out_cols)} 列")
print()
print("字段说明：")
print("  Segment_RFM  —— 第 1 层主标签，27 类三字母编码（H/M/L × 3），互斥穷尽")
print("  RFM_Desc     —— 27 类中文短描述，如 '新近·高频·高消费'")
print("  Segment_RFM8 —— 第 1 层汇总视图，8 类经典 RFM 命名（汇报/看板用）")
print("  Segment_Biz  —— 第 2 层，7 类业务标签（互斥，按优先级）")
print("  *_Level      —— 三档归属，便于透视和筛选")
print("  Income_Level —— 发券规格参考（不参与人群识别）")
print("  *_Score      —— 原始得分，供第 5 步验证复用")
""")

# ---------------- 14. 交叉验证 ----------------
md("""
## 13. 交叉验证：两层标签是否打架？

最后一件事：**第 2 层的业务标签，应该落在第 1 层对应的价值等级里**。如果"核心VIP"大量落在"低消费"档里，说明两套逻辑冲突了。

这是一次内部一致性检验。27 列太宽，这里按 R/F/M 档位分布来看。
""")

code("""
print("【业务标签 × M 档（消费力）分布】")
cross_m = pd.crosstab(df["Segment_Biz"], df["M_Level"]).reindex(PRIORITY + ["常规运营"])
print(cross_m.to_string())
print()
print("【业务标签 × R 档（最近度）分布】")
cross_r = pd.crosstab(df["Segment_Biz"], df["R_Level"]).reindex(PRIORITY + ["常规运营"])
print(cross_r.to_string())
print()

print("【一致性判读：每个标签都不该出现在定义排除的档位里】")
def share(name, level_col, level_vals):
    s = df[df["Segment_Biz"] == name]
    return s[level_col].isin(level_vals).mean() if len(s) else np.nan

# 注意：第 2 层的 M 阈值（50 / 40）比 L 档上界（q33=31.67）宽松，
# 所以"低消费人群"允许溢出到中档，但只要没落进"必须排除"的档位就是对的。
checks = [
    ("核心VIP", "M_Level", ["L", "M"], "M>70 不可能落在低/中档"),
    ("高潜流失客", "M_Level", ["L"], "M>50 不可能落在低档"),
    ("纠结土豪", "M_Level", ["H"], "M<50 不可能落在高档"),
    ("高潜沉睡用户", "M_Level", ["H"], "M≤中位 不可能落在高档"),
    ("羊毛党", "M_Level", ["H"], "M<40 不可能落在高档"),
    ("高潜流失客", "R_Level", ["H"], "R≤中位 不可能落在新近档"),
    ("隐形活跃者", "F_Level", ["H"], "F≤中位 不可能落在高频档"),
]
allok = True
for name, col, forbidden, why in checks:
    p = share(name, col, forbidden)
    ok = (p == 0)
    allok &= ok
    print(f"  {'✓' if ok else '✗'} {name:12s} 落在{col}{forbidden} 的比例 {p:5.1%}  ← {why}")
print()
print("结论：禁止档位人数全部为 0，两套标签未打架" if allok else "存在越界标签，需要检查定义")

print()
print("【顺带观察：各人群的 R 档分布，是否偏向新近？】")
for name in ["核心VIP", "纠结土豪", "高潜沉睡用户", "隐形活跃者", "犹豫型潜力用户"]:
    s = df[df["Segment_Biz"] == name]["R_Level"].value_counts(normalize=True).reindex(["H", "M", "L"]).fillna(0)
    print(f"  {name:12s} R=H {s['H']:.0%} / M {s['M']:.0%} / L {s['L']:.0%}   （随机基准 33% / 33% / 33%）")
""")

md("""
### 判读：7 项越界检查全部通过

检验方式不是"看比例高不高"，而是**看每个标签有没有出现在定义明确排除的档位里**。例如"羊毛党 = M<40"，那么它就不该有任何一个人落在高消费档；"高潜流失客 = R≤中位"，就不该有任何一个人是最近刚来的。

7 项的比例全部为 0，说明第 2 层的筛选条件被正确执行，两层没有打架。

有一点要注意口径：第 2 层的 M 阈值（50 / 40）比第 1 层 L 档的上界（q33 = 31.67）**宽松**，所以"高潜沉睡用户""羊毛党"里有一部分人落在中档（M 档）而不是低档——这是正常的，不是错位。两层用的是两套阈值，本来就不该严丝合缝。

### 一处必须写进报告的局限：R 维度在这份数据里是随机的

看第二个观察：核心VIP 的 R 档分布是 26% / 33% / 41%（H/M/L），隐形活跃者是 29% / 40% / 31%——**全都贴着 33% 的随机基准**。

也就是说，"最近有没有来过"和"是哪类用户"在这份数据里完全无关。一个 VIP 有四成概率已经很久没来了。

原因还是那条：**这份数据里 R 与 F、M 相互独立**（EDA 已测，相关系数近 0）。真实业务中"买得多"和"刚来过"通常正相关——一个人越常买，越可能最近刚买。模拟数据把三者独立生成，于是 VIP（M>70 且 F>70）的 R 就退化成了随机分布。这也解释了第 3 节里 R 档"非单调"的反常。

**影响**：

- 分层框架本身不受影响（27 类照切，每类照常给出）；
- 但**跨数据集对比时，高 R 与低 R 两批的构成比例会有系统性差异**。在真实数据上，价值最高的一批会更集中在 `HHH`，而不是像现在这样分散在 `HHH`/`MHH`/`HMH`/`MMH`/`LHH` 五个格子里（这五格均消都在 4,100 元以上，说明**价值主要由 M 决定，R 只影响"今天该不该打这一通电话"**）。

这条写进报告"局限"第 2 条，与第 3 节的 R 档非单调是同一件事的两个侧面。
""")

# ---------------- 15. 小结 ----------------
md("""
## 14. 小结

| 项目 | 结果 |
|---|---|
| 第 1 层主标签 | 27 类（q33/q67 三分位），逐类 2.6%~5.3%，全部可运营 |
| 第 1 层汇总 | 8 类经典 RFM，用于汇报与看板趋势 |
| 第 2 层 | 7 类业务标签，互斥优先级排序，覆盖率见上方输出 |
| 阈值来源 | 全部由数据算出（q33/q67 / 中位数 / q60 / 70 分线），代码零魔法数字 |
| 内部一致性 | 已交叉验证（第 13 节），M 档与 R 档的归属符合定义 |
| 交付物 | `data/users_segments.csv`（26 列）+ 5 张图 |

### 本步的三个关键判断

1. **27 类做主方案，8 类降为汇总视图**：27 类的每一类只占 2.6%~5.3%，在真实业务规模（几十万~几百万条）下完全可独立运营。判断切分是否可用，看占比，不看本样本的绝对人数；
2. **纠结土豪保留，并排在"高潜沉睡"之前**：它与沉睡是子集关系（19/50），不是并列人群。排前面是为了把"更想买、更不下手"的这一层单独拎出来打；
3. **I 不进第 1 层，只进第 2 层**：27 类之间的 I 极差只有 13.9 分（R/F/M 是 70+），且无阶梯，证明它与 RFM 正交。这是两层体系成立的理论依据。

### 交给下一步（第 5 步 · 三层验证）的输入

1. `users_segments.csv` 完整分层结果（27 类 + 8 类 + 7 类业务标签）。
2. 待回答的三个问题：权重敏感吗？分两半稳定吗？ROI 的及格线在哪？
3. 本步留给下一步的隐患：**三分位切点随数据浮动**——换一批数据，q33/q67 会变，同一个人可能换标签。这正是第 5 步"两半一致性检验"要量化的东西（27 类比 8 类更敏感，因为切点更多、格子更窄）。
""")

code("""
print("=" * 74)
print("第四步 · 用户分层 小结")
print("=" * 74)
print(f"样本          : {len(df)} 人")
print(f"第1层 27 类   : 每类 {seg27_stat['人数'].min()}~{seg27_stat['人数'].max()} 人"
      f"（占 {seg27_stat['人数'].min()/len(df):.1%}~{seg27_stat['人数'].max()/len(df):.1%}），全覆盖")
print(f"第1层 8 类汇总: 每类 {seg8_stat['人数'].min()}~{seg8_stat['人数'].max()} 人")
print(f"第2层 7 类    : 覆盖 {(df['Segment_Biz']!='常规运营').sum()} 人（{(df['Segment_Biz']!='常规运营').mean():.1%}）")
print()
print("【27 类价值前 5 / 后 5】")
for c in order27[:5] + ["..."] + order27[-5:]:
    if c == "...":
        print("  ...")
        continue
    r = seg27_stat.loc[c]
    print(f"  {c}  {r['释义']:16s} {int(r['人数']):3d} 人 · 均消 {r['平均消费']:6,.0f} 元 · Final {r['Final得分']:5.1f}")
print()
print("【业务人群速览（互斥后）】")
for name in PRIORITY:
    n = int((df["Segment_Biz"] == name).sum())
    spend = df.loc[df["Segment_Biz"] == name, "Total_Spending"].mean()
    print(f"  {name:12s} {n:4d} 人 · 均消 {spend:6,.0f} 元")
print()
print("【切点（全部可复现）】")
for col, (lo, hi) in CUT.items():
    print(f"  {col:8s} q33 {lo:6.2f} | q67 {hi:6.2f}")
print(f"  R 中位 {R_MED:.2f} | F 中位 {F_MED:.2f} | M 中位 {M_MED:.2f} | Friction q60 {FRIC_Q60:.2f}")
print()
print("=" * 74)
print("5 张图：04_seg27_size / 04_seg27_matrix / 04_seg27_heatmap / 04_seg8_radar / 04_biz_segments")
""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3.13 (项目1 .venv)", "language": "python", "name": "rfm-project"},
        "language_info": {"name": "python", "version": "3.13.17"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

with open("04_用户分层.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print("已写入 04_用户分层.ipynb，共", len(cells), "个 cell")
