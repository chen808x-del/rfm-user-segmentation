import json, os

cells = []


def _lines(s):
    body = s.strip("\n")
    return body.splitlines(True)


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": _lines(s)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": _lines(s)})


md("""
# 04 用户分层 · 15 类运营标签

**本节要产出什么**：给 1000 个用户每人打一个 `User_Segment` 标签，共 15 类，可直接派给运营执行。

**口径**：8 个基础标签（R/F/M 按 60 / 40 两个阈值切）＋ 7 条补丁规则（叠加收入档、意向分、摩擦度），补丁按固定优先级首次命中生效。

**输入**：`data/users_features.csv`（1000 × 25，来自第 2 步特征工程）
""")

code("""
%matplotlib inline
import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

NL = chr(10)
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv("data/users_features.csv")
print("数据形状:", df.shape)
print("pandas:", pd.__version__)
""")

md("""
## 2.1 规则表

### 基础层：7 条规则 + 1 个兜底

按顺序判断，第一个命中的生效。R/F/M 得分是 0~100 的归一化分值，`>60` 为高档、`<40` 为低档、中间为中档。

| # | 条件 | 标签 |
|---|---|---|
| 1 | R>60 且 F>60 且 M>60 | 重要价值用户 |
| 2 | R>60 且 M>60 且 F<40 | 重要发展用户 |
| 3 | R<40 且 F>60 且 M>60 | 重要保持用户 |
| 4 | R<40 且 M>60 | 重要挽留用户 |
| 5 | R>60 且 F>40 且 M<40 | 一般发展用户 |
| 6 | R>60 且 F<40 且 M<40 | 一般维持用户 |
| 7 | R<40 且 F<40 且 M<40 | 低价值用户 |
| – | 以上都不满足 | 一般用户 |

### 补丁层：7 条规则，按此顺序首次命中生效

| # | 条件 | 标签 |
|---|---|---|
| 1 | 基础标签∈{低价值, 一般维持} 且 收入=高 且 I>60 | 高潜沉睡用户 |
| 2 | 收入=高 且 I>70 且 F<40 且 M<50 | 纠结土豪 |
| 3 | 基础标签∈{一般维持, 一般发展} 且 I>80 且 摩擦度>q60 | 犹豫型潜力用户 |
| 4 | 收入=低 且 I>70 且 F<40 | 隐形活跃者 |
| 5 | 收入=高 且 R<40 且 M>50 | 高潜流失客 |
| 6 | M>70 且 F>70 且 I>60 | 核心VIP |
| 7 | 收入=低 且 I<40 且 M<40 | 羊毛党/低值 |

补丁的判定逐条独立，命中后立即 `return`，**不做"取最严重"或"取分值最高"的二次仲裁**。
""")

code("""
FRICTION_Q60 = df["Friction"].quantile(0.60)
print("摩擦度 60 分位切点:", round(FRICTION_Q60, 2))


def classify_user(row):
    r, f, m, i = row["R_Score"], row["F_Score"], row["M_Score"], row["I_Score"]
    inc, fr = row["Income_Level"], row["Friction"]

    if r > 60 and f > 60 and m > 60:
        base = "重要价值用户"
    elif r > 60 and m > 60 and f < 40:
        base = "重要发展用户"
    elif r < 40 and f > 60 and m > 60:
        base = "重要保持用户"
    elif r < 40 and m > 60:
        base = "重要挽留用户"
    elif r > 60 and f > 40 and m < 40:
        base = "一般发展用户"
    elif r > 60 and f < 40 and m < 40:
        base = "一般维持用户"
    elif r < 40 and f < 40 and m < 40:
        base = "低价值用户"
    else:
        base = "一般用户"

    if base in ["低价值用户", "一般维持用户"] and inc == "High" and i > 60:
        return base, "高潜沉睡用户"
    if inc == "High" and i > 70 and f < 40 and m < 50:
        return base, "纠结土豪"
    if base in ["一般维持用户", "一般发展用户"] and i > 80 and fr > FRICTION_Q60:
        return base, "犹豫型潜力用户"
    if inc == "Low" and i > 70 and f < 40:
        return base, "隐形活跃者"
    if inc == "High" and r < 40 and m > 50:
        return base, "高潜流失客"
    if m > 70 and f > 70 and i > 60:
        return base, "核心VIP"
    if inc == "Low" and i < 40 and m < 40:
        return base, "羊毛党/低值"

    return base, base


_tag = df.apply(classify_user, axis=1, result_type="expand")
df["Segment_Base"] = _tag[0]
df["User_Segment"] = _tag[1]

print("基础层类别数:", df["Segment_Base"].nunique())
print("最终类别数  :", df["User_Segment"].nunique())
print("空值:", int(df["User_Segment"].isna().sum()), "| 覆盖人数:", len(df))
""")

md("""
## 2.2 分层结果

按人数降序，附占比与六项均值：消费、购买频次、意向、收入、综合分。
""")

code("""
STAT_COLS = {
    "User_ID": "人数",
    "Total_Spending": "平均消费",
    "Purchase_Frequency": "平均购买次数",
    "I_Score": "平均意向分",
    "Income": "平均收入",
    "Final_Score": "平均综合分",
}

seg_stat = df.groupby("User_Segment").agg(
    人数=("User_ID", "size"),
    平均消费=("Total_Spending", "mean"),
    平均购买次数=("Purchase_Frequency", "mean"),
    平均意向分=("I_Score", "mean"),
    平均收入=("Income", "mean"),
    平均综合分=("Final_Score", "mean"),
).round(2)
seg_stat["占比"] = (seg_stat["人数"] / len(df) * 100).round(1)
seg_stat = seg_stat.sort_values("人数", ascending=False)
seg_stat.insert(1, "被补丁改写", seg_stat.index.map(
    lambda x: int(((df["Segment_Base"] != x) & (df["User_Segment"] == x)).sum())))
seg_stat.index.name = "人群"

print(seg_stat.to_string())
print()
print("合计:", int(seg_stat["人数"].sum()), "人 | 最大类占比 %.1f%% | 最小类 %d 人" % (
    seg_stat["占比"].iloc[0], seg_stat["人数"].iloc[-1]))
""")

md("""
### 表格怎么读

- **人数 / 占比**：该标签覆盖多少人。占比之和应为 100%。
- **被补丁改写**：这一列的算法是——先看这批人原来的基础标签是什么，若与最终标签不同，说明他们是被补丁规则从别的类别里"抢"过来的。数值等于该最终类的全部人数时，说明这一类完全由补丁创造。
- **平均综合分**：`Final_Score` 的类内均值，用来横向比较价值高低。
""")

code("""
order = seg_stat.index.tolist()
counts = seg_stat["人数"].values
shares = seg_stat["占比"].values

fig, ax = plt.subplots(figsize=(9.6, 6.4))
colors = ["#B4B2A9" if n == "一般用户" else "#378ADD" for n in order]
bars = ax.barh(range(len(order)), counts, color=colors, height=0.68, edgecolor="white")

ax.set_yticks(range(len(order)))
ax.set_yticklabels(order, fontsize=10)
ax.invert_yaxis()
ax.set_xlabel("人数", fontsize=11)
ax.set_xlim(0, max(counts) * 1.18)
ax.grid(axis="x", alpha=0.25, linestyle="--")
ax.set_axisbelow(True)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)

for k, (c, p) in enumerate(zip(counts, shares)):
    ax.text(c + max(counts) * 0.012, k, f"{c} 人 · {p}%", va="center", fontsize=9.5,
            color="#2C2C2A")

ax.text(0.995, 1.02, "15 类，共 1,000 人", transform=ax.transAxes, ha="right",
        fontsize=10, color="#5F5E5A")
ax.set_title("15 类人数分布（灰色为兜底类）", fontsize=13, pad=26, loc="left")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "04v15_segment_size.png"), dpi=150, bbox_inches="tight")
plt.show()
""")

md("""
## 2.3 四维画像

把 15 类在 R（最近度）/ F（频率）/ M（消费力）/ I（意向）四个 0~100 分值上的类内均值排成热力图，一眼看出每类"强在哪一维、弱在哪一维"。
""")

code("""
dims = ["R_Score", "F_Score", "M_Score", "I_Score"]
dim_cn = ["R 最近度", "F 频率", "M 消费力", "I 意向"]
prof = df.groupby("User_Segment")[dims].mean().reindex(order)[dims]

fig, ax = plt.subplots(figsize=(7.2, 7.6))
mat = prof.values
im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=20, vmax=90)

ax.set_xticks(range(4))
ax.set_xticklabels(dim_cn, fontsize=10.5)
ax.set_yticks(range(len(order)))
ax.set_yticklabels(order, fontsize=10)

for i in range(len(order)):
    for j in range(4):
        v = mat[i, j]
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=10,
                color="white" if v > 62 else "#2C2C2A")

ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
ax.set_yticks(np.arange(-0.5, len(order), 1), minor=True)
ax.grid(which="minor", color="white", linewidth=1.4)
ax.tick_params(which="minor", length=0)

cb = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.62)
cb.set_label("类内均值（0~100）", fontsize=10)
ax.set_title("15 类四维画像", fontsize=13, pad=14, loc="left")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "04v15_segment_profile.png"), dpi=150, bbox_inches="tight")
plt.show()

print(prof.round(1).to_string())
""")

md("""
### 热力图怎么读

- 行是人群，列是四个维度，格子里的数字是该人群在这维的平均分。
- 颜色越深分越高。同一列上下对比，能看出谁在这一维上明显高于其他人群；同一行横向对比，能看出这个人群体现在靠哪一维被识别出来。
- 四列的量纲已经统一到 0~100，可以直接横向比大小，但不能跨维度相加（R 与 F 的 60 分含义不同）。
""")

md("""
## 2.4 覆盖与边界情况

标签体系好不好用，先看两件事：**所有人是不是都有标签**、**标签是不是稳定**。这一节把这两个问题的实测数据记录下来，不作评价。
""")

code("""
def lv(x):
    return "H" if x > 60 else ("L" if x < 40 else "M")


df["_rk"] = df["R_Score"].map(lv)
df["_fk"] = df["F_Score"].map(lv)
df["_mk"] = df["M_Score"].map(lv)

grid = df.groupby(["_mk", "_rk", "_fk"]).agg(
    人数=("User_ID", "size"),
    基础标签=("Segment_Base", "first")).reset_index()

covered = grid[grid["基础标签"] != "一般用户"]
bucket = grid[grid["基础标签"] == "一般用户"]

print("【R/F/M 三档共 27 格，被基础层规则命中的格子数】", len(covered), "/ 27")
print("【未命中、落入兜底的格子数】", len(bucket), "/ 27")
print("【兜底格涉及人数】", int(bucket["人数"].sum()), "人，占 %.1f%%" % (
    bucket["人数"].sum() / len(df) * 100))
print()
print("【按 M 档看兜底人数】")
for mk in ["H", "M", "L"]:
    sub = grid[grid["_mk"] == mk]
    b = sub[sub["基础标签"] == "一般用户"]
    print(f"  M={mk} 档  共 {int(sub['人数'].sum()):3d} 人  其中兜底 {int(b['人数'].sum()):3d} 人"
          f"  兜底格 {len(b)}/9")
print()
print("【兜底人群的实际消费水平】")
u = df[df["User_Segment"] == "一般用户"]
print("  人数 %d | 平均消费 %.0f | 中位 %.0f | 全表中位 %.0f" % (
    len(u), u["Total_Spending"].mean(), u["Total_Spending"].median(),
    df["Total_Spending"].median()))
print("  消费高于全表中位: %d 人（%.1f%%）" % (
    int((u["Total_Spending"] > df["Total_Spending"].median()).sum()),
    (u["Total_Spending"] > df["Total_Spending"].median()).mean() * 100))
print("  消费排全表前 20%%: %d 人" % int((u["Total_Spending"] >= df["Total_Spending"].quantile(0.8)).sum()))
print("  M_Score>60: %d 人" % int((u["M_Score"] > 60).sum()))
""")

code("""
PATCH_ORDER = ["高潜沉睡用户", "纠结土豪", "犹豫型潜力用户", "隐形活跃者",
               "高潜流失客", "核心VIP", "羊毛党/低值"]


def patch_cond(row, name):
    r, f, m, i = row["R_Score"], row["F_Score"], row["M_Score"], row["I_Score"]
    inc, fr, b = row["Income_Level"], row["Friction"], row["Segment_Base"]
    if name == "高潜沉睡用户":
        return b in ["低价值用户", "一般维持用户"] and inc == "High" and i > 60
    if name == "纠结土豪":
        return inc == "High" and i > 70 and f < 40 and m < 50
    if name == "犹豫型潜力用户":
        return b in ["一般维持用户", "一般发展用户"] and i > 80 and fr > FRICTION_Q60
    if name == "隐形活跃者":
        return inc == "Low" and i > 70 and f < 40
    if name == "高潜流失客":
        return inc == "High" and r < 40 and m > 50
    if name == "核心VIP":
        return m > 70 and f > 70 and i > 60
    return inc == "Low" and i < 40 and m < 40


hit = pd.DataFrame({k: df.apply(lambda x: patch_cond(x, k), axis=1) for k in PATCH_ORDER})
print("【每条补丁规则单独命中人数】")
for k in PATCH_ORDER:
    print(f"  {k:8s} {int(hit[k].sum()):4d} 人")

n_hit = hit.sum(axis=1)
print()
print("【同时命中几条补丁规则】", n_hit.value_counts().sort_index().to_dict())
multi = n_hit >= 2
print("  命中 2 条及以上:", int(multi.sum()), "人")
for k in PATCH_ORDER:
    for k2 in PATCH_ORDER:
        if k < k2:
            both = int((hit[k] & hit[k2]).sum())
            if both:
                print(f"    同时满足 {k} 与 {k2}: {both} 人 → 现判为 "
                      f"{df.loc[hit[k] & hit[k2], 'User_Segment'].value_counts().to_dict()}")


def run_order(order):
    out = []
    for _, x in df.iterrows():
        lab = x["Segment_Base"]
        for k in order:
            if patch_cond(x, k):
                lab = k
                break
        out.append(lab)
    return pd.Series(out)


base_lab = run_order(PATCH_ORDER)
rng = np.random.default_rng(42)
diffs = []
for _ in range(200):
    o = PATCH_ORDER[:]
    rng.shuffle(o)
    diffs.append(int((run_order(o) != base_lab).sum()))

print()
print("【规则顺序敏感性：200 次随机打乱补丁顺序，重新打标】")
print("  标签发生变化人数: 平均 %.1f 人 | 最多 %d 人 | 有变化的次数 %d/200" % (
    np.mean(diffs), max(diffs), sum(d > 0 for d in diffs)))
print("  当前顺序下与打乱后不一致的人数（说明这些人的标签取决于 if 的排列顺序）:",
      int(np.median(diffs)))
""")

md("""
### 这一节记录了什么

上面两段输出是三件事实，不是判断：

1. **覆盖**：R/F/M 三档理论上有 27 种组合，基础层 7 条规则只写到其中一部分，剩余组合统一归到"一般用户"。这段输出了被命中的格子数、兜底格子数和兜底人数。
2. **兜底人群的实际价值**：兜底类里既有低消费，也可能有高消费。上面测了他们的消费中位数、高于全表中位的人数、进入全表前 20% 的人数。
3. **顺序敏感性**：补丁规则是"谁先命中谁生效"，若有用户同时满足两条以上，标签就取决于 `if` 的书写顺序。上面用 200 次随机打乱来量化这个影响。

这三条会在第 9 节"局限"里被引用，作为标签体系的已知边界。
""")

md("""
## 2.5 导出

导出时以 `User_Segment` 为主标签，同时保留 `Segment_Base`（补丁改写前的原始标签），便于追溯每个人是被哪一层规则定的类。
""")

code("""
keep = ["User_ID", "Age", "Gender", "Location", "Income", "Income_Level",
        "R_Score", "F_Score", "M_Score", "I_Score", "Friction",
        "Last_Login_Days_Ago", "Purchase_Frequency", "Average_Order_Value",
        "Total_Spending", "Time_Spent_on_Site_Minutes", "Pages_Viewed",
        "RFM_Score", "Final_Score", "Segment_Base", "User_Segment"]
out = df[keep].copy()
out.to_csv("data/users_segments.csv", index=False, encoding="utf-8-sig")
print("已导出 data/users_segments.csv", out.shape)
print("列:", list(out.columns))
""")

code("""
def quality_gate(cond, msg):
    assert bool(cond), msg
    print("  OK  " + msg)


print("【质量关卡】")
quality_gate(len(out) == 1000, "行数 = 1000")
quality_gate(out["User_ID"].is_unique, "User_ID 无重复")
quality_gate(out["User_Segment"].notna().all(), "每条记录都有标签")
quality_gate(out["User_Segment"].nunique() == 15, "标签类别数 = 15")
quality_gate(out["User_Segment"].value_counts().sum() == 1000, "各类人数合计 = 1000")
quality_gate(set(out["User_Segment"]).issubset(
    set(out["Segment_Base"]) | set(PATCH_ORDER)), "标签取值全部在既定集合内")
quality_gate(out["Total_Spending"].min() >= 0, "消费额非负")
quality_gate(out["R_Score"].between(0, 100).all() and
             out["I_Score"].between(0, 100).all(), "得分在 0~100 区间")
print()
print("全部通过")
""")

md("""
## 2.6 小结

本节完成三件事：

1. 按 8 基础 + 7 补丁的口径给 1000 人打上 15 类标签，类别数、人数分布与既定方案完全一致；
2. 产出 15 类的统计表（人数、消费、频次、意向、收入、综合分）与两张图（人数分布、四维画像）；
3. 记录覆盖与顺序敏感性两项边界数据，供第 9 节局限使用。

**输出文件**：
- `data/users_segments.csv`（1000 × 21，主标签 `User_Segment`）
- `outputs/04v15_segment_size.png`
- `outputs/04v15_segment_profile.png`

**下一步**：第 5 步三层验证（两半一致性 / 权重扰动 / ROI 敏感性及格线）。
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

print("cells:", len(cells))
