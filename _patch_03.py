import json

P = "03_EDA.ipynb"
nb = json.load(open(P, encoding="utf-8"))
cells = nb["cells"]


def setcell(i, src, kind=None):
    body = src.strip("\n").splitlines(True)
    if kind:
        cells[i]["cell_type"] = kind
    cells[i]["source"] = body
    if kind == "code":
        cells[i]["outputs"] = []
        cells[i]["execution_count"] = None


setcell(8, '''
qi = df.loc[df["Income_Level"] == "High", "Income"].min()   # 高收入档下界（= q66）
qc = df["Total_Spending"].quantile(0.33)                     # 低消费线

color_map = {"Low": "#B0B7C3", "Mid": "#7BA7D7", "High": "#2E5C8A"}
fig, ax = plt.subplots(figsize=(10, 6))
for lvl in ["Low", "Mid", "High"]:
    sub = df[df["Income_Level"] == lvl]
    ax.scatter(sub["Income"] / 10000, sub["Total_Spending"], s=14, alpha=0.6,
               c=color_map[lvl], label=f"收入档 {lvl}（{len(sub)} 人）")

ax.axvline(qi / 10000, color="#E45756", ls="--", lw=1.6, alpha=0.8)
ax.axhline(qc, color="#E45756", ls="--", lw=1.6, alpha=0.8)

z = np.polyfit(df["Income"], df["Total_Spending"], 1)
xs = np.linspace(df["Income"].min(), df["Income"].max(), 100)
ax.plot(xs / 10000, np.polyval(z, xs), color="#333", lw=2, ls="-", alpha=0.75,
        label=f"线性趋势（r = {df['Income'].corr(df['Total_Spending']):+.3f}）")

ax.set_xlabel("年收入 Income（万元）")
ax.set_ylabel("总消费 Total_Spending（元）")
ax.set_title("收入 × 消费散点（虚线右上角外 = 高收入低消费区）", fontsize=13, pad=12)
ax.legend(frameon=False, loc="upper left", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/03_income_vs_spending.png", dpi=130, bbox_inches="tight")
plt.show()

hi_lo = (df["Income_Level"] == "High") & (df["Total_Spending"] < qc)
p_hi = (df["Income_Level"] == "High").mean()
print(f"高收入档下界(High 的 Income 最小值): {qi:,.0f} 元/年 | 占 {p_hi:.1%}")
print(f"低消费线(q33): {qc:,.0f} 元")
print(f"高收入低消费: {hi_lo.sum()} 人，占比 {hi_lo.mean():.1%}")
print(f"若两列独立，理论占比: {p_hi * 0.33:.1%}（高收入档占比 × 低消费占比）")
print(f"实际 / 理论: {hi_lo.mean() / (p_hi * 0.33):.2f} 倍")
''', "code")

setcell(10, '''
### 结论：假设成立，而且比预想的更弱 ❌收入这个变量

三个读数：

| 指标 | 实测 | 说明 |
|---|---|---|
| 相关系数 r | **−0.085** | 微负，收入越高消费**略微**越低 |
| 趋势线斜率 | 几乎水平 | 视觉上看不出任何向上趋势 |
| 高收入低消费占比 | **__HL_PCT__** | 与随机情形的理论值 **__HL_THEO__** 几乎一致（实际/理论 = __HL_RATIO__ 倍）|

第三行是关键：__HL_N__ 人的"高收入低消费"规模和**随机情况一模一样**——也就是说，这个组合**不携带任何额外信号**，它出现 __HL_N__ 次只是"高收入档占比 × 低消费占比"的乘法结果，不是某种特殊人群。散点图上高收入（深蓝）的点在高消费区和低消费区均匀散布，没有任何结构。

**对分层步骤的直接影响**：

> 1. **"纠结土豪"标签里的"土豪"不携带信息**：既然收入与消费近乎独立，"高收入 + 低消费"的组合就是随机的，人群判定真正起作用的只有 I（意向）和 F（摩擦）——Income 只能作为发券规格的参考，不能作为人群的识别特征。
> 2. **规模要按乘法预估**：独立条件下，多个条件叠加后人数会迅速变少。参考方案里"I>70 且 F<40 且 M<50 且高收入"这一组，第 4 步实测只剩 6 人，验证了这条预估。

**顺带一句**：收入与消费的独立性，不是这份数据的"洞察"，而是模拟数据的生成方式决定的——两列各自随机生成，自然不相关。真实业务里收入与消费通常正相关，换数据后这条结论需要重测。
''', "markdown")

setcell(11, '''
## 4. 图 3｜四个维度的分布与分层要用的切点

### 这一步的目的

把第 4 步分层要用的阈值提前画在分布上，看**这组阈值把人群切成了什么形状**：

- R / F / M：按 **40 分**（中/低分界）和 **60 分**（中/高分界）切三档；
- I（意向）：不进价值分层，但在补丁规则里用 **60 / 70 / 80** 三条门槛。

> 注意：这里的 40 和 60 是**固定分值**，不是分位数。它来自 RFM 8 段法的常见写法（60 及格线 / 40 不及格线），写死在规则里，跨期不会漂移。所以下面要核对的不是"各档是否各占 1/3"——它本来就不等分——而是"这个比例在业务上是否可用"。
''', "markdown")

setcell(12, '''
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
axes = axes.ravel()
specs = [("R_Score", "最近度 R（分越高越近）", "#4C78A8", [40, 60]),
         ("F_Score", "频率 F", "#54A24B", [40, 60]),
         ("M_Score", "消费力 M", "#E45756", [40, 60]),
         ("I_Score", "意向深度 I（只用于补丁规则）", "#B279A2", [60, 70, 80])]

cut_table = []
for ax, (col, title, color, cuts) in zip(axes, specs):
    ax.hist(df[col], bins=30, color=color, edgecolor="white", linewidth=0.5, alpha=0.85)
    for c in cuts:
        ax.axvline(c, color="#333", ls="--", lw=1.6, alpha=0.9)
        ax.text(c, ax.get_ylim()[1] * 0.94, f" {c}", fontsize=9, color="#333", va="top")
    ax.set_title(title, fontsize=11)
    ax.set_ylabel("人数")
    ax.spines[["top", "right"]].set_visible(False)

    if col == "I_Score":
        cut_table.append({"维度": col, "门槛": "60 / 70 / 80",
                          "低档人数": int((df[col] <= 60).sum()),
                          "中档人数": int(((df[col] > 60) & (df[col] <= 70)).sum()),
                          "高档人数": int((df[col] > 70).sum())})
    else:
        cut_table.append({"维度": col, "门槛": "40 / 60",
                          "低档人数": int((df[col] < 40).sum()),
                          "中档人数": int(((df[col] >= 40) & (df[col] <= 60)).sum()),
                          "高档人数": int((df[col] > 60).sum())})

plt.suptitle("四个维度的分布与 40 / 60 切点", fontsize=14, y=1.00)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/03_dimension_dist.png", dpi=130, bbox_inches="tight")
plt.show()

cut_df = pd.DataFrame(cut_table)
print("40 / 60 切点与各档人数（I 用 60/70 两刀，中档为 60~70）：")
print(cut_df.to_string(index=False))
print()
print("三档人数合计校验:", cut_df[["低档人数", "中档人数", "高档人数"]].sum(axis=1).tolist(), "（应均为 1000）")
print()
print("各维度中档占比:", [f"{c} {v:.1%}" for c, v in zip(cut_df["维度"], cut_df["中档人数"] / 1000)])
''', "code")

setcell(25, '''
## 9. 小结

| 项目 | 结果 |
|---|---|
| 四张必做图 | 全部产出（`outputs/03_*.png`） |
| 三个必产出数字 | 高摩擦行为差（+62% / −71%）、高收入低消费占比（见第 3 节）、各维度均值中位数差（均 < 1%） |
| 三条带数字洞察 | 已生成（第 7 节） |
| 假设检验 | 否决 1 个（长尾）、确认 1 个（Income 不可进公式）、通过 1 个（I 独立有效） |
| 新增发现 | 数据集为模拟生成（均匀分布 + 全表零相关，两组独立证据） |

**下一步（第 4 步 · 用户分层）要带走的三个输入**：

1. R / F / M 的 **40 / 60 固定分值切点**，以及它切出的三档人数（第 4 节表格）——中档只占约 1/5，这是分层后"一般用户"会偏大的直接原因
2. "人群规模必须检查"这条硬约束（第 3、8 节）
3. Friction 的分布画像（第 6 节）——"犹豫型潜力用户"的候选池
''', "markdown")

setcell(26, '''
print("=" * 70)
print("第三步 · EDA 小结")
print("=" * 70)
print(f"样本            : {len(df)} 人")
print(f"图表产出        : 4 张（03_spending_dist / 03_income_vs_spending / 03_dimension_dist / 03_corr_heatmap）")
print(f"附加分析图      : 1 张（03_friction_profile）")
print()
print("【分层要用的阈值】")
for col in ["R_Score", "F_Score", "M_Score"]:
    lo = int((df[col] < 40).sum()); mid = int(((df[col] >= 40) & (df[col] <= 60)).sum()); hi = int((df[col] > 60).sum())
    print(f"  {col:9s} <40:{lo:4d}  40~60:{mid:4d}  >60:{hi:4d}   （切点 40 / 60 固定分值）")
for c in [60, 70, 80]:
    print(f"  I_Score   >{c}: {int((df['I_Score'] > c).sum()):4d}")
print(f"  Friction  q60 = {df['Friction'].quantile(0.60):.2f}（补丁规则门槛）")
print()
print("【三条洞察】")
for x in insights:
    print(" ", x[:78] + ("..." if len(x) > 78 else ""))
print()
print("【待传递给分层步骤的约束】")
print("  · 人群规模必须检查（多条件叠加后人数会快速变少）")
''', "code")

json.dump(nb, open(P, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("patched", P)
