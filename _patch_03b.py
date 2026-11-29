import json

P = "03_EDA.ipynb"
nb = json.load(open(P, encoding="utf-8"))
cells = nb["cells"]


def setcell(i, src, kind=None):
    if kind:
        cells[i]["cell_type"] = kind
    cells[i]["source"] = src.strip("\n").splitlines(True)
    if kind == "code":
        cells[i]["outputs"] = []
        cells[i]["execution_count"] = None


SCATTER = '''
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
print(f"高收入档下界（High 档 Income 最小值）: {qi:,.0f} 元/年 | 该档占 {p_hi:.1%}")
print(f"低消费线(q33): {qc:,.0f} 元")
print(f"高收入低消费: {hi_lo.sum()} 人，占比 {hi_lo.mean():.1%}")
print(f"若两列独立，理论占比: {p_hi * 0.33:.1%}（高收入档占比 × 低消费占比）")
print(f"实际 / 理论: {hi_lo.mean() / (p_hi * 0.33):.2f} 倍")
'''

setcell(8, '''
## 3. 图 2｜收入 × 消费：有钱人是不是花得更多？

### 这一步要验证的假设

第二步我判断 `Income` **不能进价值加权公式，只能当交叉标签**。依据是两者相关性只有 −0.08。

这一步把它画出来，看三件事：

1. 散点有没有向上的趋势（收入的边际消费倾向）
2. "高收入 + 低消费"占多大比例——这是"纠结土豪"人群的原料池
3. 如果两列独立，这个比例**理论上**应该是多少（**对照组**）

> 关键在于第 3 点：**只看"有 12% 的人高收入低消费"没意义，要和"随机情况下应该是多少"对比**，才知道这个组合到底是信号还是噪声。
> 对照组的算法：P(收入档 = High) × P(消费 < q33)。高收入档占 34%、低消费占 33%，期望约 **11.2%**。
''', "markdown")

setcell(9, SCATTER, "code")

setcell(10, '''
### 结论：假设成立，而且比预想的更弱 ❌收入这个变量

三个读数：

| 指标 | 实测 | 说明 |
|---|---|---|
| 相关系数 r | **−0.085** | 微负，收入越高消费**略微**越低 |
| 趋势线斜率 | 几乎水平 | 视觉上看不出任何向上趋势 |
| 高收入低消费占比 | **12.4%**（124 人） | 与随机情形的理论值 **11.2%** 几乎一致（实际/理论 = **1.11 倍**） |

第三行是关键：124 人的"高收入低消费"规模和**随机情况一模一样**——也就是说，这个组合**不携带任何额外信号**，它出现 124 次只是"高收入档 34% × 低消费 33%"的乘法结果，不是某种特殊人群。散点图上高收入（深蓝）的点在高消费区和低消费区均匀散布，没有任何结构。

**对分层步骤的直接影响**：

> 1. **"纠结土豪"标签里的"土豪"不携带信息**：既然收入与消费近乎独立，"高收入 + 低消费"的组合就是随机的，人群判定真正起作用的只有 I（意向）和 F（摩擦）——Income 只能作为发券规格的参考，不能作为人群的识别特征。
> 2. **规模要按乘法预估**：独立条件下，多个条件叠加后人数会迅速变少。参考方案里"高收入 且 I>70 且 F<40 且 M<50"这一组，第 4 步实测只剩 **6 人**，正好印证这条预估。

**顺带一句**：收入与消费的独立性不是这份数据的"洞察"，而是模拟数据的生成方式决定的——两列各自随机生成，自然不相关。真实业务里收入与消费通常正相关，换数据后这条要重测。
''', "markdown")

setcell(13, '''
### 结论：切点是固定分值，三档并不等分 ⚠️

这组阈值写死在规则里，不是从数据算的。跑出来的档位人数：

| 维度 | 切点 | 低档 | 中档 | 高档 | 中档占比 |
|---|---|---|---|---|---|
| R 最近度 | 40 / 60 | 430 | 193 | 377 | 19.3% |
| F 频率 | 40 / 60 | 384 | 205 | 411 | 20.5% |
| M 消费力 | 40 / 60 | 397 | 206 | 397 | 20.6% |
| I 意向 | 60 / 70 / 80 | >60 共 311 人 | 60~70 共 124 人 | >70 共 187 人 | — |

三点读数：

1. **中档只占两成**，不是三分法的 33%。40 和 60 在 0~100 分制上是等距的，但这份数据的分数分布接近均匀，于是低档 38%~43%、高档 38%~41%，中间只夹一条 19%~21% 的窄带。
2. **中档窄，是"一般用户"偏大的直接原因**：分层的 8 条基础规则没有一条为中档而写，只要某一维落进 40~60，这个组合就无处可去。实测全表 **48.9%** 的人至少有一维落在中档。
3. **I 是钟形**：浏览时长与页数近似正态，等权合成后集中在中间。>60 只有 311 人、>70 只有 187 人、>80 只有 71 人（7.1%），所以补丁里"I>80"这类条件天然稀少。

（F 的直方图是 **9 根离散的柱**，因为购买次数是整数、只取 1~9——离散变量按分值切会出现大量并列值，报告里要说明一句，否则会被问"为什么柱子是一根一根的"。）
''', "markdown")

setcell(21, '''
insights = []

# 洞察 1：消费分布性质
insights.append(
    f"1. 【分布形态】总消费均值 {df['Total_Spending'].mean():,.0f} 元、中位数 "
    f"{df['Total_Spending'].median():,.0f} 元，两者仅差 {abs(df['Total_Spending'].mean()/df['Total_Spending'].median()-1):.1%}，"
    f"偏度 {df['Total_Spending'].skew():+.3f}——分布近似均匀而非长尾，与真实电商消费的强右偏特征不符。"
)

# 洞察 2：高摩擦人群
insights.append(
    f"2. 【行为分层】Friction 前 25%（{len(hi)} 人）平均浏览 {hi['Pages_Viewed'].mean():.1f} 页，"
    f"是其余用户的 {hi['Pages_Viewed'].mean()/lo['Pages_Viewed'].mean():.1f} 倍；"
    f"但平均仅购买 {hi['Purchase_Frequency'].mean():.1f} 次，不足其余用户"
    f"（{lo['Purchase_Frequency'].mean():.1f} 次）的三分之一，意向得分反高 "
    f"{hi['I_Score'].mean()-lo['I_Score'].mean():.0f} 分——存在明确的'高意向低转化'群体。"
)

# 洞察 3：收入与消费的关系
_p_hi = (df["Income_Level"] == "High").mean()
insights.append(
    f"3. 【变量关系】收入与总消费相关系数 {df['Income'].corr(df['Total_Spending']):+.3f}，"
    f"高收入低消费人群占 {hi_lo.mean():.1%}（{int(hi_lo.sum())} 人），与两列独立时的理论值 "
    f"{_p_hi*0.33:.1%} 几乎一致——收入与消费近乎独立，收入不能作为消费力的代理指标，"
    f"仅可作交叉标签使用。"
)

for x in insights:
    print(x)
    print()
''', "code")

setcell(22, '''
### 补充：验收未通过的项（要如实记录）

大纲原计划："验证长尾 → 佐证不能按均值切"。**这一项没通过**，因为数据不是长尾。

处理方式不是删掉这张图，而是**改结论**：

- ❌ 原结论："长尾分布证明均值不可用"
- ✅ 新结论："分布均匀（反证数据为模拟生成），因此分档不能依赖分布形状——改用固定分值 40 / 60（沿用参考方案），收入的档位用 q33 / q66，摩擦度用 q60"

**报告里保留这个过程比保留结论更有价值**——它证明分析是"数据驱动"而不是"预设结论找证据"。这也是第 9 节局限声明的素材。
''', "markdown")

setcell(24, '''
decisions = pd.DataFrame([
    {"步骤": "第 4 步 分层",
     "原计划": "阈值用分位数，理由是消费长尾",
     "EDA 后调整": "改用固定分值 40 / 60（沿用参考方案），收入用 q33/q66，摩擦用 q60",
     "触发依据": "偏度 0.003，非长尾；分布形状撑不住分位切分"},
    {"步骤": "第 4 步 人群标签",
     "原计划": "纠结土豪 = 高收入 + 高意向 + 低购买",
     "EDA 后调整": "必须先做人数检查，规模过小的标签要么放宽条件、要么并入相邻人群",
     "触发依据": "高收入低消费 124 人 ≈ 随机水平（1.11 倍），条件叠加后实测只剩 6 人"},
    {"步骤": "第 5 步 验证",
     "原计划": "权重扰动 + 两半一致性",
     "EDA 后调整": "新增'数据真实性说明'，结论口径降级为方法演示",
     "触发依据": "两组独立证据指向模拟数据"},
])
print(decisions.to_string(index=False, max_colwidth=34))
''', "code")

json.dump(nb, open(P, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("patched round 2")
