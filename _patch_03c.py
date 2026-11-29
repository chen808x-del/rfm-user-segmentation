# -*- coding: utf-8 -*-
"""把 03_EDA 第 6 节的摩擦度分析从 q75 统一到 q60（与分层补丁同一条门槛）"""
import json

P = "03_EDA.ipynb"
nb = json.load(open(P, encoding="utf-8"))


def setcell(i, text):
    nb["cells"][i]["source"] = text.strip("\n").splitlines(True)


# ---------- cell 17：说明文字 ----------
setcell(17, '''
## 6. 高摩擦人群画像：这批人到底长什么样？

### 为什么要单独看这群人

`Friction = 页数 ÷ (购买次数 + 1)` 是我在第 2 步自创的指标，**自创指标必须证明它真的区分出了两类人**，否则只是往表里塞了一列噪声。

验证方法：直接用**第 4 步分层补丁里的同一条门槛**——`Friction > q60`——把样本一分为二，逐项对比。不另设阈值，第 4 步"犹豫型潜力用户"筛的就是这一批人，所以这里的画像就是那类人的画像。

> 为什么还留一个"其余组"：单看"平均 33.8 页"判断不了这是高还是低，任何绝对数都需要参照系。一分为二时其余用户就是天然基准，不需要再引入第三个阈值。

这里要产出**大纲要求的第一个数字**：高摩擦人群的浏览页数 vs 购买频率。
''')

# ---------- cell 18：代码 ----------
setcell(18, '''
Q60 = df["Friction"].quantile(0.60)          # 与第 4 步分层补丁同一条门槛
df["_hi_fric"] = df["Friction"] > Q60        # 严格大于，与补丁规则完全一致
hi, lo = df[df["_hi_fric"]], df[~df["_hi_fric"]]

rows = []
for col, name in [("Pages_Viewed", "平均浏览页数"), ("Purchase_Frequency", "平均购买次数"),
                  ("Time_Spent_on_Site_Minutes", "平均浏览时长(分)"), ("Total_Spending", "平均总消费"),
                  ("Average_Order_Value", "平均客单价"), ("I_Score", "意向得分 I"),
                  ("M_Score", "消费力得分 M")]:
    a, b = hi[col].mean(), lo[col].mean()
    rows.append({"指标": name, f"高摩擦组({len(hi)}人)": round(a, 1), f"其余组({len(lo)}人)": round(b, 1),
                 "绝对差": round(a - b, 1), "相对变化": f"{(a - b) / b:+.1%}"})

cmp = pd.DataFrame(rows)
print(f"切分阈值: Friction > {Q60:.2f}（q60，与分层补丁同一条线） → 高摩擦组 {len(hi)} 人，占 {len(hi)/len(df):.1%}")
print()
print(cmp.to_string(index=False))

# 差异可视化（相对变化，便于跨量纲比较）
fig, ax = plt.subplots(figsize=(9, 5))
diffs = [(r["指标"], float(r["相对变化"].rstrip("%"))) for _, r in cmp.iterrows()]
names, vals = zip(*diffs)
colors = ["#E45756" if v < 0 else "#4C78A8" for v in vals]
ax.barh(names, vals, color=colors, height=0.6)
ax.axvline(0, color="#333", lw=1)
for i, v in enumerate(vals):
    ax.text(v + (2 if v >= 0 else -2), i, f"{v:+.0f}%", va="center",
            ha="left" if v >= 0 else "right", fontsize=9)
ax.set_xlabel("相对其余组的变化（%）")
ax.set_title(f"高摩擦人群（{len(hi)} 人，Friction > q60={Q60:.2f}）vs 其余 {len(lo)} 人", fontsize=13, pad=12)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/03_friction_profile.png", dpi=130, bbox_inches="tight")
plt.show()
''')

# ---------- cell 19：结论 ----------
setcell(19, '''
### 结论：Friction 指标有效，且揭示了这批人的真实身份 ✅

门槛 `Friction > 5.18`（q60，与分层补丁一致），高摩擦组 **400 人**、其余 600 人。

| 行为 | 高摩擦组（400 人） | 其余组（600 人） | 差异 |
|---|---|---|---|
| 浏览页数 | **33.8 页** | 18.2 页 | **+86%** |
| 购买次数 | **2.6 次** | 6.0 次 | **−57%** |
| 意向得分 I | **58.8** | 42.6 | **+16.2 分** |
| 浏览时长 | 297.0 分 | 297.6 分 | −0.2% |
| 总消费 | 2,578 元 | 2,537 元 | +1.6% |
| 客单价 | 103.6 元 | 104.4 元 | −0.8% |

**翻得多，但没有待得久**——这是最反直觉的一处：浏览页数多 86%，停留时长却几乎完全一样（−0.2%）。也就是说这批人不是"泡在站内"，而是**在同样的时间里翻了近两倍的页**，典型表现是来回比价、反复跳转。若只看时长，这批人会被完全漏掉；`Friction` 用"页数 ÷ 购买次数"恰好绕开了这个盲区。

**买得少，但花的钱不少**：购买次数只有其余用户的 43%，总消费却略高（+1.6%），客单价还略低（−0.8%）。花得多、买得少、单价更低——意味着每一单都是反复权衡后才下的，而不是随手下的。

**对营销的直接含义**：他们缺的不是钱，也不是兴趣（I 高 16 分），而是**临门一脚的决策推力**。所以对他们用大额券是浪费（本来就会买，只是慢），真正有效的是限时券（制造紧迫感）、客服答疑（消除最后疑虑）、详情页优化（补充决策信息）。**这就是"券规格由人群行为决定，而不是由收入决定"的具体例证。**

> 这一节的数字进报告时，可以直接写成："Friction > q60（5.18）的用户共 400 人，平均浏览 33.8 页、仅购买 2.6 次：浏览深度是其余用户的 1.9 倍，购买频次只有 43%，意向得分高 16 分，构成明确的'高意向低转化'群体。"
''')

# ---------- cell 21：洞察 2 ----------
s21 = "".join(nb["cells"][21]["source"])
old21 = '''    f"2. 【行为分层】Friction 前 25%（{len(hi)} 人）平均浏览 {hi['Pages_Viewed'].mean():.1f} 页，"
    f"是其余用户的 {hi['Pages_Viewed'].mean()/lo['Pages_Viewed'].mean():.1f} 倍；"
    f"但平均仅购买 {hi['Purchase_Frequency'].mean():.1f} 次，不足其余用户"
    f"（{lo['Purchase_Frequency'].mean():.1f} 次）的三分之一，意向得分反高 "
    f"{hi['I_Score'].mean()-lo['I_Score'].mean():.0f} 分——存在明确的'高意向低转化'群体。"'''
new21 = '''    f"2. 【行为分层】Friction > q60（{len(hi)} 人）平均浏览 {hi['Pages_Viewed'].mean():.1f} 页，"
    f"是其余用户的 {hi['Pages_Viewed'].mean()/lo['Pages_Viewed'].mean():.1f} 倍；"
    f"但平均仅购买 {hi['Purchase_Frequency'].mean():.1f} 次，只有其余用户"
    f"（{lo['Purchase_Frequency'].mean():.1f} 次）的 {hi['Purchase_Frequency'].mean()/lo['Purchase_Frequency'].mean():.0%}，"
    f"意向得分反高 {hi['I_Score'].mean()-lo['I_Score'].mean():.0f} 分——存在明确的'高意向低转化'群体。"'''
if old21 in s21:
    nb["cells"][21]["source"] = s21.replace(old21, new21).splitlines(True)
    print("cell 21 已更新")
else:
    print("!! cell 21 未命中，需手工核对")

# ---------- cell 25：小结 ----------
s25 = "".join(nb["cells"][25]["source"])
s25 = s25.replace("高摩擦行为差（+62% / −71%）", "高摩擦行为差（+86% / −57%，门槛 q60）")
s25 = s25.replace('3. Friction 的分布画像（第 6 节）——"犹豫型潜力用户"的候选池',
                  '3. Friction 的分布画像（第 6 节，门槛 q60 与补丁同线）——直接就是"犹豫型潜力用户"的候选池')
nb["cells"][25]["source"] = s25.splitlines(True)

json.dump(nb, open(P, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("写入完成")
