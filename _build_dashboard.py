# -*- coding: utf-8 -*-
"""生成单文件 BI 看板：内嵌 1000 用户数据、3 个区块、原生 SVG 图表，无外部依赖。"""
import json
import pandas as pd

BASE = r"C:/Users/ASUS/Desktop/项目1"
OUT = BASE + "/bi_dashboard.html"

df = pd.read_csv(BASE + "/data/users_segments.csv")

keep = ["User_ID", "User_Segment", "Segment_Base", "R_Score", "F_Score", "M_Score",
        "I_Score", "Final_Score", "Income_Level", "Friction", "Average_Order_Value",
        "Total_Spending", "Income", "Purchase_Frequency"]
data = df[keep].copy()
for c in ["R_Score", "F_Score", "M_Score", "I_Score", "Final_Score", "Friction"]:
    data[c] = data[c].round(1)
data["Income"] = data["Income"].round(0).astype(int)
records = data.to_dict(orient="records")

order = df["User_Segment"].value_counts().index.tolist()
core_segs = ["重要价值用户", "核心VIP", "重要保持用户"]
pot_segs = ["重要发展用户", "高潜沉睡用户", "纠结土豪", "犹豫型潜力用户"]

rules = {
    "重要价值用户": "基础规则：R>60 且 F>60 且 M>60",
    "重要发展用户": "基础规则：R>60 且 M>60 且 F<40",
    "重要保持用户": "基础规则：R<40 且 F>60 且 M>60",
    "重要挽留用户": "基础规则：R<40 且 M>60",
    "一般发展用户": "基础规则：R>60 且 F>40 且 M<40",
    "一般维持用户": "基础规则：R>60 且 F<40 且 M<40",
    "低价值用户": "基础规则：R<40 且 F<40 且 M<40",
    "一般用户": "兜底规则：以上 7 条基础规则均未命中",
    "高潜沉睡用户": "补丁 1：基础∈{低价值, 一般维持} 且 收入=高 且 I>60",
    "纠结土豪": "补丁 2：收入=高 且 I>70 且 F<40 且 M<50",
    "犹豫型潜力用户": "补丁 3：基础∈{一般维持, 一般发展} 且 I>80 且 摩擦度>q60",
    "隐形活跃者": "补丁 4：收入=低 且 I>70 且 F<40",
    "高潜流失客": "补丁 5：收入=高 且 R<40 且 M>50",
    "核心VIP": "补丁 6：M>70 且 F>70 且 I>60",
    "羊毛党/低值": "补丁 7：收入=低 且 I<40 且 M<40",
}

q60 = df["Friction"].quantile(0.60)
fmax = float(df["Friction"].max())
aov = float(df["Average_Order_Value"].mean())
total_spend = int(df["Total_Spending"].sum())

tpl = r'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RFM 用户分层看板</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f5f6f8;color:#1f2329;font-family:system-ui,-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;font-size:13px;line-height:1.6}
.wrap{max-width:1360px;margin:0 auto;padding:24px 28px 48px}
h1{font-size:20px;font-weight:500;margin:0}
h2{font-size:15px;font-weight:500;margin:0}
h3{font-size:13px;font-weight:500;margin:0 0 8px}
.muted{color:#8a9099;font-size:12px}
.card{background:#fff;border:1px solid #e5e7eb;border-radius:10px;padding:18px 20px;margin-bottom:16px}
.sec-head{display:flex;align-items:baseline;justify-content:space-between;margin-bottom:14px}
.kpis{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:12px}
.kpi{background:#f8f9fb;border-radius:8px;padding:12px 14px}
.kpi .lab{font-size:12px;color:#8a9099}
.kpi .val{font-size:22px;font-weight:500;margin-top:2px}
.merge{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:18px;align-items:stretch}
.seglist{display:flex;flex-direction:column;overflow:auto;border:1px solid #eceef1;border-radius:8px;padding:6px}
.segbar{display:flex;align-items:center;gap:8px;padding:6px 7px;border-radius:6px;cursor:pointer;margin-bottom:2px;flex:1}
.segbar:hover{background:#f3f6fa}
.segbar.on{background:#e6f1fb}
.segbar .nm{width:96px;flex:none;text-align:right;font-size:12px;white-space:nowrap}
.segbar .track{flex:1;background:#eef0f3;border-radius:4px;height:14px;overflow:hidden}
.segbar .fill{display:block;height:100%;border-radius:4px;background:#9ca3af}
.segbar.on .fill{background:#185FA5}
.segbar .on-num{color:#185FA5}
.segbar .num{width:30px;flex:none;text-align:right;font-size:12px;font-variant-numeric:tabular-nums}
.rightcol{min-width:0}
.metro{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin-bottom:12px}
.metro .m{background:#f8f9fb;border-radius:8px;padding:10px 12px}
.metro .m .lab{font-size:11px;color:#8a9099}
.metro .m .val{font-size:17px;font-weight:500;font-variant-numeric:tabular-nums}
.radar-wrap{border:1px solid #eceef1;border-radius:8px;padding:10px;background:#fff}
.radar-wrap svg{display:block;max-height:300px;width:auto;max-width:100%;margin:0 auto}
.logic{border:1px solid #eceef1;border-radius:8px;padding:14px;background:#fbfcfd;margin-top:12px}
.logic .blk{margin-bottom:14px}
.logic .blk:last-child{margin-bottom:0}
.logic .cap{font-size:12px;color:#6b7280;margin-bottom:6px}
.incrow{display:flex;align-items:center;gap:8px;margin-bottom:6px}
.incrow:last-child{margin-bottom:0}
.incrow .nm{width:22px;flex:none;font-size:11px;color:#6b7280}
.incrow .track{flex:1;height:16px;background:#eef0f3;border-radius:3px;overflow:hidden}
.incrow .fill{display:block;height:100%;border-radius:3px}
.incrow .pct{width:34px;flex:none;text-align:right;font-size:11px;color:#374151;font-variant-numeric:tabular-nums}
.hpbar{position:relative;height:16px;background:#eef0f3;border-radius:4px;margin:16px 0 4px}
.hpfill{position:absolute;left:0;top:0;height:100%;background:#185FA5;border-radius:4px 0 0 4px}
.hpbase{position:absolute;top:-5px;width:2px;height:26px;background:#1f2329}
.hplab{position:absolute;top:-21px;transform:translateX(-50%);font-size:11px;color:#1f2329;white-space:nowrap}
.back{display:none;font-size:12px;color:#185FA5;cursor:pointer;margin-bottom:8px}
.back.on{display:block}
.tbl-tools{display:flex;gap:10px;align-items:center;margin:14px 0 8px}
input[type=text]{border:1px solid #d1d5db;border-radius:6px;padding:5px 9px;font-size:12px;width:190px;font-family:inherit}
button{border:1px solid #d1d5db;background:#fff;border-radius:6px;padding:5px 11px;font-size:12px;cursor:pointer;font-family:inherit;color:#374151}
button:hover{background:#f3f6fa}
.tblbox{max-height:300px;overflow:auto;border:1px solid #eceef1;border-radius:8px}
table{width:100%;border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums}
th{position:sticky;top:0;background:#f8f9fb;text-align:right;padding:7px 9px;font-weight:500;color:#6b7280;border-bottom:1px solid #e5e7eb;cursor:pointer;white-space:nowrap}
th:first-child,td:first-child{text-align:left}
td{padding:6px 9px;text-align:right;border-bottom:1px solid #f1f2f4;white-space:nowrap}
tr{cursor:pointer}
tr:hover td{background:#f3f6fa}
tr.on td{background:#e6f1fb}
.roi{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.1fr) minmax(0,1fr);gap:22px;align-items:start}
.slider{margin-bottom:18px}
.slider .row{display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px}
.slider .row b{font-weight:500;font-variant-numeric:tabular-nums}
input[type=range]{width:100%;accent-color:#185FA5;margin:0}
.verdict{background:#f8f9fb;border-radius:8px;padding:14px}
.verdict .big{font-size:16px;font-weight:500;margin:8px 0}
.verdict .kv{display:flex;justify-content:space-between;padding:4px 0;font-size:12px;border-bottom:1px solid #eceef1}
.verdict .kv:last-child{border-bottom:0}
@media(max-width:1100px){.kpis{grid-template-columns:repeat(3,1fr)}.roi{grid-template-columns:1fr}.merge{grid-template-columns:1fr}}
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <h1>RFM 用户分层看板</h1>
  </div>

  <div class="card">
    <div class="sec-head"><h2>1 全局 KPI</h2></div>
    <div class="kpis" id="kpis"></div>
  </div>

  <div class="card">
    <div class="sec-head"><h2>2 用户分层</h2></div>
    <div class="merge">
      <div class="seglist" id="seglist"></div>
      <div class="rightcol">
        <div class="metro" id="metro"></div>
        <div class="back" id="back">← 返回分层均值雷达</div>
        <div class="radar-wrap" id="radar"></div>
        <div class="logic" id="logic"></div>
      </div>
    </div>
    <div class="tbl-tools">
      <input type="text" id="q" placeholder="搜索用户 ID / 基础标签">
      <button id="exp">导出当前分层 CSV</button>
      <span class="muted" id="cnt"></span>
    </div>
    <div class="tblbox"><table id="tbl"><thead></thead><tbody></tbody></table></div>
  </div>

  <div class="card">
    <div class="sec-head"><h2>3 ROI 模拟器</h2></div>
    <div class="roi">
      <div>
        <div class="slider"><div class="row"><span>模型准确率 a（核心与潜力均打折）</span><b id="v-a">100%</b></div><input type="range" id="s-a" min="0" max="100" value="100"></div>
        <div class="slider"><div class="row"><span>方案 A 提升率（前 20% 用户）</span><b id="v-la">10%</b></div><input type="range" id="s-la" min="0" max="30" value="10"></div>
        <div class="slider"><div class="row"><span>方案 B 核心提升率</span><b id="v-lc">10%</b></div><input type="range" id="s-lc" min="0" max="30" value="10"></div>
        <div class="slider"><div class="row"><span>方案 B 潜力提升率</span><b id="v-lp">19%</b></div><input type="range" id="s-lp" min="0" max="50" value="19"></div>
      </div>
      <div id="bars"></div>
      <div class="verdict" id="verdict"></div>
    </div>
  </div>
</div>

<script>
const DATA = __DATA__;
const ORDER = __ORDER__;
const CORE = __CORE__;
const POT = __POT__;
const AOV = __AOV__;
const Q60 = __Q60__;
const FMAX = __FMAX__;
const BASE_PCT = Q60 / FMAX * 100;
const N_CORE = 109, N_POT = 73, COST_A = 2000, COST_B = 1820, N_A = 200;
const ALL = {R_Score:0,F_Score:0,M_Score:0,I_Score:0};
["R_Score","F_Score","M_Score","I_Score"].forEach(k=>ALL[k]=DATA.reduce((s,d)=>s+d[k],0)/DATA.length);
const ROLE = s => CORE.includes(s) ? '核心池' : POT.includes(s) ? '潜力池' : '其他';
const fmt = (x,n=1) => Number(x).toFixed(n);
let cur = ORDER[0], userMode = false, curUser = null, sortKey = 'R_Score', sortAsc = false;

function kpis(){
  const total = DATA.reduce((s,d)=>s+d.Total_Spending,0);
  const items = [['总用户',DATA.length],['分层数',ORDER.length],['核心池人数',N_CORE],['潜力池人数',N_POT],['总消费','¥'+total.toLocaleString()],['平均客单价','¥'+fmt(AOV,2)]];
  document.getElementById('kpis').innerHTML = items.map(x=>`<div class="kpi"><div class="lab">${x[0]}</div><div class="val">${x[1]}</div></div>`).join('');
}

function bars(){
  const rows = ORDER.map(s=>({s,n:DATA.filter(d=>d.User_Segment===s).length}));
  const max = Math.max(...rows.map(r=>r.n));
  document.getElementById('seglist').innerHTML = rows.map(r=>`
    <div class="segbar ${r.s===cur?'on':''}" data-seg="${r.s}">
      <span class="nm">${r.s}</span>
      <span class="track"><span class="fill" style="width:${(r.n/max*100).toFixed(1)}%"></span></span>
      <span class="num ${r.s===cur?'on-num':''}">${r.n}</span>
    </div>`).join('');
  document.querySelectorAll('#seglist .segbar').forEach(el=>el.onclick=()=>select(el.dataset.seg));
}

function select(s){cur=s;userMode=false;curUser=null;document.getElementById('back').classList.remove('on');render();}

function radar(vals, cmp, labels){
  const cx=160,cy=132,R=98;
  const pts=(arr)=>arr.map((v,i)=>{const a=-Math.PI/2+i*Math.PI/2;return [cx+Math.cos(a)*R*v/100,cy+Math.sin(a)*R*v/100];});
  const poly=(p)=>p.map(q=>q.map(v=>fmt(v,1)).join(',')).join(' ');
  const grid=[25,50,75,100].map(t=>`<polygon points="${poly(pts([t,t,t,t]))}" fill="none" stroke="#e5e7eb" stroke-width="1"/>`).join('');
  const ax=pts([100,100,100,100]).map(p=>`<line x1="${cx}" y1="${cy}" x2="${p[0]}" y2="${p[1]}" stroke="#e5e7eb"/>`).join('');
  const lp=pts(labels.map(()=>100));
  const lab=labels.map((t,i)=>{
    const p=lp[i];let x=p[0],y=p[1],anc='middle';
    if(i===0){y-=10}else if(i===1){x+=8;anc='start'}else if(i===2){y+=18}else{x-=8;anc='end'}
    return `<text x="${x}" y="${y}" text-anchor="${anc}" font-size="12" fill="#6b7280">${t}</text>`;
  }).join('');
  return `<svg viewBox="0 0 320 270" width="100%" role="img"><title>用户画像雷达图</title>
  ${grid}${ax}
  <polygon points="${poly(pts(cmp))}" fill="none" stroke="#9ca3af" stroke-width="1.5" stroke-dasharray="4 3"/>
  <polygon points="${poly(pts(vals))}" fill="#378ADD" fill-opacity="0.22" stroke="#185FA5" stroke-width="2"/>
  ${pts(vals).map(p=>`<circle cx="${p[0]}" cy="${p[1]}" r="3" fill="#185FA5"/>`).join('')}
  ${lab}</svg>`;
}

function logicPanel(list, seg){
  const inc=list.reduce((a,d)=>{a[d.Income_Level]=(a[d.Income_Level]||0)+1;return a;},{});
  const hi=(inc.High||0)/list.length, mid=(inc.Mid||0)/list.length, lo=(inc.Low||0)/list.length;
  const fr=list.reduce((s,d)=>s+d.Friction,0)/list.length;
  const col={High:'#185FA5',Mid:'#185FA5',Low:'#185FA5'};
  const incRow=(nm,v,c)=>`<div class="incrow"><span class="nm">${nm}</span><span class="track"><span class="fill" style="width:${(v*100).toFixed(1)}%;background:${c}"></span></span><span class="pct">${(v*100).toFixed(0)}%</span></div>`;
  return `<h3>分层逻辑说明 · ${seg}</h3>
  <div class="blk"><div class="cap">收入档构成</div>
    ${incRow('高',hi,col.High)}${incRow('中',mid,col.Mid)}${incRow('低',lo,col.Low)}
  </div>
  <div class="blk"><div class="cap">摩擦度</div>
    <div style="font-size:12px">本类均值 <b>${fmt(fr,2)}</b>　基准 <b>${fmt(Q60,2)}</b></div>
    <div class="hpbar"><div class="hpfill" style="width:${(fr/FMAX*100).toFixed(1)}%"></div><div class="hpbase" style="left:${BASE_PCT.toFixed(1)}%"></div><div class="hplab" style="left:${BASE_PCT.toFixed(1)}%">基准</div></div>
  </div>`;
}

function table(list){
  const q=document.getElementById('q').value.trim().toLowerCase();
  let rows=list.filter(d=>!q||d.User_ID.toLowerCase().includes(q)||d.Segment_Base.toLowerCase().includes(q));
  rows=[...rows].sort((a,b)=>(a[sortKey]>b[sortKey]?1:-1)*(sortAsc?1:-1));
  document.getElementById('tbl').querySelector('thead').innerHTML=['用户ID','基础标签','R','F','M','I','收入档','摩擦','AOV','消费额'].map(k=>`<th data-k="${k}">${k}</th>`).join('');
  const keys=['User_ID','Segment_Base','R_Score','F_Score','M_Score','I_Score','Income_Level','Friction','Average_Order_Value','Total_Spending'];
  document.getElementById('tbl').querySelector('tbody').innerHTML=rows.map(d=>`<tr data-id="${d.User_ID}" class="${curUser===d.User_ID?'on':''}">`+keys.map(k=>`<td>${typeof d[k]==='number'?(k==='Total_Spending'?d[k].toLocaleString():fmt(d[k],1)):d[k]}</td>`).join('')+'</tr>').join('');
  document.querySelectorAll('#tbl tbody tr').forEach(tr=>tr.onclick=()=>showUser(tr.dataset.id));
  document.querySelectorAll('#tbl th').forEach(th=>th.onclick=()=>{
    const map={'用户ID':'User_ID','基础标签':'Segment_Base','R':'R_Score','F':'F_Score','M':'M_Score','I':'I_Score','收入档':'Income_Level','摩擦':'Friction','AOV':'Average_Order_Value','消费额':'Total_Spending'};
    const k=map[th.textContent];sortAsc=sortKey===k?!sortAsc:false;sortKey=k;table(list);
  });
  document.getElementById('cnt').textContent=`显示 ${rows.length} / ${list.length} 人`;
  return rows;
}

function showUser(id){
  curUser=id;userMode=true;document.getElementById('back').classList.add('on');render();
}

function render(){
  const list=DATA.filter(d=>d.User_Segment===cur);
  bars();
  const n=list.length, avg=k=>list.reduce((s,d)=>s+d[k],0)/n;
  document.getElementById('metro').innerHTML=[
    ['人数 / 占比',`${n} / ${(n/10).toFixed(1)}%`],
    ['平均客单价',`¥${fmt(avg('Average_Order_Value'),1)}`],
    ['平均综合分',fmt(avg('Final_Score'),1)],
    ['高收入占比',`${(list.filter(d=>d.Income_Level==='High').length/n*100).toFixed(0)}%`]
  ].map(x=>`<div class="m"><div class="lab">${x[0]}</div><div class="val">${x[1]}</div></div>`).join('');
  const names=['R 近期','F 频率','M 金额','I 意向'];
  if(userMode&&curUser){
    const u=list.find(d=>d.User_ID===curUser);
    document.getElementById('radar').innerHTML=radar([u.R_Score,u.F_Score,u.M_Score,u.I_Score],[avg('R_Score'),avg('F_Score'),avg('M_Score'),avg('I_Score')],names);
  }else{
    document.getElementById('radar').innerHTML=radar([avg('R_Score'),avg('F_Score'),avg('M_Score'),avg('I_Score')],[ALL.R_Score,ALL.F_Score,ALL.M_Score,ALL.I_Score],names);
  }
  document.getElementById('logic').innerHTML=logicPanel(list,cur);
  window._tblRows=table(list);
}

function roi(){
  const a=+document.getElementById('s-a').value/100;
  const la=+document.getElementById('s-la').value/100;
  const lc=+document.getElementById('s-lc').value/100;
  const lp=+document.getElementById('s-lp').value/100;
  document.getElementById('v-a').textContent=(a*100).toFixed(0)+'%';
  document.getElementById('v-la').textContent=(la*100).toFixed(0)+'%';
  document.getElementById('v-lc').textContent=(lc*100).toFixed(0)+'%';
  document.getElementById('v-lp').textContent=(lp*100).toFixed(0)+'%';
  const roiA=N_A*la*AOV/COST_A;
  const per=(N_CORE*lc+N_POT*lp)*AOV;
  const roiB=a*per/COST_B;
  const astar=per>0?roiA*COST_B/per:Infinity;
  const max=Math.max(2,roiA*1.25,roiB*1.25);
  const h=v=>Math.max(0,Math.min(200,v/max*200));
  const y=v=>210-h(v);
  const win=roiB>=roiA;
  const bc=win?'#2E9E5B':'#D93F3F';
  document.getElementById('bars').innerHTML=`<svg viewBox="0 0 340 250" width="100%" role="img"><title>方案 A 与方案 B 的 ROI 对比</title>
    <line x1="40" y1="210" x2="330" y2="210" stroke="#9ca3af"/>
    <rect x="90" y="${y(roiA)}" width="72" height="${h(roiA)}" fill="#185FA5" rx="3"/>
    <rect x="220" y="${y(roiB)}" width="72" height="${h(roiB)}" fill="${bc}" rx="3"/>
    <text x="126" y="${y(roiA)-7}" text-anchor="middle" font-size="14" fill="#1f2329">${roiA.toFixed(2)}</text>
    <text x="256" y="${y(roiB)-7}" text-anchor="middle" font-size="14" fill="#1f2329">${roiB.toFixed(2)}</text>
    <text x="126" y="228" text-anchor="middle" font-size="12" fill="#6b7280">方案 A</text>
    <text x="256" y="228" text-anchor="middle" font-size="12" fill="#6b7280">方案 B</text>
    <text x="20" y="214" font-size="10" fill="#9ca3af">0</text></svg>`;
  document.getElementById('verdict').innerHTML=`<h3>实时结论</h3>
    <div class="kv"><span>方案 A ROI</span><b>${roiA.toFixed(3)}</b></div>
    <div class="kv"><span>方案 B ROI</span><b>${roiB.toFixed(3)}</b></div>
    <div class="kv"><span>盈亏平衡准确率 a*</span><b>${isFinite(astar)?(astar*100).toFixed(0)+'%':'∞'}</b></div>
    <div class="big" style="color:${win?'#185FA5':'#A32D2D'}">${win?'方案 B 胜出':'方案 A 胜出'}</div>
    <div class="muted">${isFinite(astar)?(astar<=1?`准确率 ≥ ${(astar*100).toFixed(0)}% 时 B 追平 A`:`需准确率 ${(astar*100).toFixed(0)}%（>100%，当前不可达）`):'提升率均为 0，B 无收益'}</div>`;
}

document.getElementById('back').onclick=()=>{userMode=false;curUser=null;document.getElementById('back').classList.remove('on');render();};
document.getElementById('q').oninput=()=>table(DATA.filter(d=>d.User_Segment===cur));
document.getElementById('exp').onclick=()=>{
  const rows=window._tblRows||[];
  const cols=['User_ID','User_Segment','Segment_Base','R_Score','F_Score','M_Score','I_Score','Income_Level','Friction','Average_Order_Value','Total_Spending'];
  const csv='\ufeff'+cols.join(',')+'\n'+rows.map(d=>cols.map(c=>d[c]).join(',')).join('\n');
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));a.download=cur+'_users.csv';a.click();URL.revokeObjectURL(a.href);
};
['s-a','s-la','s-lc','s-lp'].forEach(id=>document.getElementById(id).oninput=roi);
kpis();bars();render();roi();
</script>
</body>
</html>
'''

html = (tpl.replace("__DATA__", json.dumps(records, ensure_ascii=False))
        .replace("__ORDER__", json.dumps(order, ensure_ascii=False))
        .replace("__CORE__", json.dumps(core_segs, ensure_ascii=False))
        .replace("__POT__", json.dumps(pot_segs, ensure_ascii=False))
        .replace("__AOV__", f"{aov:.2f}")
        .replace("__Q60__", f"{q60:.2f}")
        .replace("__FMAX__", f"{fmax:.2f}"))

with open(OUT, "w", encoding="utf-8") as f:
    f.write(html)

bi = df[["User_ID", "User_Segment", "Segment_Base", "R_Score", "F_Score", "M_Score",
         "I_Score", "Final_Score", "Income_Level", "Friction", "Average_Order_Value",
         "Total_Spending"]].copy()
bi.to_csv(BASE + "/data/rfm_result_for_bi.csv", index=False, encoding="utf-8-sig")

print("written:", OUT, len(html), "chars")
print("data rows:", len(records), "| order:", len(order))
