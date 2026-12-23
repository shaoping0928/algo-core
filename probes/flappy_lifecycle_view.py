"""Render recorded Flappy training traces as a self-contained, offline page.

    python -m probes.flappy_lifecycle_view results/flappy_rule_path_20261222
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_view(folder: Path) -> Path:
    """Read existing traces only. Do not import models or repeat any training."""
    folder = Path(folder)
    paths = sorted(folder.glob("trace_*.json"))
    if not paths:
        raise FileNotFoundError(f"{folder} 中没有 trace_*.json")
    evaluations = {p.name: p for p in folder.glob("eval160_*.json")}
    replay_path = folder / "replay.json"
    replays = json.loads(replay_path.read_text(encoding="utf8")) if replay_path.exists() else {}
    traces = []
    for path in paths:
        run = json.loads(path.read_text(encoding="utf-8-sig"))
        if not run.get("rounds"):
            raise ValueError(f"{path.name} 缺少训练轮次")
        run["rounds"].sort(key=lambda row: row["round"])
        key = f"{run['ref']}:{run['mode']}:{run['seed']}"
        for record in replays.get(key, []):
            index = record["round"] - 1
            row = run["rounds"][index]
            for rule in row["rules"] + row.get("shadow_rules", []):
                if rule["id"] in record["losses"]:
                    rule["coverage"] = record["losses"][rule["id"]]
            if index:
                tests = {t["step"]: t for t in record["command_tests"]}
                for sample in run["rounds"][index - 1]["samples"]:
                    if sample["step"] in tests:
                        sample["test"] = tests[sample["step"]]
        name = f"eval160_{run['ref']}_{run['mode']}_{run['seed']}.json"
        if name in evaluations:
            evaluation = json.loads(evaluations[name].read_text(encoding="utf-8-sig"))
            if evaluation.get("verified") is True:
                survived = {r["round"]: r["survived"] for r in evaluation["rounds"]}
                for row in run["rounds"]:
                    row["survived160"] = survived.get(row["round"])
        # Keep local paths out of the shareable file.
        for key in ("path", "reference"):
            run.pop(key, None)
        traces.append(run)
    payload = json.dumps(traces, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    # Expressions and reasons can contain arbitrary text, including HTML end tags.
    page = _PAGE.replace("__TRACES__", payload.replace("<", r"\u003c"))
    target = folder / "dashboard.html"
    target.write_text(page, encoding="utf-8")
    return target


_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Flappy · 规则与决策轨迹</title>
<style>
:root{--ink:#172c3e;--muted:#52687b;--line:#dce4e8;--bg:#f3f6f7;--teal:#096a61;--tint:#e2f4f0;--rust:#a23c25}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1296px,96%);margin:auto;padding:28px 0 40px}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(24px,3.4vw,36px);letter-spacing:-.03em}
h2{font-size:20px}h3{font-size:17px}
p+div,p+p,h2+p,h3+p{margin-top:6px}
.eyebrow{font-size:12px;font-weight:750;letter-spacing:.14em;color:var(--teal)}
.sub,small,label,summary{color:var(--muted);font-size:13px}
section,.controls{border:1px solid var(--line);background:white;padding:18px 20px;border-radius:12px;margin-top:16px}
.flex,.controls{display:flex;align-items:center;gap:12px;flex-wrap:wrap;justify-content:space-between}
.controls{position:sticky;top:0;z-index:4;border-color:#b0cbc9;padding:10px 16px;box-shadow:0 3px 8px #18384c0a;justify-content:flex-start}
label{display:flex;align-items:center;gap:6px}
button,select{font:inherit;color:inherit;border:0;border-radius:6px;cursor:pointer;background:transparent}
select{min-height:34px;padding:4px 10px;border:1px solid #bdcbd2;color:var(--ink);background:white}
button{padding:4px 9px;color:var(--teal);font-weight:600;white-space:nowrap}
button:hover,button:focus-visible,summary:hover{background:#d0ece6;color:#083f3c}
button[aria-pressed=true]{background:var(--teal);color:white}
summary{padding:5px 0;cursor:pointer;font-weight:600}
.scroll{max-width:100%;overflow:auto;margin:10px 0}
table{width:100%;border-collapse:separate;border-spacing:0;white-space:nowrap;font-size:14px}
td,th{padding:7px 9px;text-align:right;border-bottom:1px solid #e6ecef}
th{font-weight:650;color:var(--muted);background:#f3f6f8;font-size:13px}
th:first-child,td:first-child,.left{text-align:left}
.selected td{background:#edf8f6}
.tag{padding:2px 8px;border-radius:5px;font-size:13px;display:inline-block;color:var(--muted);background:#edf1f4;font-weight:600}
.good,.active,.on{background:var(--tint);color:var(--teal)}
.warn,.decayed,.muted{background:#fff1cf;color:#795109}
.bad,.absent{background:#fcece7;color:var(--rust)}
.code,code{font:14px/1.65 Consolas,"Microsoft YaHei",monospace;overflow-wrap:anywhere}
#finding{font-weight:600;color:var(--teal);margin:8px 0}
.bar{display:inline-block;width:112px;height:7px;margin-left:14px;vertical-align:middle;border-radius:8px;background:#dee8ea}
.bar i{display:block;background:#308f86;height:100%;border-radius:8px}
.split{display:grid;grid-template-columns:minmax(0,1.12fr) minmax(0,1fr);gap:20px;margin-top:10px}
.matrix{max-height:450px;margin:0}
.matrix th{position:sticky;top:0;z-index:1}
.matrix td,.matrix th{text-align:center;padding:5px}
.matrix td:first-child,.matrix th:first-child{position:sticky;left:0;background:#f8fafb}
.matrix th:first-child{z-index:2}
.matrix button{width:100%;min-width:73px;font-size:13px}
#evidence{padding:15px;background:#f7fafa;border:1px solid var(--line);border-radius:10px;min-width:0}
#evidence p{margin-top:7px}
#evidence code{display:block;margin:10px 0;padding:10px;background:white;border-left:3px solid #318e87;white-space:pre-wrap}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(112px,1fr));gap:6px;margin-top:8px}
.stats div{padding:6px 8px;background:white;border:1px solid #e1eaec;border-radius:6px}
.stats strong{display:block;font-size:18px}
#features{overflow-wrap:anywhere}
#features span{margin:3px 4px 3px 0}
#samples{max-height:420px}
#samples th{position:sticky;top:0}
#samples .flip{color:var(--rust);font-weight:700}
#samples tr.focus td{background:#fff5d9}
#fork{margin:9px 0;background:#f1f7f6;border-left:3px solid var(--teal);padding:8px 12px}
#fork:empty{display:none}
#evidence{scroll-margin-top:78px}
#comparison td,#comparison th{padding-top:4px;padding-bottom:4px}
@media(max-width:900px){.split{grid-template-columns:1fr}.matrix{max-height:300px}.controls{position:static}section{padding:14px}.bar{width:68px}}
@media print{body{background:white}.controls{position:static}.scroll{max-height:none;overflow:visible}table{font-size:11px}td,th{padding:3px}.split{display:block}}
</style>
</head>
<body><main>
<header>
<div class="eyebrow">FLAPPY　/　历史版本对照</div>
<h1>规则与决策轨迹</h1>
<p class="sub">从一次拟合后的规则状态，追到下一轮训练中的实际评分与抽样决策。</p>
<div id="examples"></div>
</header>
<section>
<div class="flex"><h2>各版本的历史存活帧数</h2><small id="verified"></small></div>
<p id="finding"></p>
<div id="comparison" class="scroll"></div>
<p class="sub">点击种子分数查看对应训练。分数沿用历史 5 局均值，每局上限 2,000 帧。✓ 表示训练轨迹与同版记录一致，≈ 表示与另一版本的记录一致，? 表示没有基准，× 表示不一致。此处核对动作、观测摘要与受罚数。</p>
<details><summary>配置和计数口径</summary>
<p class="sub">默认沿用该版本的参数。开启规则指显式打开边界和预期失败规则。静音保留学习并屏蔽两类规则的预测。旧配置同时恢复六项状态读出设置，打开边界规则并关闭截断 MC 续值。</p>
<p class="sub">“关闭”表示实际策略没有启用规则库。影子库独立学习相同回放，仅用于离线对照。“0”表示计数为零，“—”表示没有记录或不适用。末轮没有下一轮证据。抽样动作的变化不能用于推算整局分数。</p>
</details>
</section>
<div class="controls">
<label>版本与配置 <select id="version"></select></label>
<label>训练种子 <select id="seed"></select></label>
<label>拟合轮 <select id="round"></select></label>
<span id="status"></span>
</div>
<section>
<h2>逐轮训练</h2>
<div id="fork"></div>
<p class="sub" id="scope"></p>
<p class="sub">短评测单独统计每次拟合后 5 局中撑过前 160 步的局数。仅展示已核验的短评测，缺失时为“—”。上方历史分数使用完整评测。</p>
<p class="sub">本轮统计受罚次数与拟合后的规则状态。右侧显示下一轮的真实策略步数和评分条目。过滤与接管包含模拟分支及多个森林快照，不能按环境步数解释。</p>
<div id="rounds" class="scroll"></div>
<details><summary id="featureTitle">保留的特征列</summary><div id="features"></div>
<p class="sub">列号是筛选前的位置。下表按来源列合并原值与绝对值分裂。最新快照显示本轮建树情况，快照合计包含仍在参与预测的旧森林。分裂次数不能直接解释为对动作的贡献。</p>
<div id="splits" class="scroll"></div></details>
</section>
<section>
<div class="flex"><h2>单条规则的生命周期</h2><span class="sub" id="ruleCount"></span></div>
<p class="sub">点击单元格查看该轮条件、信用与下一轮证据。编号只在同一次训练内标识相同条件。重学表示旧规则被清空后重新发现同一条件。</p>
<div class="split"><div class="scroll matrix" id="timeline"></div><div id="evidence" aria-live="polite"></div></div>
</section>
<section>
<div class="flex"><h2>同一状态下的动作对照</h2><span class="sub" id="sampleTitle"></span></div>
<p class="sub">0 为不拍翅，1 为拍翅。“双库”强制启用两类规则与 0.8 门槛。“清零”仅保留门槛，“全关”同时绕过门槛，“取消门槛”保留规则输出。标红表示与原动作不同。</p>
<p class="sub">单条改选以“双库”为基准，保留门槛并移除一条规则。点击编号可查看该规则。均匀抽样与定向检查的首次分歧帧分列标注，重合的帧只列一次。</p>
<p class="sub">展开步号可查看观测。对发生改选或首次分歧的部分决策，单独反转这一条指令，后续沿用真实指令，最多对照 20 步，任一分支终止即停止。</p>
<p id="sampleSummary"></p>
<div id="samples" class="scroll"></div>
</section>
</main>
<script id="traces" type="application/json">__TRACES__</script>
<script>
'use strict';
const el = id => document.getElementById(id);
const runs = JSON.parse(el('traces').textContent);
const escapeText = x => String(x ?? '—').replace(/[&<>"']/g, c =>
  ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const num = (x, d=0) => Number.isFinite(x) ? x.toLocaleString('zh-CN', {minimumFractionDigits:d, maximumFractionDigits:d}) : '—';
const tag = (s, cls='') => '<span class="tag '+cls+'">'+escapeText(s)+'</span>';
const chip = (s, attrs, on=false) => '<button '+attrs+' aria-pressed="'+on+'">'+escapeText(s)+'</button>';
const table = (heads, lines) => '<table><thead><tr>'+heads.map(h=>'<th>'+h+'</th>').join('')+
  '</tr></thead><tbody>'+lines.join('')+'</tbody></table>';
const row = (cells, on=false) => '<tr'+(on?' class="selected"':'')+'>'+cells.map(s=>'<td>'+s+'</td>').join('')+'</tr>';
const modes = {base:'默认', boundary:'开启规则', mute:'静音', legacy:'旧配置'};
const banks = {on:'开启',off:'关闭',muted:'静音'};
const kinds = {boundary:'边界',doom:'预期失败'};
const events = {born:'新增',retained:'保留',relearned:'重学',refined:'细化',decayed:'衰减',
  revived:'复苏',suspended:'挂起',restored:'恢复',lost:'退出'};
const states = {active:'活跃',decayed:'衰减',dormant:'休眠',absent:'已退出'};
const refs = ['be8c4a1','e7df1a1','0693cbb','3623d39','4084956','416c45a'];
const rank = ref => refs.includes(ref) ? refs.indexOf(ref) : refs.length;
const key = run => run.ref+' · '+(modes[run.mode] ?? run.mode);
runs.sort((a,b)=>rank(a.ref)-rank(b.ref) || a.ref.localeCompare(b.ref) ||
  a.mode.localeCompare(b.mode) || a.seed-b.seed);
const groups = [...new Set(runs.map(key))].map(label=>runs.filter(r=>key(r)===label));
const seeds = [...new Set(runs.map(r=>r.seed))].sort((a,b)=>a-b);
const mean = xs => xs.length ? xs.reduce((a,b)=>a+b,0)/xs.length : null;
const scores = group => group.map(r=>r.score).filter(Number.isFinite);
const high = Math.max(1,...runs.map(r=>r.score).filter(Number.isFinite));
let run=runs[0], round=run.rounds[0], selectedId=null;
const cross = r=>r.reference_ref && r.reference_ref!==r.ref;
const mark = r=>r.verified ? (cross(r)?'≈':'✓') : (r.verified===false?'×':'?');

function overview(){
  const count=sign=>runs.filter(r=>mark(r)===sign).length;
  el('verified').textContent = '共 '+runs.length+' 次训练　同版一致 '+count('✓')+'　跨版一致 '+count('≈');
  const defaults = groups.filter(g=>g[0].mode==='base' && refs.includes(g[0].ref));
  const changes = [];
  for(let i=1;i<defaults.length;i++){
    const before=defaults[i-1], after=defaults[i], diffs=[];
    if(rank(after[0].ref)!==rank(before[0].ref)+1) continue;
    for(const b of after){
      const a=before.find(x=>x.seed===b.seed);
      if(a?.verified && b.verified && Number.isFinite(a.score) && Number.isFinite(b.score))
        diffs.push(b.score-a.score);
    }
    if(diffs.length) changes.push({a:before[0].ref,b:after[0].ref,n:diffs.length,delta:mean(diffs)});
  }
  const drop=changes.sort((a,b)=>a.delta-b.delta)[0];
  el('finding').textContent = drop?.delta<0 ?
    '已核对的相邻默认版本中，'+drop.a+' → '+drop.b+' 的均值下降最多。'+drop.n+
    ' 个配对种子平均少 '+num(-drop.delta,1)+' 帧。' : '按训练种子对照已记录的历史均值。';
  el('comparison').innerHTML = table(['版本与配置',...seeds.map(s=>'种子 '+num(s)),'有分数的种子','跨种子均值'],
    groups.map(g=>{
      const vals=scores(g), avg=mean(vals);
      const bar=avg==null?'':'<span class="bar"><i style="width:'+(100*avg/high)+'%"></i></span>';
      return row([escapeText(key(g[0])), ...seeds.map(seed=>{
        const r=g.find(x=>x.seed===seed);
        return r ? chip(num(r.score,1)+' '+mark(r),'data-run="'+runs.indexOf(r)+'"',r===run) : '—';
      }), vals.length+' / '+g.length, '<b>'+num(avg,1)+'</b>'+bar], g.includes(run));
    }));
}
function options(name,items,current,format){
  el(name).innerHTML=items.map((item,i)=>'<option value="'+i+'">'+escapeText(format(item))+'</option>').join('');
  el(name).value=items.indexOf(current);
}
const nextRound = r=>run.rounds.find(other=>other.round===r.round+1);
const records = r=>(r.bank==='off'?r.shadow_rules:r.rules)||[];
const ruleAt = (r,id)=>records(r).find(x=>x.id===id);
const cases=[
  ['0693cbb','boundary',0,3,'B02','宽条件遇到 33 个反例'],
  ['e7df1a1','base',2,3,'B05','可改变选择的组合条件'],
  ['416c45a','boundary',2,4,'D02','重复回放与信用衰减'],
  ['0693cbb','base',2,3,'D01','影子规则缺列休眠']
];
el('examples').innerHTML=cases.map(([ref,mode,seed,n,id,label])=>{
  const i=runs.findIndex(r=>r.ref===ref && r.mode===mode && r.seed===seed);
  if(i<0 || !runs[i].rounds[n-1] || !ruleAt(runs[i].rounds[n-1],id)) return '';
  return chip(label,'data-example="'+i+'" data-round="'+(n-1)+'" data-rule="'+id+'"');
}).join(' ');
const measured = (r,k)=>nextRound(r) ? num(r[k]) : '—';
const scope = r=>r.bank==='off'?'影子库':r.bank==='muted'?'静音库':'实际规则库';

function firstDifference(){
  const rankHere=rank(run.ref);
  const ref=run.mode!=='base'?run.ref:refs[rankHere===0?1:rankHere-1];
  const other=runs.find(r=>r.ref===ref && r.mode==='base' && r.seed===run.seed);
  if(!other || other===run || run.rounds.length!==other.rounds.length) return '';
  const pair='与同种子 '+escapeText(key(other))+' 相比，';
  for(const [i,r] of run.rounds.entries()){
    const peer=other.rounds[i], a=r.actions, b=peer.actions;
    if(!a || !b || a.length!==b.length || r.round!==peer.round) return '';
    const j=Array.from(a).findIndex((x,k)=>x!==b[k]);
    if(j<0) continue;
    const prev=run.rounds[i-1];
    const sampled=prev?.samples?.some(s=>s.step===j+1);
    const jump=sampled?chip('查看该步对照','data-round="'+(i-1)+'" data-step="'+(j+1)+'"'):'该步未抽样。';
    return pair+'训练动作首次分歧在 R'+num(r.round)+' 第 '+num(j+1)+' 步。当前选择 '+
      escapeText(a[j])+'，参照选择 '+escapeText(b[j])+'。 '+jump;
  }
  return pair+'所有已记录的训练动作相同。';
}

function rounds(){
  el('fork').innerHTML=firstDifference();
  const hint={off:'实际规则库关闭。下表规则数量和生命周期仅来自同数据拟合的影子库，未参与原决策。',
    muted:'静音期间仍学习规则。原策略不使用它们，动作干预中才恢复预测。',
    on:'两类规则库参与原决策。规则是否发出正票、是否使动作改变需分别核对。'};
  el('scope').textContent=hint[round.bank]??'';
  el('rounds').innerHTML=table(['拟合轮','本轮受罚','前160步存活 / 5','规则库','活跃 / 衰减 / 休眠','新增 / 细化 / 退出','保留列',
    '后续轮','策略步','评分条目','门槛过滤','规则接管','其中降风险'],run.rounds.map((r,i)=>{
    const rs=records(r), next=nextRound(r);
    const counts=(k,list)=>r.bank==='off' && !r.shadow_rules ? '—' : list.map(v=>rs.filter(x=>x[k]===v).length).join(' / ');
    return row([chip('R'+r.round,'data-round="'+i+'"',r===round),num(r.pains),
      Number.isFinite(r.survived160)?num(r.survived160)+' / 5':'—',
      tag(r.bank==='off' && r.shadow_rules?'关闭 · 影子':banks[r.bank]??r.bank,Object.hasOwn(banks,r.bank)?r.bank:''),
      counts('state',['active','decayed','dormant']),counts('event',['born','refined','lost']),num(r.cols?.length),
      next?'R'+num(next.round):'—',measured(r,'policy_steps'),measured(r,'risk_rows'),
      measured(r,'gate_filtered'),measured(r,'rule_overrides'),measured(r,'rule_lowers')],r===round);
  }));
  const prev=run.rounds.find(r=>r.round===round.round-1);
  const cols=round.cols||[], old=prev?.cols||[];
  const added=prev?cols.filter(x=>!old.includes(x)):[];
  const lost=old.filter(x=>!cols.includes(x));
  el('featureTitle').textContent='R'+round.round+' 保留列 '+cols.length+
    (prev?'　新增 '+added.length+'　退出 '+lost.length:'　首轮');
  const name=(r,col)=>col+' · '+(run.layout?.[col]??r.feature_names?.[r.cols.indexOf(col)]??'未命名');
  el('features').innerHTML=cols.map(c=>tag((added.includes(c)?'新增 ':'')+name(round,c),added.includes(c)?'good':'')).join('')+
    lost.map(c=>tag('退出 '+name(prev,c),'bad')).join('');
  const snaps=round.snapshots||[];
  const all=[...new Set(snaps.flatMap(s=>s.cols))].sort((a,b)=>a-b);
  const count=(list,k,c)=>num(list.reduce((sum,s)=>sum+(s[k]?.[c]||0),0));
  el('splits').innerHTML=snaps.length?table(['来源列','本轮保留','最新风险','最新价值',
    '风险合计 · '+snaps.length+' 轮','价值合计 · '+snaps.length+' 轮'],all.map(c=>
    row([escapeText(name(round,c)),cols.includes(c)?'是':'否',count(snaps.slice(-1),'risk',c),
      count(snaps.slice(-1),'value',c),count(snaps,'risk',c),count(snaps,'value',c)]))):'';
}

function matches(f){
  const total=f.tp+f.fp+f.fn+f.tn;
  const rate=(a,b)=>b ? num(100*a/b,1)+'%' : '—';
  return '<p>样本 '+num(total)+' 条，精确率 '+rate(f.tp,f.tp+f.fp)+'，召回率 '+rate(f.tp,f.tp+f.fn)+
    '。</p><p class="sub">真阳 '+num(f.tp)+'　假阳 '+num(f.fp)+'　漏报 '+num(f.fn)+'　真阴 '+num(f.tn)+'</p>';
}

function evidence(rule){
  const next=nextRound(round);
  if(!rule) return '<p>本轮没有对应规则记录。</p>';
  const f=rule.forward;
  const stat=(label,v)=>'<div><small>'+label+'</small><strong>'+v+'</strong></div>';
  const role=kinds[rule.kind]??rule.kind;
  let html='<small>'+scope(round)+'</small><div class="flex"><h3>'+escapeText(rule.id)+' · '+escapeText(role)+'规则 · R'+num(round.round)+'</h3>'+
    tag((events[rule.event]??rule.event)+' / '+(states[rule.state]??rule.state),
      Object.hasOwn(states,rule.state)?rule.state:'')+'</div>';
  html+='<code>'+escapeText(rule.expr)+'</code><p>'+escapeText(rule.reason)+'</p>';
  if(rule.coverage){
    const c=rule.coverage;
    html+='<p>原条件命中 '+num(c.old_tp)+' 个正例，其中 '+num(c.covered)+
      ' 个由现有原始列边界条件覆盖。此处只检查同批回放的严格匹配。</p>';
  }
  const bad=rule.replay?.false_steps;
  if(bad?.length){
    const prev=run.rounds.find(q=>q.round===round.round-1);
    const prior=prev && ruleAt(prev,rule.id)?.replay?.false_steps;
    const again=prior ? bad.filter(x=>prior.includes(x)) : [];
    html+='<p class="sub">严格匹配的反例步号（从训练开始累计） '+bad.slice(0,6).map(v=>num(v)).join('、')+
          (bad.length>6?' 等 '+bad.length+' 条':'')+'。'+(again.length?'其中 '+again.length+' 条上轮也曾误报。':'')+'</p>';
  }
  if(rule.literals?.length){
    const literals=rule.literals.map(([c,abs,op,x])=>{
      const name=run.layout?.[c]??'列 '+c;
      return escapeText('['+c+'] '+(abs?'|'+name+'|':name)+' '+op+' '+x);
    });
    html+='<details><summary>来源列和未舍入阈值</summary><code>'+literals.join('<br>')+'</code></details>';
  }
  if(rule.parent){
    const parent=run.rounds.slice().reverse().find(r=>r.round<=round.round && ruleAt(r,rule.parent));
    html+='<p>父规则 '+(parent?chip(rule.parent,'data-rule="'+escapeText(rule.parent)+
      '" data-round="'+run.rounds.indexOf(parent)+'"'):escapeText(rule.parent))+'</p>';
  }
  const absent=rule.state==='absent';
  html+='<div class="stats">'+stat('上轮信用',num(rule.previous_credit,4))+stat('本轮信用',num(rule.credit,4))+
    (absent?'':stat('支持数',num(rule.support))+stat('正例 / 反例',num(rule.positives)+' / '+num(rule.negatives))+
    stat('使用计数 · 初 / 末',num(rule.uses)+' / '+num(rule.uses_end)))+'</div>';
  if(rule.replay) html+='<details><summary>本轮回放样本的严格匹配</summary>'+matches(rule.replay)+
    '<p class="sub">边界规则按受罚标签核对，预期失败规则仅在合格的未受罚样本上核对。这里未使用平滑或信用加权。</p></details>';
  if(rule.state==='absent'){
    return html+'<p class="sub">本轮已退出，所列条件和证据供回溯。</p>';
  }
  if(rule.state==='dormant') return html+'<p class="sub">本轮休眠，没有投票或移除测试。</p>';
  if(!next) return html+'<p class="sub">末轮未继续采集，暂无下一轮证据。</p>';
  html+='<p><b>R'+num(next.round)+' 新样本与动作</b></p>';
  if(f){
    html+='<small>仅按条件严格匹配下一轮新样本</small>'+matches(f);
  } else {
    html+='<p class="sub">没有独立匹配记录。此项仅覆盖使用原始观测列的直接边界规则。</p>';
  }
  html+='<div class="stats">'+(round.bank==='on' ? stat('正输出批次',num(rule.batches))+stat('正输出条目',num(rule.votes)):'')+
    stat('移除改选 / 已测',rule.tested>0 ? num(rule.flips)+' / '+num(rule.tested) : '—')+'</div>';
  html+='<p class="sub">'+(round.bank==='on'?'多条规则可同时对同一条目给出正输出。':'该库未参与原策略评分。')+
    '移除改选以双库启用为基准，包含定向样本。</p>';
  return html;
}

function timeline(){
  const ids=[...new Set(run.rounds.flatMap(r=>records(r).map(x=>x.id)))];
  const count=el('ruleCount'), grid=el('timeline'), detail=el('evidence');
  count.textContent=scope(round)+' · 本次训练 '+ids.length+' 个规则编号';
  if(!ids.length){
    grid.innerHTML='<p>'+(round.bank==='off'?'规则库关闭，未产生规则轨迹。':'本次训练没有规则记录。')+'</p>';
    detail.innerHTML='<p class="sub">可在上方选择其他版本或配置。即使关闭规则库，森林仍可参与预测。</p>';
    return;
  }
  const order=ids.slice().sort((a,b)=>a.localeCompare(b,'en',{numeric:true}));
  if(!selectedId || !ruleAt(round,selectedId)){
    const available=records(round).slice();
    selectedId=available.sort((a,b)=>(b.flips||0)-(a.flips||0) || (b.votes||0)-(a.votes||0))[0]?.id;
  }
  grid.innerHTML=table(['编号',...run.rounds.map(r=>'R'+num(r.round))],order.map(id=>{
    const rule=run.rounds.map(r=>ruleAt(r,id)).find(Boolean);
    const label=escapeText(id)+'<br><small>'+escapeText(kinds[rule.kind]??rule.kind)+'</small>';
    return row([label,...run.rounds.map((r,i)=>{
      const x=ruleAt(r,id);
      if(!x) return '—';
      const cls=Object.hasOwn(states,x.state)?x.state:'';
      const active=r===round && id===selectedId;
      const attrs='data-round="'+i+'" data-rule="'+escapeText(id)+'" class="'+cls+'"';
      return chip((events[x.event]??x.event)+' '+num(x.credit,2),attrs,active);
    })], id===selectedId);
  }));
  detail.innerHTML=evidence(ruleAt(round,selectedId));
  const active=grid.querySelector('button[aria-pressed=true]');
  if(active){
    const top=active.getBoundingClientRect().top-grid.getBoundingClientRect().top;
    if(top<38 || top+40>grid.clientHeight) grid.scrollTop+=top-54;
  }
}

function samples(){
  const next=nextRound(round), data=round.samples||[];
  el('sampleTitle').textContent=next?'R'+next.round+' 训练 · 抽查 '+data.length+' 次':'末轮无后续观测';
  el('sampleSummary').textContent='';
  if(!next || !data.length){
    el('samples').innerHTML='<p class="sub">'+(!next?'训练到此结束。':'没有记录抽样动作，无法判断动作是否改变。')+'</p>';
    return;
  }
  const uniform=data.filter(s=>s.scheduled);
  const changed=(s,k,base)=>s[k]!=null && s[base]!=null && s[k]!==s[base];
  const stat=k=>{
    const n=uniform.filter(s=>s[k]!=null && s.both!=null).length;
    return n ? uniform.filter(s=>changed(s,k,'both')).length+'/'+n : '—';
  };
  if(uniform.length) el('sampleSummary').textContent='均匀抽样中，相对双库改选的次数　清零 '+stat('zero')+
    '　全关 '+stat('none')+'　取消门槛 '+stat('ungated');
  el('samples').innerHTML=table(['步号','来源','原动作','双库','清零','全关','取消门槛','单独移除后改选的规则'],data.map(s=>{
    const action=k=>changed(s,k,'action')?'<span class="flip">'+num(s[k])+'</span>':num(s[k]);
    const links=(s.changed||[]).map(id=>ruleAt(round,id)?
      chip(id,'data-rule="'+escapeText(id)+'"',id===selectedId):escapeText(id)).join(' ');
    const source=(s.scheduled?tag('均匀'):'')+(s.targeted?tag('首次分歧','warn'):'');
    const observed=s.observed?.map((v,i)=>escapeText(run.layout?.[run.core_cols?.[i]]??i)+' = '+num(v,5)).join('<br>');
    const trial=s.test;
    const outcome=b=>b?'受罚':'未受罚';
    const check=trial?'<br>对照 '+num(trial.frames)+' 步<br>原指令 '+outcome(trial.factual_pain)+
       '，反转后 '+outcome(trial.alternative_pain):'';
    const step=observed?'<details><summary>'+num(s.step)+'</summary>'+observed+'<br>动作历史 '+
      escapeText(s.history?.join(' '))+'<br>原代价 '+num(s.cost,5)+check+'</details>':num(s.step);
    const cells=[step,source||'—',num(s.action),action('both'),action('zero'),action('none'),action('ungated'),links||'—'];
    return '<tr id="step-'+Number(s.step)+'">'+cells.map(x=>'<td>'+x+'</td>').join('')+'</tr>';
  }));
}

function render(){
  const g=groups.find(g=>g.includes(run));
  options('version',groups,g,x=>key(x[0]));
  options('seed',g,run,x=>x.seed);
  options('round',run.rounds,round,r=>'R'+r.round);
  const source=cross(run)?run.reference_ref:'同版';
  const check=run.verified==null?'缺少训练基准':source+' 训练摘要'+(run.verified?'一致':'不一致');
  el('status').innerHTML=tag(check,run.verified?'good':'warn');
  overview();
  rounds();
  timeline();
  samples();
}
function choose(next){
  run=next;
  round=run.rounds.find(r=>r.round===round.round)??run.rounds[0];
  selectedId=null;
  render();
}
el('version').onchange=()=>{
  const g=groups[el('version').value];
  choose(g.find(x=>x.seed===run.seed)??g[0]);
};
el('seed').onchange=()=>choose(groups[el('version').value][el('seed').value]);
el('round').onchange=()=>{round=run.rounds[el('round').value];render()};
document.addEventListener('click',e=>{
  const btn=e.target.closest('button');
  if(!btn) return;
  const d=btn.dataset;
  if(d.run!==undefined) choose(runs[d.run]);
  else {
    if(d.example!==undefined) run=runs[d.example];
    const fromSample=btn.closest('#samples');
    if(d.round!==undefined) round=run.rounds[d.round];
    if(d.rule!==undefined) selectedId=d.rule;
    render();
    if(fromSample || d.example!==undefined) el('evidence').scrollIntoView({block:'center'});
    if(d.step!==undefined){
      const step=el('step-'+d.step);
      step.classList.add('focus');
      step.querySelector('details')?.setAttribute('open','');
      step.scrollIntoView({block:'center'});
    }
  }
});
render();
</script></body></html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="把已有 Flappy 规则轨迹汇总为离线网页")
    parser.add_argument("folder", type=Path, help="包含 trace_*.json 的目录")
    print(build_view(parser.parse_args().folder))
