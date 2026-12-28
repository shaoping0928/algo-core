"""Self-contained local report for the V4 long evolution probe."""
import argparse
import json
from pathlib import Path
from .v4_long_evolution import OUT

PAGE = """<!DOCTYPE html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V4 · 持续学习观察</title>
<style>
*{box-sizing:border-box}body{font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;color:#192d38;margin:0;background:#f5f6f4}
main{max-width:1080px;margin:auto;padding:32px 4%}h1{margin:2px 0 6px;font-size:clamp(24px,4vw,34px);letter-spacing:-.04em}
small,p{color:#526269}small{font-weight:650;letter-spacing:.07em}p{margin:6px 0 18px}
section{border:1px solid #dce4e1;background:white;border-radius:12px;padding:20px;margin:18px 0}
.controls{display:flex;align-items:center;flex-wrap:wrap;gap:14px}select{margin:0 5px;border:1px solid #cad6d2;border-radius:5px;color:#153936;background:white;padding:7px;font:inherit}
svg{width:100%;display:block}text{font-size:13px;fill:#65757e}thead{background:#f2f6f6}table{font-size:14px;min-width:670px;width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums}td,th{padding:6px 10px;border-bottom:1px solid #e8eeed;white-space:nowrap}th:first-child,td:first-child{text-align:left}.scroll{overflow:auto}
strong{font-size:17px}span{font-weight:650;margin-right:20px}.legend{margin-top:16px}tr:hover{background:#f0f5f4}
</style><main>
<small>V4　/　混合运算实验</small>
<h1>训练时间拉长后，预测怎样变化？</h1>
<p id="intro"></p>
<section>
<div class="controls"><label>起点<select id="arm"><option value="both">两种起点</option><option value="cold">冷启动</option><option value="base_core_passive">已有核心和被动联想</option></select></label>
<label>种子<select id="seed"><option value="all">全部</option></select></label>
<label>观察量<select id="metric"><option value="mae">留出题平均绝对误差</option><option value="online">学习时平均绝对误差</option><option value="issued">提出的候选数</option><option value="promotions">图规则晋升数</option><option value="same_step">晋升当步退出数</option><option value="meta_idle">元控制暂停编辑步数</option><option value="new_chosen">后期新规则被选次数</option><option value="exact">误差不超过 0.1 的题数</option><option value="cost">训练成本</option></select></label></div>
<div class="legend"><span style="color:#006b62">● 默认修复</span><span style="color:#b6521c">● 三项全开</span></div>
<svg id="chart" viewBox="0 0 900 292" role="img" aria-label="两种策略随学习步数的变化"></svg>
<p id="caption"></p><div class="scroll"><table id="numbers"></table></div>
</section>
<section><strong>逐条对照</strong><p>各行显示同一组留出题的平均绝对误差。末列统计两次评测中，36 个输入有多少个改变了图规则选择。</p>
<div class="scroll"><table><thead><tr><th>起点</th><th>种子</th><th>策略</th><th>560 步</th><th id="end"></th><th>误差变化</th><th>改选题数</th></tr></thead><tbody id="cases"></tbody></table></div></section>
<p>两组使用相同样本顺序和初始资源。全开组额外启用相对贡献、情境选用和研究资源反馈。学习中每 560 步采样一次作图，留出题只读。计费单位为系统成本，不能换算成秒。研究中尝试的操作包含未成案尝试，图规则数不含记忆策略。</p>
<section id="transfer" hidden>
<strong>换一批新问题，继承的知识何时有用？</strong>
<p>每轮清空局部图，更换输入、系数和变量位置。奇数轮含乘积，偶数轮含绝对差。三组在本轮使用相同数据。屏蔽组只在本轮开始时拿掉继承的子表达式，保留其他学习经验。</p>
<div class="controls"><label>种子<select id="lineageSeed"><option value="all">全部</option></select></label>
<label>观察量<select id="when"><option value="64">64 步留出误差</option><option value="96">96 步留出误差</option><option value="32">32 步留出误差</option><option value="cost">每轮训练成本</option></select></label></div>
<div class="legend"><span style="color:#006b62">● 每轮重学</span><span style="color:#b6521c">● 完整继承</span><span style="color:#6357a3">● 屏蔽旧子表达式</span></div>
<svg id="transferChart" viewBox="0 0 900 292" role="img" aria-label="三组在各轮新任务上的表现"></svg>
<p>横轴为轮次，每个点来自新任务。各轮难度会变化，请在同一轮内对照。表中均值排除起点相同的第 1 轮。</p>
<div class="scroll"><table id="transferSummary"></table></div>
</section>
</main><script>
const rows=__ROWS__, lineage=__LINEAGE__, by=id=>document.getElementById(id), names={cold:"冷启动",base_core_passive:"已有核心"},colors=["#006b62","#b6521c","#6357a3"];
const tr=(list,tag='td')=>'<tr>'+list.map(x=>'<'+tag+'>'+x+'</'+tag+'>').join('')+'</tr>';
const steps=Object.keys(rows[0].blocks).map(Number),fmt=n=>n.toFixed(2);
by('intro').textContent=rows.length+' 条训练流，每条 '+steps.at(-1).toLocaleString()+' 步。每次独立评测相同的 36 个输入，误差越低越好。';
by('end').textContent=steps.at(-1)+' 步';
for(const id of new Set(rows.map(r=>r.seed))) by('seed').add(new Option(id,id));
function draw(id,steps,lines,unit,format){
 const peak=Math.max(...lines.flat())*1.12;
 const top=peak<1?Math.max(.00001,peak):Math.ceil(peak),X=i=>72+i*790/(steps.length-1),Y=v=>242-212*v/top;
 let svg='';
 for(let i=0;i<=4;i++){const n=top*i/4;svg+='<path d="M60 '+Y(n)+' H876" stroke="#e5ebe8"/><text text-anchor="end" x="52" y="'+(Y(n)+5)+'">'+Number(n.toPrecision(3))+'</text>'}
 steps.forEach((t,i)=>svg+='<text x="'+X(i)+'" y="271" text-anchor="middle">'+t+'</text>');
 lines.forEach((v,j)=>{svg+='<polyline fill="none" stroke-width="3" stroke="'+colors[j]+'" points="'+v.map((n,i)=>X(i)+','+Y(n)).join(' ')+'"/>';
 v.forEach((n,i)=>svg+='<circle r="5" stroke="#fff" stroke-width="1.5" cx="'+X(i)+'" cy="'+Y(n)+'" fill="'+colors[j]+'"><title>'+steps[i]+unit+' · '+format(n)+'</title></circle>')});
 by(id).innerHTML=svg;
}
function plot(){
 const m=by('metric').value, a=by('arm').value,s=by('seed').value;
 const d=rows.filter(r=>(a==="both"||a===r.arm)&&(s==="all"||s==r.seed));
 const lines=['base','full'].map(k=>{const g=d.filter(r=>r.mode===k);return steps.map(t=>g.reduce((x,y)=>x+y.blocks[t][m],0)/g.length)});
 draw('chart',steps,lines,' 步',fmt);
 by('caption').textContent='每组 '+(d.length/2)+' 条流的均值。'+({mae:'每个检查点的独立留出误差。',new_chosen:'图规则须在 560 步之后产生。统计每次留出预测的规则选择，不区分记忆覆盖。',exact:'每条流共 36 题。'}[m]||'按此前 560 步统计。');
 by('numbers').innerHTML='<thead>'+tr(['步数',...steps],'th')+'</thead><tbody>'+tr(['默认修复',...lines[0].map(fmt)])+tr(['三项全开',...lines[1].map(fmt)])+'</tbody>';
 by('cases').innerHTML=d.map(r=>{let b=r.blocks[560].mae,e=r.blocks[steps.at(-1)].mae;return tr([names[r.arm],r.seed,r.mode==='base'?'默认修复':'三项全开',fmt(b),fmt(e),fmt(e-b),r.changed])}).join('');
}
for(const key of ['seed','arm','metric']) by(key).onchange=plot;
plot();
if(lineage){
 by('transfer').hidden=false;
 for(const id of Object.keys(lineage)) by('lineageSeed').add(new Option(id,id));
 function compare(){
  const key=by('when').value,s=by('lineageSeed').value,d=s==='all'?Object.values(lineage):[lineage[s]];
  const mean=v=>v.reduce((x,y)=>x+y,0)/v.length, f=n=>n.toFixed(key==='cost'?2:6);
  const t=d[0].map((row,i)=>i+1);
  const lines=['reset','inherited','no_past_motifs'].map(a=>t.map(j=>mean(d.map(r=>r[j-1][a][key]))));
  draw('transferChart',t,lines,' 轮',f);
  const names=['每轮重学','完整继承','屏蔽旧子表达式'];
  by('transferSummary').innerHTML='<thead>'+tr(['组别','第 2–'+t.length+' 轮均值','后半程均值','最后一轮'],'th')+'</thead><tbody>'+lines.map((v,i)=>tr([names[i],f(mean(v.slice(1))),f(mean(v.slice(Math.floor(t.length/2)))),f(v.at(-1))])).join('')+'</tbody>';
 }
 by('lineageSeed').onchange=by('when').onchange=compare;
 compare();
}
</script></html>"""


def render(folder: Path, lineage: Path | None = None):
    report = json.loads((folder / "summary.json").read_bytes())
    data = []
    for s, starts in report["streams"].items():
        for arm, modes in starts.items():
            for mode, row in modes.items():
                pts = json.loads((folder / f"{s}_{arm}_{mode}.json").read_bytes())["points"]
                start, end = pts["560"]["chosen"], pts[str(report["end"])]["chosen"]
                blocks = {t: {k: v for k, v in b.items() if isinstance(v, (int, float))}
                          for t, b in row["blocks"].items()}
                data.append(dict(seed=int(s), arm=arm, mode=mode, blocks=blocks,
                                 changed=sum(x != y for x, y in zip(start, end))))
    transfer = None
    if lineage:
        runs = json.loads(lineage.read_bytes())["runs"]
        transfer = {s: [{a: {"cost": row[a]["cost"], **{
            t: p["mae"] for t, p in row[a]["checkpoints"].items()}}
            for a in ("reset", "inherited", "no_past_motifs")} for row in epochs]
            for s, epochs in runs.items()}
    page = PAGE.replace("__ROWS__", json.dumps(data, allow_nan=False))
    page = page.replace("__LINEAGE__", json.dumps(transfer, allow_nan=False))
    (folder / "evolution.html").write_text(page, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT)
    parser.add_argument("--lineage", type=Path)
    args = parser.parse_args()
    render(args.folder, args.lineage)
