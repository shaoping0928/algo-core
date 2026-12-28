"""Build a self-contained view of held-out trajectories and matched exam results."""
import argparse
import json
from pathlib import Path

from .v4_learning_age import ROOT
from .v4_learning_age_report import load_lines


def page(lines):
    rows = []
    for line in lines:
        for age, state in line["ages"].items():
            for arm, tasks in state["arms"].items():
                for task, info in zip(tasks, line["exams"]):
                    points = [task["checkpoints"][k] for k in ("16", "32", "48", "64", "80", "96")]
                    rows.append(dict(seed=line["seed"], age=int(age), arm=arm, group=info["group"],
                                     family=info["family"], errors=[v["mae"] for v in points],
                                     online=task["online"], cost=task["cost"], timing=task["timing"],
                                     direct=task["direct"]))
    return PAGE.replace("__ROWS__", json.dumps(rows, allow_nan=False).replace("<", "\\u003c"))


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>V4 · 新题学习能力</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f6;color:#203238;font:15px/1.6 system-ui,"Microsoft Yahei",sans-serif}
main{max-width:1020px;margin:auto;padding:32px 4%}h1{font-size:29px;margin:4px 0}h2{font-size:20px;margin:0}
header,p{color:#52686e}p{margin:8px 0 14px}section{background:white;border:1px solid #dae4e5;border-radius:12px;margin:16px 0;padding:18px}
.flex{display:flex;flex-wrap:wrap;gap:16px;align-items:center}.legend{font-weight:650;margin:14px 0}
select{font:inherit;color:inherit;background:white;padding:6px;border-radius:6px;border:1px solid #c0ced0}
svg{width:100%;display:block}text{font-size:13px;fill:#59707a}table{width:100%;text-align:right;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{padding:8px;border-bottom:1px solid #ebeeee}td:first-child,th:first-child{text-align:left}th{background:#f1f6f6}
.scroll{overflow:auto}.note{font-size:13px;margin:12px 0 0}b{color:#176454}
</style>
<main><header>V4　/　跨任务学习评测</header>
<h1>经历更多之后，解新题更快了吗？</h1>
<p>每条学习轨迹保留四个阶段的副本。每个副本清空本题知识，在同样的新题上逐步学习。每过 16 步，用同一组 64 个留出样本检查，结果不参与训练。</p>
<div class="flex">
<label>任务 <select id="group"><option value="familiar">练过的关系，新参数</option><option value="novel">没练过的组合</option>
<option value="product">乘积</option><option value="distance">绝对差</option><option value="abs_sum">绝对和</option><option value="square_distance">差的平方</option></select></label>
<label>保留 <select id="arm"><option value="full">策略与旧子表达式</option><option value="no_motifs">仅保留策略，清空旧子表达式</option></select></label>
<label>轨迹 <select id="seed"><option value="all">全部</option></select></label>
</div>
<section><div class="flex"><h2>新题上的学习曲线</h2>
<label style="margin-left:auto">显示 <select id="mode"><option value="pass">本次及以后均达标的任务比例</option><option value="mae">平均绝对误差</option></select></label></div>
<div id="legend" class="flex legend"></div>
<svg role="img" aria-label="各阶段副本的同题学习曲线" viewBox="0 0 900 275" id="chart"></svg>
<p class="note">横轴是新题已收到的真实反馈次数。达标指整组留出样本的平均绝对误差 ≤
<select id="limit" aria-label="达标阈值"><option>0.05</option><option selected>0.1</option><option>0.2</option></select>，且以后每次检查也达标。阈值只用于分析。</p></section>
<section><h2>同样多的反馈，能学到多少？</h2><p id="label"></p>
<div class="scroll"><table id="summary"></table></div>
<p class="note">误差越低越好。在线误差包含训练中的全部 96 次预测。计费仅为外层学习系统记账，不代表实际耗时。首次采用指图规则或记忆首次参与正式预测。</p>
</section>
<section><h2>逐题复核</h2><p>每行对应同一批训练和留出样本。下表依次显示 0、4、8、16 轮经验下，第一次提出候选的步数和第 64 步的误差。</p>
<div class="scroll"><table id="detail"></table></div></section></main>
<script>
const rows=__ROWS__,get=id=>document.getElementById(id),ages=[0,4,8,16],colors=['#475f81','#b97029','#8156ac','#04795f'];
const families={product:'乘积',distance:'绝对差',abs_sum:'绝对和',square_distance:'差的平方'};
const avg=a=>a.reduce((s,v)=>s+v,0)/a.length;
for(const seed of new Set(rows.map(v=>v.seed)))get('seed').add(new Option(seed,seed));
const tr=(a,k='td')=>'<tr>'+a.map(v=>'<'+k+'>'+v+'</'+k+'>').join('')+'</tr>';
function update(){
 const target=get('group').value,seed=get('seed').value,pass=get('mode').value==='pass';
 const groups=ages.map(age=>rows.filter(r=>r.age===age&&(age===0||r.arm===get('arm').value)&&
  (r.group===target||r.family===target)&&(seed==='all'||String(r.seed)===seed)));
 const hits=(r,i)=>r.errors.slice(i).every(e=>e<=Number(get('limit').value));
 const lines=groups.map(g=>g[0].errors.map((v,i)=>avg(g.map(r=>pass?Number(hits(r,i)):r.errors[i]))));
 const top=pass?1:Math.max(...lines.flat(),0.01)*1.05,x=i=>83+i*152,y=v=>226-198*v/top;
 get('legend').innerHTML=ages.map((v,i)=>'<span style="color:'+colors[i]+'">● '+v+' 轮经验</span>').join('');
 let s='';
 for(let j=0;j<=4;j++){let h=j*top/4;s+='<path d="M72 '+y(h)+' H871" stroke="#dde7e8"/><text x="62" y="'+(y(h)+5)+'" text-anchor="end">'+(pass?h*100+'%':h.toFixed(2))+'</text>'}
 lines[0].forEach((_,i)=>s+='<text text-anchor="middle" x="'+x(i)+'" y="254">'+(i+1)*16+' 步</text>');
 lines.forEach((v,j)=>{s+='<polyline fill="none" stroke-width="3" stroke="'+colors[j]+'" points="'+v.map((p,i)=>x(i)+','+y(p)).join(' ')+'"/>';
 v.forEach((p,i)=>s+='<circle r="5" stroke="white" cx="'+x(i)+'" cy="'+y(p)+'" fill="'+colors[j]+'"><title>'+ages[j]+' 轮 · '+(i+1)*16+' 步 · '+(pass?(100*p).toFixed(1)+'%':p.toFixed(5))+'</title></circle>')});
 get('chart').innerHTML=s;
 const n=groups[0].length;
 get('label').textContent='每个阶段测试 '+n+' 个新问题。表中达标数要求到第 96 步仍然保持。';
 get('summary').innerHTML=tr(['经验','48 步已采用','64 步达标','96 步达标','64 步误差','96 步误差','在线误差','计费'],'th')+
 groups.map((g,j)=>{const count=f=>g.filter(f).length+' / '+n,metric=f=>avg(g.map(f)).toFixed(4);
 return tr([ages[j]+' 轮',count(r=>r.timing.first_use<=48),count(r=>hits(r,3)),count(r=>hits(r,5)),
 metric(r=>r.errors[3]),metric(r=>r.errors[5]),metric(r=>r.online),avg(g.map(r=>r.cost)).toFixed(2)])}).join('');
 get('detail').innerHTML=tr(['轨迹','题型','首次提出候选','0 轮','4 轮','8 轮','16 轮'],'th')+
 groups[0].map((r,i)=>{const a=groups.map(g=>g[i]);return tr([r.seed,families[r.family],a.map(v=>v.timing.first_edit??'—').join(' / '),...a.map(v=>v.errors[3].toFixed(4))])}).join('');
}
document.querySelectorAll('select').forEach(el=>el.onchange=update);update();
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT)
    root = parser.parse_args().folder
    (root / "curves.html").write_text(page(load_lines(root)), encoding="utf8")
