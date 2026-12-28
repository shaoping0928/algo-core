"""Offline comparison of matched V4 runs, optionally including the first trial."""
import argparse
import json
from pathlib import Path

from .v4_evolution_pair import load


def collect(root: Path):
    paths = [root.parent / "v4_long_evolution", root / "joint", root / "joint_v2"]
    runs, instances = [], []
    reference = load(paths[0] / "completed.json")
    control = load(root / "control16.json")
    first = (paths[1] / "paired.json").exists() and (root / "treatment16.json").exists()
    for i, folder in enumerate(paths):
        if i == 1 and not first:
            continue
        spec = load(folder / "completed.json")
        if any(spec[k] != reference[k] for k in ("seeds", "modes", "arms", "steps")):
            raise ValueError("Viewer requires matching stream groups and checkpoints")
        if i:
            pair = load(folder / "paired.json")
            if pair["seeds"] != spec["seeds"] or pair["enabled"] != spec["enabled"]:
                raise ValueError("Expected matching paired report")
        data = load(folder / "summary.json")
        for seed, starts in data["streams"].items():
            for arm, modes in starts.items():
                for mode, stream in modes.items():
                    stats = stream["later"]
                    blocks = [stream["blocks"][t] for t in sorted(stream["blocks"], key=int)]
                    runs.append(dict(version=i, start=arm, seed=seed, mode=mode,
                                     error=[b["mae"] for b in blocks],
                                     online=[b["online"] for b in blocks],
                                     cost=sum(b["cost"] for b in blocks),
                                     born=stats["promotions"], lost=stats["same_step"],
                                     kept=stats["retained_64"], eligible=stats["eligible_64"]))
        path = root / ("control16.json", "treatment16.json", "treatment16_v2.json")[i]
        transfer = load(path)
        if i and transfer["enabled"] != spec["enabled"]:
            raise ValueError("Expected matching treatments across experiments")
        if transfer["runs"].keys() != control["runs"].keys():
            raise ValueError("Mismatched transfer seeds")
        for seed, rows in transfer["runs"].items():
            if len(rows) != 16:
                raise ValueError("Viewer requires 16 rounds")
            for arm in ("inherited", "reset", "no_past_motifs"):
                group = [r[arm] for r in rows]
                instances.append(dict(version=i, seed=seed, arm=arm,
                                      error=[r["final"] for r in group],
                                      early=[r["checkpoints"]["64"]["mae"] for r in group],
                                      online=[r["online"] for r in group],
                                      cost=[r["cost"] for r in group],
                                      reuse=[int(r["direct"] > 0) for r in group]))
    return dict(runs=runs, tasks=instances, first=first)


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V4 | 长期进化对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f6;color:#182c33;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1060px;margin:auto;padding:32px 4%}h1{font-size:30px;margin:0}h2{font-size:21px;margin:0}
header,p{color:#566871}p{margin:7px 0 15px}.panel{border:1px solid #d6e0e2;background:#fff;border-radius:12px;padding:22px;margin:18px 0}
.controls,.legend{display:flex;gap:16px;flex-wrap:wrap;align-items:center;margin:12px 0}
select{margin-left:7px;background:#fff;border:1px solid #bfcdd0;border-radius:6px;padding:6px;color:inherit;font:inherit}
.flag{margin-left:auto}.legend{font-weight:650}svg{width:100%;display:block}text{font-size:13px;fill:#59707b}
table{width:100%;text-align:right;font-size:14px;font-variant-numeric:tabular-nums;border-collapse:collapse;white-space:nowrap}
td,th{padding:8px 10px;border-bottom:1px solid #e6eced}th{background:#f3f7f7}td:first-child,th:first-child{text-align:left}
.scroll{overflow:auto}.note{font-size:13px;margin:12px 0 0}
</style><main>
<header>V4　 /　封装、影子复核与长期收益</header>
<h1>长期学习后，哪些改进留了下来？</h1>
<p>同一批输入、起点和种子。两项实验的误差量纲不同，请在各自图中比较。所有预测误差均为平均绝对误差，越低越好。</p>
<div class="legend"><span style="color:#506989">● 改造前</span><span style="color:#007668">● 修订版</span>
<label class="flag" style="color:#b46518"><input type="checkbox" id="first"> 显示首版</label></div>
<div class="panel">
<h2>同一环境连续学习</h2>
<p>每条流 4,480 步，每 560 步评测相同的 36 个未见输入。两套旧配置分别比较，扩展配置原有贡献分配、情境选择和研究资源反馈。</p>
<div class="controls">
<label>原配置<select id="mode"><option value="base">默认</option><option value="full">扩展</option></select></label>
<label>起点<select id="start"><option value="all">全部</option><option value="cold">冷启动</option><option value="base_core_passive">已有核心与被动联想</option></select></label>
<label>种子<select id="runSeed"><option value="all">全部</option></select></label>
<select id="metric" aria-label="连续学习指标"><option value="error">留出误差</option><option value="online">每段在线误差</option></select>
</div><svg id="runs" viewBox="0 0 900 255" role="img" aria-label="连续学习曲线"></svg>
<div class="scroll"><table id="runTable"></table></div>
<p class="note">晋升、当步退出和连续留存均从第 561 步起统计。留存分母排除后续观察不足 64 步的规则。计费为每条流的内部成本。</p>
</div>
<div class="panel">
<h2>连续切换 16 个新问题</h2>
<p>每轮清空局部图，变换变量位置、系数和输入。每个新任务学习 96 步，使用 64 个留出样本。表中只汇总第 9–16 轮。</p>
<div class="controls">
<label>继承方式<select id="arm"><option value="inherited">完整继承</option><option value="reset">每轮重学</option><option value="no_past_motifs">本轮屏蔽旧子表达式</option></select></label>
<label>种子<select id="taskSeed"><option value="all">全部</option></select></label>
<select id="time" aria-label="跨轮指标"><option value="error">第 96 步留出误差</option><option value="early">第 64 步留出误差</option><option value="online">整轮在线误差</option></select>
</div><svg id="tasks" viewBox="0 0 900 255" role="img" aria-label="跨轮误差曲线"></svg>
<div class="scroll"><table id="taskTable"></table></div>
<p class="note">每轮难度不同，请在同一轮内比较。复用指留出预测选用过从历史结构派生的规则。计费不代表实际用时。首版与修订版使用相同数据，修订版属于开发复测。</p>
</div></main><script>
const data=__DATA__, by=k=>document.getElementById(k),names=['改造前','首版','修订版'],colors=['#506989','#b46518','#007668'];
const sum=v=>v.reduce((a,b)=>a+b,0),mean=v=>sum(v)/v.length,fmt=n=>n.toFixed(2),fine=n=>n.toFixed(5);
if(!data.first)by('first').parentElement.hidden=true;
for(const [id,rows] of [['runSeed',data.runs],['taskSeed',data.tasks]])for(const s of new Set(rows.map(r=>r.seed)))by(id).add(new Option(s,s));
const versions=()=>by('first').checked?[0,1,2]:[0,2];
function draw(id,groups,k,stride,unit){
 const lines=groups.map(g=>g[0][k].map((_,i)=>mean(g.map(r=>r[k][i]))));
 const n=lines[0].length,top=Math.max(.00001,...lines.flat())*1.08,x=i=>79+i*789/(n-1),y=v=>211-189*v/top;
 let content='';
 for(let j=0;j<=4;j++){let t=top*j/4;content+='<path d="M70 '+y(t)+' H880" stroke="#dfe8ea"/><text x="62" y="'+(y(t)+4)+'" text-anchor="end">'+Number(t.toPrecision(3))+'</text>'}
 lines[0].forEach((_,i)=>content+='<text x="'+x(i)+'" y="238" text-anchor="middle">'+(i+1)*stride+'</text>');
 lines.forEach((v,j)=>{const z=versions()[j];content+='<polyline stroke-width="3" fill="none" stroke="'+colors[z]+'" points="'+v.map((p,i)=>x(i)+','+y(p)).join(' ')+'"/>';
 v.forEach((p,i)=>content+='<circle r="5" cx="'+x(i)+'" cy="'+y(p)+'" fill="'+colors[z]+'" stroke="white"><title>'+names[z]+' · '+(i+1)*stride+unit+' · '+fine(p)+'</title></circle>')});
 by(id).innerHTML=content;
}
function table(id,cols,groups,metrics){
 const row=(a,tag)=>'<tr>'+a.map(v=>'<'+tag+'>'+v+'</'+tag+'>').join('')+'</tr>';
 by(id).innerHTML='<thead>'+row(['版本',...cols],'th')+'</thead><tbody>'+groups.map((g,i)=>row([names[versions()[i]],...metrics(g)],'td')).join('')+'</tbody>';
}
function update(){
 const is=(id,val)=>by(id).value==='all'||by(id).value===val;
 const runs=versions().map(z=>data.runs.filter(r=>z===r.version&&is('mode',r.mode)&&is('start',r.start)&&is('runSeed',r.seed)));
 draw('runs',runs,by('metric').value,560,' 步');
 table('runTable',['最终误差','整程在线误差','晋升','当步退出','留存 64 步','平均计费'],runs,g=>{
 const total=k=>sum(g.map(r=>r[k]));
 return [fmt(mean(g.map(r=>r.error.at(-1)))),fmt(mean(g.map(r=>mean(r.online)))),total('born'),total('lost'),total('kept')+' / '+total('eligible'),fmt(mean(g.map(r=>r.cost)))]});
 const tasks=versions().map(z=>data.tasks.filter(r=>r.version===z&&is('arm',r.arm)&&is('taskSeed',r.seed)));
 draw('tasks',tasks,by('time').value,1,' 轮');
 table('taskTable',['64 步误差','96 步误差','整轮在线误差','复用任务','零计费任务','平均计费'],tasks,g=>{
 const values=k=>g.flatMap(r=>r[k].slice(8)),cost=values('cost');
 return [...['early','error','online'].map(k=>fine(mean(values(k)))),sum(values('reuse'))+' / '+cost.length,cost.filter(v=>v===0).length,fmt(mean(cost))]});
}
document.querySelectorAll('select,input').forEach(el=>el.onchange=update);update();
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    root = parser.parse_args().folder
    payload = json.dumps(collect(root), allow_nan=False).replace("<", "\\u003c")
    (root / "comparison.html").write_text(PAGE.replace("__DATA__", payload), encoding="utf8")
