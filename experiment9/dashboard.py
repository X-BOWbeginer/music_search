"""Build a standalone context comparison for the local benchmark."""
import pandas as pd

from experiment9.evaluate import OUTPUT

HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>09 · Full-context retrieval</title>
<style>
body{margin:40px auto;max-width:1050px;padding:0 4vw;background:#f4f6f2;font:16px/1.5 system-ui;color:#132d37}
h1{font-size:clamp(26px,4vw,44px);letter-spacing:-.04em;margin:8px 0}
small{letter-spacing:.13em;font-weight:700;color:#006657}
section{background:white;border-radius:16px;border:1px solid #d6e0d9;margin:20px 0;padding:20px}
nav{display:flex;gap:12px;flex-wrap:wrap}label{font-size:14px}
select{display:block;margin-top:4px;border:1px solid #b9c9c3;background:white;padding:8px;border-radius:6px;font:inherit}
article{overflow:auto}table{border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums;width:100%}
td,th{border-bottom:1px solid #e2e7e4;text-align:right;padding:9px}td:first-child,th:first-child{text-align:left}
.good{color:#006758;background:#def3eb}.bad{color:#932f1b;background:#fff1e8}
p{color:#45616a;max-width:85ch}a{color:#056458}svg{width:100%;min-width:550px}
</style>
<small>09 / MERT-330M &nbsp; · &nbsp; CROSS-VERSION SEARCH</small>
<h1>Does a longer context improve retrieval?</h1>
<p>Every query and reference recording is encoded independently in one pass.
The comparison uses the same audio with five-second encoder windows. Both runs use 5 Hz features and subsequence DTW.</p>
<section>
<nav>
<label>Dataset<select id="d"><option>Covers80</option><option value="SHS">SHS100K subset</option></select></label>
<label>Method<select id="m"><option>L9-z</option><option>Early9+11-z</option><option>L7-z</option><option>L8-z</option><option>L11-z</option><option>L9-fixed</option></select></label>
<label>Metric<select id="k"><option value="recall1">Recall@1</option><option value="recall10">Recall@10</option><option value="recall5">Recall@5</option><option value="mrr">MRR</option></select></label>
<label>Locations<select id="s"><option value="all">Original protocol</option><option value="middle">Middle region</option></select></label>
</nav>
<p><b style="color:#006758">● Full context</b> &nbsp; <b style="color:#b45524">● Five-second windows</b></p>
<article><svg viewBox="0 0 780 265" id="chart"></svg><table id="table"></table></article>
<p id="caption"></p></section>
<p>Each search ranks 60 candidates. The last row combines 5, 10 and 20 seconds. The intervals use 5,000 paired bootstrap samples of works. Dashes indicate missing archived baselines. A full query is a whole song.</p>
<p>L9-fixed reuses the original development statistics. Other full-context runs refit them on the same 40 development recordings. Early9+11 averages the two layer similarities before alignment.</p>
<a href="metrics.csv">Download all results</a>
<script>
const data=__DATA__,el=id=>document.getElementById(id);
function render(){
 const k=el('k').value, old='old_'+k;
 const rows=data.filter(r=>r.dataset===el('d').value&&r.method===el('m').value&&r.scope===el('s').value);
 const label=x=>x==='0'?'Full':x+' s', fmt=x=>x==null?'—':k==='mrr'?x.toFixed(3):(x*100).toFixed(2)+'%';
 const delta=x=>(x>0?'+':'')+(k==='mrr'?x.toFixed(3):(100*x).toFixed(2));
 const chart=rows.slice(0,6), X=i=>78+130*i, Y=v=>225-v*204;
 let html='';
 for(let i=0;i<=4;i++){
 let y=Y(i/4);
 html+='<path d="M55 '+y+' H760" stroke="#d9e1de"/><text x="43" y="'+(y+5)+'" text-anchor="end">'+(k==='mrr'?i/4:i*25+'%')+'</text>';
 }
 chart.forEach((r,i)=>html+='<text x="'+X(i)+'" y="252" text-anchor="middle">'+label(r.seconds)+'</text>');
 for(let [field,color] of [[old,'#b45524'],[k,'#006758']]){
 let points=chart.flatMap((r,i)=>r[field]==null?[]:[[X(i),Y(r[field]),fmt(r[field])]]);
 html+='<polyline stroke-width="3" fill="none" stroke="'+color+'" points="'+points.map(([x,y])=>x+','+y).join(' ')+'"/>';
 for(let [x,y,v] of points)html+='<circle cx="'+x+'" cy="'+y+'" r="5" fill="'+color+'"><title>'+v+'</title></circle>';
 }
 el('chart').innerHTML=html;
 el('table').innerHTML='<tr><th>Query</th><th>Count</th><th>5 s windows</th><th>Full context</th><th>Change</th><th>95% interval</th></tr>'+rows.map(r=>{
 let v=r['delta_'+k],lo=r['low_'+k],hi=r['high_'+k];
 return '<tr><td>'+label(r.seconds)+'</td><td>'+r.queries+'</td><td>'+fmt(r[old])+'</td><td>'+fmt(r[k])+'</td><td class="'+(lo>0?'good':hi<0?'bad':'')+'">'+(v==null?'—':delta(v))+'</td><td>'+(v==null?'—':delta(lo)+' to '+delta(hi))+'</td></tr>';
 }).join('');
 el('caption').textContent='Changes in '+(k==='mrr'?'MRR units':'percentage points')+'. Highlighting indicates intervals excluding zero.';
}
document.querySelectorAll('select').forEach(s=>s.onchange=render);render();
</script></html>"""

if __name__ == "__main__":
    data = pd.read_csv(OUTPUT / "metrics.csv", dtype={"seconds": str})
    html = HTML.replace("__DATA__", data.to_json(orient="records"))
    (OUTPUT / "index.html").write_text(html, encoding="utf-8")
