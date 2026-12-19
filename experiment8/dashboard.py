"""Build a single offline HTML file from the validated metrics."""
import pandas as pd

from experiment8.benchmark import RESULTS

HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Experiment 08 · Version retrieval</title>
<style>
body{margin:5vw auto;padding:0 4vw;max-width:1100px;color:#172b33;background:#f5f7f4;font:16px/1.55 system-ui}
h1{font-size:clamp(26px,4vw,44px);line-height:1.15;letter-spacing:-.04em;margin:12px 0}
small{font-weight:700;letter-spacing:.14em;color:#076a62}
section{background:white;border:1px solid #dce3dc;border-radius:14px;padding:20px;margin:24px 0}
nav{display:flex;gap:14px;flex-wrap:wrap}label{font-size:14px;color:#415962}
select{display:block;margin-top:6px;padding:9px;font:inherit;border:1px solid #bdcbc8;border-radius:6px;background:white}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{text-align:right;padding:10px;border-bottom:1px solid #e4edea}th:first-child,td:first-child{text-align:left}
td{background:linear-gradient(to right,#dcf2ec var(--bar),transparent var(--bar))}
td.best{font-weight:bold;color:#065853;background:#9de0cd}
div{overflow:auto}p{max-width:85ch;color:#445961} a{color:#08675b}
</style>
<small>08 / MUSIC INFORMATION RETRIEVAL</small>
<h1>How much of a song is enough?</h1>
<p>Search 60 recordings for one cover. Each column shows the query duration. The gallery stays fixed across methods. Dark green marks the highest value.</p>
<section><nav>
<label>Collection<select id="dataset"><option>Covers80</option><option value="SHS">SHS100K subset</option></select></label>
<label>Query selection<select id="cohort"><option value="all">All queries</option><option value="middle">Middle region only</option><option value="exclude_full_exact">Exclude matching videos by work</option><option value="exclude_full_work">Exclude linked works</option></select></label>
<label>Metric<select id="metric"><option value="recall1">Recall@1</option><option value="recall5">Recall@5</option><option value="recall10">Recall@10</option><option value="mrr">MRR</option></select></label>
<label>Padding<select id="padding"><option value="both">Show both</option><option value="default">Default only</option></select></label>
</nav><p id="count"></p><div><table id="grid"></table></div></section>
<p><b>Reading the table.</b> L9 and Early9+11 use standardized MERT frames and DTW. MERIT combines melody and rhythm. VINet and MIREX refer to Discogs-VINet and its MIREX 2024 full-set checkpoint. The repeat rows cycle the query CQT to fill the model context. Full tracks have no repeat variant.</p>
<p>For SHS, the MIREX training manifest contains three sampled video IDs. Linking all known versions identifies 21 potentially overlapping query works in total. Exclusion filters remove query works only. Undetected overlap remains possible.</p>
<a href="metrics.csv">Download metrics</a> · <a href="paired.csv">Paired intervals</a> · <a href="overlap.csv">Overlap audit</a>
<script>
const data=__DATA__, el=id=>document.getElementById(id), durations=[5,10,20,30,60,0];
function render(){
 const ds=el('dataset').value, c=el('cohort'), metric=el('metric').value;
 for(let opt of c.options)opt.disabled=ds==='Covers80'&&opt.value.startsWith('exclude');
 if(c.selectedOptions[0].disabled)c.value='all';
 let rows=data.filter(r=>r.dataset===ds&&r.cohort===c.value&&(el('padding').value==='both'||!r.method.endsWith('-repeat')));
 let methods=[...new Set(rows.map(r=>r.method))].sort((a,b)=>Number(a.endsWith('-repeat'))-Number(b.endsWith('-repeat')));
 const pick=(m,d)=>rows.find(r=>r.method===m&&r.seconds===d);
 const max=durations.map(d=>Math.max(...rows.filter(r=>r.seconds===d).map(r=>r[metric])));
 el('count').textContent=rows[0].works+' works · Queries per duration in column order: '+durations.map(d=>pick(methods[0],d).queries).join(' / ');
 el('grid').innerHTML='<tr><th>Method</th>'+durations.map(d=>'<th>'+(d?d+' s':'Full')+'</th>').join('')+'</tr>'+methods.map(m=>'<tr><td>'+m+'</td>'+durations.map((d,i)=>{
 let r=pick(m,d); if(!r)return '<td>—</td>';
 let v=r[metric]; return '<td class="'+(v===max[i]?'best':'')+'" style="--bar:'+100*v+'%">'+(metric==='mrr'?v.toFixed(3):(100*v).toFixed(1)+'%')+'</td>';
 }).join('')+'</tr>').join('');
}
document.querySelectorAll('select').forEach(s=>s.onchange=render);render();
</script></html>"""

data = pd.read_csv(RESULTS / "metrics.csv").to_json(orient="records")
(RESULTS / "index.html").write_text(HTML.replace("__DATA__", data), encoding="utf-8")
