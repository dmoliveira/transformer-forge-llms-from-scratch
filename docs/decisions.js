"use strict";
const el = id => document.getElementById(id);
const num = d3.format(",.0f"), f = d3.format(".2f"), loss = d3.format(".3f"), pp = d3.format("+.2f");
const labels = {dense:"Full projection",pair:"Two rows",alias:"Rename entities",batch:"Two rows × 32",
  gentle:"Lower rate",full:"Train table",compact:"Active rows",regular:"No dropout",varied:"Varied facts"};
const palette = ["#6fc2ff","#f8b367","#59dec3","#ce9afd","#ff8f9e"];
const tasks = {ordering:"Ordering",boolean:"Boolean",addition:"Addition",reversed:"Reversed"};
const engines = ["python","rust"], standard = Object.keys(tasks).slice(0,3);
const engineName = key => key === "python" ? "Python" : "Rust";
const first = "decisions-001", second = "decisions-002";
const reports = {};
let study, active;
const selections = () => el("engine").value === "all" ? engines : [el("engine").value];
const seeds = () => el("seed").value === "all" ? active.metadata.settings.seeds : [+el("seed").value];
const key = (method,seed,backend) => [method,seed,backend].join("-");
const runKeys = () => active.methods.flatMap(method => selections().flatMap(b => seeds().map(s=>key(method,s,b))));
const groups = () => active.methods.flatMap((method,index) => selections().map(b => ({
  method,index,b, label:labels[method]+" · "+engineName(b),
  keys:seeds().map(s=>key(method,s,b)), runs:seeds().map(s=>active.runs[key(method,s,b)])
})));
function clock(s) {
  const n=Math.round(s);
  return (n>=3600 ? Math.floor(n/3600)+"h " : "")+Math.floor(n%3600/60)+"m "+String(n%60).padStart(2,"0")+"s";
}
function list(id, lines) {
  d3.select("#"+id).selectAll("li").data(lines).join("li").text(d=>d);
}
function table(id, headers, values) {
  el(id).replaceChildren();
  const tab=d3.select("#"+id).append("table");
  tab.append("thead").append("tr").selectAll("th").data(headers).join("th").attr("scope","col").text(d=>d);
  const body=tab.append("tbody");
  for(const row of values) {
    const tr=body.append("tr");
    row.forEach((v,i)=>{
      const td=tr.append("td");
      if (!i) td.attr("role","rowheader");
      if (v instanceof Node) td.node().append(v);
      else td.text(v);
    });
  }
  return body;
}
function link(id,name) {
  const a=document.createElement("a");
  a.href="studies/"+id+"/"+name+".jsonl";
  a.textContent="JSONL";
  return a;
}
function speed(report) {
  const methods=["dense","pair","batch"];
  const chart=d3.select("#speed-chart");
  const rates=report.rates;
  const max=d3.max(engines,b=>d3.max(methods,m=>rates[b][m].throughput));
  chart.append("strong").text("Decisions per second");
  const legend=chart.append("div");
  legend.append("span").style("color",palette[0]).text("Python");
  legend.append("span").style("color",palette[1]).text("  /  Rust");
  for (const m of methods) {
    const detail=chart.append("div").attr("class","bar-label");
    detail.append("span").text(labels[m]);
    detail.append("b").text(engines.map(b=>num(rates[b][m].throughput)).join(" / "));
    engines.forEach((b,i)=>chart.append("div").attr("class","track").style("--tone",palette[i])
      .attr("title",engineName(b)+" · "+num(rates[b][m].throughput)+" decisions/s")
      .append("div").style("width",rates[b][m].throughput/max*100+"%"));
  }
  chart.append("small").text("Median of three CPU trials per setting");
  const checks=Object.entries(report.checks).filter(([k])=>k.startsWith("speed-")).map(([,v])=>v);
  list("speed-notes",[
    "Projecting just the two answer rows at batch size one yielded "+engines.map(b=>f(rates[b].pair.relative)+"× in "+engineName(b)).join(" and ")+".",
    "With 32 questions per batch, the measured throughput ratios were "+engines.map(b=>f(rates[b].batch.relative)+"× in "+engineName(b)).join(" and ")+" against the full single-question baseline.",
    num(d3.sum(checks,d=>d.changed))+" decisions changed across the timing runs against the initial Python predictions. The same 1,024 inputs recur in every trial."
  ]);
  const trials=Object.entries(report.speed);
  table("speed-table",["Backend","Projection","Batch","Decisions/s","Factor","p50 ms","p95 ms","p99 ms","Peak MiB"],
    engines.flatMap(b=>methods.map(m=>{
      const r=rates[b][m], suffix="-"+m+"-"+b;
      return [engineName(b),labels[m],m==="batch"?32:1,num(r.throughput),f(r.relative)+"×",loss(r.p50_ms),loss(r.p95_ms),loss(r.p99_ms),
        f(d3.max(trials.filter(([k])=>k.endsWith(suffix)),([k])=>report.phases[k].peak_rss_mib))];
    })));
  table("speed-files",["Trial","Batches","Decisions/s","p50 ms","p95 ms","p99 ms","Worker time","Peak MiB","Log"],
    trials.map(([k,t])=>[k,t.latency.n,num(t.decisions_per_s),loss(t.latency.p50),loss(t.latency.p95),loss(t.latency.p99),
      f(report.phases[k].wall_s)+" s",f(report.phases[k].peak_rss_mib),link(first,k)]));
}
function taskMap() {
  const metric=el("scoring").value;
  el("scoring-note").textContent={
    accuracy:"One prompt per decision. Always answering yes gets 50% on every balanced task.",
    both:"Score a pair only if both questions are answered correctly and independently. A constant answer earns 0%. Independent coin flips average 25%.",
    joint:"Given a known pair of opposite questions, assign yes to the higher margin. Ties count as failures. This requires two prompts to answer one original question, or no extra work if both were already scored. It uses an additional constraint."
  }[metric];
  const ref=metric==="both"?25:50;
  const scale=d3.scaleLinear().domain([0,ref,100]).range(["#924333","#173047","#55dfbf"]);
  const rows=groups();
  const values=rows.map(g=>Object.keys(tasks).map(k=>g.runs.map(r=>r.test.tasks[k][metric])));
  const body=table("task-map",["Method",...Object.values(tasks)],rows.map((g,i)=>[g.label,...values[i].map(v=>{
    const span=document.createElement("span");
    span.textContent=f(d3.mean(v))+"%";
    if(v.length>1){
      const range=document.createElement("small");
      range.textContent=f(d3.min(v))+" – "+f(d3.max(v));
      span.append(range);
    }
    return span;
  })]));
  body.selectAll("tr").each(function(_,i){
    d3.select(this).selectAll("td").each(function(_,j){
      if(!j)return;
      const color=scale(d3.mean(values[i][j-1]));
      d3.select(this).style("background",color).style("color",d3.lab(color).l>54?"#05111a":"#fff");
    });
  });
}
function curves() {
  if (!active) return;
  const task=el("task").value, accuracy=el("measure").value==="accuracy";
  const lines=groups().map(g=>{
    const points=g.runs.map(r=>r.train.validation.filter(v=>v.task===task));
    const values=points[0].map((v,i)=>[v.step,d3.mean(points,a=>accuracy ? 100*a[i].correct/a[i].n : a[i].val_loss)]);
    return {...g,values};
  });
  const parent=el("curve");
  const width=Math.max(parent.clientWidth,244), height=310;
  parent.replaceChildren();
  const svg=d3.select(parent).append("svg").attr("viewBox",[0,0,width,height]).attr("role","img")
    .attr("aria-label","Validation "+(accuracy?"accuracy":"loss")+" over optimizer updates for "+tasks[task]);
  const x=d3.scaleLinear().domain([0,active.metadata.settings.steps]).range([46,width-18]);
  const y=d3.scaleLinear().domain([0,accuracy?100:d3.max(lines,l=>d3.max(l.values,d=>d[1]))*1.03]).nice().range([height-50,22]);
  svg.append("g").attr("transform","translate(0,"+(height-50)+")").call(d3.axisBottom(x).ticks(width<480?4:9).tickFormat(d3.format("d")));
  svg.append("g").attr("transform","translate(46,0)").call(d3.axisLeft(y).ticks(5).tickSize(64-width).tickFormat(v=>accuracy?v+"%":f(v)));
  svg.append("text").attr("x",width/2).attr("y",height-6).attr("fill","#cadbe8").attr("text-anchor","middle").text("Optimizer updates");
  el("line-legend").replaceChildren();
  for (const {index,b,values,label} of lines) {
    const tone=palette[index];
    const dashed=b==="rust";
    d3.select("#line-legend").append("span").style("color",tone).text((dashed?"┄ ":"━ ")+label);
    const points=d3.line().x(d=>x(d[0])).y(d=>y(d[1]));
    svg.append("path").attr("d",points(values)).attr("fill","none").attr("stroke",tone).attr("stroke-width",dashed?2:3.4)
      .attr("stroke-dasharray",dashed?"6 4":null).attr("opacity",dashed?1:.72);
    svg.append("g").selectAll("circle").data(values).join("circle").attr("cx",d=>x(d[0])).attr("cy",d=>y(d[1]))
      .attr("r",dashed?2.5:4).attr("tabindex",0).attr("fill",tone).append("title")
      .text(d=>label+" · step "+d[0]+" · "+(accuracy?f(d[1])+"%":loss(d[1])));
  }
}
const averageTask = (r,metric) => d3.mean(standard,t=>r.test.tasks[t][metric]);
function quality() {
  const rows=groups();
  table("quality",["Method","Train mean","Last 60","Validation","Test","Test accuracy","Examples/s","Wall time"],
    rows.map(g=>[g.label,loss(d3.mean(g.runs,r=>r.train.train_loss)),loss(d3.mean(g.runs,r=>r.train.final_loss)),
      loss(d3.mean(g.runs,r=>d3.mean(r.train.validation.slice(-3),v=>v.val_loss))),
      loss(d3.mean(g.runs,r=>averageTask(r,"loss"))),f(d3.mean(g.runs,r=>averageTask(r,"accuracy")))+"%",
      num(d3.mean(g.runs,r=>r.train.examples_per_s)),clock(d3.mean(g.keys,k=>active.phases["train-"+k].wall_s+active.phases["test-"+k].wall_s))]));
  const compare=[];
  for(const g of rows) {
    if(!g.index && study===first)continue;
    const before=g.index?active:reports[first];
    const prior=g.index?active.methods[g.index-1]:"alias";
    const siblings=seeds().map(s=>before.runs[key(prior,s,g.b)]);
    const delta=task=>pp(d3.mean(g.runs,(r,i)=>r.test.tasks[task].accuracy-siblings[i].test.tasks[task].accuracy));
    const change=g.index ? num(d3.sum(g.keys,k=>active.changes[k].changed))+" / "+num(1024*g.keys.length) : "—";
    compare.push([g.label,labels[prior],...Object.keys(tasks).map(delta),
      f(d3.median(g.runs,(r,i)=>r.train.examples_per_s/siblings[i].train.examples_per_s))+"×", change]);
  }
  table("delta",["Method","Previous","Ordering","Boolean","Addition","Reversed","Median speed","Changed"],compare);
  const settings=active.metadata.settings;
  const run=active.runs[runKeys()[0]];
  const info = study === first
    ? "Each run starts at the GPT-2 Mini rotary checkpoint. We first project the full vocabulary and keep two scores. Next we compute just those two scores. Finally we also rename each entity by its order of appearance. Token embeddings stay frozen."
    : "Lower rate starts from the same rotary weights as Rename entities in experiment 01. Peak learning rate drops from 0.002 to 0.0005. Then we train the entire token table, retain only active rows during training, remove dropout and finally reverse the facts in 25% of training pairs. Each method restarts from the parent.";
  el("design").textContent=info+" Each update uses "+settings.batch+" examples. Each run evaluates "+num(d3.sum(Object.values(run.test.tasks),t=>t.n))+" prompts.";
  const last=active.methods.at(-1);
  const simple=active.methods[0];
  const taskScore=(m,t)=>f(d3.mean(rows.filter(g=>g.method===m).flatMap(g=>g.runs),r=>r.test.tasks[t].accuracy))+"%";
  const notes=[
    labels[last]+" scored "+taskScore(last,"ordering")+" on ordinary ordering and "+taskScore(last,"reversed")+" on the reversed premises.",
    "Boolean accuracy changed from "+taskScore(simple,"boolean")+" to "+taskScore(last,"boolean")+". Addition changed from "+taskScore(simple,"addition")+" to "+taskScore(last,"addition")+".",
    study===first?"Renaming can turn unseen names into familiar prompts. Reversed premises are withheld during training.":"The active table has "+active.metadata.methods.compact.rows+" rows. It expands back to 40,478 rows for testing. The final stage has already seen the reversed wording during training."
  ];
  if(study===second) {
    const compact=rows.filter(g=>g.method==="compact");
    notes.push("Full table → active rows, median training throughput ratio by backend · "+compact.map(g=>engineName(g.b)+" "+
      f(d3.median(g.keys,k=>active.changes[k].train_factor))+"×").join(" · ")+".");
    const compared=compact.flatMap(g=>g.keys.map(k=>active.changes[k]));
    if(compared.every(c=>c.weights)){
      const gap=d3.max(compared,c=>c.weights.max_abs);
      notes.push("After restoring the full table, the largest absolute weight difference from full-table training was "+
        (gap?gap.toExponential(2):"zero")+". The predictions differ on "+num(d3.sum(compared,c=>c.changed))+
        " of "+num(d3.sum(compared,c=>c.n))+" test questions across the selected runs.");
    }
  }
  list("observations",notes);
}
function resources() {
  const phase=el("phase").value;
  const rows=runKeys().map(k=>{
    const r=active.runs[k];
    const [method,s,b]=k.split("-");
    const prefix=phase==="test"?"test-":"train-";
    const record=active.phases[prefix+k];
    const t=phase==="test"?r.test.latency:phase==="train"?r.train.latency:r.train.validation_latency;
    const speed=phase==="test"?r.test.decisions_per_s:phase==="train"?r.train.examples_per_s:null;
    return [labels[method]+" · "+engineName(b),s,clock(record.wall_s),num(t.n),loss(t.p50),loss(t.p95),loss(t.p99),
      speed?num(speed):"—",f(record.peak_rss_mib),link(study,prefix+k)];
  });
  table("resources",["Run","Seed","Worker time","Samples","p50 ms","p95 ms","p99 ms","Examples/s","Peak MiB","Log"],rows);
}
function render() {
  study=el("study").value;
  active=reports[study];
  const cfg=active.metadata.settings;
  const keys=runKeys();
  const total=d3.sum(keys,k=>active.phases["train-"+k].wall_s+active.phases["test-"+k].wall_s);
  const totals=el("totals");
  totals.replaceChildren();
  for(const [n,caption] of [[clock(total),"Selected worker time"],[active.methods.length,"Iterations"], [keys.length,"Training runs"],[num(cfg.steps),"Updates per run"],[num(cfg.steps*keys.length),"Total updates"]]){
    const box=d3.select(totals).append("div");
    box.append("strong").text(n);
    box.append("small").text(caption);
  }
  const matched=active.methods.flatMap(m=>seeds().map(s=>active.checks[m+"-"+s]));
  el("parity").textContent="Python and Rust disagreed on "+num(d3.sum(matched,x=>x.changed))+" of "+num(d3.sum(matched,x=>x.n))+
    " decisions across paired runs for the selected seeds. This compares both backends even in a single-backend view. Frozen timing trials are separate from the training totals.";
  el("export").href="studies/"+study+"/report.json";
  el("configuration").textContent=JSON.stringify(active.metadata,null,2);
  taskMap(); curves(); quality(); resources();
  const url=new URL(location.href);
  url.searchParams.set("study",study);
  history.replaceState(null,"",url);
}
async function init() {
  const ids=await d3.json("studies/index.json");
  await Promise.all(ids.map(async id=>{reports[id]=await d3.json("studies/"+id+"/report.json");}));
  el("study").replaceChildren(...ids.map(id=>new Option(id===first?"01 · Shortlist and aliases":"02 · Train active rows",id)));
  const requested=new URL(location.href).searchParams.get("study");
  el("study").value=ids.includes(requested)?requested:ids.at(-1);
  const settings=reports[first].metadata.settings;
  el("seed").replaceChildren(new Option("All seeds","all"),...settings.seeds.map(s=>new Option(s,s)));
  for(const id of ["study","engine","seed"])el(id).addEventListener("change",render);
  el("scoring").addEventListener("change",taskMap);
  el("phase").addEventListener("change",resources);
  for(const id of ["measure","task"])el(id).addEventListener("change",curves);
  window.addEventListener("resize",curves);
  el("ready").hidden=false;
  speed(reports[first]);
  activeCost(await d3.json("studies/active-001/report.json"));
  render();
  el("progress").hidden=true;
}
init().catch(e=>{console.error(e);el("progress").textContent="Could not read all the results. Serve the docs folder over HTTP and check the study index.";});

function activeCost(report){
  const cfg=report.metadata.settings;
  const n=report.metadata.methods.compact.rows;
  const all=report.metadata.methods.full.rows;
  const methods=["full","compact"];
  const worker=engines.flatMap(b=>cfg.seeds.flatMap(s=>methods.map(m=>{
    const k=key(m,s,b), r=report.runs[k], t=r.train, p=report.phases["train-"+k];
    return {k,b,s,m,t,p,wall:1e6/t.timed_per_s,cpu:t.cpu_us_per_question,memory:p.peak_rss_mib,
            accuracy:d3.mean(Object.values(r.test.tasks),score=>score.accuracy)};
  })));
  const pairs=engines.flatMap(b=>cfg.seeds.map(s=>{
    const k=key("compact",s,b);
    return {b,s,c:report.changes[k],previous:reports[second].changes[k]};
  }));
  el("row-count").textContent=num(n);
  for(const [value,caption] of [[num(all)+" → "+num(n),"Training table rows"],
    [clock(report.total_s),"Total worker time"],[worker.length,"Training runs"],[num(cfg.steps*worker.length),"Updates"]]){
    const item=d3.select("#cost-cards").append("div");
    item.append("strong").text(value);item.append("small").text(caption);
  }
  const bullets=engines.map(b=>{
    const selected=pairs.filter(p=>p.b===b);
    const speed=d3.median(selected,p=>p.c.cpu_factor);
    const wall=d3.median(selected,p=>p.c.wall_factor);
    return engineName(b)+" · Full-table CPU time divided by active-row CPU time was "+f(speed)+
      "×. The median elapsed speed ratio was "+f(wall)+"×.";
  });
  const compared=pairs.flatMap(p=>[p.c,p.previous]);
  bullets.push("Across both budgets, "+num(d3.sum(compared,w=>w.weights.changed))+" final parameter values differed. "+
    num(d3.sum(compared,w=>w.changed))+" of "+num(d3.sum(compared,w=>w.n))+" decisions changed.");
  list("cost-findings",bullets);
  function draw(){
    const metric=el("cost-unit").value;
    const groups=engines.flatMap((b,i)=>methods.map(m=>({b,m,i,value:d3.median(
      worker.filter(r=>r.b===b&&r.m===m),r=>r[metric])})));
    const max=d3.max(groups,g=>g.value);
    el("cost-bars").replaceChildren();
    for(const {b,m,i,value} of groups){
      const row=d3.select("#cost-bars").append("div"), label=row.append("p");
      label.append("span").text(engineName(b)+" · "+(m==="full"?"Full table":"Active rows"));
      label.append("b").text(f(value)+(metric==="memory"?" MiB":" μs"));
      row.append("div").attr("class","track").append("div").style("background",palette[i+1])
        .style("width",100*value/max+"%");
    }
  }
  draw();
  el("cost-unit").addEventListener("change",draw);
  table("cost-table",["Engine","Seed","CPU · 240","Elapsed · 240","Elapsed · 2,400","Weight Δ max · 240","Answers Δ · 240"],
    pairs.map(({b,s,c,previous})=>[engineName(b),s,f(c.cpu_factor)+"×",f(c.wall_factor)+"×",f(previous.train_factor)+"×",
      c.weights.max_abs===0?"0":c.weights.max_abs.toExponential(2),c.changed+" / "+num(c.n)]));
  table("cost-runs",["Method","Seed","CPU μs/input","Wall μs/input","Peak MiB","p50 ms","p95 ms","p99 ms","Train loss","Test accuracy","Train","Test"],
    worker.map(({k,b,s,m,t,wall,cpu,memory,accuracy})=>[engineName(b)+" · "+labels[m],s,f(cpu),f(wall),f(memory),
      f(t.timed.p50),f(t.timed.p95),f(t.timed.p99),loss(t.train_loss),f(accuracy)+"%",link("active-001","train-"+k),link("active-001","test-"+k)]));
  el("cost-settings").textContent=JSON.stringify(report.metadata,null,2);
}
