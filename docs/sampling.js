"use strict";

const ordinary=["proportional","balanced"],names={proportional:"Proportional",balanced:"Balanced",whole:"Whole record"};
let plans=ordinary,recipes=ordinary.map(p=>names[p]),baseline,extension,profiles,exportRows;
const studyPath="studies/sampling-001/",families=["gpt1","gpt2"];
let study,meta,seeds,prep;
const readRun=(m,s,e,p)=>study.runs[[m,s,p,e].join("-")];
const pair=(m,s,e)=>plans.map(p=>readRun(m,s,e,p));
const totals=(s,p)=>(p==="whole"?extension.metadata:meta).plans[p+"-"+s].windows;
const isWhole=()=>value("comparison")==="whole";
const runName=(m,s,e)=>modelName(m)+" · "+s+" · "+nameOf(e);
const rate=n=>count(Math.round(n));
const bytes=n=>f(n/1e6)+" MB";

function coverage(){
  const svg=d3.select("#coverage").append("svg").attr("role","img").attr("viewBox",[0,0,340,208])
    .attr("aria-label","Proportional sampling reached nine, nine and eight streams in three seeds. Balanced sampling reached all fourteen.");
  plans.forEach((p,i)=>{
    const start=6+i*109;
    label(svg,5,start+10,recipes[i],"start",pairedTones[i]).attr("font-weight",700).attr("font-size",14);
    seeds.forEach((s,j)=>{
      const y=start+j*23+20,t=totals(s,p);
      label(svg,5,y+12,String(s));
      label(svg,335,y+12,d3.sum(Object.values(t),n=>+(n>0))+" / 14","end");
      meta.streams.forEach((k,a)=>{
        svg.append("rect").attr("x",35+a*18).attr("y",y).attr("width",15.3).attr("height",15.3)
          .attr("fill",t[k]?pairedTones[i]:"#203345").attr("stroke",t[k]?"none":"#456178")
          .attr("rx",3).attr("class","pulse").style("animation-delay",a*19+"ms").append("title")
          .text(titles[k]+" · "+t[k]+" windows in seed "+s);
      });
    });
  });
}
function summary(){
  const rows=[],points=[],findings=[];
  for(const m of families){
    const observations=seeds.map(s=>engines.map(e=>study.changes[[m,s,e].join("-")]));
    const estimates=engines.map((e,i)=>nameOf(e)+" "+shift(d3.mean(observations,c=>c[i].loss))+
      " nats and "+shift(d3.mean(observations,c=>c[i].top1))+" percentage points in top-1");
    const improved=observations.filter(d=>d.every(x=>x.loss<0)).length;
    findings.push(modelName(m)+" · "+estimates.join(". ")+". "+recipes[1]+" sampling lowered loss in both runtimes on "+improved+" of "+seeds.length+" seeds.");
    for(const e of engines){
      const values=seeds.map(s=>pair(m,s,e));
      const scores=values.map(row=>row.map(r=>r.test.macro.loss));
      scores.forEach((d,i)=>points.push({key:runName(m,seeds[i],e),d}));
      for(const [i,policy] of recipes.entries()){
        const runs=values.map(r=>r[i]);
        const mean=fn=>d3.mean(runs,fn);
        rows.push([modelName(m)+" · "+nameOf(e),policy,precise(mean(r=>r.test.macro.loss)),
          i?shift(d3.mean(scores,d=>d[1]-d[0])):"—",pct(mean(r=>r.test.macro.top1)),
          pct(mean(r=>r.test.macro.top5)),precise(mean(r=>r.train.validation.at(-1).val_loss)),
          pct(mean(r=>r.ordering.accuracy)),pct(mean(r=>100*r.ordering.both/128))]);
      }
    }
  }
  const never=meta.streams.filter(k=>seeds.every(s=>totals(s,plans[0])[k]===0));
  if(isWhole())findings.unshift("The same 84 task windows contained 91 complete records before the shift and 130 afterward. The remaining 84 windows use the same text in each policy.");
  else findings.unshift("All proportional plans skipped "+new Intl.ListFormat("en").format(never.map(k=>titles[k]))+". The balanced plans gave each of them 1,024 training targets.");
  const decisions=Object.entries(study.runs).filter(([k])=>plans.includes(k.split("-")[2])).map(([,r])=>r.ordering.both);
  findings.push(d3.max(decisions)===0?
    "No run in this comparison solved even one of the 128 ordering pairs in both directions.":
    "Complete ordering pairs ranged from "+d3.min(decisions)+" to "+d3.max(decisions)+" out of 128. This small test cannot establish general reasoning.");
  d3.select("#findings").selectAll("li").data(findings).join("li").text(s=>s);
  table("summary-table",["Model","Windows","Test loss","Δ vs "+recipes[0].toLowerCase(),"Top-1","Top-5","Validation","Order","Both right"],rows);
  const {svg,width}=plot("loss-seeds",points.length*50+40,"Equal-source test loss in nats for every matched pair");
  const [lo,hi]=d3.extent(points.flatMap(r=>r.d)),pad=(hi-lo)*.02;
  const x=d3.scaleLinear([lo-pad,hi+pad],[27,width-27]).nice();
  gridAxis(svg,x,30,points.length*50,width);
  points.forEach(({key,d},i)=>{
    const y=49+i*50;
    label(svg,1,y,key).attr("class","halo");
    label(svg,width-1,y,width<340?shift(d[1]-d[0]):loss(d[0])+" → "+loss(d[1])+"  ("+shift(d[1]-d[0])+")","end").attr("class","halo");
    svg.append("path").attr("stroke","#889cb3").attr("stroke-width",2.5)
      .attr("d","M"+x(d[0])+","+(y+15)+"L"+x(d[1])+","+(y+22));
    d.forEach((v,j)=>pin(svg,x(v),y+15+j*7,j));
  });
}
function planView(s){
  const windows=plans.map(p=>isWhole()?Object.fromEntries(meta.streams.map(k=>[k,profiles.plans[p+"-"+s].streams[k].with_record])):totals(s,p));
  const max=Math.max(4,d3.max(windows.flatMap(w=>Object.values(w))));
  el("exposure").parentElement.querySelector("h3").textContent=isWhole()?"Windows with a complete record":"Windows per stream";
  const bars=d3.select("#exposure");
  bars.selectAll("*").remove();
  for(const k of meta.streams){
    const row=bars.append("div");
    row.append("b").text(titles[k]);
    const group=row.append("div");
    windows.forEach((t,i)=>{
      const bar=group.append("span").style("color",pairedTones[i]).attr("aria-label",recipes[i]+" · "+t[k]);
      bar.append("i").style("--tone",pairedTones[i]).style("--width",(t[k]/max*76)+"%");
      bar.append("strong").style("color","inherit").text(t[k]);
    });
  }
}
function breakdown(runs){
  const valid=value("metric")==="validation";
  const data=meta.streams.filter(k=>valid||meta.test_sources.includes(k)).map(k=>{
    const a=runs.map(r=>valid?r.train.by_source[k]:r.test.datasets[k].loss);
    return {k,delta:a[1]-a[0]};
  }).sort((a,b)=>a.delta-b.delta);
  const limit=d3.max(data,d=>Math.abs(d.delta))||.001;
  const h=data.length*45+37;
  const {svg,width}=plot("shifts",h,"Change in loss by source, "+recipes[1]+" minus "+recipes[0]);
  const x=d3.scaleLinear([-limit,limit],[27,width-27]).nice();
  gridAxis(svg,x,26,h-30,width);
  svg.append("path").attr("d","M"+x(0)+",26V"+(h-3)).attr("stroke","#b2bdd1");
  data.forEach(({k,delta},i)=>{
    const y=46+i*45,c=delta<=0?"#65dfcb":"#ffb276";
    label(svg,1,y,titles[k]).attr("class","halo");
    label(svg,width-1,y,shift(delta),"end",c).attr("class","halo");
    svg.append("rect").attr("x",Math.min(x(0),x(delta))).attr("y",y+8)
      .attr("width",Math.abs(x(0)-x(delta))).attr("height",10).attr("rx",3).attr("fill",c).attr("class","pulse");
  });
  table("source-table",["Stream","Available","Scored targets",...[" val"," test"," top-1"].flatMap(desc=>recipes.map(label=>label+desc))],
    meta.streams.map(k=>[titles[k],count(meta.stream_tokens[k]),meta.test_counts[k]?count(32*meta.test_counts[k]):"—",
      ...runs.map(r=>precise(r.train.by_source[k])),
      ...runs.map(r=>r.test.datasets[k]?precise(r.test.datasets[k].loss):"—"),
      ...runs.map(r=>r.test.datasets[k]?pct(r.test.datasets[k].top1):"—")]));
}
function curve(id,runs){
  const valid=id==="validation";
  const series=runs.map(r=>valid?r.train.validation.map(v=>[v.step,v.val_loss]):r.train.step_losses.map((y,i)=>[i+1,y]));
  const h=245;
  const {svg,width}=plot(id,h,(valid?"Validation":"Training")+" loss per step. Lower is better.");
  const x=d3.scaleLinear([0,meta.settings.steps],[45,width-14]);
  const y=d3.scaleLinear(d3.extent(series.flat(),d=>d[1]),[209,15]).nice();
  svg.append("g").attr("transform","translate(45,0)").call(d3.axisLeft(y).ticks(5).tickSize(59-width));
  svg.append("g").attr("transform","translate(0,209)").call(d3.axisBottom(x).tickValues([0,14,28,42,56]));
  const line=d3.line().x(d=>x(d[0])).y(d=>y(d[1]));
  series.forEach((points,i)=>{
    svg.append("path").attr("d",line(points)).attr("stroke",pairedTones[i]).attr("fill","none").attr("stroke-width",2.2).attr("class","pulse");
    points.forEach(d=>{
      if(valid)pin(svg,x(d[0]),y(d[1]),i);
      svg.append("circle").attr("r",5).attr("cx",x(d[0])).attr("cy",y(d[1])).attr("fill","transparent")
        .append("title").text(recipes[i]+" · step "+d[0]+" · "+precise(d[1]));
    });
  });
}
const filters=["comparison","family","seed","backend","metric"];
function selectionURL(){
  const link=new URL(location.href);
  link.search="";
  for(const key of filters)link.searchParams.set(key,value(key));
  link.hash="ordering";
  return link;
}
function decisionChanges(m,s,e){
  const [a,b]=plans.map(p=>exportRows.get([m,s,p,e].join("-")));
  const before=+a.ordering_correct,after=+b.ordering_correct;
  const lost=+b.ordering_lost_vs_previous,gained=+b.ordering_gained_vs_previous;
  const retained=before-lost,missed=+a.ordering_questions-before-gained;
  const changes=study.changes[[m,s,e].join("-")];
  if(![retained,missed,lost,gained].every(x=>Number.isInteger(x)&&x>=0)||
      retained+gained!==after||changes.changed_decisions!==lost+gained)throw Error("Mismatched ordering counts");
  el("choice-title").textContent=runName(m,s,e)+" · "+recipes[0]+" → "+recipes[1];
  el("choice-note").textContent=retained+" answers stayed correct. "+lost+" became wrong and "+gained+
    " became correct. "+(lost===gained&&lost?"The two changes cancel in the total.":missed+" stayed wrong.");
  el("choice-link").href=selectionURL().href;
  const box=(n,text,kind)=>{
    const cell=document.createElement("div"),num=document.createElement("strong");
    cell.className=n?kind:"zero";
    cell.style.setProperty("--alpha",0.07+Math.min(n/128,1)*0.19);
    num.textContent=n;
    cell.append(num,document.createTextNode(text));
    return cell;
  };
  table("choice-counts",["Before ↓","Now right","Now wrong"],[
    ["Right",box(retained,"Kept","good"),box(lost,"Lost","bad")],
    ["Wrong",box(gained,"Gained","good"),box(missed,"Missed","bad")]
  ]);
}
function phaseBreakdown(m,s){
  const phases=[
    ["train","Train","#bca1ff"],["test","Test","#65dfcb"],
    ["ordering","Ordering","#ffb276"],["inference","Generate","#80bcff"]
  ];
  const group=el("wall-stages");
  group.replaceChildren();
  d3.select("#wall-key").selectAll("span").data(phases).join("span")
    .style("color",p=>p[2]).text(p=>"■ "+p[1]);
  function add(title,runs){
    const total=d3.sum(runs,r=>r.worker_s);
    const data=phases.map(([k,caption,color])=>{
      const seconds=d3.sum(runs,r=>r.phases[k].wall_s);
      return {caption,color,seconds,fraction:seconds/total};
    });
    const row=d3.select(group).append("div").attr("class","cost-row");
    const head=row.append("div").attr("class","cost-head");
    head.append("b").text(title);
    head.append("strong").text(fmtTime(total));
    row.append("div").attr("class","cost-band").attr("aria-hidden","true")
      .selectAll("span").data(data).join("span").style("width",v=>100*v.fraction+"%")
      .style("background",v=>v.color).attr("title",v=>v.caption+" · "+fmtTime(v.seconds)+" · "+pct(v.fraction*100));
    const labels=row.append("div").attr("class","cost-values").selectAll("span").data(data).join("span");
    labels.append("b").style("color",v=>v.color).text(v=>v.caption);
    labels.append("span").text(v=>fmtTime(v.seconds));
    return data;
  }
  const summary=add("All 36 runs",Object.values(study.runs));
  const longest=d3.greatest(summary,r=>r.seconds);
  const total=baseline.total_s+extension.total_s;
  const factor=total/(total-longest.seconds/2);
  el("wall-note").textContent=({Train:"Training",Test:"Testing",Ordering:"Ordering questions",Generate:"Generation"})[longest.caption]+" accounted for "+pct(100*longest.fraction)+
    " of the summed worker time. Halving that stage alone would save "+fmtTime(longest.seconds/2)+
    " and make the full workload "+f(factor)+"× faster if everything else stayed fixed. This is an estimate.";
  for(const [i,p] of plans.entries()){
    for(const lang of engines)add(recipes[i]+" · "+nameOf(lang),[readRun(m,s,lang,p)]);
  }
}
function inspect(){
  const m=value("family"),s=value("seed"),e=value("backend");
  const runs=pair(m,s,e),[base,changed]=runs;
  el("selection").textContent=runName(m,s,e)+" · Test loss moved from "+precise(base.test.macro.loss)+" to "+precise(changed.test.macro.loss)+
    ". Top-1 accuracy moved from "+pct(base.test.macro.top1)+" to "+pct(changed.test.macro.top1)+".";
  planView(s);
  breakdown(runs);
  for(const k of ["training","validation"])curve(k,runs);
  const probes=[],clocks=[],logs=[];
  for(const engine of engines){
    pair(m,s,engine).forEach((r,i)=>{
      const label=nameOf(engine)+" · "+recipes[i],o=r.ordering,inf=r.inference,test=r.test;
      const key=[m,s,plans[i],engine].join("-");
      probes.push([label,exportRows.get(key).predicted_yes+" / "+o.n,o.correct+" / "+o.n,pct(o.accuracy),o.both+" / 128",
        precise(r.train.train_loss),precise(test.macro.loss),f(test.macro.perplexity),precise(test.pooled.loss)]);
      for(const [k,title,dist,tps] of [
        ["train","Training",r.train.timed,r.train.tokens_per_s],["test","Test",test.pooled.latency,test.tokens_per_s],
        ["ordering","Ordering",null,null],["inference","Generation",inf.latency,inf.tokens_per_s]
      ]){
        const phase=r.phases[k];
        clocks.push([label,title,fmtTime(phase.wall_s),f(phase.peak_rss_mib),tps?rate(tps):"—",
          ...["p50","p95","p99"].map(p=>dist?f(dist[p]):"—")]);
      }
      clocks.push([label,"Total",fmtTime(r.worker_s),"—","—","—","—","—"]);
      logs.push([label,...["metrics","test","ordering","inference"].map(file=>nativeLink((plans[i]==="whole"?"studies/whole-001/":studyPath)+key+"/"+file+".jsonl",file+".jsonl"))]);
    });
  }
  const yes=plans.map(plan=>Number(exportRows.get([m,s,plan,e].join("-")).predicted_yes));
  el("answer-bias").textContent=recipes.map((policy,i)=>policy+" · "+yes[i]+" yes and "+(256-yes[i])+" no").join(". ")+
    ". "+(yes.every(n=>n===0||n===256)?"Each run chose one answer for every question, even after the comparison reversed.":"Check both directions before interpreting individual accuracy.");
  decisionChanges(m,s,e);
  phaseBreakdown(m,s);
  table("decision-table",["Run","Chose yes","Correct","Accuracy","Both right","Mean train","Test loss","Perplexity","Pooled loss"],probes);
  table("phase-table",["Run","Phase","Wall","Peak MiB","Tokens/s","p50 ms","p95 ms","p99 ms"],clocks);
  table("log-table",["Run","Training","Language","Ordering","Generation"],logs);
  const parity=plans.map(p=>study.parity[[m,s,p].join("-")]);
  el("parity").textContent="Python vs Rust across these two plans · "+
    count(512-d3.sum(parity,r=>r.changed_decisions))+"/512 identical decisions and "+
    count(200-d3.sum(parity,r=>r.changed_completions))+"/200 identical sampled continuations. Maximum absolute parameter difference "+
    d3.format(".2e")(d3.max(parity,r=>r.weights.max_abs))+". Largest loss difference across training steps "+
    d3.format(".2e")(d3.max(parity,r=>r.max_train_gap))+".";
  const cfg=meta.models[m].config;
  el("profile").textContent=modelName(m)+" Mini · seed "+s+" · "+count(parity[0].weights.parameters)+
    " parameters. Training used Apple GPU (MPS) and FP32. Tests and generation used one CPU thread. The host was shared, so individual timings can vary sharply."+(isWhole()?" We reused the earlier balanced controls. The whole-record runs were measured later, so their wall times do not isolate the effect of sampling.":"");
  el("settings").textContent=cfg.layers+" layers · width "+cfg.width+" · "+cfg.heads+" heads · "+
    (cfg.rotary?"rotary positions, pre-norm and scaled residual initialization":"learned positions and post-norm")+
    " · "+count(cfg.vocab_size)+"-token vocabulary. Adam with peak learning rate "+cfg.peak_lr+", "+
    cfg.warmup+" warmup steps and cosine decay, dropout "+cfg.dropout+" and gradient clipping at "+meta.grad_clip+
    ". Each of the 56 updates uses one 256-token window. Generation uses temperature "+meta.temperature+
    ", top-k "+meta.top_k+" and seed "+meta.settings.sampling_seed+".";
}
function packing(){
  const names=["Separate","One pass"],results=[prep.summary.separate,prep.summary.combined];
  const {svg,width}=plot("packing-chart",224,"Wall and process CPU seconds per six plans, median and trial ranges");
  const x=d3.scaleLinear([0,d3.max(results,r=>r.ms.max/1000)],[16,width-20]).nice();
  gridAxis(svg,x,29,187,width);
  ["ms","cpu_ms"].forEach((k,i)=>{
    const y=i*90+46;
    label(svg,1,y,i?"Process CPU seconds":"Wall seconds").attr("class","strong halo");
    results.forEach((r,j)=>{
      const t=r[k],z=y+j*28+18;
      svg.append("path").attr("stroke",pairedTones[j]).attr("stroke-width",3)
        .attr("d","M"+x(t.min/1000)+","+z+"H"+x(t.max/1000));
      pin(svg,x(t.median/1000),z,j);
      const end=x(t.max/1000);
      const left=end>width-58;
      label(svg,left?Math.max(46,x(t.min/1000)-11):end+11,z+4,f(t.median/1000),left?"end":"start",pairedTones[j]).attr("class","halo");
    });
  });
  const ratios=prep.ratios;
  cards("packing-cards",[[f(ratios.cpu_ms)+"×","CPU speedup · median"],[f(ratios.ms)+"×","Wall speedup · median"],
    [pct(100*(1-1/ratios.train_bytes)),"Fewer training bytes read"],[count(prep.observations.length*6)+" / "+count(prep.observations.length*6),"File hashes matched"]]);
  table("packing-table",["Preparation","Reads","File bytes","Median wall","Median CPU","Wall range","Median peak MiB"],
    results.map((d,i)=>[names[i],count(d.train_reads),bytes(d.train_bytes),f(d.ms.median/1000)+"s",f(d.cpu_ms.median/1000)+"s",
      f(d.ms.min/1000)+"–"+f(d.ms.max/1000)+"s",f(d.peak_rss_mib.median)]));
}
function redraw(){
  plans=isWhole()?["balanced","whole"]:ordinary;
  recipes=plans.map(p=>names[p]);
  study.changes=isWhole()?extension.changes:baseline.changes;
  el("method-note").textContent=isWhole()?
    "Keep the same four windows per stream and shift only clipped draws in the seven task streams. All 84 task windows now contain a complete record. This favors shorter examples.":
    "Draw uniformly from all legal positions, then try four random windows from each of 14 streams. Keep the same number of steps, starting weights and validation examples.";
  el("lesson").href=(el("study-data")?"https://dmoliveira.github.io/transformer-forge-llms-from-scratch/":"")+"data.html?lesson="+(isWhole()?"whole":"balanced")+"-56#combined";
  el("direction").textContent=recipes[1]+" minus "+recipes[0].toLowerCase()+". Changes left of zero favor "+recipes[1].toLowerCase()+" sampling.";
  for(const key of ["loss-key","train-key","valid-key"])pinsLegend(key,recipes);
  d3.select("#window-key").selectAll("span").data(recipes).join("span")
    .style("color",(_,i)=>pairedTones[i]).text(s=>"■ "+s);
  summary();inspect();packing();
}
async function init(){
  let csv;
  [baseline,prep,extension,profiles,csv]=await Promise.all([studyPath+"report.json","studies/packing-001/report.json",
    "studies/whole-001/report.json","studies/coverage-001/report.json","studies/sampling.csv"].map(record));
  exportRows=new Map(d3.csvParse(csv,d=>d).map(r=>[[r.model,r.seed,r.policy,r.runtime].join("-"),r]));
  if(exportRows.size!==36)throw Error("Missing CSV observations");
  meta=baseline.metadata;
  seeds=meta.settings.seeds;
  if(Object.keys(baseline.runs).length!==24||Object.keys(meta.plans).length!==6||meta.streams.length!==14||
     prep.observations.length!==8||Object.entries(meta.plans).some(([k,p])=>p.sha256!==prep.metadata.reference_plans[k]||
       prep.observations.some(r=>p.sha256!==r.hashes[k])))throw Error("Training plan mismatch");
  if(Object.keys(extension.runs).length!==12||Object.keys(extension.metadata.plans).length!==3||
     Object.entries({...meta.plans,...extension.metadata.plans}).some(([k,p])=>p.sha256!==profiles.plans[k].sha256)||
     Object.keys(meta.inputs).some(k=>meta.inputs[k]!==extension.metadata.inputs[k]))throw Error("Shifted plan mismatch");
  study={runs:{...baseline.runs,...extension.runs},parity:{...baseline.parity,...extension.parity}};
  for(const [key,r] of Object.entries(study.runs)){
    const row=exportRows.get(key);
    if(!row||Math.abs(+row.test_loss-r.test.macro.loss)>1e-7||+row.both_correct!==r.ordering.both||
       +row.ordering_correct!==r.ordering.correct)throw Error("CSV and JSON differ for "+key);
  }
  coverage();
  cards("totals",[[count(meta.settings.steps*256),"Training targets per run"],[count(meta.settings.steps*36),"Updates in 36 runs"],
    ["3 × 3 × 2 × 2","Seeds × policies × models × runtimes"],[time(baseline.total_s+extension.total_s),"Total worker wall time"]]);
  pinsLegend("packing-key",["Separate","One pass"]);
  const params=new URLSearchParams(location.search);
  for(const id of filters){
    if([...el(id).options].some(o=>o.value===params.get(id))) el(id).value=params.get(id);
  }
  connectReview(redraw);
  const active=location.hash&&el(location.hash.slice(1));
  if(active&&active.closest("#ready"))active.scrollIntoView({behavior:"instant"});
}
init().catch(studyError);
