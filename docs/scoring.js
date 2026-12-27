"use strict";

const testReports=new Map(), testScores=new Map();
let checkpoints;
const studies=el("main").dataset.studies.split(/\s+/);
const families=["gpt1","gpt2"], scoringColors=["#63e1ce","#ffb277"];
const method={single:"CPU × 1",batch:"CPU × 8",metal:"GPU × 8"};
const clocks={
  ms:["Warmed scoring time","Start when the worker sends each input batch to the device. Stop after loss and ranked predictions return to CPU. Exclude warmup, model loading and writing results."],
  wall_s:["Entire worker time","Start a fresh process, load the model, warm up, score every window, write results and exit. This measures the job a user waits for."],
  cpu_ms:["Process CPU time","Count CPU time spent by the worker during timed batches. The GPU runs part of the work separately. A lower CPU cost alone does not establish lower energy use."],
  peak_rss_mib:["Peak resident memory","Compare the largest observed process footprint over the whole job. Values below 1× mean more memory was observed at the new setting. GPU allocations can be missing."]
};
const mult=x=>f(x)+"×";
const rawLoss=d3.format(".7f");
const N=r=>d3.sum(Object.values(r.metadata.selected),d=>d.length);
const studyPath=(id,name)=>"studies/"+id+"/"+name;
const filters=["change","clock","study","family","backend","contrast","repeat","measure","trace-policy","trace-trial","trace-clock"];
const pairOf=policy=>policy==="metal"?"batch":"single";
const studyKey=(m,p,e)=>[m,p,e].join("-");
const sourceRows=r=>Object.keys(r.metadata.selected);
let lastView="", lastCell="", viewIndex=0;

function heroClock(r){
  const {width,svg}=plot("clock-preview",196,"Batched CPU time divided by GPU time for GPT-2 on 96 test windows");
  const x=d3.scaleLinear([0,3.6],[53,width-50]);
  for(const [b,key] of ["ms","wall_s"].entries()){
    const top=b*98;
    label(svg,0,top+14,["Warmed scoring","Entire worker"][b]).attr("class","strong");
    svg.append("line").attr("x1",x(1)).attr("x2",x(1)).attr("y1",top+21).attr("y2",top+88)
      .attr("stroke","#d2e4f7").attr("stroke-dasharray","2,3");
    for(const [i,e] of engines.entries()){
      const n=r.changes["gpt2-metal-"+e].previous.ratios[key].median;
      const y=top+40+i*30;
      label(svg,0,y+4,nameOf(e),"start",scoringColors[i]);
      svg.append("rect").attr("x",x(0)).attr("y",y-6).attr("width",x(n)-x(0)).attr("height",12)
        .attr("rx",3).attr("fill",scoringColors[i]).attr("class","pulse");
      label(svg,x(n)+5,y+4,mult(n));
    }
  }
}

function pairs(){
  const clock=value("clock"), policy=value("change"), prev=pairOf(policy);
  const rows=[];
  for(const report of testReports.values()){
    for(const model of families){
      for(const engine of engines){
        const ratios=report.changes[studyKey(model,policy,engine)].previous.ratios[clock];
        const dots=d3.range(1,5).map(i=>{
          const worker=p=>report.runs[[model,i,p,engine].join("-")][clock];
          return worker(prev)/worker(policy);
        });
        const languages=p=>report.changes[studyKey(model,p,"rust")].python.ratios[clock].median;
        rows.push({name:modelName(model), n:N(report), engine,ratios,dots,
                   before:languages(prev),after:languages(policy)});
      }
    }
  }
  const change=method[prev]+" → "+method[policy];
  el("ratios-title").textContent=clocks[clock][0]+" · "+change;
  el("explanation").textContent=clocks[clock][1];
  const short=el("ratios").clientWidth<610, space=short?68:50, top=38;
  const {width,svg}=plot("ratios",top+rows.length*space+4,change+" · "+clocks[clock][0]+", four repeats and the median ratio per row");
  const left=short?16:216,right=width-(short?16:74);
  const xs=rows.flatMap(row=>row.dots);
  const lo=Math.floor(Math.log2(Math.min(.95,...xs))),hi=Math.ceil(Math.log2(Math.max(1.05,...xs)));
  const x=d3.scaleLog().base(2).domain([2**(lo-.12),2**(hi+.12)]).range([left,right]);
  const ticks=d3.range(lo,hi+1).map(t=>2**t);
  const compact=number=>d3.format(".2~g")(number)+"×";
  const visible=[1];
  for(const t of ticks.slice().sort((a,b)=>Math.abs(Math.log2(a))-Math.abs(Math.log2(b)))){
    if(visible.every(mark=>Math.abs(x(mark)-x(t))>44) && x(t)>20 && x(t)<width-20)visible.push(t);
  }
  for(const t of ticks){
    if(visible.includes(t))label(svg,x(t),17,compact(t),"middle",t===1?"#fff":"#a3bed3");
    svg.append("line").attr("x1",x(t)).attr("x2",x(t)).attr("y1",25)
      .attr("y2",top+rows.length*space).attr("stroke",t===1?"#b4cde1":"#2a3b4e")
      .attr("stroke-dasharray",t===1?"4,3":"1,4");
  }
  for(const [i,row] of rows.entries()){
    const y=top+(i+.5)*space+(short?9:-5);
    const tone=scoringColors[engines.indexOf(row.engine)], center=row.ratios.median;
    const name=row.name+" · "+count(row.n)+(short?"":" rows")+" · "+nameOf(row.engine);
    const yText=short?y-28:y+4;
    label(svg,1,yText,name,"start",tone).attr("class","strong halo");
    label(svg,width-2,yText,mult(center),"end",tone).attr("class","strong halo");
    if(i && i%2===0)svg.append("line").attr("x1",0).attr("x2",width)
      .attr("y1",top+i*space-7).attr("y2",top+i*space-7).attr("stroke","#2b4259");
    svg.append("line").attr("x1",x(row.ratios.min)).attr("x2",x(row.ratios.max))
      .attr("y1",y).attr("y2",y).attr("stroke",tone).attr("opacity",.4).attr("stroke-width",2);
    row.dots.forEach((d,j)=>{
      svg.append("circle").attr("r",4).attr("class","trial-dot pulse").attr("cx",x(d)).attr("cy",y+[-10,-5,5,10][j])
        .attr("fill",tone).attr("opacity",.83).append("title").text(name+" · Trial "+(j+1)+" · "+mult(d));
    });
    svg.append("path").attr("class","median").attr("transform","translate("+x(center)+","+y+")")
      .attr("d","M0 -7 L6 0 L0 7 L-6 0 Z").attr("stroke",tone).attr("stroke-width",2).attr("fill","#101b27");
  }
  table("pair-table",["Model","Windows","Runtime","Median","Range","Trial 1","Trial 2","Trial 3","Trial 4",
     "Python / Rust · "+method[prev],"Python / Rust · "+method[policy]],
    rows.map(d=>[d.name,count(d.n),nameOf(d.engine),mult(d.ratios.median),mult(d.ratios.min)+" – "+mult(d.ratios.max),
                 ...d.dots.map(mult),mult(d.before),mult(d.after)]));
  const favors=rows.filter(d=>d.ratios.median>1).length;
  const crosses=rows.filter(d=>d.ratios.min<1&&d.ratios.max>1).length;
  const measure=clock==="peak_rss_mib"?"used less resident memory":clock==="cpu_ms"?"used less process CPU time":"took less time";
  el("clock-story").textContent="At the median, "+method[policy]+" "+measure+" in "+favors+" of "+rows.length+
    " comparisons. In "+crosses+" of "+rows.length+", individual trials fell on both sides of 1×. The machine was shared, so the ranges matter.";
}

function stageCosts(r,m){
  const trial=value("repeat");
  const parts=Object.keys(method).flatMap(p=>engines.map(e=>{
    const jobs=Object.values(r.runs).filter(v=>v.runtime===e && v.policy===p && v.model===m &&
      (trial==="all" || String(v.trial)===trial));
    const total=d3.sum(jobs,v=>v.wall_s);
    const warm=d3.sum(jobs,v=>v.warmup_ms)/1000;
    const active=d3.sum(jobs,v=>v.ms)/1000;
    return {name:method[p]+" · "+nameOf(e),total,warm,active,other:total-warm-active};
  }));
  const max=d3.max(parts,d=>d.total);
  const labels=["Warmup","Scoring","Other"];
  const rows=d3.select("#stage-bars").selectAll(".work-row").data(parts).join(enter=>{
    const box=enter.append("div").attr("class","work-row");
    const heading=box.append("div").attr("class","work-heading");
    heading.append("strong");heading.append("span");
    const band=box.append("div").attr("class","work-band").attr("aria-hidden","true");
    const note=box.append("div").attr("class","work-values");
    labels.forEach(()=>{band.append("span");note.append("span")});
    return box;
  });
  rows.select("strong").text(d=>d.name);
  rows.select(".work-heading span").text(d=>f(d.total)+" s");
  const values=d=>[d.warm,d.active,d.other];
  rows.selectAll(".work-band span").data(values).style("width",n=>n/max*100+"%");
  rows.selectAll(".work-values span").data(values).text((n,i)=>labels[i]+" "+f(n)+"\u00a0s");
  const share=d3.sum(parts,d=>d.active)/d3.sum(parts,d=>d.total);
  el("stage-note").textContent=modelName(m)+" · "+count(N(r))+" windows · "+
    (trial==="all"?"24 workers":"trial "+trial+", 6 workers")+". Scoring after warmup accounted for "+
    pct(100*share)+" of "+fmtTime(d3.sum(parts,d=>d.total))+" of worker time. The rest went to warmup and other work.";
}

const panels={
  latency:{
    help:"Milliseconds per timed batch across four trials. p50 is the middle batch. At p95 and p99, only the slowest 5% and 1% of batches can take longer.",
    rows:["p50","p95","p99"].map(k=>[k+" ms",g=>g.latency[k]])
  },
  resources:{
    help:"Median over four trials. Targets per second measure warmed scoring throughput. Process CPU time excludes GPU work. We sampled peak resident memory every 10 ms, so brief peaks and some GPU allocations can be missing.",
    rows:[["Targets/s",g=>g.targets_per_s.median],["CPU µs/target",g=>g.cpu_us_per_target.median],["Peak MiB",g=>g.peak_rss_mib.median]]
  },
  duration:{
    help:"Seconds per worker. Each row takes its own median over four trials. The total includes setup, loading, warmup, scoring, writing the results and shutdown.",
    rows:[["Warmup",g=>g.warmup_ms.median/1000],["Scoring",g=>g.ms.median/1000],["Total",g=>g.wall_s.median]]
  }
};

function compactCosts(r,m){
  const key=value("measure"), panel=panels[key], keys=Object.keys(method);
  const samples=keys.map(p=>engines.map(e=>r.summary[studyKey(m,p,e)]));
  const data=panel.rows.map(([label,read])=>{
    const points=samples.map(pair=>pair.map(read));
    return {label,points,maximum:d3.max(points.flat())};
  });
  el("latency-model").textContent=modelName(m)+" · "+count(N(r))+" windows ↑";
  el("measure-help").textContent=panel.help;
  const root=d3.select("#quick-tables").selectAll(".quick-table").data(keys).join("div")
    .attr("class","quick-table").attr("id",p=>"quick-"+p);
  const format=key==="duration"?d3.format(".3f"):d3.format(",.2f");
  root.each(function(p,i){
    const id="quick-"+p;
    table(id,[method[p],...engines.map(nameOf)],data.map(d=>[d.label,...d.points[i].map(format)]));
    const t=d3.select(this).select("table").attr("aria-label",method[p]+" · "+modelName(m));
    t.selectAll("tbody tr").each(function(_,row){
      const d=data[row];
      d3.select(this).selectAll("td").data(d.points[i])
        .style("--extent",v=>(d.maximum?v/d.maximum*100:0)+"%");
    });
  });
}

function network(r,m){
  const meta=r.metadata, info=meta.models[m], cfg=info.config;
  const weight=checkpoints.find(d=>d.name===info.checkpoint);
  if(!weight||weight.sha256!==info.sha256||weight.config_sha256!==info.config_sha256)
    throw Error("The registered checkpoint differs from the frozen test file");
  el("architecture-title").textContent=modelName(m)+" · "+count(weight.parameters)+" parameters · inspect or download";
  el("architecture-description").textContent=cfg.layers+" decoder blocks · width "+cfg.width+" · "+cfg.heads+
    " attention heads · "+cfg.context+" positions · "+(cfg.rotary?"rotary positions":"learned positions")+
    ". "+weight.description+". Both runtimes score the same Python-trained weights.";
  const remote=weight.hub.split("/resolve/")[0];
  el("model-card").href=remote;
  el("model-play").href=(el("study-data")?"https://dmoliveira.github.io/transformer-forge-llms-from-scratch/":"")+
    "playground.html?model="+encodeURIComponent(weight.name);
  el("checkpoint-file").href=weight.hub+weight.name+".safetensors?download=true";
  el("checkpoint-file").textContent="Weights · "+f(weight.size/1e6)+" MB ↓";
  el("checkpoint-config").href=weight.hub+weight.config+"?download=true";
  el("network").src="assets/"+(m==="gpt1"?"decoder":"gpt2")+".svg";
  el("network").alt=modelName(m)+" Mini decoder diagram with a tied output projection";
  el("config-json").textContent=JSON.stringify({...info,parameters:weight.parameters,file_bytes:weight.size,
    settings:meta.settings,dtype:meta.dtype,runtime:{system:meta.system,machine:meta.machine,python:meta.python,
      torch:meta.torch,numpy:meta.numpy,rust:meta.rust,rust_binary:meta.rust_binary},
    input_sha256:meta.selected_sha256,rss_interval_ms:meta.rss_interval_ms,sources:meta.sources},null,2);
}

function timing(r,m){
  network(r,m);
  const n=N(r), groups=Object.keys(method).flatMap(p=>engines.map(e=>[p,e]));
  el("scope").textContent=modelName(m)+" · "+count(n)+" distinct windows · "+count(n*32)+" predictions per worker · "+
    count(sourceRows(r).length)+" sources. "+(n===96?"Eight randomly selected windows per source.":"Every retained window, including the short sample. The last partial batch has five windows.")+
    " Both runtimes read the same frozen weights.";
  table("times-table",["Setting","Runtime","Targets/s","Scoring (s)","Worker (s)","CPU µs/target","Peak RSS (MiB)",
    "Warmup (ms)","Batches","p50 ms","p95 ms","p99 ms","Mean loss","Top 1","Top 5"],
    groups.map(([p,e])=>{
      const g=r.summary[studyKey(m,p,e)], quality=r.profiles[g.profile];
      return [method[p],nameOf(e),count(g.targets_per_s.median),f(g.ms.median/1000),f(g.wall_s.median),f(g.cpu_us_per_target.median),
        f(g.peak_rss_mib.median),f(g.warmup_ms.median),count(g.latency.n),...["p50","p95","p99"].map(k=>f(g.latency[k])),
        rawLoss(quality.loss),pct(100*quality.top1/quality.targets),pct(100*quality.top5/quality.targets)];
    }));
  table("worker-table",["Trial","Setting","Runtime","Targets/s","Worker (s)","Scoring (s)","CPU (s)","Warmup (ms)","Peak RSS (MiB)",
    "Samples","Timed batches","p50 ms","p95 ms","p99 ms"],Object.values(r.runs).filter(w=>w.model===m).map(w=>[
       w.trial,method[w.policy],nameOf(w.runtime),count(w.targets_per_s),f(w.wall_s),f(w.ms/1000),f(w.cpu_ms/1000),
       f(w.warmup_ms),f(w.peak_rss_mib),count(w.rss_samples),count(w.batches),...["p50","p95","p99"].map(k=>f(w.ms_percentiles[k]))]));
}

function mapOfGaps(left,right,limit){
  const grouped=d3.group(left.map((a,i)=>({a,b:right[i]})),r=>r.a.source);
  const map=el("loss-map"), detail=el("cell-detail");
  const shade=d3.scaleLinear([0,limit,limit*2],["#1e3447","#42d8c8","#fdac65"]).clamp(true);
  map.replaceChildren(document.createElement("span"));
  const cells=[];
  for(let i=0;i<32;i+=4){
    const h=document.createElement("span");
    h.textContent=(i+1)+"–"+(i+4);
    map.append(h);
  }
  for(const [source,rows] of grouped){
    const heading=document.createElement("b");
    heading.textContent=titles[source].replace("OpenMathInstruct","OpenMath\u200bInstruct");
    map.append(heading);
    for(let i=0;i<32;i+=4){
      let maximum=-1, row, token, before, after, over=0;
      for(const {a,b} of rows){
        if(a.source!==b.source||a.position!==b.position)throw Error("Different test rows");
        for(let j=i;j<i+4;j++){
          const gap=Math.abs(a.losses[j]-b.losses[j]);
          if(gap>limit)over++;
          if(gap>maximum){maximum=gap;row=a.position;token=j+1;before=a.losses[j];after=b.losses[j]}
        }
      }
      const text=titles[source]+" · positions "+(i+1)+"–"+(i+4);
      const note="Largest gap "+rawLoss(maximum)+" nats at original row "+row+" (zero-based), position "+token+
        ". Loss "+rawLoss(before)+" → "+rawLoss(after)+". "+count(over)+" of "+count(rows.length*4)+" tokens crossed the marker.";
      const b=document.createElement("button");
      b.type="button"; b.style.setProperty("--shade",shade(maximum));
      b.classList.toggle("large",over>0);
      b.setAttribute("aria-label",text+". "+note);
      b.setAttribute("aria-pressed","false");
      const key=source+"-"+i;
      b.dataset.cell=key;
      const choose=()=>{
        lastCell=key;
        map.querySelector('[aria-pressed="true"]')?.setAttribute("aria-pressed","false");
        b.setAttribute("aria-pressed","true");
        const title=document.createElement("strong");
        title.textContent=text;
        const link=nativeLink("holdouts.html?"+new URLSearchParams({family:value("family"),source,row})+"#inspect","Check this row →");
        link.id="check-position";
        detail.replaceChildren(title,note," ",link);
        updateLinks();
      };
      b.addEventListener("click",choose);
      b.addEventListener("focus",choose);
      cells.push({key,maximum,choose});
      map.append(b);
    }
  }
  (cells.find(c=>c.key===lastCell)||d3.greatest(cells,c=>c.maximum)).choose();
  return grouped;
}

async function precision(r,id,m){
  const contrast=value("contrast"), same=contrast.startsWith("parity"), engine=value("backend");
  el("backend").disabled=same;
  const policy=contrast==="parity"?"metal":contrast.replace("parity-","");
  const fresh=studyKey(m,policy,same?"rust":engine);
  const diff=r.changes[fresh][same?"python":"previous"];
  const index=k=>r.summary[k].profile;
  const previous=r.profiles[index(diff.baseline)], current=r.profiles[index(fresh)];
  const who=same?"Python → Rust · "+method[policy]:nameOf(engine)+" · "+method[pairOf(policy)]+" → "+method[policy];
  const context=modelName(m)+" · "+who+" · "+count(N(r))+" windows";
  el("precision-story").textContent=context+". Top-one predictions changed in "+count(diff.changed_top1_windows)+
    " windows. The ordered top five changed in "+count(diff.changed_top5_windows)+". Top-one hits went from "+
    count(previous.top1)+" to "+count(current.top1)+" and top-five hits from "+count(previous.top5)+" to "+count(current.top5)+
    ". "+count(diff.tokens_over_limit)+" of "+count(current.targets)+" individual losses moved by more than 0.0001 nats. "+
    count(diff.windows_over_limit)+" window means crossed the same marker.";
  const request=++viewIndex;
  if(!testScores.has(id)){
    el("loss-map").replaceChildren();
    el("source-results").replaceChildren();
    el("cell-detail").textContent="Loading position-level loss measurements…";
    testScores.set(id,record(studyPath(id,"scores.jsonl")).then(text=>{
      const profiles=text.trim().split(/\r?\n/).map(line=>JSON.parse(line));
      return new Map(profiles.map(x=>[x.sha256,x.windows]));
    }));
  }
  const scores=await testScores.get(id);
  if(request!==viewIndex)return;
  const groups=mapOfGaps(scores.get(index(diff.baseline)),scores.get(index(fresh)),r.metadata.settings.loss_tolerance);
  const hits=(part,field)=>count(part[field])+" ("+pct(100*part[field]/part.targets)+")";
  table("source-results",["Source","Targets","Loss before","Loss after","Top 1 before","Top 1 after",
      "Top 5 before","Top 5 after","Top 1 changed¹","Top 5 changed¹"],sourceRows(r).map(source=>{
    const a=previous.sources[source], b=current.sources[source];
    const changes=k=>count(groups.get(source).filter(x=>x.a[k]!==x.b[k]).length)+" / "+count(groups.get(source).length);
    return [titles[source],count(b.targets),rawLoss(a.loss),rawLoss(b.loss),hits(a,"top1"),hits(b,"top1"),
       hits(a,"top5"),hits(b,"top5"),changes("first_sha256"),changes("rank_sha256")];
  }));
}

function updateLinks(){
  const query=new URLSearchParams(filters.map(k=>[k,value(k)]));
  if(lastCell)query.set("cell",lastCell);
  el("setup-link").href="?"+query+"#configuration";
  el("latency-link").href="?"+query+"#latency";
  el("worker-link").href="?"+query+"#worker-stages";
  el("permalink").href="?"+query+"#trial";
  const context=value("study")==="scoring-001"?"short":"full";
  const url="speed.html?model="+value("family")+"&stage=test-"+context+"-"+value("change")+"#budget";
  const online=el("study-data")?"https://dmoliveira.github.io/transformer-forge-llms-from-scratch/":"";
  for(const id of ["estimate","estimate-selection"])el(id).href=online+url;
  const n=N(testReports.get(value("study")));
  el("estimate").textContent="Estimate worker time · "+modelName(value("family"))+" · "+count(n)+" windows →";
  el("which-model").textContent=modelName(value("family"))+" · "+count(n)+" windows ↑";
  el("precision-link").href="?"+query+"#precision";
  el("dataset-link").href=studyPath(value("study"),"datasets.csv");
}

function redraw(){
  heroClock(testReports.get(studies[0]));
  pairs();
  const id=value("study"), m=value("family"), report=testReports.get(id);
  stageCosts(report,m);
  compactCosts(report,m);
  refreshTrace();
  const view=[id,m,value("backend"),value("contrast")].join("-");
  if(lastView!==view){
    timing(report,m);
    if(lastView)lastCell="";
    lastView=view;
    precision(report,id,m).catch(studyError);
  }
  updateLinks();
}

async function scoring(){
  const [registry,...loaded]=await Promise.all([record("checkpoints.json"),...studies.map(id=>record(studyPath(id,"report.json")))]);
  checkpoints=registry.models;
  loaded.forEach((r,i)=>{
    const id=studies[i];
    testReports.set(id,r);
    const text=count(N(r))+" windows · "+(r.metadata.settings.all_windows?"full screen":"short sample");
    el("study").add(new Option(text,id));
    const panel=document.createElement("article");
    panel.className="panel";
    const h=document.createElement("h3");
    h.textContent=text;
    const links=document.createElement("div");
    links.className="jump-links";
    for(const [path,caption] of [["report.json","Report JSON"],["runs.csv","Worker CSV"],["datasets.csv","Dataset CSV"],["observations.jsonl","Batch timings"],["scores.jsonl","Token losses"]]){
      links.append(nativeLink(studyPath(id,path),caption+" ↓"));
    }
    panel.append(h,links);
    el("file-links").append(panel);
  });
  cards("totals",[
    [time(d3.sum(loaded,r=>r.total_s)),"total worker time"],
    [count(d3.sum(loaded,r=>Object.keys(r.runs).length)),"fresh workers"],
    ["4 trials","per model, runtime and setting"],
    [count(d3.sum(loaded,r=>d3.sum(Object.values(r.runs),v=>v.batches))),"timed batches, excluding warmup"],
    [count(d3.sum(loaded,r=>N(r)*32*Object.keys(r.runs).length)),"predictions including repeats"],
    [count(N(loaded.at(-1))*32),"distinct targets per full pass"]
  ]);
  const query=new URLSearchParams(location.search);
  filters.forEach(k=>{
    if([...el(k).options].some(o=>o.value===query.get(k)))el(k).value=query.get(k);
  });
  lastCell=query.get("cell")||"";
  if(location.hash==="#configuration")el("configuration").open=true;
  initTrace(query);
  connectReview(redraw);
  const target=el(location.hash.slice(1));
  if(target)requestAnimationFrame(()=>target.scrollIntoView({behavior:"instant"}));
}
scoring().catch(studyError);
