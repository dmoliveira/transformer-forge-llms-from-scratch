"use strict";
let folder=studyPage.folder;
const {methodLabels,describe,measurement,headers,values}=studyPage;
const palette=[...lineColors,"#60e4bf"];
const runKey=(m,s,b)=>m+"-"+s+"-"+b;
const label=(m,b)=>methodLabels[m]+" · "+nameOf(b);
let results,config,methods;
function seeds(){return el("seed").value==="all"?config.seeds:[+el("seed").value];}
function rows(){
  return methods.flatMap(m=>engines.flatMap(b=>seeds().map(s=>{
    const k=runKey(m,s,b);
    return {m,b,s,k,label:label(m,b),...results.runs[k]};
  })));
}
function summaries(){
  const keys=rows();
  const elapsed=d3.sum(keys,r=>results.phases["train-"+r.k].wall_s+results.phases["test-"+r.k].wall_s);
  const cards=[[time(elapsed),"Selected worker time"],[keys.length,"Training runs"],
    [count(config.steps),"Updates per run"],[count(keys.length*config.steps),"Total updates"],
    [count(keys[0].evaluation.test.n),"Questions per set"]];
  el("totals").replaceChildren();
  for(const [v,t] of cards){
    const card=d3.select("#totals").append("div");
    card.append("strong").text(v);
    card.append("small").text(t);
  }
  const summary=methods.map(m=>{
    const matching=keys.filter(k=>k.m===m);
    const rate=key=>pct(d3.mean(matching,k=>k.evaluation[key].accuracy));
    return methodLabels[m]+" · "+describe(rate);
  });
  d3.select("#highlights").selectAll("li").data(summary).join("li").text(d=>d);
  const paired=methods.flatMap(m=>seeds().map(s=>results.parity[m+"-"+s]));
  el("agreement").textContent="Across both test sets and the selected seeds, Python and Rust differed on "+
    count(d3.sum(paired,d=>d.changed))+" of "+count(d3.sum(paired,d=>d.n))+" decisions.";
}
function scores(){
  const scope=el("scope").value, metric=el("score").value;
  const value=r=>measurement(r,metric,results.metadata,scope);
  const {width,svg}=plot("scores",methods.length*89+34,"Percentage correct by method, seed and backend");
  const x=d3.scaleLinear([0,100],[14,width-62]);
  methods.forEach((m,i)=>{
    const row=svg.append("g").attr("transform","translate(0,"+(i*89+8)+")");
    row.append("text").attr("class","title").attr("x",3).attr("y",12).text(methodLabels[m]);
    engines.forEach((b,j)=>{
      const points=seeds().map(s=>value(results.runs[runKey(m,s,b)].evaluation[scope]));
      const mean=d3.mean(points), y=24+j*24;
      row.append("rect").attr("height",17).attr("width",x(mean)-x(0)).attr("rx",3)
        .attr("x",x(0)).attr("y",y).attr("fill",colors[j]);
      row.append("text").attr("x",width-1).attr("text-anchor","end").attr("y",y+13).text(pct(mean));
      row.append("g").selectAll("circle").data(points).join("circle").attr("cx",x)
        .attr("cy",y+8.5).attr("fill","#f3fcff").attr("stroke","#072132").attr("r",3.8)
        .append("title").text((v,k)=>nameOf(b)+" · seed "+seeds()[k]+" · "+pct(v));
    });
  });
  svg.append("g").attr("transform","translate(0,"+(methods.length*89+8)+")").call(d3.axisBottom(x).tickValues(width<430?[0,50,100]:[0,25,50,75,100]).tickFormat(v=>v+"%"));
  const r=rows();
  table("quality",["Run","Seed","Correct","Accuracy","Both",...headers,"Loss"],
    r.map(row=>{
      const s=row.evaluation[scope];
      return [row.label,row.s,s.correct+" / "+s.n,pct(s.accuracy),pct(s.both),
        ...values(s,results.metadata,scope),loss(s.loss)];
    }));
  table("changes",["Run","Seed","Previous","Accuracy Δ","95% interval","Train speed"],
    r.filter(row=>results.changes[row.k]).map(row=>{
      const d=results.changes[row.k], change=d[scope];
      return [row.label,row.s,methodLabels[d.base.split("-")[0]],delta(change.delta_pp),
        change.interval_pp.map(delta).join(" to "),f(d.train_factor)+"×"];
    }));
}
function curves(){
  const {width,svg}=plot("curve",250,"Validation by training step");
  const b=el("engine").value, isLoss=el("metric").value==="loss";
  const lines=methods.map(m=>seeds().map(s=>results.runs[runKey(m,s,b)].train.validation));
  const value=v=>isLoss?v.val_loss:100*v.correct/v.n;
  const x=d3.scaleLinear([0,config.steps],[38,width-14]);
  const y=d3.scaleLinear([0,isLoss?d3.max(lines.flat(2),value):100],[219,13]).nice();
  svg.append("g").attr("transform","translate(38,0)").call(d3.axisLeft(y).ticks(5).tickSize(52-width));
  svg.append("g").attr("transform","translate(0,219)").call(d3.axisBottom(x).ticks(width>500?9:4));
  const line=d3.line().x(p=>x(p.step)).y(p=>y(p.value));
  lines.forEach((group,i)=>{
    const paint=(values,weight,alpha)=>svg.append("path").datum(values).attr("d",line)
      .attr("fill","none").attr("stroke",palette[i]).attr("stroke-width",weight).attr("opacity",alpha);
    group.forEach(trace=>paint(trace.map(p=>({step:p.step,value:value(p)})),1,.36));
    const averages=group[0].map((p,j)=>({step:p.step,value:d3.mean(group,t=>value(t[j]))}));
    paint(averages,2.4,1);
    svg.append("g").selectAll("circle").data(averages).join("circle").attr("cx",p=>x(p.step))
      .attr("cy",p=>y(p.value)).attr("fill",palette[i]).attr("r",3).append("title")
      .text(p=>methodLabels[methods[i]]+" · "+p.step+" · "+(isLoss?loss(p.value):pct(p.value)));
  });
  table("learning",["Run","Seed","Train rows","Train loss","Last 25","Val loss","Val accuracy","Steps","Train examples/s"],
    rows().filter(row=>row.b===b).map(row=>{
      const t=row.train, v=t.validation.at(-1);
      return [row.label,row.s,count(results.metadata.inputs[row.m].train.rows),loss(t.train_loss),
        loss(t.last25),loss(v.val_loss),pct(100*v.correct/v.n),t.timing.n,f(t.examples_per_s)];
    }));
}
function resources(){
  const phase=el("phase").value,valid=phase==="validation";
  table("runtime",["Run","Seed","Inputs","Input tokens","Wall","p50 ms","p95 ms","p99 ms","Prompts/s","Peak MiB","Log"],
    rows().map(row=>{
      const key=(phase==="test"?"test-":"train-")+row.k;
      const p=results.phases[key], t=phase==="test"?row.evaluation.timing:valid?row.train.validation_timing:row.train.timing;
      const inputs=phase==="test"?row.evaluation.inputs:valid?t.n*results.metadata.inputs[row.m].validation.rows:t.n*config.batch;
      const link=document.createElement("a");link.href=folder+key+".jsonl";link.textContent="JSONL";link.download="";
      return [row.label,row.s,count(inputs),count(inputs*(results.metadata.input_width||8)),time(p.wall_s),loss(t.p50),loss(t.p95),loss(t.p99),
        f(1000*inputs/t.total_ms),f(p.peak_rss_mib),link];
    }));
}
function render(){ summaries(); scores(); curves(); resources(); }
function loadStudy(data,source){
  results=data;
  folder=source;
  if(el("summary-json"))el("summary-json").href=folder+"report.json";
  const seed=el("seed").value;
  config=results.metadata.settings;
  methods=config.methods;
  el("seed").replaceChildren(new Option("All seeds","all"),...config.seeds.map(s=>new Option(s,s)));
  if(config.seeds.includes(+seed))el("seed").value=seed;
  el("legend").replaceChildren();
  methods.forEach((m,i)=>d3.select("#legend").append("span").style("color",palette[i]).text("● "+methodLabels[m]));
  el("configuration").textContent=JSON.stringify(results.metadata,null,2);
  el("ready").hidden=false;
  render();
  el("progress").hidden=true;
}
async function init(){
  const study=await d3.json(folder+"report.json");
  if(studyPage.compare)await studyPage.compare(study,loadStudy);
  else loadStudy(study,folder);
  for(const k of ["scope","score"])el(k).addEventListener("change",scores);
  for(const k of ["metric","engine"])el(k).addEventListener("change",curves);
  el("seed").addEventListener("change",render);
  el("phase").addEventListener("change",resources);
}

window.addEventListener("resize",()=>{if(results&&!el("ready").hidden){scores();curves();}});
init().catch(error=>{
  console.error(error);
  el("progress").textContent="The measurements could not be loaded. Check "+folder+"report.json and serve docs over HTTP.";
});
