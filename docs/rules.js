"use strict";
const locationBase="studies/rules-001/";
let data, cfg, stats, keys;
function label(k){
  const [width,b]=k.split("-");
  return width+" · "+nameOf(b);
}
function summary(){
  const items=[[time(data.total_s),"Total worker time"],[keys.length,"Training runs"],
    [count(cfg.steps*keys.length),"Total updates"],[count(stats.n),"Test claims per run"],[count(stats.theories),"Unseen theories"]];
  for(const [v,label] of items){
    const card=d3.select("#totals").append("div");
    card.append("strong").text(v);
    card.append("small").text(label);
  }
  const results=engines.map(b=>nameOf(b)+" "+cfg.contexts.map(w=>pct(data.runs[w+"-"+b].test.accuracy)).join(" → "));
  const biggest=d3.max(keys,k=>data.runs[k].test.accuracy);
  const diff=biggest-stats.literal_accuracy;
  const notes=[
    "Complete prompts rise from "+stats.fits[32]+" to "+stats.fits[128]+" to "+stats.fits[256]+" as the window grows.",
    "Test accuracy at 32, 128 and 256 tokens · "+results.join(" · ")+".",
    "A full-text sentence lookup scores "+pct(stats.literal_accuracy)+". The highest model accuracy across the six runs is "+pct(biggest)+" ("+delta(diff)+" points)."
  ];
  if(keys.every(k=>data.runs[k].test.negative.accuracy===100 && data.runs[k].test.both===0))
    notes.push("Every trained model answered no for every claim. No run got both claims right on any of the 256 theories.");
  d3.select("#highlights").selectAll("li").data(notes).join("li").text(d=>d);
  el("baseline").textContent="A lookup answers yes if the complete claim is a sentence in the original facts and no otherwise. It finds "+
    stats.explicit_positive+" of "+stats.theories+" positive claims literally. This sets a full-text reference of "+pct(stats.literal_accuracy)+".";
  const pairs=cfg.contexts.map(w=>data.parity[w+"-test"]);
  el("agreement").textContent="After training, Python and Rust disagree on "+cfg.contexts.map((w,i)=>pairs[i].changed+" of "+pairs[i].n+" claims at "+w+" tokens").join(", ")+".";
  el("vocab").textContent="During fine-tuning only "+data.metadata.models[32].active_rows+
    " token rows are needed for training and validation. We restore the complete 40,478-row table before testing. Neither test labels nor test text are used to select active rows.";
  el("configuration").textContent=JSON.stringify(data.metadata,null,2);
  cfg.contexts.forEach((w,i)=>{
    d3.select("#presets").append("button").attr("type","button").text(w).on("click",()=>{el("window").value=w;coverage();});
    d3.select("#line-legend").append("span").style("color",lineColors[i]).text("● "+w+" tokens");
  });
}
function coverage(){
  const w=+el("window").value;
  el("window-label").value=w;
  d3.select("#presets").selectAll("button").attr("aria-pressed",function(){return +this.textContent===w;});
  const lengths=data.test_length_counts;
  const covered=d3.sum(lengths.slice(0,w+1));
  el("coverage-note").textContent=covered+" of "+stats.n+" prompts fit ("+pct(100*covered/stats.n)+"). "+
    (cfg.contexts.includes(w)?"We measured this window in both languages.":"This setting shows coverage only.");
  const {width,svg}=plot("lengths",207,"Distribution of test prompt lengths by number of tokens");
  const x=d3.scaleLinear([0,256],[29,width-15]), y=d3.scaleLinear([0,d3.max(lengths)],[177,11]).nice();
  svg.append("g").attr("transform","translate(29,0)").call(d3.axisLeft(y).ticks(4).tickSize(29-width+15));
  svg.append("g").attr("transform","translate(0,177)").call(d3.axisBottom(x).tickValues(width>400?[0,32,64,96,128,160,192,224,256]:[0,32,128,256]));
  svg.append("g").selectAll("rect").data(lengths.slice(1)).join("rect").attr("x",(d,i)=>x(i))
    .attr("y",d=>y(d)).attr("width",Math.max(.73,x(1)-x(0))).attr("height",d=>y(0)-y(d))
    .attr("fill",(d,i)=>colors[+(i<w)]).append("title").text((d,i)=>d+" prompts of "+(i+1)+" tokens");
  svg.append("line").attr("x1",x(w)).attr("x2",x(w)).attr("y1",5).attr("y2",177)
    .attr("stroke","#e2ecff").attr("stroke-dasharray","3 4");
}
function accuracy(){
  const phase=el("phase").value, measure=el("measure").value;
  const desc={accuracy:"all "+stats.n+" claims",both:"both claims for each of "+stats.theories+" theories",
    explicit:stats.explicit_positive+" positive claims stated verbatim",other_positive:stats.implicit_positive+" other positive claims",
    negative:stats.theories+" negative claims"};
  el("stratum").textContent="Scoring "+desc[measure]+". A model that always says yes will score 100% on both positive subsets and 0% on negatives.";
  const {width,svg}=plot("accuracy",296,"Accuracy of "+desc[measure]+" at each context length in Python and Rust");
  const x=d3.scaleLinear([0,100],[12,width-62]);
  cfg.contexts.forEach((w,i)=>{
    const row=svg.append("g").attr("transform","translate(0,"+(i*90+5)+")");
    row.append("text").attr("class","category").attr("x",3).attr("y",16).text(w+" tokens");
    engines.forEach((b,j)=>{
      const r=data.runs[w+"-"+b][phase];
      const value=typeof r[measure]==="number"?r[measure]:r[measure].accuracy;
      row.append("rect").attr("fill",colors[j]).attr("x",x(0)).attr("y",25+j*22)
        .attr("width",x(value)-x(0)).attr("height",16).attr("rx",3).append("title").text(nameOf(b)+" · "+pct(value));
      row.append("text").attr("class","value").attr("x",x(value)+6).attr("y",38+j*22).text(pct(value));
    });
  });
  svg.append("g").attr("transform","translate(0,271)").call(d3.axisBottom(x).ticks(width>440?5:2).tickFormat(d=>d+"%"));
  const subset=m=>m.n?m.correct+" / "+m.n:"—";
  table("answers",["Window","Accuracy","Both correct","Stated","Other yes","No","Full prompt","Cropped"],
    keys.map(k=>{const r=data.runs[k][phase];return [label(k),pct(r.accuracy),pct(r.both),...["explicit","other_positive","negative","visible","cropped"].map(s=>subset(r[s]))];}));
}
function performance(){
  const ci=m=>m?delta(m.delta_pp)+" ["+m.interval_pp.map(delta).join(", ")+"]":"—";
  table("changes",["Window","vs. starting model","vs. preceding window","vs. full-text lookup"],
    keys.map(k=>{const r=data.runs[k];return [label(k),ci(r.vs_parent),ci(r.vs_previous),ci(r.vs_literal)];}));
  table("quality",["Window","Train mean","Last 25","Validation","Initial test","Final test","Examples/s","vs. 32","Train wall"],
    keys.map(k=>{
      const r=data.runs[k], t=r.train, valid=t.validation.at(-1), base=data.runs["32-"+k.split("-")[1]].train;
      return [label(k),loss(t.train_loss),loss(t.last25),loss(valid.val_loss),loss(r.parent.loss),loss(r.test.loss),
        f(t.examples_per_s),f(t.examples_per_s/base.examples_per_s)+"×",time(data.phases[k+"-train"].wall_s)];
    }));
}
function curves(){
  const isLoss=el("curve-metric").value==="loss";
  const value=v=>isLoss?v.val_loss:100*v.correct/v.n;
  const {width,svg}=plot("curve",240,isLoss?"Validation loss by training step":"Validation accuracy by training step");
  const x=d3.scaleLinear([0,cfg.steps],[45,width-13]);
  const extent=d3.extent(keys.flatMap(k=>data.runs[k].train.validation),value);
  const padding=isLoss ? .005 : .6;
  const y=d3.scaleLinear([extent[0]-padding,extent[1]+padding],[210,12]).nice();
  svg.append("g").attr("transform","translate(45,0)").call(d3.axisLeft(y).ticks(5).tickSize(58-width));
  svg.append("g").attr("transform","translate(0,210)").call(d3.axisBottom(x).tickValues(data.runs[keys[0]].train.validation.map(v=>v.step)));
  const line=d3.line().x(v=>x(v.step)).y(v=>y(value(v)));
  keys.forEach((k,i)=>{
    const points=data.runs[k].train.validation;
    const color=lineColors[Math.floor(i/2)];
    svg.append("path").datum(points).attr("d",line).attr("fill","none").attr("stroke",color)
      .attr("stroke-width",i%2?2:3).attr("stroke-dasharray",i%2?"5 4":null);
    svg.append("g").selectAll("circle").data(points).join("circle").attr("r",3).attr("cx",v=>x(v.step)).attr("cy",v=>y(value(v)))
      .attr("fill",color).append("title").text(v=>label(k)+" · step "+v.step+" · "+(isLoss?loss(value(v)):pct(value(v))));
  });
}
function resources(){
  const phase=el("timing").value, valid=phase==="validation";
  table("runtime",["Window","Worker time","Samples","p50 ms","p95 ms","p99 ms","Examples/s","Peak MiB","Log"],
    keys.map(k=>{
      const key=k+"-"+(valid?"train":phase), r=data.runs[k], p=data.phases[key];
      const t=valid?r.train.validation_timing:r[phase].timing;
      const speed=valid?1000*data.metadata.stats.validation.n*t.n/t.total_ms:phase==="train"?r.train.examples_per_s:r[phase].decisions_per_s;
      const a=document.createElement("a");a.href=locationBase+key+".jsonl";a.textContent="JSONL";a.download="";
      return [label(k),time(p.wall_s),t.n,loss(t.p50),loss(t.p95),loss(t.p99),f(speed),f(p.peak_rss_mib),a];
    }));
}
async function init(){
  data=await d3.json(locationBase+"report.json");
  cfg=data.metadata.settings;
  stats=data.metadata.stats.test;
  keys=cfg.contexts.flatMap(w=>engines.map(b=>w+"-"+b));
  el("ready").hidden=false;
  summary(); coverage(); accuracy(); performance(); curves(); resources();
  el("progress").hidden=true;
  el("window").addEventListener("input",coverage);
  for(const id of ["phase","measure"])el(id).addEventListener("change",accuracy);
  el("curve-metric").addEventListener("change",curves);
  el("timing").addEventListener("change",resources);
  window.addEventListener("resize",()=>{coverage();accuracy();curves();});
}
init().catch(error=>{
  console.error(error);
  el("progress").textContent="Could not load the RuleTaker results. Serve the docs directory over HTTP and check the JSON file.";
});
