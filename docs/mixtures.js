"use strict";
const groups={core:"Original four",literature:"More books",math:"Math",logic:"Logic & science"};
const titles={all:"All sources",...groups,tinystories:"TinyStories",wiki:"Wikipedia",books:"English-PD",edu:"FineWeb-Edu",
  openbooks:"Extra English-PD",pg19:"PG-19",finemath:"FineMath",openmath:"OpenMathInstruct",gsm8k:"GSM8K",
  synlogic:"SynLogic",arc_easy:"ARC Easy",arc_hard:"ARC Challenge"};
const stages={base:"4 sources",literature:"6 sources",math:"9 sources",logic:"12 sources"};
const family=i=>"GPT-"+(i+1);
const format=d3.format("+.3f"), hues=["#6fb9f6","#c5a0ff","#ffae70","#5bdfbf"];
let studies,meta;
const active=()=>el("contrast").value.split("-");
const engine=()=>el("engine").value;
function shares(){
  const target=d3.select("#blends");
  for(const [stage,name] of Object.entries(stages)){
    const row=target.append("div"), counts=meta.pools[stage].tokens;
    row.append("small").text(name);
    const strip=row.append("div").attr("class","mixture-strip");
    Object.keys(groups).forEach((k,i)=>{
      const n=d3.sum(meta.paired_loss.groups[k],s=>counts[s]||0);
      if(n)strip.append("span").style("width",n/40000+"%").style("background",hues[i])
        .attr("title",groups[k]+" · "+count(n)+" IDs").text(n/40000+"%");
    });
  }
  d3.select("#key").selectAll("span").data(Object.values(groups)).join("span").style("color",(_,i)=>hues[i]).text(k=>"■ "+k);
}
function comparisons(){
  const [a,b]=active(), suffix="-"+engine();
  const rows=studies.map(s=>s.metadata.paired_loss.comparisons[a+suffix+".."+b+suffix]);
  const categories=["all",...(el("granularity").value==="group"?Object.keys(groups):Object.values(meta.paired_loss.groups).flat())];
  const changes=categories.map(k=>({k,measure:rows.map(d=>d[k])}));
  const summary=rows.map((r,i)=>{
    const vals=Object.keys(groups).sort((a,b)=>r[a].delta-r[b].delta);
    const best=vals[0],last=vals.at(-1);
    return family(i)+" · Overall test loss changed by "+format(r.all.delta)+" nats per token. "+
      titles[best]+" had the lowest change ("+format(r[best].delta)+") and "+titles[last]+" the highest ("+format(r[last].delta)+").";
  });
  d3.select("#highlights").selectAll("li").data(summary).join("li").text(x=>x);
  const dx=changes.flatMap(item=>item.measure.flatMap(d=>d.interval));
  const height=changes.length*72+75;
  const {width,svg}=plot("intervals",height,"Change in held-out loss and 95 percent intervals by model");
  const x=d3.scaleLinear([Math.min(0,d3.min(dx)),Math.max(0,d3.max(dx))],[17,width-15]).nice();
  svg.append("g").attr("transform","translate(0,25)").call(d3.axisTop(x).ticks(width<390?3:7).tickSize(25-height+39));
  svg.append("path").attr("d","M"+x(0)+",25V"+(height-40)).attr("stroke","#94abba").attr("stroke-dasharray","4 3");
  changes.forEach((d,i)=>{
    const y=43+i*72;
    svg.append("text").attr("x",3).attr("y",y).attr("class","title").text(titles[d.k]);
    d.measure.forEach(({interval:[lo,hi],delta},j)=>{
      const h=y+16+19*j;
      svg.append("path").attr("d","M"+x(lo)+","+h+"H"+x(hi)+" M"+x(lo)+","+(h-4)+"v8 M"+x(hi)+","+(h-4)+"v8")
        .attr("stroke",colors[j]).attr("stroke-width",1.8);
      svg.append("path").attr("transform","translate("+x(delta)+","+h+")")
        .attr("d",d3.symbol(j?d3.symbolDiamond:d3.symbolCircle,58)).attr("fill",colors[j]).attr("stroke","#121b26")
        .append("title").text(family(j)+" · "+titles[d.k]+" · "+format(delta)+" ["+format(lo)+", "+format(hi)+"]");
    });
  });
  svg.append("g").attr("transform","translate(0,"+(height-40)+")").call(d3.axisBottom(x).ticks(width<390?3:7));
  svg.append("text").attr("x",4).attr("y",height-3).text("← Lower loss");
  svg.append("text").attr("x",width-4).attr("text-anchor","end").attr("y",height-3).text("Higher loss →");
  table("effects",["Source","Model","Before","After","Δ loss","95% interval"],
    changes.flatMap(({k,measure})=>measure.map((v,i)=>[titles[k],family(i),loss(v.before),loss(v.after),
      format(v.delta),v.interval.map(format).join(" to ")])));
  const targets=meta.draws.targets;
  table("draw-table",["Stream","Pool before","Pool after","Draws before","Draws after","Δ draws"],
    Object.values(meta.paired_loss.groups).flat().map(k=>[titles[k],count(meta.pools[a].tokens[k]||0),
      count(meta.pools[b].tokens[k]||0),count(targets[a][k]),count(targets[b][k]),d3.format("+,d")(targets[b][k]-targets[a][k])]));
}
function probe(){
  const task=el("task").value;
  const results=studies.flatMap((s,i)=>engines.flatMap(backend=>active().map(stage=>{
    const name=stage+"-"+backend;
    const tests=s.metadata.diagnostics.runs[name].tasks;
    const subset=task==="all"?Object.values(tests):[tests[task]];
    const n=d3.sum(subset,d=>d.n), correct=d3.sum(subset,d=>d.correct);
    return [family(i),nameOf(backend),stages[stage],loss(s.runs[name].test.loss),
      count(correct)+" / "+count(n),pct(100*correct/n),pct(d3.mean(subset,d=>d.both))];
  })));
  table("tasks",["Model","Engine","Training","Test loss","Correct","Accuracy","Both"],results);
  el("takeaway").textContent=results.every(r=>r[5]==="50.00%"&&r[6]==="0.00%")?
    "Every displayed checkpoint got exactly half right and completed zero pairs. These tests show no transfer to answering both sides of a question.":
    "Compare accuracy with the stricter pair score. A yes/no score alone can hide a preference for one answer.";
}
function runs(){
  table("all-runs",["Model","Engine","Training","Mean train loss","Validation","Test loss","Top 1","Train time","Tokens/s","Peak MiB"],
    studies.flatMap((s,i)=>engines.flatMap(b=>Object.entries(stages).map(([v,label])=>{
      const r=s.runs[v+"-"+b];
      return [family(i),nameOf(b),label,loss(r.train_loss),loss(r.final_val),loss(r.test.loss),pct(r.test.top1),
        time(r.phases.train.wall_s),count(r.train_tps),f(r.phases.train.peak_rss_mib)];
    }))));
}
Promise.all(["005","006"].map(id=>d3.json("experiments/paired-"+id+"/report.json"))).then(data=>{
  studies=data;meta=data[0].metadata;
  const other=data[1].metadata;
  const sameDraws=Object.keys(stages).every(v=>meta.settings.sources.every(k=>meta.draws.targets[v][k]===other.draws.targets[v][k]));
  if(!sameDraws||meta.tokenizer_sha256!==other.tokenizer_sha256||
      meta.settings.sources.some(k=>meta.datasets[k].test_sha256!==other.datasets[k].test_sha256))
    throw Error("The test inputs or draws differ");
  el("ready").hidden=false;
  shares();comparisons();probe();runs();
  el("progress").hidden=true;
  for(const k of ["contrast","engine","granularity"])el(k).addEventListener("change",comparisons);
  for(const k of ["contrast","task"])el(k).addEventListener("change",probe);
  window.addEventListener("resize",comparisons);
}).catch(error=>{
  console.error(error);
  el("progress").textContent="The two reports could not be matched. Check their files and serve docs over HTTP.";
});
