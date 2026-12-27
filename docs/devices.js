"use strict";
const variants={cpu4:"CPU · 4",cpu16:"CPU · 16",mps4:"Metal · 4",mps16:"Metal · 16"};
const root="studies/devices-001/";
const hues=[...lineColors,"#5de3ba"], val=d3.format(".6f");
let report, cfg;
const model=()=>el("model").value;
const chosen=()=>report.summary[model()];
const engine=()=>el("engine").value;
const runs=(b,v)=>d3.range(cfg.trials).map(i=>{
  const key=[model(),i,v,b].join("-");
  return {i,key,...report.runs[key]};
});
const combinations=()=>Object.entries(variants).flatMap(([v,t])=>engines.map((b,i)=>
  ({v,b,i,t,name:t+" · "+nameOf(b),...chosen()[b][v]})));
function diagram(){
  const n=+el("micro").value, passes=16/n;
  const groups=d3.select("#micro-diagram").selectAll("div").data(d3.range(passes)).join("div")
    .style("border-color",i=>hues[i]);
  groups.selectAll("span").data(i=>Array(n).fill(i)).join("span")
    .style("background-color",i=>hues[i]).style("animation-delay",(_,i)=>i*25+"ms");
  el("passes").textContent=passes+" forward and backward "+(passes===1?"pass":"passes")+" · one optimizer step";
  el("micro-diagram").setAttribute("aria-label","16 windows in "+passes+" "+(passes===1?"group":"groups")+" of "+n);
}
function overview(){
  const total=combinations().flatMap(({v,b})=>runs(b,v));
  el("totals").replaceChildren();
  for(const [value,caption] of [[report.metadata.chip,"Shared machine"],[time(d3.sum(total,r=>r.wall_s)),"Selected worker time"],
    [total.length,"Training runs"],[cfg.steps,"Updates per run"],[count(cfg.steps*cfg.context*cfg.batch_size),"Targets per run"]]){
    const c=d3.select("#totals").append("div");
    c.append("strong").text(value);
    c.append("small").text(caption);
  }
  const bullets=engines.map(b=>{
    const s=chosen()[b],ratio=(a,base)=>f(s[a].rate/s[base].rate)+"×";
    return nameOf(b)+" · Moving from 4 to 16 windows per pass gave "+ratio("cpu16","cpu4")+
      " the CPU rate and "+ratio("mps16","mps4")+" the GPU rate. At 16 windows the GPU processed "+
      ratio("mps16","cpu16")+" as many targets per second as one CPU thread.";
  });
  const range=d3.extent(combinations(),r=>r.loss);
  bullets.push("Final median validation losses across the eight settings fell between "+val(range[0])+" and "+val(range[1])+" nats per token.");
  d3.select("#findings").selectAll("li").data(bullets).join("li").text(x=>x);
  table("cost",["Run","Tokens/s","Min–max","vs CPU · 4","Peak MiB","p50 ms","p95 ms","p99 ms"],
    combinations().map(r=>[r.name,count(r.rate),count(r.minimum)+"–"+count(r.maximum),f(r.factor)+"×",
      f(r.peak_rss_mib),f(r.median_p50),f(r.median_p95),f(r.median_p99)]));
  table("loss-table",["Run","Mean train loss","Final validation","Δ vs CPU · 4","Repeat range"],
    combinations().map(r=>[r.name,val(r.average_train_loss),val(r.loss),d3.format("+.6f")(r.loss_delta),val(r.spread)]));
  const rows=combinations().flatMap(r=>runs(r.b,r.v).map(item=>{
    const a=document.createElement("a"); a.href=root+item.key+".jsonl";a.textContent="JSONL";a.download="";
    const t=item.timed;
    return [r.name,item.i+1,count(item.tokens_per_s),f(t.p50),f(t.p95),f(t.p99),f(item.peak_rss_mib),
      f(item.wall_s),f(item.valid_time.p50),val(item.validation.at(-1).val_loss),a];
  }));
  table("observations",["Run","Trial","Tokens/s","p50 ms","p95 ms","p99 ms","Peak MiB","Worker s","Validation p50 ms","Final loss","Log"],rows);
}
function bars(){
  const metric=el("measure").value;
  const display=metric==="rate"?count:metric==="factor"?d=>f(d)+"×":f;
  const data=combinations().map(r=>({...r,samples:runs(r.b,r.v).map(t=>
    metric==="rate"?t.tokens_per_s:metric==="factor"?t.tokens_per_s/chosen()[r.b].cpu4.rate:
    metric==="peak_rss_mib"?t.peak_rss_mib:t.timed[metric.slice(7)])}));
  const {width,svg}=plot("device-bars",362,"Median and trial values for "+el("measure").selectedOptions[0].textContent);
  const x=d3.scaleLinear([0,d3.max(data,d=>d3.max(d.samples))],[4,width-78]);
  data.forEach((r,i)=>{
    const y=24+Math.floor(i/2)*88+r.i*26;
    if(!r.i)svg.append("text").attr("x",4).attr("y",y-9).attr("class","title").text(r.t);
    svg.append("rect").attr("x",4).attr("y",y).attr("rx",4).attr("height",18).attr("width",x(r[metric])-4).attr("fill",colors[r.i]);
    svg.append("text").attr("x",width-1).attr("y",y+14).attr("text-anchor","end").text(display(r[metric]));
    svg.append("g").selectAll("circle").data(r.samples).join("circle")
      .attr("cx",x).attr("cy",y+9).attr("r",3.75).attr("fill","#edf6fc").attr("stroke","#0a1c2b")
      .append("title").text((v,j)=>r.name+" · Trial "+(j+1)+" · "+display(v));
  });
}
function quality(){
  const b=engine(), s=chosen()[b], keys=Object.keys(variants);
  const values=keys.map(v=>runs(b,v)).map(series=>series[0].validation.map((p,i)=>
    ({step:p.step,value:d3.mean(series,r=>r.validation[i].val_loss)})));
  const {width,svg}=plot("device-loss",260,"Validation loss over all updates for "+nameOf(b));
  const x=d3.scaleLinear([0,cfg.steps],[45,width-14]);
  const y=d3.scaleLinear(d3.extent(values.flat(),p=>p.value),[220,13]).nice();
  svg.append("g").attr("transform","translate(45,0)").call(d3.axisLeft(y).ticks(5).tickSize(60-width));
  svg.append("g").attr("transform","translate(0,220)").call(d3.axisBottom(x).tickValues(values[0].map(d=>d.step)));
  svg.append("text").attr("x",width/2).attr("y",257).attr("text-anchor","middle").text("Update");
  const line=d3.line().x(p=>x(p.step)).y(p=>y(p.value));
  values.forEach((v,i)=>{
    svg.append("path").attr("d",line(v)).attr("fill","none").attr("stroke",hues[i]).attr("stroke-width",4-i*.6)
      .attr("stroke-dasharray",[null,"9 6","5 8","2 16"][i]);
    svg.append("g").selectAll("circle").data(v).join("circle")
      .attr("cx",p=>x(p.step)).attr("cy",p=>y(p.value)).attr("r",6-i*1.35).attr("fill",hues[i])
      .append("title").text(p=>variants[keys[i]]+" · Update "+p.step+" · "+val(p.value));
  });
  table("streams",["Validation stream",...Object.values(variants),"Range"],
    cfg.sources.map(k=>{
      const losses=keys.map(v=>s[v].by_source[k]);
      return [k,...losses.map(val),val(d3.max(losses)-d3.min(losses))];
    }));
}
function render(){overview();bars();quality();}
diagram();
el("micro").addEventListener("change",diagram);
d3.json(root+"report.json").then(data=>{
  report=data;cfg=report.metadata.settings;
  el("configuration").textContent=JSON.stringify(report.metadata,null,2);
  el("ready").hidden=false;
  d3.select("#variant-legend").selectAll("span").data(Object.values(variants)).join("span")
    .style("color",(_,i)=>hues[i]).text(x=>"● "+x);
  render();
  el("progress").hidden=true;
  el("model").addEventListener("change",render);
  el("engine").addEventListener("change",quality);
  el("measure").addEventListener("change",bars);
  window.addEventListener("resize",()=>{bars();quality();});
}).catch(error=>{
  console.error(error);el("progress").textContent="Could not load the comparisons. Check the measurement files and serve docs over HTTP.";
});
