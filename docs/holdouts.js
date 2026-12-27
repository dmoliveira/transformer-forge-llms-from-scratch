"use strict";

const stages={parent:"Parent",base:"4 sources",literature:"6 · add books",math:"9 · add math",logic:"12 · add logic & science"};
const reasons={removed:"excluded",training:"in available training text",validation:"in validation material",repeated:"repeats after the first copy",fixed:"used in a validation check"};
const ids=Object.keys(stages);
const studyPath="studies/rescore-001/";
let audit,study,sources;
function overview(){
  const svg=d3.select("#ring").append("svg").attr("viewBox",[-160,-124,320,248])
    .attr("role","img").attr("aria-label",count(audit.eligible)+" retained, "+(audit.original-audit.eligible)+" excluded");
  const arc=d3.arc().innerRadius(87).outerRadius(114).cornerRadius(2);
  sources.forEach((s,i)=>{
    const unit=2*Math.PI/sources.length,a=i*unit+.018,b=(i+1)*unit-.018;
    const n=audit.sources[s].keep.length,t=a+(b-a)*n/audit.source_size;
    for(const [startAngle,endAngle,color] of [[a,t,pairedTones[1]],[t,b,"#ffb377"]]){
      if(startAngle===endAngle)continue;
      svg.append("path").attr("class","pulse").attr("fill",color).attr("d",arc({startAngle,endAngle}))
        .style("animation-delay",20*i+"ms").append("title").text(titles[s]+" · "+n+" of 128 retained");
    }
    const theta=(i+.5)*unit;
    svg.append("circle").attr("cx",Math.sin(theta)*80).attr("cy",-Math.cos(theta)*80).attr("r",1.4).attr("fill","#96bdcf");
  });
  label(svg,0,-10,count(audit.eligible),"middle","#e0fff9").attr("font-size",35).attr("font-weight",720);
  label(svg,0,12,"windows retained","middle");
  label(svg,0,37,count(audit.original-audit.eligible)+" excluded","middle","#ffb377").attr("font-weight",680);
  cards("totals",[[count((audit.width-1)*audit.eligible),"Scored targets per test"],[count(Object.keys(audit.checked).length),"File checks"],
    [count(Object.keys(study.runs).length),"Model and runtime evaluations"],[time(study.total_s),"Total worker wall time"]]);
  pinsLegend("compare-key",["Original rows","Screened rows"]);
  const max=d3.max(Object.values(study.runs),x=>x.max_source_loss_gap);
  el("replay").textContent="We first replayed the original rows in batches of one. Across 20 model and runtime evaluations, the largest per-source loss discrepancy with the published runs was "+d3.format(".2e")(max)+" nats. The chart uses this common replay. Full precision and the original scores are in the JSON.";
}
function detail(r,k,before=false){
  const score=before?r.all_rows:r;
  return k==="all"?score.macro:score.datasets[k];
}
function comparisons(){
  const model=value("family"),engine=value("backend"),k=value("source");
  const pick=(s,e=engine)=>study.runs[[model,s,e].join("-")];
  const values=ids.map(s=>[detail(pick(s),k,true).loss,detail(pick(s),k).loss]);
  const title=modelName(model)+" · "+nameOf(engine)+" · "+(titles[k]||"All sources");
  el("comparison").textContent=title;
  const {svg,width}=plot("scores-plot",328,title+" · old and revised test loss in nats per token");
  const [lo,hi]=d3.extent(values.flat()),pad=Math.max(.015,(hi-lo)*.03);
  const x=d3.scaleLinear([lo-pad,hi+pad],[20,width-21]).nice();
  gridAxis(svg,x,27,287,width);
  values.forEach(([a,b],i)=>{
    const y=49+i*58;
    label(svg,0,y,stages[ids[i]],"start").attr("class","halo strong");
    label(svg,width-2,y,loss(a)+" → "+loss(b),"end").attr("class","halo");
    svg.append("path").attr("d","M"+x(a)+","+(y+22)+"L"+x(b)+","+(y+29)).attr("stroke","#95abc0").attr("stroke-width",2.6);
    pin(svg,x(a),y+22,0);pin(svg,x(b),y+29,1);
  });
  const start=values[1],end=values.at(-1),old=end[0]-start[0],gain=end[1]-start[1];
  const change=study.changes[model+"-base-"+engine+".."+model+"-logic-"+engine];
  const ci=k==="all"?" The 95% paired interval is "+change.interval.map(shift).join(" to ")+".":"";
  const n=k==="all"?audit.eligible:audit.sources[k].keep.length;
  el("takeaway").textContent="Four to twelve sources changed loss by "+shift(old)+" on the original test and "+shift(gain)+" on the "+count(n)+" retained windows."+ci;
  const effect=k==="all"?"Equal weight across sources":titles[k];
  const relative=engines.map(e=>detail(pick("logic",e),k).loss-detail(pick("base",e),k).loss);
  el("conclusion").textContent=effect+" · "+modelName(model)+" finished "+(gain<0?"lower":"higher")+" by "+loss(Math.abs(gain))+
    " nats per token in "+nameOf(engine)+". Python and Rust measured changes of "+relative.map(shift).join(" and ")+". This test measures next-token prediction. It cannot establish reasoning ability.";
  const scoreRows=[],timeRows=[];
  for(const e of engines){
    ids.forEach((s,i)=>{
      const r=pick(s,e),a=detail(r,k,true),b=detail(r,k),l=r.all_rows.pooled.latency;
      const key=nameOf(e)+" · "+(i?[4,6,9,12][i-1]:"Parent");
      scoreRows.push([key,precise(a.loss),precise(b.loss),pct(b.top1),pct(b.top5),f(b.perplexity),
        i?shift(b.loss-detail(pick(ids[i-1],e),k).loss):"—"]);
      timeRows.push([key,fmtTime(r.phase.wall_s),f(l.p50),f(l.p95),f(l.p99),f(r.phase.peak_rss_mib),
        nativeLink(studyPath+[model,s,e].join("-")+".jsonl","JSONL")]);
    });
  }
  table("recipe-table",["Run · sources","Original","Screened","Top-1","Top-5","Perplexity","Δ previous"],scoreRows);
  table("source-table",["Source","Rows","Python · 4","Python · 12","Δ Python","Rust · 4","Rust · 12","Δ Rust"],sources.map(s=>
    [titles[s],audit.sources[s].keep.length,...engines.flatMap(e=>{
      const [a,b]=["base","logic"].map(t=>pick(t,e).datasets[s].loss);
      return [loss(a),loss(b),shift(b-a)];
    })]));
  table("cost",["Run · sources","Wall","p50 ms","p95 ms","p99 ms","Peak MiB","Records"],timeRows);
}
function explain(){
  const i=Number(value("row-number")),s=value("inspect-source"),r=audit.sources[s];
  el("row-link").href="?"+new URLSearchParams({family:value("family"),source:s,row:i})+"#inspect";
  const why=["training","validation","repeated","fixed"].filter(k=>r[k].includes(i)).map(k=>reasons[k]);
  el("row-readout").textContent=titles[s]+" · row "+i+" · "+(why.length?"Excluded · "+why.join(" · "):"Retained · 32 scored targets");
}
function inspect(){
  const key=value("reason"),chosen=value("inspect-source"),n=audit.source_size;
  const step=38,h=sources.length*step;
  const {svg,width}=plot("row-map",h,"Locations of exact matches across all twelve sources");
  const unit=width/n;
  sources.forEach((s,j)=>{
    const item=audit.sources[s],y=j*step;
    const selected=new Set(item[key]);
    label(svg,0,y+13,titles[s],"start",s===chosen?"#fff":"#cbdce6").attr("font-weight",s===chosen?720:500);
    label(svg,width,y+13,selected.size+" / "+n,"end","#ffb377");
    const g=svg.append("g").attr("transform","translate(0,"+(y+19)+")");
    g.selectAll("rect").data(d3.range(n)).join("rect").attr("x",i=>i*unit).attr("width",Math.max(1,unit*.88))
      .attr("height",11).attr("rx",Math.min(unit*.18,1.3)).attr("fill",i=>selected.has(i)?"#ffb377":item.keep.includes(i)?"#55bba9":"#7b8da5")
      .append("title").text(i=>titles[s]+" · "+i+" · "+(item.keep.includes(i)?"retained":"excluded"));
    if(s===chosen)g.append("rect").attr("x",+value("row-number")*unit).attr("y",-2).attr("height",15)
      .attr("width",unit).attr("fill","none").attr("stroke","white").attr("stroke-width",1.6);
  });
  svg.on("click",e=>{
    const [x,y]=d3.pointer(e,svg.node());
    el("inspect-source").value=sources[Math.max(0,Math.min(Math.floor(y/step),sources.length-1))];
    el("row-number").value=Math.floor(x/unit);
    inspect();
  });
  const total=d3.sum(sources,s=>audit.sources[s][key].length);
  el("reason-note").textContent=count(total)+" rows "+reasons[key]+". Select a strip or use the slider to see all reasons. Row numbers start at zero.";
  explain();
}
async function init(){
  [audit,study]=await Promise.all(["studies/window-audit-001/report.json",studyPath+"report.json"].map(record));
  sources=Object.keys(audit.sources);
  if(sources.length!==12||audit.original!==1536||audit.eligible!==1421||Object.keys(study.runs).length!==20)throw Error("Incomplete audit");
  sources.forEach((s,j)=>{
    for(const id of ["source","inspect-source"])el(id).add(new Option(titles[s],s));
    audit.sources[s].fixed=audit.mixture_fixed_matches.map(i=>i-j*audit.source_size).filter(i=>i>=0&&i<audit.source_size);
  });
  const params=new URLSearchParams(location.search);
  const requested=params.get("family");
  if (requested==="gpt1" || requested==="gpt2") el("family").value=requested;
  const chosen=params.get("source"),position=Number(params.get("row"));
  const direct=sources.includes(chosen)&&params.has("row")&&Number.isInteger(position)&&position>=0&&position<audit.source_size;
  el("inspect-source").value=direct?chosen:"books";
  el("row-number").value=direct?position:audit.sources.books.fixed[0];
  el("row-number").addEventListener("input",inspect);
  overview();
  table("screen-table",["Source","Training","Validation","Test copies","All excluded","Retained"],sources.map(s=>
    [titles[s],...["training","validation","repeated","removed","keep"].map(k=>audit.sources[s][k].length)]));
  connectReview(()=>{comparisons();inspect()});
  if(direct&&location.hash==="#inspect")el("inspect").scrollIntoView({behavior:"instant"});
}
init().catch(studyError);
