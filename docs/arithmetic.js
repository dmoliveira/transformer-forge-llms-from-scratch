"use strict";
const studyPage={
  folder:"studies/arithmetic-001/",
  compare:optimizerComparison,
  methodLabels:{direct:"Direct",normalize:"One direction",magnitude:"Number scale",wider:"Wider gaps"},
  describe:rate=>rate("test")+" on new pairs and "+rate("larger")+" when an addend exceeds the training range.",
  measurement:(r,metric,meta,scope)=>metric==="all_eight"?100*r.all_eight/meta.pairs[scope]:r[metric],
  headers:["All 8","Gap 1","Gap 2"],
  values:(s,meta,scope)=>[s.all_eight+" / "+meta.pairs[scope],pct(s.one_away),pct(s.two_away)]
};
function example(){
  const [a,b,t]=["a","b","limit"].map(k=>{
    const value=+el(k).value;
    el(k+"-label").value=value;
    return value;
  });
  const {width,svg}=plot("number-line",232,"Input values and the answer key on separate number lines");
  const x=d3.scaleLinear([0,48],[14,width-16]);
  const values=[a,b,t,a+b];
  const names=["First addend","Second addend","Threshold","Answer key · sum"];
  values.forEach((n,i)=>{
    const row=svg.append("g").attr("transform","translate(0,"+(i*54)+")");
    const color=i<2?"#70c4fc":i===2?colors[0]:colors[1];
    row.append("text").attr("class","title").attr("x",3).attr("y",15).text(names[i]);
    row.append("text").attr("x",width-3).attr("y",15).attr("text-anchor","end")
      .text(i===3?String(n):"axis "+f(n/24-(i===2?1:.5)));
    row.append("line").attr("x1",x(0)).attr("x2",x(48)).attr("y1",34).attr("y2",34).attr("stroke","#33465e").attr("stroke-width",3);
    row.append("line").attr("x1",x(0)).attr("x2",x(n)).attr("y1",34).attr("y2",34)
      .attr("stroke",color).attr("stroke-width",4).attr("stroke-linecap","round");
    row.append("circle").attr("cx",x(n)).attr("cy",34).attr("r",6).attr("fill",color);
    if(i===3)row.append("line").attr("x1",x(t)).attr("x2",x(t)).attr("y1",20).attr("y2",48)
      .attr("stroke",colors[0]).attr("stroke-dasharray","3 3");
  });
  svg.append("g").attr("transform","translate(0,210)").call(d3.axisBottom(x).tickValues([0,12,24,36,48]));
  const gap=a+b-t;
  el("example").textContent=a+" + "+b+" = "+(a+b)+". "+(gap?
    "The sum is "+Math.abs(gap)+(gap>0?" above ":" below ")+t+". "+(Math.abs(gap)<=2?"This is a near-threshold question.":"This gap is outside the test sets."):
    "The two sides are equal. Both strict comparisons are false, so the opposite-answer shortcut fails here.");
}
for(const id of ["a","b","limit"])el(id).addEventListener("input",example);
el("reset").onclick=()=>{el("a").value=7;el("b").value=12;el("limit").value=18;example();};
window.addEventListener("resize",example);
example();

async function optimizerComparison(first,load){
  const alternate="studies/arithmetic-002/";
  const [repeat,data]=await Promise.all([d3.json(alternate+"report.json"),d3.json("studies/arithmetic-comparison.json")]);
  const {methods,seeds:seedList,steps}=first.metadata.settings;
  const labels=studyPage.methodLabels;
  const protocols=[data.baseline,data.candidate];
  const names=["Native","Aligned"];
  const fmt=x=>x===0?"0":d3.format(".2~e")(x);
  const total=(side,fn)=>d3.sum(Object.values(side),fn);
  const summary=(side,i)=>[
    [count(total(side,d=>d.changed))+" / "+count(total(side,d=>d.n)),names[i]+" · answers that differed"],
    [count(total(side,d=>d.weights.changed)),names[i]+" · parameter values that differed"]
  ];
  for(const [value,caption] of protocols.flatMap(summary)){
    const box=d3.select("#agreement-cards").append("div");
    box.append("strong").text(value);
    box.append("small").text(caption);
  }
  const scorePair=(study,key)=>engines.map(b=>pct(study.runs[key+"-"+b].evaluation.test.accuracy)).join(" and ");
  el("finding").textContent="On new pairs with the number scale and seed 137, Python and Rust scored "+
    scorePair(first,"magnitude-137")+" in the first experiment. The repeat scored "+scorePair(repeat,"magnitude-137")+
    ". Both experiments use the same 256 questions here. This follow-up checks reproducibility after observing the original results.";
  const choose=()=>{
    const aligned=el("protocol").value==="aligned";
    load(aligned?repeat:first,aligned?alternate:studyPage.folder);
    el("active-protocol").textContent="Scores, training curves, timings and logs below use "+(aligned?"aligned":"native")+" Adam. The optimizer check always shows both trials.";
  };
  choose();
  el("protocol").addEventListener("change",choose);
  el("audit-method").replaceChildren(...methods.map(m=>new Option(labels[m],m)));
  el("audit-seed").replaceChildren(...seedList.map(s=>new Option(s,s)));
  el("audit-method").value="magnitude";
  el("audit-seed").value="137";
  function draw(){
    const key=el("audit-method").value+"-"+el("audit-seed").value;
    const v=protocols.map(p=>p[key]);
    const {width,svg}=plot("gap-plot",249,"Absolute training loss gaps in 15-update groups");
    const x=d3.scaleLinear([0,steps],[48,width-15]);
    const y=d3.scaleLog([1e-9,Math.max(10,...v.map(t=>t.peak_loss_gap))],[183,14]);
    const ypos=d=>d===0?209:y(Math.max(1e-9,d));
    svg.append("g").attr("transform","translate(48,0)").call(d3.axisLeft(y)
      .tickValues([1e-9,1e-7,1e-5,.001,.1,10]).tickFormat(d3.format(".0e")).tickSize(48-(width-15)));
    svg.append("g").attr("transform","translate(0,209)").call(d3.axisBottom(x).ticks(width<400?3:8));
    svg.append("text").attr("x",39).attr("y",212).attr("text-anchor","end").text("0");
    svg.append("text").attr("x",width/2).attr("y",246).attr("text-anchor","middle").text("Update");
    v.forEach((row,i)=>{
      const data=row.gap_every_15.map((gap,j)=>({step:Math.min(steps,(j+1)*15),gap}));
      const line=d3.line().x(a=>x(a.step)).y(a=>ypos(a.gap));
      svg.append("path").attr("d",line(data)).attr("stroke",colors[i]).attr("stroke-width",1.7).attr("fill","none");
      svg.append("g").selectAll("path").data(data).join("path")
        .attr("transform",d=>"translate("+x(d.step)+","+ypos(d.gap)+")")
        .attr("d",d3.symbol(i?d3.symbolDiamond:d3.symbolCircle,i?13:28))
        .attr("fill",colors[i]).append("title").text(d=>names[i]+" · to update "+d.step+" · "+fmt(d.gap));
    });
    el("gap-text").textContent=v.map((r,i)=>names[i]+" Adam "+(r.first_above_0_0001?
      "first exceeded a gap of 0.0001 at update "+r.first_above_0_0001:"stayed within 0.0001")+
      ". The backends disagreed on "+r.changed+" of "+r.n+" answers.").join(" ");
  }
  draw();
  for(const id of ["audit-method","audit-seed"])el(id).addEventListener("change",draw);
  window.addEventListener("resize",draw);
  const selections=methods.flatMap(m=>seedList.map(s=>({m,s,key:m+"-"+s})));
  table("precision-table",["Method","Seed","Adam","Different weights","Max weight gap","Peak loss gap","Answers changed"],
    selections.flatMap(({m,s,key})=>protocols.map((side,i)=>{
      const row=side[key];
      return [labels[m],s,names[i],count(row.weights.changed)+" / "+count(row.weights.parameters),
        fmt(row.weights.max_abs),fmt(row.peak_loss_gap),row.changed+" / "+row.n];
    })));
  table("repeat-table",["Method","Seed","Engine","New pairs Δ","Larger Δ","Training rate"],
    selections.flatMap(({m,s,key})=>engines.map(b=>{
      const row=data.changes[key+"-"+b];
      return [labels[m],s,nameOf(b),delta(row.test)+" pp",delta(row.larger)+" pp",f(row.train_factor)+"×"];
    })));
}
