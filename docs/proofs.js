"use strict";
const studyPage={
  folder:"studies/steps-001/",
  methodLabels:{words:"Words",rename:"Rename",distractors:"Add distractors"},
  describe:rate=>rate("test")+" on two facts and "+rate("extra")+" with one extra fact.",
  measurement:(r,metric)=>r[metric],
  headers:["All 16","Supported","Missing"],
  values:s=>[pct(s.all_correct),pct(s.supported),pct(s.missing)]
};

function example(){
  const facts=["blue",el("second").value];
  if(el("other").value==="empty")facts.push("empty");
  else facts.splice(1,0,el("other").value);
  const required=["blue","quiet"];
  if(el("order").value==="reverse")required.reverse();
  const names=new Map(), slots=["red","green","blue","quiet"];
  const display=[...facts,...required];
  const alias=display.map(d=>{
    if(d==="empty")return d;
    if(!names.has(d))names.set(d,slots[names.size]);
    return names.get(d);
  });
  const {width,svg}=plot("evidence-flow",222,"Original and renamed evidence slots and required properties");
  const absent=required.filter(k=>!facts.includes(k));
  const cell=width/3;
  const pad=Math.min(8,cell*.07);
  const rows=[["Evidence",display.slice(0,3)],["What the rule needs",display.slice(3)]];
  rows.forEach(([label,words],i)=>{
    const line=svg.append("g").attr("transform","translate(0,"+(8+i*107)+")");
    line.append("text").attr("class","title").attr("y",12).attr("x",3).text(label);
    words.forEach((word,j)=>{
      const n=i?j+3:j;
      const missing=i&&absent.includes(word);
      const accent=word==="empty"?"#98afc3":missing?"#ffa357":required.includes(word)?"#58e0bf":"#9fb6ff";
      const g=line.append("g").attr("transform","translate("+(j*cell+pad/2)+",25)");
      g.append("rect").attr("width",cell-pad).attr("height",61).attr("rx",8)
        .attr("fill",accent).attr("fill-opacity",.09).attr("stroke",accent);
      g.append("text").attr("x",(cell-pad)/2).attr("y",22).attr("class","title")
        .attr("text-anchor","middle").text(word);
      g.append("text").attr("x",(cell-pad)/2).attr("y",45).attr("text-anchor","middle")
        .style("fill",accent).text("→ "+alias[n]);
    });
  });
  el("example").textContent=(absent.length?"The rule cannot fire. The facts are missing “quiet”.":"Both properties are present. The first rule can fire.")+
    " The arrows show the aliases for this particular question.";
}
for(const key of ["second","other","order"])el(key).addEventListener("change",example);
el("reset").onclick=()=>{for(const id of ["second","other","order"])el(id).selectedIndex=0;example();};
window.addEventListener("resize",example);
example();
