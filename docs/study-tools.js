"use strict";
const el=id=>document.getElementById(id);
const colors=["#ffac6b","#59e3c2"], lineColors=["#69bdff","#eab65e","#d7a1ff"];
const engines=["python","rust"], nameOf=b=>b==="python"?"Python":"Rust";
const count=d3.format(",d"), f=d3.format(".2f"), loss=d3.format(".3f"), delta=d3.format("+.2f");
const pct=v=>f(v)+"%";
function time(s){
  const n=Math.round(s);
  return (n>=3600?Math.floor(n/3600)+"h ":"")+Math.floor(n%3600/60)+"m "+String(n%60).padStart(2,"0")+"s";
}
function table(id,head,rows){
  el(id).replaceChildren();
  const t=d3.select("#"+id).append("table");
  t.append("thead").append("tr").selectAll("th").data(head).join("th").attr("scope","col").text(d=>d);
  const body=t.append("tbody");
  for(const row of rows){
    const tr=body.append("tr");
    row.forEach((v,i)=>{
      const c=tr.append(i?"td":"th");
      if(!i)c.attr("scope","row");
      if(v instanceof Node)c.node().append(v);
      else c.text(v);
    });
  }
}
function plot(id,height,title){
  const width=Math.max(230,el(id).clientWidth);
  el(id).replaceChildren();
  const svg=d3.select("#"+id).append("svg").attr("role","img").attr("aria-label",title)
    .attr("viewBox",[0,0,width,height]);
  return {width,svg};
}

// Accept only known options from shared links, including links from the playground.
function connectStudyControls(ids, render) {
  const params=new URLSearchParams(location.search);
  for(const id of ids) {
    const select=el(id), value=params.get(id);
    if([...select.options].some(choice=>choice.value===value))select.value=value;
    select.addEventListener("change",()=>{
      const url=new URL(location.href);
      for(const key of ids)url.searchParams.set(key,el(key).value);
      history.replaceState(null,"",url);
      render();
    });
  }
  render();
  const jump=document.getElementById(location.hash.slice(1));
  if(jump)requestAnimationFrame(()=>jump.scrollIntoView());
}
