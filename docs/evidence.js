"use strict";

const titles={
  tinystories:"TinyStories",wiki:"Wikipedia",books:"English-PD",edu:"FineWeb-Edu",
  openbooks:"Extra English-PD",pg19:"PG-19",finemath:"FineMath 4+",openmath:"OpenMathInstruct-2",
  gsm8k:"GSM8K",synlogic:"SynLogic",arc_easy:"ARC Easy",arc_hard:"ARC Challenge",
  ruletaker:"RuleTaker",proofs:"Derived steps"
};
const shift=d3.format("+.4f"), precise=d3.format(".5f");
const pairedTones=["#bca1ff","#65dfcb"];
const modelName=x=>x==="gpt1"?"GPT-1":"GPT-2";
const fmtTime=n=>n>=60?time(n):f(n)+"s";
const value=id=>el(id).value;
const nativeLink=(url,text)=>{
  const a=document.createElement("a");
  a.href=url;a.textContent=text;return a;
};
const label=(svg,x,y,text,anchor="start",color="#deedfb")=>
  svg.append("text").attr("x",x).attr("y",y).attr("text-anchor",anchor).attr("fill",color).text(text);
function cards(id,items){
  el(id).replaceChildren();
  const group=d3.select("#"+id).selectAll("div").data(items).join("div");
  group.append("strong").text(r=>r[0]);
  group.append("small").text(r=>r[1]);
}
let inlineStudies;
async function record(path){
  const local=el("study-data");
  if(local){
    const doc=inlineStudies??=JSON.parse(local.textContent);
    if(Object.hasOwn(doc,path))return doc[path];
  }
  const r=await fetch(path);
  if(!r.ok)throw Error("Could not load "+path);
  return (path.endsWith(".csv")||path.endsWith(".jsonl"))?r.text():r.json();
}
function studyError(error){
  el("progress").hidden=false;
  el("progress").textContent="Could not load the measurements. Refresh the page or open the linked JSON files below.";
  console.error(error);
}
function connectReview(draw){
  el("progress").hidden=true;el("ready").hidden=false;
  document.querySelectorAll("select").forEach(s=>s.addEventListener("change",draw));
  let frame;
  window.addEventListener("resize",()=>{cancelAnimationFrame(frame);frame=requestAnimationFrame(draw)});
  draw();
}
function gridAxis(svg,x,y,h,width){
  svg.append("g").attr("transform","translate(0,"+y+")")
    .call(d3.axisTop(x).ticks(width<410?3:6).tickSize(-h).tickPadding(7));
}
function pinsLegend(id,labels){
  d3.select("#"+id).selectAll("span").data(labels).join("span")
    .style("color",(_,i)=>pairedTones[i]).text((s,i)=>(i?"● ":"◆ ")+s);
}
function pin(svg,x,y,i){
  svg.append("path").attr("transform","translate("+x+","+y+")")
    .attr("fill",pairedTones[i]).attr("stroke","#121c29").attr("stroke-width",1.2)
    .attr("d",d3.symbol(i?d3.symbolCircle:d3.symbolDiamond,64)());
}
