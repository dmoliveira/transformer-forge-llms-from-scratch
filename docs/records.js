"use strict";

let data,keys;
const pos=()=>+value("offset-slider");
const pieces=[0,6,13,24,33,38],toyWidth=9;
const complete=start=>d3.range(5).filter(i=>pieces[i]>=start&&pieces[i+1]<=start+toyWidth);
const nearest=start=>d3.least(d3.range(30).filter(i=>complete(i).length),i=>Math.abs(i-start));
const letter=i=>"ABCDE"[i];

function toy(){
  const start=pos(),contained=complete(start),best=nearest(start);
  el("offset").textContent=start;
  const {width,svg}=plot("toy",129,"Nine token IDs starting at position "+start+". "+(contained.length?"Complete record "+letter(contained[0]):"No complete record."));
  const stride=(width-6)/38,x=i=>3+stride*i;
  const highlight=contained.length?"#7cf5c5":"#ffb374";
  for(let i=0;i<5;i++){
    const [from,to]=pieces.slice(i,i+2);
    const color=["#79c3ff","#bda5ff","#e2ba7a","#72d9cc","#ea9bb6"][i];
    label(svg,(x(from)+x(to))/2,18,letter(i)+" · "+(to-from),"middle",color).attr("font-weight","bold");
    for(let j=from;j<to;j++){
      svg.append("rect").attr("x",x(j)+1).attr("y",41).attr("rx",Math.min(2,stride/6)).attr("width",stride-2).attr("height",40)
        .attr("stroke",j===to-1?color:"none").attr("stroke-width",1.5)
        .attr("fill",j===to-1?"#0f1a26":color).attr("opacity",j>=start&&j<start+toyWidth?1:.56);
    }
  }
  svg.append("rect").attr("x",x(start)).attr("y",32).attr("width",stride*toyWidth).attr("height",58).attr("rx",5)
    .attr("fill",highlight).attr("fill-opacity",.08).attr("stroke",highlight).attr("stroke-width",2.4);
  const mid=x(start+toyWidth/2);
  label(svg,Math.max(52,Math.min(width-52,mid)),113,"IDs "+start+"–"+(start+8),"middle",highlight);
  el("where").textContent=contained.length?"Record "+letter(contained[0])+" fits, including its end marker. This start stays unchanged.":
    "No whole record fits here. Move "+Math.abs(best-start)+" positions "+(best>start?"right":"left")+" to include record "+letter(complete(best)[0])+".";
  el("align").disabled=start===best;
}
function stats(policy,stream,selected="all"){
  const trials=data.settings.seeds.filter(s=>selected==="all"||Number(selected)===s);
  const items=trials.map(s=>data.plans[policy+"-"+s]).map(p=>stream?p.streams[stream]:p.tasks);
  return Object.fromEntries(Object.keys(items[0]).map(k=>[k,k==="max_shift"?d3.max(items,r=>r[k]):d3.sum(items,r=>r[k])]));
}
function hero(){
  const svg=d3.select("#task-cells").append("svg").attr("class","pulse").attr("viewBox",[0,0,340,218]).attr("role","img")
    .attr("aria-label","With a complete record, balanced 45 of 84, aligned 84 of 84.");
  ["balanced","whole"].forEach((policy,i)=>{
    const n=stats(policy,null),tone=pairedTones[i],y=18+112*i;
    label(svg,4,y,i?"Whole record":"Balanced","start",tone).attr("font-size",15).attr("font-weight","bold");
    label(svg,336,y,n.with_record+" / "+n.windows,"end","#fff").attr("font-weight",620).attr("font-size",15);
    for(let k=0;k<n.windows;k++){
      const lit=k<n.with_record;
      svg.append("rect").attr("x",4+(k%21)*16).attr("y",y+11+Math.floor(k/21)*16)
        .attr("width",13).attr("height",13).attr("rx",3)
        .attr("fill",lit?tone:"#243a4c").attr("stroke",lit?"none":"#506479");
    }
  });
}
function fits(){
  const context=data.contexts[+value("context-index")],chosen=value("focus-stream");
  const result=data.profiles[chosen];
  const n=result.fit[context];
  el("context-count").textContent=count(context);
  el("context-index").setAttribute("aria-valuetext",count(context)+" targets");
  el("context-note").textContent=titles[chosen]+" · "+count(n)+" of "+count(result.records)+" terminated records fit in "+
    count(context+1)+" IDs ("+pct(100*n/result.records)+"). The median record contains "+count(result.median)+" IDs and p95 is "+count(result.p95)+".";
  const {svg,width}=plot("fit-bars",keys.length*41+4,"Proportion of records that fit "+context+" targets across 14 streams");
  for(const [i,k] of keys.entries()){
    const p=data.profiles[k],v=p.fit[context]/p.records,y=41*i;
    const tone=k===chosen?"#ffb473":data.target_streams.includes(k)?"#64ddc4":"#8ebdf6";
    label(svg,0,y+14,titles[k],"start",k===chosen?tone:"#e1edf7");
    label(svg,width-1,y+14,pct(100*v),"end",tone);
    for(const [w,c] of [[width,"#26394c"],[width*v,tone]]){
      svg.append("rect").attr("y",y+21).attr("height",9).attr("width",w).attr("rx",4).attr("fill",c);
    }
    svg.append("rect").attr("y",y).attr("height",40).attr("width",width).attr("fill","transparent")
      .style("cursor","pointer").on("click",()=>{el("focus-stream").value=k;fits()})
      .append("title").text(titles[k]+" · "+count(p.fit[context])+" of "+count(p.records));
  }
}
function heat(){
  const rows=keys.map(k=>{
    const v=data.profiles[k],a=data.contexts.map(n=>v.fit[n]/v.records);
    return [titles[k],count(v.records),count(v.median),count(v.p95),...a.map(p=>pct(100*p))];
  });
  table("fit-table",["Packed stream","Records","Median","p95",...data.contexts.map(count)],rows);
  const color=d3.scaleLinear([0,.5,1],["#1b273c","#3d72a0","#60e4c2"]);
  d3.selectAll("#fit-table tbody tr").each(function(_,j){
    const stats=data.profiles[keys[j]];
    data.contexts.forEach((n,i)=>{
      const v=stats.fit[n]/stats.records;
      d3.select(this.children[4+i]).style("color",v>.61?"#071423":"#f2f7ff")
        .style("background",color(v)).style("border","2px solid #090e14").style("font-weight","600")
        .attr("title",count(stats.fit[n])+" of "+count(stats.records));
    });
  });
}
function effect(){
  const seed=value("plan-seed"),a=stats("balanced",null,seed),b=stats("whole",null,seed);
  cards("record-totals",[[a.with_record+" → "+b.with_record,"Windows with complete records"],
    [a.complete+" → "+b.complete,"Complete records seen"],[count(b.moved),"Window starts moved"],
    [count(56*(seed==="all"?3:1)-b.moved),"Windows left in place"]]);
  table("record-table",["Task stream","Windows","With record · before","After","Records · before","After","Moved","Largest shift in IDs"],
    data.target_streams.map(k=>{
      const old=stats("balanced",k,seed),fresh=stats("whole",k,seed);
      return [titles[k],old.windows,old.with_record,fresh.with_record,old.complete,fresh.complete,fresh.moved,count(fresh.max_shift)];
    }));
}
async function init(){
  data=await record("studies/coverage-001/report.json");
  keys=Object.keys(data.profiles);
  if(keys.length!==14||data.contexts.length!==9||stats("whole",null).with_record!==84)throw Error("Incomplete window inventory");
  for(const k of keys)el("focus-stream").add(new Option(titles[k],k));
  el("focus-stream").value="openmath";
  el("align").addEventListener("click",()=>{el("offset-slider").value=nearest(pos());toy()});
  el("offset-slider").addEventListener("input",toy);
  el("context-index").addEventListener("input",fits);
  hero();heat();
  connectReview(()=>{toy();fits();effect()});
}
init().catch(studyError);
