"use strict";

(()=>{
  const el=id=>document.getElementById(id);
  const list=[...document.querySelectorAll("#finding-list article")];
  const buttons=[...document.querySelectorAll(".finding-switch button")];
  const topic=el("note-topic"), study=el("note-study"), query=el("search-notes");
  const params=new URL(location.href).searchParams;
  let kind=params.get("status");
  if(!buttons.some(b=>b.dataset.filter===kind))kind="all";
  if([...study.options].some(o=>o.value===params.get("study")))study.value=params.get("study");
  if([...topic.options].some(o=>o.value===params.get("topic")))topic.value=params.get("topic");
  const terms=new Map(list.map(entry=>[entry,[entry.textContent,entry.dataset.studies].join(" ").toLowerCase()]));
  const data=JSON.parse(el("note-data").textContent);
  const save=(type)=>{
    const visible=new Set(list.filter(item=>!item.hidden).map(item=>item.id));
    const include=entry=>visible.has("note-"+entry.id);
    const entries=data.entries.filter(include);
    if(!entries.length)return;
    const relevant=new Set(entries.flatMap(entry=>entry.studies));
    const reports=Object.fromEntries(Object.entries(data.reports).filter(([k])=>relevant.has(k)));
    const csv=type==="csv";
    const body=csv?data.header+data.csv.filter((row,i)=>include(data.entries[i])).join(""):
      JSON.stringify({version:data.version,reports,entries},null,2)+"\n";
    const file=new Blob([body],{type:(csv?"text/csv":"application/json")+";charset=utf-8"});
    const url=URL.createObjectURL(file);
    const link=document.createElement("a");
    link.href=url;
    link.download="forge-lessons-"+entries.length+"."+type;
    document.body.append(link);
    link.click();link.remove();
    setTimeout(()=>URL.revokeObjectURL(url),15000);
  };
  for(const type of ["csv","json"])el("save-"+type).addEventListener("click",()=>save(type));
  const render=(sync=true)=>{
    const words=query.value.trim().toLowerCase().split(/\s+/);
    const matches=list.filter(item=>
      (!topic.value||item.dataset.topic===topic.value)&&
      (!study.value||item.dataset.studies.split(" ").includes(study.value))&&
      words.every(word=>terms.get(item).includes(word)));
    for(const button of buttons){
      const filter=button.dataset.filter;
      button.setAttribute("aria-pressed",String(filter===kind));
      button.querySelector("b").textContent=matches.filter(x=>filter==="all"||x.dataset.status===filter).length;
    }
    let shown=0;
    for(const note of list){
      note.hidden=!matches.includes(note)||(kind!=="all"&&note.dataset.status!==kind);
      if(!note.hidden)shown++;
    }
    el("save-csv").disabled=el("save-json").disabled=!shown;
    el("match-count").textContent=shown?"Showing "+shown+" of "+list.length+" entries":"No entries match. Clear a filter or try another term.";
    // Keep free-text searches in the local page. Only categorical filters are shared.
    if(sync&&location.protocol!=="file:"){
      const url=new URL(location.href);
      url.hash="";
      for(const [k,v] of Object.entries({study:study.value,topic:topic.value,status:kind==="all"?"":kind})){
        if(v)url.searchParams.set(k,v);else url.searchParams.delete(k);
      }
      history.replaceState(null,"",url);
    }
  };
  function clear(){
    kind="all";
    topic.value=study.value=query.value="";
  }
  function target(){
    const item=el(location.hash.slice(1));
    if(!list.includes(item))return;
    if(item.hidden){clear();render(false)}
    item.scrollIntoView({block:"start",behavior:"instant"});
  }
  for(const b of buttons)b.addEventListener("click",()=>{kind=b.dataset.filter;render()});
  el("clear-notes").addEventListener("click",()=>{clear();render();query.focus()});
  for(const node of [query,topic,study])node.addEventListener("input",()=>render());
  el("filters").hidden=false;
  render(false);
  window.addEventListener("hashchange",target);
  target();
})();
