"use strict";
const conditions={direct:"Answer only",worked:"Worked example",irrelevant:"Unrelated example"};
const color={python:"#67e2cf",rust:"#ffb47c"};
const plural={correct:"correct answers",parsed:"parsed answers",valid_steps:"outputs with valid steps",complete_proof:"complete verified derivations"};
let seeds, data, studies;
const key=(m,s,c,e)=>[m,s,c,e].join("-");
const denominator=()=>value("group")==="all"?64:32;
function selected(run){return value("group")==="all"?run:run.groups[value("group")];}
function rows(){
 const m=value("model"),metric=value("metric"),n=denominator();
 return Object.keys(conditions).flatMap(c=>engines.map(e=>{
   const samples=seeds.map(s=>100*selected(data.runs[key(m,s,c,e)])[metric]/n);
   return {condition:c,engine:e,samples,average:d3.mean(samples)};
 }));
}
function quality(){
 const series=rows(),m=value("model"), metric=value("metric");
 const small=el("quality-plot").clientWidth<600, h=small?420:335;
 const {width,svg}=plot("quality-plot",h,"Percent " + plural[metric]+" for Python and Rust across "+seeds.length+" training seeds");
 const left=small?7:200, right=width-(small?20:80),top=36, spacing=small?62:48;
 const x=d3.scaleLinear().domain([0,100]).range([left,right]);
 [0,25,50,75,100].forEach(v=>{
   svg.append("line").attr("class","axis").attr("x1",x(v)).attr("x2",x(v)).attr("y1",top).attr("y2",top+6*spacing);
   label(svg,x(v),18,v+"%",v===0?"start":v===100?"end":"middle","#abc1d3");
 });
 series.forEach((r,i)=>{
   const y=top+i*spacing+(small?22:15),tone=color[r.engine];
   label(svg,small?left:0,small?y-11:y+5,conditions[r.condition]+" · "+nameOf(r.engine),"start",tone).attr("class","caption");
   svg.append("rect").attr("x",x(0)).attr("y",y+4).attr("width",Math.max(0,x(r.average)-x(0))).attr("height",10).attr("rx",5).attr("fill",tone).attr("opacity",.72);
   r.samples.forEach((v,j)=>svg.append("circle").attr("cx",x(v)).attr("cy",y+9+[-6,0,6][j]).attr("r",3.5).attr("fill",tone).append("title").text("Seed "+seeds[j]+" · "+f(v)+"%"));
   label(svg,small?width-1:width-2,small?y-11:y+12,f(r.average)+"%","end",tone);
 });
 el("quality-note").textContent=modelName(m)+" · "+plural[metric]+" · "+denominator()+" questions per seed and runtime. No missing or unparseable answer is counted as correct.";
}
function switches(){
 const m=value("model"),old=value("baseline"),items=seeds.flatMap(s=>engines.map(e=>({seed:s,engine:e,...data.comparisons[[m,s,old,"to","worked",e].join("-")]})));
 const small=el("switch-plot").clientWidth<560,h=48+(small?50:42)*items.length,{width,svg}=plot("switch-plot",h,"Correct answers lost and gained when switching to the worked example");
 const center=small?width*.5:width*.59,limit=Math.max(1,...items.flatMap(r=>[r.lost,r.gained]));
 const x=d3.scaleLinear().domain([-limit,limit]).range([small?10:190,width-12]);
 const mid=x(0),top=36,spacing=small?50:42;
 label(svg,mid,17,"0","middle");label(svg,x(-limit),17,String(limit),"start","#ffaaa0");label(svg,x(limit),17,String(limit),"end","#85eadb");
 svg.append("line").attr("x1",mid).attr("x2",mid).attr("y1",top-8).attr("y2",top+spacing*items.length).attr("stroke","#a4c0d1");
 items.forEach((r,i)=>{
   const y=top+i*spacing+(small?15:8),caption="Seed "+r.seed+" · "+nameOf(r.engine);
   label(svg,small?2:0,small?y-4:y+11,caption,"start",color[r.engine]).attr("class","caption");
   svg.append("rect").attr("x",x(-r.lost)).attr("y",y+4).attr("width",mid-x(-r.lost)).attr("height",10).attr("rx",4).attr("fill","#ff9989");
   svg.append("rect").attr("x",mid).attr("y",y+4).attr("width",x(r.gained)-mid).attr("height",10).attr("rx",4).attr("fill","#67e2cf");
   label(svg,small?width-2:width-1,small?y-4:y+11,r.lost+" lost · "+r.gained+" gained","end");
 });
 table("compare-table",["Seed","Runtime","Lost","Gained","Changed outputs","Extra model calls"],items.map(r=>[r.seed,nameOf(r.engine),r.lost,r.gained,r.changed_outputs,r.extra_calls]));
}
function costs(){
 const m=value("model"),list=[];
 for(const s of seeds)for(const c of Object.keys(conditions))for(const e of engines){
   const r=data.runs[key(m,s,c,e)];list.push([s,conditions[c],nameOf(e),r.correct+" / "+r.n,r.parsed+" / "+r.n,r.complete_proof+" / "+r.n,
     f(r.batch_latency.p50),f(r.batch_latency.p95),f(r.batch_latency.p99),f(r.first_token.p50),f(r.cpu_ms/1000),f(r.wall_s),f(r.peak_rss_mib)]);
 }
 table("run-table",["Seed","Example","Runtime","Correct","Parsed","Valid derivations","Batch p50 ms","p95 ms","p99 ms","First token p50 ms","CPU seconds","Worker seconds","Peak RSS MiB"],list);
}
function redraw(){
 data=studies.get(value("study"));
 seeds=data.metadata.settings.training_seeds;
 const meta=data.metadata,cfg=meta.settings,runs=Object.values(data.runs);
 cards("totals",[["64","questions per checkpoint"],[String(seeds.length),"training seeds per model"],[String(runs.length),"fresh workers"],[time(data.total_worker_s),"total worker time"],[count(d3.sum(runs,r=>r.output_tokens)),"output tokens including repeats"],[count(d3.sum(runs,r=>r.input_tokens)),"input tokens including repeats"]]);
 el("seed-caption").textContent="Dots show "+seeds.length+" training "+(seeds.length===1?"seed":"seeds");
 el("budget-note").textContent=meta.input_tokens+" input tokens and "+meta.output_tokens+" generated tokens per request · "+cfg.batch+" requests per batch · 3 warmup batches · "+count(runs.length)+" fresh workers. Each question is one model call.";
 el("fit-note").textContent="The common padded prompt takes "+meta.input_tokens+" positions. With "+meta.output_tokens+" output positions, "+meta.fit_32_matched+" of 64 matched questions fit a 32-position context and "+meta.fit_256_matched+" fit a 256-position context. No question was truncated.";
 el("configuration").textContent=JSON.stringify(meta,null,2);
 for(const [id,file] of [["json-link","report.json"],["csv-link","runs.csv"],["outcomes-link","outcomes.jsonl"],["observations-link","observations.jsonl"]])el(id).href="studies/"+value("study")+"/"+file;
 quality();switches();costs();
 const q=new URLSearchParams(["study","model","metric","group","baseline"].map(k=>[k,value(k)]));
 el("view-link").href="?"+q+"#quality";
}
async function initialize(){
 const loaded=await Promise.all(["prompt-001","prompt-002"].map(id=>record("studies/"+id+"/report.json")));
 studies=new Map(loaded.map((r,i)=>[["prompt-001","prompt-002"][i],r]));
 for(const r of loaded){
   const cfg=r.metadata.settings;
   if(Object.keys(r.runs).length!==cfg.models.length*cfg.training_seeds.length*cfg.conditions.length*2||cfg.questions_per_group!==32||r.metadata.input_tokens<1)throw Error("Incomplete study");
 }
 const params=new URLSearchParams(location.search);
 for(const id of ["study","model","metric","group","baseline"])if([...el(id).options].some(o=>o.value===params.get(id)))el(id).value=params.get(id);
 connectReview(redraw);
}
initialize().catch(studyError);
