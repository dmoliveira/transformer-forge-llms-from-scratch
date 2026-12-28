"use strict";
const arms=["arithmetic","mixed","language"];
const armNames={arithmetic:"Arithmetic only",mixed:"50/50 mix",language:"Language only",parent:"Parent"};
const armColors={arithmetic:"#ffb47c",mixed:"#65e1ce",language:"#bba7ff",parent:"#b6c6d9"};
const shortTitles={tinystories:"TinyStories",wiki:"Wikipedia",books:"English-PD",edu:"FineWeb-Edu",gsm8k:"GSM8K",
 arc_easy:"ARC Easy",arc_hard:"ARC Challenge",synlogic:"SynLogic",finemath:"FineMath 4+",pg19:"PG-19",
 openmath:"OpenMath",openbooks:"Extra books"};
let report,trainingRows;
const run=(arm,engine=value("engine"))=>report.generation[
 arm==="parent"?[value("model"),"parent","direct",engine].join("-"):
 [value("model"),value("seed"),arm,value("trainer"),"direct",engine].join("-")];
const languageRun=(arm,engine=value("engine"))=>report.language[
 [value("model"),value("seed"),arm,value("trainer"),"language",engine].join("-")];
const comp=(arm,engine=value("engine"))=>report.comparisons[
 [value("model"),value("seed"),arm,value("trainer"),"direct",engine,value("bank"),"vs","arithmetic"].join("-")];
function answers(){
 const bank=value("bank"),metric=value("metric"),values=["parent",...arms].map(arm=>({arm,...run(arm),score:run(arm).splits[bank]}));
 const small=el("quality-plot").clientWidth<600,{width,svg}=plot("quality-plot",small?272:220,"Correct or parseable answers out of 64 for each training arm");
 const left=small?6:165,right=width-(small?20:78),top=36,spacing=small?55:43;
 const limit=Math.min(64,Math.max(4,...values.map(r=>r.score[metric]+1)));
 const x=d3.scaleLinear().domain([0,limit]).range([left,right]);
 x.ticks(4).filter(Number.isInteger).forEach(v=>{
  svg.append("line").attr("class","axis").attr("x1",x(v)).attr("x2",x(v)).attr("y1",top).attr("y2",top+spacing*4);
  label(svg,x(v),17,String(v),v===0?"start":"middle","#adc2d2");
 });
 values.forEach((r,i)=>{
  const y=top+i*spacing+(small?20:11);
  label(svg,small?left:0,small?y-7:y+10,armNames[r.arm],"start",armColors[r.arm]).attr("class","caption");
  svg.append("rect").attr("x",x(0)).attr("y",y+1).attr("width",Math.max(0,x(r.score[metric])-x(0))).attr("height",12).attr("rx",5).attr("fill",armColors[r.arm]).append("title").text(armNames[r.arm]+": "+r.score[metric]+" of 64");
  label(svg,width-2,small?y-7:y+12,r.score[metric]+" / 64","end");
 });
 const rows=["parent",...arms].flatMap(arm=>engines.map(engine=>{
  const item=run(arm,engine),q=item.splits[bank],change=arm==="parent"?null:comp(arm,engine);
  return [armNames[arm],nameOf(engine),q.correct,q.parsed,change?change.lost:"—",change?change.gained:"—",
   f(item.latency.p50),f(item.latency.p95),f(item.latency.p99),f(item.output_tokens_per_s),
   f(item.cpu_ms/1000),f(item.wall_s),f(item.peak_rss_mib)];
 }));
 table("quality-table",["Arm","Runtime","Correct","Parsed","Lost vs arithmetic","Gained vs arithmetic","Batch p50 ms","p95 ms","p99 ms","Output tokens/s","CPU s","Worker s","Peak RSS MiB"],rows);
 const c=report.constant_baseline;
 el("constant-note").textContent="Post-hoc constant check · A fixed answer chosen from the unique training-pair pool scored "+
  c.splits.repeated.correct+" / 64 on the repeated bank and "+c.splits.fresh.correct+
  " / 64 on the fresh bank, with zero model calls. The rule did not use test answers.";
}
function sources(){
 const basis=value("basis"),values=arms.map(a=>({arm:a,...languageRun(a)})),names=values[0].sources.map(s=>s.source);
 const small=el("source-plot").clientWidth<600,spacing=small?40:35,top=44,h=top+spacing*names.length+8;
 const {width,svg}=plot("source-plot",h,"Loss change by source and rehearsal share");
 const left=small?102:175,right=width-5,cell=(right-left)/3;
 const amount=(r)=>basis==="parent"?r.delta:r.vs_arithmetic_loss;
 const maximum=Math.max(.05,...values.flatMap(v=>v.sources.map(s=>Math.abs(amount(s)))));
 const color=d3.scaleLinear().domain([-maximum,0,maximum]).range(["#54cdbd","#223748","#f39680"]).clamp(true);
 const fmt=d3.format("+.2f");
 ["Math","50/50","Text"].forEach((name,i)=>label(svg,left+cell*(i+.5),20,name,"middle",armColors[arms[i]]));
 names.forEach((name,i)=>{
  const y=top+i*spacing;
  label(svg,0,y+19,small?shortTitles[name]:titles[name],"start").attr("class","caption");
  values.forEach((v,j)=>{
   const row=v.sources[i],change=amount(row),x=left+j*cell;
   svg.append("rect").attr("x",x+2).attr("y",y+1).attr("width",Math.max(4,cell-4)).attr("height",27).attr("rx",5).attr("fill",color(change))
    .append("title").text(titles[name]+" · "+armNames[v.arm]+" · "+fmt(change)+" nats");
   label(svg,x+cell/2,y+19,fmt(change),"middle",Math.abs(change)>maximum*.42?"#0d1a20":"#edf5fa");
  });
 });
 el("language-summary").textContent="Equal-source mean loss change versus "+(basis==="parent"?"the original parent":"arithmetic-only practice")+
  ": "+values.map(v=>armNames[v.arm]+" "+d3.format("+.4f")(basis==="parent"?v.delta:v.vs_arithmetic_loss)).join(" · ")+" nats per target.";
 const rows=names.map((name,i)=>[titles[name],...values.map(v=>d3.format("+.5f")(amount(v.sources[i])))]);
 table("source-table",["Source","Arithmetic change","Mixed change","Language change"],rows);
}
function training(){
 const model=value("model"),seed=value("seed"),small=el("loss-plot").clientWidth<540;
 const {width,svg}=plot("loss-plot",320,"Training and arithmetic-validation loss for both implementations");
 const left=small?45:60,right=width-16,top=22,bottom=274,series=[];
 for(const arm of arms)for(const engine of engines){
  const key=[model,seed,arm,engine].join("-"),all=trainingRows.filter(r=>r.run===key),rows=all.filter(r=>Object.hasOwn(r,"train_loss"));
  const rolling=rows.filter((_,i)=>i%20===19||i===rows.length-1).map(v=>({step:v.step,loss:d3.mean(rows.slice(Math.max(0,v.step-20),v.step),q=>q.train_loss)}));
  series.push({arm,engine,rolling,validation:all.filter(r=>Object.hasOwn(r,"val_loss"))});
 }
 const numbers=series.flatMap(x=>[...x.rolling.map(r=>r.loss),...x.validation.map(r=>r.val_loss)]);
 const x=d3.scaleLinear().domain([0,800]).range([left,right]),y=d3.scaleLinear().domain([Math.max(0,d3.min(numbers)-.2),d3.max(numbers)+.2]).nice().range([bottom,top]);
 svg.append("g").attr("transform","translate(0,"+bottom+")").call(d3.axisBottom(x).ticks(small?4:8));
 svg.append("g").attr("transform","translate("+left+",0)").call(d3.axisLeft(y).ticks(5));
 label(svg,right,310,"updates","end","#b5cad9");label(svg,left,12,"loss · nats","start","#b5cad9");
 for(const s of series){
  svg.append("path").datum(s.rolling).attr("class","train-line").attr("stroke",armColors[s.arm]).attr("stroke-dasharray",s.engine==="rust"?"5 3":null)
   .attr("d",d3.line().x(r=>x(r.step)).y(r=>y(r.loss)));
  for(const r of s.validation)svg.append("circle").attr("cx",x(r.step)).attr("cy",y(r.val_loss)).attr("r",s.engine==="rust"?5.5:3)
   .attr("fill",s.engine==="rust"?"none":"#101b27").attr("stroke",armColors[s.arm]).attr("stroke-width",2)
   .append("title").text(armNames[s.arm]+" · "+nameOf(s.engine)+" · step "+r.step+" · "+r.val_loss.toFixed(4));
 }
 const rows=arms.flatMap(arm=>engines.map(engine=>{
  const r=report.training[[model,seed,arm,engine].join("-")];
  return [armNames[arm],nameOf(engine),r.steps,f(r.first_train_loss),f(r.final_train_loss),
   f(r.validation[0].val_loss),f(r.validation.at(-1).val_loss),f(r.update_latency.p50),f(r.update_latency.p95),
   f(r.update_latency.p99),f(r.supervised_targets_per_s),f(r.wall_s),f(r.peak_rss_mib)];
 }));
 table("training-table",["Arm","Trainer","Updates","First train loss","Final train loss","Initial arithmetic validation",
  "Final arithmetic validation","Update p50 ms","p95 ms","p99 ms","Targets/s","Worker s","Peak RSS MiB"],rows);
}
function exposure(){
 const arm=value("exposure"),plan=report.metadata.plans[value("seed")].arms[arm],palette=d3.schemeTableau10.concat(["#87c8f3","#f3a1b1","#c2d976"]);
 const rows=[{name:"Arithmetic answers",count:plan.arithmetic_targets,color:armColors.arithmetic},
  ...Object.entries(plan.language_by_source).map(([key,count],i)=>({name:titles[key],count,color:palette[i%palette.length]}))].filter(r=>r.count>0);
 const {width,svg}=plot("exposure-plot",270,"Training target share by source"),radius=Math.min(104,width/2-10),center=width/2;
 const pie=d3.pie().sort(null).value(r=>r.count),arc=d3.arc().innerRadius(radius*.58).outerRadius(radius);
 const g=svg.append("g").attr("transform","translate("+center+",130)");
 g.selectAll("path").data(pie(rows)).join("path").attr("d",arc).attr("fill",r=>r.data.color).attr("stroke","#101b27").attr("stroke-width",1)
  .append("title").text(r=>r.data.name+": "+r.data.count+" targets");
 label(svg,center,128,"6,400","middle").attr("font-size",19).attr("font-weight",700);
 label(svg,center,148,"targets","middle","#b5cad9");
 table("exposure-table",["Source","Targets","Share"],rows.map(r=>[r.name,r.count,(100*r.count/6400).toFixed(1)+"%"]));
}
function selection(){
 const rows=[];
 for(const model of ["gpt1","gpt2"]){
  const selected=report.selection.selected[model];
  for(const seed of ["73","137"])rows.push([model==="gpt1"?"GPT-1 Mini":"GPT-2 Mini",seed,
   selected.candidate_loss[seed].toFixed(5),String(selected.seed)===seed?"Selected":"—"]);
 }
 table("selection-table",["Model","Data-order seed","Mean language-validation loss","Publication"],rows);
}
function redraw(){
 answers();sources();training();exposure();selection();
 el("view-link").href="?"+new URLSearchParams(["model","seed","trainer","engine","bank","metric","basis","exposure"].map(k=>[k,value(k)]))+"#answers";
}
async function initialize(){
 const [data,trace]=await Promise.all([record("studies/rehearsal-001/report.json"),record("studies/rehearsal-001/training.jsonl")]);
 report=data;trainingRows=trace.trim().split(/\r?\n/).map(JSON.parse);
 if(Object.keys(data.training).length!==24||Object.keys(data.generation).length!==52||Object.keys(data.language).length!==48||
    Object.keys(data.validation).length!==20||trainingRows.length!==19320)throw Error("Incomplete rehearsal study");
 const total=data.total_training_worker_s+data.total_evaluation_worker_s+data.total_validation_worker_s;
 cards("totals",[["19,200","optimizer updates"],["24","training workers"],["2","data-order seeds"],["128","questions per run"],
  [time(total),"total worker time"],[time(data.total_training_worker_s),"training worker time"],["12","language sources"]]);
 el("configuration").textContent=JSON.stringify(data.metadata,null,2);
 const query=new URLSearchParams(location.search);for(const id of ["model","seed","trainer","engine","bank","metric","basis","exposure"])
  if([...el(id).options].some(o=>o.value===query.get(id)))el(id).value=query.get(id);
 connectReview(redraw);
}
initialize().catch(studyError);
