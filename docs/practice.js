"use strict";
const conditions={direct:"Answer only",worked:"Worked example",irrelevant:"Unrelated example"};
const trainerColor={python:"#67e2cf",rust:"#ffb47c"};
let experiment,trainingRows;
const generation=(m,t,c,e)=>experiment.generation[[m,t,c,e].join("-")];
function answers(){
 const m=value("model"),trainer=value("trainer"),items=Object.keys(conditions).flatMap(c=>engines.map(e=>({condition:c,engine:e,...generation(m,trainer,c,e)})));
 const small=el("answer-plot").clientWidth<600,h=small?420:338,{width,svg}=plot("answer-plot",h,"Correct answers out of 64 before and after practice");
 const left=small?5:205,right=width-(small?20:80),top=38,spacing=small?61:48;
 const limit=Math.min(64,Math.max(4,...items.map(r=>r.correct+1)));
 const x=d3.scaleLinear().domain([0,limit]).range([left,right]);
 x.ticks(4).filter(Number.isInteger).forEach(v=>{
  svg.append("line").attr("class","axis").attr("x1",x(v)).attr("x2",x(v)).attr("y1",top).attr("y2",top+spacing*6);
  label(svg,x(v),17,String(v),v===0?"start":v===limit?"end":"middle","#abc1d3");
 });
 items.forEach((r,i)=>{
  const y=top+i*spacing+(small?22:15),name=conditions[r.condition]+" · "+nameOf(r.engine);
  label(svg,small?left:0,small?y-11:y+5,name,"start",trainerColor[r.engine]).attr("class","caption");
  svg.append("rect").attr("x",x(0)).attr("y",y+1).attr("width",x(r.correct)-x(0)).attr("height",12).attr("rx",5).attr("fill","#67e2cf").attr("opacity",.76);
  svg.append("circle").attr("cx",x(r.baseline_correct)).attr("cy",y+7).attr("r",4).attr("fill","#b6c6d9").append("title").text("Parent · "+r.baseline_correct+" correct");
  label(svg,width-2,small?y-11:y+12,r.correct+" / 64","end");
 });
 table("answer-table",["Example","Runtime","Parent correct","After correct","Lost","Gained","Parsed","Valid derivations","Batch p50 ms","p95 ms","p99 ms","Output tokens/s","CPU s","Worker s","Peak RSS MiB"],items.map(r=>[
  conditions[r.condition],nameOf(r.engine),r.baseline_correct,r.correct,r.changes.lost,r.changes.gained,r.parsed,r.complete_proof,
  f(r.latency.p50),f(r.latency.p95),f(r.latency.p99),f(r.output_tokens_per_s),f(r.cpu_ms/1000),f(r.wall_s),f(r.peak_rss_mib)]));
 const changes=engines.map(e=>({engine:e,...experiment.prompt_changes[[m,trainer,"direct","to","worked",e].join("-")]}));
 table("prompt-switch-table",["Runtime","Correct lost","Correct gained","Changed outputs","Extra calls"],changes.map(r=>[nameOf(r.engine),r.lost,r.gained,r.changed_outputs,r.extra_calls]));
}
function curves(){
 const model=value("model"),small=el("training-plot").clientWidth<540,{width,svg}=plot("training-plot",320,"Smoothed training loss and validation loss over 800 updates");
 const left=small?45:60,right=width-16,top=22,bottom=274;
 const all=trainingRows.filter(r=>r.run.startsWith(model+"-"));
 const rolling=engines.map(e=>{
  const rows=all.filter(r=>r.run===model+"-"+e&&Object.hasOwn(r,"train_loss"));
  return {engine:e,rows:rows.filter((_,i)=>i%20===19||i===rows.length-1).map((v,_,a)=>{
   const start=Math.max(0,v.step-20),part=rows.slice(start,v.step);
   return {step:v.step,loss:d3.mean(part,r=>r.train_loss)};
  })};
 });
 const validation=all.filter(r=>Object.hasOwn(r,"val_loss"));
 const max=d3.max([...rolling.flatMap(x=>x.rows.map(r=>r.loss)),...validation.map(r=>r.val_loss)]),min=d3.min([...rolling.flatMap(x=>x.rows.map(r=>r.loss)),...validation.map(r=>r.val_loss)]);
 const x=d3.scaleLinear().domain([0,800]).range([left,right]),y=d3.scaleLinear().domain([Math.max(0,min-.2),max+.2]).nice().range([bottom,top]);
 svg.append("g").attr("transform","translate(0,"+bottom+")").call(d3.axisBottom(x).ticks(small?4:8));
 svg.append("g").attr("transform","translate("+left+",0)").call(d3.axisLeft(y).ticks(5));
 label(svg,right,310,"updates","end","#b5cad9");label(svg,left,12,"loss · nats","start","#b5cad9");
 for(const line of rolling){
  svg.append("path").datum(line.rows).attr("class","train-line").attr("stroke",trainerColor[line.engine]).attr("stroke-dasharray",line.engine==="rust"?"5 3":null).attr("d",d3.line().x(r=>x(r.step)).y(r=>y(r.loss)));
  for(const r of validation.filter(v=>v.run===model+"-"+line.engine))svg.append("circle").attr("cx",x(r.step)).attr("cy",y(r.val_loss)).attr("r",line.engine==="rust"?5.5:3).attr("fill",line.engine==="rust"?"none":"#101b27").attr("stroke",trainerColor[line.engine]).attr("stroke-width",2).append("title").text(nameOf(line.engine)+" · step "+r.step+" · validation "+r.val_loss.toFixed(4));
 }
 const rows=engines.map(e=>({engine:e,...experiment.training[model+"-"+e]}));
 table("training-table",["Trainer","Updates","First train loss","Final train loss","Initial validation","Final validation","Update p50 ms","p95 ms","p99 ms","Supervised targets/s","Worker s","Peak RSS MiB"],rows.map(r=>[
  nameOf(r.engine),r.steps,f(r.first_train_loss),f(r.final_train_loss),f(r.validation[0].val_loss),f(r.validation.at(-1).val_loss),
  f(r.update_latency.p50),f(r.update_latency.p95),f(r.update_latency.p99),f(r.supervised_targets_per_s),f(r.wall_s),f(r.peak_rss_mib)]));
}
function language(){
 const key=[value("model"),value("trainer"),"language",value("engine")].join("-"),r=experiment.language[key];
 el("language-summary").textContent="Equal-source mean loss "+r.baseline_loss.toFixed(4)+" → "+r.loss.toFixed(4)+" nats per target ("+d3.format("+.4f")(r.delta)+").";
 const small=el("language-plot").clientWidth<600,spacing=small?47:31,top=38,h=top+r.sources.length*spacing+12,{width,svg}=plot("language-plot",h,"Change in held-out language loss for each source");
 const left=small?10:170,right=width-15,extent=Math.max(.02,...r.sources.map(x=>Math.abs(x.delta)))*1.1;
 const x=d3.scaleLinear().domain([-extent,extent]).range([left,right]),mid=x(0);
 svg.append("line").attr("x1",mid).attr("x2",mid).attr("y1",top-10).attr("y2",top+r.sources.length*spacing).attr("stroke","#b4cde1");
 label(svg,left,16,"Lower loss","start","#72e4d3");label(svg,right,16,"Higher loss","end","#ffad99");
 r.sources.forEach((source,i)=>{
  const y=top+i*spacing+(small?14:3),p=x(source.delta),tone=source.delta>0?"#ff9c8a":"#67e2cf";
  label(svg,small?left:0,small?y-6:y+11,titles[source.source],"start").attr("class","caption");
  svg.append("rect").attr("x",Math.min(p,mid)).attr("y",y+4).attr("width",Math.abs(p-mid)).attr("height",10).attr("rx",4).attr("fill",tone);
  label(svg,width-1,small?y-6:y+11,d3.format("+.3f")(source.delta),"end",tone);
 });
 table("language-table",["Source","Parent nats","After nats","Change","Targets","Top 1","Top 5"],r.sources.map(q=>[titles[q.source],q.baseline_loss.toFixed(5),q.loss.toFixed(5),d3.format("+.5f")(q.delta),q.tokens,q.top1,q.top5]));
}
function redraw(){
 answers();curves();language();
 el("view-link").href="?"+new URLSearchParams(["model","trainer","engine"].map(k=>[k,value(k)]))+"#answers";
}
async function initialize(){
 const [report,trace]=await Promise.all([record("studies/practice-001/report.json"),record("studies/practice-001/training.jsonl")]);
 experiment=report;trainingRows=trace.trim().split(/\r?\n/).map(JSON.parse);
 if(Object.keys(report.training).length!==4||Object.keys(report.generation).length!==24||Object.keys(report.language).length!==8||trainingRows.length!==3220)throw Error("Incomplete practice study");
 cards("totals",[["64","held-out pairs"],["800","updates per worker"],["4","training workers"],[time(report.total_training_worker_s+report.total_evaluation_worker_s),"total worker time"],[time(report.total_training_worker_s),"training worker time"],["6,400","answer targets per worker"],["12","language sources"]]);
 const baseline=report.constant_baseline;
 el("constant-note").textContent="Post-hoc check · Always answering the most frequent training-pool sum got "+baseline.correct+" / "+baseline.test_pairs+" test questions right. That rule made no model calls. Its answer was chosen from training pairs alone.";
 el("configuration").textContent=JSON.stringify(report.metadata,null,2);
 const query=new URLSearchParams(location.search);for(const id of ["model","trainer","engine"])if([...el(id).options].some(o=>o.value===query.get(id)))el(id).value=query.get(id);
 connectReview(redraw);
}
initialize().catch(studyError);
