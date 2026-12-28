"use strict";
const arms=["shuffled","fixed","adaptive"], names={parent:"Original parent",mixed:"Previous replay",shuffled:"Shuffled",fixed:"Fixed",adaptive:"Adaptive"};
const palette={parent:"#b6c6d9",mixed:"#bdacf8",shuffled:"#7ad8ff",fixed:"#ffbb7a",adaptive:"#81e9c0"};
let report,trainingRows;
const value=id=>el(id).value;
const key=(arm,trainer=value("trainer"))=>[value("model"),value("seed"),arm,trainer].join("-");
const generated=(arm,engine=value("engine"))=>report.generation[arm==="parent"?[value("model"),"parent","direct",engine].join("-"):[key(arm),"direct",engine].join("-")];
const lrun=arm=>report.language[[key(arm),"language",value("engine")].join("-")];
const txt=(svg,x,y,text,anchor="start",fill="#dbe8f3")=>svg.append("text").attr("x",x).attr("y",y).attr("text-anchor",anchor).attr("fill",fill).text(text);
function headline(){
 const total=Object.values(report.training), cards=[["Training updates",count(d3.sum(total,x=>x.steps))],["Training worker time",time(report.total_training_worker_s)],["Evaluation worker time",time(report.total_evaluation_worker_s+report.total_validation_worker_s)],["Trainers / stages",total.length+" / "+(total.length*4)]];
 el("totals").replaceChildren(); for(const [label,number] of cards){const d=document.createElement("div");const dt=document.createElement("small");dt.textContent=label;const dd=document.createElement("strong");dd.textContent=number;d.append(dd,dt);el("totals").append(d)}
 const all=Object.entries(report.training).filter(([k])=>k.includes("-adaptive-python"));
 const gates=all.map(([,v])=>v.gates.find(g=>g.advances)?.stage||null);
 const items=[`Adaptive progression opened before the final stage in ${gates.filter(Boolean).length} of ${gates.length} family/seed settings.`,
 `Each of the 24 paired training workers used 800 updates and 6,400 supervised targets. Every schedule used four stages with fresh optimizer state.`,
 `Every tested parent, previous replay, fixed, shuffled and adaptive checkpoint scored 0 / 64 on the new range-shift bank. Original pretraining exposure is unknown.`,
 `Average adaptive language loss rose by 0.0411 nats for GPT-1 and 0.0653 for GPT-2 versus previous replay on the same 96 windows; optimizer restarts and arithmetic sampling also changed.`,
 `On the repeated bank at GPT-1 seed 73, shuffled and adaptive both scored 1 / 64, but one previously correct answer was lost and another gained.`];
 el("highlights").replaceChildren(...items.map(x=>{const li=document.createElement("li");li.textContent=x;return li}));
}
function schedules(){
 const v=arms.map(arm=>({arm,...report.training[key(arm)]})), {width,svg}=plot("schedule-plot",210,"Actual difficulty schedule across four equal stages");
 const left=width<550?100:165,right=width-10,step=(right-left)/4,top=30;
 for(let i=0;i<4;i++)txt(svg,left+(i+.5)*step,16,width<550?`S${i+1}`:`${i*200}–${(i+1)*200}`,"middle");
 v.forEach((item,i)=>{const y=top+i*52;txt(svg,0,y+20,names[item.arm],"start",palette[item.arm]);item.schedule.forEach((s,j)=>{
  svg.append("rect").attr("x",left+j*step+3).attr("y",y).attr("width",Math.max(1,step-6)).attr("height",30).attr("rx",7).attr("fill",s==="easy"?"#364f69":"#318c7d").append("title").text(`Stage ${j+1}: ${s}`);
  txt(svg,left+(j+.5)*step,y+20,s==="easy"?"Easy":"Mixed","middle");});});
 const adaptive=v[2], gate=adaptive.gates;
 el("gate-note").textContent="Threshold: "+loss(report.metadata.settings.validation_threshold)+" nats. "+(gate.some(g=>g.advances)?"The first passing gate changes the following stage.":"No gate opened early enough to change a later stage.");
 table("gate-table",["Stage","Python validation loss","Rust validation loss","Passed","Next stage changed"],gate.map(g=>[g.stage,loss(g.losses.python),loss(g.losses.rust),g.passed?"Yes":"No",g.advances?"Yes":"No"]));
}
function answers(){
 const bank=value("bank"), arr=["parent","mixed",...arms].map(arm=>({arm,score:generated(arm).splits[bank]}));
 const small=el("quality-plot").clientWidth<540,{width,svg}=plot("quality-plot",260,"Correct answers out of 64 by schedule and prior checkpoint");
 const left=small?125:170,right=width-50,max=Math.max(4,...arr.map(a=>a.score.correct+1)),x=d3.scaleLinear().domain([0,max]).range([left,right]);
 arr.forEach((a,i)=>{const y=18+i*46;txt(svg,0,y+17,names[a.arm],"start",palette[a.arm]);svg.append("rect").attr("x",left).attr("y",y+4).attr("height",15).attr("rx",6).attr("width",Math.max(0,x(a.score.correct)-left)).attr("fill",palette[a.arm]);txt(svg,width-2,y+17,a.score.correct+" / 64","end")});
 const rows=["parent","mixed",...arms].flatMap(arm=>engines.map(engine=>{const item=generated(arm,engine),q=item.splits[bank];const c=report.comparisons[[key(arm),"direct",engine,bank,"vs","shuffled"].join("-")];
  return [names[arm],nameOf(engine),q.correct,q.parsed,q.groups.carry.correct,q.groups.no_carry.correct,c?.lost??"—",c?.gained??"—",f(item.latency.p50),f(item.latency.p95),f(item.latency.p99),f(item.output_tokens_per_s),f(item.peak_rss_mib)];}));
 table("quality-table",["Model / schedule","Runtime","Correct","Parsed","Carry / 32","No carry / 32","Lost vs shuffled","Gained vs shuffled","p50 ms","p95 ms","p99 ms","Output tok/s","RSS MiB"],rows);
}
function sources(){
 const values=arms.map(arm=>({arm,...lrun(arm)})), sources=report.metadata.source_names;
 const {width,svg}=plot("source-plot",50+sources.length*35,"Per-source language loss change versus shuffled");const left=width<550?100:170,cell=(width-left-5)/3;
 const max=Math.max(.01,...values.flatMap(v=>v.sources.map(r=>Math.abs(r.vs_shuffled_loss))));const color=d3.scaleLinear().domain([-max,0,max]).range(["#54cdbd","#223748","#f39680"]).clamp(true);
 arms.forEach((arm,i)=>txt(svg,left+cell*(i+.5),20,names[arm],"middle",palette[arm]));
 sources.forEach((source,i)=>{const y=35+i*35;txt(svg,0,y+19,source);values.forEach((v,j)=>{const diff=v.sources[i].vs_shuffled_loss;svg.append("rect").attr("x",left+j*cell+2).attr("y",y).attr("width",Math.max(2,cell-4)).attr("height",27).attr("rx",5).attr("fill",color(diff)).append("title").text(source+": "+d3.format("+.5f")(diff));txt(svg,left+(j+.5)*cell,y+18,d3.format("+.2f")(diff),"middle",Math.abs(diff)>max*.5?"#10232b":"#eff7ff")})});
 table("source-table",["Source","Shuffled Δ","Fixed Δ","Adaptive Δ"],sources.map((s,i)=>[s,...values.map(v=>d3.format("+.5f")(v.sources[i].vs_shuffled_loss))]));
 el("language-summary").textContent="Equal-source mean change vs shuffled: "+values.map(v=>names[v.arm]+" "+d3.format("+.4f")(v.vs_shuffled_loss)).join(" · ")+" nats per target. Adaptive change vs previous replay: "+d3.format("+.4f")(values[2].vs_previous_loss)+" nats.";
}
function training(){
 const {width,svg}=plot("loss-plot",310,"Training and validation loss by schedule");const left=48,right=width-12,top=20,bottom=270,series=arms.map(arm=>{
 const all=trainingRows.filter(r=>r.run===key(arm)),raw=all.filter(r=>Object.hasOwn(r,"train_loss"));return {arm,rolling:raw.filter((_,i)=>i%20===19).map((v,i)=>({step:v.step,loss:d3.mean(raw.slice(i*20,i*20+20),r=>r.train_loss)})),valid:all.filter(r=>Object.hasOwn(r,"val_loss"))}});
 const all=series.flatMap(s=>[...s.rolling.map(r=>r.loss),...s.valid.map(r=>r.val_loss)]),x=d3.scaleLinear().domain([0,800]).range([left,right]),y=d3.scaleLinear().domain([Math.max(0,d3.min(all)-.2),d3.max(all)+.2]).nice().range([bottom,top]);
 svg.append("g").attr("transform",`translate(0,${bottom})`).call(d3.axisBottom(x).ticks(4));svg.append("g").attr("transform",`translate(${left},0)`).call(d3.axisLeft(y).ticks(5));
 [200,400,600].forEach(n=>svg.append("line").attr("x1",x(n)).attr("x2",x(n)).attr("y1",top).attr("y2",bottom).attr("stroke","#4e6475").attr("stroke-dasharray","3 5"));
 series.forEach(s=>{svg.append("path").datum(s.rolling).attr("class","train-line").attr("stroke",palette[s.arm]).attr("d",d3.line().x(v=>x(v.step)).y(v=>y(v.loss)));svg.selectAll(".dot-"+s.arm).data(s.valid).join("circle").attr("cx",v=>x(v.step)).attr("cy",v=>y(v.val_loss)).attr("r",3).attr("fill",palette[s.arm]);});
 const v=arms.map(arm=>({arm,...report.training[key(arm)]}));table("training-table",["Schedule","Final train loss","Final validation loss","Update p50 ms","p95 ms","p99 ms","Worker s","Peak RSS MiB"],v.map(r=>[names[r.arm],loss(r.final_train_loss),loss(r.validation.at(-1).val_loss),f(r.update_latency.p50),f(r.update_latency.p95),f(r.update_latency.p99),f(r.wall_s),f(r.peak_rss_mib)]));
 table("exposure-table",["Schedule","Easy targets","Hard targets","Language targets","Total"],v.map(r=>[names[r.arm],count(r.easy_targets),count(r.hard_targets),count(r.language_targets),count(r.easy_targets+r.hard_targets+r.language_targets)]));
}
function selection(){table("selection-table",["Family","Seed 73 loss","Seed 137 loss","Selected"],Object.entries(report.selection.selected).map(([family,r])=>[family.toUpperCase(),loss(r.candidate_loss["73"]),loss(r.candidate_loss["137"]),r.seed]));el("configuration").textContent=JSON.stringify(report.metadata,null,2)}
function render(){schedules();answers();sources();training()}
Promise.all([fetch("studies/curriculum-001/report.json").then(r=>{if(!r.ok)throw Error("Report unavailable");return r.json()}),fetch("studies/curriculum-001/training.jsonl").then(r=>{if(!r.ok)throw Error("Training trace unavailable");return r.text()})]).then(([data,raw])=>{report=data;trainingRows=raw.trim().split("\n").map(JSON.parse);el("ready").hidden=false;headline();selection();render();el("progress").textContent="";for(const id of ["model","seed","trainer","engine","bank"])el(id).addEventListener("change",render);let timer;window.addEventListener("resize",()=>{clearTimeout(timer);timer=setTimeout(render,150)})}).catch(e=>{el("progress").textContent="Unable to load the report: "+e.message+". Serve this folder over HTTP."});
