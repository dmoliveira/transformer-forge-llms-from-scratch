"use strict";
const el=id=>document.getElementById(id), f=d3.format(".2f"), num=d3.format(",.0f");
const colors=["#ffac6b","#59e3c2"];
const labels={plain:"Ordinary",cache:"Cache",batch:"Batch 16",both:"Cache + batch 16"};
const engine=b=>b==="python"?"Python":"Rust";
const backends=["python","rust"];
let study, pair;
function figures(id,values) {
  el(id).replaceChildren();
  for(const [n,caption] of values){
    const box=d3.select("#"+id).append("div");
    box.append("strong").text(n);
    box.append("small").text(caption);
  }
}
function table(id,headers,rows) {
  el(id).replaceChildren();
  const table=d3.select("#"+id).append("table");
  table.append("thead").append("tr").selectAll("th").data(headers).join("th").attr("scope","col").text(d=>d);
  const body=table.append("tbody");
  for(const values of rows) {
    const row=body.append("tr");
    values.forEach((v,i)=>{
      const td=row.append("td");
      if(!i)td.attr("role","rowheader");
      if(v instanceof Node)td.node().append(v);
      else td.text(v);
    });
  }
}
function plot(id,height,description){
  const container=el(id), w=Math.max(238,container.clientWidth);
  container.replaceChildren();
  const svg=d3.select(container).append("svg").attr("viewBox",[0,0,w,height])
    .attr("role","img").attr("aria-label",description);
  return [svg,w];
}
function calculator() {
  const p=+el("input").value,n=+el("output").value;
  el("input-label").value=p;
  el("output-label").value=n;
  const steps=d3.range(n).map(i=>{
    const prefix=Math.min(p+i,32);
    const reuse=i>0 && p+i<=32;
    const pairs=prefix*(prefix+1)/2, next=reuse?1:prefix;
    const cost=(positions,visible)=>2*(12*64*64*positions+2*64*visible)+40478*64;
    return {prefix,next,plain:cost(prefix,pairs),cached:cost(next,reuse?prefix:pairs),reuse};
  });
  const [svg,w]=plot("work-chart",245,"Number of positions processed per generated token");
  const x=d3.scaleBand().domain(d3.range(1,n+1)).range([35,w-5]).padding(.14);
  const y=d3.scaleLinear().domain([0,32]).range([198,18]);
  const ticks=x.domain().filter(v=>v===1 || v%Math.ceil(n/(w<440?5:14))===0);
  svg.append("g").attr("transform","translate(0,198)").call(d3.axisBottom(x).tickValues(ticks));
  svg.append("g").attr("transform","translate(35,0)").call(d3.axisLeft(y).tickValues([0,8,16,24,32]).tickSize(40-w));
  svg.append("text").attr("x",w/2).attr("y",239).attr("text-anchor","middle").attr("fill","currentColor").text("Generated token");
  const marks=svg.selectAll("g.mark").data(steps).join("g").attr("class","mark")
    .attr("transform",(_,i)=>"translate("+x(i+1)+",0)").attr("tabindex",0);
  ["prefix","next"].forEach((k,j)=>marks.append("rect").attr("x",j*x.bandwidth()/2)
    .attr("y",r=>y(r[k])).attr("width",x.bandwidth()/2).attr("height",r=>198-y(r[k])).attr("fill",colors[j]));
  marks.append("title").text((r,i)=>"Token "+(i+1)+" · "+r.prefix+" ordinary / "+r.next+" cached");
  const ratio=d3.sum(steps,s=>s.plain)/d3.sum(steps,s=>s.cached);
  figures("counts",[[num(d3.sum(steps,s=>s.prefix)),"Ordinary positions"],[num(d3.sum(steps,s=>s.next)),"Cached positions"],
    [f(ratio)+"×","Estimated MAC ratio"],[f(Math.min(p+n-1,32)*64*2*2*4/1024)+" KiB","Peak cache payload"]]);
  const kept=d3.sum(steps,s=>+s.reuse);
  const rebuilt=n-1-kept;
  el("explanation").textContent="After reading the prompt, "+kept+" steps reuse the prefix and "+rebuilt+
    " steps rebuild a sliding window. Both methods still compute "+num(n*40478)+" output scores. The MAC ratio estimates arithmetic work. Timings below include runtime overhead.";
}
function chart(){
  if(!study)return;
  const metric=el("metric").value, name=el("model").value;
  const data=study.summary[name], methods=Object.keys(labels);
  const [svg,w]=plot("performance",412,"Measured "+metric+" for Python and Rust");
  const throughput=metric==="tokens_per_s";
  const cpu=metric==="cpu_us_per_token";
  const high=throughput?"max_rate":cpu?"cpu_max_us":metric;
  const low=throughput?"min_rate":"cpu_min_us";
  const max=d3.max(methods,m=>d3.max(backends,b=>data[b][m][high]));
  const x=d3.scaleLinear().domain([0,max]).range([0,w-72]);
  methods.forEach((m,i)=>{
    const group=svg.append("g").attr("transform","translate(0,"+i*102+")");
    group.append("text").attr("class","category").attr("y",24).text(labels[m]);
    backends.forEach((b,j)=>{
      const s=data[b][m], value=s[metric], y=36+29*j;
      group.append("rect").attr("y",y).attr("width",x(value)).attr("height",20).attr("rx",4).attr("fill",colors[j])
        .append("title").text(engine(b)+" · "+f(value));
      if(throughput||cpu){
        group.append("line").attr("x1",x(s[low])).attr("x2",x(s[high])).attr("y1",y+10).attr("y2",y+10)
          .attr("stroke","#46788b").attr("stroke-width",2);
        for(const edge of [s[low],s[high]])group.append("circle").attr("cx",x(edge)).attr("cy",y+10).attr("r",3.5).attr("fill","#def6fa").attr("stroke","#173346");
      }
      group.append("text").attr("class","metric").attr("x",w-2).attr("y",y+15).attr("text-anchor","end").text(throughput?num(value):f(value));
    });
  });
}
function render() {
  const trial=el("trial").value;
  study=pair[trial];
  const cpu=!!study.metadata.process_cpu;
  el("cpu-choice").disabled=!cpu;
  if(!cpu && el("metric").value==="cpu_us_per_token")el("metric").value="tokens_per_s";
  el("report-link").href="studies/decoding-"+trial+"/report.json";
  const name=el("model").value, data=study.summary[name], cfg=study.metadata.settings;
  const trials=Object.entries(study.runs).filter(([key])=>key.startsWith(name+"-"));
  const count=trials.length*cfg.requests, tokens=count*cfg.generate;
  const wall=d3.sum(trials,([,r])=>r.wall_s);
  const changes=d3.sum(trials,([,r])=>r.changed_tokens);
  figures("summary",[[num(trials.length),"Timed workers"],[num(count),"Prompt executions"],[num(tokens),"Output tokens"],
    [num(changes),"IDs differing from reference"],[f(wall/60)+" min","Total worker time"]]);
  const observations=backends.map(b=>{
    const d=data[b];
    return engine(b)+" · Cache alone "+f(d.cache.relative)+"×, batch alone "+f(d.batch.relative)+
      "×, both "+f(d.both.relative)+"× the ordinary rate. Each factor compares median output tokens per second.";
  });
  observations.push(changes?num(changes)+" output tokens differed from the Python reference. Inspect the trial table.":
    "All generated IDs matched the ordinary Python run for this model across every setting and trial.");
  d3.select("#findings").selectAll("li").data(observations).join("li").text(t=>t);
  table("details",["Engine","Method","Tokens/s","Range","Factor","First p50","p50 ms","p95 ms","p99 ms","Peak MiB","Changed IDs"],
    backends.flatMap(b=>Object.entries(data[b]).map(([m,d])=>[engine(b),labels[m],num(d.tokens_per_s),
      num(d.min_rate)+"–"+num(d.max_rate),f(d.relative)+"×",f(d.first_ms)+" ms",f(d.p50),f(d.p95),f(d.p99),f(d.max_rss_mib),d.changed_tokens])));
  const signed=d3.format("+.2f");
  table("changes",["Engine","Reference","Candidate","Throughput ratio","First p50 Δ","Batch p95 Δ","Peak RSS Δ"],
    backends.flatMap(b=>[["plain","cache"],["plain","batch"],["batch","both"],["cache","both"]].map(([a,m])=>{
      const before=data[b][a], after=data[b][m];
      return [engine(b),labels[a],labels[m],f(after.tokens_per_s/before.tokens_per_s)+"×",
        signed(after.first_ms-before.first_ms)+" ms",signed(after.p95-before.p95)+" ms",signed(after.max_rss_mib-before.max_rss_mib)+" MiB"];
    })));
  const earlier=pair["001"].summary[name], later=pair["002"].summary[name];
  table("cpu-table",["Engine","Method","01 tokens/s","02 tokens/s","CPU µs/token","CPU range","CPU savings factor"],
    backends.flatMap(b=>Object.entries(later[b]).map(([m,s])=>[engine(b),labels[m],
      num(earlier[b][m].tokens_per_s),num(s.tokens_per_s),f(s.cpu_us_per_token),
      f(s.cpu_min_us)+"–"+f(s.cpu_max_us),f(s.cpu_factor)+"×"])));
  el("cpu-interpretation").textContent="CPU savings divide ordinary CPU cost per token by the candidate cost in experiment 02. "+
    backends.map(b=>engine(b)+" · cache alone "+f(later[b].cache.cpu_factor)+"×, batch alone "+
      f(later[b].batch.cpu_factor)+"×, both "+f(later[b].both.cpu_factor)+"×.").join(" ")+
    " Values below one mean the method used more CPU time. Machine load and clock speed can still affect these numbers.";
  table("trials",["Trial","Batches","First p50","First p95","First p99","Batch p50","Batch p95","Batch p99","Tokens/s","CPU µs/token","Changed IDs","Log"],
    trials.map(([k,t])=>{
      const a=document.createElement("a");a.href="studies/decoding-"+trial+"/"+k+".jsonl";a.textContent="JSONL";
      return [k,t.latency.n,f(t.first.p50),f(t.first.p95),f(t.first.p99),f(t.latency.p50),f(t.latency.p95),f(t.latency.p99),
        num(t.tokens_per_s),cpu?f(t.cpu_us_per_token):"—",t.changed_tokens,a];
    }));
  el("metadata").textContent=JSON.stringify(study.metadata,null,2);
  chart();
  const url=new URL(location.href);
  url.searchParams.set("model",name);
  url.searchParams.set("run",trial);
  history.replaceState(null,"",url);
}
["input","output"].forEach(id=>el(id).addEventListener("input",calculator));
el("reset").addEventListener("click",()=>{el("input").value=8;el("output").value=16;calculator();});
window.addEventListener("resize",()=>{calculator();chart();});
el("model").addEventListener("change",render);
el("trial").addEventListener("change",render);
el("metric").addEventListener("change",chart);
calculator();
Promise.all(["001","002"].map(t=>d3.json("studies/decoding-"+t+"/report.json"))).then(([a,b])=>{
  if(a.metadata.prompts_sha256!==b.metadata.prompts_sha256||!b.metadata.process_cpu)throw Error("Unmatched inputs");
  pair={"001":a,"002":b};
  el("trial").value=new URL(location.href).searchParams.get("run")==="001"?"001":"002";
  if(new URL(location.href).searchParams.get("model")==="gpt2")el("model").value="gpt2";
  el("status").hidden=true;
  el("ready").hidden=false;
  render();
  setupBudget(b);
}).catch(e=>{
  console.error(e);
  el("budget-status").textContent="The estimate needs the generation study. Please check the data files.";
  el("status").hidden=false;
  el("status").textContent="The timing data is unavailable. The calculator above works without the measured runs.";
});
