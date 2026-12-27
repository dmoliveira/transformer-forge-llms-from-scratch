"use strict";

// Keep the larger per-batch JSONL files out of the initial page request.
const batchLogs=new Map();
let traceVersion=0, lastBatchKey="", initialBatch, setBatch;

function initTrace(query){
  initialBatch=Number(query.get("batch"));
  const open=()=>{
    if(location.hash==="#trace"){
      el("trace").open=true;
      requestAnimationFrame(()=>el("trace").scrollIntoView({behavior:"instant"}));
    }
  };
  el("trace-jump").addEventListener("click",()=>{el("trace").open=true});
  el("trace").addEventListener("toggle",refreshTrace);
  el("batch-number").addEventListener("input",()=>setBatch?.(Number(value("batch-number"))-1));
  window.addEventListener("hashchange",open);
  open();
}

async function refreshTrace(){
  const version=++traceVersion;
  if(!el("trace").open)return;
  const id=value("study"),m=value("family"),p=value("trace-policy"),j=value("trace-trial");
  const clock=value("trace-clock"), r=testReports.get(id);
  const key=[id,m,p,j].join("/");
  if(!batchLogs.has(id)){
    el("trace-status").textContent="Reading the batch timings…";
    el("trace-body").hidden=true;
    batchLogs.set(id,record(studyPath(id,"observations.jsonl")).then(text=>{
      const lines=text.trim().split(/\r?\n/).map(t=>JSON.parse(t));
      return d3.group(lines.filter(row=>!row.warmup),row=>row.run);
    }));
  }
  try {
    const data=await batchLogs.get(id);
    if(version!==traceVersion||!el("trace").open)return;
    const series=engines.map(e=>{
      const worker=[m,j,p,e].join("-");
      const rows=data.get(worker), expected=r.runs[worker];
      if(!rows||rows.length!==expected.batches||d3.sum(rows,b=>b.rows)!==N(r))throw Error("Incomplete timing trace");
      const times=rows.map(b=>b[clock]), peak=d3.maxIndex(times);
      if(Math.abs(d3.sum(times)-expected[clock])>1e-9*Math.max(expected[clock],1)||d3.min(times)<=0)throw Error("Mismatched batch clock");
      return {worker,engine:e,rows,times,peak,tail:expected[clock+"_percentiles"]};
    });
    const n=series[0].times.length, batch=r.metadata.settings.policies[p][1];
    if(series[1].rows.some((b,i)=>b.rows!==series[0].rows[i].rows))throw Error("Unmatched rows");
    const previous=Number(value("batch-number"));
    const peak=d3.greatest(series,s=>s.times[s.peak]).peak;
    const requested=lastBatchKey===key?previous:initialBatch;
    const start=Number.isInteger(requested)&&requested>=1&&requested<=n?requested-1:peak;
    lastBatchKey=key;
    initialBatch=undefined;
    el("trace-body").hidden=false;
    el("batch-number").max=n;
    el("trace-status").textContent=modelName(m)+" · "+method[p]+" · trial "+j+" · "+count(n)+
      " batches per runtime · "+(clock==="ms"?"elapsed time":"process CPU time")+". Warmup is excluded.";
    const drawMarkers=tracePlot(series,n);
    const sources=Object.entries(r.metadata.selected).flatMap(([name,rows])=>rows.map(pos=>({name,pos})));
    const ms=v=>d3.format(".3~f")(v)+" ms";
    setBatch=i=>{
      if(i<0||i>=n)return;
      const width=series[0].rows[i].rows;
      const part=sources.slice(i*batch,i*batch+width);
      const groups=d3.group(part,v=>v.name);
      const text=Array.from(groups,([name,rows])=>titles[name]+" "+(rows.length===1?"row ":"rows ")+rows.map(v=>v.pos).join(", ")).join(" · ");
      const title=document.createElement("strong");
      title.textContent=count(width*32)+" targets · "+text;
      el("batch-number").value=i+1;
      el("trace-index").textContent=count(i+1)+" of "+count(n);
      const line=k=>series.map(s=>nameOf(s.engine)+" "+ms(s.rows[i][k])).join(" · ");
      const details=el("trace-readout");
      details.replaceChildren(title);
      for(const mode of ["ms","cpu_ms"]){
        const note=document.createElement("div");
        note.classList.toggle("selected-clock",mode===clock);
        note.textContent=(mode==="ms"?"Elapsed":"CPU")+" · "+line(mode);
        details.append(note);
      }
      const q=new URLSearchParams(filters.map(name=>[name,value(name)]));
      q.set("batch",i+1);
      el("trace-link").href="?"+q+"#trace";
      drawMarkers(i);
    };
    setBatch(start);
    const idTable="trace-percentiles", narrow=el(idTable).clientWidth<810;
    const peakLinks=series.map(s=>{
      const link=nativeLink("#trace",(narrow?"":"Batch ")+count(s.peak+1)+" ↑");
      link.setAttribute("aria-label","Jump to "+nameOf(s.engine)+" peak at batch "+count(s.peak+1));
      link.addEventListener("click",event=>{
        event.preventDefault();setBatch(s.peak);el("batch-number").focus();
      });
      return link;
    });
    const metrics=["p50","p95","p99","max"];
    el(idTable).classList.toggle("upright",narrow);
    if(narrow){
      table(idTable,["Time",...engines.map(nameOf)],[
        ["Batches",count(n),count(n)],
        ...metrics.map(k=>[k==="max"?"Max":k,...series.map(s=>ms(s.tail[k]))]),
        ["Peak batch",...peakLinks]
      ]);
    }else{
      table(idTable,["Runtime","Batches","p50","p95","p99","Maximum","Jump to peak"],
        series.map((s,i)=>[nameOf(s.engine),count(n),...metrics.map(k=>ms(s.tail[k])),peakLinks[i]]));
    }
  }catch(error){
    if(version!==traceVersion)return;
    batchLogs.delete(id);
    el("trace-body").hidden=true;
    el("trace-status").textContent="Could not verify these batches. Reopen the chart to retry or inspect the timing log below.";
    console.error(error);
  }
}

function tracePlot(series,n){
  const h=238,top=14,bottom=h-33;
  const {svg,width}=plot("trace-plot",h,"Elapsed or CPU milliseconds for Python and Rust by batch. Select a batch with the slider for exact times.");
  const x=d3.scaleLinear([0,n-1],[52,width-22]);
  const times=series.flatMap(s=>s.times);
  const y=d3.scaleLog([d3.min(times)/1.13,d3.max(times)*1.13],[bottom,top]);
  const labels=d3.range(5).map(i=>y.invert(top+(bottom-top)*i/4));
  const fmt=v=>v>=1000?d3.format(".2~s")(v):d3.format(".3~g")(v);
  svg.append("g").attr("transform","translate("+x(0)+",0)")
     .call(d3.axisLeft(y).tickValues(labels).tickFormat(fmt).tickSize(x(0)-x(n-1)).tickPadding(6));
  const steps=width<440?3:6;
  const ticks=d3.range(steps+1).map(i=>Math.round(i*(n-1)/steps));
  svg.append("g").attr("transform","translate(0,"+bottom+")")
     .call(d3.axisBottom(x).tickValues(ticks).tickFormat(i=>count(i+1)).tickSize(4).tickPadding(8));
  const stride=Math.ceil(n/Math.max(1,Math.floor((width-74)/2)));
  const marks=[];
  const xPos=d=>x(d.center);
  for(const [i,s] of series.entries()){
    const bins=d3.range(0,n,stride).map(a=>{
      const group=s.times.slice(a,a+stride);
      return {center:a+(group.length-1)/2,lo:d3.min(group),hi:d3.max(group),median:d3.median(group)};
    });
    const tone=scoringColors[i];
    if(stride>1)svg.append("path").attr("class","trace-area").attr("fill",tone)
      .attr("d",d3.area().x(xPos).y0(d=>y(d.lo)).y1(d=>y(d.hi))(bins));
    svg.append("path").attr("class","trace-line").attr("stroke",tone)
      .attr("d",d3.line().x(xPos).y(d=>y(d.median))(bins));
    svg.append("circle").attr("cx",x(s.peak)).attr("cy",y(s.times[s.peak]))
      .attr("fill",tone).attr("r",3.5).append("title").text(nameOf(s.engine)+" peak · batch "+count(s.peak+1));
  }
  const marker=svg.append("line").attr("y1",top).attr("y2",bottom)
    .attr("stroke","#e9f6ff").attr("stroke-width",1.3).attr("stroke-dasharray","3,3");
  for(const tone of scoringColors){
    marks.push(svg.append("circle").attr("r",4.3).attr("fill",tone).attr("stroke","#0d1b27").attr("stroke-width",1.5));
  }
  svg.on("pointerdown",event=>{
    const [v]=d3.pointer(event,svg.node());
    setBatch?.(Math.max(0,Math.min(n-1,Math.round(x.invert(v)))));
  });
  el("binning").textContent=(stride===1?"Lines connect every timed batch.":"Each point shows the median of up to "+stride+
    " adjacent batches. Shading spans their minimum and maximum.")+
    " Dots mark each peak. Tap the chart or use the slider for the exact times and zero-based test rows. Percentiles below use this trial alone."+(n<=100?" With "+count(n)+" batches, nearest-rank p99 is the maximum.":"");
  return i=>{
    marker.attr("x1",x(i)).attr("x2",x(i));
    marks.forEach((dot,j)=>dot.attr("cx",x(i)).attr("cy",y(series[j].times[i])));
  };
}
