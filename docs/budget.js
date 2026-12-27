"use strict";

// Fixed work with one stage changed. Avoid aggregating ratios across different clocks.
function jobEstimate(minutes,share,factor){
  if(![minutes,share,factor].every(Number.isFinite)||minutes<=0||share<0||share>1||factor<=0)
    throw new RangeError("Enter a positive budget and speed, with a share from 0 to 1");
  const fixed=minutes*(1-share),stage=minutes*share/factor;
  const remaining=fixed+stage;
  return {fixed,stage,remaining,saved:minutes-remaining,overall:minutes/remaining};
}

function stageComparison(reports,stage,model){
  if(stage==="packing"){
    const {separate,combined}=reports.packing.summary;
    return {
      clock:"Wall time",url:"sampling.html#efficiency",
      explanation:"Six 56-step plans, prepared by one shared Python reader. We compare median wall seconds over four trials on a local copy. The OS could cache reads. This change affects preparation for both trainers.",
      rows:[{name:"Shared preparation",factor:separate.ms.median/combined.ms.median}]
    };
  }
  const runtimes=[["python","Python"],["rust","Rust"]];
  const test=/^test-(short|full)-(batch|metal)$/.exec(stage);
  if(test){
    const [,size,policy]=test, r=reports[size];
    const id=size==="short"?"scoring-001":"scoring-002";
    const n=size==="short"?"96":"1,421";
    const change=policy==="batch"?"one CPU window to batches of eight":"CPU to GPU at batch eight";
    return {
      clock:"Wall time",url:"scoring.html?study="+id+"&family="+model+"&change="+policy+"&clock=wall_s#trial",
      explanation:"Score "+n+" windows, changing from "+change+". Each factor is the median of four matched ratios for entire workers. This includes startup, warmup and writing results. The range shows all four trials on the shared machine. For a larger budget, assume the same job repeats with fresh workers. A value below 1× adds time.",
      rows:runtimes.map(([engine,name])=>{
        const {median,min,max}=r.changes[model+"-"+policy+"-"+engine].previous.ratios.wall_s;
        return {name,factor:median,range:[min,max]};
      })
    };
  }
  if(stage==="training"||stage==="micro"){
    const device=stage==="training";
    return {
      clock:"Wall time",url:"devices.html",
      explanation:(device?"One CPU thread versus the Apple GPU, 16 windows per pass.":"Four passes of four windows versus one pass of 16 on the Apple GPU.")+
        " Each update uses 512 prediction targets. The factors use median training throughput over three trials after warmup, with no validation or startup in the timed steps.",
      rows:runtimes.map(([r,name])=>{
        const trials=reports.devices.summary[model][r];
        return {name,factor:trials.mps16.rate/trials[device?"cpu16":"mps4"].rate};
      })
    };
  }
  if(!["cache","batch","both"].includes(stage))throw new RangeError("Unknown workload");
  return {
    clock:"Process CPU time",url:"speed.html?run=002&model="+model+"#measured",
    explanation:"Experiment 02 compares median CPU cost per generated token against ordinary full-prefix decoding. Each prompt uses eight input tokens and 16 greedy outputs."+
      (stage==="cache"?" One request runs at a time.":" This assumes 16 requests can be batched. Waiting to fill the batch can increase latency.")+
      " Here a minute counts CPU work, regardless of wall-clock waiting.",
    rows:runtimes.map(([r,name])=>{
      const run=reports.decoding.summary[model][r];
      if(run[stage].changed_tokens!==0)throw new Error("Decoder output differs");
      return {name,factor:run.plain.cpu_us_per_token/run[stage].cpu_us_per_token};
    })
  };
}

async function setupBudget(decoding){
  const field=id=>document.getElementById("budget-"+id);
  const format=d3.format(".2f");
  try {
    const reports={decoding};
    const files={short:"scoring-001",full:"scoring-002",devices:"devices-001",packing:"packing-001"};
    const pending=new Map();
    const needed=stage=>stage.startsWith("test-")?stage.split("-")[1]:
      stage==="packing"?"packing":stage==="training"||stage==="micro"?"devices":"decoding";
    const display=()=>{
      const amount=Number(field("length").value),portion=Number(field("share").value);
      const stage=field("stage").value,ratio=portion/100;
      const report=stageComparison(reports,stage,field("model").value);
      field("family").hidden=stage==="packing";
      field("clock").textContent=report.clock+" · estimated minutes";
      field("input").value=amount;
      field("percent").value=portion+"%";
      field("scope").textContent=report.explanation;
      field("evidence").href=report.url;
      const items=[{name:"Original",factor:1},...report.rows].map(row=>({
        ...row,...jobEstimate(amount,ratio,row.factor)
      }));
      const max=Math.max(...items.map(r=>r.remaining),amount);
      const bars=d3.select(field("bars")).selectAll(".budget-row").data(items,d=>d.name)
        .join(enter=>{
          const box=enter.append("div").attr("class","budget-row");
          box.append("strong");
          const track=box.append("div").attr("aria-hidden","true");
          for(let i=0;i<3;i++)track.append("span");
          box.append("small");
          return box;
        });
      bars.select("strong").text(d=>d.name+" · "+format(d.remaining)+" min"+(d.name==="Original"?"":" · "+format(d.overall)+"× overall"));
      bars.selectAll("span").data(d=>[d.fixed,d.stage,Math.max(0,d.saved)])
        .style("width",v=>(v/max*100)+"%");
      bars.select("small").text(d=>d.name==="Original"?
        format(d.fixed)+" min unchanged + "+format(d.stage)+" min selected":
        format(d.factor)+"× for the stage · "+format(d.stage)+" min in it · "+
        format(Math.abs(d.saved))+" min "+(d.saved>=0?"saved":"added")+
        (d.range?" · observed stage range "+format(d.range[0])+"–"+format(d.range[1])+"×":""));
      field("floor").textContent=portion===100?
        "The selected stage takes the whole budget, so its multiplier applies to every minute.":
        "Even if the selected stage took zero time, "+format(amount*(1-ratio))+" min would remain. The maximum possible speedup is "+format(1/(1-ratio))+"×.";
    };
    // A missing timing study should not prevent estimates for unrelated stages.
    const refresh=async()=>{
      const name=needed(field("stage").value);
      const panel=field("bars").closest(".panel");
      const available=show=>{
        panel.hidden=field("scope").hidden=field("evidence").hidden=!show;
        field("status").hidden=show;
      };
      field("family").hidden=name==="packing";
      try{
        if(!reports[name]){
          available(false);
          field("status").textContent="Loading the selected measurements…";
          if(!pending.has(name))pending.set(name,d3.json("studies/"+files[name]+"/report.json"));
          reports[name]=await pending.get(name);
        }
        if(needed(field("stage").value)!==name)return;
        display();
        available(true);
      }catch(error){
        pending.delete(name);
        if(needed(field("stage").value)!==name)return;
        available(false);
        field("status").textContent="This study could not be loaded. Try another stage or reselect this one to retry.";
        console.error(error);
      }
    };
    for(const key of ["stage","model","length","share"])field(key).addEventListener("input",refresh);
    field("model").value=document.getElementById("model").value;
    const requested=new URLSearchParams(location.search).get("stage");
    if([...field("stage").options].some(o=>o.value===requested))field("stage").value=requested;
    await refresh();
    field("ready").hidden=false;
  }catch(error){
    console.error(error);
    field("status").textContent="Could not verify the benchmark inputs for this estimate. Check the linked reports.";
  }
}
