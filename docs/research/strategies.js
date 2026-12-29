"use strict";

// Every slider is an illustration with explicitly stated inputs, independent of the run archive.
const examples = {
  data: {
    title:"Change confidence without changing the answer",
    input:"Temperature", min:0.5,max:4,step:0.1,initial:2,
    setup:"A yes/no classifier gives ‘yes’ a logit lead of 2. Only the positive temperature changes.",
    compute(t) {
      const score=x=>1/(1+Math.exp(-2/x));
      return [t.toFixed(1), [["Yes at T = 1",score(1)],["Yes at selected T",score(t)]],1,percent,
        "P(yes) = 1 / (1 + exp(−2 / T)). The winning answer stays the same."];
    },
    limit:"One example cannot tell you whether confidence is calibrated. Fit T on separate labeled data and test reliability by group."
  },
  training: {
    title:"Count the second-moment values",
    input:"Rows in the table",min:0,max:3,step:1,initial:3,
    setup:"Take one matrix with 64 columns. Adam keeps one estimate per weight. A factored estimate keeps one per row and column.",
    compute(i) {
      const rows=[4096,8192,16384,40478][i], dense=rows*64, factored=rows+64;
      return [int(rows),[["Dense",dense],["Factored",factored]],dense,int,
        int(rows)+" × 64 versus "+int(rows)+" + 64. The factored estimate uses "+percent(factored/dense)+" of the dense values."];
    },
    limit:"Only one statistic is counted. This excludes the parameter table, gradients, first moment, temporary tensors and allocator overhead."
  },
  context: {
    title:"See how a distance penalty changes attention",
    input:"Distance in tokens",min:0,max:64,step:1,initial:16,
    setup:"Give a nearby and a distant key equal content scores. A linear bias reduces the distant key’s softmax weight relative to the nearby one.",
    compute(d) {
      return [String(d),[["Slope 1/16",Math.exp(-d/16)],["Slope 1/64",Math.exp(-d/64)]],1,percent,
        "Relative weight = exp(−slope × distance). The two heads prefer recent keys by different amounts."];
    },
    limit:"This example isolates the distance penalty. Content can outweigh it. Use a separate task to measure retrieval."
  },
  decoding: {
    title:"When does a cache actually shrink?",
    input:"Cached positions",min:16,max:128,step:16,initial:64,
    setup:"Assume two layers, 64 values each for keys and values per layer and one sequence. Keep the newest 16 positions in FP16. Pack older groups of 16 at two bits.",
    compute(n) {
      const count=2*2*64, dense=count*n*2, packed=count*(16*2+(n-16)/4);
      const kib=n=>(n/1024).toFixed(1)+" KiB";
      return [String(n),[["FP16 payload",dense],["Mixed payload",packed]],dense,kib,
        int(n-16)+" packed positions and 16 in FP16. The ideal payload saves "+kib(dense-packed)+"."];
    },
    limit:"This simplified example omits scales, zero points, padding and unpacking. Actual resident memory and latency need measurements."
  },
  reasoning: {
    title:"How reliably does the full chain succeed?",
    input:"Required steps",min:1,max:10,step:1,initial:4,
    setup:"Suppose each next step is correct 90% of the time when all earlier steps are correct. The checker requires every step to pass.",
    compute(n) {
      return [String(n),[["One step",.9],["All "+n+" correct",.9**n]],1,percent,
        "P(all correct) = 0.9 raised to "+n+". Measure the complete chain, including unfinished attempts."];
    },
    limit:"The conditional rate is invented. Real difficulty can change at each step. A correct final answer can follow an invalid derivation."
  }
};

function renderExample(key, route) {
  const example=examples[key], slider=get("dial");
  get("demo-title").textContent=example.title;
  get("setup").textContent=example.setup;
  get("dial-label").textContent=example.input;
  get("constraint").textContent=example.limit;
  get("demo-study").textContent="Plan "+route.example+" ↓";
  get("demo-study").href="#plan-"+route.example;
  Object.assign(slider,{min:example.min,max:example.max,step:example.step,value:example.initial});
  const bars=get("bars");
  bars.replaceChildren();
  const draw=()=>{
    const [label,values,scale,format,description]=example.compute(slider.valueAsNumber);
    slider.setAttribute("aria-valuetext",label);
    get("amount").textContent=label;
    get("formula").textContent=description;
    const marks=d3.select(bars).selectAll(".mark").data(values).join(enter=>{
      const group=enter.append("div").attr("class","mark");
      const legend=group.append("div").attr("class","line");
      legend.append("span");
      legend.append("strong");
      group.append("div").attr("class","rail").attr("aria-hidden",true).append("i");
      return group;
    });
    marks.select("span").text(d=>d[0]);
    marks.select("strong").text(d=>format(d[1]));
    marks.select("i").style("width",d=>100*d[1]/scale+"%");
  };
  slider.oninput=draw;
  draw();
}

const guardrails=[
  "Do not use evaluation-only collections for training, calibration, retrieval indexes or tuning. Check prompt fit and publish coverage.",
  "Use separate tuning, calibration and test splits. Record split hashes, source exposure, checkpoint identity and initialization.",
  "Compare Python and Rust on identical inputs. Compare each against its control and previous iteration. Explain any retries or extra model calls.",
  "Record full settings, seeds, update and token budgets, elapsed time, sample counts, throughput and peak memory. Include p50/p95/p99 latency when timing requests.",
  "Check independent seeds. Report failures, missing metrics and per-source changes. Keep raw prompts, outputs and private artifacts local."
];
let routes, selected;
function suggestedInputs(id) {
  const inputs=[];
  for (const [key,source] of Object.entries(atlas.sources.streams)) {
    if (source.steps.includes(id)) inputs.push({name:source.name,role:"Source",path:"corpora.html#source-"+key});
  }
  for (const candidate of atlas.sources.candidates) {
    if (candidate.steps.includes(id)) inputs.push({name:candidate.name,role:candidate.role,path:"corpora.html#"+candidateId(candidate)});
  }
  if (id==="90") inputs.push({name:"Controlled arithmetic",role:"Task",path:"arithmetic.html#encoding"});
  return inputs.map(({name,role,path})=>({name,role,url:new URL(path,location.href).href}));
}
function resultsFor(item) {
  if (!item.evidence || item.status!=="pilot") return null;
  const records=(item.measured_methods || []).map(id=>[id,atlas.techniques[id]]);
  return {
    summary:item.pilot_summary || "",
    url:new URL(item.evidence,location.href).href,
    methods:records.map(([id])=>new URL("techniques.html#t-"+id,location.href).href),
    reports:[...new Set(records.flatMap(([,r])=>r.records || []))].map(path=>new URL(path,location.href).href),
  };
}
function entry(id) {
  const item=atlas.techniques[id], pkg=atlas.work[item.work];
  return {id, method:item.name, status:item.status, mechanism:item.explanation,
    suggested_inputs:suggestedInputs(id), pilot:resultsFor(item),
    study_url:new URL("strategies.html#plan-"+id,location.href).href,
    baseline:atlas.techniques[item.basis].name,
    baseline_url:new URL("techniques.html#t-"+item.basis,location.href).href,
    related_issue:github+"/issues/"+pkg.issue, package_priority:pkg.priority, ...item.plan,
    test:item.check, limitation:item.scope, reading:item.papers.map(key=>({...atlas.references[key],role:sourceRole(item,key)}))};
}
function studyPlan(route,steps) {
  const experiments=steps.map(entry);
  const states=new Set(experiments.map(e=>e.status));
  return {schema:"forge-study-plan-v1",status:states.size===1?experiments[0].status:"mixed",
    goal:route.question,guardrails,experiments,
    further_reading:{question:route.challenge,reference:atlas.references[route.counterpoint]}};
}
function download(id,filename,route,steps) {
  const anchor=get(id);
  if(anchor.href.startsWith("blob:"))URL.revokeObjectURL(anchor.href);
  const plan=studyPlan(route,steps);
  anchor.href=URL.createObjectURL(new Blob([JSON.stringify(plan,null,2)+"\n"],{type:"application/json"}));
  anchor.download="forge-plan-"+filename+".json";
}
function setLink(id,url,text) {
  get(id).href=url;
  get(id).textContent=text;
}
function studyText(id) {
  const item=atlas.techniques[id], group=atlas.work[item.work], study=item.plan, main=item.methodSources[0];
  const ref=atlas.references[main];
  const bundle=routes[selected];
  const pilot=resultsFor(item);
  get("plan-label").textContent="Plan "+id+" / "+(pilot?"Pilot measured":"Proposed")+" · "+group.priority+" issue priority";
  const result=get("pilot-result");
  result.hidden=!pilot;
  result.replaceChildren();
  if (pilot) {
    const links=tag("div","links",link(pilot.url,"Explore the report →"));
    for (const url of pilot.methods) {
      const number=new URL(url).hash.slice(3);
      links.append(link(url,"Code & evidence · "+number));
    }
    for (const url of pilot.reports) {
      const name=new URL(url).pathname.split("/").at(-2);
      links.append(link(url,name+" · JSON ↗"));
    }
    result.append(tag("span","stamp","What happened in Forge"),tag("p","",pilot.summary),links);
  }
  get("plan-title").textContent=item.name;
  get("mechanism").textContent=item.explanation;
  get("permanent").href="#plan-"+id;
  setLink("baseline","techniques.html#t-"+item.basis,"Baseline · "+atlas.techniques[item.basis].name+" →");
  setLink("catalog","techniques.html#t-"+id,"Catalog entry →");
  get("inputs").replaceChildren(tag("span","stamp","Suggested inputs"),...suggestedInputs(id).map(
    input=>link(input.url,input.name+(input.role==="Evaluation only"?" · evaluation only":""),"input-link")));
  const stages=[
    ["Hold this fixed",study.control],
    ["Change one factor",item.check],
    ["Check Python and Rust",study.parity],
    ["Report",study.metric]
  ];
  get("steps").replaceChildren(...stages.map(([title,copy])=>tag("div","",tag("dt","",title),tag("dd","",copy))));
  get("study").replaceChildren(tag("span","stamp",ref.venue+" "+ref.year+" · "+study.read),
    tag("h3","","What the paper found"),tag("p","",study.finding),
    tag("div","links",link(ref.fullText,"Read the paper ↗"),link("references.html#ref-"+main,authorYear(ref)+" →")));
  get("limit").replaceChildren(tag("h3","","What could mislead you?"),tag("p","",item.scope),
    tag("div","links",link("#selection","Other approaches ↑"),link("techniques.html#work-"+item.work,"Related issue #"+group.issue+" →")));
  get("challenge").textContent=bundle.challenge;
  const companion=atlas.references[bundle.counterpoint];
  get("followup").replaceChildren(link(companion.url,companion.name+" ↗"),
    link("references.html#ref-"+bundle.counterpoint,authorYear(companion)+" →"));
  download("plan-file",id,bundle,[id]);
  for(const link of get("paths").children) {
    if(link.hash==="#plan-"+id)link.setAttribute("aria-current","step");
    else link.removeAttribute("aria-current");
  }
}
function activate(key,id) {
  const route=routes[key];
  if(selected!==key) {
    selected=key;
    selectSwitch("goals",key);
    get("question").textContent=route.question;
    get("start").textContent=route.start;
    setLink("prior",route.related,route.link+" →");
    get("paths").replaceChildren(...route.steps.map(number=>{
      const item=atlas.techniques[number];
      const a=link("#plan-"+number,tag("span","mono",number));
      const label=tag("strong","",item.name);
      if (item.status==="pilot" && item.evidence) label.append(tag("small","pilot-link","View pilot"));
      a.append(label,tag("span","arrow","↓"));
      return a;
    }));
    renderExample(key,route);
    download("path-file",key,route,route.steps);
  }
  studyText(id||route.steps[0]);
}
function navigate() {
  const hash=location.hash.slice(1);
  const id=hash.startsWith("plan-")?hash.slice(5):"";
  const route=Object.keys(routes).find(key=>routes[key].steps.includes(id));
  if(route) {
    activate(route,id);
    get("plan-title").focus({preventScroll:true});
    scrollHere(get("protocol"));
  } else if(Object.hasOwn(routes,hash)) {
    activate(hash);
    scrollHere(get("selection"));
  } else if(!selected || !hash) {
    activate("data");
  }
}
async function initPlanner() {
  [routes]=await Promise.all([json("research/strategies"),loadAtlas()]);
  const ids=Object.values(routes).flatMap(route=>route.steps);
  const pilots=ids.filter(id=>resultsFor(atlas.techniques[id])).length;
  get("plan-count").textContent=pilots+" have results from a Forge pilot.";
  const goals=get("goals");
  for (const [key,route] of Object.entries(routes)) {
    const button=tag("button","",route.name);
    button.type="button";
    button.dataset.value=key;
    button.onclick=()=>{
      if(location.hash==="#"+key)navigate();
      else location.hash=key;
    };
    goals.append(button);
  }
  get("notice").hidden=true;
  get("selection").hidden=false;
  window.addEventListener("hashchange",navigate);
  document.addEventListener("click",event=>{
    const a=event.target.closest("a");
    if(a && a.pathname===location.pathname && a.hash===location.hash && a.hash.startsWith("#plan-")) {
      event.preventDefault();
      navigate();
    }
  });
  navigate();
}
if(typeof document!=="undefined")initPlanner().catch(showError);
