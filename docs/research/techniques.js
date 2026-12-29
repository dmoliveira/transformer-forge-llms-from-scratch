"use strict";

const statuses = {
  measured:["Measured","A report records this behavior. The result can be negative or inconclusive."],
  implemented:["In code","A working component with no isolated performance claim."],
  pilot:["Partial","A component or a limited pilot exists. The full proposal needs further testing."],
  proposed:["Proposed","A research question with a test plan. A related baseline may exist."]
};
const tierNotes = {
  P0:"Start here. Protect the evaluation set, balance the data and measure where capacity and time go.",
  P1:"Improve the baselines. Change one block, objective, schedule or evaluation condition at a time.",
  P2:"Explore new capabilities. Compare each with an existing control and include the cost of additional computation.",
  P3:"Integrate carefully. Require strong individual results or an independently verified reward before scaling."
};
const names = {
  "paired-001":"01 · Peak learning rate", "paired-002":"02 · Continued training",
  "paired-003":"03 · GPT-1 variants", "paired-004":"04 · GPT-2 variants",
  "paired-005":"05 · GPT-1 data mix", "paired-006":"06 · GPT-2 data mix"
};
let all, activePage = 0, matches = [], reportData;
const perPage = 10;
const label = v => ({postnorm:"Post-norm",prenorm:"Pre-norm",control:"Control",rotary:"RoPE",
  loop:"Loop",ordering:"Ordering",base:"Original",literature:"Books",math:"Math",logic:"Logic",
  baseline:"Baseline","lower-lr":"Lower LR",conservative:"Lower LR",mixed:"Higher LR"})[v] || v;

function pattern(mode) {
  const tiles = d3.cross(d3.range(12), d3.range(12)).map(([i,j]) => {
    const local = i >= j && i-j < 3;
    const far = i-j >= 3 && j === (i+1)%3;
    const show = mode === "dense" ? i >= j : local || (mode === "sparse" && far);
    return {i,j,show,remote:show && !local && mode === "sparse"};
  });
  const n = tiles.filter(t => t.show).length;
  const notes = {
    dense:"Each row is one query. It can read its own position and every earlier token.",
    local:"Each query sees the last three positions, including itself. Earlier facts can fall outside this window.",
    sparse:"Orange marks selected distant tokens. This illustration omits the time spent finding distant tokens."
  };
  const svg = diagram("pattern",192,192,mode+" attention over 12 positions. "+n+" visible query-key pairs.");
  const rects = svg.selectAll("rect").data(tiles).join("rect").attr("x",t=>t.j*16)
    .attr("y",t=>t.i*16).attr("width",13.2).attr("height",13.2).attr("rx",2.6)
    .attr("fill",t=>t.remote ? amber : t.show ? d3.interpolateRgb("#256d70",mint)(1-(t.i-t.j)/14) : "#243547");
  rects.append("title").text(t=>"Position "+(t.i+1)+(t.show?" reads ":" skips ")+(t.j+1));
  if (hasMotion) rects.attr("opacity",0.2).transition().duration(170).delay(t=>t.i*16).attr("opacity",1);
  get("edges").textContent = n;
  get("mask-note").textContent = notes[mode];
}

const groupOf = item => atlas.work[item.work];
function topicChart() {
  const areas = Array.from(d3.group(all, ([,v]) => v.area)).sort((a,b)=>b[1].length-a[1].length);
  const longest = d3.max(areas, a=>a[1].length);
  for (const [area, records] of areas) {
    const strip = tag("span","strip");
    const counts = [];
    for (const key of Object.keys(statuses)) {
      const n = records.filter(([,item])=>item.status===key).length;
      if (!n) continue;
      const band = tag("i",key);
      band.style.width = 100*n/longest+"%";
      band.title = n + " " + statuses[key][0].toLowerCase();
      strip.append(band);
      counts.push(band.title);
    }
    const button = tag("button","",titleCase(area),strip,tag("b","",records.length));
    button.setAttribute("aria-label",titleCase(area)+", "+counts.join(", "));
    button.dataset.value = area;
    button.onclick = () => {
      get("topic").value = get("topic").value === area ? "" : area;
      refresh();
    };
    get("areas").append(button);
  }
  get("key").replaceChildren(...Object.entries(statuses).map(([k,[s,desc]]) =>
    tag("p",k,tag("strong","",tag("span","dot"),s+" · "+all.filter(([,v])=>v.status===k).length+". "),desc)));
  options("topic",[["","All topics"],...areas.map(([k])=>[k,titleCase(k)])]);
  options("status",[["","All stages"],...Object.entries(statuses).map(([k,[v]])=>[k,v])]);
  options("priority",[["","All priorities"],...Object.keys(tierNotes).map(k=>[k,k])]);
  for (const key of ["status","topic","priority","scope"]) get(key).onchange = () => refresh();
  get("query").oninput = () => refresh();
  get("clear").onclick = () => {resetFilters();refresh();};
  for (const [key,dx] of [["prev",-1],["next",1]]) get(key).onclick = () => {
    activePage+=dx;
    showRows();
    scrollHere(get("found"));
  };
}
function resetFilters() {
  for (const key of ["query","topic","status","priority","scope"]) get(key).value = "";
}
function refresh() {
  const needle = get("query").value.trim().toLowerCase();
  const area = get("topic").value, state = get("status").value, priority = get("priority").value;
  matches = all.filter(([key,v])=>{
    const group=groupOf(v);
    const scope = get("scope").value;
    if (scope==="existing" && !key.startsWith("B")) return false;
    if (scope==="proposals" && key.startsWith("B")) return false;
    if (scope==="studies" && !v.plan) return false;
    if (state && v.status!==state || area && v.area!==area || priority && group?.priority!==priority) return false;
    const refs = v.papers.map(id=>[atlas.references[id].name,atlas.references[id].title,atlas.references[id].publisher,id,authorYear(atlas.references[id]),...(atlas.references[id].authors||[])].join(" ")).join(" ");
    return [key,v.name,v.area,v.explanation,v.check,v.scope,...Object.values(v.plan||{}),v.implementation,...(v.code||[]),refs,group?.title,group?.issue?"#"+group.issue:""].join(" ").toLowerCase().includes(needle);
  });
  selectSwitch("areas",area);
  activePage=0;
  showRows();
}
function pinnedCode(v, s) {
  return github+"/blob/"+v.revision+"/"+s.path+"#L"+s.first+"-L"+s.last;
}
function recordName(path) {
  return path.endsWith("/report.json") ? path.split("/")[1] : path.split("/").at(-1).slice(0,-5);
}
function note(label,text,cls="") {
  return tag("div","method-note "+cls,tag("h3","",label),tag("p","",text));
}
function stage(item) {
  return item.status==="pilot" && item.evidence ? "Pilot" : statuses[item.status][0];
}
function method([key,v]) {
  const g=groupOf(v);
  const row=tag("details");
  row.id="t-"+key;
  const state=tag("span","badge "+v.status,tag("span","dot"),stage(v));
  const topline=tag("summary","",tag("span","mono",key),tag("strong","",v.name),
    tag("span","subtle",titleCase(v.area)),state,tag("span",g?.priority||"mono",g?.priority||"—"));
  const detail=tag("div","detail method-body",tag("p","mechanism",v.explanation));
  const notes=tag("div","method-grid");
  if (g) {
    const plan=note("How to test it",v.check);
    const tracker=issue(v.work);
    if(v.plan) {
      const ref=atlas.references[v.methodSources[0]];
      const evidence=note("Published evidence · "+ref.venue+" "+ref.year,v.plan.finding);
      evidence.append(tag("div","links",link(ref.fullText,v.plan.read+" ↗")));
      notes.append(evidence);
      tracker.textContent="Related "+tracker.textContent.toLowerCase();
    }
    const links=tag("div","links",tracker,link("#work-"+v.work,"Plan & prerequisites"));
    if (v.plan) links.prepend(link("strategies.html#plan-"+key,"Open the Python and Rust plan →","watch-lesson"));
    if (v.basis) links.append(link("#t-"+v.basis,"Starting point · "+atlas.techniques[v.basis].name));
    if (v.evidence) links.append(link(v.evidence,"Inspect the pilot →"));
    for (const id of v.measured_methods || []) links.append(link("#t-"+id,id+" · "+atlas.techniques[id].name));
    if (v.pilot_summary) plan.append(tag("p","",v.pilot_summary));
    plan.append(links);
    notes.append(plan,note("Watch for",v.scope,"caution"));
  } else {
    const impl=note("Implementation",v.implementation);
    const code=tag("div","links code-lines");
    for (const s of v.trace) code.append(link(pinnedCode(v,s),s.path+" L"+s.first+"–"+s.last));
    for (const path of v.code.filter(p=>!v.trace.some(s=>s.path===p))) {
      code.append(link(github+"/blob/"+v.revision+"/"+path,path));
    }
    impl.append(code);
    const evidence=note(v.status==="measured"?"Evidence":"How to verify",v.check);
    const links=tag("div","links",link(v.evidence,v.status==="measured"?"See results →":"Open example →"));
    if (key==="B06") links.append(link("#position-check","Compare both studies →"));
    for (const path of v.records||[]) links.append(link(path,recordName(path)+" · JSON"));
    evidence.append(links);
    notes.append(impl,evidence,note("Limits",v.scope,"caution"));
  }
  const papers=tag("ul","readings");
  for (const id of v.papers) {
    const ref=atlas.references[id], role=sourceRole(v,id);
    const direct=paper(id);
    direct.textContent=(ref.title||ref.name)+" ↗";
    const citation=link("references.html#ref-"+id,authorYear(ref),"citation");
    citation.setAttribute("aria-label","Find "+ref.name+" in the reading library");
    papers.append(tag("li","",tag("span","role "+(role==="Method"?"origin":""),role),direct,citation));
  }
  const actions=tag("div","links method-actions",link("references.html#watch-"+v.lesson,"Related video & exercise →","watch-lesson"),
    link("#t-"+key,"Permalink"));
  if (v.trace) actions.append(link(github+"/tree/"+v.revision,"Source snapshot · "+v.revision.slice(0,7)));
  detail.append(notes,papers,actions);
  row.append(topline,detail);
  return row;
}
function showRows() {
  const start = activePage*perPage, n = matches.length;
  get("catalog-csv").hidden=!n;
  if (n) csv("catalog-csv","forge-techniques",matches.map(([id,item])=>({
    id:id.startsWith("B")?id:"T"+id,name:item.name,stage:stage(item),topic:item.area,
    priority:groupOf(item)?.priority || "",issue:item.work ? github+"/issues/"+groupOf(item).issue : "",
    explanation:item.explanation,check:item.check,reading:item.papers.map(p=>atlas.references[p].url).join(" "),
    video_guide:new URL("references.html#watch-"+item.lesson,location.href).href,limits:item.scope || "",
    pilot_summary:item.pilot_summary||"",
    measured_methods:(item.measured_methods||[]).join(" "),
    evidence:item.evidence ? new URL(item.evidence,location.href).href : "",
    implementation:item.implementation||"", revision:item.revision||"",
    lines:(item.trace||[]).map(s=>pinnedCode(item,s)).join(" "),
    records:(item.records||[]).map(path=>new URL(path,location.href).href).join(" "),
    source_roles:item.papers.map(id=>sourceRole(item,id)).join(" | "),
    experiment_plan:item.plan ? new URL("strategies.html#plan-"+id,location.href).href : "",
    published_finding:item.plan?.finding||"",source_location:item.plan?.read||"",
    control:item.plan?.control||"",runtime_check:item.plan?.parity||"",metrics:item.plan?.metric||""
  })));
  const subset=matches.slice(start,start+perPage);
  get("entries").replaceChildren(...subset.map(method));
  get("found").textContent = n ? (start+1)+"–"+(start+subset.length)+" of "+n+" entries" :
    "No matching entries. Reset the filters or try a broader search.";
  get("prev").disabled = activePage===0;
  get("next").disabled = start+perPage>=n;
  get("page").textContent=n?"Page "+(activePage+1)+" of "+Math.ceil(n/perPage):"";
}
function roadmap(tier) {
  get("tier-intro").textContent=tierNotes[tier];
  get("tier-link").textContent="Browse "+tier+" on GitHub ↗";
  get("tier-link").href=github+"/issues?q="+encodeURIComponent("is:issue label:research label:priority/"+tier);
  const groups=Object.entries(atlas.work).filter(([,g])=>g.priority===tier);
  get("work").replaceChildren(...groups.map(([key,g])=>{
    const summary=tag("summary","",tag("span","mono","#"+g.issue),tag("strong","",g.title),
      tag("span","subtle",titleCase(g.area)),tag("span","mono",g.steps.length+(g.steps.length===1?" step":" steps")));
    const steps=tag("div","links",...g.steps.map(k=>link("#t-"+k,k+" · "+atlas.techniques[k].name)));
    const deps=tag("div","links",issue(key));
    if (g.requires.length) deps.append("Builds on",...g.requires.map(k=>link("#work-"+k,"#"+atlas.work[k].issue)));
    const detail=tag("div","detail",tag("p","",g.question),tag("p","",tag("strong","","Completion test. "),g.acceptance),steps,deps);
    const row = tag("details","",summary,detail);
    row.id="work-"+key;
    return row;
  }));
}
function followAnchor() {
  const hash=location.hash.slice(1);
  if(!hash) return;
  if (["existing","proposals","studies"].includes(hash)) {
    resetFilters();
    get("scope").value=hash;
    refresh();
    scrollHere(get("catalog"));
    return;
  }
  const item=all.findIndex(([key])=>"t-"+key===hash);
  const work=Object.entries(atlas.work).find(([key])=>"work-"+key===hash);
  if (item>=0) {
    resetFilters();
    matches=all;
    activePage=Math.floor(item/perPage);
    selectSwitch("areas","");
    showRows();
  } else if (work) {
    const tier=work[1].priority;
    selectSwitch("tiers",tier);
    roadmap(tier);
  }
  const el = get(hash);
  if (el instanceof HTMLDetailsElement) el.open=true;
  if(hash==="catalog"){resetFilters();refresh();}
  if(hash==="queue"){selectSwitch("tiers","P0");roadmap("P0");}
  scrollHere(el);
}

function calculate() {
  const width=+get("rank").value, vocab=+get("vocab").value;
  const base=40478*64, rest=2692608-base;
  const proposed=width*vocab+(width===64?0:width*64);
  const dest=get("parameters");
  dest.replaceChildren();
  for (const [label,n] of [["Reference",base],["Selected design",proposed]]) {
    const sum=n+rest;
    const stack=tag("div","bars");
    for (const k of [n,rest]) {
      const part=tag("span");
      part.style.width=100*k/(base+rest)+"%";
      stack.append(part);
    }
    dest.append(tag("div","line",tag("strong","",label+" · "+int(sum)+" parameters"),tag("span","rs",percent(n/sum)+" in embeddings")),stack);
  }
  dest.append(tag("div","line",tag("span","rs",int(proposed)+" table + projection"),tag("span","",int(rest)+" elsewhere"),
    tag("strong","",int(base-proposed)+" freed")));
}
function plotResult() {
  if(!reportData)return;
  const {metadata:meta,runs}=reportData;
  const series=meta.settings.iterations.map(({name})=>({name,py:runs[name+"-python"].test.loss,rs:runs[name+"-rust"].test.loss}));
  const width=Math.max(218,get("trajectory").clientWidth),height=263;
  const svg=diagram("trajectory",width,height,"Python and Rust test loss per step. Exact values follow in the table.");
  const x=d3.scalePoint().domain(series.map(v=>v.name)).range([55,width-22]).padding(.17);
  const [min,max]=d3.extent(series.flatMap(v=>[v.py,v.rs]));
  const margin=Math.max((max-min)*.13,.002);
  const y=d3.scaleLinear().domain([min-margin,max+margin]).nice().range([215,14]);
  svg.append("g").attr("transform","translate(48,0)").call(d3.axisLeft(y).ticks(5).tickSize(53-width).tickFormat(d3.format(".3f")));
  svg.selectAll(".tick line").attr("stroke","#304557");
  svg.select(".domain").remove();
  svg.append("g").attr("transform","translate(0,218)").call(d3.axisBottom(x).tickSize(0)
    .tickFormat((k,i)=>width<550?String(i+1):label(k))).selectAll("text").attr("dy","1.5em");
  svg.selectAll("text").attr("font-size",width<420?10:12);
  for (const [key,color] of [["py",amber],["rs",mint]]) {
    const line=d3.line().x(v=>x(v.name)).y(v=>y(v[key]));
    svg.append("path").attr("d",line(series)).attr("fill","none").attr("stroke",color).attr("stroke-width",key==="py"?4:2)
      .attr("stroke-dasharray",key==="rs"?"5 5":null);
    svg.append("g").selectAll("path").data(series).join("path")
      .attr("transform",v=>"translate("+x(v.name)+","+y(v[key])+")")
      .attr("d",d3.symbol(key==="py"?d3.symbolCircle:d3.symbolDiamond,key==="py"?145:49))
      .attr("fill",color).attr("stroke","#0e1822")
      .append("title").text(v=>label(v.name)+" · "+key+" "+decimal(v[key]));
  }
  const delta=(i,k)=>i?change(series[i][k]-series[i-1][k]):"—";
  table("measurements","Loss and change from the preceding iteration",["Iteration","Python","Δ Python","Rust","Δ Rust","Rust − Python"],
    series.map((v,i)=>[(i+1)+" · "+label(v.name),decimal(v.py),delta(i,"py"),decimal(v.rs),delta(i,"rs"),d3.format("+.2e")(v.rs-v.py)]));
  get("budget").textContent=int(meta.settings.steps)+" updates and "+int(runs[series[0].name+"-python"].train_tokens)+
    " training targets per run. "+int(runs[series[0].name+"-python"].test.tokens)+" test targets · "+reportData.sample+
    " windows · "+reportData.aggregate.toLowerCase()+". The y-axis is fitted to this experiment. Nearly identical scores overlap. The table uses unrounded values for changes.";
  csv("trial-csv",reportData.id+"-"+reportData.sample+"-loss",series.map((v,i)=>({
    suite:reportData.id,windows:reportData.sample,aggregation:reportData.aggregate,iteration:v.name,steps:meta.settings.steps,training_targets:runs[v.name+"-python"].train_tokens,
    python_loss:v.py,rust_loss:v.rs,python_change:i?v.py-series[i-1].py:"",
    rust_change:i?v.rs-series[i-1].rs:"",rust_minus_python:v.rs-v.py
  })));
  const last=series.at(-1),first=series[0];
  const loss = ["py","rs"].map(k=>change(last[k]-first[k]));
  const note={
    "paired-001":"Halving the learning rate increased test loss at this short budget.",
    "paired-002":"Both learning rates start from the same TinyStories checkpoint. Compare them within this budget.",
    "paired-003":"Switching the GPT-1 checkpoint to rotary positions raised loss in this run. The loop also costs an extra pass.",
    "paired-004":"The pre-norm and rotary steps both lower test loss here. Repeating the stack raises it slightly.",
    "paired-005":"Average loss fell on the 12-source mixture. All four original sources regressed and frozen decisions stayed at 50%.",
    "paired-006":"All four stages start from the GPT-2 rotary parent. This suite has a different training history from GPT-1."
  };
  get("finding").textContent="First to last · "+loss[0]+" nats/token in Python and "+loss[1]+" in Rust. "+(note[reportData.id]||"");
}
async function loadReport() {
  const suite=get("suite").value;
  const sample=get("sample").value;
  get("which-rows").hidden=!hasScreen(suite);
  reportData=null;
  for (const el of ["raw","report","trial-csv"]) get(el).hidden=true;
  for (const el of ["trajectory","measurements","finding"]) get(el).replaceChildren();
  get("budget").textContent="Loading results…";
  const data=await scoreView(suite,sample);
  if(get("suite").value!==suite || get("sample").value!==sample)return;
  reportData=data;
  get("measurements").dataset.suite=suite;
  get("measurements").dataset.sample=data.sample;
  get("raw").href=data.raw;
  get("report").href=data.report;
  for (const el of ["raw","report","trial-csv"]) get(el).hidden=false;
  plotResult();
}
function sketch(kind) {
  const designs = {
    subq: {
      heading:"Look up distant evidence",
      desc:"Each query reads a local window and asks an index for a few remote blocks. The index must use only earlier positions. A selector that scans all blocks for every token can leave the total work quadratic.",
      test:"Double context length while holding the read budget fixed. Measure retrieval recall and time spent building, querying and updating the index.",
      steps:["25","28","70"], paper:"subq",
      nodes:[[180,22,"Current query"],[83,94,"Local window"],[277,94,"Past-only index"],[277,155,"Selected blocks"],[180,220,"Attention output"]],
      arrows:["M180,42V58H83V73","M180,58H277V73","M277,114V134","M83,114V182H148V199","M277,175V182H212V199"]
    },
    jepa: {
      heading:"Predict a related representation",
      desc:"The decoder reads the question. A separate training path encodes the target solution. An auxiliary predictor learns to match that representation, while the language head still learns to emit tokens. The solution path is removed at inference.",
      test:"Compare decoded answers with a language-only control and a shuffled-target control. Check for collapsed representations even when embedding loss improves.",
      steps:["31","32","72"], paper:"2509.14252",
      nodes:[[83,22,"Question"],[277,22,"Solution"],[83,90,"Decoder"],[277,90,"Target encoder"],[83,155,"Predictor"],[277,155,"Target vector"],[83,224,"Token loss"],[277,224,"Embedding loss"]],
      arrows:["M83,42V69","M277,42V69","M83,110V134","M277,110V134","M277,175V203","M83,175V188H244V203","M161,90H178V224H162"]
    },
    depth: {
      heading:"Reuse a reasoning block",
      desc:"A persistent question representation and an evolving state feed the same block again. Extra passes reuse weights but require additional work. Forge has a fixed two-pass baseline. The learned stopping gate shown here is a proposal.",
      test:"Compare the adaptive loop with fixed passes and an equally expensive deeper model. Count every executed pass, including unsuccessful ones.",
      steps:["B12","33","34"], paper:"2502.05171",
      nodes:[[113,22,"Question state"],[113,89,"Shared block"],[113,157,"Stop gate"],[113,225,"Answer"],[275,124,"Refine"]],
      arrows:["M113,42V68","M113,109V136","M113,177V204","M191,157H275V145","M275,104V89H192"]
    }
  };
  const d=designs[kind];
  const drawing=tag("div");
  drawing.id="diagram";
  const words=tag("div","",tag("p","badge","Proposed design"),tag("h3","",d.heading),
    tag("p","",d.desc),tag("p","",tag("strong","","Test. "),d.test),sourceLinks(d.steps),tag("p","",paper(d.paper)));
  get("sketch").replaceChildren(drawing,words);
  const svg=diagram("diagram",360,250,d.heading+". "+d.desc);
  svg.append("defs").append("marker").attr("id","tip").attr("viewBox","0 0 10 10")
    .attr("refX","9").attr("refY","5").attr("markerWidth","5").attr("markerHeight","5")
    .attr("orient","auto").append("path").attr("d","M 0 0 L 10 5 L 0 10 Z").attr("fill",pale);
  svg.selectAll("path.path").data(d.arrows).join("path").attr("class","path").attr("d",v=>v)
    .attr("stroke",pale).attr("stroke-width",1.5).attr("fill","none").attr("marker-end","url(#tip)");
  for (const [i,[x,y,t]] of d.nodes.entries()) {
    const color = i===0?mint:(x>200 || t==="Stop gate")?lilac:y>200?amber:pale;
    const half = t==="Refine"?50:77;
    const g=svg.append("g").attr("transform","translate("+x+","+y+")");
    g.append("rect").attr("x",-half).attr("y",-19).attr("rx",8).attr("width",2*half).attr("height",38)
      .attr("fill",color).attr("fill-opacity",.09).attr("stroke",color);
    g.append("text").attr("text-anchor","middle").attr("dy",".34em").style("fill",color).style("font-size","13px").text(t);
  }
}
// Isolate the position change inside each study. Show both signs on the same scale.
async function positionCheck() {
  const studies=await Promise.all(["paired-003","paired-004"].map(id=>scoreView(id,"original")));
  const baseline=studies[0].metadata;
  const rows=studies.map((study,i)=>{
    const meta=study.metadata;
    const sameTests=Object.entries(baseline.datasets).every(([key,d])=>
      d.test_sha256 && d.test_sha256===meta.datasets[key]?.test_sha256);
    if(!sameTests || Object.keys(meta.datasets).length!==4 || !meta.tokenizer_sha256 ||
       meta.tokenizer_sha256!==baseline.tokenizer_sha256 || !meta.init_sha256 ||
       Boolean(meta.settings.initial)!==(i===0) ||
       (i && meta.starts.control.init_sha256!==meta.starts.rotary.init_sha256)) {
      throw Error("The paired inputs or starting weights have changed.");
    }
    const pool=d3.sum(Object.values(meta.datasets),d=>d.train_tokens);
    const values=["python","rust"].map(engine=>{
      const control=study.runs["control-"+engine], rotary=study.runs["rotary-"+engine];
      const fields=new Set([...Object.keys(control.config),...Object.keys(rotary.config)]);
      const sameSettings=[...fields].every(k=>k==="rotary" || control.config[k]===rotary.config[k]);
      if(!sameSettings || control.config.rotary!==false || rotary.config.rotary!==true ||
         ![control,rotary].every(v=>v.train_tokens===51200 && v.test.tokens===16384) ||
         study.metadata.settings.steps!==400 || study.metadata.settings.seed!==73) {
        throw Error("The position comparison needs a review of the run settings.");
      }
      return {base:control.test.loss,rope:rotary.test.loss,delta:rotary.test.loss-control.test.loss};
    });
    return {study,values,pool,family:i?"GPT-2 Mini":"GPT-1 Mini", start:i?"From scratch":"From a checkpoint"};
  });
  const extent=d3.max(rows.flatMap(row=>row.values.map(r=>Math.abs(r.delta))))||1;
  const grid=get("position-grid");
  for(const row of rows){
    const {study,values,family,start}=row;
    const label=tag("div","line",tag("h4","",family),tag("span","fine",start));
    const card=tag("div","rope-result",label);
    for(const [i,result] of values.entries()) {
      const sign=result.delta<0?"lower":"higher";
      const engine=i?"Rust":"Python";
      const config=(key,value)=>{
        const path="experiments/"+study.id+"/"+key+"-"+engine.toLowerCase()+"/config.json";
        const a=link(path,decimal(value));
        a.title=family+" · "+engine+" · "+key+" configuration";
        a.setAttribute("aria-label",a.title+", loss "+decimal(value));
        return a;
      };
      const caption=tag("div","line",tag("span","",engine),
        tag("span","mono",config("control",result.base)," → ",config("rotary",result.rope)),
        tag("strong",sign,change(result.delta)));
      const axis=tag("div","delta-axis");
      axis.setAttribute("aria-hidden","true");
      const bar=tag("i",sign);
      bar.style.width=Math.abs(result.delta)*49/extent+"%";
      axis.append(bar);
      card.append(caption,axis);
    }
    card.append(tag("p","fine","Available training pool · "+int(row.pool)+" tokens"),
      tag("div","links",link(study.report,study.id+" report →"),link(study.raw,"Source JSON")));
    grid.append(card);
  }
  get("position-state").textContent="Each row shows control → RoPE. Select a loss to inspect that run’s configuration. Left of zero means lower loss. Both cards use the same scale and round only after subtraction.";
}

async function init() {
  wireSwitch("modes",pattern,"dense");
  await loadAtlas();
  all=Object.entries(atlas.techniques).sort(([a],[b]) =>
    Number(!a.startsWith("B"))-Number(!b.startsWith("B")) || a.localeCompare(b,"en",{numeric:true}));
  const packages=Object.values(atlas.work);
  const baseline=all.filter(([k])=>k.startsWith("B")).length;
  figures([["#existing",baseline,"Existing techniques"],["#proposals",all.length-baseline,"Roadmap experiments"],
    ["#queue",packages.length,"Implementation issues"],["#results",atlas.suites.length,"Paired language studies"]]);
  topicChart();
  refresh();
  switches("tiers",Object.keys(tierNotes).map(k=>[k,k+" · "+packages.filter(g=>g.priority===k).length+" issues"]));
  wireSwitch("tiers",roadmap,"P0");
  wireSwitch("sketches",sketch,"subq");
  get("vocab").onchange=get("rank").onchange=calculate;
  get("default").onclick=()=>{get("vocab").value="40478";get("rank").value="16";calculate();};
  calculate();
  options("suite",atlas.suites.map(k=>[k,names[k]||k]),"paired-004");
  get("suite").onchange=get("sample").onchange=()=>loadReport().catch(showError);
  await Promise.all([loadReport(),positionCheck().catch(error=>{
    console.error(error);
    get("position-state").textContent="The two matched reports could not be verified. Use the original experiment links above.";
  })]);
  onWidth("trajectory",plotResult);
  get("notice").hidden=true;
  window.addEventListener("hashchange",followAnchor);
  // Allow reopening the same link after changing the search or collapsing a row.
  document.addEventListener("click",e=>{
    const a=e.target.closest("a");
    if (a && a.pathname===location.pathname && a.hash===location.hash && a.hash) {
      e.preventDefault(); followAnchor();
    }
  });
  followAnchor();
}
init().catch(showError);
