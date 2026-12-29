"use strict";
let inventory, proofSet, expansion, snapshot, streams, report;
const stages=["base","literature","math","logic"];
const stagesText=["Original four","Add books","Add math","Add logic & science"];
const tones={Stories:"#f9d973",Reference:"#81bfff",Books:lilac,Science:"#fc96bb",Math:mint,Logic:amber};
const short=d3.format(".3~s");
const sum = (list,key) => d3.sum(list, v=>v[key].train);

function wheel(unit) {
  const groups=d3.rollups(streams, rows=>sum(rows,unit), s=>s.group).sort((a,b)=>b[1]-a[1]);
  const total=sum(streams,unit);
  const svg=diagram("wheel",210,210,"Share of "+int(total)+" training "+(unit==="tokens"?"tokens":"records")+" by domain");
  const root=svg.append("g").attr("transform","translate(105,105)");
  const arc=d3.arc().innerRadius(71).outerRadius(100).cornerRadius(3);
  const slices=d3.pie().sort(null).padAngle(0.006).value(v=>v[1])(groups);
  const parts=root.selectAll("path").data(slices).join("path").attr("fill",d=>tones[d.data[0]]).attr("d",arc);
  parts.append("title").text(d=>d.data[0]+" · "+int(d.data[1])+" · "+d3.format(".2%")(d.data[1]/total));
  if(hasMotion) parts.attr("opacity",.4).transition().duration(260).attr("opacity",1);
  root.append("text").attr("text-anchor","middle").attr("y",4).style("fill",mint)
    .style("font","700 26px system-ui").text(short(total));
  root.append("text").attr("text-anchor","middle").attr("y",27).attr("font-size","13")
    .text(unit==="tokens"?"tokens":"records");
  get("segments").replaceChildren(...groups.map(([key,n])=>{
    const dot=tag("i","dot");
    dot.style.background=tones[key];
    const row=tag("div","",tag("span","",dot,key),tag("b","",percent(n/total)));
    row.title=int(n);
    return row;
  }));
}
function datasetLink(item) {
  return link("https://huggingface.co/datasets/"+item.source.repo,item.name+" ↗");
}
function describe() {
  const item=streams.find(s=>s.id===get("inspect").value);
  const upstream="https://huggingface.co/datasets/"+item.source.repo;
  const receipt=tag("div","line",tag("h2","",item.name),tag("span","stamp",item.group));
  get("detail").replaceChildren(receipt,tag("p","",item.note),tag("p","fine","Card terms · "+item.source.license),
    tag("div","links",link(upstream,"Dataset card ↗"),
      link(upstream+"/tree/"+item.source.revision,"Revision "+item.source.revision.slice(0,9)+" ↗"),
      link("data.html#combined","Training command →"),link("#source-"+item.id,"Permalink")),
    tag("p","",link(atlas.references[item.paper].url,item.readingRole+" · "+atlas.references[item.paper].name+" ↗")),
    tag("p","label","Related experiments"),sourceLinks(item.steps));
}
function listSources() {
  const filter=get("domain").value, sort=get("sort").value;
  const rows=streams.filter(s=>!filter||filter===s.group);
  const value=s=>sort==="average"?s.tokens.train/s.documents.train:s[sort].train;
  rows.sort((a,b)=>sort==="name"?a.name.localeCompare(b.name):value(b)-value(a));
  const count=sum(rows,"tokens"), max=d3.max(rows,s=>s.tokens.train);
  get("subset").textContent=rows.length+" "+(rows.length===1?"stream":"streams")+" · "+int(count)+
    " training tokens · "+percent(count/inventory.training_tokens)+" of all available tokens";
  table("available","Available streams by source and split",["Stream","Train tokens","Train records","Tokens / record","Valid tokens","Valid records"],
    rows.map(s=>[datasetLink(s),tag("div","",int(s.tokens.train),bar(s.tokens.train/max,tones[s.group])),
      int(s.documents.train),d3.format(",.1f")(s.tokens.train/s.documents.train),int(s.tokens.validation),int(s.documents.validation)]));
  csv("source-csv","forge-inventory",rows.map(s=>({
    stream:s.id,name:s.name,domain:s.group,train_tokens:s.tokens.train,train_records:s.documents.train,
    tokens_per_record:s.tokens.train/s.documents.train,validation_tokens:s.tokens.validation,
    validation_records:s.documents.validation,repository:s.source.repo,revision:s.source.revision,
    terms:s.source.license,reading_role:s.readingRole,reading:atlas.references[s.paper].url
  })));
  const previous=get("inspect").value;
  options("inspect",rows.map(s=>[s.id,s.name]),rows.some(s=>s.id===previous)?previous:rows[0].id);
  describe();
}
function proofs() {
  const sample=proofSet.sampling.train;
  const data=Object.entries(sample.depth).map(([k,value])=>[+k,value]).sort((a,b)=>a[0]-b[0]);
  const width=Math.max(210,get("depths").clientWidth);
  const svg=diagram("depths",width,22+data.length*26,"Derived training steps by depth, from one to ten");
  const x=d3.scaleLinear([0,d3.max(data,d=>d[1])],[0,width-105]);
  svg.append("text").attr("x",1).attr("y",13).attr("font-size",11).text("Depth");
  svg.append("text").attr("x",width-1).attr("y",13).attr("font-size",11).attr("text-anchor","end").text("Training steps");
  for(const [i,[level,value]] of data.entries()){
    const row=svg.append("g").attr("transform","translate(0,"+(24+i*26)+")");
    row.append("text").attr("x",12).attr("y",13).attr("font-size",12).text(level);
    row.append("rect").attr("x",38).attr("rx",3).attr("y",2).attr("height",14)
      .attr("width",Math.max(.8,x(value))).attr("fill",level<=2?mint:lilac);
    row.append("text").attr("x",width-1).attr("y",13).attr("text-anchor","end").attr("font-size",12).text(int(value));
  }
  get("deduction").replaceChildren(tag("h2","",percent((sample.depth[1]+sample.depth[2])/sample.steps)+" at depth 1 or 2"),
    tag("p","",int(sample.steps)+" deductions from "+int(sample.documents)+" training theories contribute "+
      int(proofSet.tokens.train)+" optional tokens. They reuse RuleTaker and are excluded from the independent library count."),
    tag("p","","Deep examples are scarce. Hold out entire theories and report accuracy by proof depth before drawing conclusions about multi-step reasoning."),
    tag("div","links",link("data.html#proofs","How the steps were built"),link("proofs.json","Depth counts ↓"),technique("32")));
}

function stageOptions() {
  const i=stages.indexOf(get("from").value);
  const previous=get("to").value;
  options("to",stages.slice(i+1).map((s,n)=>[s,stagesText[i+n+1]]),stages.indexOf(previous)>i?previous:"logic");
  paintLoss();
}
function paintLoss() {
  if(!report)return;
  const a=get("from").value,b=get("to").value;
  const runs=report.runs;
  const ids=Object.keys(runs[a+"-python"].datasets);
  const data=ids.concat(["all"]).map(id=>{
    const values=["python","rust"].map(engine=>{
      const stats=stage=>id==="all"?runs[stage+"-"+engine].test:runs[stage+"-"+engine].datasets[id];
      return [stats(a).loss,stats(b).loss,stats(b).loss-stats(a).loss];
    });
    return {name:id==="all"?report.aggregate:atlas.sources.streams[id].name,values};
  });
  const peak=d3.max(data.flatMap(d=>d.values.map(vals=>Math.abs(vals[2]))))||1;
  const deltaCell=v=>{
    const cell=tag("span",v<=0?"rs":"py",change(v));
    cell.style.padding=".34rem .54rem";
    cell.style.borderRadius="5px";
    cell.style.background=d3.interpolateRgb("#142130",v<=0?"#0a574c":"#633422")(Math.abs(v)/peak);
    return cell;
  };
  table("heatmap","Earlier and later test loss per source in nats per token",
    ["Test source","Python · before","After","Δ Python","Rust · before","After","Δ Rust"],
    data.map(d=>[d.name,...d.values.flatMap(([start,end,diff])=>[decimal(start),decimal(end),deltaCell(diff)])]));
  csv("impact-csv",report.id+"-"+report.sample+"-"+a+"-"+b,data.map(({name,values:[py,rs]})=>({
    suite:report.id,windows:report.sample,aggregation:report.aggregate,source:name,from:a,to:b,python_before:py[0],python_after:py[1],
    python_change:py[2],rust_before:rs[0],rust_after:rs[1],rust_change:rs[2]
  })));
  const pool=d3.sum(Object.values(report.metadata.pools[b].tokens));
  const run=runs[b+"-python"];
  const better=data.slice(0,-1).filter(r=>r.values.every(vals=>vals[2]<0)).length;
  get("summary").textContent=better+" of "+ids.length+" sources improved in both implementations. Each later run sampled "+
    int(run.train_tokens)+" targets from a "+int(pool)+"-token pool and scored "+int(run.test.tokens)+
    " test targets. "+report.aggregate+". Colors scale to this comparison. The decision probes in the report measure a separate skill.";
  get("full").href=report.report;
  get("full").textContent=report.sample==="screened"?"Screened report ↗":"Original report ↗";
  get("heatmap").dataset.suite=report.id;
  get("heatmap").dataset.sample=report.sample;
}
async function loadLoss() {
  const name=get("family").value;
  const sample=get("sample").value;
  report=null;
  get("impact-csv").hidden=get("full").hidden=true;
  get("heatmap").replaceChildren();
  get("summary").textContent="Loading test windows…";
  const data=await scoreView(name,sample);
  if (name!==get("family").value || sample!==get("sample").value) return;
  get("impact-csv").hidden=get("full").hidden=false;
  report=data;
  paintLoss();
}
function plan() {
  const specs=atlas.sources.expansion;
  const sums=d3.rollup(snapshot.rows,a=>d3.sum(a,r=>r.train),r=>r.source);
  const packed=d3.sum(sums.values());
  const ordered=Object.entries(expansion).sort(([,a],[,b])=>b.target-a.target);
  const target=d3.sum(ordered,([,s])=>s.target);
  const size=src=>d3.sum(src.shards,p=>p.size)/1e9;
  const totalFiles=d3.sum(ordered,([,src])=>src.shards.length);
  table("planned","Planned allocation and separate packed snapshot",
    ["Source","Target share","Target tokens","Packed IDs","Files in plan","Source GB","Study"],
    ordered.map(([k,src])=>{
      const share=src.target/target;
      const row=specs[k];
      return [link("https://huggingface.co/datasets/"+src.repo,row.name+" ↗"),
        tag("div","",percent(share),bar(share,amber)),int(src.target),int(sums.get(k)||0),
        src.shards.length,size(src).toFixed(2),link("techniques.html#t-"+row.steps[0],atlas.techniques[row.steps[0]].name)];
    }));
  const when=snapshot.began.slice(0,10)+" at "+snapshot.began.slice(11,16)+" UTC";
  const top=tag("strong","",int(packed)+" training IDs recorded · "+d3.format(".2%")(packed/target)+" of target.");
  get("allocation").replaceChildren(top," The ",link("research/packed.json","inventory scan")," began on "+when+
    " and covers "+snapshot.rows.length+" completed packed shards. We checked the plan, tokenizer, file lengths, vocabulary range and every split checksum. The "+
    totalFiles+" source files in the full plan total "+d3.sum(ordered,([,src])=>size(src)).toFixed(2)+" GB before processing. ",link("data.html#pack-recovery","Read about the recovered reasoning split →"));
  const notes=tag("details","plan-notes",tag("summary","",tag("strong","","Study design for each planned source")));
  const body=tag("div","detail");
  for(const [k] of ordered) {
    const s=specs[k];
    const row=tag("p","",tag("strong","",s.name+". "),s.note," ");
    s.steps.forEach((id,i)=>{if(i)row.append(" · ");row.append(technique(id));});
    body.append(row);
  }
  notes.append(body);
  get("allocation").after(notes);
}
function candidates(role) {
  const ideas=atlas.sources.candidates.filter(s=>role==="All"||role===s.role);
  get("candidate-count").textContent=ideas.length+" suggestions · metadata reviewed "+atlas.sources.reviewed+
    " · counts describe different units and must not be added together.";
  get("ideas").replaceChildren(...ideas.map(s=>{
    const badge=tag("span","stamp"+(s.role==="Evaluation only"?" test":""),s.role);
    const source=s.source===s.url?[]:[link(s.source,"Count source ↗")];
    const card=tag("article","card",badge,tag("h3","",link(s.url,s.name+" ↗")),tag("strong","",s.scope),
      tag("p","",s.note),tag("div","links",...source,link(atlas.references[s.paper].url,s.readingRole+" · "+atlas.references[s.paper].name+" ↗")),
      sourceLinks(s.steps),tag("div","links",...Array.from(new Set(s.steps.map(id=>atlas.techniques[id].work)),issue),
        link("#"+candidateId(s),"Permalink")));
    card.id=candidateId(s);
    return card;
  }));
}
function showSource() {
  const hash=location.hash.slice(1);
  if(hash.startsWith("source-")){
    const key=hash.slice(7);
    const item=streams.find(s=>s.id===key);
    if(!item)return;
    if(!Array.from(get("inspect").options).some(option=>option.value===key)){
      get("domain").value="";
      listSources();
    }
    get("inspect").value=key;
    describe();
    scrollHere(get("inspect").closest(".toolbox"));
    return;
  }
  if(hash.startsWith("candidate-") && !get(hash) && atlas.sources.candidates.some(s=>candidateId(s)===hash)) {
    selectSwitch("uses","All");
    candidates("All");
  }
  scrollHere(get(hash));
}
async function init() {
  await loadAtlas();
  [inventory,proofSet,expansion,snapshot]=await Promise.all(["combined","proofs","mix-10b","research/packed"].map(json));
  streams=Object.entries(inventory.sources).map(([id,item])=>({id,...item,...atlas.sources.streams[id]}));
  figures([["#inventory",int(inventory.training_tokens),"Training tokens"],["#inventory",int(sum(streams,"documents")),"Training records"],
    ["#inventory",streams.length,"Available streams"],["#candidates",atlas.sources.candidates.length,"Suggested datasets & tests"]]);
  wireSwitch("units",wheel,"tokens");
  options("domain",[["","All domains"],...Object.keys(tones).map(k=>[k,k])]);
  get("domain").onchange=get("sort").onchange=listSources;
  get("inspect").onchange=describe;
  listSources();
  proofs();
  onWidth("depths",proofs);
  const suites=atlas.suites.filter(s=>["paired-005","paired-006"].includes(s));
  options("family",suites.map(s=>[s,s==="paired-005"?"GPT-1 Mini":"GPT-2 Mini"]));
  get("family").onchange=get("sample").onchange=()=>loadLoss().catch(showError);
  options("from",stages.slice(0,-1).map((k,i)=>[k,stagesText[i]]));
  get("from").onchange=stageOptions;
  get("to").onchange=paintLoss;
  stageOptions();
  plan();
  switches("uses",["All","Pretraining","Supervision","Evaluation only"].map(k=>[k,k]));
  wireSwitch("uses",candidates,"All");
  await loadLoss();
  get("notice").hidden=true;
  window.addEventListener("hashchange",showSource);
  showSource();
}
init().catch(showError);
