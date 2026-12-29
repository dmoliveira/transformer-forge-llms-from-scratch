"use strict";
// The lessons and reading notes also work as ordinary HTML without the index.
const cards = Array.from(document.querySelectorAll(".watch-card"));
const clean = text => text.toLowerCase().normalize("NFKD").replace(/[^a-z0-9]/g,"");
function videos() {
  const track=get("video-track").value, needle=clean(get("video-query").value);
  let visible=0;
  for (const card of cards) {
    card.hidden = (track && track!==card.dataset.track) || !clean(card.textContent+" "+card.id).includes(needle);
    if(!card.hidden) visible++;
  }
  get("video-count").textContent=visible?visible+" of "+cards.length+" lessons":"No matching lessons. Try a topic or clear both filters.";
}
function resetVideos() {
  get("video-track").value="";
  get("video-query").value="";
  videos();
}
get("video-track").onchange=videos;
get("video-query").oninput=videos;
get("clear-video").onclick=resetVideos;
get("video-tools").hidden=false;
videos();

// Export the referenced versions. Dates on arXiv are first postings, not conference years.
function bibEntry(ref) {
  const escape = text => String(text).replace(/[&%$#_]/g, c=>"\\"+c);
  const arxiv = ref.publisher==="arXiv";
  const fields = {title:"{"+escape(ref.title)+"}", url:ref.url};
  let type="misc";
  if (ref.authors) {
    fields.author=ref.authors.map(a=>a.includes(",")?escape(a):"{"+escape(a)+"}").join(" and ");
    fields.year=ref.year;
  } else {
    fields.organization=escape(ref.publisher);
  }
  if (arxiv) {
    fields.archivePrefix="arXiv";
    fields.eprint=ref.key;
  } else if (ref.kind==="Report") {
    type="techreport";
    fields.institution=ref.publisher;
  } else if (ref.key==="dropout") {
    type="article";
    fields.journal=ref.publisher;
    fields.volume="15";
    fields.pages="1929--1958";
  } else if (ref.kind==="Paper") {
    type="inproceedings";
    fields.booktitle=ref.publisher;
    if (ref.pages) fields.pages=ref.pages;
    if (ref.doi) fields.doi=ref.doi;
  }
  const lines=Object.entries(fields).map(([key,value])=>"  "+key+" = {"+value+"}");
  return "@"+type+"{forge-"+ref.key+",\n"+lines.join(",\n")+"\n}";
}
function updateBib(records) {
  const save=get("reading-bib");
  if(save.href.startsWith("blob:")) URL.revokeObjectURL(save.href);
  save.hidden=!records.length;
  if(!records.length)return;
  const data=records.map(bibEntry).join("\n\n")+"\n";
  save.href=URL.createObjectURL(new Blob([data],{type:"application/x-bibtex;charset=utf-8"}));
  save.download="forge-reading-list.bib";
}

let references=[], filtered=[], pageNo=0;
const perShelf=10;
function sourceIndex() {
  const index=new Map(Object.entries(atlas.references).map(([key,ref])=>[key,{...ref,key,uses:[]}]));
  for (const [id,v] of Object.entries(atlas.techniques)) {
    const use={plan:v.plan?id:null,label:id+" · "+v.name,url:"techniques.html#t-"+id,type:id.startsWith("B")?"existing":"roadmap"};
    for(const ref of v.papers) index.get(ref).uses.push({...use,role:sourceRole(v,ref)});
  }
  for(const [id,s] of Object.entries(atlas.sources.streams)) {
    index.get(s.paper).uses.push({label:s.name,url:"corpora.html#source-"+id,type:"datasets",role:s.readingRole});
  }
  for(const s of atlas.sources.candidates) {
    index.get(s.paper).uses.push({label:s.name,url:"corpora.html#"+candidateId(s),type:"datasets",role:s.readingRole});
  }
  references=Array.from(index.values()).map(ref=>{
    const title=ref.title||ref.name;
    const authors=(ref.authors||[]).map(a=>a.split(", ").reverse().join(" "));
    const search=clean([ref.key,ref.name,title,ref.kind,ref.url,ref.publisher,ref.year,
      ...(ref.authors||[]),...authors,...ref.uses.map(u=>u.label)].join(" "));
    return {...ref,search,title};
  }).sort((a,b)=>a.title.localeCompare(b.title,"en"));
}
function refCard(ref) {
  const {key,title,kind,name,url,uses}=ref;
  const item=tag("article","reference-item");
  item.id="ref-"+key;
  const identifier=ref.publisher==="arXiv" ? "arXiv "+key : ref.publisher;
  const anchor=link("#"+item.id,"#","permalink");
  anchor.setAttribute("aria-label","Link to "+name);
  item.append(tag("div","line",tag("span","stamp",kind+" · "+identifier),anchor),
    tag("h3","",link(url,title+" ↗")));
  if (ref.authors) item.append(tag("div","byline",authorYear(ref)));
  if (ref.fullText) {
    const editions=tag("div","links",link(ref.fullText,"Full text · PDF ↗"));
    if (ref.doi) editions.append(link("https://doi.org/"+ref.doi,"DOI ↗"));
    for (const use of uses.filter(use=>use.plan && use.role==="Method")) {
      editions.append(link("strategies.html#plan-"+use.plan,"Study plan "+use.plan+" →"));
    }
    item.append(editions);
  }
  if(title!==name && !clean(title).includes(clean(name))) item.append(tag("small","",name));
  for(const [role,items] of d3.group(uses,u=>u.role)){
    const group=tag("div","links",tag("span","role-name",role),...items.map(u=>link(u.url,u.label,u.type)));
    item.append(group);
  }
  return item;
}
function shelf() {
  const count=filtered.length, start=pageNo*perShelf;
  get("refs").replaceChildren(...filtered.slice(start,start+perShelf).map(refCard));
  get("source-count").textContent=count?(start+1)+"–"+Math.min(start+perShelf,count)+" of "+count+" sources":
    "No matching sources. Try a method name, title or arXiv identifier.";
  get("ref-page").textContent="Page "+(pageNo+1)+" of "+Math.ceil(count/perShelf);
  get("ref-pager").hidden=count<=perShelf;
  get("back").disabled=pageNo===0;
  get("forward").disabled=start+perShelf>=count;
}
function filterSources(permalink) {
  const needle=clean(get("ref-query").value), kind=get("ref-kind").value, stage=get("ref-stage").value;
  const year=get("ref-year").value;
  filtered=references.filter(ref=>(!year||String(ref.year)===year)&&(!kind||kind===ref.kind)&&(stage==="planner"?planner.has(ref.key):!stage||ref.uses.some(u=>u.type===stage))&&ref.search.includes(needle));
  const index=filtered.findIndex(ref=>ref.key===permalink);
  pageNo=index<0?0:Math.floor(index/perShelf);
  get("reading-csv").hidden=!filtered.length;
  updateBib(filtered);
  if (filtered.length) csv("reading-csv","forge-reading-list",filtered.map(ref=>({
    id:ref.key,title:ref.title,short_name:ref.name,type:ref.kind,source:ref.url,
    authors:(ref.authors||[]).join(" | "),year:ref.year||"",publisher:ref.publisher,
    doi:ref.doi||"",pages:ref.pages||"",pdf:ref.fullText||"",
    roles:ref.uses.map(u=>u.role).join(" | "),
    related:ref.uses.map(u=>u.label).join(" | "),
    experiments:ref.uses.map(u=>new URL(u.url,location.href).href).join(" ")
  })));
  shelf();
}
function resetSources(key) {
  for(const id of ["ref-query","ref-kind","ref-stage","ref-year"])get(id).value="";
  filterSources(key);
}
function goToSource() {
  const id=location.hash.slice(1);
  if(!id)return;
  if(id==="study-sources"){
    for (const field of ["ref-query","ref-kind","ref-year"]) get(field).value="";
    get("ref-stage").value="planner";
    filterSources();
  }
  if(id.startsWith("watch-") && get(id)?.hidden)resetVideos();
  if(id.startsWith("ref-") && references.some(ref=>"ref-"+ref.key===id)){
    resetSources(id.slice(4));
  }
  scrollHere(get(id));
}
let planner = new Set();
async function initLibrary() {
  const [routes]=await Promise.all([json("research/strategies"),loadAtlas()]);
  planner=plannerPapers(routes);
  sourceIndex();
  const years=Array.from(new Set(references.map(r=>r.year).filter(Boolean))).sort((a,b)=>b-a);
  options("ref-year",[["","All years"],...years.map(y=>[String(y),String(y)])]);
  get("ref-year").onchange=()=>filterSources();
  get("ref-query").oninput=()=>filterSources();
  get("ref-kind").onchange=get("ref-stage").onchange=()=>filterSources();
  get("clear-sources").onclick=()=>resetSources();
  for(const [id,step] of [["back",-1],["forward",1]]) {
    get(id).onclick=()=>{
      pageNo+=step;
      shelf();
      scrollHere(get("source-count"));
      get("refs").querySelector("h3 a")?.focus({preventScroll:true});
    };
  }
  get("source-tools").hidden=false;
  filterSources();
  goToSource();
}
window.addEventListener("hashchange",goToSource);
document.querySelector('#study-sources a[href="#study-sources"]').addEventListener("click",()=>{
  if(location.hash==="#study-sources")goToSource();
});
initLibrary().catch(error=>{
  console.error(error);
  get("source-count").textContent="The interactive source index could not load. Use the JSON link or the reading notes below.";
});
