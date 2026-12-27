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

let references=[], filtered=[], pageNo=0;
const perShelf=10;
function sourceIndex() {
  const index=new Map(Object.entries(atlas.references).map(([key,ref])=>[key,{...ref,key,uses:[]}]));
  for (const [id,v] of Object.entries(atlas.techniques)) {
    const use={label:id+" · "+v.name,url:"techniques.html#t-"+id,type:id.startsWith("B")?"existing":"roadmap"};
    for(const ref of v.papers) index.get(ref).uses.push(use);
  }
  for(const [id,s] of Object.entries(atlas.sources.streams)) {
    index.get(s.paper).uses.push({label:s.name,url:"corpora.html#source-"+id,type:"datasets"});
  }
  for(const s of atlas.sources.candidates) {
    index.get(s.paper).uses.push({label:s.name,url:"corpora.html#"+candidateId(s),type:"datasets"});
  }
  references=Array.from(index.values()).map(ref=>{
    const title=ref.title||ref.name;
    const search=clean([ref.key,ref.name,title,ref.kind,ref.url,...ref.uses.map(u=>u.label)].join(" "));
    return {...ref,search,title};
  }).sort((a,b)=>a.title.localeCompare(b.title,"en"));
}
function refCard(ref) {
  const {key,title,kind,name,url,uses}=ref;
  const item=tag("article","reference-item");
  item.id="ref-"+key;
  const identifier=url.startsWith("https://arxiv.org/abs/")?"arXiv "+key:new URL(url).hostname;
  const anchor=link("#"+item.id,"#","permalink");
  anchor.setAttribute("aria-label","Link to "+name);
  item.append(tag("div","line",tag("span","stamp",kind+" · "+identifier),anchor),
    tag("h3","",link(url,title+" ↗")));
  if(title!==name && !clean(title).includes(clean(name))) item.append(tag("small","",name));
  if(uses.length) item.append(tag("div","links", ...uses.map(u=>link(u.url,u.label,u.type))));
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
  filtered=references.filter(ref=>(!kind||kind===ref.kind)&&(!stage||ref.uses.some(u=>u.type===stage))&&ref.search.includes(needle));
  const index=filtered.findIndex(ref=>ref.key===permalink);
  pageNo=index<0?0:Math.floor(index/perShelf);
  get("reading-csv").hidden=!filtered.length;
  if (filtered.length) csv("reading-csv","forge-reading-list",filtered.map(ref=>({
    id:ref.key,title:ref.title,short_name:ref.name,type:ref.kind,source:ref.url,
    related:ref.uses.map(u=>u.label).join(" | "),
    experiments:ref.uses.map(u=>new URL(u.url,location.href).href).join(" ")
  })));
  shelf();
}
function resetSources(key) {
  for(const id of ["ref-query","ref-kind","ref-stage"])get(id).value="";
  filterSources(key);
}
function goToSource() {
  const id=location.hash.slice(1);
  if(!id)return;
  if(id.startsWith("watch-") && get(id)?.hidden)resetVideos();
  if(id.startsWith("ref-") && references.some(ref=>"ref-"+ref.key===id)){
    resetSources(id.slice(4));
  }
  scrollHere(get(id));
}
async function initLibrary() {
  await loadAtlas();
  sourceIndex();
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
initLibrary().catch(error=>{
  console.error(error);
  get("source-count").textContent="The interactive source index could not load. Use the JSON link or the reading notes below.";
});
