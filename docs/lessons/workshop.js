"use strict";
const byId = id => document.getElementById(id);
const node = (name, text, className = "") => {
  const el = document.createElement(name);
  el.className = className;
  el.textContent = text;
  return el;
};
const film = byId("film");
// Keep captions readable on a phone when playback controls cover the lower frame.
const captions = film.textTracks[0];
if (captions) {
  function captionLine() {
    // A paused seek may finish before the browser refreshes activeCues.
    // Find the caption at the actual playhead, including exact chapter starts.
    const cues=Array.from(captions.cues || []);
    const now=film.currentTime;
    const cue=cues.find(c=>c.startTime<=now && now<c.endTime) || (film.ended && cues.at(-1));
    if (!cue || byId("spoken").textContent===cue.text) return;
    byId("scene").textContent=String(Math.floor(cue.startTime/8)+1).padStart(2,"0")+" / 06";
    byId("spoken").textContent=cue.text;
    byId("film-subtitle").hidden=false;
  }
  captions.addEventListener("cuechange",captionLine);
  film.querySelector("track").addEventListener("load",captionLine);
  for (const event of ["loadedmetadata","timeupdate","pause","seeked","ended"]) {
    film.addEventListener(event,captionLine);
  }
  if (captions.mode==="disabled") captions.mode="hidden";
  captionLine();
}
for (const link of document.querySelectorAll("[data-seek]")) {
  link.addEventListener("click", e => {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || !film.canPlayType("video/mp4")) return;
    e.preventDefault();
    film.currentTime = Number(link.dataset.seek);
    film.scrollIntoView({block:"center"});
    film.focus({preventScroll:true});
    film.play().catch(() => film.focus());
  });
}
function transcript() {
  if (location.hash === "#transcript") byId("transcript").open = true;
}
window.addEventListener("hashchange",transcript);
transcript();

function bars(id,rows) {
  const box = byId(id);
  if (!box.childElementCount) {
    for (const [text] of rows) {
      const row = node("div","","demo-bar");
      const bar = node("div","","demo-meter");
      bar.setAttribute("aria-hidden","true");
      bar.append(node("i",""));
      row.append(node("span",text),bar,node("b",""));
      box.append(row);
    }
  }
  rows.forEach(([,value,ratio,state],i) => {
    const row=box.children[i];
    row.lastElementChild.textContent=value;
    row.dataset.state=state;
    row.querySelector("i").style.width=(100*ratio)+"%";
  });
}

function attention() {
  const ratio=Number(byId("ratio").value), masked=byId("mask").checked;
  byId("ratio-out").textContent=ratio+"×";
  const weights=[1,ratio,masked?0:8], values=[2,6,10];
  const total=weights.reduce((a,b)=>a+b);
  const result=weights.reduce((a,b,i)=>a+b*values[i],0)/total;
  bars("attention-bars",["the","cat","sat"].map((word,i)=>
    [word+" · v="+values[i],(100*weights[i]/total).toFixed(1)+"%", weights[i]/total,["prior","query","later"][i]]));
  byId("weighted").textContent="("+weights.map((w,i)=>w+"×"+values[i]).join(" + ")+") / "+total+" = "+result.toFixed(3);
  byId("leak").textContent=masked?
    "Future weight is zero. The result is one channel of the weighted value vector.":
    "Target leaked. The query can read “sat” during training, but that token would be missing at generation time.";
  byId("leak").classList.toggle("warning",!masked);
}
function loss() {
  const scores=[1,2,3].map(i=>{
    const p=Number(byId("p"+i).value)/100, cost=-Math.log(p);
    byId("l"+i).textContent=Math.round(100*p)+"% · "+cost.toFixed(3)+" nats";
    return cost;
  });
  const total=scores.reduce((x,y)=>x+y), mean=total/scores.length;
  const stack=byId("penalties");
  if(!stack.childElementCount) stack.append(...scores.map(()=>node("i","")));
  scores.forEach((v,i)=>stack.children[i].style.width=(total?100*v/total:0)+"%");
  byId("nats").textContent=mean.toFixed(3)+" nats";
  byId("ppl").textContent=Math.exp(mean).toFixed(3);
}
function cache() {
  const prompt=Number(byId("prompt").value);
  byId("prompt-out").textContent=prompt+" tokens";
  let plain=0, cached=0;
  const work=[0,1,2,3].map(i=>{
    const n=prompt+i;
    const reuse=i>0 && n<=32;
    const steps=reuse?1:Math.min(n,32);
    plain+=Math.min(n,32);
    cached+=steps;
    return ["Pass "+(i+1),steps+" · "+(!i?"prompt":reuse?"reuse":"rebuild"),steps/32,!i?"prior":reuse?"query":"later"];
  });
  bars("passes",work);
  byId("plain").textContent=plain;
  byId("cached").textContent=cached;
  byId("boundary").textContent=prompt<=29?
    "All four predictions fit. The final output token is never fed back during this request.":
    "On pass "+(34-prompt)+", 33 tokens are available. The oldest is dropped and the retained 32 are processed again.";
}
function bind(reset, elements, update) {
  for (const el of elements) byId(el).addEventListener("input",update);
  byId(reset).addEventListener("click",()=>{
    for (const id of elements) {
      const input=byId(id);
      if(input.type==="checkbox") input.checked=input.defaultChecked;
      else input.value=input.defaultValue;
    }
    update();
  });
  update();
}
bind("mask-reset",["ratio","mask"],attention);
bind("loss-reset",["p1","p2","p3"],loss);
bind("cache-reset",["prompt"],cache);

async function evidence() {
  const name=byId("family").value;
  const sample=byId("sample").value;
  const current=()=>byId("family").value===name && byId("sample").value===sample;
  byId("to-report").hidden=byId("to-raw").hidden=true;
  byId("actual").replaceChildren();
  byId("conclusion").textContent="";
  byId("data-note").textContent="Reading "+name+"…";
  try {
    const study=await scoreView(name,sample);
    if (!current()) return;
    const {runs}=study;
    byId("to-report").href=study.report+(sample==="original"?"#transfer":"");
    byId("to-raw").href=study.raw;
    byId("to-report").hidden=byId("to-raw").hidden=false;
    const table=node("table","");
    // Keep the same row and column semantics when CSS stacks cells on small screens.
    table.setAttribute("role","table");
    table.append(node("caption","Held-out loss · nats per target token ↓"));
    const head=table.createTHead().insertRow();
    table.tHead.setAttribute("role","rowgroup");
    head.setAttribute("role","row");
    for (const title of ["Test set","Runtime","4 sources","12 sources","Change"]) {
      const th=node("th",title);
      th.scope="col";
      th.setAttribute("role","columnheader");
      head.append(th);
    }
    const body=table.createTBody();
    body.setAttribute("role","rowgroup");
    const differences={};
    for(const [id,label] of [["all","All 12"],["gsm8k","GSM8K"],["tinystories","TinyStories"]]){
      differences[id]=[];
      for(const runtime of ["python","rust"]) {
        const pair=["base","logic"].map(key=>runs[key+"-"+runtime]);
        const [a,b]=pair.map(run=>id==="all"?run.test:run.datasets[id]);
        if (a.tokens!==b.tokens) throw Error("Different target counts");
        const diff=b.loss-a.loss;
        differences[id].push(diff);
        const row=body.insertRow();
        const th=node("th",label);
        row.setAttribute("role","row");
        th.setAttribute("role","rowheader");
        th.scope="row";
        row.append(th,node("td",runtime==="python"?"Python":"Rust"),
          node("td",a.loss.toFixed(4)),node("td",b.loss.toFixed(4)),
          node("td",(diff>0?"+":"")+diff.toFixed(4),diff<0?"rs":diff>0?"py":""));
        for (const cell of row.querySelectorAll("td")) {
          cell.setAttribute("role","cell");
          if (cell.cellIndex<2) continue;
          const key=node("span",head.cells[cell.cellIndex].textContent,"mobile-key");
          key.setAttribute("aria-hidden","true");
          cell.prepend(key);
        }
      }
    }
    const run=runs["logic-python"];
    byId("actual").append(table);
    byId("data-note").textContent=name+" · "+run.train_tokens.toLocaleString("en-US")+
      " continuation targets per run · "+run.test.tokens.toLocaleString("en-US")+
      " scored targets across 12 sources. "+(sample==="screened"?
        "The screened mean gives each source one twelfth of the weight, even when different numbers of windows survive.":
        "The original mean weights each target equally. Each source has 128 windows, including some repeated or overlapping rows.")+
      " Two example sources follow.";
    byId("conclusion").textContent=differences.all.every(v=>v<0)&&differences.gsm8k.every(v=>v<0)&&differences.tinystories.every(v=>v>0)?
      "In both runtimes the overall loss fell. GSM8K improved, while TinyStories got worse. Agreement across runtimes checks implementation consistency. These runs share a training seed.":
      "Compare each signed change with the aggregate. A positive change means the later recipe predicted those tokens less well.";
  } catch(error) {
    if(current()) byId("data-note").textContent="The comparison is unavailable. Open the run report or reload over HTTP.";
    console.error(error);
  }
}
for(const key of ["family","sample"]) byId(key).addEventListener("change",evidence);
evidence();
