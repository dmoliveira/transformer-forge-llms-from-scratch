"use strict";
// Only these known identifiers can be inserted into the example shell commands.
const recipes = {
  tinystories:"TinyStories", wiki:"Wikipedia", books:"English-PD · original", edu:"FineWeb-Edu",
  gsm8k:"GSM8K", arc_easy:"ARC Easy", arc_hard:"ARC Challenge", synlogic:"SynLogic Easy",
  finemath:"FineMath 4+", pg19:"PG-19", openmath:"OpenMathInstruct-2", openbooks:"English-PD · extra",
  ruletaker:"RuleTaker"
};
const groups = {
  "All 13":Object.keys(recipes),
  "Reading":["books","openbooks","pg19","tinystories"],
  "Math & logic":["finemath","openmath","gsm8k","synlogic","ruletaker"],
  "Science & facts":["arc_easy","arc_hard","wiki","edu"], "Clear":[]
};
const byId=id=>document.getElementById(id);
Promise.all([d3.json("combined.json"),d3.json("proofs.json")]).then(([info,proofs])=>{
  const sources=info.sources;
  const keys=Object.keys(recipes);
  if(keys.some(k=>!sources[k]?.tokens?.train) || d3.sum(keys,k=>sources[k].tokens.train)!==info.training_tokens)
    throw Error("Unexpected training inventory");
  if(proofs.derived_from!=="ruletaker"||proofs.tokenizer_sha256!==sources.ruletaker.tokenizer_sha256)
    throw Error("Unexpected proof source");
  recipes.proofs="Proof steps · derived";
  groups["Logic + steps"]=["synlogic","ruletaker","proofs"];
  groups["All + steps"]=[...keys,"proofs"];
  keys.push("proofs");
  sources.proofs=proofs;
  const windowCount=k=>sources[k].tokens.train-256;
  const controls=d3.select("#source-list").selectAll("label").data(keys).join("label");
  const inputs=controls.append("input").attr("type","checkbox").attr("value",k=>k).property("checked",k=>k!=="proofs").on("change",draw);
  const texts=controls.append("span");
  texts.append("strong").text(k=>recipes[k]);
  texts.append("small").text(k=>comma(sources[k].tokens.train)+" tokens");
  const shares=controls.append("b");
  const buttons=d3.select("#presets-data").selectAll("button").data(Object.keys(groups)).join("button")
    .attr("type","button").text(name=>name).on("click",(_,name)=>{
      inputs.property("checked",k=>groups[name].includes(k));draw();
    });
  const cards=d3.select("#selection-totals").selectAll("div")
    .data(["Selected streams","Available tokens","Training records","Targets this run"]).join("div");
  const values=cards.append("strong");
  cards.append("small").text(d=>d);
  const copy=byId("copy-recipe"), command=byId("training-command");
  function draw(){
    const chosen=inputs.filter(function(){return this.checked}).data();
    const stepsIncluded=chosen.includes("proofs");
    const directory=stepsIncluded?"datasets/with-proofs":"datasets/combined";
    byId("derived-note").hidden=!stepsIncluded;
    const windows=d3.sum(chosen,windowCount);
    const whole=byId("read-mode").value==="whole";
    const balanced=whole||byId("read-mode").value==="balanced";
    byId("whole-note").hidden=!whole;
    const count=byId("steps");
    const enough=!balanced||count.valueAsNumber>=chosen.length;
    const mismatch=whole&&(chosen.length!==keys.length||count.valueAsNumber!==56);
    const ready=count.checkValidity()&&enough&&!mismatch;
    const rows=[chosen.length,d3.sum(chosen,k=>sources[k].tokens.train),d3.sum(chosen,k=>sources[k].documents.train),
      ready && windows?256*count.valueAsNumber:0];
    values.text((_,i)=>comma(rows[i]));
    function fraction(k){
      const i=chosen.indexOf(k);
      if(i<0)return 0;
      if(!balanced)return 100*windowCount(k)/windows;
      if(!ready)return 0;
      const n=count.valueAsNumber;
      return 100*(Math.floor(n/chosen.length)+(i<n%chosen.length?1:0))/n;
    }
    shares.text(k=>chosen.includes(k)?fraction(k).toFixed(2)+"%":"—");
    controls.style("--coverage",k=>fraction(k)+"%").classed("chosen",k=>chosen.includes(k));
    buttons.attr("aria-pressed",k=>chosen.length===groups[k].length && chosen.every(name=>groups[k].includes(name)));
    const model=byId("architecture").value==="gpt1"?"gpt1":"gpt2";
    const engine=byId("engine").value==="rust"?"rust":"python";
    const device=byId("train-device").value==="mps"?"mps":"cpu";
    const lesson=balanced&&chosen.length===keys.length&&count.valueAsNumber===56;
    byId("lesson-info").hidden=!lesson;
    const config="configs/"+model+"-256.json";
    const initial="runs/initial-"+model+"-256-73.safetensors";
    const init="python -m gpt.initial_weights --config "+config+" --seed 73 --output "+initial;
    const settings=" --config "+config+" --threads 1 --seed 73"+(lesson?" --weights "+initial:"")+" --device "+device;
    const executable=engine==="python"?"python -m gpt.train"+settings:
      "source rust/env.sh &&\nrust/target/debug/transformer-forge"+settings+" train";
    const replay=byId("read-mode").value!=="live";
    const note=byId("replay-note");
    const raw=" --root "+directory+" --sources "+chosen.join(" ");
    const validation=balanced?chosen.length:4;
    const budget=" --step-seed 73 --steps "+count.valueAsNumber+" --eval-windows "+validation;
    const path=lesson?"runs/lesson-balanced":(balanced?"runs/balanced-":"runs/windows-")+count.valueAsNumber+"-"+chosen.join("-");
    const plan=whole?"python -m gpt.checked_plans --output runs/whole-plans":
      "python -m gpt.pack_windows --config configs/"+model+"-256.json"+raw+budget+(balanced?" --balanced":"")+" --output "+path;
    const input=whole?" --batch-plan runs/whole-plans/whole-73.safetensors":replay?" --batch-plan "+path+"/windows.safetensors":raw;
    const output="runs/"+(lesson?"lesson-56":stepsIncluded?"with-proofs":"combined")+"-"+model+"-"+engine+
      (device==="cpu"?"":"-mps")+(whole?"-whole":balanced?"-balanced":replay?"-replay":"");
    copy.disabled=!chosen.length||!ready;
    note.hidden=!replay||copy.disabled;
    if(!note.hidden){
      const bytes=(count.valueAsNumber+validation)*257*8;
      const intro=balanced?"The percentages show the exact planned shares. Every stream gets a window per round and one validation window. An incomplete round starts at the top of the list. ":"";
      note.textContent=whole?"The first command verifies or prepares three 144,080-byte plans. The training command uses seed 73. Reuse the same plans for both trainers. Keep them private.":intro+"The first command verifies each file it needs and saves "+comma(bytes)+
        " bytes of token IDs plus a small header. Both trainers can reuse the same windows. Once prepared, only the training command needs to run. Keep these files private.";
    }
    command.textContent=mismatch?"This preset needs all 14 streams and 56 updates. Choose Keep task records whole to restore it.":!chosen.length?"Choose at least one source.":!count.checkValidity()?"Use 1 to 1,000,000 whole updates.":!enough?"Choose at least "+chosen.length+" updates for balanced replay.":
      (replay?plan+" &&\n":"")+(lesson?init+" &&\n":"")+executable+input+budget+
      (lesson?" --eval-every 14":"")+" --micro-batch 1 --metrics --output "+output;
    byId("copy-status").textContent="";
  }
  for(const id of ["architecture","engine","steps","train-device","read-mode"])byId(id).addEventListener("input",draw);
  copy.onclick=async()=>{
    try{
      await navigator.clipboard.writeText(command.textContent);
      byId("copy-status").textContent="Copied to clipboard";
    }catch{
      const range=document.createRange();
      range.selectNodeContents(command);
      const selection=window.getSelection();
      selection.removeAllRanges();selection.addRange(range);
      byId("copy-status").textContent="Command selected. Use the copy shortcut on your device.";
    }
  };
  function loadLesson(mode){
    inputs.property("checked",true);
    byId("steps").value="56";
    byId("read-mode").value=mode;
    draw();
  }
  byId("load-lesson").addEventListener("click",()=>loadLesson("balanced"));
  byId("load-whole").addEventListener("click",()=>loadLesson("whole"));
  const preset=new URLSearchParams(location.search).get("lesson");
  if(preset==="balanced-56")loadLesson("balanced");
  else if(preset==="whole-56")loadLesson("whole");
  else draw();
  byId("recipe-status").hidden=true;
  byId("builder").hidden=false;
}).catch(e=>{
  console.error(e);
  byId("recipe-status").textContent="Could not load the inventory. Check combined.json and serve docs over HTTP.";
});
