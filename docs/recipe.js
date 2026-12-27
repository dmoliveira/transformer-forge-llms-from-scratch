"use strict";
// Only these known identifiers can be inserted into the example shell commands.
const recipes = {
  tinystories:"TinyStories", wiki:"Wikipedia", books:"English-PD · original", edu:"FineWeb-Edu",
  openbooks:"English-PD · extra", pg19:"PG-19", finemath:"FineMath 4+", openmath:"OpenMathInstruct-2",
  gsm8k:"GSM8K", synlogic:"SynLogic Easy", arc_easy:"ARC Easy", arc_hard:"ARC Challenge", ruletaker:"RuleTaker"
};
const groups = {
  "All 13":Object.keys(recipes),
  "Reading":["books","openbooks","pg19","tinystories"],
  "Math & logic":["finemath","openmath","gsm8k","synlogic","ruletaker"],
  "Science & facts":["arc_easy","arc_hard","wiki","edu"], "Clear":[]
};
const byId=id=>document.getElementById(id);
d3.json("combined.json").then(info=>{
  const sources=info.sources;
  const keys=Object.keys(recipes);
  if(keys.some(k=>!sources[k]?.tokens?.train) || d3.sum(keys,k=>sources[k].tokens.train)!==info.training_tokens)
    throw Error("Unexpected training inventory");
  const windowCount=k=>sources[k].tokens.train-256;
  const controls=d3.select("#source-list").selectAll("label").data(keys).join("label");
  const inputs=controls.append("input").attr("type","checkbox").attr("value",k=>k).property("checked",true).on("change",draw);
  const texts=controls.append("span");
  texts.append("strong").text(k=>recipes[k]);
  texts.append("small").text(k=>comma(sources[k].tokens.train)+" tokens");
  const shares=controls.append("b");
  const buttons=d3.select("#presets-data").selectAll("button").data(Object.keys(groups)).join("button")
    .attr("type","button").text(name=>name).on("click",(_,name)=>{
      inputs.property("checked",k=>groups[name].includes(k));draw();
    });
  const cards=d3.select("#selection-totals").selectAll("div")
    .data(["Selected sources","Available tokens","Training records","Targets this run"]).join("div");
  const values=cards.append("strong");
  cards.append("small").text(d=>d);
  const copy=byId("copy-recipe"), command=byId("training-command");
  function draw(){
    const chosen=inputs.filter(function(){return this.checked}).data();
    const windows=d3.sum(chosen,windowCount);
    const count=byId("steps"), ready=count.checkValidity();
    const rows=[chosen.length,d3.sum(chosen,k=>sources[k].tokens.train),d3.sum(chosen,k=>sources[k].documents.train),
      ready && windows?256*count.valueAsNumber:0];
    values.text((_,i)=>comma(rows[i]));
    const fraction=k=>chosen.includes(k)?100*windowCount(k)/windows:0;
    shares.text(k=>chosen.includes(k)?fraction(k).toFixed(2)+"%":"—");
    controls.style("--coverage",k=>fraction(k)+"%").classed("chosen",k=>chosen.includes(k));
    buttons.attr("aria-pressed",k=>chosen.length===groups[k].length && chosen.every(name=>groups[k].includes(name)));
    const model=byId("architecture").value==="gpt1"?"gpt1":"gpt2";
    const engine=byId("engine").value==="rust"?"rust":"python";
    const settings=" --config configs/"+model+"-256.json --threads 1 --seed 73";
    const executable=engine==="python"?"python -m gpt.train"+settings:
      "source rust/env.sh\nrust/target/debug/transformer-forge"+settings+" train";
    copy.disabled=!chosen.length||!ready;
    command.textContent=!chosen.length?"Choose at least one source.":!ready?"Use 1 to 1,000,000 whole updates.":
      executable+" --root datasets/combined --sources "+chosen.join(" ")+" --step-seed 73 --steps "+count.valueAsNumber+
      " --micro-batch 1 --eval-windows 4 --metrics --output runs/combined-"+model+"-"+engine;
    byId("copy-status").textContent="";
  }
  for(const id of ["architecture","engine","steps"])byId(id).addEventListener("input",draw);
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
  draw();
  byId("recipe-status").hidden=true;
  byId("builder").hidden=false;
}).catch(e=>{
  console.error(e);
  byId("recipe-status").textContent="Could not load the inventory. Check combined.json and serve docs over HTTP.";
});
