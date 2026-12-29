const el = id => document.getElementById(id);
const local = document.body.hasAttribute("data-local");
let models, worker, controller, tokenizer, registry;
const picker = window.ForgeTools.catalog(() => models);
const timing = window.ForgeTools.timing();
const studyPages = {
  "practice-001":"practice.html#answers", "rehearsal-001":"rehearsal.html#answers",
  "curriculum-001":"curriculum.html#answers", "bpe-001":"bpe.html#quality", "dsir-001":"dsir.html#quality",
  "moment-001":"moment.html#memory", "projection-001":"projection.html#memory"
};
async function fileDigest(file) {
  const bytes = await file.arrayBuffer();
  const sha = new Uint8Array(await crypto.subtle.digest("SHA-256",bytes));
  return Array.from(sha,n=>n.toString(16).padStart(2,"0")).join("");
}
function updateFileLabels() {
  for (const [id,active] of [["tokenizer-label",tokenizer.file],["weights-label",models.at(-1)?.file]]) {
    el(id).textContent=active?"✓ Change":"Choose";
    el(id).toggleAttribute("data-ok",!!active);
  }
}
function fileMessage(message,error=false) {
  el("file-result").textContent=message;
  el("file-result").toggleAttribute("data-error",error);
}
function removeImport() {
  if (models.at(-1)?.file) {
    models.pop();
    el("model").remove(models.length);
  }
}
function clearFiles() {
  const prior = models[el("model").selectedIndex];
  removeImport();
  delete tokenizer.file;
  el("weights-file").value=el("tokenizer-file").value="";
  el("model").value=prior.file ? models[0].name : prior.name;
  el("clear-file").hidden=true;
  updateFileLabels();
  fileMessage("Local files removed.");
  selectModel();
}
async function openFile(event) {
  const node=event.target,file=node.files[0];
  if (!file) return;
  node.value="";
  el("controls").disabled=true;
  fileMessage("Checking the file…");
  try {
    if (node.id==="tokenizer-file") {
      if (file.size>2_000_000 || await fileDigest(file)!==tokenizer.sha256)
        throw Error("This is not the pinned GPT-1 tokenizer.json. The current tokenizer is unchanged.");
      tokenizer.file=file;
      discardWorker();
      fileMessage("Tokenizer verified. Choose weights or use a published model.");
    } else {
      const choices=[...registry.models,...registry.imports].filter(m=>m.size===file.size);
      const sha=choices.length ? await fileDigest(file) : null;
      const match=choices.find(m=>m.sha256===sha);
      if (!match) throw Error("Unknown checkpoint. Choose published Forge Mini weights or a validation-selected study file. The current model is unchanged.");
      removeImport();
      const entry={...match,file,name:"file-"+match.name,title:"From disk · "+match.title};
      models.push(entry);
      el("model").add(new Option(entry.title,entry.name));
      el("model").value=entry.name;
      selectModel();
      fileMessage("Verified "+match.title+" · SHA-256 "+sha.slice(0,12)+"…");
    }
    updateFileLabels();
    el("clear-file").hidden=false;
  } catch (e) { fileMessage(e.message,true); }
  finally { el("controls").disabled=false; }
}
function discardWorker() {
  if (!worker) return;
  worker.onmessage = worker.onerror = null;
  worker.terminate();
  worker = undefined;
}
function currentCheckpoint() {
  const item=models[el("model").selectedIndex];
  return local ? item : window.ForgeTools.trainingFile(item,el("trainer-file").value);
}
function linkStudy() {
  const {experiment,architecture,trainer,seed,aliases}=currentCheckpoint();
  const paired=el("study-paired");
  paired.hidden=true;
  paired.removeAttribute("href");
  el("study").textContent="View this training run →";
  el("study").hidden=!experiment;
  if(!experiment)return;
  const base=local?"https://dmoliveira.github.io/transformer-forge-llms-from-scratch/":location.href;
  const url=new URL(studyPages[experiment] || "benchmarks.html?experiment="+experiment,base);
  if(trainer && seed !== undefined) {
    const isSelection=experiment==="dsir-001";
    const update={"moment-001":"factored","projection-001":"projected"}[experiment];
    url.searchParams.set(isSelection||update?"family":"model",architecture);
    if(update)url.searchParams.set("arm",update);
    url.searchParams.set("trainer",trainer);
    url.searchParams.set("seed",seed);
    if(local)url.searchParams.set("engine",el("backend").value);
    if(isSelection)url.hash="runs";
    if(aliases?.length) {
      // A renamed local file can match two byte-identical training runs.
      const other=trainer==="python"?"rust":"python";
      const companion=new URL(url);
      companion.searchParams.set("trainer",other);
      const title=lang=>lang==="rust"?"Rust run →":"Python run →";
      el("study").textContent=title(trainer);
      paired.hidden=false;
      paired.textContent=title(other);
      paired.href=companion.href;
    }
  }
  el("study").href=url.href;
}
function selectModel(requested) {
  picker();
  timing.reset();
  discardWorker();
  const canonical=models[el("model").selectedIndex];
  const versions=el("trainer-file");
  versions.replaceChildren();
  const paired=!local&&!canonical.file&&canonical.aliases?.length;
  el("paired-files").hidden=!paired;
  if(paired) {
    for(const entry of [canonical,...canonical.aliases])
      versions.add(new Option(entry.trainer==="python"?"Python · PyTorch":"Rust · LibTorch",entry.name));
    versions.value=window.ForgeTools.trainingFile(canonical,requested).name;
  }
  const model=currentCheckpoint();
  const {name,context,size,architecture,hub,parameters} = model;
  const second = architecture === "gpt2";
  const card = hub ? hub.split("/resolve/")[0] :
    "https://huggingface.co/dmztheone/transformer-forge-" + (second ? "gpt2-mini" : "gpt1-2.7m");
  document.querySelector("footer a").href = card;
  document.querySelector('a[href$="/tree/main"]').href = card + "/tree/main";
  linkStudy();
  el("parameters").textContent=parameters?parameters.toLocaleString("en-US")+" parameters":"";
  el("work").hidden=true;
  document.querySelectorAll("dd").forEach(n=>n.textContent="—");
  el("output").textContent="Your generated text will appear here.";
  el("status").textContent=local?"Local CPU ready":model.file?
    "Verified weights from disk. Generation stays in this browser.":"Model ready to download. Your prompt stays in this browser.";
  el("family").textContent = second ? "GPT-2 Mini" : "GPT-1 Mini";
  if (!local) {
    const url = new URL(location.href);
    if (model.file) url.searchParams.delete("model");
    else url.searchParams.set("model", name);
    history.replaceState(null, "", url);
    el("commands").textContent = model.file ?
      "source rust/env.sh\npython -m gpt.playground runs/my-checkpoint\n# Use a folder containing config.json and weights.safetensors." :
      `python -m gpt.download ${name}
python -m gpt.generate hf:${name} "Once upon a time"
source rust/env.sh
cargo build --locked --manifest-path rust/Cargo.toml
python -m gpt.playground hf:${name}`;
  }
  el("description").textContent=model.description||"Local checkpoint";
  el("size").textContent = (size/1e6).toFixed(2)+" MB · "+context+" token context";
  el("model-links").hidden=!!model.file;
  if (model.file) {
    el("download").removeAttribute("href");
    el("config").removeAttribute("href");
  } else {
    el("download").href = local ? "/download/"+encodeURIComponent(name)+"/weights.safetensors" : hub+name+".safetensors?download=true";
    el("config").href = local ? "/download/"+encodeURIComponent(name)+"/config.json" : hub+model.config+"?download=true";
  }
  el("window").textContent = "Only the last "+context+" tokens fit in the model’s sliding window. "+(local ?
    "The selected engine runs locally on CPU." : "The browser uses JavaScript, English BPE normalization and its own random sampler. Results can differ from Python and Rust.");
}
async function init() {
  const response=await fetch("checkpoints.json");
  if(!response.ok)throw Error("Checkpoint registry unavailable");
  const catalog=await response.json();
  registry={models:catalog.models,imports:catalog.imports || []};
  tokenizer={...catalog.tokenizer};
  if(local) {
    const list=await (await fetch("/models")).json();
    models=list.models.map(item=>{
      const known=[...registry.models,...registry.imports].find(m=>
        m.sha256===item.sha256 && m.config_sha256===item.config_sha256 && m.context===item.context &&
        m.size===item.size && m.architecture===item.architecture);
      const alias=known?.aliases?.find(m=>m.name===item.name || m.run===item.name);
      return {...known,...alias,...item};
    });
    el("backend").add(new Option("Python · PyTorch","python"));
    if(list.rust) el("backend").add(new Option("Rust · LibTorch","rust"));
    for(const a of document.querySelectorAll('a[href$=".html"]:not([aria-current])'))
      a.href=new URL(a.getAttribute("href"),"https://dmoliveira.github.io/transformer-forge-llms-from-scratch/");
  } else {
    models=[...catalog.models];
    el("local-files").hidden=false;
    el("weights-file").onchange=openFile;
    el("tokenizer-file").onchange=openFile;
    el("clear-file").onclick=clearFiles;
    const extra=registry.imports.length?" or "+registry.imports.length+" additional validation-selected study files":"";
    el("file-hint").textContent="Choose one of "+models.length+" published Mini checkpoints"+extra+". Your weights and prompt stay in this tab. Provide tokenizer.json first to skip the tokenizer download.";
    if(location.hash==="#local-files")el("local-files").open=true;
    el("backend").add(new Option("Browser · JavaScript","browser"));
  }
  for(const model of models) el("model").add(new Option(model.title||model.name,model.name));
  const requested = new URLSearchParams(location.search).get("model");
  const chosen=models.find(m=>m.name===requested) || models.find(m=>m.aliases?.some(a=>a.name===requested));
  if(chosen) el("model").value=chosen.name;
  selectModel(requested);
  el("controls").disabled=false;
  el("status").textContent=local ? "Local CPU ready" : "First run downloads weights and tokenizer. Your prompt stays in this browser.";
}
function finish(message,keepWorker=false) {
  if(!keepWorker)discardWorker();
  controller?.abort();
  controller=undefined;
  el("controls").disabled=!models?.length;
  el("stop").hidden=true;
  el("status").textContent=message;
}
function update(d) {
  if(d.error) return finish(d.error);
  timing.update(d);
  if(d.done) return finish("Complete · "+el("model").selectedOptions[0].textContent+" · inference with "+el("backend").selectedOptions[0].textContent+
    (local?"":d.warm?" · weights reused":" · weights loaded"),!local);
  if(d.inputs) { el("inputs").textContent=d.inputs; return; }
  el("status").textContent="Generating…";
  el("output").textContent=d.text;
  el("count").textContent=d.count;
  const inputs=Number(el("inputs").textContent);
  const context=models[el("model").selectedIndex].context;
  const cached=el("kv").checked;
  const steps=Math.max(0,Math.min(d.count,context-inputs+1));
  const original=steps*inputs+(steps-1)*steps/2+(d.count-steps)*context;
  const work=cached&&steps>0?inputs+steps-1+(d.count-steps)*context:original;
  el("work").hidden=false;
  el("work").textContent=(cached?"KV cache on":"KV cache off")+" · "+work+" decoder positions processed · "+
    (original-work)+" repeated positions avoided · "+(inputs+d.count)+" total tokens";
  el("speed").textContent=d.seconds>0?(d.count/d.seconds).toFixed(1):"—";
  if(d.count===1) el("first").textContent=d.total.toFixed(3)+"s";
  for(const k of ["seconds","total"]) el(k).textContent=d[k].toFixed(3)+"s";
}
document.querySelector("form").onsubmit=async event=>{
  event.preventDefault();
  const checkpoint=currentCheckpoint();
  const data={name:checkpoint.name,backend:el("backend").value,prompt:el("prompt").value.trim(),
    length:+el("length").value,temp:+el("temp").value,seed:+el("seed").value,kv_cache:el("kv").checked};
  if(!data.prompt) return finish("Please enter a prompt.");
  el("controls").disabled=true;
  timing.start(checkpoint,data);
  el("stop").hidden=false;
  el("status").textContent="Loading "+data.name+"…";
  el("output").textContent="";
  el("work").hidden=true;
  document.querySelectorAll("dd").forEach(n=>n.textContent="—");
  if(!local) {
    worker??=new Worker("sampler.js");
    worker.onmessage=e=>update(e.data);
    worker.onerror=()=>finish("Browser inference unavailable. Try local mode.");
    worker.postMessage({...data,checkpoint,tokenizer});
    return;
  }
  controller=new AbortController();
  try {
    const response=await fetch("/generate",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify(data),signal:controller.signal});
    if(!response.ok) throw Error(response.status===409?"Sampler busy. Retry in a moment.":"Check prompt or model settings.");
    const reader=response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer="";
    while(true) {
      const {value,done}=await reader.read();
      if(done) throw Error("Incomplete response");
      const lines=(buffer+value).split("\n");
      buffer=lines.pop();
      for(const line of lines) {
        const d=JSON.parse(line);
        update(d);
        if(d.done||d.error) return;
      }
    }
  } catch(e) { if(e.name!=="AbortError") finish(e.message); }
};
el("stop").onclick=()=>finish("Stopped");
el("temp").oninput=e=>el("temperature").textContent=e.target.value;
el("model").onchange=event=>selectModel(event.detail);
el("trainer-file").onchange=event=>selectModel(event.target.value);
el("backend").onchange=linkStudy;
document.querySelectorAll(".controls button").forEach(b=>b.onclick=()=>el("prompt").value=b.textContent);
init().catch(()=>finish("Unable to load models. Check the checkpoint registry or local server."));
