const el = id => document.getElementById(id);
const local = document.body.hasAttribute("data-local");
const hub2 = "https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/cbec586698b83a25ed464866f7adec7eee84b78d/";
const hub = "https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/d02ef209b596ce8353c4ba636a6a824686f8856c/";
let models, worker, controller;
const labels = {
  "stories-10k":"TinyStories · Python · 10k",
  "gpt2-rotary-python":"GPT-2 RoPE · Python",
  "gpt2-rotary-rust":"GPT-2 RoPE · Rust",
  "gpt2-python":"GPT-2 Mini · Python",
  "gpt2-rust":"GPT-2 Mini · Rust",
  "mixed-python":"Four sources · Python",
  "mixed-rust":"Four sources · Rust",
  "baseline-python":"Baseline · Python",
  "baseline-rust":"Baseline · Rust",
  "lower-lr-python":"Lower LR · Python",
  "lower-lr-rust":"Lower LR · Rust"
};
function selectModel() {
  const {name,context,size,architecture} = models[el("model").selectedIndex];
  const second = architecture === "gpt2" || name.startsWith("gpt2-");
  const remote = second ? hub2 : hub;
  const card = remote.split("/resolve/")[0];
  document.querySelector("footer a").href = card;
  document.querySelector('a[href$="/tree/main"]').href = card + "/tree/main";
  el("family").textContent = second ? "GPT-2 Mini" : "GPT-1 Mini";
  if (!local) {
    const url = new URL(location.href);
    url.searchParams.set("model", name);
    history.replaceState(null, "", url);
    el("commands").textContent = `python -m gpt.download ${name}
python -m gpt.generate hf:${name} "Once upon a time"
source rust/env.sh
cargo build --locked --manifest-path rust/Cargo.toml
python -m gpt.playground hf:${name}`;
  }
  el("description").textContent = name==="stories-10k" ? "10,000 updates on TinyStories" :
    name.startsWith("gpt2-rotary-") ? "400 updates from scratch · four sources · rotary positions" :
    name.startsWith("gpt2-") ? "400 updates from scratch · four sources · pre-norm and scaled residuals" :
    name.startsWith("mixed-") ? "10k story updates + 2k on stories, Wikipedia, books and educational web text" :
    labels[name] ? "300 updates on TinyStories + Wikipedia" : "Local checkpoint";
  el("size").textContent = (size/1e6).toFixed(2)+" MB · "+context+" token context";
  el("download").href = local ? "/download/"+encodeURIComponent(name)+"/weights.safetensors" : remote+name+".safetensors?download=true";
  el("config").href = local ? "/download/"+encodeURIComponent(name)+"/config.json" : remote+(second || name.startsWith("mixed-")?name:name.startsWith("lower")?"lower-lr":"config")+".json?download=true";
  el("window").textContent = "Only the last "+context+" tokens fit in the model’s sliding window. "+(local ?
    "The selected engine runs locally on CPU." : "The browser uses JavaScript, English BPE normalization and its own random sampler. Results can differ from Python and Rust.");
}
async function init() {
  if(local) {
    const list=await (await fetch("/models")).json();
    models=list.models;
    el("backend").add(new Option("Python · PyTorch","python"));
    if(list.rust) el("backend").add(new Option("Rust · LibTorch","rust"));
    for(const a of document.querySelectorAll('a[href$=".html"]:not([aria-current])'))
      a.href=new URL(a.getAttribute("href"),"https://dmoliveira.github.io/transformer-forge-llms-from-scratch/");
  } else {
    const sizes={"gpt2-rotary-python": 10773320, "gpt2-python": 10773320, "gpt2-rotary-rust": 10773320, "gpt2-rust": 10773320, "baseline-rust": 10772648, "stories-10k": 10772648, "baseline-python": 10772648, "mixed-python": 10772648, "mixed-rust": 10772648, "lower-lr-rust": 10772648, "lower-lr-python": 10772648};
    models=Object.keys(labels).map(name=>({name,context:32,size:sizes[name]}));
    el("backend").add(new Option("Browser · JavaScript","browser"));
  }
  for(const model of models) el("model").add(new Option(labels[model.name]||model.name,model.name));
  const requested = new URLSearchParams(location.search).get("model");
  if (models.some(m => m.name === requested)) el("model").value = requested;
  selectModel();
  el("controls").disabled=false;
  el("status").textContent=local ? "Local CPU ready" : "First run downloads weights and tokenizer. Your prompt stays in this browser.";
}
function finish(message) {
  worker?.terminate();
  controller?.abort();
  el("controls").disabled=false;
  el("stop").hidden=true;
  el("status").textContent=message;
}
function update(d) {
  if(d.error) return finish(d.error);
  if(d.done) return finish("Complete · "+el("model").value+" / "+el("backend").value);
  if(d.inputs) { el("inputs").textContent=d.inputs; return; }
  el("status").textContent="Generating…";
  el("output").textContent=d.text;
  el("count").textContent=d.count;
  el("speed").textContent=(d.count/d.seconds).toFixed(1);
  if(d.count===1) el("first").textContent=d.total.toFixed(3)+"s";
  for(const k of ["seconds","total"]) el(k).textContent=d[k].toFixed(3)+"s";
}
document.querySelector("form").onsubmit=async event=>{
  event.preventDefault();
  const data={name:el("model").value,backend:el("backend").value,prompt:el("prompt").value.trim(),
    length:+el("length").value,temp:+el("temp").value,seed:+el("seed").value};
  if(!data.prompt) return finish("Please enter a prompt.");
  el("controls").disabled=true;
  el("stop").hidden=false;
  el("status").textContent="Loading "+data.name+"…";
  el("output").textContent="";
  document.querySelectorAll("dd").forEach(n=>n.textContent="—");
  if(!local) {
    worker=new Worker("sampler.js");
    worker.onmessage=e=>update(e.data);
    worker.onerror=()=>finish("Browser inference unavailable. Try local mode.");
    worker.postMessage(data);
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
el("model").onchange=selectModel;
document.querySelectorAll(".controls button").forEach(b=>b.onclick=()=>el("prompt").value=b.textContent);
init().catch(()=>finish("Unable to load models. Check the local server."));
