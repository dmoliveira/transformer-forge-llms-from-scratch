// CPU inference for the published two-block Mini checkpoints only.
// Run outside the UI thread. No prompts are sent to the model host.
const hub2 = "https://huggingface.co/dmztheone/transformer-forge-gpt2-mini/resolve/cbec586698b83a25ed464866f7adec7eee84b78d/";
const hub = "https://huggingface.co/dmztheone/transformer-forge-gpt1-2.7m/resolve/d02ef209b596ce8353c4ba636a6a824686f8856c/";
const tokenizer = "https://huggingface.co/openai-community/openai-gpt/resolve/1e0d4f3028acbffb47fe933cea64619c5ec1a002/tokenizer.json";
const bpeChecksum = "ad8b2a00566d1cce8f64b3bb73243c716ddb130ef09ae073cecf217c84cc42d3";
const hashes = {
  "baseline-python.safetensors": "950a25bd9137f08c1971d4c1dcef3c577ab8942bfd63973a59bea455c6a79fca",
  "baseline-rust.safetensors": "af3e8c51d0a757c7288b14790bffdec7c12ba8f6c94b639f513034a04b8e561e",
  "lower-lr-python.safetensors": "b2416740da64393c0d1be57c11dff719092f1e71a71f02c6c5be87f0ece09ea4",
  "lower-lr-rust.safetensors": "059865e1e8c819f1a1af42629547871825b504d84dbf90817d04b571dbd0c6e3",
  "mixed-python.safetensors": "bf9620522dac9092d5179da4ae68acbcc31c4d5802021a1e24aa5cbd685385e4",
  "mixed-rust.safetensors": "2b4e91423cf9bdc5fdd9c3727f36eb8ae615e4cd22ed75ffa58fac54484de9b4",
  "stories-10k.safetensors": "ac28378de5b7f717d22b57a716b68e1a7522d43fd8f3af6b3b11fbda79bbace9",
  "gpt2-python.safetensors": "87cfe6ab80b9ad8afef59bcd25573dd427ae7b97de2640a7aa7c8b377f6b266c",
  "gpt2-rotary-python.safetensors": "a8568f36be02f720d98df09cfc615c4e43ae3501d40cb3469ed389653d5106db",
  "gpt2-rust.safetensors": "aeda59bf7a491562d29a7cb01f86dee3724a1157d10950a5e6cfb89b98eb88b4",
  "gpt2-rotary-rust.safetensors": "0e71fb7852d3024f2e0b10aff7c5d3a6bae7bf1f5bbb01782a30d6ce83bff317"
};
async function verified(url, expected) {
  const response = await fetch(url);
  if (!response.ok) throw Error("Download failed");
  const bytes = await response.arrayBuffer();
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  if (Array.from(digest, n => n.toString(16).padStart(2,"0")).join("") !== expected)
    throw Error("Checksum mismatch");
  return bytes;
}

function tensors(bytes) {
  const start = 8 + Number(new DataView(bytes).getBigUint64(0,true));
  const header = JSON.parse(new TextDecoder().decode(bytes.slice(8,start)));
  return Object.fromEntries(Object.entries(header).filter(([k]) => k !== "__metadata__").map(([k,t]) => {
    const [a,b] = t.data_offsets;
    if(t.dtype !== "F32") throw Error("Expected FP32 weights");
    return [k,new Float32Array(bytes,start+a,(b-a)/4)];
  }));
}

// English subset of GPT-1 normalization and end-of-word byte pair encoding.
function encode(text, model) {
  const ranks = new Map(model.merges.map((pair,i) => [pair,i]));
  const words = text.toLowerCase().normalize("NFD").replace(/\p{Mn}/gu,"")
    .match(/[\p{L}\p{N}]+|[^\p{L}\p{N}\s]/gu) || [];
  return words.flatMap(word => {
    const parts = Array.from(word);
    parts[parts.length-1] += "</w>";
    while(parts.length > 1) {
      let best = Infinity, index = -1;
      for(let i=0;i<parts.length-1;i++) {
        const rank = ranks.get(parts[i]+" "+parts[i+1]);
        if(rank < best) { best = rank; index = i; }
      }
      if(index < 0) break;
      parts.splice(index,2,parts[index]+parts[index+1]);
    }
    return parts.map(p => model.vocab[p] ?? model.vocab[model.unk_token]);
  });
}

function dot(a,b,offset=0) {
  let s=0;
  for(let j=0;j<a.length;j++) s+=a[j]*b[offset+j];
  return s;
}
function linear(x,w,b) {
  const out = b.slice();
  for(let i=0;i<b.length;i++) out[i]+=dot(x,w,i*x.length);
  return out;
}
function norm(x,w,b) {
  const z=x;
  const mean=z.reduce((a,v)=>a+v,0)/64;
  const variance=z.reduce((a,v)=>a+(v-mean)**2,0)/64;
  return z.map((v,i)=>w[i]*(v-mean)/Math.sqrt(variance+1e-5)+b[i]);
}
function softmax(scores) {
  const max=Math.max(...scores);
  const exp=scores.map(s=>Math.exp(s-max));
  const total=exp.reduce((a,v)=>a+v,0);
  return exp.map(v=>v/total);
}
function attention(rows,i) {
  const mixed=new Float32Array(64);
  for(let h=0;h<64;h+=16) {
    const q=rows[i].subarray(h,h+16);
    const probabilities=softmax(rows.slice(0,i+1).map(row=>dot(q,row,64+h)/4));
    probabilities.forEach((p,t)=>{
      for(let j=h;j<h+16;j++) mixed[j]+=p*rows[t][128+j];
    });
  }
  return mixed;
}
// Four 16-channel heads in each of Q and K, followed by unchanged V.
function rotate(row, position) {
  for (let i=0; i<128; i+=2) {
    const angle=position * Math.pow(10000,-(i%16)/16);
    const cos=Math.cos(angle), sin=Math.sin(angle);
    const a=row[i], b=row[i+1];
    row[i]=a*cos-b*sin;
    row[i+1]=a*sin+b*cos;
  }
}
function forward(ids,weights,rotary=false) {
  const pre=!!weights["final_norm.weight"];
  const embedding=weights["tokens.weight"];
  let states=ids.slice(-32).map((id,t)=>embedding.subarray(id*64,id*64+64)
    .map((v,j)=>rotary ? v : v+weights["positions.weight"][t*64+j]));
  for(let layer=0;layer<2;layer++) {
    const get=name=>weights["blocks."+layer+"."+name];
    const apply=(x,name)=>linear(x,get(name+".weight"),get(name+".bias"));
    const normalize=(x,name)=>norm(x,get(name+".weight"),get(name+".bias"));
    const add=(x,y)=>x.map((v,j)=>v+y[j]);
    const rows=states.map(x=>apply(pre ? normalize(x,"norm1") : x,"qkv"));
    if (rotary) rows.forEach(rotate);
    states=states.map((x,i)=>{
      const residual=add(x,apply(attention(rows,i),"projection"));
      const hidden=pre ? residual : normalize(residual,"norm1");
      const input=pre ? normalize(hidden,"norm2") : hidden;
      const ff=apply(input,"expand").map(v=>0.5*v*(1+Math.tanh(Math.sqrt(2/Math.PI)*(v+0.044715*v**3))));
      const out=add(hidden,apply(ff,"contract"));
      return pre ? out : normalize(out,"norm2");
    });
  }
  const last=pre ? norm(states.at(-1), weights["final_norm.weight"], weights["final_norm.bias"]) : states.at(-1);
  const logits=new Float32Array(40478);
  for(let id=0;id<logits.length;id++) logits[id]=dot(last,embedding,id*64);
  return logits;
}
function sample(scores,temp,random) {
  const top=[];
  for(let i=0;i<scores.length;i++) {
    if(top.length===40 && scores[i]<=scores[top[39]]) continue;
    const pos=top.findIndex(j=>scores[j]<scores[i]);
    top.splice(pos<0?top.length:pos,0,i);
    if(top.length>40) top.pop();
  }
  const p=softmax(top.map(id=>scores[id]/temp));
  let r=random;
  return top.find((_,i)=>(r-=p[i])<=0) ?? top.at(-1);
}

self.onmessage=async ({data})=>{
  try {
    const start=performance.now();
    const file=data.name+".safetensors";
    const [raw,tokenBytes]=await Promise.all([verified((file.startsWith("gpt2-") ? hub2 : hub)+file,hashes[file]),
      verified(tokenizer,bpeChecksum)]);
    const weights=tensors(raw);
    const {model}=JSON.parse(new TextDecoder().decode(tokenBytes));
    const vocab=[];
    for(const [word,id] of Object.entries(model.vocab)) vocab[id]=word;
    const ids=encode(data.prompt,model);
    if(!ids.length) throw Error("Enter a prompt");
    postMessage({inputs:ids.length});
    const ready=performance.now();
    let text="", seed=data.seed;
    for(let count=1;count<=data.length;count++) {
      seed=(Math.imul(1664525,seed)+1013904223)>>>0;
      const id=sample(forward(ids,weights,data.name.startsWith("gpt2-rotary-")),data.temp,seed/4294967296);
      ids.push(id);
      text+=vocab[id].replace("</w>"," ");
      const now=performance.now();
      postMessage({text,count,seconds:(now-ready)/1000,total:(now-start)/1000});
    }
    postMessage({done:true});
  } catch(e) { postMessage({error:e.message+". Check access to Hugging Face or use local mode."}); }
};
