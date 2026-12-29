// CPU inference for verified two-block Mini checkpoints.
// Run outside the UI thread. No prompts are sent to the model host.
// Cache only immutable model assets. Each request creates its own token and KV histories.
let loaded;
async function verified(source, expected) {
  let bytes;
  if (source instanceof Blob) {
    bytes = await source.arrayBuffer();
  } else {
    const response = await fetch(source);
    if (!response.ok) throw Error("Download failed");
    bytes = await response.arrayBuffer();
  }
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
function attention(query,rows,i) {
  const mixed=new Float32Array(64);
  for(let h=0;h<64;h+=16) {
    const q=query.subarray(h,h+16);
    const probabilities=softmax(rows.slice(0,i+1).map(row=>dot(q,row,h)/4));
    probabilities.forEach((p,t)=>{
      for(let j=h;j<h+16;j++) mixed[j]+=p*rows[t][64+j];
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
function forward(ids,weights,rotary=false,cache=null) {
  // Once the window slides, recompute all retained states from their new prefix.
  if(cache && ids.length>32){ cache.length=0; cache=null; }
  const offset=cache?.[0]?.length || 0;
  if(offset && ids.length!==offset+1) throw Error("Cache requires consecutive tokens");
  const pre=!!weights["final_norm.weight"];
  const embedding=weights["tokens.weight"];
  let states=ids.slice(offset?-1:-32).map((id,t)=>embedding.subarray(id*64,id*64+64)
    .map((v,j)=>rotary ? v : v+weights["positions.weight"][(offset+t)*64+j]));
  for(let layer=0;layer<2;layer++) {
    const get=name=>weights["blocks."+layer+"."+name];
    const apply=(x,name)=>linear(x,get(name+".weight"),get(name+".bias"));
    const normalize=(x,name)=>norm(x,get(name+".weight"),get(name+".bias"));
    const add=(x,y)=>x.map((v,j)=>v+y[j]);
    const rows=states.map(x=>apply(pre ? normalize(x,"norm1") : x,"qkv"));
    if(rotary) rows.forEach((row,i)=>rotate(row,offset+i));
    // Only keys and values from earlier positions are needed by subsequent queries.
    const memory=cache ? (cache[layer]??=[]) : [];
    for(const row of rows) memory.push(cache ? row.slice(64) : row.subarray(64));
    states=states.map((x,i)=>{
      const residual=add(x,apply(attention(rows[i],memory,offset+i),"projection"));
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
    const {checkpoint,tokenizer}=data;
    if (checkpoint.name!==data.name) throw Error("Mismatched checkpoint");
    const warm=loaded?.hash===checkpoint.sha256 && loaded?.tokenizer===tokenizer.sha256;
    if(!warm){
      const [raw,tokenBytes]=await Promise.all([
        verified(checkpoint.file ?? (checkpoint.hub+checkpoint.name+".safetensors"),checkpoint.sha256),
        verified(tokenizer.file ?? tokenizer.url,tokenizer.sha256)
      ]);
      if(raw.byteLength!==checkpoint.size)throw Error("Checkpoint size mismatch");
      const weights=tensors(raw);
      const {model}=JSON.parse(new TextDecoder().decode(tokenBytes));
      const vocab=[];
      for(const [word,id] of Object.entries(model.vocab)) vocab[id]=word;
      loaded={weights,model,vocab,hash:checkpoint.sha256,tokenizer:tokenizer.sha256};
    }
    const {weights,model,vocab}=loaded;
    const ids=encode(data.prompt,model);
    if(!ids.length) throw Error("Enter a prompt");
    postMessage({inputs:ids.length});
    const ready=performance.now();
    const cache=data.kv_cache?[]:null;
    let text="", seed=data.seed;
    for(let count=1;count<=data.length;count++) {
      seed=(Math.imul(1664525,seed)+1013904223)>>>0;
      const id=sample(forward(ids,weights,checkpoint.rotary,cache),data.temp,seed/4294967296);
      ids.push(id);
      text+=vocab[id].replace("</w>"," ");
      const now=performance.now();
      postMessage({text,count,seconds:(now-ready)/1000,total:(now-start)/1000});
    }
    postMessage({done:true,warm});
  } catch(e) {
    const hint=data.checkpoint?.file ? "Check the selected weights and tokenizer." : "Check access to Hugging Face or use local mode.";
    postMessage({error:e.message+". "+hint});
  }
};
