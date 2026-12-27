// Run with node --test test_browser_cache.cjs after downloading the three named Forge checkpoints.
const {test}=require("node:test");
const assert=require("node:assert/strict");
const fs=require("node:fs");
const {compileFunction}=require("node:vm");
const source=fs.readFileSync("docs/sampler.js","utf8");
const sampler=compileFunction(source+"\nreturn {tensors,forward};",["self"])({});
for(const name of ["mixed-python","gpt2-python","gpt2-rotary-python"]){
  const file="runs/hub/"+name+"/weights.safetensors";
  test("cached browser logits · "+name,{skip:!fs.existsSync(file)},()=>{
    const bytes=fs.readFileSync(file);
    const weights=sampler.tensors(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength));
    const rotary=name.includes("rotary");
    const tokens=Array.from({length:35},(_,i)=>10+i*31);
    for(const first of [5,31]){
      const cache=[];
      for(let n=first;n<first+4;n++){
        const ids=tokens.slice(0,n);
        const cached=sampler.forward(ids,weights,rotary,cache);
        const full=sampler.forward(ids,weights,rotary);
        assert.equal(cached.length,40478);
        assert.ok(cached.every(Number.isFinite));
        assert.ok(cached.every((v,i)=>v===full[i]),"cached logits differ at "+n);
        if(n>32)assert.equal(cache.length,0);
        else {
          assert.equal(cache.length,2);
          assert.ok(cache.every(layer=>layer.length===n && layer.every(kv=>kv.length===128)));
        }
      }
    }
  });
}
