const {test}=require("node:test");
const assert=require("node:assert/strict");
const {compileFunction}=require("node:vm");
const read=name=>require("node:fs").readFileSync("docs/"+name,"utf8");
const {jobEstimate,stageComparison}=compileFunction(read("budget.js")+"\nreturn {jobEstimate,stageComparison};")();
const report=k=>JSON.parse(read("studies/"+k+"/report.json"));
const reports={devices:report("devices-001"),decoding:report("decoding-002"),packing:report("packing-001")};
const close=(n,expect)=>assert.ok(Math.abs(n-expect)<1e-7,n+" differs from "+expect);
test("End-to-end budget handles limits, fixed overheads and slower stages",()=>{
  close(jobEstimate(60,0,10).overall,1);
  close(jobEstimate(60,1,10).overall,10);
  close(jobEstimate(60,.6,10).saved,32.4);
  close(jobEstimate(60,.6,10).remaining,27.6);
  close(jobEstimate(60,.6,.5).saved,-36);
  for(const args of [[-2,.4,5],[5,2,2],[5,-1,2],[5,1,0],[5,.1,NaN],[1,Infinity,1]])
    assert.throws(()=>jobEstimate(...args),RangeError);
});
test("Every estimate compares the same runtime and unit of work",()=>{
  for(const family of ["gpt1","gpt2"])for(const change of ["training","micro","cache","batch","both","packing"]){
    const r=stageComparison(reports,change,family);
    assert.equal(r.rows.length,change==="packing"?1:2);
    for(const row of r.rows){
      if(change==="packing")close(row.factor,reports.packing.ratios.ms);
      else if(r.clock==="Process CPU time")close(row.factor,reports.decoding.summary[family][row.name.toLowerCase()][change].cpu_factor);
      else {
        const t=reports.devices.summary[family][row.name.toLowerCase()];
        close(row.factor,t.mps16.rate/(change==="training"?t.cpu16:t.mps4).rate);
      }
      for(const f of [0,.1,.75,1]){
        const d=jobEstimate(100,f,row.factor);
        close(d.fixed+d.stage+d.saved,100);
        close(d.overall,1/(1-f+f/row.factor));
      }
    }
  }
  assert.throws(()=>stageComparison(reports,"unknown","gpt2"),RangeError);
  const changed=structuredClone(reports);
  changed.decoding.summary.gpt1.python.cache.changed_tokens=1;
  assert.throws(()=>stageComparison(changed,"cache","gpt1"),/output differs/);
});
