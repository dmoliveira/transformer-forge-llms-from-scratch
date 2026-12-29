const {test} = require("node:test");
const {strict: assert} = require("node:assert");
const {readFileSync} = require("node:fs");
const {compileFunction} = require("node:vm");

const read = file => readFileSync("docs/research/" + file, "utf8");
const routes = JSON.parse(read("strategies.json"));
const atlas = Object.fromEntries(["techniques","work","references","sources"].map(k=>[k,JSON.parse(read(k+".json"))]));
const {examples,entry,studyPlan,plannerPapers} = compileFunction(
  read("shared.js")+"\nObject.assign(atlas, data);\n"+read("strategies.js")+"\nreturn {examples,entry,studyPlan,plannerPapers};",
  ["data","d3","window","location"]
)(atlas,{format:()=>String},{matchMedia:()=>({matches:true})},{href:"https://example.org/forge/strategies.html"});

test("The planner list contains only the method papers and one counterpoint per route",()=>{
  const keys=plannerPapers(routes);
  assert.equal(keys.size,25);
  for(const route of Object.values(routes)){
    assert.ok(keys.has(route.counterpoint));
    for(const id of route.steps) assert.ok(keys.has(atlas.techniques[id].methodSources[0]));
  }
  assert.ok(atlas.references["2309.17249"].venue);
  assert.ok(!keys.has("2309.17249"));
});

test("Every path exports four distinct plans with sources and a real baseline",()=>{
  assert.deepEqual(Object.keys(examples),Object.keys(routes));
  const seen=new Set();
  for(const route of Object.values(routes)){
    assert.equal(route.steps.length,4);
    for(const id of route.steps) {
      const plan=entry(id);
      assert(!seen.has(id));
      seen.add(id);
      assert.equal(plan.status,["81","82","83","84","85","86","87","97"].includes(id)?"pilot":"proposed");
      assert.equal(plan.study_url,"https://example.org/forge/strategies.html#plan-"+id);
      assert.match(plan.related_issue,/\/issues\/\d+$/);
      assert.match(plan.baseline_url,/techniques\.html#t-B\d+$/);
      assert.equal(plan.reading[0].role,"Method");
      assert(plan.suggested_inputs.length);
      for (const source of plan.suggested_inputs) {
        assert(source.url.startsWith("https://example.org/forge/"));
        if (source.url.includes("#candidate-"))assert.equal(source.role,"Evaluation only");
      }
      assert(plan.control && plan.test && plan.metric && plan.parity && plan.limitation);
    }
  }
  assert.equal(seen.size,20);
});

test("Every illustrative chart uses a common scale and stays in bounds",()=>{
  for(const demo of Object.values(examples)){
    const count=Math.round((demo.max-demo.min)/demo.step);
    for(let i=0;i<=count;i++) {
      const [,rows,scale]=demo.compute(demo.min+i*demo.step);
      assert.equal(rows.length,2);
      for(const [,value] of rows)assert(Number.isFinite(value) && value>=0 && value<=scale);
    }
  }
});

const values=(key,x)=>examples[key].compute(x)[1].map(([,n])=>n);
test("Temperature preserves the top answer and changes the probability",()=>{
  const [base,soft]=values("data",2);
  assert(base>soft && soft>.5);
  assert.equal(values("data",1)[1],base);
  assert(values("data",.5)[1]>base);
});
test("Matrix counts match the tied 40,478 by 64 table",()=>{
  assert.deepEqual(values("training",3),[40478*64,40478+64]);
  assert.deepEqual(values("training",0),[4096*64,4096+64]);
});
test("Equal scores at distance zero and unequal head slopes at distance 16",()=>{
  assert.deepEqual(values("context",0),[1,1]);
  assert.deepEqual(values("context",16),[Math.exp(-1),Math.exp(-.25)]);
});
test("The uncompressed tail can fill the entire KV cache",()=>{
  assert.deepEqual(values("decoding",16),[8192,8192]);
  assert.deepEqual(values("decoding",64),[32768,11264]);
});
test("A complete four-step chain requires all four steps to pass",()=>{
  assert.deepEqual(values("reasoning",1),[.9,.9]);
  assert(Math.abs(values("reasoning",4)[1]-.6561)<1e-10);
});

test("Single and combined plan downloads retain the real pilot status and results",()=>{
  for(const route of Object.values(routes)) {
    const plan=studyPlan(route,route.steps);
    const states=new Set(plan.experiments.map(e=>e.status));
    assert.equal(plan.status,states.size===1?plan.experiments[0].status:"mixed");
    for(const row of plan.experiments) {
      assert.equal(studyPlan(route,[row.id]).status,row.status);
      if(row.status==="pilot") {
        assert.ok(row.pilot.summary);
        assert.match(row.pilot.url,/^https:\/\/example[.]org\/forge\/.+[.]html/);
        assert.ok(row.pilot.methods.length && row.pilot.reports.length,row.id);
        assert.equal(new Set(row.pilot.reports).size,row.pilot.reports.length);
        assert.ok(!row.pilot.methods.includes(row.baseline_url));
        const methods=atlas.techniques[row.id].measured_methods;
        for (const id of methods) {
          assert.ok(row.pilot.methods.some(url=>url.endsWith("#t-"+id)));
          for (const path of atlas.techniques[id].records) {
            assert.ok(row.pilot.reports.some(url=>url.endsWith("/"+path)));
          }
        }
      } else assert.equal(row.pilot,null);
    }
  }
});
