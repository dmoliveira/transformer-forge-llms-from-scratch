// Offline tests for the same Web Worker that powers the Pages playground.
const {test} = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const {compileFunction} = require("node:vm");
const {webcrypto, createHash} = require("node:crypto");
const bytes = value => createHash("sha256").update(value).digest("hex");
const source = fs.readFileSync("docs/sampler.js","utf8");

function offline() {
  const self = {}, messages = [], requests = [];
  const fetch = url => {
    requests.push(url);
    throw Error("Unexpected model download");
  };
  const worker = compileFunction(
    source + "\nreturn {verified};",
    ["self", "postMessage", "crypto", "fetch"],
  )(self, item => messages.push(item), webcrypto, fetch);
  return {...worker, self, messages, requests};
}

test("local file checks precede tensor decoding and never contact a model host", async () => {
  const {verified, self, messages, requests} = offline();
  const fixture = Buffer.from("mini weights");
  const sha256 = bytes(fixture);
  const file = new Blob([fixture]);
  assert.deepEqual(Buffer.from(await verified(file, sha256)), fixture);
  await assert.rejects(verified(new Blob(["mini weight!"]), sha256), /Checksum mismatch/);
  const checkpoint = {name:"file-mini", sha256, size:fixture.length, file};
  const tokenizer = {sha256: bytes("tokenizer"), file:new Blob(["incorrect"])};
  await self.onmessage({data:{name:checkpoint.name, checkpoint, tokenizer}});
  assert.match(messages.at(-1).error, /Checksum mismatch/);
  await self.onmessage({data:{name:"different", checkpoint, tokenizer}});
  assert.match(messages.at(-1).error, /Mismatched checkpoint/);
  assert.deepEqual(requests, []);
});

const registry = JSON.parse(fs.readFileSync("docs/checkpoints.json", "utf8"));
const vocab = "datasets/tokenizer.json";
const selections = [...registry.models.filter(m=>m.run), ...(registry.imports ?? [])].flatMap(item =>
  [item, ...(item.aliases ?? []).map(alias=>({...item,...alias}))]
);
for (const item of selections) {
  const file = "runs/" + item.experiment + "/" + (item.run||item.name) + "/weights.safetensors";
  test("offline import and streaming · " + item.name, {
    skip: !fs.existsSync(file) || !fs.existsSync(vocab)
  }, async () => {
    const {self, messages, requests} = offline();
    const checkpoint = {...item, file:new Blob([fs.readFileSync(file)])};
    const tokenizer = {...registry.tokenizer, file:new Blob([fs.readFileSync(vocab)])};
    const data = {name:item.name, checkpoint, tokenizer, seed:73, temp:.8, kv_cache:true, length:3, prompt:"A small story"};
    const stream = async warm => {
      messages.length = 0;
      await self.onmessage({data});
      assert.deepEqual(messages.at(-1), {done:true, warm});
      assert.ok(messages[0].inputs > 0);
      assert.deepEqual(messages.slice(1,-1).map(x=>x.count), [1,2,3]);
      const last = messages.at(-2);
      assert.ok(last.seconds > 0 && last.total >= last.seconds);
      assert.deepEqual(requests, []);
      return last.text;
    };
    assert.equal(await stream(false), await stream(true));
  });
}
