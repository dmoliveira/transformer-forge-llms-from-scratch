const test = require("node:test");
const assert = require("node:assert/strict");
const { begin, record, distribution, matches } = require("./docs/playground-tools.js");
const base = {
  architecture: "gpt1",
  size: 1024,
  sha256: "a".repeat(64),
  trainer: "rust",
  experiment: "dsir-001",
  title: "GPT-1 · Rust · Importance resampling",
  name: "dsir-rust",
  description: "seed 137",
};
test("the model search can combine seed, family and trainer", () => {
  assert.ok(matches(base, "137 gpt-1 DSIR", "gpt1", "rust"));
  assert.ok(matches(base, "importance resampling", "", ""));
  assert.ok(!matches(base, "137", "gpt2", "rust"));
  assert.ok(!matches(base, "137", "gpt1", "python"));
  assert.ok(matches({ ...base, aliases: [{ trainer: "python" }] }, "137", "gpt1", "python"));
  assert.ok(!matches(base, "nothing", "", ""));
});
test("per-token clocks separate setup from decoding and exclude prompts, generated text and local names", () => {
  const run = begin(
    { ...base, name: "private path", file: "local file" },
    {
      seed: 77,
      backend: "Browser · JavaScript",
      length: 3,
      temp: 0.7,
      kv_cache: true,
      prompt: "private request",
    },
  );
  record(run, { inputs: 4 });
  for (const [i, ms] of [8, 11, 24].entries())
    record(run, {
      seconds: ms / 1000,
      total: 1 + ms / 1000,
      count: i + 1,
      text: "private response",
    });
  record(run, { done: true, warm: false });
  assert.equal(run.engine, "browser");
  assert.equal(run.setup_ms, 1000);
  assert.equal(run.first_token_ms, 1008);
  assert.equal(run.generation_ms, 24);
  assert.equal(run.total_ms, 1024);
  assert.equal(run.total_tokens, 7);
  assert.equal(run.tokens_per_second, 125);
  assert.equal(run.weights_reused, false);
  assert.equal(run.finished, true);
  assert.deepEqual(run.token_latency, { n: 3, p50_ms: 8, p95_ms: 13, p99_ms: 13 });
  assert.doesNotMatch(JSON.stringify(run), /private|local file|response|request"|prompt/);
});
test("ties and one observation use the nearest rank", () => {
  assert.equal(distribution([]), null);
  assert.deepEqual(distribution([12]), { n: 1, p50_ms: 12, p95_ms: 12, p99_ms: 12 });
  assert.deepEqual(distribution(Array.from({ length: 100 }, (_, i) => 100 - i)), {
    n: 100,
    p50_ms: 50,
    p95_ms: 95,
    p99_ms: 99,
  });
  const run = begin(base, { backend: "python" });
  record(run, { inputs: 3 });
  record(run, { count: 1, seconds: 0, total: 0 });
  record(run, { done: true });
  assert.equal(run.weights_reused, null);
  assert.equal(run.tokens_per_second, null);
});
test("trainer links select a pinned file without giving a renamed import a false origin", () => {
  const { trainingFile } = require("./docs/playground-tools.js");
  const other = {
    name: "adam-factored-rust",
    trainer: "rust",
    run: "gpt1-137-factored-rust",
    config: "adam-factored-rust.json",
  };
  const model = {
    ...base,
    name: "adam-factored-python",
    config: "adam-factored-python.json",
    trainer: "python",
    hub: "pinned/",
    aliases: [other],
  };
  const selected = trainingFile(model, other.name);
  for (const [k, v] of Object.entries(other)) assert.equal(selected[k], v);
  assert.equal(selected.sha256, model.sha256);
  assert.equal(trainingFile(model, "rust").name, other.name);
  assert.equal(trainingFile(model, "unknown").name, model.name);
  assert.ok(matches(model, "adam-factored-rust", "gpt1", "rust"));
  assert.equal(begin(selected, { backend: "browser" }).model.trainer_file, "rust");
  assert.equal(begin(selected, {}).model.trainer, "python+rust");
  const imported = { ...model, file: {} };
  assert.equal(trainingFile(imported, other.name), imported);
  assert.equal(begin(imported, {}).model.trainer_file, null);
});
