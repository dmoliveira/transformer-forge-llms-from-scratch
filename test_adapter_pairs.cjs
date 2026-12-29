const { test } = require("node:test");
const assert = require("node:assert/strict");
const { pairBreakdown } = require("./docs/adapter-pairs.js");

test("the paired chart distinguishes inversions, agreement and sign ties", () => {
  const right = [1, -1, 1, -1, -1, 1, -1, 1];
  assert.equal(pairBreakdown(right).right, 4);
  assert.equal(pairBreakdown(right.map((v) => -v)).inverted, 4);
  assert.deepEqual(pairBreakdown([1, 1, -1, -1, 0, 0, -1, 0]), {
    right: 1,
    same: 3,
    inverted: 0,
    bothYes: 2,
    bothNo: 1,
  });
  assert.throws(() => pairBreakdown([1, -1]));
  assert.throws(() => pairBreakdown([...right.slice(0, 7), NaN]));
});

test("the pair breakdown reconstructs accuracy for every group outcome", () => {
  for (let n = 0; n < 256; n++) {
    const m = Array.from({ length: 8 }, (_, i) => (n & (1 << i) ? 1 : -1));
    const counts = pairBreakdown(m);
    const total = m.filter((v, i) => v === [1, -1, 1, -1, -1, 1, -1, 1][i]).length;
    assert.equal(counts.right * 2 + counts.same, total);
    assert.equal(counts.right + counts.inverted + counts.same, 4);
    assert.equal(counts.bothYes + counts.bothNo, counts.same);
  }
});

test("Order differences reconstruct the published group comparison and answer rates", () => {
  const { orderChanges } = require("./docs/adapter-pairs.js");
  const d = JSON.parse(require("node:fs").readFileSync("docs/studies/adapter-001/report.json"));
  for (const family of Object.values(d.summary)) {
    for (const bank of ["in_range", "larger"]) {
      for (const [unit, denom] of [
        ["correct", 256],
        ["pairs", 128],
        ["groups", 32],
      ]) {
        const scores = orderChanges(family.arms, bank, unit);
        const avg = scores.reduce((s, v) => s + v, 0) / 3;
        const field = bank + "_" + unit;
        const value = (family.arms.lora.mean[field] - family.arms.dense.mean[field]) / denom;
        assert.ok(Math.abs(value - avg) < 1e-12);
        if (unit === "groups") assert.ok(Math.abs(avg - family.lora_vs_dense[bank].delta) < 1e-12);
      }
    }
  }
});
