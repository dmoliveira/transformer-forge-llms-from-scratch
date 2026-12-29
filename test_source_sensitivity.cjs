const { test } = require("node:test");
const assert = require("node:assert/strict");
const { groups, estimate, crossing } = require("./docs/source-sensitivity.js");
const { readFileSync } = require("node:fs");
const close = (x, y) => assert.ok(Math.abs(x - y) < 1e-10, String(x) + " differs from " + y);
test("The default weighting reproduces every matched test difference", () => {
  for (const study of ["moment-001", "projection-001"]) {
    const report = JSON.parse(readFileSync("docs/studies/" + study + "/report.json"));
    for (const { delta } of Object.values(report.summary)) {
      const stats = groups(delta.sources);
      close(estimate(stats, 1 / 6), delta.loss);
      const threshold = crossing(stats);
      if (threshold !== null) close(estimate(stats, threshold), 0);
      for (const [k, x] of Object.entries(stats.omitted))
        close((11 * x + delta.sources[k]) / 12, delta.loss);
    }
  }
});
test("Zero-crossing, zero slope, and invalid weights", () => {
  assert.equal(crossing({ arc: 1, other: 1 }), null);
  assert.equal(crossing({ arc: -1, other: -2 }), null);
  close(crossing({ arc: -2, other: 1 }), 1 / 3);
  for (const p of [-1, 1.01, NaN]) assert.throws(() => estimate({}, p));
  assert.throws(() => groups({}));
});
