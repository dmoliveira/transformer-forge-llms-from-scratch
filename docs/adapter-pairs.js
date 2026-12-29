"use strict";

// Two prompts ask opposite questions about the same threshold. Exactly one
// correct answer means the decoder replied the same way on both prompts.
function pairBreakdown(margins) {
  if (!margins.length || margins.length % 8 || !margins.every(Number.isFinite))
    throw Error("Expected full eight-question groups");
  const out = { right: 0, same: 0, inverted: 0, bothYes: 0, bothNo: 0 };
  for (let i = 0; i < margins.length; i += 2) {
    const more = margins[i] >= 0;
    const less = margins[i + 1] >= 0;
    if (more === less) {
      out.same++;
      out[more ? "bothYes" : "bothNo"]++;
    } else if (more === i % 8 < 4) {
      out.right++;
    } else {
      out.inverted++;
    }
  }
  return out;
}

// The mean across implementations is saved per seed. Keep the three order
// differences paired, without treating repeated runtimes as extra trials.
function orderChanges(arms, bank, unit) {
  const denominator = { groups: 32, pairs: 128, correct: 256 }[unit];
  const field = bank + "_" + unit;
  if (!denominator || !["in_range", "larger"].includes(bank)) throw Error("Unknown scoring rule");
  return [73, 137, 211].map((seed) => {
    const scores = ["dense", "lora"].map((arm) => arms[arm].seeds[seed][field]);
    if (!scores.every((v) => Number.isFinite(v) && v >= 0 && v <= denominator))
      throw Error("Invalid score");
    return (scores[1] - scores[0]) / denominator;
  });
}

if (typeof module === "object") module.exports = { pairBreakdown, orderChanges };
