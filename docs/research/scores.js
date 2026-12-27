"use strict";
// Keep the original experiment summaries intact. Only switch the evaluated rows.
function hasScreen(suite) {
  return ["paired-005", "paired-006"].includes(suite);
}
async function scoreView(suite, sample) {
  const screened = hasScreen(suite) && sample === "screened";
  const original = "experiments/" + suite + "/report.json";
  const audit = "studies/rescore-001/report.json";
  async function read(path) {
    const response=await fetch(path);
    if (!response.ok) throw Error("Cannot read "+path);
    return response.json();
  }
  const [data, replay] = await Promise.all([read(original), screened ? read(audit) : null]);
  if (data.id!==suite) throw Error("Unexpected experiment");
  const info={...data, sample:screened?"screened":"original", raw:screened?audit:original,
    report:"benchmarks.html?experiment="+suite, aggregate:"Token-weighted mean"};
  if (screened) {
    const family=Object.keys(replay.metadata.families).find(k=>replay.metadata.families[k]===suite);
    if(!family) throw Error("No screened evaluation for "+suite);
    info.report="holdouts.html?family="+family+"#sensitivity";
    info.aggregate="Equal weight per source";
    info.runs={};
    for(const [id,run] of Object.entries(data.runs)){
      const rescored=replay.runs[family+"-"+id];
      if (!run.weights_sha256 || rescored?.weights_sha256!==run.weights_sha256) {
        throw Error("Screened weights do not match "+id);
      }
      // Fewer rows survive in some domains. The published macro score keeps the
      // original source balance. The pooled count is the actual number scored.
      info.runs[id]={...run,datasets:rescored.datasets,
        test:{...rescored.macro,tokens:rescored.pooled.tokens}};
    }
  }
  return info;
}
