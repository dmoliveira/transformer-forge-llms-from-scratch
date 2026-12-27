const $ = id => document.getElementById(id);
const number = d3.format(",.0f");
const fixed = d3.format(",.2f");
const loss = d3.format(".3f");
const signed = d3.format("+.2f");
const colors = ["#7addec", "#ffab60", "#a6db92", "#d4a1fb"];
const label = key => key.replace(/-python$/, " · Python").replace(/-rust$/, " · Rust");
const title = name => ({tinystories: "TinyStories", wiki: "Wikipedia", all: "All sources"}[name] || name);
const file = path => d3.json("experiments/" + path);
let report;

function table(id, headers, rows) {
  const parent = $(id);
  parent.replaceChildren();
  const table = d3.select(parent).append("table");
  table.append("thead").append("tr").selectAll("th").data(headers).join("th")
    .attr("scope", "col").text(d => d);
  const body = table.append("tbody");
  for (const row of rows) {
    const tr = body.append("tr");
    row.forEach((value, i) => {
      const td = tr.append("td");
      if (value instanceof Node) td.node().append(value);
      else td.text(value);
      if (i === 0) td.attr("role", "rowheader");
    });
  }
  return body;
}

function plot(id, height, description) {
  const root = $(id);
  root.replaceChildren();
  const width = Math.max(300, root.clientWidth);
  const svg = d3.select(root).append("svg").attr("viewBox", [0, 0, width, height])
    .attr("role", "img").attr("aria-label", description);
  return {width, svg};
}

function mix() {
  const entries = Object.entries(report.metadata.datasets);
  const total = d3.sum(entries, ([, data]) => data.train_tokens);
  const {width, svg} = plot("mix", 260, "Share of available training tokens by source");
  const center = svg.append("g").attr("transform", "translate(" + width / 2 + ",125)");
  const arc = d3.arc().innerRadius(72).outerRadius(112).padAngle(.02);
  const slices = d3.pie().sort(null).value(([, data]) => data.train_tokens)(entries);
  center.selectAll("path").data(slices).join("path").attr("d", arc)
    .attr("fill", (_, i) => ["#7addec", "#ffab60", "#a6db92", "#d4a1fb"][i % 4])
    .attr("class", "data-point").attr("tabindex", 0)
    .append("title").text(d => title(d.data[0]) + " · " + fixed(100*d.value/total) + "%");
  center.append("text").attr("text-anchor", "middle").attr("class", "emphasis")
    .text(fixed(total / 1e6) + "M");
  center.append("text").attr("text-anchor", "middle").attr("y", 22).text("training tokens");
  table("datasets", ["Source", "Train tokens", "Share", "Validation", "Test pool"], entries.map(
    ([name, data]) => [title(name), number(data.train_tokens), fixed(100*data.train_tokens/total) + "%",
      number(data.validation_tokens), number(data.test_tokens)]));
}

function curves() {
  const kind = $("curve").value;
  const runs = Object.entries(report.runs);
  const series = runs.map(([, run]) => run[kind + "_series"]);
  $("curve-note").textContent = kind === "validation"
    ? "Cross-entropy on the same fixed windows. Matching lines can overlap. Hover or focus a marker for exact values."
    : "Mean cross-entropy for each block of 25 optimizer updates. Lower values indicate better next-token predictions.";
  const {width, svg} = plot("lines", 330, kind + " loss per update");
  const x = d3.scaleLinear().domain([0, report.metadata.settings.steps]).range([45, width-18]);
  const y = d3.scaleLinear().domain([d3.min(series.flat(), d => d.loss) * .94,
    d3.max(series.flat(), d => d.loss) * 1.03]).nice().range([283, 12]);
  svg.append("g").attr("transform", "translate(0,283)").call(d3.axisBottom(x).ticks(width < 520 ? 5 : 10));
  svg.append("g").attr("transform", "translate(45,0)").call(d3.axisLeft(y).ticks(6).tickSize(45-width+18));
  svg.append("text").attr("x", width/2).attr("y", 326).attr("text-anchor", "middle").text("Optimizer updates");
  const line = d3.line().x(d => x(d.step)).y(d => y(d.loss));
  series.forEach((values, i) => {
    const group = svg.append("g");
    group.append("path").attr("d", line(values)).attr("stroke", colors[i % 4])
      .attr("stroke-width", 2.5).attr("fill", "none").attr("stroke-dasharray", i % 2 ? "6 5" : null);
    group.selectAll("circle").data(values).join("circle").attr("class", "data-point")
      .attr("cx", d => x(d.step)).attr("cy", d => y(d.loss)).attr("r", i % 2 ? 3 : 5)
      .attr("fill", colors[i % 4]).attr("tabindex", 0).append("title")
      .text(d => label(runs[i][0]) + " · step " + d.step + " · " + loss(d.loss));
  });
}

function bars() {
  const metric = $("metric").value;
  const unit = metric.startsWith("top") ? "%" : "";
  const runs = Object.entries(report.runs);
  const sources = [...report.metadata.settings.sources, "all"];
  const rows = sources.map(name => runs.map(([, run]) => (name === "all" ? run.test : run.datasets[name])[metric]));
  const block = runs.length * 28 + 54;
  const {width, svg} = plot("bars", block * rows.length, "Test " + metric + " by source and run");
  const x = d3.scaleLinear().domain([0, d3.max(rows.flat())]).range([0, width - 92]);
  rows.forEach((row, j) => {
    const group = svg.append("g").attr("transform", "translate(0," + (j * block) + ")");
    group.append("text").attr("y", 16).attr("font-weight", 700).text(title(sources[j]));
    row.forEach((value, i) => {
      const y = 28 + 28 * i;
      group.append("rect").attr("x", 0).attr("y", y).attr("height", 18).attr("rx", 3)
        .attr("width", x(value)).attr("fill", colors[i % 4]).attr("tabindex", 0).attr("class", "data-point")
        .append("title").text(label(runs[i][0]) + " · " + fixed(value) + unit);
      group.append("text").attr("x", x(value)+8).attr("y", y+14)
        .text((metric === "loss" ? loss(value) : fixed(value)) + unit);
    });
  });
}

function metrics() {
  const runs = Object.entries(report.runs);
  const labels = runs.map(([key]) => label(key));
  const setup = report.metadata.settings;
  const phases = [
    ["Train update", r => r.training], ["Validation pass", r => r.validation],
    ["Test batch", r => r.test.latency], ["Generation", r => r.inference]
  ];
  const heat = table("heat", ["P95 · ms", ...labels], phases.map(([name, select]) =>
    [name, ...runs.map(([, run]) => fixed(select(run).p95))]));
  heat.selectAll("tr").each(function(_, row) {
    const values = runs.map(([, run]) => phases[row][1](run).p95);
    const scale = d3.scaleLinear().domain([0, d3.max(values)]).range(["#e0eff5", "#07516b"]);
    d3.select(this).selectAll("td").each(function(_, i) {
      if (i) d3.select(this).style("background", scale(values[i-1]))
        .style("color", values[i-1] > d3.max(values)*.65 ? "#fff" : "#0a2435");
    });
  });
  table("training", ["Run", "Train mean", "Last 25", "Initial val", "Final val", "Tokens/s"],
    runs.map(([key,r]) => [label(key),loss(r.train_loss),loss(r.final_train_loss),
      loss(r.initial_val),loss(r.final_val),fixed(r.train_tps)]));
  table("quality", ["Run", "Dataset", "Tokens", "Loss", "Perplexity", "Bits/token", "Top-1", "Top-5"],
    runs.flatMap(([key,r]) => Object.entries({...r.datasets, all:r.test}).map(([name,q]) =>
      [label(key),title(name),number(q.tokens),loss(q.loss),fixed(q.perplexity),
        loss(q.bits_per_token),fixed(q.top1)+"%",fixed(q.top5)+"%"])));
  table("timing", ["Run", "Phase", "Samples", "P50", "P95", "P99", "Tokens/s"],
    runs.flatMap(([key,r]) => phases.map(([name, select], i) => {
      const t = select(r);
      const speed = [r.train_tps, null, r.test_tps, r.generated_tps][i];
      return [label(key),name,number(t.n),fixed(t.p50),fixed(t.p95),fixed(t.p99),
        speed === null ? "—" : fixed(speed)];
    })));
  table("memory", ["Run", "Train + validation (MiB)", "Test (MiB)", "Inference (MiB)", "Generated IDs", "Unique IDs"],
    runs.map(([key,r]) => [label(key),fixed(r.phases.train.peak_rss_mib),
      fixed(d3.max(setup.sources, name => r.phases[name].peak_rss_mib)),
      fixed(r.phases.inference.peak_rss_mib),number(r.generated_tokens),number(r.generated_vocabulary)]));
  table("comparisons", ["Reference", "Candidate", "Test loss Δ", "Top-1 Δ", "Train tokens/s Δ", "Generation P95 Δ", "Train RSS Δ"],
    report.comparisons.map(c => [label(c.base),label(c.candidate),d3.format("+.4f")(c.loss_delta),
      signed(c.top1_delta_pp)+" pp",signed(c.train_tps_pct)+"%",signed(c.p95_pct)+"%",signed(c.rss_mib)+" MiB"]));
  table("files", ["Run", "Peak LR", "Config", "Training", "Test", "Inference", "Memory"],
    runs.map(([key,r]) => {
      function link(file, name) {
        const a = document.createElement("a");
        a.href = "experiments/" + report.id + "/" + key + "/" + file;
        a.textContent = name;
        return a;
      }
      const files = document.createElement("span");
      for (const name of setup.sources) files.append(link(name+".jsonl",title(name)), " ");
      const phaseLinks = document.createElement("span");
      phaseLinks.append(link("phases.json", "JSON"));
      if (r.inference_log) phaseLinks.append(" · ", link("inference-seeded.json", "Rerun"));
      return [label(key), r.config.peak_lr, link("config.json","JSON"),
        link("metrics.jsonl","JSONL"), files, link(r.inference_log || "inference.jsonl","JSONL"), phaseLinks];
    }));
}

function render() {
  const m = report.metadata;
  const s = m.settings;
  const keys = Object.keys(report.runs);
  const first = report.runs[keys[0]];
  const best = d3.least(keys, key => report.runs[key].test.loss);
  const differences = report.comparisons.filter(c => c.base.endsWith("-python") && c.candidate.endsWith("-rust"));
  const maxGap = d3.max(differences, c => Math.abs(c.loss_delta));
  const highlights = [
    number(m.parameters) + " parameters · " + number(s.steps) + " updates · " + number(first.train_tokens) + " training tokens per run.",
    "Lowest test loss " + loss(report.runs[best].test.loss) + " on " + number(first.test.tokens) + " targets · " +
      keys.filter(k => Math.abs(report.runs[k].test.loss - report.runs[best].test.loss) < 1e-6).map(label).join(" and ") + ".",
    "Largest Python–Rust test loss gap " + (maxGap < 1e-6 ? "below 0.000001" : d3.format(".6f")(maxGap)) + " nats per token across matched iterations.",
    "Identical generations across backends · " + differences.map(c => label(c.base).split(" · ")[0] + " " + c.identical_generations + "/" + s.requests).join(" · ") + ".",
    m.timing_context || "Timings reflect one trial per run. Use repeated trials for performance comparisons."
  ];
  if (s.iterations.length > 1) {
    const ref = s.iterations[0];
    const next = s.iterations.at(-1);
    const delta = report.runs[next.name+"-python"].test.loss - report.runs[ref.name+"-python"].test.loss;
    highlights.splice(2, 0, "Python test loss changed by " + signed(delta) + " nats per token from " +
      ref.name + " to " + next.name + ". See the comparison table for both backends.");
  }
  $("highlights").replaceChildren();
  d3.select("#highlights").selectAll("li").data(highlights).join("li").text(d => d);
  $("legend").replaceChildren();
  keys.forEach((key,i) => {
    const item = d3.select("#legend").append("span");
    item.append("i").style("background", colors[i % 4]);
    item.append("span").text(label(key));
  });
  $("setup").textContent = m.platform + " · " + m.machine + " · " + s.threads + " CPU threads · " +
    m.dtype + " · " + first.config.layers + " blocks · width " + first.config.width + " · " +
    first.config.heads + " heads · context " + first.config.context + " · " + s.requests +
    " requests of " + s.generated_tokens + " generated tokens per run.";
  $("build-note").textContent = m.build_note || "";
  $("json").href = "experiments/" + report.id + "/report.json";
  $("config").textContent = JSON.stringify({metadata:m, models:Object.fromEntries(keys.map(k => [k,report.runs[k].config]))}, null, 2);
  $("status").hidden = true;
  $("results").hidden = false;
  mix(); curves(); bars(); metrics();
}

async function load(id) {
  report = await file(id + "/report.json");
  render();
}

function error() {
  $("status").hidden = false;
  $("status").textContent = "Cannot load this experiment. Serve the docs folder over HTTP and check the report index.";
}
$("curve").addEventListener("change", curves);
$("metric").addEventListener("change", bars);
$("experiment").addEventListener("change", event => load(event.target.value).catch(error));
window.addEventListener("resize", () => { if (report) { mix(); curves(); bars(); } });
Promise.all([file("index.json"), file("history.json")]).then(([ids, history]) => {
  table("history", ["Run", "Backend", "Corpus", "Updates", "Initial val", "Final val"], history.series.map(r =>
    [r.name, r.backend, r.dataset, number(r.validation.at(-1)[0]), loss(r.validation[0][1]), loss(r.validation.at(-1)[1])]));
  if (!ids.length) throw Error("No completed experiments");
  $("experiment").replaceChildren(...ids.reverse().map(id => new Option(id, id)));
  return load(ids[0]);
}).catch(error);
