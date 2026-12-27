const $ = id => document.getElementById(id);
const number = d3.format(",.0f");
const fixed = d3.format(",.2f");
const loss = d3.format(".3f");
const signed = d3.format("+.2f");
const colors = ["#50e6ca", "#ffad61", "#70b7ff", "#ff85b4", "#c4a4ff", "#f6db71", "#91e87e", "#ffa09e", "#8fe3ff", "#e7a2ff", "#dcf17b", "#fac3a1"];
const label = key => key.replace(/-python$/, " · Python").replace(/-rust$/, " · Rust");
const title = name => ({tinystories: "TinyStories", wiki: "Wikipedia", books: "English-PD", edu: "FineWeb-Edu", all: "All sources"}[name] || name);
const embedded = document.getElementById("embedded-data");
const snapshot = embedded && JSON.parse(embedded.textContent);
const params = new URLSearchParams(location.search);
const view = snapshot && ["compare", "rust", "python"].includes(params.get("view"))
  ? params.get("view") : document.body.dataset.view;
document.body.dataset.view = view;
const isComparison = view === "compare";
const visible = key => isComparison || key.endsWith("-" + view);
const selectedRuns = () => Object.entries(report.runs).filter(([key]) => visible(key));
const color = key => colors[Object.keys(report.runs).indexOf(key) % colors.length];
const file = path => snapshot ? Promise.resolve(snapshot[path]) : d3.json("experiments/" + path);
let report;
document.querySelector('.views a[data-view="' + view + '"]').setAttribute("aria-current", "page");
const publicSite = "https://dmoliveira.github.io/transformer-forge-llms-from-scratch/";
function setLinks() {
  for (const link of document.querySelectorAll(".views a")) {
    if (snapshot) link.href = "?view=" + link.dataset.view;
    else if ($("experiment").options.length > 1) link.search = "?experiment=" + encodeURIComponent(report.id);
  }
  if (snapshot) {
    for (const link of document.querySelectorAll("a[href]")) {
      if (!link.closest(".views") && !link.getAttribute("href").startsWith("#")) {
        link.href = new URL(link.getAttribute("href"), publicSite);
      }
    }
  }
}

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
  const width = Math.max(260, root.clientWidth - 2 * parseFloat(getComputedStyle(root).paddingLeft));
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
    .attr("fill", (_, i) => ["#af9aff", "#6de6ed", "#ffc06e", "#fa86ae"][i % 4])
    .attr("class", "data-point").attr("tabindex", 0)
    .append("title").text(d => title(d.data[0]) + " · " + fixed(100*d.value/total) + "%");
  center.append("text").attr("text-anchor", "middle").attr("class", "emphasis")
    .text(fixed(total / 1e6) + "M");
  center.append("text").attr("text-anchor", "middle").attr("y", 22).text("training tokens");
  const legend = d3.select("#mix").append("div").attr("class","legend");
  entries.forEach(([key,data],i) => {
    const item = legend.append("span");
    item.append("i").style("background",["#af9aff", "#6de6ed", "#ffc06e", "#fa86ae"][i%4]);
    item.append("span").text(title(key)+" "+fixed(100*data.train_tokens/total)+"%");
  });
  table("datasets", ["Source", "Train tokens", "Share", "Validation", "Test pool"], entries.map(
    ([name, data]) => [title(name), number(data.train_tokens), fixed(100*data.train_tokens/total) + "%",
      number(data.validation_tokens), number(data.test_tokens)]));
}

function curves() {
  const kind = $("curve").value;
  const runs = selectedRuns();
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
    const rust = runs[i][0].endsWith("-rust");
    const stroke = color(runs[i][0]);
    const path = group.append("path").attr("d", line(values)).attr("stroke", stroke)
      .attr("stroke-width", isComparison && !rust ? 4 : 2.5).attr("fill", "none");
    if (rust && isComparison) path.attr("stroke-dasharray", "6 5");
    else path.attr("class", "series").attr("pathLength", 1);
    group.selectAll("circle").data(values).join("circle").attr("class", "data-point")
      .attr("cx", d => x(d.step)).attr("cy", d => y(d.loss)).attr("r", rust && isComparison ? 3 : 5)
      .attr("fill", stroke).attr("tabindex", 0).append("title")
      .text(d => label(runs[i][0]) + " · step " + d.step + " · " + loss(d.loss));
  });
}

function bars() {
  const metric = $("metric").value;
  const unit = metric.startsWith("top") ? "%" : "";
  const runs = selectedRuns();
  const sources = [...report.metadata.settings.sources, "all"];
  const rows = sources.map(name => runs.map(([, run]) => (name === "all" ? run.test : run.datasets[name])[metric]));
  const block = runs.length * 34 + 52;
  const {width, svg} = plot("bars", block * rows.length, "Test " + metric + " by source and run");
  const x = d3.scaleLinear().domain([0, d3.max(rows.flat())]).range([0, width - 88]);
  const legend = d3.select("#bars").insert("div", "svg").attr("class", "legend");
  runs.forEach(([key]) => {
    const item = legend.append("span");
    item.append("i").style("background",color(key));
    item.append("span").text(label(key));
  });
  rows.forEach((row, j) => {
    const group = svg.append("g").attr("transform", "translate(0," + (j * block) + ")");
    group.append("text").attr("y", 16).attr("font-weight", 700).text(title(sources[j]));
    row.forEach((value, i) => {
      const y = 28 + 34 * i;
      const key = runs[i][0];
      const name = label(key);
      const short = name.replace(" · Python", " · Py").replace(" · Rust", " · Rs");
      const barLabel = width < 520 ? short : name;
      group.append("rect").attr("x", 0).attr("y", y).attr("height", 25).attr("rx", 4)
        .attr("width", x(value)).attr("fill", color(key)).attr("tabindex", 0).attr("class", "data-point")
        .append("title").text(label(runs[i][0]) + " · " + fixed(value) + unit);
      if (x(value) > barLabel.length * 7 + 16) {
        group.append("text").attr("x", 9).attr("y", y+17).style("fill", "#07141c")
          .style("font-weight", "650").text(barLabel);
      }
      group.append("text").attr("x", x(value)+8).attr("y", y+17)
        .text((metric === "loss" ? loss(value) : fixed(value)) + unit);
    });
  });
}

function duration(seconds) {
  const t = Math.round(seconds);
  return Math.floor(t / 60) + "m " + String(t % 60).padStart(2, "0") + "s";
}

function runtimeChart() {
  const runs = selectedRuns();
  const settings = report.metadata.settings;
  const phases = ["Train + validation", ...settings.sources.map(s => "Test · " + title(s)), "Generation"];
  if (settings.ordering) phases.push("Ordering");
  const palette = ["#49dbc4", "#a28bff", "#ff8fba", "#ffbe65", "#75baff", "#d3ec78", "#eb95e4"];
  const rows = runs.map(([key,r]) => {
    const values = ["train", ...settings.sources, "inference", ...(settings.ordering ? ["ordering"] : [])].map(k => r.phases[k]?.wall_s);
    return {key, values, total: values.every(Number.isFinite) ? d3.sum(values) : null};
  });
  const total = rows.every(r => r.total !== null) ? duration(d3.sum(rows, r => r.total)) : "Unavailable";
  const stats = [[total, "Total measured time"], [settings.iterations.length, "Iterations"],
    [rows.length, "Runs"], [number(settings.steps), "Updates / run"],
    [number(settings.steps * rows.length), "Total updates"]];
  $("budget").replaceChildren();
  for (const [value, name] of stats) {
    const item = d3.select("#budget").append("div");
    item.append("strong").text(value);
    item.append("span").text(name);
  }
  $("durations").replaceChildren();
  const legend = d3.select("#durations").append("div").attr("class","legend");
  phases.forEach((name,i) => {
    const item = legend.append("span");
    item.append("i").style("background",palette[i % palette.length]);
    item.append("span").text(name);
  });
  const max = d3.max(rows, r => r.total);
  for (const row of rows) {
    const line = d3.select("#durations").append("div").attr("class","runtime");
    line.append("span").text(label(row.key));
    const track = line.append("div");
    if (row.total !== null) row.values.forEach((v,i) => track.append("span")
      .style("width", 100*v/max+"%").style("background",palette[i % palette.length])
      .attr("title", phases[i]+" · "+fixed(v)+" s"));
    line.append("strong").text(row.total === null ? "—" : duration(row.total));
  }
  table("times", ["Run", ...phases, "Total"], rows.map(row =>
    [label(row.key), ...[...row.values, row.total].map(v => Number.isFinite(v) ? fixed(v)+" s" : "—")]));
}

function metrics() {
  const runs = selectedRuns();
  const labels = runs.map(([key]) => label(key));
  const setup = report.metadata.settings;
  const parent = report.metadata.parent;
  $("parent").hidden = !parent;
  if (parent) {
    table("parent-results", ["Run","Dataset","Parent loss","Final loss","Change","Parent top-1","Final top-1"],
      runs.flatMap(([key,r]) => {
        const previous = parent.runs[key.split("-").at(-1)];
        return [...setup.sources, "all"].map(name => {
          const a = name === "all" ? previous.test : previous.datasets[name];
          const b = name === "all" ? r.test : r.datasets[name];
          return [label(key),title(name),loss(a.loss),loss(b.loss),d3.format("+.3f")(b.loss-a.loss),
            fixed(a.top1)+"%",fixed(b.top1)+"%"];
        });
      }));
  }
  const phases = [
    ["Train update", r => r.training], ["Validation pass", r => r.validation],
    ["Test batch", r => r.test.latency], ["Generation", r => r.inference]
  ];
  const heat = table("heat", ["P95 · ms", ...labels], phases.map(([name, select]) =>
    [name, ...runs.map(([, run]) => fixed(select(run).p95))]));
  heat.selectAll("tr").each(function(_, row) {
    const values = runs.map(([, run]) => phases[row][1](run).p95);
    const scale = d3.scaleLinear().domain([0, d3.max(values)]).range(["#101f39", "#53f1ca"]);
    d3.select(this).selectAll("td").each(function(_, i) {
      if (i) d3.select(this).style("background", scale(values[i-1]))
        .style("color", values[i-1] > d3.max(values)*.53 ? "#06132a" : "#fff");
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
    report.comparisons.filter(c => visible(c.base) && visible(c.candidate)).map(c => [label(c.base),label(c.candidate),d3.format("+.4f")(c.loss_delta),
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

function stages(settings, metadata) {
  $("stages").hidden = !settings.ordering;
  if (!settings.ordering) return;
  const changes = {
    postnorm: "GPT-1 · post-norm",
    prenorm: "Move norms before branches and add a final norm",
    control: metadata.starts ? "GPT-2 · scale residual initialization" : "Continue the four-source model",
    rotary: "Replace learned positions with RoPE",
    loop: "Run both blocks twice, sharing weights",
    ordering: "Train on 25% synthetic ordering data"
  };
  const grid = d3.select("#stage-grid");
  grid.selectAll("*").remove();
  const backends = isComparison ? ["python", "rust"] : [view];
  settings.iterations.forEach(({name},i) => {
    const row = grid.append("div").attr("class","stage");
    const label = row.append("div");
    label.append("b").text(String(i+1).padStart(2,"0") + " / " + name);
    label.append("span").text(changes[name] || name);
    for (const backend of backends) {
      const key = name+"-"+backend, run = report.runs[key];
      const cell = row.append("div");
      cell.append("b").text(backend === "rust" ? "Rust" : "Python").style("color", color(key));
      cell.append("strong").text(loss(run.test.loss)+" loss");
      if (i) {
        const prev = report.runs[settings.iterations[i-1].name+"-"+backend];
        const change = run.test.loss-prev.test.loss;
        cell.append("small").attr("class",change < 0 ? "down" : "up").text(d3.format("+.3f")(change));
      }
      cell.append("span").text(fixed(run.ordering.both)+"% both · "+fixed(run.inference.p95)+" ms p95");
    }
  });
  $("starts").textContent = metadata.starts ?
    "Fresh starts with the same random seed. GPT-2 Mini adds 128 final normalization parameters. Scaling halves the initial residual projection weights. All stages keep the same vocabulary." :
    "Each stage starts from the same mixed-python checkpoint. The second pass adds compute without adding parameters.";
}

function render() {
  const m = report.metadata;
  const s = m.settings;
  const keys = selectedRuns().map(([key]) => key);
  const first = report.runs[keys[0]];
  const best = d3.least(keys, key => report.runs[key].final_val);
  const differences = report.comparisons.filter(c => c.base.endsWith("-python") && c.candidate.endsWith("-rust"));
  const maxGap = d3.max(differences, c => Math.abs(c.loss_delta));
  const bestRun = report.runs[best];
  const selected = isComparison ? "Python and Rust" : view === "rust" ? "Rust" : "Python";
  const family = m.starts ? "GPT-2 Mini" : first.config.architecture === "gpt2" ? "GPT-2" : "GPT-1";
  $("headline").textContent = family + " benchmarks";
  document.title = selected + " · " + family + " benchmarks · Transformer Forge";
  stages(s, m);
  $("pool-note").textContent = s.ordering ? "The chart shows the control pool. The ordering variant replaces 25% of each source with synthetic examples. " : "";
  $("ordering").hidden = !s.ordering;
  if (s.ordering) {
    const rows = selectedRuns();
    table("reason-results", ["Run","Accuracy","Both correct","Peak RSS","Log"],rows.map(([key,r])=>{
      const a = document.createElement("a");
      a.href = "experiments/"+report.id+"/"+key+"/ordering.jsonl";
      a.textContent = "256 decisions";
      return [label(key),fixed(r.ordering.accuracy)+"%",fixed(r.ordering.both)+"%",
        fixed(r.phases.ordering.peak_rss_mib)+" MiB",a];
    }));
    $("reason-bars").replaceChildren();
    for(const [key,r] of rows) {
      const row = d3.select("#reason-bars").append("div").attr("class","runtime");
      row.append("span").text(label(key));
      row.append("div").append("span").style("background",color(key)).style("width",r.ordering.accuracy+"%");
      row.append("strong").text(fixed(r.ordering.accuracy)+"%");
    }
  }
  $("context").textContent = selected + " · " + report.id + (m.starts ? " · GPT-1 → GPT-2" : "");
  const iteration = label(best).split(" · ")[0];
  $("finding").textContent = iteration.charAt(0).toUpperCase() + iteration.slice(1) + " had the lowest validation loss at peak LR " +
    bestRun.config.peak_lr + ". Test metrics cover " + number(bestRun.test.tokens) + " held-out tokens.";
  const cards = [
    ["Test loss", loss(bestRun.test.loss)],
    ["Top-1 accuracy", fixed(bestRun.test.top1) + "%"],
    ["Perplexity", fixed(bestRun.test.perplexity)],
    ["Final validation", loss(bestRun.final_val)]
  ];
  $("summary").replaceChildren();
  for (const [name, value] of cards) {
    const card = d3.select("#summary").append("div");
    card.append("dt").text(name);
    card.append("dd").text(value);
  }
  const highlights = [
    (m.starts ? number(m.starts[s.iterations[0].name].parameters)+" → "+number(m.parameters) : number(m.parameters)) + " parameters · " + number(s.steps) + " updates · " + number(first.train_tokens) + " training tokens per run.",
    "Test loss by dataset · " + Object.entries(bestRun.datasets).map(([name, q]) => title(name) + " " + loss(q.loss)).join(" · ") + ".",
    "Largest Python–Rust test loss gap " + (maxGap < 1e-6 ? "below 0.000001" : d3.format(".6f")(maxGap)) + " nats per token across matched iterations.",
    "Identical generations across backends · " + differences.map(c => label(c.base).split(" · ")[0] + " " + c.identical_generations + "/" + s.requests).join(" · ") + ".",
    m.timing_context || "Timings reflect one trial per run. Use repeated trials for performance comparisons."
  ];
  if (s.iterations.length > 1) {
    const ref = s.iterations[0];
    const next = s.iterations.at(-1);
    const backend = isComparison ? "python" : view;
    const delta = report.runs[next.name+"-"+backend].test.loss - report.runs[ref.name+"-"+backend].test.loss;
    highlights.splice(1, 0, "Test loss " + (delta > 0 ? "rose" : delta < 0 ? "fell" : "held steady") +
      (delta ? " by " + loss(Math.abs(delta)) + " nats per token" : "") +
      " from " + ref.name + " to " + next.name + " in " + selected + ".");
  }
  if (!isComparison) {
    highlights.splice(-3, 2, "Generations matching " + (view === "rust" ? "Python" : "Rust") + " · " +
      differences.map(c => label(c.base).split(" · ")[0] + " " + c.identical_generations + "/" + s.requests).join(" · ") + ".");
  }
  if(m.parent) {
    const previous = m.parent.runs[best.split("-").at(-1)];
    highlights.unshift("Same test set · "+m.parent.name+" scored "+loss(previous.test.loss)+
      " before training. "+iteration+" scored "+loss(bestRun.test.loss)+" after training.");
  }
  if(s.initial) highlights.unshift("Starting checkpoint · "+s.initial.split("/").at(-1)+" · Adam reset for each run.");
  if(s.ordering) highlights.unshift("The two-hop test compares yes and no on 256 questions. See the ordering results below.");
  $("highlights").replaceChildren();
  d3.select("#highlights").selectAll("li").data(highlights).join("li").text(d => d);
  $("legend").replaceChildren();
  keys.forEach((key,i) => {
    const item = d3.select("#legend").append("span");
    item.append("i").style("background", color(key));
    item.append("span").text(label(key));
  });
  const runtime = view === "rust" ? m.rust : view === "python" ? "Python " + m.python : "Python " + m.python + " · " + m.rust;
  $("setup").textContent = runtime + " · LibTorch " + m.torch + " · " + m.platform + " · " + m.machine + " · " + s.threads + " CPU threads · " +
    m.dtype + " · " + first.config.layers + " blocks · width " + first.config.width + " · " +
    first.config.heads + " heads · context " + first.config.context + " · " + s.requests +
    " requests of " + s.generated_tokens + " generated tokens per run.";
  $("build-note").textContent = view === "python" ? "" : m.build_note || "";
  $("json").href = "experiments/" + report.id + "/report.json";
  $("config").textContent = JSON.stringify({metadata:m, models:Object.fromEntries(keys.map(k => [k,report.runs[k].config]))}, null, 2);
  $("status").hidden = true;
  $("results").hidden = false;
  runtimeChart(); mix(); curves(); bars(); metrics();
  setLinks();
}

async function load(id) {
  report = await file(id + "/report.json");
  if (!snapshot) {
    const url = new URL(location.href);
    url.searchParams.set("experiment", id);
    window.history.replaceState(null, "", url);
  }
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
  table("history", ["Run", "Backend", "Corpus", "Updates", "Initial val", "Final val"], history.series.filter(r => isComparison || r.backend.toLowerCase() === view).map(r =>
    [r.name, r.backend, r.dataset, number(r.validation.at(-1)[0]), loss(r.validation[0][1]), loss(r.validation.at(-1)[1])]));
  if (!ids.length) throw Error("No completed experiments");
  $("experiment").replaceChildren(...ids.reverse().map(id => new Option(({ "paired-001":"001 · Two sources", "paired-002":"002 · Four sources", "paired-003":"003 · GPT-1 variants", "paired-004":"004 · GPT-1 → GPT-2" })[id] || id, id)));
  $("experiment").closest("label").hidden = ids.length === 1;
  const selected = params.get("experiment");
  $("experiment").value = ids.includes(selected) ? selected : ids[0];
  return load($("experiment").value);
}).catch(error);
