const $ = id => document.getElementById(id);
const number = d3.format(",.0f");
const fixed = d3.format(",.2f");
const loss = d3.format(".3f");
const signed = d3.format("+.2f");
const colors = ["#50e6ca", "#ffad61", "#70b7ff", "#ff85b4", "#c4a4ff", "#f6db71", "#91e87e", "#ffa09e", "#8fe3ff", "#e7a2ff", "#dcf17b", "#fac3a1"];
const label = key => key.replace(/-python$/, " · Python").replace(/-rust$/, " · Rust");
const title = name => ({tinystories: "TinyStories", wiki: "Wikipedia", books: "English-PD", edu: "FineWeb-Edu", openbooks:"English-PD extra",
  pg19:"PG-19", finemath:"FineMath 4+", openmath:"OpenMathInstruct-2", gsm8k:"GSM8K",
  arc_easy:"ARC Easy", arc_hard:"ARC Challenge", synlogic:"SynLogic Easy", all: "All sources"}[name] || name);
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
  const m = report.metadata;
  const stage = $("mix-stage").value;
  const pool = m.pools?.[stage]?.tokens;
  const draws = m.draws?.targets[stage];
  const entries = Object.entries(m.datasets).map(([name,r]) =>
    [name,{...r, available:r.train_tokens, train_tokens:pool ? (pool[name] || 0) : r.train_tokens}]);
  const total = d3.sum(entries, ([, data]) => data.train_tokens);
  const {width, svg} = plot("mix", 260, "Share of available training tokens by source");
  const center = svg.append("g").attr("transform", "translate(" + width / 2 + ",125)");
  const arc = d3.arc().innerRadius(72).outerRadius(112).padAngle(.02);
  const slices = d3.pie().sort(null).value(([, data]) => data.train_tokens)(entries);
  center.selectAll("path").data(slices).join("path").attr("d", arc)
    .attr("fill", (_, i) => colors[i])
    .attr("class", "data-point").attr("tabindex", 0)
    .append("title").text(d => title(d.data[0]) + " · " + fixed(100*d.value/total) + "%");
  center.append("text").attr("text-anchor", "middle").attr("class", "emphasis")
    .text(fixed(total / 1e6) + "M");
  center.append("text").attr("text-anchor", "middle").attr("y", 22).text(pool ? "pool tokens" : "training tokens");
  const legend = d3.select("#mix").append("div").attr("class","legend");
  entries.forEach(([key,data],i) => {
    if (!data.train_tokens) return;
    const item = legend.append("span");
    item.append("i").style("background",colors[i]);
    item.append("span").text(title(key)+" "+fixed(100*data.train_tokens/total)+"%");
  });
  if (draws) {
    table("datasets", ["Source", "Pool IDs", "Share", "Targets drawn", "Available IDs"], entries.map(
      ([name,r])=>[title(name),number(r.train_tokens),fixed(100*r.train_tokens/total)+"%",
        number(draws[name]),number(r.available)]));
    return;
  }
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

function qualitySources() {
  const options = report.metadata.settings;
  return options.blend && $("source").value !== "every"
    ? [$("source").value] : [...options.sources, "all"];
}

function bounds() {
  const paired=report.metadata.paired_loss;
  const selected=$("loss-pair").value;
  if(!paired || !selected)return;
  const names={all:"All 12 sources",core:"Core · 4",literature:"Extra books · 2",math:"Math · 3",logic:"Logic and science · 3"};
  const rows=Object.entries(paired.comparisons[selected]).map(([key,v])=>[
    names[key] || title(key),loss(v.before),loss(v.after),d3.format("+.4f")(v.delta),
    v.interval.map(d3.format("+.4f")).join(" to "),
    v.interval[1]<0?"Lower":v.interval[0]>0?"Higher":"Includes zero"
  ]);
  table("loss-bounds",["Group or dataset","Before","After","Loss Δ","95% interval","Direction"],rows);
}
function impact() {
  const settings = report.metadata.settings;
  $("transfer").hidden = !settings.blend;
  if (!settings.blend) return;
  const estimates=report.metadata.paired_loss;
  $("intervals").hidden=!estimates;
  if(estimates){
    const options=Object.keys(estimates.comparisons).filter(k=>isComparison||k.split("..").every(n=>n.endsWith("-"+view)));
    const old=$("loss-pair").value;
    $("loss-pair").replaceChildren(...options.map(k=>new Option(k.replace(".."," → "),k)));
    const preferred="base-"+(view==="rust"?"rust":"python")+"..logic-"+(view==="rust"?"rust":"python");
    $("loss-pair").value=options.includes(old)?old:options.includes(preferred)?preferred:options[0];
    bounds();
  }
  const columns = settings.iterations.slice(1).flatMap(({name},i) =>
    (isComparison ? ["python","rust"] : [view]).map(b => [settings.iterations[i].name+"-"+b, name+"-"+b]));
  const value = (key,source) => (source==="all" ? report.runs[key].test : report.runs[key].datasets[source]).loss;
  const rows = ["all",...settings.sources].map(source =>
    [source,...columns.map(([a,b])=>value(b,source)-value(a,source))]);
  const max = d3.max(rows, r=>d3.max(r.slice(1), Math.abs)) || 1;
  const scale = d3.scalePow().exponent(.5).domain([-max,0,max]).range(["#40e4c0","#142538","#ff9d55"]);
  const body = table("impact", ["Loss Δ", ...columns.map(([,key])=>label(key))], rows.map(
    ([source,...values])=>[title(source), ...values.map(d3.format("+.3f"))]));
  body.selectAll("tr").each(function(_,i) {
    d3.select(this).selectAll("td").each(function(_,j) {
      if (!j) return;
      const n = rows[i][j], c=scale(n);
      d3.select(this).style("background",c).style("color",d3.lab(c).l > 56 ? "#061020" : "#f9fdff")
        .attr("title",title(rows[i][0])+" · "+label(columns[j-1][1])+" · "+d3.format("+.6f")(n));
    });
  });
}

function bars() {
  const metric = $("metric").value;
  const unit = metric.startsWith("top") ? "%" : "";
  const runs = selectedRuns();
  const sources = qualitySources();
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
  const palette = ["#52dcbb", "#a28bff", "#ff8fba", "#ffbe65", "#75baff", "#d3ec78", "#eb95e4", "#f48772", "#87d8de", "#667ee9", "#feceaf", "#b0cf75", "#edb6ef", "#82f4a4", "#d9ddff"];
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
        return qualitySources().map(name => {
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
    runs.flatMap(([key,r]) => qualitySources().map(name=>[name,name==="all" ? r.test : r.datasets[name]]).map(([name,q]) =>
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
    base: "25% each from the four core sources",
    literature: "Replace 10% of the pool with two book collections",
    math: "Add 25% math while keeping both book slices",
    logic: "Add 10% logic and science, leaving 55% core",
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
  $("starts").textContent = settings.blend ?
    "Every stage restarts from "+settings.initial+" with fresh Adam state. The training samples use the same offsets. Each replacement removes equal counts from the four core sources." : metadata.starts ?
    "Fresh starts with the same random seed. GPT-2 Mini adds 128 final normalization parameters. Scaling halves the initial residual projection weights. All stages keep the same vocabulary." :
    "Each stage starts from the same mixed-python checkpoint. The second pass adds compute without adding parameters.";
}

function diagnostics() {
  const d = report.metadata.diagnostics;
  $("diagnostics").hidden = !d;
  if (!d) return;
  const selected = $("probe-score").value;
  const tasks = ["ordering","boolean","addition","reversed"];
  const engines = isComparison ? ["python","rust"] : [view];
  const names = ["parent", ...report.metadata.settings.iterations.map(r=>r.name)];
  const format = selected==="loss" ? loss : v=>fixed(v)+"%";
  const keys = names.flatMap(n => engines.map(b=>n+"-"+b));
  const values = keys.map(key=>tasks.map(k=>d.runs[key].tasks[k][selected]));
  const body = table("probe-table",["Checkpoint","Ordering","Boolean","Addition","Reversed","p95 ms","Peak RSS","Log"],
    keys.map((key,i)=>{
      const link=document.createElement("a");
      link.href="experiments/"+report.id+"/diagnostics/"+key+".jsonl";
      link.textContent="JSONL";
      return [label(key),...values[i].map(format),fixed(d.runs[key].latency.p95),fixed(d.runs[key].phase.peak_rss_mib)+" MiB",link];
    }));
  body.selectAll("tr").each(function(_,i){
    d3.select(this).selectAll("td").each(function(_,j){
      if(j<1 || j>4 || selected==="loss")return;
      const center=selected==="both"?25:50;
      const shade=d3.scaleLinear().domain([0,center,100]).range(["#883925","#142538","#53e3c0"])(values[i][j-1]);
      d3.select(this).style("background",shade).style("color",d3.lab(shade).l>55?"#05111c":"#fff");
    });
  });
  const note=engines.map(b=>{
    const delta=tasks.slice(0,3).map(k=>d.runs["logic-"+b].tasks[k].accuracy-d.runs["base-"+b].tasks[k].accuracy);
    return (b==="rust"?"Rust":"Python")+" "+signed(d3.mean(delta))+" pp";
  });
  $("probe-result").textContent="Change in mean accuracy across the three standard tasks, base to final mix · "+note.join(" · ")+
    ". Latency is for 32 decisions. Separate diagnostic workers took "+duration(d.total_s)+" across both engines, excluded from training totals.";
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
  const family = m.starts || first.config.architecture === "gpt2" ? "GPT-2 Mini" : "GPT-1 Mini";
  $("headline").textContent = family + (s.blend ? " data mixes" : " benchmarks");
  document.title = selected + " · " + family + " benchmarks · Transformer Forge";
  stages(s, m);
  $("mix-control").hidden = $("source-control").hidden = !s.blend;
  $("mix-stage").replaceChildren(...s.iterations.map(i=>new Option(i.name,i.name)));
  $("mix-stage").value = s.iterations.at(-1).name;
  $("source").replaceChildren(new Option("All sources combined","all"),
    ...s.sources.map(k => new Option(title(k),k)),new Option("Show every source","every"));
  $("pool-note").textContent = s.blend
    ? "The wheel shows the four-million-ID training pool for the selected stage. Replaying the sampler gives "+
      number(first.train_tokens)+" targets across "+number(m.draws.windows)+" windows. Available IDs include all packed training material in this experiment. "
    : (s.ordering ? "The control pool is shown. The ordering stage substitutes 25% synthetic examples. " : "") +
      "Sampling follows the number of available training windows. ";
  $("ordering-note").textContent = (s.blend ? "Ordering is an evaluation only. None of these pools adds the synthetic comparison curriculum. " :
    "Rotary replaces learned positions. Loop runs the same blocks twice. Ordering replaces 25% of each training pool with synthetic examples. ") +
    "Python and Rust share the starting weights at each stage. This narrow probe cannot establish general reasoning ability.";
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
  if (s.blend) {
    const index = highlights.findIndex(t=>t.startsWith("Test loss by dataset"));
    const groups = [["Original four",["tinystories","wiki","books","edu"]], ["Extra books",["pg19","openbooks"]],
      ["Math",["finemath","openmath","gsm8k"]],["Science & logic",["arc_easy","arc_hard","synlogic"]]];
    const baseRun = report.runs["base-"+best.split("-").at(-1)];
    const finalRun = report.runs[s.iterations.at(-1).name+"-"+best.split("-").at(-1)];
    highlights[index] = "Base → final mix, mean test loss change · "+groups.map(([name,keys]) =>
      name+" "+d3.format("+.3f")(d3.mean(keys,k=>finalRun.datasets[k].loss-baseRun.datasets[k].loss))).join(" · ")+".";
    highlights.push("Each source supplies 4,096 test targets. Lower language loss on worked examples alone cannot establish math accuracy.");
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
  $("setup").textContent = runtime + " · LibTorch " + m.torch + " · " + m.platform + " · " + m.machine + " · " + s.threads + (s.threads === 1 ? " CPU thread · " : " CPU threads · ") +
    m.dtype + " · " + first.config.layers + " blocks · width " + first.config.width + " · " +
    first.config.heads + " heads · context " + first.config.context + " · " + s.requests +
    " requests of " + s.generated_tokens + " generated tokens per run.";
  $("build-note").textContent = view === "python" ? "" : m.build_note || "";
  $("json").href = "experiments/" + report.id + "/report.json";
  $("config").textContent = JSON.stringify({metadata:m, models:Object.fromEntries(keys.map(k => [k,report.runs[k].config]))}, null, 2);
  $("status").hidden = true;
  $("results").hidden = false;
  for(const note of document.querySelectorAll("[data-lesson-suite]")){
    note.hidden=note.dataset.lessonSuite!==report.id;
  }
  runtimeChart(); mix(); curves(); bars(); metrics(); impact(); diagnostics();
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
  const section = location.hash && $(location.hash.slice(1));
  if (section && !section.hidden && section.closest("#results")) {
    if (section.tagName === "DETAILS") section.open = true;
    section.scrollIntoView();
  }
}

function error() {
  $("status").hidden = false;
  $("status").textContent = "Cannot load this experiment. Serve the docs folder over HTTP and check the report index.";
}
$("curve").addEventListener("change", curves);
$("metric").addEventListener("change", bars);
$("loss-pair").addEventListener("change", bounds);
$("mix-stage").addEventListener("change", mix);
$("probe-score").addEventListener("change", () => { diagnostics(); setLinks(); });
$("source").addEventListener("change", () => { bars(); metrics(); setLinks(); });
$("experiment").addEventListener("change", event => load(event.target.value).catch(error));
window.addEventListener("resize", () => { if (report) { mix(); curves(); bars(); } });
Promise.all([file("index.json"), file("history.json")]).then(([ids, history]) => {
  table("history", ["Run", "Backend", "Corpus", "Updates", "Initial val", "Final val"], history.series.filter(r => isComparison || r.backend.toLowerCase() === view).map(r =>
    [r.name, r.backend, r.dataset, number(r.validation.at(-1)[0]), loss(r.validation[0][1]), loss(r.validation.at(-1)[1])]));
  if (!ids.length) throw Error("No completed experiments");
  $("experiment").replaceChildren(...ids.reverse().map(id => new Option(({ "paired-001":"001 · Two sources", "paired-002":"002 · Four sources", "paired-003":"003 · GPT-1 variants", "paired-004":"004 · GPT-1 → GPT-2", "paired-005":"005 · GPT-1 data", "paired-006":"006 · GPT-2 data" })[id] || id, id)));
  $("experiment").closest("label").hidden = ids.length === 1;
  const selected = params.get("experiment");
  $("experiment").value = ids.includes(selected) ? selected : ids[0];
  return load($("experiment").value);
}).catch(error);
