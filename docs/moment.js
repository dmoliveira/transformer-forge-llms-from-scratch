"use strict";
(() => {
  const projection = document.body.dataset.study === "projection";
  const study = projection ? "projection-001" : "moment-001";
  const site = "studies/" + study + "/",
    old = "studies/" + (projection ? "moment-001" : "dsir-001") + "/";
  const method = projection ? "projected" : "factored";
  const previousArms = projection ? ["prior_dense", "prior_factored"] : ["uniform"];
  const get = (id) => el(id).value,
    put = (id, v) => (el(id).textContent = v);
  const node = (name, text, cls = "") => {
    const tag = document.createElement(name);
    tag.textContent = text;
    tag.className = cls;
    return tag;
  };
  const list = (id, items) => el(id).replaceChildren(...items.map((t) => node("li", t)));
  const inks = ["#83cdfc", "#ffae70", "#bba1ff", "#54debf"],
    grid = "#334f63",
    white = "#deebf8";
  const title = {
    dense: "Dense",
    factored: "Factored",
    projected: "Projected",
    prior_dense: "Prior dense",
    prior_factored: "Prior factored",
    gpt1: "GPT-1",
    gpt2: "GPT-2",
    training: "Training",
    scoring: "Test",
    generation: "Generation",
  };
  const sources = {
    all: "All sources",
    tinystories: "TinyStories",
    wiki: "Wikipedia",
    books: "English-PD",
    edu: "FineWeb-Edu",
    gsm8k: "GSM8K",
    arc_easy: "ARC Easy",
    arc_hard: "ARC Challenge",
    synlogic: "SynLogic",
    finemath: "FineMath",
    pg19: "PG-19",
    openmath: "OpenMath",
    openbooks: "OpenBooks",
  };
  const controls = [
    "measure",
    "family",
    "seed",
    "trainer",
    "engine",
    "arm",
    "source",
    "trace",
    "phase",
    "clock",
  ];
  const fmt = d3.format(".5f"),
    sign = (v, n = 5) => d3.format((v === 0 ? "" : "+") + "." + n + "f")(v);
  const sci = (v) => (v === 0 ? "0" : d3.format(".3e")(v)),
    mb = (x) => x / 2 ** 20;
  const sec = (v) => (v < 60 ? f(v) + " s" : time(v));
  const text = (g, x, y, value, anchor = "start", fill = white) =>
    g
      .append("text")
      .attr("x", x)
      .attr("y", y)
      .attr("text-anchor", anchor)
      .style("fill", fill)
      .text(value);
  const segment = (svg, a, b, c, d, color = grid, size = 1) =>
    svg
      .append("line")
      .attr("x1", a)
      .attr("y1", b)
      .attr("x2", c)
      .attr("y2", d)
      .attr("stroke", color)
      .attr("stroke-width", size);
  const circle = (g, x, y, tone, size = 4) =>
    g.append("circle").attr("cx", x).attr("cy", y).attr("r", size).attr("fill", tone);
  const small = (v) => d3.format(".3~f")(v);
  const arms = ["dense", method];
  let data, prior, cfg, traces;
  function readable(color) {
    const c = d3.rgb(color);
    const lin = (v) => (v <= 10 ? v / 3294.6 : Math.pow((v / 255 + 0.055) / 1.055, 2.4));
    return 0.2126 * lin(c.r) + 0.7152 * lin(c.g) + 0.0722 * lin(c.b) > 0.18 ? "#010713" : "#fff";
  }
  function example() {
    const mode = get("example"),
      mix = Number(get("mix")) / 100;
    const rank = d3.range(4).map((i) => d3.range(4).map((j) => ((i + 1) / 4) * ((j + 1) / 4)));
    const dense = rank.map((r, i) =>
      r.map((x, j) =>
        mode === "outer" ? x : mode === "zero" ? 0 : (i === j ? 1 - mix : 0) + mix * x,
      ),
    );
    const mean = d3.mean(dense.flat());
    const reconstructed = dense.map((row) =>
      d3
        .range(4)
        .map((j) => (mean === 0 ? 0 : (d3.mean(row) * d3.mean(dense, (r) => r[j])) / mean)),
    );
    const error = d3.max(dense.flat().map((x, i) => Math.abs(x - reconstructed.flat()[i])));
    for (const [id, values] of [
      ["exact", dense],
      ["approx", reconstructed],
    ]) {
      el(id).replaceChildren(
        ...values.flat().map((v, i) => {
          const cell = node("i", v === 0 ? "0" : v === 1 ? "1" : f(v).replace(/^0/, ""));
          const color = d3.interpolateRgb("#1a344b", "#65e2bc")(v);
          cell.style.backgroundColor = color;
          cell.style.color = readable(color);
          cell.title =
            "Row " + (1 + Math.floor(i / 4)) + ", column " + (1 + (i % 4)) + " · " + fmt(v);
          return cell;
        }),
      );
    }
    el("mix").disabled = mode !== "diagonal";
    put("mix-value", mode === "diagonal" ? d3.format(".0%")(mix) : "Preset");
    put(
      "toy-note",
      "Largest cell error " +
        d3.format(".3f")(error) +
        ". " +
        (mean === 0
          ? "A zero estimate stays zero."
          : error < 1e-10
            ? "The original table is recovered exactly."
            : "Row and column means match, but individual cells move."),
    );
  }
  if (!projection) {
    el("mix").oninput = example;
    el("example").onchange = example;
    example();
  }
  function key(arm, trainer = get("trainer")) {
    return [get("family"), get("seed"), arm, trainer].join("-");
  }
  function id(arm, trainer = get("trainer"), engine = get("engine")) {
    return key(arm, trainer) + "-" + engine;
  }
  const train = (a, t) => data.training[key(a, t)];
  const phaseRun = (field, a, t, e) =>
    (previousArms.includes(a) ? prior : data)[field][id(a.replace(/^prior_/, ""), t, e)];
  const test = (a, t, e) => phaseRun("scoring", a, t, e);
  const gen = (a, t, e) => phaseRun("generation", a, t, e);
  const act = (a) => traces.get(key(a)).filter((row) => row.train_loss !== undefined);
  function overview() {
    const sum = data.total_worker_s,
      ref = data.summary.gpt1.mean,
      saving = ref.dense.state_bytes - ref[method].state_bytes;
    const totals = el("totals");
    for (const [k, value, note] of [
      ["Stored per optimizer", f(mb(saving)) + " MiB less", count(saving) + " bytes saved"],
      [
        "Training updates",
        count(data.total_updates),
        count(Object.keys(data.training).length) + " runs × 48 updates",
      ],
      ["Total worker time", sec(sum), "Includes scoring and generation"],
      [
        "Peak process RSS",
        f(d3.max(Object.values(data.totals), (r) => r.peak_rss_mib)) + " MiB",
        "Largest sampled process",
      ],
    ]) {
      const d = node("div", "");
      d.append(node("small", k), node("strong", value), node("small", note));
      totals.append(d);
    }
    put(
      "headline",
      "Adam’s stored state fell by " + pct((100 * saving) / ref.dense.state_bytes) + " on GPT-1",
    );
    const bullet = (family) => {
      const s = data.summary[family],
        m = s.mean,
        delta = s.delta;
      const better = Object.values(delta.validation_by_seed).filter((v) => v < 0).length;
      return (
        title[family] +
        " validation loss went from " +
        fmt(m.dense.validation) +
        " to " +
        fmt(m[method].validation) +
        ". " +
        title[method] +
        " Adam lowered loss on " +
        better +
        " of 3 draws. Mean test loss changed by " +
        sign(delta.loss) +
        " nats per token."
      );
    };
    list("highlights", [
      projection
        ? "Both table moments have 323,824 values. A 512-value basis stays in memory between updates. Both trainers recorded the same byte saving on every measured step."
        : "The table’s second moment shrank from 2,590,592 to 40,542 FP32 values. Both trainers recorded the same byte saving on every measured step.",
      ...cfg.families.map(bullet),
      "Average sampled peak training RSS changed by " +
        sign(data.summary.gpt1.delta.peak_rss_mib, 2) +
        " MiB on GPT-1 and " +
        sign(data.summary.gpt2.delta.peak_rss_mib, 2) +
        " MiB on GPT-2. Process memory also includes tensors used only briefly.",
    ]);
    const selection = data.selection.selected;
    table(
      "winners",
      ["Family", ...cfg.selection_seeds.map((s) => "Seed " + s), "Chosen"],
      cfg.families.map((fam) => [
        title[fam],
        ...cfg.selection_seeds.map((s) => fmt(selection[fam].candidate_loss[s])),
        selection[fam].seed,
      ]),
    );
    put(
      "architecture",
      "Each network has two Transformer blocks, four heads, width 64 and a 32-token context. GPT-1 has " +
        count(data.metadata.models.gpt1.parameters) +
        " parameters and learned positions. GPT-2 has " +
        count(data.metadata.models.gpt2.parameters) +
        " parameters and uses rotary positions. Both train in FP32 on one CPU thread with no dropout.",
    );
    put(
      "local-command",
      "source .venv-gpt/bin/activate\nsource rust/env.sh\npython -m gpt.playground " +
        cfg.families
          .flatMap((fam) =>
            engines.map(
              (t) => projection
                ? "runs/" + study + "/" + [fam, selection[fam].seed, method, t].join("-")
                : "hf:" + (fam === "gpt2" ? "gpt2-rotary-" : "") + "adam-factored-" + t,
            ),
          )
          .join(" \\\n  "),
    );
    put("settings", JSON.stringify(data.metadata, null, 2));
    const descriptions = {
      "report.json": "Complete report",
      "training.jsonl": "Training traces",
      "training.csv": "Optimizer bytes",
      "source-training.csv": "By source · training",
      "runs.csv": "Test and generation",
      "datasets.csv": "By source · test",
      "contrasts.csv": "Matched changes",
      "observations.jsonl": "All batch times",
      "outcomes.jsonl": "Generation hashes",
      "scores.jsonl.gz": "Target losses · gzip",
      "logits.json": "Logit checks",
      "efficiency.json": "Extra work",
    };
    if (projection)
      Object.assign(descriptions, {
        "validation-change.csv": "Previous validation",
        "time-budget.csv": "Time cutoffs",
        "refresh.csv": "Captured energy",
        "phase-timing.csv": "Refresh cost",
      });
    for (const [file, label] of Object.entries(descriptions)) {
      const a = node("a", label + " ↓");
      a.href = site + file;
      a.download = file;
      el("artifacts").append(a);
    }
    const verdict = Object.values(data.comparisons).filter((p) => p.kind === "runtime");
    const checked = d3.sum(verdict, (v) => v.generated_changed_rows);
    list("clock-notes", [
      "The 120 workers took " +
        sec(sum) +
        " of summed wall time and " +
        sec(data.total_cpu_s) +
        " of process CPU time. Each training worker includes four validation passes and first and final checkpoint writes. Earlier studies are excluded from these totals.",
      "For 24 matched runtime comparisons, " +
        count(checked) +
        " of " +
        count(verdict.length * 576) +
        " greedy outputs differed. Each prompt has 8 input tokens and produces 16 new tokens with the key/value cache.",
      "The one-step checks took " +
        sec(data.preflight.wall_s) +
        " and the separate logit comparison took " +
        sec(data.logits.wall_s) +
        ". These diagnostics and input preparation sit outside the worker totals.",
      "The shared host was busy. These timings cannot establish a speed ranking. Reported process memory is sampled at 10 ms intervals and can miss brief peaks.",
    ]);
  }
  function paired() {
    const field = get("measure"),
      memory = field === "peak_rss_mib";
    const format = memory ? f : fmt;
    const rows = cfg.families.flatMap((fam) =>
      Object.entries(data.summary[fam].seeds).map(([seed, r]) => ({
        name: title[fam] + " · " + seed,
        a: r.dense[field],
        b: r[method][field],
      })),
    );
    const { width: w, svg: s } = plot(
      "paired",
      rows.length * 62 + 24,
      "Dense and " + method + " outcomes for each of the six data draws",
    );
    const x = d3
      .scaleLinear()
      .domain([0, 1])
      .range([9, w - 9]);
    for (const [i, r] of rows.entries()) {
      const y = 16 + i * 62,
        all = rows
          .filter((v) => memory || v.name.slice(0, 5) === r.name.slice(0, 5))
          .flatMap((v) => [v.a, v.b]);
      x.domain(d3.extent(all)).nice(5);
      text(s, 2, y, r.name).style("font-weight", 650);
      text(s, w - 2, y, format(r.a) + " → " + format(r.b), "end");
      segment(s, 9, y + 20, w - 9, y + 20, grid);
      segment(s, x(r.a), y + 16, x(r.b), y + 24, "#839eb1", 2);
      for (const [j, n] of [r.a, r.b].entries()) {
        circle(s, x(n), y + 16 + j * 8, inks[j], 4.5)
          .append("title")
          .text(r.name + " · " + title[arms[j]] + " " + format(n));
      }
    }
    put(
      "paired-note",
      memory
        ? "Shared horizontal scale in MiB. Each point averages the two trainers’ sampled peak RSS. Lower values are farther left."
        : "Lower loss is farther left. Each family uses its own horizontal range so the three within-family differences remain visible. Numbers show dense → " +
            method +
            ", in nats per token.",
    );
  }
  function memory() {
    const duo = arms.map((a) => train(a));
    const { width: w, svg: s } = plot("memory-bars", 133, "Live FP32 optimizer buffers in bytes");
    const x = d3.scaleLinear([0, duo[0].state_bytes], [0, w - 4]);
    duo.forEach((item, i) => {
      const top = 17 + 66 * i;
      text(s, 2, top, title[arms[i]]);
      text(s, w - 2, top, f(mb(item.state_bytes)) + " MiB", "end");
      let left = 2;
      for (const [j, k] of [
        "first_bytes",
        "table_second_bytes",
        "other_second_bytes",
        ...(projection ? ["basis_bytes"] : []),
      ].entries()) {
        const n = item[k] || 0;
        s.append("rect")
          .attr("x", left)
          .attr("y", top + 10)
          .attr("width", x(n))
          .attr("height", 22)
          .attr("fill", inks[j])
          .append("title")
          .text(count(n) + " bytes");
        left += x(n);
      }
    });
    const savings = duo[0].state_bytes - duo[1].state_bytes;
    put(
      "state-note",
      count(duo[0].active_parameters) +
        " parameters with gradients. Saved " +
        count(savings) +
        " bytes (" +
        pct((100 * savings) / duo[0].state_bytes) +
        ") on all 48 updates. " +
        (get("family") === "gpt2"
          ? "The rotary model keeps a positional embedding in the file but never uses it. Its 2,048 values receive no optimizer state."
          : "GPT-1 uses learned position embeddings. Their two moment buffers stay dense."),
    );
    table(
      "state-table",
      ["Bytes", "Dense", title[method]],
      [
        ["First moment", "first_bytes"],
        ["Token second moment", "table_second_bytes"],
        ["Other second moments", "other_second_bytes"],
        ...(projection ? [["Saved basis", "basis_bytes"]] : []),
        ["Total stored", "state_bytes"],
        ...(projection
          ? [
              ["Clipped gradient", "table_gradient_bytes"],
              ["Thin SVD outputs", "svd_output_bytes"],
            ]
          : []),
        ["Temporary square", "table_square_bytes"],
        ["Reconstruction tile", "reconstruction_tile_bytes"],
      ].map(([tag, k]) => [
        tag,
        ...duo.map((t) => count(t[k] ?? (k === "table_gradient_bytes" ? t.table_square_bytes : 0))),
      ]),
    );
    const records = [duo, arms.map((a) => test(a)), arms.map((a) => gen(a))];
    const { width: b, svg: g } = plot(
      "rss-bars",
      246,
      "Peak resident memory by phase and optimizer",
    );
    const scale = d3.scaleLinear([0, d3.max(records.flat(), (r) => r.peak_rss_mib)], [0, b - 89]);
    for (const [i, rows] of records.entries()) {
      const y = 16 + 82 * i;
      text(g, 0, y, ["Training", "Test", "Generation"][i]).style("font-weight", 650);
      rows.forEach((r, j) => {
        const val = r.peak_rss_mib,
          high = y + 8 + j * 23;
        g.append("rect")
          .attr("x", 1)
          .attr("y", high)
          .attr("width", scale(val))
          .attr("height", 15)
          .attr("rx", 2)
          .attr("fill", inks[j]);
        text(g, b - 2, high + 12, f(val) + " MiB", "end", inks[j]);
      });
    }
    put(
      "rss-note",
      "Dense appears first in blue and " +
        method +
        " second in orange. The training peak changed by " +
        sign(duo[1].peak_rss_mib - duo[0].peak_rss_mib, 2) +
        " MiB in this pair. Test and generation load weights alone. Those processes do not allocate training moments.",
    );
  }
  function line(id, series, unit, includeZero, xMax) {
    const { width: w, svg: s } = plot(id, 245, unit + " by training update");
    const narrow = w < 470;
    const left = narrow ? 49 : 60;
    const x = d3.scaleLinear([0, xMax], [left, w - 15]);
    let [lo, hi] = d3.extent(series.flat(), (d) => d.y);
    const span = hi - lo || Math.abs(hi) * 0.01 || 1;
    const y = d3
      .scaleLinear([includeZero ? 0 : Math.max(0, lo - span * 0.08), hi + 0.08 * span], [208, 27])
      .nice(4);
    text(s, 0, 12, unit);
    for (const value of y.ticks(4)) {
      segment(s, left, y(value), w - 13, y(value));
      text(s, left - 6, y(value) + 4, d3.format(".4~g")(value), "end");
    }
    for (const k of [0, 8, 16, 24, 32, 40, 48].filter((_, i) => !narrow || i % 2 === 0))
      text(s, x(k), 228, k, "middle");
    const draw = d3
      .line()
      .x((d) => x(d.x))
      .y((d) => y(d.y));
    for (const [j, rows] of series.entries()) {
      s.append("path")
        .attr("d", draw(rows))
        .attr("stroke", inks[j])
        .attr("stroke-width", 2)
        .attr("fill", "none")
        .attr("stroke-dasharray", j ? "4 3" : "none");
      for (const d of rows)
        circle(s, x(d.x), y(d.y), inks[j], rows.length > 12 ? 2.6 : 4.5)
          .append("title")
          .text(title[arms[j]] + " · update " + d.x + " · " + fmt(d.y));
    }
  }
  function studyLoss(arm, source) {
    const r = train(arm),
      q = test(arm),
      g = gen(arm),
      all = source === "all";
    const v = all ? r.validation.map((d) => d.val_loss) : r.sources[source].validation;
    const z = all ? q.aggregate : q.sources[source],
      p = all ? g : g.sources[source];
    return [
      all ? r.mean_loss : r.sources[source].train_loss,
      v.at(-1),
      z.loss,
      z.top1,
      z.top5,
      z.perplexity,
      p.exact_sequences,
    ];
  }
  function changeChart(series) {
    const values = series[0].map((p, i) => {
      const q = series[1][i];
      if (!q || p.x !== q.x) throw Error("Mismatched step");
      return { x: p.x, base: p.y, updated: q.y, delta: q.y - p.y };
    });
    const name = title[arms[1]];
    const { width: w, svg: s } = plot(
      "change-chart",
      138,
      name + " minus dense Adam at each measured point",
    );
    const left = 68;
    const x = d3.scaleLinear([0, 48], [left + 10, w - 16]);
    const extent = d3.max(values, (p) => Math.abs(p.delta)) || 1e-6;
    const y = d3.scaleLinear([-extent, extent], [111, 14]);
    for (const tick of [-extent, 0, extent]) {
      segment(s, left, y(tick), w - 5, y(tick), tick === 0 ? "#9eb6ce" : grid);
      text(s, left - 6, y(tick) + 4, tick === 0 ? "0" : sign(tick, 5), "end");
    }
    for (const step of [0, 16, 32, 48]) text(s, x(step), 132, step, "middle");
    const band = Math.max(1.5, Math.min(17, (w - left - 32) / (values.length <= 4 ? 8 : 62)));
    const control = el("step-delta");
    control.max = values.length - 1;
    control.value = values.length - 1;
    const cursor = segment(s, x(0), 6, x(0), 115, "#dbf4ff", 1).attr("stroke-dasharray", "2,4");
    function point(i) {
      const p = values[i],
        label =
          "Step " +
          p.x +
          " · Dense " +
          fmt(p.base) +
          " → " +
          name +
          " " +
          fmt(p.updated) +
          " · Δ " +
          sign(p.delta, 6);
      cursor.attr("x1", x(p.x)).attr("x2", x(p.x));
      control.value = i;
      control.setAttribute("aria-valuetext", label);
      put("change-caption", label + " nats per target.");
    }
    for (const [i, p] of values.entries()) {
      const start = Math.min(y(0), y(p.delta));
      s.append("rect")
        .attr("x", x(p.x) - band / 2)
        .attr("y", start)
        .attr("width", band)
        .attr("height", Math.max(1, Math.abs(y(p.delta) - y(0))))
        .attr("rx", Math.min(band / 2, 2))
        .attr("fill", p.delta === 0 ? "#dbf4ff" : p.delta < 0 ? "#55dfc3" : "#ffa581")
        .attr("data-update", p.x)
        .append("title")
        .text("Step " + p.x + " · " + sign(p.delta, 6));
    }
    control.oninput = () => point(Number(control.value));
    point(values.length - 1);
    s.append("rect")
      .attr("x", left)
      .attr("y", 0)
      .attr("width", w - left)
      .attr("height", 118)
      .attr("fill", "transparent")
      .style("cursor", "crosshair")
      .on("pointermove click", (e) => {
        const k = x.invert(d3.pointer(e, s.node())[0]);
        point(d3.leastIndex(values, (p) => Math.abs(p.x - k)));
      });
  }
  function curves() {
    const source = get("source"),
      valid = get("trace") === "valid";
    const plan = data.metadata.plans[get("seed")];
    const index = cfg.sources.indexOf(source);
    const series = arms.map((a) => {
      if (valid) {
        const r = train(a);
        return r.validation.map((v, i) => ({
          x: v.step,
          y: index === -1 ? v.val_loss : r.sources[source].validation[i],
        }));
      }
      return act(a)
        .map((r) => {
          const windows = r.window_losses.filter(
            (_, i) => index === -1 || index === plan.source_order[(r.step - 1) * cfg.batch + i],
          );
          return { x: r.step, y: d3.mean(windows) };
        })
        .filter((v) => v.y !== undefined);
    });
    changeChart(series);
    line("curve", series, (valid ? "Validation" : "Training") + " · nats per token", false, 48);
    put(
      "curve-note",
      sources[source] +
        ". " +
        (valid
          ? "Each point covers " +
            (index === -1 ? 192 : 16) +
            " fixed windows. We evaluate at step zero and after 16, 32 and 48 updates."
          : "Showing " +
            series[0].length +
            " updates containing the selected data. Each point averages only the relevant windows in that update. The table averages all selected windows.") +
        " The dashed line is the " +
        method +
        " run.",
    );
    table(
      "loss-table",
      ["Rule", "Train", "Validation", "Test", "Top 1", "Top 5", "Perplexity", "Exact outputs"],
      arms.map((a) => {
        const [tr, val, te, top, five, ppl, ex] = studyLoss(a, source);
        return [
          title[a],
          fmt(tr),
          fmt(val),
          fmt(te),
          pct(top),
          pct(five),
          f(ppl),
          ex + " / " + (index === -1 ? 576 : 48),
        ];
      }),
    );
    const rows = ["all", ...cfg.sources].map((k) => {
      const [d, h] = arms.map((a) => studyLoss(a, k));
      return { k, v: h.slice(0, 3).map((n, i) => n - d[i]) };
    });
    const limit = d3.max(rows.flatMap((r) => r.v.map(Math.abs))) || 1;
    const scale = d3.scaleLinear([-limit, 0, limit], ["#59dcc9", "#1b344f", "#ff9d72"]);
    const grid = el("sources");
    grid.replaceChildren(...["Dataset", "Train", "Validation", "Test"].map((t) => node("b", t)));
    for (const r of rows) {
      const b = node("button", sources[r.k]);
      b.type = "button";
      b.setAttribute("aria-pressed", String(r.k === source));
      b.onclick = () => {
        el("source").value = r.k;
        el("source").dispatchEvent(new Event("change"));
        el("source").focus();
      };
      grid.append(b);
      for (const v of r.v) {
        const cell = node("span", sign(v, 4)),
          bg = scale(v);
        cell.style.backgroundColor = bg;
        cell.style.color = readable(bg);
        cell.title = sign(v, 7) + " nats/token";
        grid.append(cell);
      }
    }
    const testValues = rows.slice(1);
    put(
      "source-note",
      testValues.filter((r) => r.v[2] < 0).length +
        " of 12 sources had lower test loss in this pair. Each contributed 32 training, 16 validation and 48 test windows of 32 targets each. The scale spans ±" +
        fmt(limit) +
        " nats and is shared across columns.",
    );
  }
  function compare() {
    const arm = get("arm"),
      lang = get("trainer"),
      engine = get("engine");
    const group = [get("family"), get("seed"), arm].join("-");
    const pair = data.training_pairs[group];
    table(
      "parity",
      ["Train → score", "Mean train", "Final validation", "Test", "Top 1", "Exact outputs"],
      engines.flatMap((t) =>
        engines.map((e) => {
          const r = train(arm, t),
            v = test(arm, t, e),
            g = gen(arm, t, e);
          return [
            nameOf(t) + " → " + nameOf(e),
            fmt(r.mean_loss),
            fmt(r.validation.at(-1).val_loss),
            fmt(v.aggregate.loss),
            pct(v.aggregate.top1),
            g.exact_sequences + " / " + g.calls,
          ];
        }),
      ),
    );
    const runtime = key(arm) + "-runtimes",
      trainer = id(arm, "python", engine) + "-trainers";
    const a = data.comparisons[runtime],
      b = data.comparisons[trainer];
    put(
      "parity-note",
      "Holding the " +
        nameOf(lang) +
        " checkpoint fixed, changing inference engines changed " +
        count(a.top1_changed) +
        " top choices and " +
        count(a.generated_changed_rows) +
        " greedy continuations. Holding " +
        nameOf(engine) +
        " inference fixed and changing trainers changed " +
        count(b.top1_changed) +
        " choices and " +
        count(b.generated_changed_rows) +
        " continuations.",
    );
    const row = (name, r) => [name, count(r.values_changed), count(r.parameters), sci(r.max_abs)];
    const scores = (name, k) => {
      const r = data.logits.pairs[k];
      return [name, count(r.nonidentical), count(r.count), sci(r.max_abs)];
    };
    table(
      "numeric",
      ["Measurement", "Changed", "Values checked", "Largest gap"],
      [
        row("Weights after step 1", pair.first),
        row("Weights after step 48", pair.final),
        scores("Logits · change trainer", trainer),
        scores("Logits · change engine", runtime),
      ],
    );
    put(
      "numeric-note",
      "The two trainers’ largest loss gap on any step was " +
        sci(pair.max_update_loss_abs) +
        ". We checked every logit on the first 32-position validation window. The separate first-step control also compared the tiled dense update with the original aligned Adam.",
    );
    const runs = [...previousArms, ...arms];
    table(
      "history",
      ["Run", "Updates", "Test", "Top 1", "Top 5", "Original four", "Worst source", "Loss"],
      runs.map((k) => {
        const row = test(k),
          r = row.aggregate;
        return [
          title[k] || "Previous uniform",
          k === "uniform" ? 192 : 48,
          fmt(r.loss),
          pct(r.top1),
          pct(r.top5),
          fmt(row.original_four_loss),
          sources[row.worst_source],
          fmt(row.worst_loss),
        ];
      }),
    );
    const rows = [
      ["dense", method],
      ...previousArms.flatMap((key) => arms.map((a) => [key, a])),
    ].map(([first, second]) => {
      const r = data.comparisons[id(first) + "-to-" + id(second)];
      return [
        (title[first] || "Previous") + " → " + title[second],
        sign(r.loss_delta),
        count(r.gained),
        count(r.lost),
        count(r.top1_changed),
        count(r.generated_changed_rows),
      ];
    });
    table(
      "decisions",
      ["Comparison", "Δ loss", "Gained", "Lost", "Top 1 changed", "Outputs changed"],
      rows,
    );
    put(
      "history-note",
      "Gains and losses count individual next-token decisions across 18,432 targets. A changed answer can be wrong under both settings. Output changes count whole continuations out of 576. The separate efficiency check uses one final prediction per window. Each run took one scoring pass per window.",
    );
  }
  function phases() {
    const size = el("phase-pie").clientWidth;
    const { svg: s } = plot("phase-pie", size, "Share of worker wall time by activity");
    const phases = ["training", "scoring", "generation"];
    const slices = d3
      .pie()
      .sort(null)
      .value((k) => data.totals[k].wall_s)(phases);
    const g = s.append("g").attr("transform", "translate(" + size / 2 + "," + size / 2 + ")");
    const ring = d3
      .arc()
      .outerRadius(size * 0.45)
      .innerRadius(size * 0.33)
      .padAngle(0.012);
    const legend = el("phase-key");
    legend.replaceChildren();
    slices.forEach((d, i) => {
      const k = d.data,
        r = data.totals[k],
        val = sec(r.wall_s) + " · " + d3.format(".1%")(r.wall_s / data.total_worker_s);
      g.append("path")
        .attr("d", ring(d))
        .attr("fill", inks[i])
        .append("title")
        .text(title[k] + " " + val);
      const section = node("div", ""),
        name = node("span", ""),
        mark = node("i", "");
      mark.style.backgroundColor = inks[i];
      name.append(mark, title[k] + " · " + r.workers);
      section.append(name, node("strong", val));
      legend.append(section);
    });
    text(g, 0, -4, sec(data.total_worker_s), "middle")
      .style("font-size", "16px")
      .style("font-weight", 650);
    text(g, 0, 16, "Summed wall time", "middle");
  }
  function clocks() {
    const clock = get("clock"),
      phase = get("phase");
    const rows = arms.map((a) => act(a).map((r) => ({ x: r.step, y: r[clock] })));
    line("optimizer-series", rows, "Milliseconds · updates 1–48", true, 48);
    put(
      "optimizer-note",
      "Step 1 includes allocating the moments. From step 2, median " +
        (clock === "optimizer_cpu_ms" ? "CPU" : "wall") +
        " time was " +
        rows
          .map((r, i) => small(d3.median(r.slice(1), (d) => d.y)) + " ms for " + arms[i])
          .join(" and ") +
        ". The clock covers clipping through the final weight update.",
    );
    const stage = ["training", "optimizer"].includes(phase),
      first = phase === "first";
    const timeline = [];
    for (const a of arms)
      for (const lang of engines) {
        const r = stage
          ? train(a, lang)
          : phase === "scoring"
            ? test(a, get("trainer"), lang)
            : gen(a, get("trainer"), lang);
        const latency =
          phase === "optimizer" ? r.optimizer_latency : first ? r.first_token : r.latency;
        const rate =
          phase === "optimizer" || first
            ? "—"
            : d3.format(",.1f")(stage ? r.targets_per_s : r.tokens_per_s);
        timeline.push({ a, lang, r, latency, rate });
      }
    const { width: w, svg: s } = plot(
      "percentiles",
      241,
      "Median, 95th and 99th percentile latency by rule and implementation",
    );
    const x = d3.scaleLinear([0, d3.max(timeline, (d) => d.latency.p99)], [10, w - 10]);
    for (const [i, { a, lang, latency: r }] of timeline.entries()) {
      const y = 17 + 53 * i,
        shade = inks[arms.indexOf(a)];
      text(s, 0, y, title[a] + " · " + nameOf(lang), "start", shade).style("font-weight", 640);
      text(s, w - 1, y, "p99 " + small(r.p99) + " ms", "end");
      segment(s, 10, y + 18, w - 10, y + 18);
      segment(s, x(r.p50), y + 18, x(r.p99), y + 18, shade, 3);
      circle(s, x(r.p50), y + 18, shade, 5)
        .append("title")
        .text("p50 " + small(r.p50) + " ms");
      s.append("rect")
        .attr("x", -4)
        .attr("y", -4)
        .attr("width", 8)
        .attr("height", 8)
        .attr("transform", "translate(" + x(r.p95) + "," + (y + 18) + ") rotate(45)")
        .attr("fill", white)
        .append("title")
        .text("p95 " + small(r.p95) + " ms");
      segment(s, x(r.p99), y + 11, x(r.p99), y + 25, shade, 2)
        .append("title")
        .text("p99 " + small(r.p99) + " ms");
    }
    text(s, 1, 233, "0 ms");
    text(s, w - 2, 233, small(x.domain()[1]) + " ms", "end");
    table(
      "clock-table",
      [
        "Rule",
        stage ? "Trainer" : "Engine",
        "Samples",
        "p50 ms",
        "p95 ms",
        "p99 ms",
        "Timed s",
        "Tokens/s",
        "Worker wall s",
        "CPU s",
        "RSS MiB",
      ],
      timeline.map(({ a, lang, r, latency: t, rate }) => [
        title[a],
        nameOf(lang),
        t.n,
        ...[t.p50, t.p95, t.p99].map(small),
        small(t.total_ms / 1000),
        rate,
        f(r.wall_s),
        f(r.cpu_s),
        f(r.peak_rss_mib),
      ]),
    );
    const note = {
      training:
        "Each update processes 256 targets. The 48 timed updates include the first allocation and optimizer work. Evaluation and file writing are outside these update times.",
      optimizer:
        "This is a subset of training time. The 48 measurements include state allocation on the first update. RSS and full clocks describe the whole training worker.",
      scoring:
        "One warm-up batch precedes 72 timed batches of eight. Throughput counts all 32 target positions in each window.",
      generation:
        "Three warm-up batches precede 72 timed batches of eight. Throughput counts the generated tokens only, including time to process the prompt.",
      first:
        "Time to first token is for a batch of eight. It is part of generation. The CPU, wall and memory columns cover the full worker.",
    };
    put(
      "time-note",
      "Circle · median. Diamond · p95. End mark · p99. Nearest rank on 48 or 72 batches places p99 at the observed maximum. " +
        note[phase],
    );
  }
  function update() {
    const label =
      title[get("family")] +
      " Mini · seed " +
      get("seed") +
      " · " +
      nameOf(get("trainer")) +
      " training → " +
      nameOf(get("engine")) +
      " inference";
    document.querySelectorAll(".selection").forEach((v) => (v.textContent = label));
    paired();
    memory();
    curves();
    compare();
    clocks();
    if (projection)
      window.renderProjection({ data, prior, get, key, train, act, line, fmt, sign, put, sci });
  }
  function render([report, previous, log]) {
    data = report;
    prior = previous;
    cfg = data.metadata.settings;
    const records = log
      .trim()
      .split("\n")
      .map((row) => JSON.parse(row));
    traces = d3.group(records, (r) => r.run);
    if (
      traces.size !== 24 ||
      records.length !== 1248 ||
      prior.metadata.prompts_sha256 !== data.metadata.prompts_sha256
    )
      throw Error("Incomplete or mismatched logs");
    if (
      cfg.study !== study ||
      cfg.arms.join("/") !== arms.join("/") ||
      prior.metadata.settings.study !== cfg.source_study
    )
      throw Error("Wrong optimizer study pairing");
    if (projection) controls.push("projection-clock", "cutoff");
    for (const k of ["all", ...cfg.sources]) el("source").add(new Option(sources[k], k));
    const query = new URL(location.href);
    for (const k of controls) {
      const select = el(k),
        value = query.searchParams.get(k);
      if ([...select.options].some((v) => v.value === value)) select.value = value;
      select.addEventListener("change", () => {
        const url = new URL(location.href);
        for (const id of controls) url.searchParams.set(id, get(id));
        history.replaceState(null, "", url);
        update();
      });
    }
    el("ready").hidden = false;
    el("progress").hidden = true;
    overview();
    window.showSensitivity(data, sources);
    phases();
    update();
    let width = el("ready").clientWidth;
    new ResizeObserver(() => {
      const now = el("ready").clientWidth;
      if (now !== width) {
        width = now;
        phases();
        update();
      }
    }).observe(el("ready"));
    if (location.hash) requestAnimationFrame(() => el(location.hash.slice(1))?.scrollIntoView());
  }
  Promise.all([
    d3.json(site + "report.json"),
    d3.json(old + "report.json"),
    d3.text(site + "training.jsonl"),
  ])
    .then(render)
    .catch((error) => {
      el("ready").hidden = true;
      el("progress").hidden = false;
      put(
        "progress",
        "The measured records could not be loaded. Refresh the page or open the study directory.",
      );
      const a = node("a", " Browse records →");
      a.href =
        "https://github.com/dmoliveira/transformer-forge-llms-from-scratch/tree/main/docs/studies/" +
        study;
      el("progress").append(a);
      console.error(error);
    });
})();
