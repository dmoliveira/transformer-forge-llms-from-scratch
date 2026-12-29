"use strict";
(() => {
  const labels = { parent: "Parent", python: "Python", rust: "Rust" };
  const schemes = ["raw", "scaled"];
  const policy = { raw: "Raw", scaled: "Scaled" };
  const color = { raw: "#83cdfc", scaled: "#ffae70", gain: "#62d7bc", cost: "#ffa581" };
  const names = { nll: "log loss", brier: "Brier score" };
  const pc = d3.format(".1%"),
    num = d3.format(".4f"),
    signed = d3.format("+.4f");
  const clock = (n) => (n < 60 ? f(n) + " s" : time(n));
  const read = (id) => el(id).value,
    put = (id, value) => {
      el(id).textContent = value;
    };
  const create = (tag, content, cls = "") => {
    const item = document.createElement(tag);
    item.textContent = content;
    item.className = cls;
    return item;
  };
  const desc = (p) => (p < 0 ? "fell by " + num(-p) : p > 0 ? "rose by " + num(p) : "stayed the same");
  const text = (svg, x, y, value, anchor = "start", fill = "#c9dceb") =>
    svg
      .append("text")
      .attr("x", x)
      .attr("y", y)
      .attr("text-anchor", anchor)
      .attr("fill", fill)
      .text(value);
  function demo() {
    const t = Number(read("temperature"));
    const yes = 1 / (1 + Math.exp(-Math.log(9) / t));
    put("value", f(t));
    put("probability", pc(yes));
    el("probability-bar").style.width = 100 * yes + "%";
  }
  el("temperature").addEventListener("input", demo);
  el("reset").onclick = () => {
    el("temperature").value = 1;
    demo();
  };
  demo();
  let data, cfg;
  const base = () => [read("width"), read("trainer")].join("-");
  const current = () => data.runs[base() + "-" + read("engine")];
  const interval = (r) => signed(r[0]) + " to " + signed(r[1]);
  const widths = [32, 128, 256];
  const groups = () =>
    widths.flatMap((w) =>
      cfg.models.map((t) => ({ w, t, r: data.runs[[w, t, read("engine")].join("-")] })),
    );

  function overview(checks) {
    const a = data.primary;
    const summaries = [
      ["Full-context NLL", num(a.scaled.nll), num(a.raw.nll) + " before scaling"],
      ["Top-1 accuracy", pc(a.scaled.accuracy), "on 512 fresh questions"],
      ["Model updates", "0", "9 frozen checkpoints"],
      ["Total worker time", clock(data.worker_wall_s), "Inference, fit and replay"],
    ];
    el("totals").replaceChildren(
      ...summaries.map(([label, n, details]) => {
        const node = create("div", "");
        node.append(create("small", label), create("strong", n), create("small", details));
        return node;
      }),
    );
    const runs = Object.values(data.runs);
    const changed = d3.sum(runs, (r) => r.test.answers.questions.lost + r.test.answers.questions.gained);
    const evidence = [
      "Every setting answered no to all 512 questions. That got the 256 negative claims right and all 256 positive claims wrong. None of the 256 theories had both claims correct.",
      "The fitted scale reduced the full-context model’s confidence from " +
        pc(a.raw.confidence) +
        " to " +
        pc(a.scaled.confidence) +
        ". A constant 50/50 forecast would score 0.69315 nats, very close to the fitted result of " +
        d3.format(".5f")(a.scaled.nll) +
        ".",
      "With all 256 positions available, test log loss " +
        desc(a.delta.nll) +
        " nats per question after scaling. The paired 95% interval was " +
        interval(a.conditional_ci.nll) +
        ".",
      "Binary Brier score moved from " +
        num(a.raw.brier) +
        " to " +
        num(a.scaled.brier) +
        ". The average gap across confidence bins moved from " +
        pc(a.raw.ece) +
        " to " +
        pc(a.scaled.ece) +
        ".",
      "Scaling changed " +
        count(changed) +
        " answers in " +
        count(d3.sum(runs, (r) => r.test.raw.n)) +
        " comparisons across the 18 settings. The same 512 questions appear in each setting.",
      "Only 6 questions fit in 32 positions, compared with 354 at 128. The 256-position comparison uses all the facts and averages both trainers and both engines within one adaptation seed.",
    ];
    el("highlights").replaceChildren(...evidence.map((s) => create("li", s)));
    const differences = Object.entries(data.comparisons)
      .filter(([k]) => k.endsWith("-runtime"))
      .map(([, r]) => r);
    const metricErrors = runs.flatMap((r) => Object.values(r.max_transform_abs));
    const flagged = Object.values(checks.results).filter((r) => !r.passed);
    const extra = flagged.filter((r) => r.flags.some((flag) => flag.code === "turn_count_regression"));
    put(
      "parity",
      "Using the same weights, changing inference engines altered " +
        count(d3.sum(differences, (r) => r.questions.lost + r.questions.gained)) +
        " of " +
        count(d3.sum(differences, (r) => r.questions.n)) +
        " answers. Replaying the same scores, the largest Python–Rust probability difference was " +
        d3.format(".2e")(d3.max(metricErrors, (r) => r.yes_probability)) +
        ".",
    );
    const fits = Object.entries(data.temperatures);
    table(
      "fitting-table",
      ["Context · trainer", "Fitted T", "Python 1/T", "Rust 1/T", "Bisections", "Python ms", "Rust ms"],
      fits.map(([name, r]) => {
        const [w, t] = name.split("-"),
          { python: p, rust: q } = r.fits;
        return [
          w + " · " + labels[t],
          num(r.temperature),
          d3.format(".8f")(p.inverse),
          d3.format(".8f")(q.inverse),
          p.steps,
          num(p.fit_ms),
          num(q.fit_ms),
        ];
      }),
    );
    put(
      "fit-note",
      "The largest difference in inverse temperature was " +
        d3.format(".2e")(
          d3.max(fits, ([, x]) => Math.abs(x.fits.python.inverse - x.fits.rust.inverse)),
        ) +
        ". All three parent temperatures reached the upper bound of 100. The optimum may lie beyond that limit. A boundary fit uses zero bisections.",
    );
    const splits = data.metadata.inputs.splits;
    table(
      "input-table",
      [
        "Split",
        "Eligible theories",
        "Already used",
        "Suffix collisions",
        "Selected theories",
        "Questions",
        "Fit 32",
        "Fit 128",
        "Fit 256",
      ],
      ["calibration", "test"].map((k) => {
        const r = splits[k];
        return [
          k === "test" ? "Test" : "Calibration",
          r.eligible,
          r.previous_or_reserved,
          r.suffix_collisions,
          r.selected,
          r.rows,
          ...widths.map((w) => r.complete_by_width[w]),
        ];
      }),
    );
    put(
      "configuration",
      JSON.stringify(
        {
          settings: cfg,
          original_training: data.metadata.previous_training,
          models: data.metadata.models,
          environment: data.metadata.environment,
          temperatures: data.temperatures,
          execution: data.execution,
          source_revision: data.metadata.git_revision,
        },
        null,
        2,
      ),
    );
    const phases = {
      calibration: "Calibration inference",
      fit: "Fit scalars",
      test: "Test inference",
      apply: "Transform scores",
    };
    const colors = ["#b49cf4", "#ffae70", "#83cdfc", "#62d7bc"];
    const entries = Object.entries(data.totals);
    put(
      "time-summary",
      "We evaluated 384 calibration and 512 test questions per setting. The 36 inference workers processed 16,128 scored questions and 864 additional warm-up examples. The temperature comparison reuses each score. Of " +
        count(Object.keys(checks.results).length) +
        " matched checks, " +
        flagged.length +
        " flagged lost correct answers or added compute, including " +
        extra.length +
        " with extra turns at preserved accuracy.",
    );
    const descriptions = entries.map(([k, r]) => phases[k] + " " + pc(r.wall_s / data.worker_wall_s));
    el("phases").setAttribute("role", "img");
    el("phases").setAttribute("aria-label", descriptions.join(", "));
    el("phases").replaceChildren(
      ...entries.map(([, r], i) => {
        const bar = create("i", "");
        bar.style.background = colors[i];
        bar.style.flexGrow = r.wall_s;
        bar.title = descriptions[i];
        return bar;
      }),
    );
    table(
      "cost-table",
      ["Phase", "Workers", "Worker wall", "Share", "CPU time", "Max RSS MiB"],
      entries.map(([key, r], i) => {
        const dot = create("i", "", "phase-dot"),
          label = create("span", "");
        dot.style.background = colors[i];
        label.append(dot, phases[key]);
        return [
          label,
          r.workers,
          clock(r.wall_s),
          pc(r.wall_s / data.worker_wall_s),
          clock(r.cpu_s),
          f(r.peak_rss_mib),
        ];
      }),
    );
  }
  function forest() {
    const metric = read("measure"),
      entries = groups().filter(
        ({ t }) => read("focus") === "all" || (read("focus") === "parent") === (t === "parent"),
      );
    const height = 41 + entries.length * 37;
    const title = "Change in " + names[metric] + " · " + nameOf(read("engine")) + " inference";
    put("forest-title", title);
    const { svg, width: w } = plot("forest", height, title + " across three contexts");
    const mobile = w < 510;
    const low = mobile ? 91 : 141,
      right = mobile ? 1 : 64;
    const bounds = entries.flatMap(({ r }) => [
      ...r.test.conditional_ci[metric],
      r.test.delta[metric],
      0,
    ]);
    const x = d3
      .scaleLinear()
      .domain(d3.extent(bounds))
      .nice(5)
      .range([low + (mobile ? 7 : 0), w - right - 15]);
    svg
      .append("g")
      .attr("transform", "translate(0,26)")
      .call(
        d3
          .axisTop(x)
          .ticks(mobile ? 3 : 5)
          .tickSize(43 - height)
          .tickFormat(d3.format(read("focus") === "adapted" ? ".3~f" : ".2~f")),
      );
    svg
      .append("line")
      .attr("x1", x(0))
      .attr("x2", x(0))
      .attr("y1", 26)
      .attr("y2", height - 17)
      .attr("stroke", "#d2e8f3")
      .attr("stroke-dasharray", "4 4");
    entries.forEach(({ w: width, t, r }, i) => {
      const y = 44 + i * 37,
        ci = r.test.conditional_ci[metric],
        effect = r.test.delta[metric];
      const tone = effect < 0 ? color.gain : color.cost;
      if (i > 0 && entries[i - 1].w !== width)
        svg
          .append("line")
          .attr("x1", 0)
          .attr("x2", w)
          .attr("y1", y - 19)
          .attr("y2", y - 19)
          .attr("stroke", "#30485a");
      text(svg, 0, y + 4, width + " · " + labels[t]).attr("font-size", mobile ? 11 : 13);
      if (!mobile) text(svg, w, y + 4, signed(effect), "end", tone);
      svg
        .append("line")
        .attr("x1", x(ci[0]))
        .attr("x2", x(ci[1]))
        .attr("y1", y)
        .attr("y2", y)
        .attr("stroke", tone)
        .attr("stroke-width", 2.6);
      for (const val of ci)
        svg
          .append("line")
          .attr("x1", x(val))
          .attr("x2", x(val))
          .attr("y1", y - 5)
          .attr("y2", y + 5)
          .attr("stroke", tone);
      svg
        .append("circle")
        .attr("cx", x(effect))
        .attr("cy", y)
        .attr("r", 5.1)
        .attr("class", "point")
        .attr("fill", tone)
        .attr("stroke", "#0b1725")
        .style("--delay", i * 23 + "ms")
        .append("title")
        .text(width + " · " + labels[t] + " · " + signed(effect) + " (" + interval(ci) + ")");
    });
    put(
      "forest-note",
      "Each row names a context length and the trainer of the frozen checkpoint. Intervals keep both claims from a theory together. They describe test-sample variation at the locked temperature. Training and fitting uncertainty are outside these intervals.",
    );
    table(
      "forest-table",
      ["Context · trainer", "Raw", "Scaled", "Change", "95% interval", "Temperature", "Both correct"],
      entries.map(({ w, t, r }) => [
        w + " · " + labels[t],
        num(r.test.raw[metric]),
        num(r.test.scaled[metric]),
        signed(r.test.delta[metric]),
        interval(r.test.conditional_ci[metric]),
        num(1 / r.inverse),
        r.test.scaled.both_correct + " / 256",
      ]),
    );
  }
  function reliability(profile) {
    const { svg, width: w } = plot(
      "reliability-chart",
      289,
      "Mean confidence and observed accuracy for non-empty bins",
    );
    const x = d3
        .scaleLinear()
        .domain([0.5, 1])
        .range([45, w - 22]),
      y = d3.scaleLinear().domain([0, 1]).range([243, 19]);
    svg
      .append("g")
      .attr("transform", "translate(0,243)")
      .call(
        d3
          .axisBottom(x)
          .tickValues(w < 320 ? [0.5, 0.75, 1] : [0.5, 0.6, 0.7, 0.8, 0.9, 1])
          .tickFormat(d3.format(".0%")),
      );
    svg
      .append("g")
      .attr("transform", "translate(45,0)")
      .call(
        d3
          .axisLeft(y)
          .tickValues([0, 0.25, 0.5, 0.75, 1])
          .tickFormat(d3.format(".0%"))
          .tickSize(67 - w),
      );
    text(svg, 45, 11, "Accuracy");
    text(svg, w / 2, 285, "Mean confidence", "middle");
    svg
      .append("line")
      .attr("x1", x(0.5))
      .attr("y1", y(0.5))
      .attr("x2", x(1))
      .attr("y2", y(1))
      .attr("stroke", "#cadbe5")
      .attr("stroke-dasharray", "4 4");
    for (const s of schemes) {
      const series = profile[s].bins.filter((r) => r.count);
      for (const row of series) {
        const p = x(row.confidence),
          q = y(row.accuracy);
        svg
          .append("line")
          .attr("x1", p)
          .attr("x2", p)
          .attr("y1", y(row.confidence))
          .attr("y2", q)
          .attr("stroke", color[s])
          .attr("stroke-opacity", 0.55);
        svg
          .append("circle")
          .attr("cx", p)
          .attr("cy", q)
          .attr("r", 3 + 8 * Math.sqrt(row.count / profile[s].n))
          .attr("fill", color[s])
          .attr("fill-opacity", 0.61)
          .attr("stroke", color[s])
          .attr("class", "point")
          .append("title")
          .text(
            policy[s] +
              " · " +
              row.count +
              " questions · " +
              pc(row.confidence) +
              " confidence · " +
              pc(row.accuracy) +
              " correct",
          );
      }
    }
  }
  function histogram(profile) {
    const { svg, width: w } = plot("histogram", 289, "Number of predictions by confidence band");
    const x = d3
      .scaleLinear()
      .domain([0.5, 1])
      .range([39, w - 16]);
    const peak = d3.max(schemes, (s) => d3.max(profile[s].bins, (r) => r.count));
    const y = d3.scaleLinear().domain([0, peak]).nice(5).range([243, 19]);
    svg
      .append("g")
      .attr("transform", "translate(0,243)")
      .call(
        d3
          .axisBottom(x)
          .tickValues(w < 320 ? [0.5, 0.75, 1] : [0.5, 0.6, 0.7, 0.8, 0.9, 1])
          .tickFormat(d3.format(".0%")),
      );
    svg
      .append("g")
      .attr("transform", "translate(39,0)")
      .call(
        d3
          .axisLeft(y)
          .ticks(Math.min(5, peak))
          .tickSize(55 - w)
          .tickFormat(count),
      );
    text(svg, w / 2, 285, "Confidence band", "middle");
    for (const [j, s] of schemes.entries()) {
      for (const r of profile[s].bins) {
        const size = (x(r.high) - x(r.low) - 3) / 2;
        svg
          .append("rect")
          .attr("class", "point")
          .attr("x", x(r.low) + j * size + 1)
          .attr("y", y(r.count))
          .attr("height", y(0) - y(r.count))
          .attr("width", Math.max(1, size - 1))
          .attr("fill", color[s])
          .attr("rx", 1.6)
          .append("title")
          .text(
            policy[s] +
              " · " +
              Math.round(r.low * 100) +
              "–" +
              Math.round(r.high * 100) +
              "% · " +
              r.count +
              " questions",
          );
      }
    }
  }
  function selection() {
    const entry = current(),
      section = entry[read("split")];
    const cropped = el("subset").querySelector('option[value="cropped"]');
    cropped.disabled = !section.raw.cropped;
    if (cropped.disabled && read("subset") === "cropped") el("subset").value = "all";
    const subset = read("subset"),
      profile = Object.fromEntries(
        schemes.map((s) => [s, subset === "all" ? section[s] : section[s][subset]]),
      );
    const n = profile.raw.n;
    put(
      "scope",
      el("trainer").selectedOptions[0].text +
        " · " +
        read("width") +
        " positions · " +
        nameOf(read("engine")) +
        " inference · " +
        n +
        " " +
        (read("split") === "test" ? "test" : "calibration") +
        " questions · T = " +
        num(1 / entry.inverse),
    );
    const tableCells = (r) => [
      num(r.nll),
      num(r.brier),
      pc(r.ece),
      pc(r.confidence),
      pc(r.accuracy),
      r.correct + " / " + r.n,
    ];
    table(
      "score-table",
      ["Scores", "Log loss", "Brier", "Bin gap", "Confidence", "Accuracy", "Correct"],
      schemes.map((s) => [policy[s], ...tableCells(profile[s])]),
    );
    reliability(profile);
    histogram(profile);
    const orEmpty = (x) => (x == null ? "—" : pc(x));
    table(
      "bin-table",
      [
        "Confidence",
        "Raw count",
        "Raw mean",
        "Raw correct",
        "Scaled count",
        "Scaled mean",
        "Scaled correct",
      ],
      profile.raw.bins.map((row, i) => {
        const formatter = d3.format(".0%"),
          scaled = profile.scaled.bins[i];
        return [
          formatter(row.low) + "–" + formatter(row.high),
          row.count,
          orEmpty(row.confidence),
          orEmpty(row.accuracy),
          scaled.count,
          orEmpty(scaled.confidence),
          orEmpty(scaled.accuracy),
        ];
      }),
    );
    put(
      "scope-note",
      (read("split") === "test"
        ? "These theories were held out until all nine temperatures were locked."
        : "These are the questions used to fit the temperatures. Use Test for a held-out comparison.") +
        (n < 40 ? " This subset has only " + n + " questions. Interpret proportions with care." : "") +
        " The controls here change the visible rows only. They never refit the scalar.",
    );
  }
  function ranking() {
    const diag = current().diagnostic,
      pairs = diag.paired_margins;
    const c = diag.scaled_minus_even_interval;
    put(
      "rank-context",
      read("width") +
        " positions · " +
        el("trainer").selectedOptions[0].text +
        " · " +
        nameOf(read("engine")) +
        " inference. The " +
        diag.no_predictions +
        " no predictions had scores from " +
        num(diag.min_margin) +
        " to " +
        num(diag.max_margin) +
        ". Every score fell below zero.",
    );
    put("rank-value", diag.positive_higher + " / " + pairs.length);
    const precision = d3.format("+.6f");
    put(
      "rank-interval",
      "Against the 50/50 forecast, the scaled log loss difference was " +
        precision(diag.scaled_minus_even_nll) +
        " nats. The descriptive 95% interval was " +
        c.map(precision).join(" to ") +
        ".",
    );
    const { svg, width: w } = plot(
      "rank-chart",
      323,
      "Paired raw margins from all 256 test theories. Green points favor the true claim.",
    );
    const range = d3.extent(pairs.flat());
    const x = d3
      .scaleLinear()
      .domain(range)
      .nice(4)
      .range([53, w - 22]);
    const y = x.copy().range([273, 29]);
    svg
      .append("g")
      .attr("transform", "translate(0,273)")
      .call(
        d3
          .axisBottom(x)
          .ticks(w < 320 ? 3 : 5)
          .tickSize(-244),
      );
    svg
      .append("g")
      .attr("transform", "translate(53,0)")
      .call(
        d3
          .axisLeft(y)
          .ticks(5)
          .tickSize(75 - w),
      );
    text(svg, 53, 14, "False claim score");
    text(svg, w / 2, 317, "True claim score", "middle");
    const [lo, hi] = x.domain();
    svg
      .append("line")
      .attr("x1", x(lo))
      .attr("x2", x(hi))
      .attr("y1", y(lo))
      .attr("y2", y(hi))
      .attr("stroke", "#d5e1e8")
      .attr("stroke-dasharray", "4 3");
    svg
      .append("g")
      .selectAll("circle")
      .data(pairs)
      .join("circle")
      .attr("cx", (p) => x(p[0]))
      .attr("cy", (p) => y(p[1]))
      .attr("r", 3.1)
      .attr("fill", (p) => (p[0] === p[1] ? "#abb9cd" : p[0] > p[1] ? color.gain : color.cost))
      .attr("opacity", 0.72)
      .append("title")
      .text((pair, i) => "Theory " + (i + 1) + " · true " + num(pair[0]) + " · false " + num(pair[1]));
  }
  function agreement() {
    const w = read("width"),
      e = read("engine");
    const keys = [
      ...cfg.models.map((t) => [w + "-" + t + "-runtime", "Inference · " + labels[t] + " weights"]),
      [w + "-rust-" + e + "-trainer", "Training · Python to Rust"],
      ...engines.map((t) => [w + "-" + t + "-" + e + "-adaptation", "Parent to " + labels[t]]),
      [base() + "-" + e + "-temperature", "Raw to scaled"],
    ];
    table(
      "pair-table",
      [
        "Change",
        "Δ log loss",
        "Lost",
        "Gained",
        "Both before",
        "Both after",
        "Pairs lost",
        "Pairs gained",
      ],
      keys.map(([key, label]) => {
        const c = data.comparisons[key],
          p = c.theories;
        return [
          label,
          signed(c.nll_delta),
          c.questions.lost,
          c.questions.gained,
          p.before,
          p.after,
          p.lost,
          p.gained,
        ];
      }),
    );
    table(
      "history-table",
      ["Context · trainer", "Old NLL", "Fresh NLL", "Old accuracy", "Fresh accuracy"],
      groups().map(({ w, t, r }) => [
        w + " · " + labels[t],
        num(r.previous_sample.nll),
        num(r.test.raw.nll),
        pc(r.previous_sample.accuracy),
        pc(r.test.raw.accuracy),
      ]),
    );
  }
  function times() {
    const phase = read("phase"),
      apply = schemes.includes(phase);
    const samples = apply
      ? engines.map((lang) => [
          nameOf(lang),
          data.workers.apply[["apply", base(), read("engine"), phase, lang].join("-")],
        ])
      : cfg.models.flatMap((t) =>
          engines.map((e) => [
            labels[t] + " → " + nameOf(e),
            data.workers[phase][[phase, read("width"), t, e].join("-")],
          ]),
        );
    put(
      "clock-scope",
      apply
        ? "The same 512 " +
            nameOf(read("engine")) +
            " margins for " +
            read("width") +
            " positions and " +
            el("trainer").selectedOptions[0].text +
            " weights, transformed 101 times in each language. No model calls."
        : "All " +
            read("width") +
            "-position checkpoints. Each row names the trainer and the inference engine. Times are for batches of eight questions.",
    );
    table(
      "time-table",
      [
        apply ? "Transform" : "Model → engine",
        "Observations",
        "p50 ms",
        "p95 ms",
        "p99 ms",
        "Questions/s",
        "Wall",
        "CPU",
        "RSS MiB",
      ],
      samples.map(([label, r]) => [
        label,
        r.latency.n,
        ...["p50", "p95", "p99"].map((k) => num(r.latency[k])),
        count(r.questions_per_s),
        clock(r.wall_s),
        clock(r.cpu_s),
        f(r.peak_rss_mib),
      ]),
    );
  }
  function setup([report, checks]) {
    data = report;
    cfg = data.metadata.settings;
    const actions = {
      measure: forest,
      focus: forest,
      engine: all,
      width: detail,
      trainer: detail,
      split: selection,
      subset: selection,
      phase: times,
    };
    function detail() {
      selection();
      ranking();
      agreement();
      times();
    }
    function all() {
      forest();
      detail();
    }
    const params = new URLSearchParams(location.search);
    for (const [name, action] of Object.entries(actions)) {
      const node = el(name);
      if (params.has(name) && [...node.options].some((o) => o.value === params.get(name)))
        node.value = params.get(name);
      node.addEventListener("change", () => {
        action();
        const url = new URL(location.href);
        for (const label in actions) url.searchParams.set(label, read(label));
        history.replaceState(null, "", url);
      });
    }
    el("ready").hidden = false;
    overview(checks);
    all();
    el("progress").hidden = true;
    if (location.hash) el(location.hash.slice(1))?.scrollIntoView({ behavior: "instant" });
    let width = el("ready").clientWidth,
      frame;
    new ResizeObserver(() => {
      const w = el("ready").clientWidth;
      if (w === width) return;
      width = w;
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(all);
    }).observe(el("ready"));
  }
  async function load(file) {
    const response = await fetch("studies/calibration-001/" + file);
    if (!response.ok) throw Error(file + " unavailable");
    return response.json();
  }
  Promise.all([load("report.json"), load("efficiency.json")])
    .then(setup)
    .catch((error) => {
      el("ready").hidden = true;
      el("progress").hidden = false;
      put(
        "progress",
        "Cannot load results. Serve the docs directory over HTTP or use the public site. " +
          error.message,
      );
      console.error(error);
    });
})();
