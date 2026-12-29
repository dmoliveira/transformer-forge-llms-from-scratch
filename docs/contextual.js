"use strict";
(() => {
  const read = (id) => el(id).value;
  const put = (id, value) => {
    el(id).textContent = value;
  };
  const tag = (name, value, cls = "") => {
    const node = document.createElement(name);
    node.textContent = value;
    node.className = cls;
    return node;
  };
  const text = (svg, x, y, value, anchor = "start", color = "#c9ddeb") =>
    svg
      .append("text")
      .attr("x", x)
      .attr("y", y)
      .attr("text-anchor", anchor)
      .style("fill", color)
      .text(value);
  const dot = (color) => {
    const mark = tag("i", "", "dot");
    mark.style.background = color;
    return mark;
  };
  const rows = (id, items) => el(id).replaceChildren(...items.map((v) => tag("li", v)));
  const pc = d3.format(".1%"),
    val = d3.format(".4f"),
    gap = (x) => (x === 0 ? "0.00" : d3.format("+.2f")(100 * x)) + " pp";
  const signed = d3.format("+.3f");
  const seconds = (s) => (s < 60 ? f(s) + " s" : time(s));
  const colors = {
    raw: "#83cdfc",
    corrected: "#ffae70",
    good: "#61e3c5",
    bad: "#ffa581",
    line: "#355166",
  };
  const models = ["parent", "python", "rust"];
  const roots = [
    "none",
    "positive-first",
    "negative-first",
    "swap-positive-first",
    "swap-negative-first",
  ];
  const templates = ["No examples", "True first", "False first", "True first", "False first"];
  const methods = ["raw", "corrected", "na", "mask", "empty"];
  const stages = ["neutral", "test", "apply"];
  const names = {
    parent: "Parent",
    python: "Python",
    rust: "Rust",
    neutral: "Neutral prompts",
    test: "Test questions",
    apply: "Apply correction",
  };
  const prob = (m) => 1 / (1 + Math.exp(-m));
  function example() {
    const p = +read("raw"),
      q = +read("baseline");
    const yes = (p * (100 - q)) / (p * (100 - q) + (100 - p) * q);
    put("raw-value", p + "%");
    put("base-value", q + "%");
    put("adjusted", pc(yes) + (yes >= 0.5 ? " · Yes" : " · No"));
    el("chance").style.width = 100 * yes + "%";
  }
  el("reset-demo").onclick = () => {
    el("raw").value = 40;
    el("baseline").value = 20;
    example();
  };
  ["raw", "baseline"].forEach((id) => el(id).addEventListener("input", example));
  example();
  let data, groups, times, prior;
  const suffix = () => read("trainer") + "-" + read("engine");
  const current = () => read("template") + "-" + suffix();
  const selected = (id, method) => data.scores[id + "." + method];
  const label = () =>
    names[read("trainer")] +
    (read("trainer") === "parent" ? "" : " training") +
    " · " +
    names[read("engine")] +
    " inference";
  const setting = () => el("template").selectedOptions[0].textContent;
  const pivot = () => {
    const lock = data.offsets[current()];
    const method = read("method");
    const x = method === "corrected" ? lock.offset : lock.margins[methods.indexOf(method) - 2];
    return read("template").startsWith("swap-") ? -x : x;
  };
  function overview() {
    const { ordinary: a, swapped: b } = data.primary;
    const t = data.totals,
      wall = data.worker_wall_s;
    const best = Math.max(...stages.map((k) => t[k].peak_rss_mib));
    el("totals").replaceChildren();
    for (const [k, v, n] of [
      ["Test questions", "384", "192 new theories"],
      ["New updates", "0", "Frozen GPT-2 Mini"],
      [
        "Total worker time",
        seconds(wall),
        count(t.test.workers + t.neutral.workers + t.apply.workers) + " workers · summed",
      ],
      ["Peak memory", f(best) + " MiB", "Largest process RSS"],
    ]) {
      const box = tag("div", "");
      box.append(tag("small", k), tag("strong", v), tag("small", n));
      el("totals").append(box);
    }
    const delta = a.delta.worst;
    put(
      "headline",
      delta === 0
        ? "Accuracy in the weaker order stayed at " + pc(a.raw.worst)
        : "Accuracy in the weaker order " +
            (delta > 0 ? "rose" : "fell") +
            " to " +
            pc(a.corrected.worst),
    );
    const [lo, hi] = a.conditional_ci;
    const direction =
      lo <= 0 && hi >= 0
        ? "The interval includes no change."
        : "The interval excludes zero for this set of prompts.";
    const example = data.scores["positive-first-python-python.corrected"];
    const reverse = data.scores["swap-positive-first-python-python.corrected"];
    const parent = data.contrasts.find(
      (v) => v.kind === "correction" && v.before === "positive-first-parent-python.raw",
    );
    rows("highlights", [
      "Both trained models chose the token “no” on every claim, in both orders and both engines. With ordinary labels, they solved " +
        count(example.both_correct) + " of 192 complete pairs.",
      "Reversing the labels changed the number of claims marked true from " +
        count(example.predicted_true) + " to " + count(reverse.predicted_true) +
        ". Accuracy stayed at " + pc(b.corrected.worst) + ". The models continued to choose the same token.",
      "The parent behaved differently. With ordinary labels, the correction flipped " +
        count(parent.changed) + " answers. It gained " + count(parent.questions.gained) +
        " correct answers and lost " + count(parent.questions.lost) + ".",
      "The change in worst-order accuracy was " + gap(delta) +
        (lo === hi
          ? ". Every paired resample gave the same difference. This describes these prompts and checkpoints only."
          : ". The 95% paired interval runs from " + gap(lo) + " to " + gap(hi) + ". " + direction),
    ]);
    const flags = data.execution.extra_at_equal_or_better;
    const cpu = d3.sum(stages, (k) => t[k].cpu_s);
    rows("cost-notes", [
      "For each prompt setup, one extra batch of three neutral inputs supplies a correction for all 384 questions. This costs 768 additional input positions. The three neutral predictions never count toward accuracy.",
      "The efficiency check flags " +
        count(flags) +
        " comparisons where the extra batch accompanied equal or better accuracy. The same test margins feed every correction.",
      count(t.test.timed_rows) +
        " test scores and " +
        count(t.neutral.timed_rows) +
        " neutral scores were timed. The workers also ran " +
        count(t.test.warmup_rows + t.neutral.warmup_rows) +
        " model warm-up examples.",
      "The full set of workers took " +
        seconds(wall) +
        " in total and used " +
        seconds(cpu) +
        " of CPU time. Data preparation and report generation are separate.",
    ]);
  }
  function orderChart() {
    const k = read("mapping");
    const tight = el("intervals").clientWidth < 520;
    const height = tight ? 355 : 330;
    const { width: w, svg: s } = plot(
      "intervals",
      height,
      "Lower and higher accuracy by example order, before and after correction",
    );
    const dataRows = data.primary.models.map((m) => [m, data.orders[m][k]]);
    const vals = dataRows.flatMap(([, row]) => [
      row.raw.worst,
      row.raw.best,
      row.corrected.worst,
      row.corrected.best,
    ]);
    const center = 0.5,
      pad = Math.max(0.02, d3.max(vals, (v) => Math.abs(v - center)) * 1.3);
    const x = d3
      .scaleLinear()
      .domain([Math.max(0, center - pad), Math.min(1, center + pad)])
      .nice(4)
      .range([tight ? 14 : 180, w - (tight ? 16 : 113)]);
    const ticks = x.ticks(tight ? 3 : 5);
    for (const value of ticks) {
      s.append("line")
        .attr("x1", x(value))
        .attr("x2", x(value))
        .attr("y1", 7)
        .attr("y2", height - 32)
        .attr("stroke", value === 0.5 ? "#96b5c9" : colors.line)
        .attr("stroke-dasharray", "3,4");
      text(s, x(value), height - 11, d3.format(".0%")(value), "middle");
    }
    dataRows.forEach(([m, row], i) => {
      const title = m
        .split("-")
        .map((t) => names[t])
        .join(" → ");
      const y = i * (tight ? 80 : 73) + 17;
      text(s, 1, y, title, "start", "#edf6ff").style("font-weight", 650);
      for (const [j, key] of ["raw", "corrected"].entries()) {
        const r = row[key],
          mid = y + 18 + 22 * j,
          shade = colors[key];
        const message = pc(r.worst) + (r.best === r.worst ? "" : " – " + pc(r.best));
        if (tight) {
          if (j === 0) text(s, w - 1, y, pc(row.raw.worst) + " → " + pc(row.corrected.worst), "end");
        } else {
          text(s, 1, mid + 4, key === "raw" ? "Original" : "Adjusted", "start", shade);
          text(s, w - 1, mid + 4, message, "end", shade);
        }
        const g = s.append("g");
        g.append("title").text(title + " · " + key + " · " + message);
        g.append("line")
          .attr("x1", x(r.worst))
          .attr("x2", x(r.best))
          .attr("y1", mid)
          .attr("y2", mid)
          .attr("stroke-width", 3)
          .attr("stroke", shade);
        g.append("circle")
          .attr("r", 5)
          .attr("cx", x(r.best))
          .attr("cy", mid)
          .attr("fill", "#0f1a26")
          .attr("stroke", shade)
          .attr("stroke-width", 2);
        g.append("circle").attr("r", 5).attr("cx", x(r.worst)).attr("cy", mid).attr("fill", shade);
      }
    });
    const ref = data.primary[k];
    put(
      "interval-note",
      "Training → inference. " +
        (tight ? "Numbers show the two lower endpoints. " : "") +
        "Mean worst-order difference " +
        gap(ref.delta.worst) +
        ". The plotted scale is centered on 50%, the score of a constant answer. " +
        (k === "ordinary"
          ? "The interval above resamples 192 whole theories 2,000 times, recomputing the weaker order at each draw."
          : "This label reversal is a secondary check."),
    );
  }
  function ink(background) {
    const c = d3.rgb(background);
    const f = (v) => ((v /= 255) <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);
    const luminance = 0.2126 * f(c.r) + 0.7152 * f(c.g) + 0.0722 * f(c.b);
    return luminance > 0.179 ? "#020813" : "#ffffff";
  }
  function heat() {
    const box = el("heat"),
      metric = read("metric");
    const fmt = metric === "accuracy" ? pc : ["nll", "brier"].includes(metric) ? val : count;
    const lower = ["nll", "brier"].includes(metric);
    const values = roots.flatMap((r) => methods.map((m) => selected(r + "-" + suffix(), m)[metric]));
    const [lo, hi] = d3.extent(values);
    box.replaceChildren(
      ...["Prompt", "Raw", "Mean", "N/A", "[MASK]", "Empty"].map((t) => tag("strong", t)),
    );
    for (const [i, name] of roots.entries()) {
      const caption = tag("strong", templates[i], "heat-title");
      if (i) caption.append(tag("small", i > 2 ? "Flipped" : "Ordinary"));
      box.append(caption);
      for (const method of methods) {
        const v = selected(name + "-" + suffix(), method)[metric];
        const t = lo === hi ? 0.5 : (v - lo) / (hi - lo);
        const z = lower ? 1 - t : t;
        const cell = tag("span", fmt(v));
        cell.style.background = d3.interpolateRgb(
          "#1c344e",
          metric === "predicted_true" ? "#9dcafe" : "#72e8c5",
        )(z);
        cell.style.color = ink(cell.style.background);
        cell.title = templates[i] + " · " + method + " · " + v;
        box.append(cell);
      }
    }
    const msg =
      metric === "predicted_true"
        ? "Lighter cells mean more claims marked true. Exactly 192 are true."
        : lower
          ? "Lighter means lower."
          : "Lighter means higher.";
    put(
      "range-note",
      label() +
        ". Range " +
        fmt(lo) +
        " to " +
        fmt(hi) +
        ". " +
        msg +
        " Colors rescale to the visible values. Each row covers 384 claims in 192 pairs.",
    );
  }
  function matrix(id, stats) {
    const box = el("matrix-" + id);
    box.replaceChildren(tag("b", ""), tag("b", "Called true"), tag("b", "Called false"));
    for (const [i, key] of ["True claim", "False claim"].entries()) {
      box.append(tag("b", key));
      const correct = i === 0 ? stats.true_positive : stats.true_negative;
      for (let j = 0; j < 2; j++) {
        const hit = i === j,
          n = hit ? correct : 192 - correct;
        const cell = tag("span", count(n), "block");
        cell.append(" ", tag("small", pc(n / 192)));
        cell.style.background = d3.interpolateRgb("#142b3e", hit ? colors.good : colors.bad)(n / 192);
        cell.style.color = ink(cell.style.background);
        box.append(cell);
      }
    }
    put(
      id + "-note",
      stats.correct +
        "/384 correct · " +
        stats.both_correct +
        "/192 complete pairs · " +
        val(stats.nll) +
        " nats per claim.",
    );
  }
  function answers() {
    const key = current(),
      method = read("method"),
      shift = pivot(),
      list = groups.get(key);
    const a = selected(key, "raw"),
      b = selected(key, method);
    put(
      "current-setting",
      label() +
        " · " +
        setting() +
        ". Rows show the actual label. The percentages are within each row.",
    );
    matrix("before", a);
    matrix("after", b);
    const marks = el("waffle"),
      legend = el("transition-key");
    marks.replaceChildren();
    legend.replaceChildren();
    const styles = [
      ["Still wrong", "#50657e"],
      ["Newly correct", colors.good],
      ["Newly wrong", colors.bad],
      ["Still right", "#88b7fa"],
    ];
    const bins = [0, 0, 0, 0];
    for (const item of list) {
      const truth = Boolean(item.truth);
      const index = 2 * Number(item.margin >= 0 === truth) + Number(item.margin >= shift === truth);
      bins[index]++;
      const cell = tag("i", "");
      cell.style.background = styles[index][1];
      cell.style.setProperty("--lag", Math.floor(item.index / 48) * 16 + "ms");
      cell.title = "Question " + (item.index + 1) + " · " + styles[index][0];
      marks.append(cell);
    }
    for (const i of [3, 1, 2, 0]) {
      const row = tag("span", "");
      row.append(dot(styles[i][1]), tag("b", count(bins[i])), document.createTextNode(styles[i][0]));
      legend.append(row);
    }
    put(
      "pair-note",
      "Read across each row. Two adjacent marks make one theory. The true claim scored higher in " +
        a.positive_higher +
        "/192 pairs, lower in " +
        a.negative_higher +
        " and the same in " +
        a.pair_ties +
        ". This ranking diagnostic uses both claims. Each prediction above uses just one.",
    );
  }
  function distribution() {
    const key = current(),
      shift = pivot(),
      list = groups.get(key);
    const { width: w, svg: s } = plot(
      "distribution",
      238,
      "Histogram of true and false claim scores with both decision thresholds",
    );
    const tight = w < 490;
    const [a, b] = d3.extent([...list.map((x) => x.margin), 0, shift]);
    const span = Math.max(b - a, 0.00001);
    const x = d3
      .scaleLinear()
      .domain([a - span * 0.04, b + span * 0.04])
      .nice(4)
      .range([37, w - 19]);
    const histogram = d3
      .bin()
      .value((d) => d.margin)
      .domain(x.domain())
      .thresholds(x.ticks(tight ? 18 : 34));
    const sets = [1, 0].map((y) => histogram(list.filter((d) => d.truth === y)));
    const peak = d3.max(sets.flat(), (v) => v.length);
    const h = d3
      .scaleLinear()
      .domain([0, peak || 1])
      .range([0, 67]);
    const cy = 119;
    for (const sign of [-1, 1]) {
      for (const n of [Math.round(peak / 2), peak]) {
        const height = cy + sign * (h(n) + 1);
        s.append("line")
          .attr("x1", 32).attr("x2", w - 12)
          .attr("y1", height).attr("y2", height)
          .attr("stroke", colors.line).attr("stroke-dasharray", "3,3");
        text(s, 26, height + 4, n, "end");
      }
    }
    text(s, 26, cy + 4, 0, "end");
    for (const [j, bins] of sets.entries()) {
      const shade = j === 0 ? colors.raw : colors.corrected;
      bins.forEach((v) => {
        s.append("rect")
          .attr("x", x(v.x0) + 0.5)
          .attr("width", Math.max(1, x(v.x1) - x(v.x0) - 1))
          .attr("y", cy + (j ? 1 : -1 - h(v.length)))
          .attr("height", h(v.length))
          .attr("fill", shade)
          .append("title")
          .text(
            (j ? "False" : "True") +
              " claims · " +
              v.length +
              " · " +
              signed(v.x0) +
              " to " +
              signed(v.x1),
          );
      });
    }
    for (const [v, color] of [
      [0, "#e2efff"],
      [shift, colors.good],
    ]) {
      s.append("line")
        .attr("x1", x(v))
        .attr("x2", x(v))
        .attr("y1", 28)
        .attr("y2", 198)
        .attr("stroke", color)
        .attr("stroke-width", 2)
        .attr("stroke-dasharray", v === 0 ? "4,4" : "");
    }
    text(s, shift < 0 ? w : 0, 14, "Old · 0", shift < 0 ? "end" : "start", "#e2efff");
    text(s, shift < 0 ? 0 : w, 14, "Adjusted · " + signed(shift), shift < 0 ? "start" : "end", colors.good);
    s.append("line")
      .attr("x1", 32)
      .attr("x2", w - 12)
      .attr("y1", cy)
      .attr("y2", cy)
      .attr("stroke", "#9eb3c9");
    x.ticks(tight ? 3 : 6).forEach((v) => text(s, x(v), 219, d3.format(".2~f")(v), "middle"));
    const rawOffsets = data.offsets[key].margins;
    put(
      "threshold-note",
      "Yes on neutral inputs · N/A " +
        pc(prob(rawOffsets[0])) +
        " · [MASK] " +
        pc(prob(rawOffsets[1])) +
        " · empty " +
        pc(prob(rawOffsets[2])) +
        ". In the chart, scores to the right of each line count as true, including ties. The two halves share a count scale with up to " +
        count(peak) +
        " claims per bin.",
    );
  }
  function comparison() {
    const id = "none-" + suffix();
    const settings = [
      ["No examples · raw", id, "raw"],
      ["Earlier temperature", id, "previous"],
      ["No examples · adjusted", id, "corrected"],
      ["Chosen prompt · raw", current(), "raw"],
      ["Chosen prompt · mean", current(), "corrected"],
    ];
    table(
      "previous-table",
      ["Method", "Correct", "True calls", "Both right", "Log loss", "Brier"],
      settings.map(([label, key, m]) => {
        const a = selected(key, m);
        return [label, a.correct, a.predicted_true, a.both_correct, val(a.nll), val(a.brier)];
      }),
    );
    const t = 1 / data.metadata.temperatures["256-" + read("trainer")];
    put(
      "previous-note",
      label() +
        " · " +
        setting() +
        ". Frozen temperature " +
        val(t) +
        ". All three no-example rows share the exact model scores. The last two rows use the selected prompt and the mean of three neutral inputs for the adjustment.",
    );
    const list = [];
    for (const trainer of models)
      for (const engine of engines) {
        const q = read("template") + "-" + trainer + "-" + engine;
        const a = selected(q, "raw"),
          b = selected(q, "corrected");
        const delta = data.contrasts.find(
          (r) => r.before === q + ".raw" && r.kind === "correction",
        ).questions;
        list.push([
          names[trainer] + " → " + names[engine],
          pc(a.accuracy),
          pc(b.accuracy),
          delta.gained,
          delta.lost,
          b.both_correct,
          val(b.nll),
        ]);
      }
    table(
      "parity-table",
      ["Train → score", "Raw", "Adjusted", "Gained", "Lost", "Both right", "Log loss"],
      list,
    );
    const pairs = (kind) =>
      data.contrasts.filter((r) => r.kind === kind && r.before.endsWith(".corrected"));
    const enginesMatched = pairs("runtime"),
      trainersMatched = pairs("trainer");
    const changes = (set) => d3.sum(set, (r) => r.changed);
    const max = (set) => d3.format(".2e")(d3.max(set, (r) => r.max_margin_abs));
    put(
      "parity-note",
      "Across all five prompt setups, changing only the inference engine changed " +
        count(changes(enginesMatched)) +
        " of " +
        count(384 * enginesMatched.length) +
        " adjusted decisions (largest margin difference " +
        max(enginesMatched) +
        "). Switching the trainer changed " +
        count(changes(trainersMatched)) +
        " of " +
        count(384 * trainersMatched.length) +
        " decisions (largest difference " +
        max(trainersMatched) +
        ").",
    );
  }
  function pie() {
    const host = el("share");
    const size = host.clientWidth;
    const { width, svg } = plot("share", size, "Worker wall time by phase in seconds");
    const g = svg.append("g").attr("transform", "translate(" + width / 2 + "," + size / 2 + ")");
    const chart = d3
      .pie()
      .sort(null)
      .value((k) => data.totals[k].wall_s)(stages);
    const arc = d3
      .arc()
      .outerRadius(size * 0.45)
      .innerRadius(size * 0.33);
    const shades = [colors.corrected, colors.raw, "#bda6ff"];
    const legend = el("share-key");
    legend.replaceChildren();
    chart.forEach((slice, i) => {
      const label = names[slice.data],
        s = data.totals[slice.data].wall_s;
      const formatted = seconds(s) + " · " + pc(s / data.worker_wall_s);
      g.append("path")
        .attr("fill", shades[i])
        .attr("d", arc(slice))
        .append("title")
        .text(label + " · " + formatted);
      const item = tag("span", "");
      item.append(dot(shades[i]), document.createTextNode(label), tag("b", formatted));
      legend.append(item);
    });
    text(g, 0, -5, seconds(data.worker_wall_s), "middle", "#f0f8ff")
      .style("font-size", "16px")
      .style("font-weight", "700");
    text(g, 0, 16, "All workers", "middle");
  }
  function timeline() {
    const { width: w, svg: s } = plot(
      "timeline",
      240,
      "48 timed batches in order for each inference engine",
    );
    const rows = engines.map((e) =>
      times.get("test-" + read("template") + "-" + read("trainer") + "-" + e),
    );
    const x = d3
      .scaleLinear()
      .domain([1, 48])
      .range([46, w - 13]);
    const y = d3
      .scaleLinear()
      .domain([0, d3.max(rows.flat(), (d) => d.ms)])
      .nice(4)
      .range([203, 30]);
    const path = d3
      .line()
      .x((d) => x(d.index + 1))
      .y((d) => y(d.ms));
    const ticks = y.ticks(4);
    ticks.forEach((t) => {
      s.append("line")
        .attr("x1", 45)
        .attr("x2", w - 12)
        .attr("y1", y(t))
        .attr("y2", y(t))
        .attr("stroke", colors.line);
      text(s, 40, y(t) + 4, d3.format("~s")(t), "end");
    });
    [1, 12, 24, 36, 48].forEach((t) => text(s, x(t), 225, t, "middle"));
    rows.forEach((row, i) => {
      const shade = i ? colors.corrected : colors.raw;
      s.append("path")
        .attr("stroke", shade)
        .attr("fill", "none")
        .attr("stroke-width", 1.8)
        .attr("d", path(row));
      text(s, i ? w - 8 : 46, 14, names[engines[i]] + " · ms", i ? "end" : "start", shade);
      row.forEach((r) =>
        s
          .append("circle")
          .attr("cx", x(r.index + 1))
          .attr("cy", y(r.ms))
          .attr("r", 2)
          .attr("fill", shade)
          .append("title")
          .text(names[engines[i]] + " · batch " + (r.index + 1) + " · " + f(r.ms) + " ms"),
      );
    });
    put(
      "line-note",
      names[read("trainer")] +
        " · " +
        setting() +
        ". Each point is one batch of eight test questions, in collection order. The horizontal axis shows the batch number.",
    );
  }
  function timing() {
    const phase = read("phase"),
      workers = data.workers[phase],
      prompt = read("template");
    const result = [];
    for (const t of models)
      for (const engine of engines)
        for (const impl of phase === "apply" ? engines : [""]) {
          const k = [prompt, t, engine, ...(impl ? [impl] : [])].join("-");
          const row = workers[k],
            clock = row.latency;
          result.push([
            [names[t], names[engine], ...(impl ? [names[impl]] : [])].join(" → "),
            clock.n,
            ...[clock.p50, clock.p95, clock.p99].map((v) =>
              clock.n === 1 ? "—" : d3.format(".3~f")(v),
            ),
            f(clock.total_ms),
            d3.format(",.1f")(row.items_per_s),
            d3.format(".3f")(row.wall_s),
            d3.format(".3f")(row.cpu_s),
            f(row.peak_rss_mib),
          ]);
        }
    table(
      "timing-table",
      [
        phase === "apply" ? "Train → score → adjust" : "Train → score",
        "Batches",
        "p50 ms",
        "p95 ms",
        "p99 ms",
        "Timed ms",
        "Items/s",
        "Wall s",
        "CPU s",
        "RSS MiB",
      ],
      result,
    );
    put(
      "timing-note",
      setting() +
        ". " +
        {
          neutral:
            "There is one timed batch of three inputs after three warm-ups. Its observed time is shown directly. A single observation cannot estimate tail latency.",
          test: "Each worker scores 48 batches of eight after three warm-up batches. Percentiles use the nearest observed rank.",
          apply:
            "Each sample transforms 384 existing margins. Five warm-ups precede 101 timed applications. The offset has been computed once. There are no model calls in this phase.",
        }[phase],
    );
  }
  function priorChart(id, metric, series) {
    const { width: w, svg: g } = plot(
      id,
      218,
      metric === "correct" ? "Correct claims by reference size" : "Complete pairs by reference size",
    );
    const y = d3
      .scaleLinear()
      .domain([Math.max(0, d3.min(series, (s) => s[metric]) - 1), d3.max(series, (s) => s[metric]) + 1])
      .nice(4)
      .range([175, 25]);
    const x = d3
      .scalePoint()
      .domain([0, 1, 2, 3, 4])
      .range([48, w - 21]);
    for (const v of y.ticks(4).filter(Number.isInteger)) {
      text(g, 26, y(v) + 4, v, "end");
      g.append("line")
        .attr("x1", 34)
        .attr("x2", w - 8)
        .attr("y1", y(v))
        .attr("y2", y(v))
        .attr("stroke", colors.line);
    }
    g.append("path")
      .attr(
        "d",
        d3
          .line()
          .x((d, i) => x(i))
          .y((d) => y(d[metric]))(series),
      )
      .attr("fill", "none")
      .attr("stroke", colors.raw)
      .attr("stroke-width", 2);
    series.forEach((d, i) => {
      const value = d[metric],
        tone = i === 0 ? colors.corrected : i === 4 ? colors.good : colors.raw;
      g.append("circle")
        .attr("cx", x(i))
        .attr("cy", y(value))
        .attr("r", i === 4 ? 6 : 4)
        .attr("fill", tone);
      text(g, x(i), y(value) - 12, value, "middle", tone).style("font-weight", 700);
      text(g, x(i), 202, ["Neutral", "4", "16", "64", "384"][i], "middle");
    });
  }
  function referenceBank() {
    const key = read("bank-model"),
      profile = prior.scores[key];
    const methods = ["neutral", "4", "16", "64", "384"],
      labels = ["3 placeholders", "4 questions", "16 questions", "64 questions", "384 questions"];
    const rowsFor = methods.map((k) => profile[k]);
    const main = prior.primary,
      delta = main.vs_neutral;
    const transitions = prior.contrasts.filter(
      (row) => row.before === "neutral" && row.setting === key,
    );
    rows("bank-highlights", [
      "Both trained models went from " +
        main.neutral.correct +
        " to " +
        main["384"].correct +
        " correct claims. Complete pairs went from " +
        main.neutral.both_correct +
        " to " +
        main["384"].both_correct +
        " of 192.",
      "The accuracy difference was " +
        gap(delta.accuracy_delta) +
        " with a conditional 95% interval from " +
        gap(delta.ci[0]) +
        " to " +
        gap(delta.ci[1]) +
        ". The interval includes zero. This result does not establish a reliable improvement.",
      "The full bank changed the answer on " +
        count(main["384"].predicted_true) +
        " claims in each trained model. Subtracting a common value left the ranking of claims unchanged.",
    ]);
    priorChart("prior-items", "correct", rowsFor);
    priorChart("prior-pairs", "both_correct", rowsFor);
    table(
      "bank-table",
      ["Reference", "Correct", "Gained", "Lost", "Both right", "Called true", "Log loss", "Brier"],
      rowsFor.map((r, i) => [
        labels[i],
        r.correct,
        i ? transitions[i - 1].questions.gained : "—",
        i ? transitions[i - 1].questions.lost : "—",
        r.both_correct,
        r.predicted_true,
        val(r.nll),
        val(r.brier),
      ]),
    );
    const last = transitions.at(-1);
    put(
      "bank-note",
      "Compared with placeholders, the full bank gained " +
        last.questions.gained +
        " correct answers and lost " +
        last.questions.lost +
        ". On true claims its recall was " +
        pc(profile["384"].positive_recall) +
        ", and on false claims " +
        pc(profile["384"].negative_recall) +
        ". Each plot has its own count range.",
    );
    const orig = prior.original_worker_costs[key];
    put(
      "bank-cost",
      "The full bank took 48 batches of eight. That adds 47 batches and 381 inputs over the three placeholders. The four-score estimate used half of the first eight-row batch. Original worker time was " +
        seconds(orig.reference.wall_s) +
        " for the 384 reference questions and " +
        seconds(orig.neutral.wall_s) +
        " for the placeholders. The replay made no new model calls. The four arithmetic workers took " +
        seconds(prior.worker_wall_s) +
        " combined, including startup.",
    );
    const timingRows = ["neutral", "reference"].map((group) => {
      const v = orig[group].latency;
      return [
        group === "neutral" ? "3 placeholders" : "384 questions",
        v.n,
        "ms",
        ...[v.p50, v.p95, v.p99].map((a) => (v.n === 1 ? "—" : f(a))),
        f(v.total_ms),
      ];
    });
    for (const phase of ["fit", "apply"])
      for (const engine of engines) {
        const stats = prior.workers[phase + "-" + engine].groups[key + "-384"].clock;
        timingRows.push([
          (phase === "fit" ? "Estimate" : "Apply") + " · " + names[engine],
          stats.n,
          "µs",
          ...[stats.p50_ns, stats.p95_ns, stats.p99_ns, stats.sum_ns].map((x) =>
            d3.format(".3f")(x / 1000),
          ),
        ]);
      }
    table("bank-clock", ["Phase", "Samples", "Unit", "p50", "p95", "p99", "Timed total"], timingRows);
  }
  function draw() {
    referenceBank();
    orderChart();
    distribution();
    pie();
    timeline();
  }
  function profile() {
    heat();
    answers();
    distribution();
    comparison();
    timeline();
    timing();
  }
  function render([report, items, batches, reference]) {
    prior = reference;
    data = report;
    groups = d3.group(
      items.map((row) => ({
        ...row,
        margin: row.physical * (row.setting.startsWith("swap-") ? -1 : 1),
      })),
      (d) => d.setting,
    );
    times = d3.group(batches, (d) => d.stage + "-" + d.setting);
    if (groups.size !== 30 || items.length !== 11520 || times.size !== 120)
      throw Error("Study inputs are incomplete.");
    el("progress").hidden = true;
    el("ready").hidden = false;
    const controls = [
      "bank-model",
      "mapping",
      "trainer",
      "engine",
      "metric",
      "template",
      "method",
      "phase",
    ];
    const query = new URLSearchParams(location.search);
    for (const id of controls) {
      const value = query.get(id);
      if ([...el(id).options].some((o) => o.value === value)) el(id).value = value;
      el(id).addEventListener("change", () => {
        const url = new URL(location.href);
        for (const field of controls) url.searchParams.set(field, read(field));
        history.replaceState(null, "", url);
      });
    }
    overview();
    referenceBank();
    el("bank-model").onchange = referenceBank;
    orderChart();
    pie();
    profile();
    el("mapping").onchange = orderChart;
    el("metric").onchange = heat;
    for (const field of ["trainer", "engine", "template", "method"]) el(field).onchange = profile;
    el("phase").onchange = timing;
    let frame,
      previous = el("ready").clientWidth;
    new ResizeObserver(() => {
      if (previous === el("ready").clientWidth) return;
      previous = el("ready").clientWidth;
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(draw);
    }).observe(el("ready"));
    if (location.hash) document.getElementById(location.hash.slice(1))?.scrollIntoView();
  }
  async function load(file, study = "contextual-001") {
    const response = await fetch("studies/" + study + "/" + file);
    if (!response.ok) throw Error(file + " unavailable");
    if (file.endsWith(".jsonl"))
      return (await response.text())
        .trim()
        .split("\n")
        .map((v) => JSON.parse(v));
    return response.json();
  }
  Promise.all([
    load("report.json"),
    load("margins.jsonl"),
    load("timings.jsonl"),
    load("report.json", "prior-001"),
  ])
    .then(render)
    .catch((error) => {
      el("ready").hidden = true;
      el("progress").hidden = false;
      put(
        "progress",
        "Cannot load results. Serve docs over HTTP or use the public site. " + error.message,
      );
      console.error(error);
    });
})();
