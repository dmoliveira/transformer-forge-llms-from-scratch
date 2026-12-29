"use strict";
(() => {
  const create = (tag, t, klass = "") => {
    const n = document.createElement(tag);
    n.textContent = t;
    n.className = klass;
    return n;
  };
  const put = (id, t) => (el(id).textContent = t);
  const line = (id, t) => el(id).append(create("li", t));
  const say = (n, d = 3) => d3.format(",." + d + "f")(n);
  const change = (n, d = 3) => d3.format("+." + d + "f")(n);
  const truth = (i) => [true, false, true, false, false, true, false, true][i % 8];
  const all = ["parent", "dense", "lora", "body"],
    arms = all.slice(1),
    families = ["gpt1", "gpt2"];
  const titles = {
    parent: "Frozen",
    dense: "Dense Q/V",
    lora: "LoRA",
    body: "Body",
    gpt1: "GPT-1",
    gpt2: "GPT-2",
    in_range: "In range",
    larger: "Larger",
    training: "Training",
    classification: "Answering",
    scoring: "Scoring",
    generation: "Generation",
  };
  const palette = { parent: "#a7bccf", dense: "#78caff", lora: "#58e0c0", body: "#e5abff" };
  const sourceName = {
    tinystories: "TinyStories",
    wiki: "Wikipedia",
    books: "Books",
    edu: "FineWeb-Edu",
    gsm8k: "GSM8K",
    arc_easy: "ARC Easy",
    arc_hard: "ARC Hard",
    synlogic: "SynLogic",
    finemath: "FineMath",
    pg19: "PG-19",
    openmath: "OpenMath",
    openbooks: "Open books",
  };
  const directory = "studies/adapter-001/";
  const methodLegend = (box, keys = arms) =>
    box.replaceChildren(
      ...keys.map((k) => {
        const t = create("span", titles[k] || k);
        t.style.setProperty("--ink", palette[k]);
        return t;
      }),
    );
  const select = (id, key, txt = key) => el(id).add(new Option(txt, key));
  function practice() {
    const box = el("toy-grid"),
      answers = new Array(8).fill(true),
      buttons = [];
    for (const t of ["Goal", "14", "15", "17", "18"]) box.append(create("b", t));
    const update = () => {
      let correct = 0,
        pairs = 0;
      answers.forEach((v, i) => {
        const pass = v === truth(i);
        if (pass) correct++;
        if (i % 2 && pass && answers[i - 1] === truth(i - 1)) pairs++;
        const btn = buttons[i];
        btn.dataset.hit = String(pass);
        btn.textContent = (v ? "Yes" : "No") + (pass ? " ✓" : " ×");
        btn.setAttribute(
          "aria-label",
          "Is the sum " +
            (i % 2 ? "less" : "more") +
            " than " +
            [14, 15, 17, 18][i >> 1] +
            "? " +
            (v ? "Yes" : "No") +
            (pass ? ", correct" : ", incorrect") +
            ". Toggle answer.",
        );
      });
      put(
        "toy-score",
        correct + "/8 correct · " + pairs + "/4 pairs · " + (correct === 8 ? 1 : 0) + "/1 group",
      );
    };
    for (let dir = 0; dir < 2; dir++) {
      box.append(create("b", dir ? "Less" : "More"));
      for (let j = 0; j < 4; j++) {
        const i = j * 2 + dir,
          btn = create("button", "");
        btn.onclick = () => {
          answers[i] = !answers[i];
          update();
        };
        buttons[i] = btn;
        box.append(btn);
      }
    }
    el("all-yes").onclick = () => {
      answers.fill(true);
      update();
    };
    el("solve").onclick = () => {
      answers.forEach((_, i) => (answers[i] = truth(i)));
      update();
    };
    update();
  }
  practice();
  const bucket = (lines) => {
    const map = new Map();
    for (const row of lines.trim().split("\n")) {
      const r = JSON.parse(row);
      if (!map.has(r.run)) map.set(r.run, []);
      map.get(r.run).push(r);
    }
    return map;
  };
  function text(svg, x, y, value, anchor = "start", fill = "#dbe8f3", size = 12) {
    return svg
      .append("text")
      .attr("x", x)
      .attr("y", y)
      .attr("fill", fill)
      .style("font-size", size + "px")
      .attr("text-anchor", anchor)
      .text(value);
  }
  function bars(id, items, caption) {
    const { width, svg } = plot(id, items.length * 51 + 9, caption);
    const scale = d3
      .scaleLinear()
      .domain([0, d3.max(items, (d) => d.value) || 1])
      .range([0, width - 4]);
    for (const [i, v] of items.entries()) {
      const y = i * 51 + 16;
      text(svg, 1, y, v.label, "start", "#c8dce9", 12);
      text(svg, width - 1, y, v.formatted, "end", v.color, 12);
      for (const [w, ink] of [
        [width - 4, "#263c4f"],
        [scale(v.value), v.color],
      ]) {
        svg
          .append("rect")
          .attr("x", 1)
          .attr("y", y + 9)
          .attr("height", 10)
          .attr("width", w)
          .attr("rx", 4)
          .attr("fill", ink);
      }
    }
  }
  function intervals(d) {
    const unit = el("unit").value;
    const strict = unit === "groups";
    const items = families.flatMap((f) =>
      ["in_range", "larger"].map((bank) => {
        const values = orderChanges(d.summary[f].arms, bank, unit);
        return {
          label: titles[f] + " · " + titles[bank],
          ...(strict
            ? d.summary[f].lora_vs_dense[bank]
            : { lo: Math.min(...values), hi: Math.max(...values), delta: d3.mean(values) }),
          primary: d.summary[f].lora_vs_dense[bank],
          values,
        };
      }),
    );
    put(
      "unit-note",
      strict
        ? "Each point is the average change in complete-group success. The paired intervals collapse to zero because neither method solved a full group."
        : "The large dot marks the mean change in percentage points. Three smaller marks show orders 73, 137 and 211. The bar spans their range. These secondary checks are descriptive.",
    );
    const { width, svg } = plot(
      "interval",
      260,
      "LoRA minus dense Q/V in percentage points · " + el("unit").selectedOptions[0].textContent,
    );
    const extent = Math.max(
      0.05,
      d3.max(items, (r) => Math.max(Math.abs(r.lo), Math.abs(r.hi))),
    );
    const x = d3.scaleLinear([-extent, extent], [28, width - 28]).nice(4);
    const color = (r) => (r.label.includes("Larger") ? "#edb6ff" : "#68ebca");
    svg
      .append("g")
      .attr("transform", "translate(0,229)")
      .call(
        d3
          .axisBottom(x)
          .ticks(width < 400 ? 3 : 5)
          .tickFormat((v) => change(v * 100, 0)),
      )
      .attr("color", "#9ab4c8");
    svg
      .append("line")
      .attr("x1", x(0))
      .attr("x2", x(0))
      .attr("y1", 0)
      .attr("y2", 229)
      .attr("stroke", "#94a9c9")
      .attr("stroke-dasharray", "3,5");
    for (const [i, r] of items.entries()) {
      const y = i * 54 + 36;
      text(svg, 1, y - 18, r.label);
      text(
        svg,
        width - 2,
        y - 18,
        (r.delta === 0 ? "0.00" : change(100 * r.delta, 2)) + " pp",
        "end",
        color(r),
      );
      svg
        .append("line")
        .attr("x1", x(r.lo))
        .attr("x2", x(r.hi))
        .attr("y1", y)
        .attr("y2", y)
        .attr("stroke", color(r))
        .attr("stroke-width", 4);
      if (!strict)
        r.values.forEach((v, i) => {
          svg
            .append("circle")
            .attr("cx", x(v))
            .attr("cy", y + 7 * (i - 1))
            .attr("r", 3.8)
            .attr("fill", "#112434")
            .attr("stroke", color(r))
            .attr("stroke-width", 2)
            .append("title")
            .text("Order " + [73, 137, 211][i] + " · " + change(100 * v, 2) + " pp");
        });
      if (strict)
        for (const point of [r.lo, r.hi])
          svg
            .append("line")
            .attr("x1", x(point))
            .attr("x2", x(point))
            .attr("y1", y - 7)
            .attr("y2", y + 7)
            .attr("stroke", color(r))
            .attr("stroke-width", 2);
      svg
        .append("circle")
        .attr("cx", x(r.delta))
        .attr("cy", y)
        .attr("r", 6)
        .attr("stroke", "#0d1c28")
        .attr("stroke-width", 2)
        .attr("fill", color(r));
    }
    table(
      "orders",
      ["Family · bank", "Order 73", "137", "211", "Mean (pp)"],
      items.map((r) => [
        r.label,
        ...r.values.map((v) => change(100 * v, 2)),
        change(100 * r.delta, 2),
      ]),
    );
    table(
      "intervals",
      ["Family · bank", "Δ (pp)", "95% lower", "95% upper", "Better groups", "Worse", "Tied"],
      items
        .map(({ label, ...item }) => ({ label, ...item.primary }))
        .map((r) => [
          r.label,
          change(100 * r.delta, 2),
          change(100 * r.lo, 2),
          change(100 * r.hi, 2),
          r.improved,
          r.regressed,
          r.unchanged,
        ]),
    );
  }
  function learn(active, training) {
    const val = el("curve-type").value === "validation";
    const curves = arms.map((a) => {
      const rows = training.get(active(a));
      const trace = val ? rows.filter((r) => "val_loss" in r).map((r) => [r.step, r.val_loss]) : [];
      if (!val) {
        const steps = rows.filter((r) => "train_loss" in r);
        for (let i = 0; i < steps.length; i += 30)
          trace.push([i + 30, d3.mean(steps.slice(i, i + 30), (r) => r.train_loss)]);
      }
      return { a, trace };
    });
    const { width, svg } = plot(
      "curve",
      245,
      val ? "Validation loss by update" : "Training loss in 30-step blocks",
    );
    const x = d3.scaleLinear([0, 900], [41, width - 15]);
    const y = d3
      .scaleLinear(
        d3.extent(
          curves.flatMap((c) => c.trace),
          (p) => p[1],
        ),
        [210, 13],
      )
      .nice(5);
    svg
      .append("g")
      .attr("transform", "translate(0,210)")
      .call(d3.axisBottom(x).tickValues(width < 400 ? [0, 300, 600, 900] : d3.range(0, 901, 100)))
      .attr("color", "#a5bdd1");
    const axis = svg
      .append("g")
      .attr("transform", "translate(41,0)")
      .call(
        d3
          .axisLeft(y)
          .ticks(5)
          .tickSize(56 - width),
      )
      .attr("color", "#a5bdd1");
    axis.selectAll(".tick line").attr("stroke-opacity", 0.22);
    for (const { a, trace } of curves) {
      const layer = svg.append("g");
      layer
        .append("path")
        .attr(
          "d",
          d3
            .line()
            .x((p) => x(p[0]))
            .y((p) => y(p[1]))(trace),
        )
        .attr("fill", "none")
        .attr("stroke", palette[a])
        .attr("stroke-width", 2.5);
      layer
        .selectAll("circle")
        .data(trace)
        .join("circle")
        .attr("cx", (p) => x(p[0]))
        .attr("cy", (p) => y(p[1]))
        .attr("r", val ? 4 : 2.2)
        .attr("fill", palette[a])
        .append("title")
        .text((p) => titles[a] + " · step " + p[0] + " · " + say(p[1], 5));
    }
    put(
      "curve-note",
      val
        ? "Loss on all 256 validation decisions at step zero and every 100 updates. Lower is better."
        : "Each point averages 30 independent batch losses. The x-axis marks the end of the block.",
    );
  }
  function pairChart(margins) {
    const box = el("opposites");
    const keys = ["right", "same", "inverted"];
    const labels = ["Both correct", "Same answer", "Both wrong"];
    const counts = all.map((a) => pairBreakdown(margins[a]));
    box.replaceChildren();
    all.forEach((arm, i) => {
      const row = create("div", "", "contrast-row");
      row.append(create("strong", titles[arm]));
      const total = margins[arm].length / 2;
      const band = create("div", "", "contrast-band");
      band.setAttribute("aria-hidden", "true");
      const legend = create("div", "", "contrast-counts");
      keys.forEach((key, j) => {
        const n = counts[i][key];
        const part = create("span", "", "segment-" + key);
        part.style.flexBasis = (n / total) * 100 + "%";
        part.title = labels[j] + " · " + n + " / " + total;
        band.append(part);
        legend.append(create("span", n + " " + labels[j].toLowerCase(), "label-" + key));
      });
      row.append(band, legend);
      box.append(row);
    });
    const x = counts[2];
    put(
      "opposite-note",
      "On " +
        x.same +
        " of 128 pairs, LoRA answered both questions the same way. It said yes twice on " +
        x.bothYes +
        " pairs and no twice on " +
        x.bothNo +
        ". Each such pair gives one correct answer even when the model ignores the comparison word.",
    );
  }

  function answerTiles(margins, group) {
    const tileBox = el("tiles");
    tileBox.replaceChildren();
    for (const a of all) {
      const block = create("div", "", "tiles");
      tileBox.append(create("strong", titles[a]), block);
      for (let i = 0; i < 32; i++) {
        const points = d3.sum(margins[a].slice(i * 8, i * 8 + 8), (v, k) =>
          Number(v >= 0 === truth(k)),
        );
        const btn = create("button", points);
        const descr = titles[a] + " · group " + (i + 1) + " · " + points + " of 8";
        btn.title = descr;
        btn.setAttribute("aria-label", descr);
        btn.setAttribute("aria-pressed", String(group === i));
        btn.style.background =
          points === 8 ? "#62eac6" : d3.interpolateRgb("#152536", "#4e78a0")(points / 7);
        btn.style.color = points === 8 ? "#102c2c" : "white";
        btn.onclick = () => {
          el("group").value = i + 1;
          el("group").dispatchEvent(new Event("change"));
          el("tiles")
            .querySelectorAll(".tiles")
            [all.indexOf(a)].children[i].focus({ preventScroll: true });
        };
        block.append(btn);
      }
    }
    table(
      "decisions",
      ["Threshold", "Ask", "Correct", ...all.map((k) => titles[k])],
      d3.range(8).map((i) => {
        return [
          ["−2", "−1", "+1", "+2"][i >> 1],
          i % 2 ? "Less" : "More",
          truth(i) ? "Yes" : "No",
          ...all.map((k) => {
            const value = margins[k][group * 8 + i],
              guess = value >= 0;
            const passed = guess === truth(i);
            const cell = create(
              "span",
              (guess ? "Yes" : "No") + (passed ? " ✓" : " ×"),
              passed ? "good-choice" : "bad-choice",
            );
            cell.append(create("span", change(value, 3), "cell-margin"));
            return cell;
          }),
        ];
      }),
    );
    const collapsed = all
      .filter((k) => margins[k].every((v) => v >= 0 === margins[k][0] >= 0))
      .map((k) => titles[k]);
    put(
      "patterns",
      "Group " +
        (group + 1) +
        " · The number below each answer is its signed logit margin. " +
        (collapsed.length
          ? "Constant answer across this whole bank for " + collapsed.join(", ") + "."
          : "Each method used both answers at least once across the entire bank."),
    );
  }
  function heatmap(d, measured, sources, source) {
    const heat = el("heat");
    const delta = (a, s) =>
      d.scoring[measured(a)].sources[s].loss - d.scoring[measured("parent")].sources[s].loss;
    const scale = d3.max(sources.flatMap((s) => arms.map((a) => Math.abs(delta(a, s))))) || 1;
    heat.replaceChildren(...["Source", ...arms.map((a) => titles[a])].map((k) => create("b", k)));
    for (const s of sources) {
      const btn = create("button", sourceName[s] || s, "source-button");
      btn.setAttribute("aria-pressed", String(source === s));
      btn.onclick = () => {
        el("source").value = source === s ? "all" : s;
        el("source").dispatchEvent(new Event("change"));
        el("heat").querySelectorAll("button")[sources.indexOf(s)].focus({ preventScroll: true });
      };
      heat.append(btn);
      for (const a of arms) {
        const v = delta(a, s);
        const cell = create("span", change(v, 3));
        cell.style.background = d3.interpolateRgb(
          "#19293b",
          v <= 0 ? "#176b64" : "#9a4630",
        )(Math.sqrt(Math.abs(v) / scale));
        cell.style.color = "white";
        cell.title = titles[a] + " · " + sourceName[s] + " · " + change(v, 6);
        heat.append(cell);
      }
    }
  }
  function timePanel(d, measured, active) {
    const stages = Object.keys(d.totals);
    const slices = d3
      .pie()
      .sort(null)
      .value((k) => d.totals[k].wall_s)(stages);
    const { width, svg } = plot("donut", 216, "Worker wall time by phase");
    const radius = Math.min(103, width / 2 - 2);
    const inner = svg.append("g").attr("transform", "translate(" + width / 2 + ",108)");
    const ink = ["#65c8fe", "#ffb27d", "#69e5c9", "#d4aeff"];
    const arc = d3
      .arc()
      .innerRadius(radius * 0.73)
      .outerRadius(radius)
      .padAngle(0.013)
      .cornerRadius(4);
    inner
      .selectAll("path")
      .data(slices)
      .join("path")
      .attr("d", arc)
      .attr("fill", (_, i) => ink[i])
      .append("title")
      .text((r) => titles[r.data] + " · " + time(d.totals[r.data].wall_s));
    text(inner, 0, -5, time(d.total_worker_s), "middle", "#f1fbff", 14);
    text(inner, 0, 16, "worker time", "middle", "#adc4d8", 11);
    table(
      "breakdown",
      ["Phase", "Jobs", "Wall", "Process CPU", "Peak MiB"],
      stages.map((k, i) => {
        const name = create("span", titles[k]);
        name.style.color = ink[i];
        const r = d.totals[k];
        return [name, r.workers, time(r.wall_s), time(r.cpu_s), f(r.peak_rss_mib)];
      }),
    );
    const phase = el("phase").value;
    const train = ["training", "validation"].includes(phase);
    const items = (train ? arms : all).map((a) => {
      const top = train
        ? d.training[active(a)]
        : d[phase === "first_token" ? "generation" : phase][measured(a)];
      const info = phase === "validation" ? top.validation : top;
      const values = phase === "first_token" ? top.first_token : info.latency;
      return { a, top, info, values };
    });
    bars(
      "latency",
      items.map(({ a, values }) => ({
        label: titles[a] + " · p95",
        formatted: say(values.p95, 2) + " ms",
        value: values.p95,
        color: palette[a],
      })),
      "95th percentile duration by method",
    );
    table(
      "time-table",
      [
        "Method",
        "Batches",
        "p50 ms",
        "p95 ms",
        "p99 ms",
        "Tokens/s",
        "Timed s",
        "Job s",
        "Peak MiB",
      ],
      items.map(({ a, top, values, info }) => [
        titles[a],
        values.n,
        f(values.p50),
        f(values.p95),
        f(values.p99),
        phase === "first_token" ? "—" : count(info.tokens_per_s),
        say(values.total_ms / 1000, 3),
        f(top.wall_s),
        f(top.peak_rss_mib),
      ]),
    );
    put(
      "time-note",
      {
        training:
          "One update over 32 eight-token questions. Includes backpropagation and Adam, with the first state allocation included.",
        validation:
          "One full validation pass of 256 questions. Job time also includes all training updates and writes.",
        classification:
          "Each batch contains 32 scoring decisions. Rates use input tokens. Both banks contribute eight batches apiece.",
        scoring: "Each batch has 8 windows and 256 language targets.",
        generation:
          "Each batch takes 8 prompts and generates 16 tokens per prompt. Throughput counts output tokens.",
        first_token:
          "Time through the first token for each batch of eight prompts. Job time includes the rest of generation.",
      }[phase] +
        " Percentiles use the nearest rank. Batch counts can be too small to distinguish the tail from the maximum.",
    );
  }
  function overview(d) {
    const t = el("totals"),
      stages = Object.values(d.totals);
    for (const [name, value, note] of [
      ["Worker time", time(d.total_worker_s), time(d.total_cpu_s) + " process CPU"],
      ["Training steps", count(d.total_updates), "36 runs × 900 updates"],
      ["LoRA parameters", "2,048", "12.5% of dense Q/V"],
      ["Peak memory", f(d3.max(stages, (r) => r.peak_rss_mib)) + " MiB", "Highest sampled RSS"],
    ]) {
      const n = create("div", "");
      n.append(create("small", name), create("strong", value), create("small", note));
      t.append(n);
    }
    const effects = families.map((f) => d.summary[f].lora_vs_dense.in_range);
    const totalSolved = d3.sum(families, (f) => d.summary[f].arms.lora.mean.in_range_groups);
    put(
      "headline",
      totalSolved === 0
        ? "LoRA solved no complete in-range groups"
        : effects.every((r) => r.lo > 0)
          ? "LoRA solved more complete groups in both families"
          : effects.every((r) => r.hi < 0)
            ? "Both families lost complete groups with LoRA"
            : "A small update has a measurable trade-off",
    );
    for (const f of families) {
      const s = d.summary[f].arms,
        x = s.lora.mean,
        y = s.dense.mean;
      line(
        "highlights",
        titles[f] +
          " · LoRA averaged " +
          say(x.in_range_groups, 2) +
          " of 32 complete groups, compared with " +
          say(y.in_range_groups, 2) +
          " for dense Q/V and " +
          say(s.body.mean.in_range_groups, 2) +
          " for the body. Individual answer accuracy was " +
          pct(x.in_range_accuracy * 100) +
          " with LoRA.",
      );
      line(
        "highlights",
        titles[f] +
          " · LoRA solved " +
          say(x.larger_groups, 2) +
          " complete larger-addend groups. Its language loss changed by " +
          change(x.retention_delta, 5) +
          " nats per target from the frozen parent.",
      );
    }
    line(
      "highlights",
      "These means pair three batch orders. Python, Rust and repeated inference on identical weights serve as implementation checks. They add no independent training seeds.",
    );
    methodLegend(document.querySelector(".method-key"));
    table(
      "winners",
      ["Family", "Method", "Order", "Mean final validation loss"],
      families.flatMap((f) =>
        arms.map((a) => {
          const s = d.selection.selected[f][a];
          return [titles[f], titles[a], s.seed, say(s.loss, 6)];
        }),
      ),
    );
    put("settings", JSON.stringify(d.metadata, null, 2));
    const urls = {
      "report.json": "Full report",
      "training.csv": "Training",
      "training.jsonl": "Every update",
      "validation.csv": "Validation",
      "questions.csv": "Decision metrics",
      "questions.jsonl": "Margins",
      "contrasts.csv": "Paired gains and losses",
      "group-intervals.csv": "Intervals",
      "timing.csv": "Clocks",
      "retention.csv": "Language by source",
      "historical.csv": "Previous runs",
      "generation.csv": "Generation",
      "observations.jsonl": "Batch times",
      "outcomes.jsonl": "Output hashes",
      "scores.jsonl.gz": "Token losses · gzip",
      "references.csv": "Reused evaluations",
      "efficiency.json": "Efficiency",
    };
    for (const [path, label] of Object.entries(urls)) {
      const node = create("a", label + " ↓");
      node.href = directory + path;
      node.download = path;
      el("artifacts").append(node);
    }
  }
  async function load() {
    const [d, trace, questions, efficient] = await Promise.all([
      d3.json(directory + "report.json"),
      d3.text(directory + "training.jsonl"),
      d3.text(directory + "questions.jsonl"),
      d3.json(directory + "efficiency.json"),
    ]);
    const training = bucket(trace),
      choices = bucket(questions),
      cfg = d.metadata.settings;
    if (
      training.size !== 36 ||
      choices.size !== Object.keys(d.classification).length ||
      d.total_updates !== 32400
    )
      throw Error("Incomplete adaptation study");
    cfg.sources.forEach((s) => select("source", s, sourceName[s] || s));
    for (let i = 1; i <= 32; i++) select("group", i);
    el("ready").hidden = false;
    el("progress").hidden = true;
    overview(d);
    const refresh = () => {
      const [family, seed, trainer, engine, bank, group, source] = [
        "family",
        "seed",
        "trainer",
        "engine",
        "bank",
        "group",
        "source",
      ].map((k) => el(k).value);
      const active = (a, t = trainer) =>
        a === "parent" ? family + "-parent" : [family, seed, a, t].join("-");
      const identity = (a, t = trainer, e = engine) => active(a, t) + "-" + e;
      const measured = (a, t = trainer, e = engine) => d.aliases[identity(a, t, e)];
      const get = (a) => d.classification[measured(a)].banks[bank];
      const raw = (a) => choices.get(measured(a)).flatMap((r) => r.margins);
      const panelStart = bank === "larger" ? 256 : 0;
      const margins = Object.fromEntries(
        all.map((a) => [a, raw(a).slice(panelStart, panelStart + 256)]),
      );
      pairChart(margins);
      answerTiles(margins, Number(group) - 1);
      intervals(d);
      table(
        "scores",
        [
          "Method",
          "Whole /32",
          "Pairs /128",
          "Correct /256",
          "Accuracy",
          "More /128",
          "Less /128",
          "Yes",
          "Ties",
          "Loss",
          "Confidence",
          "Brier",
        ],
        all.map((a) => {
          const r = get(a);
          return [
            titles[a],
            r.groups,
            r.pairs,
            r.correct,
            pct(100 * r.accuracy),
            r.more,
            r.less,
            r.yes,
            r.ties,
            say(r.loss, 5),
            pct(100 * r.confidence),
            say(r.brier, 4),
          ];
        }),
      );
      const contrast =
        d.comparisons[["dense", identity("dense"), identity("lora")].join("/")].task[bank];
      put(
        "gains",
        "Compared with dense Q/V, LoRA gained " +
          contrast.groups.gained +
          " complete groups and lost " +
          contrast.groups.lost +
          ". Across individual decisions it gained " +
          contrast.answers.gained +
          " and lost " +
          contrast.answers.lost +
          ".",
      );
      learn(active, training);
      table(
        "training",
        [
          "Method",
          "Mean train",
          "Last 100",
          "Last update",
          "Final validation",
          "Whole /32",
          "Steps",
        ],
        arms.map((a) => {
          const r = d.training[active(a)];
          return [
            titles[a],
            say(r.avg_train_loss, 5),
            say(r.last100_train_loss, 5),
            say(r.final_loss, 5),
            say(r.validation_loss, 5),
            r.validation_curve.at(-1).groups,
            count(r.steps),
          ];
        }),
      );
      bars(
        "patches",
        arms.map((a) => {
          const r = d.training[active(a)];
          return {
            label: titles[a],
            value: r.patch_bytes,
            formatted: count(r.patch_bytes) + " bytes",
            color: palette[a],
          };
        }),
        "Serialized patch size in bytes",
      );
      table(
        "storage",
        [
          "Method",
          "Trainable",
          "Patch tensors",
          "Payload B",
          "Patch file B",
          "Adam state B",
          "Merged file B",
          "Training peak MiB",
        ],
        arms.map((a) => {
          const r = d.training[active(a)];
          return [
            titles[a],
            count(r.active),
            r.patch_tensors,
            count(r.patch_payload_bytes),
            count(r.patch_bytes),
            count(r.state_bytes),
            count(r.weight_bytes),
            f(r.peak_rss_mib),
          ];
        }),
      );
      const merged = d.training[active("lora")];
      put(
        "merge-note",
        "The rank-four patch needs the exact parent. Applying the patch again reproduced the merged model. Across " +
          count(merged.merge_values) +
          " logits, merging the live adapter changed the largest value by " +
          merged.merge_max.toExponential(2) +
          " at most. " +
          merged.merge_yes_no +
          " binary decisions and " +
          merged.merge_top1 +
          " unconstrained vocabulary predictions changed.",
      );
      heatmap(d, measured, cfg.sources, source);
      table(
        "language",
        [
          "Method",
          "Test loss",
          "Perplexity",
          "Top 1",
          "Top 5",
          "Targets",
          "Generated tokens",
          "Exact continuations",
        ],
        all.map((a) => {
          const k = measured(a);
          const sc = d.scoring[k],
            gen = d.generation[k];
          const r = source === "all" ? sc.aggregate : sc.sources[source];
          const g = source === "all" ? gen : gen.sources[source];
          return [
            titles[a],
            say(r.loss, 5),
            f(r.perplexity),
            pct(r.top1),
            pct(r.top5),
            count(r.tokens),
            count(g.output_tokens),
            g.exact_sequences + " / " + g.calls,
          ];
        }),
      );
      table(
        "history",
        ["Test loss change", "vs frozen", "vs dense Adam", "vs projected Adam"],
        arms.map((a) => {
          const r = d.retention[identity(a)];
          return [
            titles[a],
            ...["parent", "dense", "projected"].map((s) =>
              change(source === "all" ? r[s].loss_delta : r[s].sources[source], 5),
            ),
          ];
        }),
      );
      if (family === "gpt2") {
        const r =
          d.comparisons[
            [
              "arithmetic-002",
              "direct-" + seed + "-" + trainer,
              identity("body", trainer, trainer),
            ].join("/")
          ].task[bank];
        put(
          "last-task",
          "Previous arithmetic-002 → current body, evaluated in " +
            nameOf(trainer) +
            " on the same question order. Whole groups " +
            r.groups.previous +
            " → " +
            r.groups.current +
            " and correct answers " +
            r.answers.previous +
            " → " +
            r.answers.current +
            ".",
        );
      } else
        put(
          "last-task",
          "The older direct arithmetic study used GPT-2. Choose GPT-2 to compare the identical question banks.",
        );
      const agree = (a, scope) => {
        const comparing = scope === "engines";
        const u = comparing ? identity(a, trainer, "python") : identity(a, "python", engine);
        const v = comparing ? identity(a, trainer, "rust") : identity(a, "rust", engine);
        const r = d.comparisons[[scope, u, v].join("/")];
        const q = r.task[bank];
        return [
          titles[a],
          comparing ? "Engine" : "Trainer",
          comparing
            ? "Same weights"
            : count(d.training_pairs[[family, seed, a].join("-")].weights.values_changed) +
              " changed",
          r.same_evaluation ? "Shared" : "Two runs",
          q.answers.gained + q.answers.lost,
          q.max_abs_margin.toExponential(2),
          r.language.max_loss_abs.toExponential(2),
          r.language.generated_changed_rows,
        ];
      };
      table(
        "parity",
        [
          "Method",
          "Change",
          "Parameters",
          "Evaluation",
          "Flips",
          "Max |Δ margin|",
          "Max |Δ LM loss|",
          "Greedy changes",
        ],
        all.flatMap((a) =>
          a === "parent" ? [agree(a, "engines")] : [agree(a, "trainers"), agree(a, "engines")],
        ),
      );
      const u = identity("lora"),
        v = measured("lora");
      put(
        "dedup",
        "Each trainer has a separate training log. " +
          Object.keys(d.aliases).length +
          " model and engine combinations map to " +
          choices.size +
          " measured evaluations per phase. " +
          (u === v
            ? "The selected LoRA file has a direct measurement."
            : "The selected LoRA file is byte-identical to " +
              v +
              ". Its evaluation is counted once."),
      );
      const check =
        efficient.results[["dense", identity("dense"), identity("lora")].join("/")][bank];
      put(
        "efficiency",
        "LoRA vs dense Q/V · " +
          check.extra_turns +
          " extra passes. " +
          check.lost +
          " previously correct decisions became wrong. The matched-task check flags even a single lost answer.",
      );
      timePanel(d, measured, active);
    };
    connectStudyControls(
      [
        "family",
        "seed",
        "trainer",
        "engine",
        "bank",
        "group",
        "curve-type",
        "phase",
        "source",
        "unit",
      ],
      refresh,
    );
    let width = el("ready").clientWidth;
    new ResizeObserver(() => {
      if (width !== el("ready").clientWidth) {
        width = el("ready").clientWidth;
        refresh();
      }
    }).observe(el("ready"));
  }
  load().catch((error) => {
    el("ready").hidden = true;
    el("progress").hidden = false;
    put(
      "progress",
      "The paired report could not be read. Reload the page or download the records from the repository.",
    );
    console.error(error);
  });
})();
