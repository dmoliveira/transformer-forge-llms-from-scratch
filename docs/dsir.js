"use strict";
(() => {
  const labels = {
    parent: "Parent",
    previous: "BPE-dropout",
    uniform: "Uniform",
    dsir: "DSIR",
    softened: "Softened",
  };
  const sources = {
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
  const tones = {
    uniform: "#83cdfc",
    dsir: "#ffae70",
    softened: "#bba1ff",
    previous: "#7ec5bd",
    parent: "#9aaec3",
  };
  const familyName = (id) => (id === "gpt1" ? "GPT-1" : "GPT-2");
  const format = d3.format(".4f"),
    change = d3.format("+.4f"),
    short = d3.format(".3f");
  const mean = (values) => d3.mean(values),
    v = (id) => el(id).value,
    text = (id, s) => {
      el(id).textContent = s;
    };
  const armList = ["uniform", "dsir", "softened"],
    axes = ["parent", "previous", ...armList];
  let data, cfg, efficiency;
  const parts = (tag, content, cls = "") => {
    const n = document.createElement(tag);
    n.textContent = content;
    n.className = cls;
    return n;
  };
  const legend = (id) => el(id).replaceChildren(...armList.map((a) => parts("span", labels[a], a)));
  const familyKeys = ["gpt1", "gpt2"];
  const clock = (s) => (s < 60 ? f(s) + " s" : time(s));
  const per = (val) => d3.format(".1%")(val);
  function chartCopy(svg, x, y, value, fill = "#dce9f1", anchor = "start") {
    return svg
      .append("text")
      .attr("x", x)
      .attr("y", y)
      .attr("text-anchor", anchor)
      .attr("fill", fill)
      .text(value);
  }
  function setOptions(id, choices, selected) {
    for (const [value, label] of Object.entries(choices)) el(id).add(new Option(label, value));
    if (selected !== undefined) el(id).value = String(selected);
  }
  function hero() {
    const example = data.metadata.selector[v("example")].policies;
    const box = el("chance");
    box.replaceChildren();
    for (const arm of armList) {
      const value = example[arm].top_ten_mass;
      const head = parts("div", "", "draw-value");
      head.append(parts("strong", labels[arm], arm), parts("strong", d3.format(".2%")(value)));
      const strip = parts("div", "", "chance-strip");
      strip.setAttribute("aria-hidden", "true");
      for (let i = 0; i < 32; i++) {
        const item = parts("i", "");
        item.style.setProperty("--tone", tones[arm]);
        item.style.setProperty("--amount", 100 * Math.max(0, Math.min(1, value * 32 - i)) + "%");
        item.style.setProperty("--delay", i * 6 + "ms");
        strip.append(item);
      }
      box.append(head, strip);
    }
  }
  function overview() {
    const m = data.metadata,
      stat = data.summary;
    const cards = [
      [clock(data.total_worker_s), "Total worker time", "Training through generation"],
      [count(data.total_updates), "Optimizer updates", "48 runs × 192 updates"],
      [
        count(m.plans["73-dsir"].supervised_targets),
        "Targets per training run",
        "128 documents × 12 sources",
      ],
      [count(m.evaluation.test.targets), "Test targets per scorer", "576 windows × 32 targets"],
    ];
    el("totals").replaceChildren(
      ...cards.map(([n, title, note]) => {
        const div = parts("div", "");
        div.append(parts("small", title), parts("strong", n), parts("small", note));
        return div;
      }),
    );
    const both = (key) => familyKeys.map((k) => stat[k].contrasts[key]);
    function effects(key) {
      return both(key)
        .map((r, i) => familyName(familyKeys[i]) + " " + change(r.loss))
        .join(" and ");
    }
    const averages = (arm) =>
      mean(
        cfg.selection_seeds.flatMap((seed) =>
          cfg.sources.map((s) => m.plans[seed + "-" + arm].exposure[s].diagnostic_kl),
        ),
      );
    const claims = [
      "On the separate educational sample, average feature distance went from " +
        format(averages("uniform")) +
        " with uniform sampling to " +
        format(averages("dsir")) +
        " with DSIR. Smaller means a closer match.",
      "Compared with uniform sampling, DSIR changed mean test loss by " +
        effects("dsir_vs_uniform") +
        " nats per token. " +
        both("dsir_vs_uniform")
          .map((r, i) => familyName(familyKeys[i]) + " improved on " + r.seeds_improved + " of 4 seeds")
          .join(". ") +
        ".",
      "On FineWeb-Edu itself, the loss changes were " +
        both("dsir_vs_uniform").map((r) => change(r.sources.edu)).join(" and ") +
        " for GPT-1 and GPT-2. SynLogic had the largest increases, " +
        both("dsir_vs_uniform").map((r) => change(r.sources.synlogic)).join(" and ") +
        ". These losses measure next-token prediction on the task text.",
      "Softening the weights changed loss by " +
        effects("softened_vs_dsir") +
        " versus raw DSIR. Relative to uniform, the changes were " +
        effects("softened_vs_uniform") +
        ".",
      "Against the previous BPE-dropout checkpoints the DSIR differences were " +
        effects("dsir_vs_previous") +
        ". This historical comparison also changes the training mix, token budget and optimizer schedule.",
    ];
    el("highlights").replaceChildren(...claims.map((s) => parts("li", s)));
    table(
      "means",
      ["Family", "Method", "Test loss ↓", "Original four ↓", "Worst loss ↓", "Top-1 ↑", "Top-5 ↑"],
      familyKeys.flatMap((k) =>
        axes.map((arm) => {
          const x = stat[k].policies[arm];
          return [
            familyName(k),
            labels[arm],
            format(x.loss),
            format(x.original_four_loss),
            format(x.worst_loss),
            pct(x.top1),
            pct(x.top5),
          ];
        }),
      ),
    );
    table(
      "pool",
      [
        "Source",
        "Available tokens",
        "Complete records",
        "Flagged records",
        "Fit",
        "Candidates",
        "Drawn",
        "Training targets",
      ],
      cfg.sources.map((s) => {
        const r = m.pool[s];
        return [
          sources[s],
          count(r.available_tokens),
          count(r.complete_records),
          count(r.flagged_records),
          r.counts.fit,
          r.counts.candidates,
          128,
          "4,096",
        ];
      }),
    );
    legend("selector-legend");
    legend("trace-legend");
    text(
      "network",
      familyKeys
        .map((k) => {
          const r = m.models[k];
          return (
            familyName(k) +
            " Mini has " +
            count(r.parameters) +
            " parameters and " +
            count(r.weight_bytes) +
            " bytes of weights."
          );
        })
        .join(" ") +
        " Both use two blocks, four attention heads, width 64 and a 32-token context. GPT-2 uses rotary positions and pre-normalization.",
    );
    table(
      "selection-table",
      ["Model", ...cfg.selection_seeds.map((s) => "Seed " + s), "Selected"],
      familyKeys.map((k) => {
        const r = data.selection.selected[k];
        return [familyName(k), ...cfg.selection_seeds.map((s) => format(r.candidate_loss[s])), r.seed];
      }),
    );
    const dirs = familyKeys.flatMap((k) =>
      engines.map((tr) => "runs/dsir-001/" + k + "-" + data.selection.selected[k].seed + "-dsir-" + tr),
    );
    text(
      "command",
      "source .venv-gpt/bin/activate\nsource rust/env.sh\npython -m gpt.playground " +
        dirs.join(" \\\n  "),
    );
    text(
      "configuration",
      JSON.stringify(
        {
          settings: cfg,
          networks: m.models,
          optimizer: m.optimizer,
          timing: m.timing,
          processor: m.processor,
          system: m.system,
          os_version: m.os_version,
          python: m.python,
          torch: m.torch,
          numpy: m.numpy,
          psutil: m.psutil,
          rust: m.rust,
          rust_binary: m.rust_binary,
          tokenizer: m.tokenizer,
          revision: m.git_revision,
          screen: m.screen.checks,
        },
        null,
        2,
      ),
    );
    const checks = Object.values(efficiency.results);
    const lostCoverage = checks.filter((r) => r.lost > 0);
    text(
      "efficiency-note",
      checks.length +
        " comparisons examine the final prediction in each of 576 windows. In " +
        lostCoverage.length +
        ", the candidate missed at least one answer its baseline got right. In " +
        lostCoverage.filter((r) => r.gained >= r.lost).length +
        " of those, it also gained at least as many correct answers elsewhere. " +
        checks.filter((r) => r.extra_turns > 0).length +
        " comparisons needed extra model calls. Both sides used a single pass per window.",
    );
    const info = data.logits;
    const diagnostics = Object.entries(info.pairs)
      .filter(([key]) => key.endsWith("-runtimes"))
      .map(([, r]) => r);
    text(
      "logit-scope",
      "For each of the " +
        count(diagnostics.length) +
        " newly trained checkpoints, both engines scored the first TinyStories validation window. We compared all " +
        count(info.vocab_size) +
        " predictions at each of " +
        info.context +
        " positions. Changing only the engine altered " +
        count(d3.sum(diagnostics, (d) => d.nonidentical)) +
        " of " +
        count(d3.sum(diagnostics, (d) => d.count)) +
        " scores.",
    );
    const diffs = Object.entries(data.comparisons)
      .filter(([k]) => k.endsWith("-runtimes"))
      .map(([, r]) => r);
    text(
      "parity-heading",
      "Across " +
        diffs.length +
        " fixed checkpoints, switching inference engines changed " +
        count(d3.sum(diffs, (r) => r.top1_changed)) +
        " of " +
        count(d3.sum(diffs, (r) => r.targets)) +
        " top-1 predictions and " +
        count(d3.sum(diffs, (r) => r.generated_changed_rows)) +
        " of " +
        count(diffs.length * m.evaluation.test.rows) +
        " greedy sequences. Use the table to separate training and inference differences.",
    );
  }
  function comparison() {
    const code = v("contrast"),
      profiles = familyKeys.map((k) => data.summary[k].contrasts[code]);
    const historical = /previous|parent/.test(code);
    text(
      "contrast-note",
      historical
        ? "Historical reference. The same fixed baseline is used for all four seeds."
        : "Matched training budget, parent, source slots and evaluation inputs.",
    );
    const peak = d3.max(profiles, (p) => d3.max(Object.values(p.sources).map(Math.abs))) || 1;
    const heat = el("heat");
    heat.replaceChildren(parts("span", "Dataset"), parts("em", "GPT-1"), parts("em", "GPT-2"));
    for (const [i, s] of [...cfg.sources, "mean"].entries()) {
      heat.append(parts("span", s === "mean" ? "All 12" : sources[s], s === "mean" ? "mean" : ""));
      for (const profile of profiles) {
        const x = s === "mean" ? profile.loss : profile.sources[s];
        const box = parts("b", change(x), s === "mean" ? "mean" : "");
        box.style.background = d3.interpolateRgb(
          "#1c2d41",
          x < 0 ? "#136454" : "#893e27",
        )(Math.sqrt(Math.abs(x) / peak));
        box.style.setProperty("--delay", i * 12 + "ms");
        heat.append(box);
      }
    }
    const spread = el("breadth");
    spread.replaceChildren();
    profiles.forEach((r, i) => {
      const block = parts("div", ""),
        head = parts("div", "", "spread");
      head.append(
        parts("strong", familyName(familyKeys[i])),
        parts("span", r.sources_improved + " / 12 lower"),
      );
      const bands = parts("div", "", "small-multiples");
      bands.setAttribute("aria-hidden", "true");
      for (const s of cfg.sources) {
        const bar = parts("i", "", r.sources[s] < 0 ? "won" : "");
        bar.title = sources[s] + " " + change(r.sources[s]);
        bands.append(bar);
      }
      const info = parts("div", "", "spread");
      info.append(
        parts("span", "Original four " + change(r.original_four_loss)),
        parts("span", "Worst " + change(r.worst_loss)),
      );
      block.append(head, bands, info);
      spread.append(block);
    });
    const { svg, width: w } = plot(
      "seed-chart",
      239,
      "Test loss difference for each of four seeds in GPT-1 and GPT-2",
    );
    const vals = profiles.flatMap((r) => Object.values(r.seeds));
    const x = d3
      .scaleLinear()
      .domain([Math.min(0, d3.min(vals)), Math.max(0, d3.max(vals))])
      .nice(4)
      .range([44, w - 57]);
    svg
      .append("line")
      .attr("x1", x(0))
      .attr("x2", x(0))
      .attr("y1", 13)
      .attr("y2", 229)
      .attr("stroke", "#7791a2")
      .attr("stroke-dasharray", "3 4");
    profiles.forEach((r, i) => {
      const start = i * 117;
      chartCopy(svg, 0, start + 15, familyName(familyKeys[i]), "#bbcee2").attr("font-weight", "bold");
      cfg.selection_seeds.forEach((seed, j) => {
        const val = r.seeds[seed],
          y = start + 35 + j * 24,
          c = val < 0 ? "#55dfc3" : "#ffa581";
        chartCopy(svg, 0, y + 4, seed, "#b3c6d8");
        svg
          .append("line")
          .attr("x1", x(0))
          .attr("x2", x(val))
          .attr("y1", y)
          .attr("y2", y)
          .attr("stroke", c)
          .attr("stroke-width", 2);
        svg.append("circle").attr("cx", x(val)).attr("cy", y).attr("r", 4.4).attr("fill", c);
        chartCopy(svg, w, y + 4, change(val), c, "end");
      });
    });
  }
  function selectorChart() {
    const kind = v("measure");
    const explanation = {
      diagnostic_kl:
        "KL divergence in nats compares hashed feature frequencies with an independent sample of 512 FineWeb-Edu training documents. Lower means a closer match. The test loss chart measures how well the resulting models predict tokens.",
      initial_ess:
        "The effective count is one divided by the sum of squared first-draw probabilities. A value near one means most initial weight rests on one document. All methods still select 128 different documents.",
      unique_bigrams:
        "Each selected set contains 4,096 adjacent pairs of GPT tokens. These counts measure distinct pairs before hashing. Higher means more different pairs occurred.",
      repeated_bigram_share:
        "The share of adjacent token pairs beyond their first occurrence in a selection. Repetition can reflect common language or useful structure as well as redundancy.",
    };
    text(
      "selection-explainer",
      explanation[kind] + " Values are averaged over four seeds. Each source has the same quota.",
    );
    const value = (s, a) =>
      kind === "initial_ess"
        ? data.metadata.selector[s].policies[a][kind]
        : mean(cfg.selection_seeds.map((seed) => data.metadata.plans[seed + "-" + a].exposure[s][kind]));
    const fmt =
      kind === "initial_ess"
        ? d3.format(".2f")
        : kind === "unique_bigrams"
          ? count
          : kind === "repeated_bigram_share"
            ? per
            : short;
    const { svg, width: w } = plot(
      "selector-chart",
      12 * (el("selector-chart").clientWidth < 600 ? 65 : 42) + 42,
      explanation[kind],
    );
    const mobile = w < 600,
      step = mobile ? 65 : 42;
    const vals = cfg.sources.flatMap((s) => armList.map((a) => value(s, a)));
    const x = d3
      .scaleLinear()
      .domain([0, d3.max(vals)])
      .nice(4)
      .range(mobile ? [14, w - 20] : [116, w - 189]);
    svg
      .append("g")
      .attr("transform", "translate(0,22)")
      .call(
        d3
          .axisTop(x)
          .ticks(mobile ? 3 : 5)
          .tickFormat(kind === "repeated_bigram_share" ? per : null)
          .tickSize(-step * 12),
      );
    cfg.sources.forEach((s, i) => {
      const y = i * step + 43;
      chartCopy(svg, 0, y + 4, sources[s]).attr("font-size", mobile ? 11 : 12);
      armList.forEach((a, j) => {
        const n = value(s, a),
          c = tones[a];
        chartCopy(svg, w - (2 - j) * (mobile ? 44 : 57), y + 4, fmt(n), c, "end").attr(
          "font-size",
          mobile ? 10 : 12,
        );
        const base = y + (mobile ? 20 : -7) + 7 * j;
        svg
          .append("rect")
          .attr("class", "draw-bar")
          .attr("x", x(0))
          .attr("y", base)
          .attr("rx", 2)
          .attr("width", Math.max(0.8, x(n) - x(0)))
          .attr("height", 4)
          .attr("fill", c)
          .append("title")
          .text(sources[s] + " · " + labels[a] + " · " + fmt(n));
      });
    });
  }
  function modelKey(arm, trainer = v("trainer")) {
    const family = v("family");
    if (arm === "parent") return family + "-parent";
    if (arm === "previous") return family + "-previous-" + trainer;
    return [family, v("seed"), arm, trainer].join("-");
  }
  const runKey = (arm, trainer, engine = v("engine")) => modelKey(arm, trainer) + "-" + engine;
  const scoped = (row, global = false) =>
    global || v("source") === "all" ? row : row.sources[v("source")];
  const resultFor = (key) =>
    v("source") === "all" ? data.scoring[key].aggregate : data.scoring[key].sources[v("source")];
  function scores() {
    const metric = v("metric"),
      results = axes.map((a) => resultFor(runKey(a))),
      best = metric === "top1" || metric === "top5";
    const formatValue = best ? pct : metric === "perplexity" ? f : format;
    const label =
      el("metric").selectedOptions[0].textContent +
      (best ? " · higher is better" : " · lower is better");
    text("metric-title", label);
    text(
      "context",
      familyName(v("family")) +
        " Mini · " +
        nameOf(v("trainer")) +
        " training → " +
        nameOf(v("engine")) +
        " inference · seed " +
        v("seed") +
        " · " +
        count(results[0].tokens) +
        " test targets from " +
        el("source").selectedOptions[0].textContent +
        ". The parent and previous checkpoint stay fixed across seeds.",
    );
    const { svg, width: w } = plot("metric-chart", 203, label);
    const left = 96,
      right = w - 59,
      scale = d3
        .scaleLinear()
        .domain([0, d3.max(results, (r) => r[metric]) || 1])
        .range([left, right]);
    axes.forEach((a, i) => {
      const top = i * 39 + 6,
        val = results[i][metric];
      chartCopy(svg, 0, top + 18, labels[a], tones[a]);
      svg
        .append("rect")
        .attr("x", left)
        .attr("y", top)
        .attr("height", 25)
        .attr("rx", 4)
        .attr("width", right - left)
        .attr("fill", "#1d3143");
      svg
        .append("rect")
        .attr("class", "draw-bar")
        .attr("x", left)
        .attr("y", top)
        .attr("height", 25)
        .attr("rx", 4)
        .attr("width", scale(val) - left)
        .attr("fill", tones[a]);
      chartCopy(svg, w, top + 17, formatValue(val), "#dce9f1", "end");
    });
    table(
      "quality-table",
      [
        "Method",
        "Loss",
        "Perplexity",
        "Top-1",
        "Top-5",
        "Correct first choices",
        "Position matches",
        "Exact sequences",
      ],
      axes.map((a, i) => {
        const r = results[i],
          g = scoped(data.generation[runKey(a)]);
        return [
          labels[a],
          format(r.loss),
          f(r.perplexity),
          pct(r.top1),
          pct(r.top5),
          count(r.hits1),
          count(g.matched_positions) + " / " + count(g.output_tokens),
          g.exact_sequences + " / " + g.calls,
        ];
      }),
    );
  }
  function learning() {
    const train = v("trace") === "training";
    const traces = armList.map((a) => {
      const r = data.training[modelKey(a)];
      return train ? r.training_curve : r.validation.map((z) => ({ step: z.step, loss: z.val_loss }));
    });
    text(
      "trace-note",
      train
        ? "Non-overlapping blocks of 25 training updates. The last block contains 17 updates. Different samples can differ in difficulty."
        : "The same 192 validation windows are scored at step zero and after every 32 updates during training. The 12 sources have equal weight.",
    );
    const { svg, width: w } = plot(
      "learning",
      258,
      train ? "Mean training loss per block" : "Validation loss by update",
    );
    const x = d3
      .scaleLinear()
      .domain([0, cfg.steps])
      .range([42, w - 13]);
    const y = d3
      .scaleLinear()
      .domain(d3.extent(traces.flat(), (n) => n.loss))
      .nice(5)
      .range([211, 12]);
    svg
      .append("g")
      .attr("transform", "translate(42,0)")
      .call(
        d3
          .axisLeft(y)
          .ticks(5)
          .tickSize(55 - w)
          .tickPadding(6),
      );
    svg
      .append("g")
      .attr("transform", "translate(0,211)")
      .call(d3.axisBottom(x).tickValues(w < 440 ? [0, 64, 128, 192] : d3.range(0, 193, 32)));
    chartCopy(svg, w / 2, 253, "Optimizer update", "#adbecd", "middle");
    const line = d3
      .line()
      .x((r) => x(r.step))
      .y((r) => y(r.loss));
    traces.forEach((trace, i) => {
      const color = tones[armList[i]];
      svg
        .append("path")
        .attr("d", line(trace))
        .attr("stroke", color)
        .attr("fill", "none")
        .attr("stroke-width", 2.2)
        .attr("stroke-linejoin", "round")
        .attr("stroke-dasharray", [null, "7 4", "2 3"][i]);
      for (const r of trace)
        svg
          .append("circle")
          .attr("cx", x(r.step))
          .attr("cy", y(r.loss))
          .attr("r", 3.4)
          .attr("fill", color)
          .append("title")
          .text(labels[armList[i]] + " · " + r.step + " updates · " + format(r.loss));
    });
    table(
      "train-table",
      [
        "Method",
        "Mean train",
        "Final 25",
        "Final validation",
        "Test · all",
        "Wall",
        "CPU",
        "Peak RSS",
        "Targets/s",
      ],
      armList.map((a) => {
        const r = data.training[modelKey(a)];
        return [
          labels[a],
          format(r.mean_loss),
          format(r.last_25),
          format(r.validation.at(-1).val_loss),
          format(data.scoring[runKey(a)].aggregate.loss),
          clock(r.wall_s),
          clock(r.cpu_s),
          f(r.peak_rss_mib) + " MiB",
          count(r.targets_per_s),
        ];
      }),
    );
  }
  function parity() {
    const basis = v("pair");
    const alts = basis === "uniform" ? ["dsir", "softened"] : armList;
    const pairs = alts.map((a) => {
      let k;
      if (basis === "runtimes") k = modelKey(a) + "-runtimes";
      else if (basis === "trainers") k = runKey(a, "python") + "-trainers";
      else k = runKey(a) + "-vs-" + basis;
      const p = data.comparisons[k];
      return [
        labels[a],
        d3.format("+.2e")(p.loss_delta),
        count(p.lost),
        count(p.gained),
        count(p.top1_changed),
        count(p.top5_order_changed),
        count(p.generated_changed_rows) + " / 576",
        d3.format(".2e")(p.max_loss_abs),
      ];
    });
    table(
      "pair-table",
      [
        "New method",
        "Δ loss",
        "Lost top-1",
        "Gained top-1",
        "Changed first",
        "Changed top 5",
        "Changed outputs",
        "Max |Δ loss|",
      ],
      pairs,
    );
    const notes = {
      trainers: "Switch the trainer while keeping " + nameOf(v("engine")) + " inference fixed.",
      runtimes:
        "Switch inference engines while keeping the same " + nameOf(v("trainer")) + "-trained weights.",
      previous:
        "Both checkpoints use the same trainer and inference engine but training recipes differ.",
      parent:
        "Both checkpoints use the same inference engine. Each family starts from a single Python parent.",
      uniform: "The same seed and source slots are used for every policy.",
    };
    text(
      "direction",
      notes[basis] +
        " All 18,432 test positions and 576 prompts are included. Changes to the top five include reordering.",
    );
    const byEngine = v("engine"),
      byTrainer = v("trainer");
    text(
      "logit-note",
      "Each row uses the selected model and seed. The inference rows fix " +
        nameOf(byTrainer) +
        " weights. The training rows fix " +
        nameOf(byEngine) +
        " inference. This separate check took " +
        clock(data.logits.wall_s) +
        " for " +
        data.logits.forward_calls +
        " extra forward passes. It is excluded from selection, test scores and benchmark times.",
    );
    table(
      "logit-table",
      ["Method", "Change", "Different scores", "Max |Δ logit|", "Mean |Δ logit|", "Top-1 changes"],
      armList.flatMap((a) =>
        [
          [modelKey(a) + "-runtimes", "Inference"],
          [runKey(a, "python") + "-trainers", "Training"],
        ].map(([key, change]) => {
          const p = data.logits.pairs[key];
          return [
            labels[a],
            change,
            count(p.nonidentical) + " / " + count(p.count),
            d3.format(".2e")(p.max_abs),
            d3.format(".2e")(p.mean_abs),
            p.top1_changed + " / 32",
          ];
        }),
      ),
    );
    table(
      "weights-table",
      [
        "Python vs Rust",
        "Changed tensors",
        "Max |Δ weight|",
        "Max |Δ train loss|",
        "Final |Δ validation|",
      ],
      armList.map((a) => {
        const p = data.training_pairs[[v("family"), v("seed"), a].join("-")];
        return [
          labels[a],
          p.tensors_changed + " / " + p.tensors,
          ...[p.max_weight_abs, p.max_update_loss_abs, p.final_validation_abs].map(d3.format(".2e")),
        ];
      }),
    );
  }
  function totalsChart() {
    const { svg, width: w } = plot("phase-donut", 212, "Total worker wall time split by phase");
    const phases = {
      training: "Train",
      validation: "Validate",
      scoring: "Test",
      generation: "Generate",
    };
    const entries = Object.entries(data.totals),
      palette = ["#ffae70", "#bba1ff", "#83cdfc", "#55dfc3"];
    const pie = d3
      .pie()
      .sort(null)
      .value((d) => d[1].wall_s)
      .padAngle(0.018);
    const arc = d3.arc().innerRadius(69).outerRadius(97).cornerRadius(3);
    svg
      .append("g")
      .attr("transform", "translate(" + w / 2 + ",106)")
      .selectAll("path")
      .data(pie(entries))
      .join("path")
      .attr("fill", (d, i) => palette[i])
      .attr("d", arc)
      .append("title")
      .text((d) => phases[d.data[0]] + " · " + clock(d.value));
    chartCopy(svg, w / 2, 106, clock(data.total_worker_s), "#edf7ff", "middle")
      .attr("font-size", 18)
      .attr("font-weight", 690);
    chartCopy(svg, w / 2, 125, "worker time", "#adc2d5", "middle");
    el("phase-legend").replaceChildren(
      ...entries.map(([key, r], i) => {
        const line = parts("div", "", "phase-line"),
          label = parts("span", ""),
          chip = parts("i", "");
        chip.style.background = palette[i];
        label.append(chip, phases[key] + " × " + r.workers);
        line.append(label, parts("span", clock(r.wall_s) + " · " + per(r.wall_s / data.total_worker_s)));
        return line;
      }),
    );
  }
  function timings() {
    const phase = v("phase"),
      train = phase === "training",
      valid = phase === "validation",
      first = phase === "first",
      pool = first ? "generation" : phase;
    const names = train || valid ? armList : axes;
    const vals = names.map((a) => {
      const info = data[pool][train ? modelKey(a) : runKey(a)];
      const local = scoped(info, train || valid),
        lat = first ? local.first_token : local.latency;
      return { a, info, lat, local };
    });
    const { svg, width: w } = plot(
      "latency",
      names.length * 38 + 49,
      "Median and upper-tail batch times in milliseconds",
    );
    const x = d3
      .scaleLinear()
      .domain([0, d3.max(vals, (r) => r.lat.p99)])
      .nice(4)
      .range([94, w - 16]);
    svg
      .append("g")
      .attr("transform", "translate(0,23)")
      .call(
        d3
          .axisTop(x)
          .ticks(w < 380 ? 3 : 5)
          .tickSize(-names.length * 38),
      );
    vals.forEach(({ a, lat }, i) => {
      const y = i * 38 + 45;
      chartCopy(svg, 0, y + 4, labels[a], tones[a]);
      svg
        .append("line")
        .attr("x1", x(lat.p50))
        .attr("x2", x(lat.p99))
        .attr("y1", y)
        .attr("y2", y)
        .attr("stroke", "#91a5be")
        .attr("stroke-width", 3);
      svg
        .append("line")
        .attr("x1", x(lat.p99))
        .attr("x2", x(lat.p99))
        .attr("y1", y - 10)
        .attr("y2", y + 10)
        .attr("stroke", tones.softened)
        .attr("stroke-width", 3);
      svg.append("circle").attr("cx", x(lat.p50)).attr("cy", y).attr("r", 5).attr("fill", tones.uniform);
      svg
        .append("path")
        .attr("transform", "translate(" + x(lat.p95) + "," + y + ")")
        .attr("d", d3.symbol().type(d3.symbolDiamond).size(56)())
        .attr("fill", tones.dsir);
    });
    table(
      "speed-table",
      [
        "Method",
        "Samples",
        "p50 ms",
        "p95 ms",
        "p99 ms",
        train ? "Targets/s" : "Tokens/s",
        "Wall",
        "CPU",
        "RSS MiB",
      ],
      vals.map(({ a, info, lat, local }) => [
        labels[a],
        lat.n,
        short(lat.p50),
        short(lat.p95),
        short(lat.p99),
        first ? "—" : count(train ? info.targets_per_s : local.tokens_per_s),
        clock(info.wall_s),
        clock(info.cpu_s),
        f(info.peak_rss_mib),
      ]),
    );
    const scope = train
      ? "All training updates. Training wall time includes periodic validation."
      : valid
        ? "All 192 validation windows in a separate CPU scoring pass."
        : v("source") === "all"
          ? "All 576 prompts or test windows."
          : "Only six batches for this source. Both p95 and p99 are the largest observation.";
    text(
      "clock-note",
      scope +
        " Wall time, CPU and RSS cover the whole worker. Percentiles use nearest ranks. " +
        (first
          ? "First-token time is measured within the generation worker."
          : phase === "generation"
            ? "Throughput counts generated tokens only."
            : "Throughput counts predicted target tokens only."),
    );
    table(
      "both-table",
      [
        "DSIR · selected run",
        "Test loss",
        "Test p50 ms",
        "Input",
        "Output",
        "Generate p50 ms",
        "Output/s",
        "Generate wall",
      ],
      engines.flatMap((t) =>
        engines.map((e) => {
          const key = runKey("dsir", t, e),
            g = scoped(data.generation[key]),
            test = scoped(data.scoring[key]);
          return [
            nameOf(t) + " → " + nameOf(e),
            format(resultFor(key).loss),
            short(test.latency.p50),
            count(g.input_tokens),
            count(g.output_tokens),
            short(g.latency.p50),
            count(g.tokens_per_s),
            clock(data.generation[key].wall_s),
          ];
        }),
      ),
    );
  }
  function drawRuns() {
    scores();
    learning();
    parity();
    timings();
  }
  function charts() {
    comparison();
    selectorChart();
    totalsChart();
    drawRuns();
  }
  function activate([report, checks]) {
    data = report;
    efficiency = checks;
    cfg = data.metadata.settings;
    setOptions(
      "seed",
      Object.fromEntries(cfg.selection_seeds.map((s) => [s, s])),
      data.selection.selected.gpt1.seed,
    );
    setOptions("example", sources, "edu");
    setOptions("source", sources);
    const params = new URLSearchParams(location.search);
    if (params.get("family") === "gpt2" && !params.has("seed"))
      el("seed").value = data.selection.selected.gpt2.seed;
    const actions = {
      example: hero,
      contrast: comparison,
      measure: selectorChart,
      family: drawRuns,
      seed: drawRuns,
      trainer: drawRuns,
      engine: drawRuns,
      source: drawRuns,
      metric: scores,
      trace: learning,
      pair: parity,
      phase: timings,
    };
    for (const [id, fn] of Object.entries(actions)) {
      const node = el(id);
      if (params.has(id) && [...node.options].some((o) => o.value === params.get(id)))
        node.value = params.get(id);
      node.addEventListener("change", () => {
        const url = new URL(location.href);
        for (const name of Object.keys(actions)) url.searchParams.set(name, v(name));
        history.replaceState(null, "", url);
        fn();
      });
    }
    el("ready").hidden = false;
    hero();
    overview();
    charts();
    el("progress").hidden = true;
    if (location.hash) {
      const node = document.getElementById(location.hash.slice(1));
      if (node) node.scrollIntoView({ behavior: "instant" });
    }
    let last = el("ready").clientWidth,
      frame;
    new ResizeObserver(() => {
      const width = el("ready").clientWidth;
      if (last === width) return;
      last = width;
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(charts);
    }).observe(el("ready"));
  }
  async function get(file) {
    const response = await fetch("studies/dsir-001/" + file);
    if (!response.ok) throw Error("Could not load " + file);
    return response.json();
  }
  Promise.all([get("report.json"), get("efficiency.json")])
    .then(activate)
    .catch((error) => {
      el("ready").hidden = true;
      el("progress").hidden = false;
      text(
        "progress",
        "The report could not load. Serve the docs folder over HTTP or open the published page. " +
          error.message,
      );
      console.error(error);
    });
})();
