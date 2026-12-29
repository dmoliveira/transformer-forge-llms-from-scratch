"use strict";
// Keep generation telemetry local. Construct the export from a short list of numeric
// fields and pinned hashes. Never serialize a request, raw event, path or prompt.
(() => {
  function distribution(samples) {
    if (!samples.length) return null;
    const sorted = [...samples].sort((x, y) => x - y);
    const quantile = (p) => sorted[Math.ceil(p * sorted.length) - 1];
    return {
      n: sorted.length,
      p50_ms: quantile(0.5),
      p95_ms: quantile(0.95),
      p99_ms: quantile(0.99),
    };
  }
  // Only a pinned trainer alias may change the remote file. Local imports
  // identify content, so they never claim a particular training executable.
  function trainingFile(checkpoint, name) {
    if (checkpoint.file || !checkpoint.hub || !checkpoint.aliases?.length) return checkpoint;
    const alternate = checkpoint.aliases.find((a) => a.name === name || a.trainer === name);
    const identity = alternate || checkpoint;
    return {
      ...checkpoint,
      name: identity.name,
      run: identity.run,
      config: identity.config,
      trainer: identity.trainer,
      releaseTrainer: identity.trainer,
    };
  }
  function begin(checkpoint, settings) {
    const { backend, seed, length, temp, kv_cache } = settings;
    return {
      format: "forge-generation-v1",
      engine: ["python", "rust"].includes(backend) ? backend : "browser",
      model: {
        architecture: checkpoint.architecture,
        parameters: checkpoint.parameters ?? null,
        context: checkpoint.context,
        bytes: checkpoint.size,
        sha256: checkpoint.sha256,
        config_sha256: checkpoint.config_sha256,
        study: checkpoint.experiment ?? null,
        trainer: checkpoint.aliases?.length ? "python+rust" : (checkpoint.trainer ?? null),
        selection_seed: checkpoint.seed ?? null,
        trainer_file: ["python", "rust"].includes(checkpoint.releaseTrainer)
          ? checkpoint.releaseTrainer
          : null,
      },
      settings: { seed, requested_tokens: length, temperature: temp, kv_cache, top_k: 40 },
      input_tokens: null,
      output_tokens: 0,
      observations: [],
      finished: false,
    };
  }
  function record(run, event) {
    if (event.inputs) {
      run.input_tokens = event.inputs;
      return;
    }
    if (event.done) {
      run.finished = true;
      run.weights_reused = event.warm ?? null;
      return;
    }
    if (!event.count) return;
    const t = event.seconds * 1000,
      total = event.total * 1000;
    const observations = run.observations;
    const delta = Math.max(0, t - (observations.at(-1)?.elapsed_ms ?? 0));
    observations.push({ index: event.count, elapsed_ms: t, token_ms: delta });
    run.output_tokens = event.count;
    run.total_tokens = run.input_tokens + event.count;
    run.setup_ms = Math.max(0, total - t);
    run.generation_ms = t;
    run.total_ms = total;
    run.tokens_per_second = t > 0 ? (1000 * event.count) / t : null;
    if (event.count === 1) run.first_token_ms = total;
    run.token_latency = distribution(observations.map((item) => item.token_ms));
  }
  function describe(model) {
    const people = model.aliases?.length
      ? ["python", "rust"]
      : [
          model.trainer ||
            /-(rust|python)$/.exec(model.name)?.[1] ||
            (/python/i.test(model.title) ? "python" : ""),
        ];
    return {
      people,
      source: [
        model.title,
        model.name,
        model.run,
        model.experiment,
        model.architecture,
        model.description,
        ...people,
        ...(model.aliases || []).flatMap((entry) => [entry.name, entry.run]),
      ]
        .filter(Boolean)
        .join(" "),
    };
  }
  const words = (s) =>
    String(s)
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, " ")
      .trim();
  function matches(model, query, family, trainer) {
    const { people, source } = describe(model);
    const haystack = words(source).replaceAll("gpt ", "gpt");
    const tokens = words(query).replaceAll("gpt ", "gpt").split(/ +/);
    return (
      (!family || model.architecture === family) &&
      (!trainer || people.includes(trainer)) &&
      tokens.every((q) => haystack.includes(q))
    );
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = { begin, record, distribution, matches, trainingFile };
    return;
  }
  const el = (k) => document.getElementById(k);
  const copy = (key, text) => (el(key).textContent = text);
  const label = (s) => s[0].toUpperCase() + s.slice(1);
  const node = (name, cls, text) => {
    const tag = document.createElement(name);
    tag.className = cls;
    if (text) tag.textContent = text;
    return tag;
  };
  function catalog(getModels) {
    const dialog = el("directory"),
      list = el("directory-list"),
      input = el("model-query");
    const position = () => el("model").selectedIndex;
    const items = () =>
      getModels()
        .map((m, i) => [i, m])
        .filter(([, m]) =>
          matches(m, input.value, el("arch-choice").value, el("trainer-choice").value),
        );
    const choose = (i) => {
      dialog.close();
      const trainer = el("trainer-choice").value;
      const requested =
        trainer ||
        (/\brust\b/i.test(input.value) ? "rust" : /\bpython\b/i.test(input.value) ? "python" : "");
      if (i !== position() || (requested && getModels()[i].aliases?.length)) {
        el("model").selectedIndex = i;
        el("model").dispatchEvent(new CustomEvent("change", { detail: requested }));
      }
    };
    const paint = () => {
      list.replaceChildren();
      const hits = items();
      copy("matches", hits.length + " of " + getModels().length + " checkpoints");
      if (!hits.length)
        list.append(
          node("p", "nothing", "No models match. Try another term or reset the filters."),
        );
      for (const [index, m] of hits) {
        const btn = node("button", "directory-item");
        btn.type = "button";
        btn.setAttribute("aria-pressed", String(index === position()));
        const { people } = describe(m);
        const purpose = {
          "curriculum-001": "Arithmetic practice with a validation gate.",
          "bpe-001": "Alternative token splits at a fixed target count.",
          "dsir-001": "Training windows selected by importance resampling.",
          "moment-001": "Adam with a factored second moment.",
          "projection-001": "Adam with a rank-eight table update.",
        };
        const caption = (m.title || m.name).replace(
          /^GPT-[12] · (Python \+ Rust|Rust|Python) · /,
          "",
        );
        const attribution = people.filter(Boolean).map(label).join(" + ");
        const info = [
          m.architecture === "gpt1" ? "GPT-1" : "GPT-2",
          attribution,
          m.seed !== undefined ? "seed " + m.seed : null,
          (m.size / 1e6).toFixed(2) + " MB",
        ].filter(Boolean);
        btn.append(
          node("span", "record-name", caption),
          node("span", "record-facts", info.join(" · ")),
        );
        if (m.description)
          btn.append(node("span", "record-summary", purpose[m.experiment] || m.description));
        if (index === position()) btn.append(node("span", "picked", "Current"));
        btn.addEventListener("click", () => choose(index));
        list.append(btn);
      }
      list.scrollTop = 0;
    };
    function reset() {
      input.value = "";
      el("arch-choice").value = "";
      el("trainer-choice").value = "";
      paint();
      input.focus();
    }
    el("browse").onclick = () => {
      dialog.showModal();
      reset();
    };
    el("dismiss-directory").onclick = () => dialog.close();
    dialog.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        event.preventDefault();
        dialog.close();
      }
    });
    el("reset-directory").onclick = reset;
    input.oninput = paint;
    input.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        const first = items()[0];
        if (first) choose(first[0]);
      }
      if (event.key === "ArrowDown") {
        event.preventDefault();
        list.querySelector("button")?.focus();
      }
    });
    for (const field of ["arch-choice", "trainer-choice"]) el(field).onchange = paint;
    return () => {
      const models = getModels();
      const selected = models[position()];
      copy("browse", "Browse " + models.length);
      const title = selected.title || selected.name;
      el("model").title = title;
      copy("selection-name", title);
    };
  }
  function timing() {
    let run;
    const region = el("latency-details");
    const format = (ms) =>
      ms < 1000 ? ms.toFixed(ms < 10 ? 2 : 1) + " ms" : (ms / 1000).toFixed(2) + " s";
    const display = () => {
      const p = run.token_latency;
      region.hidden = false;
      copy(
        "warmth",
        run.engine !== "browser"
          ? "Native stream"
          : !run.finished
            ? "Streaming"
            : run.weights_reused
              ? "Weights reused"
              : "Weights loaded",
      );
      const width = run.total_ms ? (100 * run.setup_ms) / run.total_ms : 0;
      el("setup-span").style.width = width + "%";
      copy("setup-label", "Setup " + format(run.setup_ms));
      copy("generation-label", "Decode " + format(run.generation_ms));
      copy("latency-label", "Per token after setup · " + p.n + " sample" + (p.n === 1 ? "" : "s"));
      for (const k of [50, 95, 99]) copy("p" + k, format(p["p" + k + "_ms"]));
      const highest = Math.max(1, ...run.observations.map((r) => r.token_ms));
      const graph = el("per-token");
      while (graph.childElementCount < run.observations.length) graph.append(node("span", "bar"));
      run.observations.forEach((row, i) => {
        const bar = graph.children[i];
        bar.style.height = Math.max(2, (100 * row.token_ms) / highest) + "%";
        bar.title = "Token " + row.index + " · " + format(row.token_ms);
        bar.dataset.high = String(row.token_ms > p.p95_ms);
      });
      graph.setAttribute(
        "aria-label",
        "Milliseconds per generated token. Median " +
          format(p.p50_ms) +
          ", maximum " +
          format(Math.max(...run.observations.map((r) => r.token_ms))) +
          ".",
      );
      el("timing-json").disabled = !run.finished;
    };
    el("timing-json").onclick = () => {
      if (!run?.finished) return;
      const url = URL.createObjectURL(
        new Blob([JSON.stringify(run, null, 2) + "\n"], { type: "application/json" }),
      );
      const link = document.createElement("a");
      link.download = "forge-" + run.model.architecture + "-" + run.engine + "-timing.json";
      link.href = url;
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1500);
    };
    return {
      reset() {
        region.hidden = true;
        run = undefined;
        el("per-token").replaceChildren();
      },
      start(model, data) {
        this.reset();
        run = begin(model, data);
      },
      update(event) {
        if (!run) return;
        record(run, event);
        if (run.output_tokens) display();
      },
    };
  }
  window.ForgeTools = { catalog, timing, trainingFile };
})();
