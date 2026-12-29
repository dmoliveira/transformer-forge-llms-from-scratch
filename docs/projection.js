"use strict";
(() => {
  const copper = "#ffae70",
    aqua = "#54debf",
    track = "#253e53";
  const pctEnergy = d3.format(".2%");
  const param = new URL(location.href);
  const lookup = el("spectrum"),
    slider = el("rank");
  const toy = () => {
    const r = Number(slider.value);
    const energies = d3
      .range(64)
      .map((i) =>
        lookup.value === "four" ? +(i < 4) : lookup.value === "flat" ? 1 : Math.exp(-i / 6),
      );
    const captured = d3.sum(energies.slice(0, r)) / d3.sum(energies);
    const label = pctEnergy(captured) + " of the squared gradient norm";
    const { width: w, svg: s } = plot("toy-spectrum", 120, label + " in " + r + " directions");
    const dx = w / 64;
    s.selectAll("rect")
      .data(energies)
      .join("rect")
      .attr("x", (_, i) => i * dx)
      .attr("width", Math.max(1, dx - 1))
      .attr("height", (v) => Math.max(1, 102 * v))
      .attr("y", (v) => 108 - Math.max(1, 102 * v))
      .attr("fill", (v, i) => (v === 0 ? track : i < r ? aqua : "#566d87"))
      .append("title")
      .text((v, i) => "Direction " + (i + 1) + " · " + pctEnergy(v / d3.sum(energies)));
    const bytes = (2 * 40478 + 64) * r * 4;
    const dense = 40478 * 64 * 8;
    el("rank-value").textContent = r + " of 64";
    el("toy-note").textContent =
      label +
      " retained. Two compressed moments and a basis use " +
      f(bytes / 2 ** 20) +
      " MiB for the table (" +
      pctEnergy(bytes / dense) +
      " of dense storage).";
  };
  for (const field of [lookup, slider]) {
    const value = param.searchParams.get(field.id);
    if (
      (field === slider && /^(?:[1-9]|[1-5][0-9]|6[0-4])$/.test(value)) ||
      (field === lookup && [...field.options].some((o) => o.value === value))
    )
      field.value = value;
    field.addEventListener("input", toy);
    field.addEventListener("change", () => {
      const url = new URL(location.href);
      url.searchParams.set(field.id, field.value);
      history.replaceState(null, "", url);
      toy();
    });
  }
  new ResizeObserver(toy).observe(el("toy"));
  toy();
  for (const n of [1, 2, 4, 8, 16, 32, 64, 128, 256, 512])
    el("cutoff").add(new Option(n + " s", String(n)));
  el("cutoff").value = "8";
  window.renderProjection = ({ data, prior, get, key, train, act, line, fmt, sign, put, sci }) => {
    const arms = ["dense", "projected"],
      labels = ["Dense", "Projected"];
    const diagnostics = arms.map((k) => train(k).projection_diagnostics);
    const proj = diagnostics[1];
    put("energy-mean", pctEnergy(proj.mean_capture) + " · mean over 3 refreshes");
    const { width: w, svg: s } = plot(
      "capture-bars",
      120,
      "Share of squared gradient at the three basis refreshes",
    );
    for (const [i, r] of proj.captures.entries()) {
      const y = i * 38 + 8;
      for (const [v, color] of [
        [1, track],
        [r.fraction, aqua],
      ]) {
        s.append("rect")
          .attr("x", 65)
          .attr("y", y)
          .attr("width", (w - 137) * v)
          .attr("height", 16)
          .attr("rx", 3)
          .attr("fill", color);
      }
      s.append("text")
        .attr("x", 0)
        .attr("y", y + 13)
        .text("Step " + r.step);
      s.append("text")
        .attr("x", w - 1)
        .attr("y", y + 13)
        .attr("text-anchor", "end")
        .text(pctEnergy(r.fraction));
    }
    const probe = data.preflight.checks[get("family")].probe;
    put(
      "probe-result",
      "First-batch check · seed " +
        data.preflight.seed +
        " for this family. Both engines used the same clipped gradient. Rust replayed the Python basis, then independently computed its own. The largest error in VᵀV against the identity matrix was " +
        sci(probe.max_orthogonality_error) +
        ".",
    );
    table(
      "probe-table",
      ["Compared with Python", "Weights changed", "Mean |Δ|", "Max |Δ|", "Captured"],
      [
        ["Shared basis", probe.shared],
        ["Native factorization", probe.native],
      ].map(([label, row]) => [
        label,
        count(row.values_changed),
        sci(row.mean_abs),
        sci(row.max_abs),
        pctEnergy(row.captured ?? probe.captured),
      ]),
    );
    const metric = get("projection-clock"),
      cpu = metric.includes("cpu");
    const rows = arms.map((a) => act(a).map((r) => ({ x: r.step, y: r[metric] })));
    line("projection-steps", rows, (cpu ? "CPU" : "Wall") + " milliseconds per step", true, 48);
    const svd = proj.svd[cpu ? "decomposition_cpu_ms" : "decomposition_ms"];
    const format = (tag, o) => [
      tag,
      o.n,
      f(o.mean_ms),
      f(o.p50),
      f(o.p95),
      f(o.p99),
      f(o.total_ms),
    ];
    table(
      "phase-table",
      ["Phase · ms", "Steps", "Mean", "p50", "p95", "p99", "Total"],
      [
        ...diagnostics.flatMap((d, i) =>
          ["scheduled", "ordinary"].map((group) =>
            format(labels[i] + " · " + group, d[group][metric]),
          ),
        ),
        format("SVD within scheduled", svd),
      ],
    );
    put(
      "svd-note",
      "Steps 1, 17 and 33 are the scheduled steps in both arms. Only the projected run computes the SVD. That work took " +
        f(svd.total_ms) +
        " ms of " +
        (cpu ? "process CPU" : "wall") +
        " time and is already included in the scheduled steps. Step 1 allocates state. With three samples, p95 and p99 both equal the maximum.",
    );
    const cut = Number(get("cutoff"));
    const selected = diagnostics.map((d) => d.budget.find((r) => r.seconds === cut));
    table(
      "budget-table",
      ["Rule", "Checked step", "Used at check", "Validation", "Finished"],
      selected.map((r, i) => [
        labels[i],
        r.step,
        f(r.elapsed_ms / 1000) + " s",
        fmt(r.loss),
        r.complete ? "Yes" : "No",
      ]),
    );
    put(
      "cut-note",
      selected.every((r) => r.step === 0)
        ? "Neither run reached its first validation check in that time. Both rows show the starting model."
        : "Projected minus dense loss at " +
            cut +
            " s was " +
            sign(selected[1].loss - selected[0].loss) +
            " nats per token. " +
            (selected[0].step === selected[1].step
              ? "Both rows use the same update count."
              : "The faster run reached a later validation step."),
    );
    const old = ["dense", "factored"].map((a) => prior.training[key(a)].validation);
    const current = arms.map((a) => train(a).validation);
    table(
      "old-validation",
      [
        "Step",
        "Prior dense",
        "Prior factored",
        "New dense",
        "Projected",
        "Δ vs prior factored",
        "Δ vs new dense",
      ],
      current[0].map((v, i) => {
        const vals = [...old, ...current].map((r) => r[i].val_loss);
        return [v.step, ...vals.map(fmt), sign(vals[3] - vals[1]), sign(vals[3] - vals[2])];
      }),
    );
  };
})();
