"use strict";
// Reweight existing losses only. No prompts, new training, or additional selection.
(() => {
  const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
  function groups(deltas) {
    const entries = Object.entries(deltas);
    const keys = entries.map(([k]) => k);
    if (
      keys.length !== 12 ||
      !keys.includes("arc_easy") ||
      !keys.includes("arc_hard") ||
      entries.some(([k, v]) => !Number.isFinite(v) || !/^[a-z0-9_]+$/.test(k))
    )
      throw Error("Expected all 12 measured sources");
    const other = entries
      .filter(([key]) => !["arc_easy", "arc_hard"].includes(key))
      .map(([, v]) => v);
    const omitted = Object.fromEntries(
      keys.map((k) => [k, mean(entries.filter(([j]) => j !== k).map(([, v]) => v))]),
    );
    return {
      reference: mean(Object.values(deltas)),
      arc: (deltas.arc_easy + deltas.arc_hard) / 2,
      other: mean(other),
      omitted,
    };
  }
  function estimate(parts, share) {
    if (!Number.isFinite(share) || share < 0 || share > 1) throw Error("Invalid ARC share");
    return share * parts.arc + (1 - share) * parts.other;
  }
  function crossing(parts) {
    if (parts.arc === parts.other) return null;
    const p = parts.other / (parts.other - parts.arc);
    return p >= 0 && p <= 1 ? p : null;
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = { groups, estimate, crossing };
    return;
  }
  window.showSensitivity = (data, names) => {
    const keys = ["gpt1", "gpt2"];
    const rd = keys.map((k, i) => ({
      name: "GPT-" + (i + 1),
      ink: ["#6fceff", "#ffd19a"][i],
      d: data.summary[k].delta.sources,
    }));
    for (const [i, r] of rd.entries()) {
      r.stats = groups(r.d);
      if (Math.abs(r.stats.reference - data.summary[keys[i]].delta.loss) > 1e-9)
        throw Error("Inconsistent test loss");
    }
    const signed = d3.format("+.6f"),
      percent = d3.format(".2%");
    const slider = el("arc-share");
    const param = new URL(location.href).searchParams.get("arc");
    if (param !== null && /^\d{1,3}$/.test(param) && Number(param) <= 600) slider.value = param;
    const deltaRows = Object.keys(rd[0].d).map((k) => [
      names[k],
      ...rd.map((r) => signed(r.stats.omitted[k])),
    ]);
    table("omit-table", ["Source omitted", ...rd.map((r) => r.name + " Δ")], deltaRows);
    const csv = [
      [
        "family",
        "source",
        "test_loss_delta",
        "without_source_delta",
        "all_delta",
        "arc_only_delta",
        "other_ten_delta",
        "zero_crossing_share",
      ],
    ];
    for (const r of rd)
      for (const k of Object.keys(r.d))
        csv.push([
          r.name,
          k,
          r.d[k],
          r.stats.omitted[k],
          r.stats.reference,
          r.stats.arc,
          r.stats.other,
          crossing(r.stats) ?? "",
        ]);
    const link = el("download-mix");
    link.href = URL.createObjectURL(
      new Blob([csv.map((row) => row.join(",")).join("\n") + "\n"], {
        type: "text/csv;charset=utf-8",
      }),
    );
    link.download = data.metadata.settings.study + "-source-sensitivity.csv";
    function draw() {
      const p = Number(slider.value) / 600;
      el("arc-pct").textContent = percent(p);
      slider.setAttribute(
        "aria-valuetext",
        percent(p) + " of evaluation targets assigned to the two ARC sources",
      );
      const { width, svg } = plot(
        "mix-graph",
        190,
        "Test loss difference as ARC share varies from zero to one hundred percent",
      );
      const x = d3.scaleLinear([0, 1], [68, width - 22]);
      const bounds = d3.extent([0, ...rd.flatMap((r) => [r.stats.arc, r.stats.other])]);
      const y = d3.scaleLinear(bounds, [155, 15]).nice(4);
      svg
        .append("g")
        .attr("transform", "translate(0,155)")
        .call(
          d3
            .axisBottom(x)
            .tickValues(width < 500 ? [0, 0.5, 1] : [0, 0.25, 0.5, 0.75, 1])
            .tickFormat(d3.format(".0%")),
        )
        .attr("color", "#9fb6cd");
      const axis = svg
        .append("g")
        .attr("transform", "translate(68,0)")
        .call(
          d3
            .axisLeft(y)
            .ticks(4)
            .tickFormat(d3.format("+.4f"))
            .tickSize(90 - width),
        )
        .attr("color", "#b9cede");
      axis.selectAll(".tick line").attr("stroke-opacity", (v) => (v === 0 ? 0.9 : 0.2));
      for (const share of [1 / 6, p])
        svg
          .append("line")
          .attr("x1", x(share))
          .attr("x2", x(share))
          .attr("y1", 15)
          .attr("y2", 155)
          .attr("stroke", share === p ? "#fafcfe" : "#a3bbcd")
          .attr("stroke-dasharray", share === p ? "3,3" : "2,5");
      for (const [i, r] of rd.entries()) {
        svg
          .append("line")
          .attr("x1", x(0))
          .attr("x2", x(1))
          .attr("y1", y(r.stats.other))
          .attr("y2", y(r.stats.arc))
          .attr("stroke", r.ink)
          .attr("stroke-dasharray", i ? "7,4" : null)
          .attr("stroke-width", 2.6);
        svg
          .append("circle")
          .attr("cx", x(p))
          .attr("cy", y(estimate(r.stats, p)))
          .attr("r", 5.5)
          .attr("fill", r.ink)
          .attr("stroke", "#0d1924")
          .attr("stroke-width", 1.5);
      }
      el("what-if-values").replaceChildren(
        ...rd.map((r, i) => {
          const b = document.createElement("b");
          b.style.color = r.ink;
          b.textContent = r.name + (i ? " · dashed " : " · solid ") + signed(estimate(r.stats, p));
          return b;
        }),
      );
    }
    table(
      "mix-reference",
      ["Model", "All 12", "ARC only", "Other ten", "At zero Δ", "Lower with one omitted"],
      rd.map((r) => {
        const v = r.stats,
          zero = crossing(v);
        return [
          r.name,
          signed(v.reference),
          signed(v.arc),
          signed(v.other),
          zero === null ? "No crossing" : percent(zero),
          Object.values(v.omitted).filter((v) => v < 0).length + " / 12",
        ];
      }),
    );
    function update() {
      const url = new URL(location.href);
      if (slider.value === "100") url.searchParams.delete("arc");
      else url.searchParams.set("arc", slider.value);
      history.replaceState(null, "", url);
      draw();
    }
    slider.addEventListener("input", update);
    el("reset-arc").addEventListener("click", () => {
      slider.value = 100;
      update();
    });
    draw();
    let w = el("mix-graph").clientWidth;
    new ResizeObserver(() => {
      const next = el("mix-graph").clientWidth;
      if (next !== w) {
        w = next;
        draw();
      }
    }).observe(el("mix-graph"));
  };
})();
