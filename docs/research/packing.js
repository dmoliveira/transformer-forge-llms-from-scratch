/* Packed data is an inventory. No model score or training draw comes from this chart. */
(() => {
  "use strict";
  const get = (id) => document.getElementById("pack-" + id);
  const count = d3.format(",d"),
    compact = d3.format(".3~s"),
    tick = d3.format(".2~s"),
    rate = d3.format(".2%");
  const current = "#54e4bf",
    earlier = "#ffb064";
  const params = new URL(location.href).searchParams;
  const files = [
    "mix-10b.json",
    "research/packed-20261227.json",
    "research/packed.json",
    "research/expansion-checks.json",
    "research/sources.json",
  ];
  Promise.all(files.map((path) => d3.json(path)))
    .then(([recipe, prior, now, checks, catalog]) => {
      if (now.plan_sha256 !== prior.plan_sha256 || checks.plan_sha256 !== now.plan_sha256)
        throw new Error("Different input plans");
      const checked = new Map();
      for (const row of checks.scans.flat()) {
        const pin = recipe[row.source]?.shards[row.index];
        checked.set(
          row.source + "/" + row.index,
          row.status === "verified" &&
            !row.partial &&
            pin?.sha256 === row.sha256 &&
            pin?.size === row.bytes,
        );
      }
      const spec = catalog.expansion;
      const choices = ["all", ...Object.keys(spec)];
      const name = (key) => (key === "all" ? "All nine sources" : spec[key].name);
      const source = get("source"),
        slider = get("index");
      source.replaceChildren(...choices.map((k) => new Option(name(k), k)));
      source.value = choices.includes(params.get("pack")) ? params.get("pack") : "all";
      const last = d3.max(now.rows, (d) => d.index);
      slider.max = String(last);
      const requested = params.get("until");
      slider.value = String(
        requested !== null && /^\d+$/.test(requested) ? Math.min(last, Number(requested)) : last,
      );
      const sum = (rows, k, i = last, split = "train") =>
        d3.sum(rows, (r) =>
          (r.source === k || k === "all") && r.index <= i
            ? (r.tokens?.[split] ?? (split === "train" ? r.train : 0))
            : 0,
        );
      const keys = (k) => (k === "all" ? choices.slice(1) : [k]);
      const receipts = (k) =>
        keys(k).flatMap((id) =>
          recipe[id].shards.map((f, i) => ({ ...f, ok: checked.get(id + "/" + i) === true })),
        );
      const target = (k) => d3.sum(keys(k), (id) => recipe[id].target);
      const when = (day) =>
        new Date(day).toLocaleDateString("en-GB", {
          day: "numeric",
          month: "short",
          timeZone: "UTC",
        });
      const dates = [when(prior.ended), when(now.ended)];
      get("new").textContent = dates[1] + " · SHA-256";
      get("old").textContent = dates[0] + " · lengths";
      const data = (k) =>
        d3
          .range(0, last + 1)
          .map((index) => ({
            index,
            new: sum(now.rows, k, index),
            old: sum(prior.rows, k, index),
          }));
      const number = (v, unit = "") => count(v) + unit;
      const display = (v) => number(v) + " IDs";
      let k, points, xx, yy, svg;
      function inspect(sync = false) {
        const idx = Number(slider.value),
          point = points[idx],
          latest = point.new;
        const first = idx === 0 ? 0 : points[idx - 1].new;
        get("window").textContent = "Through group " + (idx + 1) + " of " + points.length;
        get("total").textContent = display(latest);
        get("diff").textContent =
          "+" +
          number(latest - point.old) +
          " vs " +
          dates[0] +
          " · " +
          rate(latest / target(k)) +
          " of target";
        get("detail").textContent =
          "Group " +
          (idx + 1) +
          " adds " +
          display(latest - first) +
          ". The earlier inventory covered " +
          display(point.old) +
          " through this group.";
        slider.setAttribute(
          "aria-valuetext",
          get("window").textContent + ", " + number(latest) + " cumulative training IDs",
        );
        if (svg) {
          svg.select(".marker").attr("x1", xx(idx)).attr("x2", xx(idx));
          svg
            .selectAll(".pack-dots circle")
            .attr("r", (d) => (d.index === idx ? 5.3 : 3))
            .attr("stroke-width", (d) => (d.index === idx ? 2.4 : 1.2));
          svg.attr(
            "aria-label",
            name(k) +
              ". " +
              get("window").textContent +
              " · " +
              get("total").textContent +
              ". " +
              get("detail").textContent,
          );
        }
        if (sync) {
          const url = new URL(location.href);
          if (k === "all") url.searchParams.delete("pack");
          else url.searchParams.set("pack", k);
          if (idx === last) url.searchParams.delete("until");
          else url.searchParams.set("until", String(idx));
          history.replaceState(history.state, "", url);
        }
      }
      function draw() {
        const width = Math.max(210, get("plot").clientWidth);
        const height = width < 450 ? 204 : 236,
          l = width < 380 ? 40 : 55,
          r = 15,
          b = height - 30;
        xx = d3
          .scaleLinear()
          .domain([0, last])
          .range([l, width - r]);
        yy = d3
          .scaleLinear()
          .domain([0, d3.max(points, (p) => p.new)])
          .nice(4)
          .range([b, 14]);
        svg = d3
          .select(get("plot"))
          .selectAll("svg")
          .data([null])
          .join("svg")
          .attr("viewBox", [0, 0, width, height])
          .attr("role", "img");
        svg.selectAll("*").remove();
        const axis = svg
          .append("g")
          .attr("transform", "translate(" + l + ",0)")
          .call(
            d3
              .axisLeft(yy)
              .ticks(4)
              .tickFormat((value) => tick(value).replace("G", "B"))
              .tickSize(l + r - width)
              .tickPadding(7),
          );
        axis.select(".domain").remove();
        axis.selectAll("line").attr("stroke", "#304552");
        const bottom = svg
          .append("g")
          .attr("transform", "translate(0," + b + ")")
          .call(
            d3
              .axisBottom(xx)
              .tickValues(d3.range(0, last + 1, width < 370 ? 2 : 1))
              .tickFormat((n) => n + 1)
              .tickSize(0)
              .tickPadding(9),
          );
        bottom.select(".domain").remove();
        svg.selectAll("text").attr("fill", "#b9cbd7").style("font-size", "11px");
        const grad = svg
          .append("defs")
          .append("linearGradient")
          .attr("id", "pack-gradient")
          .attr("x2", 0)
          .attr("y2", 1);
        grad.append("stop").attr("stop-color", current).attr("stop-opacity", 0.25);
        grad
          .append("stop")
          .attr("offset", "100%")
          .attr("stop-color", current)
          .attr("stop-opacity", 0.02);
        const curve = (key) =>
          d3
            .line()
            .x((d) => xx(d.index))
            .y((d) => yy(d[key]));
        svg
          .append("path")
          .attr(
            "d",
            d3
              .area()
              .x((d) => xx(d.index))
              .y0(b)
              .y1((d) => yy(d.new))(points),
          )
          .attr("fill", "url(#pack-gradient)");
        svg
          .append("line")
          .attr("class", "marker")
          .attr("y1", 6)
          .attr("y2", b)
          .attr("stroke", "#bbdae0")
          .attr("stroke-dasharray", "3 4");
        for (const [key, color] of [
          ["new", current],
          ["old", earlier],
        ]) {
          svg
            .append("path")
            .attr("d", curve(key)(points))
            .attr("stroke", color)
            .attr("stroke-width", key === "new" ? 3 : 2.2)
            .attr("stroke-dasharray", key === "old" ? "4 5" : null)
            .attr("fill", "none");
          svg
            .append("g")
            .attr("class", "pack-dots")
            .selectAll("circle")
            .data(points)
            .join("circle")
            .attr("cx", (d) => xx(d.index))
            .attr("cy", (d) => yy(d[key]))
            .attr("fill", key === "old" ? "#101b25" : color)
            .attr("stroke", key === "old" ? color : "#e4fff7")
            .append("title")
            .text(
              (d) =>
                dates[key === "old" ? 0 : 1] +
                " · group " +
                (d.index + 1) +
                " · " +
                display(d[key]),
            );
        }
        svg.on("click", (e) => {
          slider.value = String(Math.round(xx.invert(d3.pointer(e, svg.node())[0])));
          inspect(true);
        });
        inspect();
      }
      function switchSource(sync = false) {
        k = source.value;
        points = data(k);
        const inputs = receipts(k);
        get("coverage").textContent =
          inputs.filter((v) => v.ok).length + " / " + inputs.length + " raw files verified";
        get("raw").textContent =
          (d3.sum(inputs, (f) => f.size) / 1e9).toFixed(2) + " GB in the manifest";
        get("available").textContent =
          compact(sum(now.rows, k)) + " / " + compact(target(k)).replace("G", "B") + " planned IDs";
        get("left").textContent = number(target(k) - sum(now.rows, k)) + " still to pack";
        get("eval").textContent = number(sum(now.rows, k, last, "validation")) + " validation IDs";
        get("test").textContent = number(sum(now.rows, k, last, "test")) + " test IDs held out";
        draw();
        inspect(sync);
      }
      get("workbench").hidden = false;
      source.addEventListener("change", () => switchSource(true));
      slider.addEventListener("input", () => inspect(true));
      get("reset").addEventListener("click", () => {
        source.value = "all";
        slider.value = String(last);
        switchSource(true);
      });
      switchSource();
      const observer = new ResizeObserver(() => draw());
      observer.observe(get("plot"));
      get("csv").addEventListener("click", () => {
        const rows = choices.flatMap((key) =>
          data(key).map((p) => ({
            source: key,
            group: p.index + 1,
            packed_ids: p.new,
            previous_ids: p.old,
            delta: p.new - p.old,
            source_target: target(key),
          })),
        );
        const a = document.createElement("a");
        a.download = "forge-expansion-prefixes.csv";
        a.href = URL.createObjectURL(
          new Blob([d3.csvFormat(rows) + "\n"], { type: "text/csv;charset=utf-8" }),
        );
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 2000);
      });
    })
    .catch(() => {
      get("workbench").hidden = true;
      get("error").hidden = false;
    });
})();
