"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const fmt = (n) => n.toLocaleString("en-US", { maximumFractionDigits: 0 });
  const named = (s) => s[0].toUpperCase() + s.slice(1);
  const labs = (k) => k.split("-").map(named).join(" · ");
  const sourceColors = {
    kept: "#63e3c2",
    extra_validation: "#ffcb75",
    fitted: "#ff8c80",
    other_selected: "#c7a3ff",
    over_cap: "#637c93",
  };
  const desc = {
    kept: "Retained for scoring",
    extra_validation: "Expanded validation",
    fitted: "Planned training",
    main_test: "Main test",
    validation: "Common validation",
    other_selected: "Earlier selection",
    over_cap: "Over the 16-window cap",
  };
  const ratio = (x) =>
    x.toLocaleString("en-US", {
      minimumFractionDigits: 2,
      maximumFractionDigits: x < 0.1 ? 4 : 2,
    }) + "×";
  const query = new URLSearchParams(location.search);
  const boot = async () => {
    const prefix = "studies/context-screen-001/";
    const load = async (name, hash) => {
      const response = await fetch(prefix + name);
      if (!response.ok) throw Error(name);
      const bytes = await response.arrayBuffer();
      if (hash && globalThis.crypto?.subtle) {
        const digest = await crypto.subtle.digest("SHA-256", bytes);
        if (
          Array.from(new Uint8Array(digest), (n) => n.toString(16).padStart(2, "0")).join("") !==
          hash
        )
          throw Error("Checksum mismatch");
      }
      const raw = new TextDecoder().decode(bytes);
      return name.endsWith("jsonl")
        ? raw
            .trim()
            .split("\n")
            .map((x) => JSON.parse(x))
        : JSON.parse(raw);
    };
    const report = await load("report.json");
    const [manifest, meta, records] = await Promise.all(
      ["decisions.json", "metadata.json", "observations.jsonl"].map((file) =>
        load(file, report.files[file]),
      ),
    );
    const stats = report.stats,
      cfg = meta.settings,
      sources = cfg.sources;
    const matrix = manifest.sources;
    const measured = records.filter((x) => !x.warmup);
    if (
      measured.length !== 80 ||
      !records.every((r) => sources.every((src) => r.hashes[src] === matrix[src].mask_sha256))
    )
      throw Error("Check the worker decisions");
    const set = (id, val) => ($(id).textContent = val);
    const opt = (id, v, name) => $(id).add(new Option(name, v));
    const pick = (id, v) => {
      if ([...$(id).options].some((o) => o.value === v)) $(id).value = v;
    };
    const inBounds = (x, n) => Math.max(0, Math.min(n - 1, Number.isSafeInteger(+x) ? +x : 0));
    const svgFor = (element, w, h) => {
      element.replaceChildren();
      return d3
        .select(element)
        .append("svg")
        .attr("viewBox", "0 0 " + w + " " + h);
    };
    const svgText = (svg, x, y, value, color, size = 14, anchor = "start") =>
      svg
        .append("text")
        .attr("x", x)
        .attr("y", y)
        .attr("font-size", size)
        .attr("fill", color)
        .attr("text-anchor", anchor)
        .text(value);
    const opts = ["domain", "sample-domain", "scope"];
    for (const id of opts) for (const name of sources) opt(id, name, named(name));
    const keys = {
      history: "context",
      domain: "source",
      cursor: "start",
      pick: "sample",
      metric: "metric",
      scope: "scope",
      percent: "stat",
      axis: "scale",
    };
    let delayed;
    function sync() {
      clearTimeout(delayed);
      delayed = setTimeout(writeLocation, 120);
    }
    function writeLocation() {
      const url = new URL(location.href);
      for (const [id, key] of Object.entries(keys)) url.searchParams.set(key, $(id).value);
      if (url.href !== location.href) history.replaceState(null, "", url);
    }
    function example() {
      const n = +$("history").value;
      const graph = svgFor($("example-graph"), 340, 143);
      // The example shows the final prediction and the shared target band.
      const step = 338 / 129;
      const spans = [
        ["Earlier repeat · 29", 12, 41, "#ffcb75"],
        ["Visible history · " + n, 128 - n, 128, "#83dce8"],
        ["Scored positions · 32", 97, 129, "#63e3c2"],
      ];
      spans.forEach(([label, a, b, color], i) => {
        const y = 44 * i;
        svgText(graph, 0, y + 14, label, "#d1dfeb", 16);
        graph
          .append("rect")
          .attr("y", y + 23)
          .attr("width", 338)
          .attr("height", 11)
          .attr("rx", 3)
          .attr("fill", "#25384a");
        graph
          .append("rect")
          .attr("x", a * step)
          .attr("y", y + 23)
          .attr("width", (b - a) * step)
          .attr("height", 11)
          .attr("rx", 2)
          .attr("fill", color);
      });
      graph
        .append("rect")
        .attr("x", 12 * step)
        .attr("width", 29 * step)
        .attr("y", 34)
        .attr("height", 33)
        .attr("fill", "#ffcb75")
        .attr("opacity", n === 128 ? 0.17 : 0.04);
      set(
        "history-read",
        n === 128
          ? "The last prediction can see the full repeated passage. The screen excludes this window at every length."
          : "This prediction cannot see the early repeat. It would become visible with 128 tokens of history.",
      );
    }
    function head(id, right) {
      const div = d3
        .select("#" + id)
        .append("div")
        .attr("class", "row header");
      for (const label of [
        "Source",
        id === "dots" ? "Candidate order →" : "File position →",
        right,
      ])
        div.append("span").text(label);
    }
    const legal = {};
    head("bands", "Blocked / all");
    head("dots", "Kept / all");
    for (const src of sources) {
      const part = matrix[src],
        state = stats[src];
      legal[src] = part.ranges.flatMap(([a, b, m]) => d3.range(a, b).map((pos) => [pos, m]));
      for (const dots of [false, true]) {
        const id = dots ? "dots" : "bands";
        const row = d3
          .select("#" + id)
          .append("button")
          .attr("id", id + "-" + src)
          .attr("type", "button")
          .attr("class", "row");
        const label = dots
          ? state.kept + " / " + state.centered
          : fmt(state.blocked) + " / " + fmt(state.starts);
        row.append("span").text(named(src));
        const svg = row
          .append("svg")
          .attr("aria-hidden", "true")
          .attr("viewBox", "0 0 4096 24")
          .attr("preserveAspectRatio", "none");
        if (dots) {
          svg
            .selectAll("rect")
            .data(part.centered)
            .join("rect")
            .attr("x", (_, i) => 12 + 131 * i)
            .attr("y", 3)
            .attr("width", 111)
            .attr("height", 18)
            .attr("rx", 6)
            .attr("fill", (r) => sourceColors[r.mask ? "fitted" : r.decision])
            .append("title")
            .text((r, i) => "Candidate " + (i + 1) + " · " + desc[r.decision]);
        } else {
          svg
            .append("rect")
            .attr("width", 4096)
            .attr("y", 2)
            .attr("height", 20)
            .attr("fill", "#27394c");
          for (const [a, b, m] of part.ranges) {
            svg
              .append("rect")
              .attr("x", a)
              .attr("y", 2)
              .attr("width", b - a)
              .attr("height", 20)
              .attr(
                "fill",
                sourceColors[m === 0 ? "kept" : m === 8 ? "extra_validation" : "fitted"],
              )
              .append("title")
              .text(
                "Starts " +
                  a +
                  "–" +
                  (b - 1) +
                  " · " +
                  (m === 0
                    ? "No match"
                    : m === 8
                      ? "Expanded validation"
                      : "Training and expanded validation"),
              );
          }
        }
        svg
          .append("line")
          .attr("stroke", "white")
          .attr("stroke-width", 2.5)
          .attr("vector-effect", "non-scaling-stroke")
          .attr("y1", 0)
          .attr("y2", 24)
          .attr("visibility", "hidden");
        row.append("span").text(label);
        row.attr(
          "aria-label",
          named(src) + " · " + label + (dots ? " candidates retained" : " starts blocked"),
        );
        row.on("click", (e) => {
          const rect = svg.node().getBoundingClientRect();
          const x =
            e.detail && e.clientX >= rect.left && e.clientX <= rect.right
              ? ((e.clientX - rect.left) * 4096) / rect.width
              : null;
          let index = 0,
            candidate = 0;
          if (dots) {
            candidate = x === null ? 0 : inBounds(Math.floor(x / 131), state.centered);
            index = legal[src].findIndex(([p]) => p === part.centered[candidate].start);
          } else if (x !== null) index = d3.bisector((d) => d[0]).center(legal[src], x);
          source(src, index, candidate);
        });
      }
    }
    function mark(id, src, x) {
      for (const name of sources) {
        const selected = src === name;
        const row = d3.select("#" + id + "-" + name).attr("aria-pressed", String(selected));
        row
          .select("line")
          .attr("x1", x)
          .attr("x2", x)
          .attr("visibility", selected ? "visible" : "hidden");
      }
    }
    function showStart() {
      const src = $("domain").value,
        list = legal[src],
        i = +$("cursor").value;
      const [pos, bits] = list[i],
        row = stats[src];
      const record = matrix[src].bounds.findIndex(([a, b]) => a <= pos && pos + 129 <= b);
      const causes = cfg.exposure.filter((_, k) => bits & (1 << k)).map((k) => desc[k]);
      set("rank", "Legal start " + fmt(i + 1) + " of " + fmt(list.length));
      set(
        "decision",
        "Record " +
          (record + 1) +
          " · offsets " +
          fmt(pos) +
          "–" +
          fmt(pos + 128) +
          " · " +
          (bits
            ? "Blocked by " + causes.join(" and ").toLowerCase()
            : "No exact match across earlier splits"),
      );
      $("cursor").setAttribute("aria-valuetext", $("decision").textContent);
      $("prev").disabled = i === 0;
      $("next").disabled = i + 1 === list.length;
      $("overlap").disabled = row.blocked === 0;
      const overlap = row.blocked === list.length && row.multiple > 0;
      set("overlap", overlap ? "Next dual match" : "Next overlap");
      set(
        "counts",
        named(src) +
          " has " +
          fmt(row.clear) +
          " clear starts and " +
          fmt(row.blocked) +
          " blocked. " +
          fmt(row.multiple) +
          " matched multiple groups.",
      );
      mark("bands", src, pos);
      sync();
    }
    function showCandidate() {
      const src = $("domain").value,
        i = +$("pick").value,
        r = matrix[src].centered[i];
      let extra =
        r.mask === 9 ? " and expanded validation" : r.overlap_with ? " at " + r.overlap_with : "";
      set(
        "sample-info",
        "Record " +
          (r.record + 1) +
          " · offsets " +
          fmt(r.start) +
          "–" +
          fmt(r.start + 128) +
          " · " +
          desc[r.decision] +
          extra,
      );
      mark("dots", src, 67 + 131 * i);
      sync();
    }
    function source(src, index = 0, candidate = 0) {
      $("domain").value = $("sample-domain").value = src;
      $("cursor").max = legal[src].length - 1;
      $("cursor").value = inBounds(index, legal[src].length);
      $("pick").replaceChildren();
      const items = matrix[src].centered;
      items.forEach((r, i) => opt("pick", i, "#" + (i + 1) + " · " + desc[r.decision]));
      $("pick").value = inBounds(candidate, items.length);
      showStart();
      showCandidate();
    }
    $("history").onchange = () => {
      example();
      sync();
    };
    $("domain").onchange = $("sample-domain").onchange = (e) => source(e.target.value);
    $("cursor").oninput = showStart;
    $("prev").onclick = () => {
      $("cursor").stepDown();
      showStart();
    };
    $("next").onclick = () => {
      $("cursor").stepUp();
      showStart();
    };
    $("overlap").onclick = () => {
      const src = $("domain").value,
        list = legal[src],
        start = +$("cursor").value;
      const dual = stats[src].blocked === list.length && stats[src].multiple > 0;
      for (let n = 1; n <= list.length; n++) {
        const j = (start + n) % list.length;
        if (dual ? list[j][1] === 9 : list[j][1]) {
          $("cursor").value = j;
          showStart();
          return;
        }
      }
    };
    $("pick").onchange = showCandidate;
    $("locate").onclick = () => {
      const src = $("domain").value,
        start = matrix[src].centered[+$("pick").value].start;
      $("cursor").value = legal[src].findIndex(([a]) => a === start);
      showStart();
    };
    function table(id, rows) {
      for (const [label, ...cols] of rows) {
        const tr = d3.select("#" + id).append("tr");
        tr.append("th").attr("scope", "row").text(label);
        tr.selectAll("td")
          .data(cols)
          .join("td")
          .text((d) => d);
      }
    }
    table(
      "breakdown",
      [...sources, "overall"].map((s) => [
        named(s),
        ...["starts", "blocked", "centered", "kept", "used_records", "targets"].map((k) =>
          fmt(stats[s][k]),
        ),
      ]),
    );
    table(
      "pairs",
      report.pairs.map((p) => [
        labs(p.before) + " → " + labs(p.after),
        ...["scan", "wall", "cpu", "rss"].map((k) => ratio(p[k + "_ratio"].p50)),
      ]),
    );

    const cost = report.cost.timed;
    function duration(s) {
      return Math.floor(s / 60) + "m " + (s % 60).toFixed(1) + "s";
    }
    const overview = [
      [fmt(cost.workers), "timed workers · 20 each"],
      [fmt(cost.decisions), "decisions · 100% agreement"],
      [duration(cost.wall_s), "total worker wall time"],
      [cost.cpu_s.toFixed(2) + " s", "summed process CPU"],
      [cost.peak_mib.toFixed(1) + " MiB", "highest worker peak"],
    ];
    for (const [value, caption] of overview) {
      const box = d3.select("#totals").append("div");
      box.append("strong").text(value);
      box.append("small").text(caption);
    }
    set(
      "host",
      meta.processor +
        " · " +
        meta.machine +
        " · Python " +
        meta.python +
        " · " +
        meta.rust.split(" ").slice(0, 2).join(" ") +
        ". One worker at a time. Median one-minute host load " +
        cost.load1.p50.toFixed(1) +
        ". The eight excluded warmups took " +
        duration(report.cost.warmup.wall_s) +
        " in total. The scan timer excludes index construction. Worker times include setup, reading and output.",
    );
    const series = ["python-direct", "python-rolling", "rust-direct", "rust-rolling"];
    const colors = ["#84c8ff", "#51e1c2", "#ffbd80", "#de9bf7"];
    function chart() {
      const metric = $("metric").value,
        stat = $("percent").value;
      const isScan = metric === "scan_ms";
      $("scope").disabled = !isScan;
      const src = isScan ? $("scope").value : "overall";
      const unit =
        metric === "peak_mib" ? "MiB" : metric === "starts_per_scan_s" ? "starts/s" : "ms";
      const format = (v) =>
        v.toLocaleString("en-US", {
          maximumFractionDigits: v < 0.1 ? 4 : v < 10 ? 3 : v < 100 ? 2 : v > 999 ? 0 : 1,
        }) +
        " " +
        unit;
      function measure(r) {
        const time = src === "overall" ? d3.sum(Object.values(r.scan_ns)) : r.scan_ns[src];
        return {
          scan_ms: time / 1e6,
          wall_ms: r.wall_ns / 1e6,
          cpu_ms: (r.user_s + r.system_s) * 1e3,
          index_ms: r.index_ns / 1e6,
          peak_mib: r.peak_bytes / 2 ** 20,
          starts_per_scan_s: (stats.overall.starts * 1e9) / time,
        }[metric];
      }
      const rows = series.map((k) => {
        const summary = report.methods[k];
        return {
          name: k,
          value: (src === "overall" ? summary[metric] : summary.sources[src])[stat],
          samples: measured.filter((x) => x.method === k).map(measure),
        };
      });
      const w = Math.max(215, $("timings").clientWidth),
        gap = 78,
        top = 5,
        h = gap * 4 + 31;
      const svg = svgFor($("timings"), w, h)
        .attr("role", "img")
        .attr(
          "aria-label",
          rows.map((r) => labs(r.name) + " " + stat + " " + format(r.value)).join(". "),
        );
      const log = $("axis").value === "log";
      const lo = d3.min(rows, (r) => d3.min(r.samples)),
        hi = d3.max(rows, (r) => d3.max(r.samples));
      const x = log
        ? d3.scaleLog().domain([lo / 1.09, hi * 1.09])
        : d3.scaleLinear().domain([0, hi]).nice(4);
      x.range([10, w - 11]);
      const ticks = log ? x.ticks(24) : x.ticks(w < 425 ? 3 : 6);
      let last = -80;
      const t = ticks.filter((v) => {
        if (x(v) - last < 48 || x(v) > w - 18) return false;
        last = x(v);
        return true;
      });
      set(
        "scale-note",
        log
          ? "Log scale. Equal steps represent equal ratios. A dot plot lets small and large measurements share the same axis."
          : "Linear scale. The bar starts at zero and extends to the selected percentile.",
      );
      t.forEach((tick) => {
        svg
          .append("line")
          .attr("x1", x(tick))
          .attr("x2", x(tick))
          .attr("y1", 26)
          .attr("y2", h - 26)
          .attr("stroke", "#57758a")
          .attr("opacity", 0.28)
          .attr("stroke-dasharray", "2 4");
        svgText(
          svg,
          x(tick),
          h - 7,
          d3.format(".3~s")(tick),
          "#b4c6d6",
          12,
          x(tick) < 26 ? "start" : "middle",
        );
      });
      rows.forEach((r, i) => {
        const y = top + i * gap,
          color = colors[i],
          font = w < 340 ? 12.5 : 15;
        svgText(svg, 1, y + 14, labs(r.name), color, font).attr("font-weight", 630);
        svgText(svg, w - 2, y + 14, format(r.value), "#f1f5f9", font, "end");
        svg
          .append("rect")
          .attr("x", 8)
          .attr("y", y + 28)
          .attr("height", 18)
          .attr("width", w - 18)
          .attr("rx", 5)
          .attr("fill", "#213346");
        if (!log)
          svg
            .append("rect")
            .attr("x", 10)
            .attr("y", y + 28)
            .attr("height", 18)
            .attr("width", x(r.value) - 10)
            .attr("rx", 5)
            .attr("fill", color)
            .attr("opacity", 0.37);
        r.samples.forEach((v, j) => {
          svg
            .append("circle")
            .attr("cx", x(v))
            .attr("cy", y + 37 + ((j % 5) - 2) * 4)
            .attr("r", 3.3)
            .attr("fill", color)
            .attr("opacity", 0.8)
            .append("title")
            .text("Block " + (j + 1) + " · " + format(v));
        });
        svg
          .append("path")
          .attr("d", d3.symbol().type(d3.symbolDiamond).size(98)())
          .attr("transform", "translate(" + x(r.value) + "," + (y + 37) + ")")
          .attr("fill", "#0a1826")
          .attr("stroke", "white")
          .attr("stroke-width", 1.8)
          .append("title")
          .text(stat + " · " + format(r.value));
      });
      const label = $("metric").selectedOptions[0].textContent;
      set(
        "read-time",
        label +
          " · " +
          stat +
          " · " +
          (src === "overall" ? "all sources" : named(src)) +
          ". Python direct → rolling, " +
          format(rows[0].value) +
          " → " +
          format(rows[1].value) +
          ". Rust, " +
          format(rows[2].value) +
          " → " +
          format(rows[3].value) +
          ".",
      );
      sync();
    }
    for (const id of ["history", "metric", "scope", "percent", "axis"])
      pick(id, query.get(keys[id]));
    const src = sources.includes(query.get("source")) ? query.get("source") : "logic";
    $("ready").hidden = false;
    example();
    source(src, query.get("start"), query.get("sample"));
    chart();
    for (const id of ["metric", "scope", "percent", "axis"]) $(id).onchange = chart;
    $("notice").hidden = true;
    let w = $("timings").clientWidth;
    new ResizeObserver(() => {
      if (w !== $("timings").clientWidth) {
        w = $("timings").clientWidth;
        chart();
      }
    }).observe($("timings"));
    if (["#map", "#selection", "#cost", "#replay"].includes(location.hash))
      $(location.hash.slice(1)).scrollIntoView();
  };
  boot().catch((error) => {
    $("ready").hidden = true;
    $("notice").hidden = false;
    $("notice").textContent =
      "Could not verify the data for this view. Reload or open the downloadable files under Reproduce.";
    console.error(error);
  });
})();
