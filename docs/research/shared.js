"use strict";
// Small DOM helpers shared by the research pages and reading library. All data comes from this site.
const get = id => document.getElementById(id);
const github = "https://github.com/dmoliveira/transformer-forge-llms-from-scratch";
const int = d3.format(",d"), percent = d3.format(".1%"), decimal = d3.format(".4f"), change = d3.format("+.4f");
const titleCase = word => word[0].toUpperCase() + word.slice(1);
const mint = "#68e4ca", amber = "#ffa357", lilac = "#c3abff", pale = "#bbd7eb";
const hasMotion = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function tag(kind, cls, ...children) {
  const element = document.createElement(kind);
  if (cls) element.className = cls;
  element.append(...children);
  return element;
}
function link(url, label, cls) {
  const a = tag("a", cls, label);
  a.href = url;
  return a;
}
function options(id, choices, current) {
  const select = get(id);
  select.replaceChildren(...choices.map(([key, label]) => new Option(label, key)));
  if (current !== undefined) select.value = current;
}
function switches(id, choices) {
  const box = get(id);
  box.replaceChildren(...choices.map(([v, text]) => {
    const button = tag("button", "", text);
    button.dataset.value = v;
    return button;
  }));
}
function selectSwitch(id, value) {
  for (const b of get(id).querySelectorAll("button")) b.setAttribute("aria-pressed", b.dataset.value === value);
}
function wireSwitch(id, fn, initial) {
  get(id).addEventListener("click", event => {
    const button = event.target.closest("button");
    if (!button) return;
    selectSwitch(id, button.dataset.value);
    fn(button.dataset.value);
  });
  selectSwitch(id, initial);
  fn(initial);
}
function figures(items) {
  get("overview").replaceChildren(...items.map(([url, n, caption]) => {
    const item = link(url, tag("strong", "", n));
    item.append(tag("small", "", caption));
    return item;
  }));
}
function table(id, heading, columns, data) {
  const body = tag("tbody");
  const head = tag("tr");
  for (const name of columns) {
    const th = tag("th", "", name);
    th.scope = "col";
    head.append(th);
  }
  for (const row of data) {
    const tr = tag("tr");
    row.forEach((value, i) => {
      const cell = tag(i === 0 ? "th" : "td", "", value);
      if (i === 0) cell.scope = "row";
      tr.append(cell);
    });
    body.append(tr);
  }
  const wrapper = get(id);
  const grid = tag("table", "", tag("thead", "", head), body);
  grid.setAttribute("aria-label", heading);
  wrapper.tabIndex = 0;
  wrapper.setAttribute("role", "region");
  wrapper.setAttribute("aria-label", heading + ". Scroll horizontally for additional columns.");
  wrapper.replaceChildren(grid);
  return body;
}
function diagram(id, width, height, label) {
  get(id).replaceChildren();
  return d3.select("#" + id).append("svg").attr("role","img").attr("aria-label",label)
    .attr("viewBox", [0,0,width,height]);
}
function bar(fraction, color = mint) {
  const strip = tag("span","bar");
  strip.style.width = 100 * fraction + "%";
  strip.style.background = color;
  strip.style.minWidth = fraction ? "1px" : 0;
  return tag("span", "track", strip);
}
function showError(error) {
  console.error(error);
  const notice = get("notice");
  notice.hidden = false;
  notice.textContent = "Some measurements could not be loaded. Reload the page or serve the docs directory over HTTP.";
  get("main").prepend(notice);
}
const json = file => d3.json(file + ".json");
const atlas = {};
async function loadAtlas() {
  const files = ["techniques","references","work","sources"];
  const data = await Promise.all(files.map(name => json("research/" + name)));
  files.forEach((file, i) => {atlas[file] = data[i];});
  atlas.suites = await json("experiments/index");
}
function technique(id, label) {
  return link("techniques.html#t-" + id, label || atlas.techniques[id].name);
}
function candidateId(item) {
  return "candidate-"+item.name.toLowerCase().replace(/[^a-z0-9]+/g,"-").replace(/-$/,"");
}
function paper(id) {
  const ref = atlas.references[id];
  const a=link(ref.url,ref.name + " ↗","paper");
  a.title=ref.title || ref.name;
  return a;
}
function issue(key) {
  const group = atlas.work[key];
  return link(github + "/issues/" + group.issue, "Issue #" + group.issue + " ↗");
}
function sourceLinks(ids) {
  return tag("div", "links", ...ids.map(id => technique(id)));
}
function scrollHere(el) {
  if (el) requestAnimationFrame(() => el.scrollIntoView({block:"start"}));
}
function onWidth(id, fn) {
  let width = get(id).clientWidth;
  const tracker = new ResizeObserver(([entry]) => {
    if (Math.floor(entry.contentRect.width) === width) return;
    width = Math.floor(entry.contentRect.width);
    if (width) fn();
  });
  tracker.observe(get(id));
}
// Revoke the old URL when a reader changes a filter or selects another suite.
function csv(id, name, records) {
  const a=get(id);
  if (a.href.startsWith("blob:")) URL.revokeObjectURL(a.href);
  const payload=d3.csvFormat(records)+"\n";
  a.href=URL.createObjectURL(new Blob([payload],{type:"text/csv;charset=utf-8"}));
  a.download=name+".csv";
}

// A reference can supply a method for one experiment and context for another.
function authorYear(ref) {
  if (!ref.authors) return ref.publisher;
  const surnames = ref.authors.map(name => name.split(",")[0]);
  const label = surnames.length > 2 ? surnames[0]+" et al." : surnames.join(" & ");
  return label + " · " + ref.year;
}
function sourceRole(method, id) {
  if (atlas.references[id].kind === "Guide") return "API guide";
  return method.methodSources.includes(id) ? "Method" : "Background";
}

// The planner is a reading list, independent of which papers have a recorded venue.
function plannerPapers(routes) {
  return new Set(Object.values(routes).flatMap(({steps,counterpoint})=>[
    counterpoint, ...steps.flatMap(id=>atlas.techniques[id].methodSources)
  ]));
}
