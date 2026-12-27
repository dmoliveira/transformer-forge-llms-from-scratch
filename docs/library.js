const groupColor = {Books:"#78bfff", Math:"#55e3c3", Logic:"#ffa663", Science:"#c7a0ff"};
const comma = d3.format(",");
const short = n => n >= 1e6 ? (n / 1e6).toFixed(2) + "M" : (n / 1e3).toFixed(1) + "k";

d3.json("library.json").then(info => {
  const all = Object.entries(info.sources);
  const groups = Object.keys(groupColor);
  const totals = groups.map(group => [group, d3.sum(all.filter(([,r]) => r.group === group), ([,r]) => r.tokens.train)]);
  const figures = d3.select("#receipt");
  for (const [value, label] of [[comma(info.train_tokens),"Training tokens"],[comma(info.train_documents),"Training records"],
    [comma(info.held_out_documents),"Held-out records"],[(info.raw_bytes/1e9).toFixed(2)+" GB","Raw files · 16 shards"]]) {
    const el = figures.append("div");
    el.append("strong").text(value);
    el.append("small").text(label);
  }
  const composition = d3.select("#composition");
  const svg = composition.append("svg").attr("viewBox","0 0 380 248");
  const g = svg.append("g").attr("transform","translate(190,124)");
  const arc = d3.arc().innerRadius(84).outerRadius(111);
  const slices = d3.pie().value(d => d[1]).sort(null)(totals);
  g.selectAll("path").data(slices).join("path").attr("d",arc)
    .attr("fill", d => groupColor[d.data[0]]).append("title").text(d => d.data[0]+" · "+comma(d.value));
  const center = g.append("text").attr("text-anchor","middle").attr("fill","currentColor")
    .attr("font-size",29).attr("font-weight",750);
  const caption = g.append("text").attr("text-anchor","middle").attr("y",23).attr("fill","#cad8e5").attr("font-size",14);
  const legend = composition.append("div").attr("class","topic-legend");
  for (const [name, n] of totals) legend.append("span").style("color",groupColor[name])
    .text(name+" "+(100*n/info.train_tokens).toFixed(2)+"%");
  const buttons = d3.select("#filters").selectAll("button").data(["All",...groups]).join("button")
    .text(d=>d).on("click",(_,name)=>draw(name));
  function draw(subject) {
    buttons.attr("aria-pressed",d => subject === d);
    const entries = all.filter(([,r]) => subject==="All" || r.group===subject);
    center.text(short(d3.sum(entries,([,r])=>r.tokens.train)));
    caption.text(subject==="All" ? "training tokens" : subject+" tokens");
    g.selectAll("path").attr("opacity",d => subject==="All" || d.data[0]===subject ? 1 : 0.16);
    const grid = d3.select("#collections-list");
    grid.selectAll("*").remove();
    for (const [key,r] of entries) {
      const card = grid.append("div").attr("class","dataset").style("--tone",groupColor[r.group]);
      card.append("small").text(r.group+" / "+key);
      card.append("h3").append("a").attr("href","https://huggingface.co/datasets/"+r.repo).text(r.label+" ↗");
      card.append("p").text(r.description);
      const share = 100*r.tokens.train/info.train_tokens;
      card.append("strong").text(comma(r.tokens.train)+" tokens · "+share.toFixed(2)+"%");
      card.append("div").attr("class","track").append("div").style("width",share+"%");
      card.append("span").text(comma(r.documents.train)+" train · "+r.documents.validation+" held out");
      const details = card.append("details");
      details.append("summary").text("Source and filtering");
      details.append("p").text(r.license+" · "+r.shards.length+" file"+(r.shards.length>1?"s":"")+" · "+(r.raw_bytes/1e6).toFixed(2)+" MB");
      details.append("a").attr("href","https://huggingface.co/datasets/"+r.repo+"/tree/"+r.revision)
        .text(r.repo+" @ "+r.revision.slice(0,9));
      details.append("p").text(Object.entries(r.sampling).filter(([k])=>k!=="train")
        .map(([k,n])=>comma(n)+" "+k.replaceAll("_"," ")).join(" · "));
    }
  }
  draw("All");
}).catch(()=>d3.select("#collections-list").text("The inventory is unavailable. Open library.json or serve the docs folder over HTTP."));

d3.json("deduction.json").then(info=>{
  const grid=d3.select("#rule-fit");
  const {train}=info.documents;
  for(const [size,count] of Object.entries(info.sampling.fits.train)){
    const row=grid.append("div").style("--tone",size==="256"?"#59e3c2":"#73bdff");
    const fraction=100*count/train;
    row.append("strong").text(size+" tokens · "+fraction.toFixed(2)+"%");
    row.append("span").text(" · "+comma(count)+" complete prompts");
    row.append("div").attr("class","track").append("div").style("width",fraction+"%");
  }
}).catch(()=>d3.select("#rule-fit").text("Read the deduction manifest for context coverage."));
