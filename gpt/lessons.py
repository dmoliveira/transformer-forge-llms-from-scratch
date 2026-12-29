"""Publish reviewed lessons in the online, offline and per-experiment reports."""

import argparse
import csv
import hashlib
import io
import json
import re
from html import escape
from pathlib import Path

SITE = Path(__file__).resolve().parents[1] / "docs"
FIELDS = ("id", "topic", "status", "title", "observed", "response", "next", "studies")
STATUSES = {"Open": "open", "Corrected": "fixed", "Tradeoff": "trade", "Measured gain": "gain"}
START = "<!-- BEGIN REVIEWED LESSONS -->"
END = "<!-- END REVIEWED LESSONS -->"
REPO = "https://github.com/dmoliveira/transformer-forge-llms-from-scratch"
# HTML destination for each report. All study links must also work from the archive.
REPORTS = {
    "decisions-001": "decisions.html",
    "decisions-002": "decisions.html",
    "active-001": "decisions.html#active-cost",
    "rules-001": "rules.html",
    "steps-001": "proofs.html",
    "arithmetic-001": "arithmetic.html#precision",
    "arithmetic-002": "arithmetic.html",
    "decoding-001": "speed.html?run=001#measured",
    "decoding-002": "speed.html?run=002#measured",
    "devices-001": "devices.html",
    "window-audit-001": "holdouts.html#inspect",
    "rescore-001": "holdouts.html#sensitivity",
    "coverage-001": "records.html",
    "packing-001": "sampling.html#efficiency",
    "sampling-001": "sampling.html#quality",
    "whole-001": "sampling.html?comparison=whole#quality",
    "scoring-001": "scoring.html?study=scoring-001#trial",
    "scoring-002": "scoring.html?study=scoring-002#trial",
    "prompt-001": "prompting.html?study=prompt-001#quality",
    "prompt-002": "prompting.html?study=prompt-002#quality",
    "practice-001": "practice.html#answers",
    "rehearsal-001": "rehearsal.html#answers",
    "curriculum-001": "curriculum.html#answers",
    "bpe-001": "bpe.html#quality",
    "dsir-001": "dsir.html#quality",
    "calibration-001": "calibration.html#quality",
    "contextual-001": "contextual.html#quality",
    "prior-001": "contextual.html#bank",
    "context-screen-001": "context-screen.html#map",
    "moment-001": "moment.html#quality",
    "projection-001": "projection.html#quality",
    "adapter-001": "adapter.html#quality",
}


def validate(entries, suites):
    """Require unique anchors, a follow-up for each result and coverage of every study."""
    seen = set()
    covered = set()
    for row in entries:
        if set(row) != set(FIELDS) or row["status"] not in STATUSES:
            raise ValueError("Incomplete entry or invalid status")
        for k in FIELDS[:-1]:
            if not isinstance(row[k], str) or not row[k].strip() or row[k][0] in "=-+@ \t\r\n":
                raise ValueError(f"Invalid or unsafe text for {k}")
        key = row["id"]
        if not re.fullmatch("[a-z][a-z0-9-]+", key) or key in seen:
            raise ValueError(f"Invalid or duplicate lesson ID {key}")
        seen.add(key)
        refs = row["studies"]
        if not isinstance(refs, list) or not refs or len(refs) != len(set(refs)) or set(refs) - suites:
            raise ValueError(f"Check the references for {key}")
        covered.update(refs)
    if missing := suites - covered:
        raise ValueError(f"Add reviewed findings for {sorted(missing)}")


def reports(site):
    output = {}
    for group in ("experiments", "studies"):
        for f in sorted((site / group).glob("*/report.json")):
            name = f.parent.name
            if name in output or not re.fullmatch(r"[a-z0-9-]+", name):
                raise ValueError(f"Ambiguous study {name}")
            if group == "experiments":
                url = "benchmarks.html?experiment=" + name
            else:
                url = REPORTS[name]
            output[name] = {
                "report": str(f.relative_to(site)),
                "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                "page": url,
            }
    return output


def as_csv(entries):
    """Include a permanent link so a row still points to its evidence outside the site."""
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=(*FIELDS, "permalink"), lineterminator="\n")
    writer.writeheader()
    for row in entries:
        url = (
            "https://dmoliveira.github.io/transformer-forge-llms-from-scratch/lessons.html#note-"
            + row["id"]
        )
        writer.writerow({**row, "studies": " ".join(row["studies"]), "permalink": url})
    return f.getvalue()


def badge(r):
    return f'<span class="finding-kind f-{STATUSES[r["status"]]}">{escape(r["status"])}</span>'


def card(r, refs):
    ids = escape(" ".join(r["studies"]))
    links = [f'<a href="{escape(refs[k]["page"])}">{escape(k)} ↗</a>' for k in r["studies"]]
    if r["id"] == "answer-switch":
        links[:0] = [
            '<a href="sampling.html?family=gpt2&amp;seed=137&amp;backend=python#ordering">First reversal ↗</a>',
            '<a href="sampling.html?comparison=whole&amp;family=gpt2&amp;seed=137&amp;backend=python#ordering">Second reversal ↗</a>',
        ]
    if r["id"] == "archive-readback":
        links[:0] = [
            f'<a href="{REPO}/blob/main/datasets/README.md#keep-a-whole-task-in-view">Resume a transfer ↗</a>',
            f'<a href="{REPO}/blob/main/test_study_bundle.py">Recovery test ↗</a>',
        ]
    if r["id"] == "latency-tails":
        links.insert(
            0,
            '<a href="scoring.html?study=scoring-001&amp;family=gpt2&amp;trace-policy=single&amp;trace-trial=4&amp;batch=58#trace">Inspect batch 58 ↗</a>',
        )
    if r["id"] == "short-worker":
        links.insert(
            0,
            '<a href="scoring.html?study=scoring-001&amp;clock=wall_s&amp;family=gpt2#worker-stages">Inspect the overhead ↗</a>',
        )
    if r["id"] == "token-drift":
        links.insert(
            0,
            '<a href="scoring.html?study=scoring-002&amp;family=gpt1#precision">Inspect individual losses ↗</a>',
        )
    if r["id"] == "score-batches":
        links.insert(
            0, '<a href="scoring.html?study=scoring-002&amp;family=gpt1&amp;change=batch&amp;clock=cpu_ms#trial">Compare CPU work ↗</a>'
        )
    if r["id"] == "short-tests":
        links.append(f'<a href="{REPO}/commit/a8438ff864a7e41254b0a4e2f84630f3b7df4e5e">Rust fix ↗</a>')
    return f'''<article class="finding" id="note-{r["id"]}" data-topic="{escape(r["topic"])}" data-status="{STATUSES[r["status"]]}" data-studies="{ids}">
  <div class="finding-meta">{badge(r)}<span>{escape(r["topic"])}</span><a href="#note-{r["id"]}" aria-label="Link to {escape(r["title"])}">#</a></div>
  <h3>{escape(r["title"])}</h3>
  <p>{escape(r["observed"])}</p>
  <dl><dt>What we learned</dt><dd>{escape(r["response"])}</dd>
  <dt>Next check</dt><dd>{escape(r["next"])}</dd></dl>
  <div class="finding-links">{" ".join(links)}</div>
</article>'''


def index(entries, refs):
    options = lambda items: "".join(f"<option>{escape(i)}</option>" for i in sorted(items))
    counts = {k: sum(r["status"] == k for r in entries) for k in STATUSES}
    filters = "".join(
        f'<button type="button" data-filter="{key}" aria-pressed="false" class="f-{key}">{name} <b>{counts[name]}</b></button>'
        for name, key in STATUSES.items()
    )
    blocks = "\n".join(card(row, refs) for row in entries)
    # Inline the reviewed fields so filtered exports also work without a server.
    data = dict(
        version=1,
        reports=refs,
        entries=entries,
        header=as_csv([]),
        csv=[as_csv([r]).partition("\n")[2] for r in entries],
    )
    payload = json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    return f"""<div class="finding-controls" id="filters" hidden>
  <div class="finding-switch" role="group" aria-label="Filter by outcome">
    <button type="button" data-filter="all" aria-pressed="true">All <b>{len(entries)}</b></button>{filters}
  </div>
  <div class="filters">
    <label>Search the notes<input id="search-notes" type="search" placeholder="Try ordering, CPU or context"></label>
    <label>Topic<select id="note-topic"><option value="">All topics</option>{options(set(r["topic"] for r in entries))}</select></label>
    <label>Study<select id="note-study"><option value="">All {len(refs)} reports</option>{options(refs)}</select></label>
    <button type="button" id="clear-notes">Reset</button>
  </div>
  <div class="finding-export">
    <p role="status" id="match-count"></p>
    <div role="group" aria-label="Download visible entries">
      <button id="save-csv" type="button">Filtered CSV ↓</button>
      <button id="save-json" type="button">Evidence JSON ↓</button>
    </div>
  </div>
  <script type="application/json" id="note-data">{payload}</script>
</div>
<div id="finding-list">{blocks}</div>"""


def excerpt(entries, suite=None):
    condition = f' data-lesson-suite="{suite}" hidden' if suite else ""
    text = []
    for item in entries:
        link = f"lessons.html#note-{item['id']}"
        text.append(f'''  <details>
    <summary>{badge(item)} {escape(item["title"])}</summary>
    <p>{escape(item["observed"])}</p>
    <p>{escape(item["response"])}</p>
    <p><strong>Next check</strong> · {escape(item["next"])} <a href="{link}">Evidence ↗</a></p>
  </details>''')
    label = "lessons.html?study=" + suite if suite else "lessons.html"
    return (
        f'''<div class="report-notes"{condition}>
  <div class="notes-nav"><strong>Lessons and failures</strong><a href="{label}">Browse the log →</a></div>
'''
        + "\n".join(text)
        + "\n</div>"
    )


def replace(content, body):
    if content.count(START) != 1 or content.count(END) != 1 or content.index(END) < content.index(START):
        raise ValueError("Expected one marked lesson summary")
    return content.split(START)[0] + START + "\n" + body + "\n" + END + content.split(END)[1]


def outputs(site, entries, refs):
    yield site / "studies/lessons.csv", as_csv(entries)
    paired = [s for s, m in refs.items() if m["report"].startswith("experiments/")]
    pages = {}
    for k, ref in refs.items():
        page = ref["page"].split("#")[0].split("?")[0]
        pages.setdefault(page, []).append(k)
    pages["mixtures.html"] = ["paired-005", "paired-006", "rescore-001"]

    def related(ids):
        return [r for r in entries if set(r["studies"]) & set(ids)]

    for name, ids in pages.items():
        f = site / name
        if name == "benchmarks.html":
            body = "\n".join(excerpt(related([s]), s) for s in paired)
        else:
            body = excerpt(related(ids))
        yield f, replace(f.read_text(), body)
    page = site / "lessons.html"
    yield page, replace(page.read_text(), index(entries, refs))


def audit(site, write=False):
    path = site / "studies/lessons.json"
    log = json.loads(path.read_text())
    refs = reports(site)
    if log["version"] != 1:
        raise ValueError("Unsupported lesson log version")
    validate(log["entries"], set(refs))
    for name, record in log["reports"].items():
        if record != refs.get(name):
            raise ValueError(
                f"Evidence changed for {name}. Review the entries and update its reference."
            )
    if set(log["reports"]) != set(refs):
        if not write:
            raise ValueError("Missing source pins. Review new entries and run with --write.")
        log["reports"] = refs
    updates = [
        (path, json.dumps(log, ensure_ascii=False, indent=2) + "\n"),
        *outputs(site, log["entries"], refs),
    ]
    stale = []
    for file, content in updates:
        if not file.is_file() or file.read_text() != content:
            if write:
                file.write_text(content)
            else:
                stale.append(file.name)
    # Rust generates the per-runtime templates from the comparison page.
    if not write:
        for name in ("benchmarks-python.html", "benchmarks-rust.html"):
            expected = (site / "benchmarks.html").read_text().split(START)[1].split(END)[0]
            if START + expected + END not in (site / name).read_text():
                stale.append(name)
    if stale:
        raise ValueError(f"Regenerate the lesson log and backend reports for {stale}")
    print(len(log["entries"]), "lessons covering", len(refs), "pinned reports")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Publish new notes and refresh report excerpts"
    )
    audit(SITE, parser.parse_args().write)
