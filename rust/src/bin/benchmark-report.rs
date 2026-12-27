//! Build the backend pages or package an experiment as a standalone HTML report.
use anyhow::{ensure, Context, Result};
use clap::{Parser, ValueEnum};
use serde_json::{json, Value};
use std::{fs, path::PathBuf};

#[derive(Clone, Copy, ValueEnum)]
enum View {
    Rust,
    Python,
    Compare,
}

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "docs")]
    site: PathBuf,
    /// Refresh the two backend pages from the comparison template.
    #[arg(long, conflicts_with = "output")]
    pages: bool,
    /// Write a self-contained HTML file for one experiment.
    #[arg(long, required_unless_present = "pages")]
    output: Option<PathBuf>,
    #[arg(long, default_value = "paired-001")]
    experiment: String,
    #[arg(long, value_enum, default_value = "rust")]
    view: View,
}

fn page(template: &str, view: View) -> String {
    let (key, title) = match view {
        View::Rust => ("rust", "Rust"),
        View::Python => ("python", "Python"),
        View::Compare => return template.to_owned(),
    };
    template
        .replace(
            "<body data-view=\"compare\">",
            &format!("<body data-view=\"{key}\">"),
        )
        .replace("<title>GPT-1", &format!("<title>{title} · GPT-1"))
        .replace(
            "Compare Python and Rust training",
            &format!("Explore {title} training"),
        )
}

fn main() -> Result<()> {
    let args = Args::parse();
    let read = |name: &str| fs::read_to_string(args.site.join(name));
    let template = read("benchmarks.html")?;
    if args.pages {
        for (name, view) in [("rust", View::Rust), ("python", View::Python)] {
            fs::write(
                args.site.join(format!("benchmarks-{name}.html")),
                page(&template, view),
            )?;
        }
        return Ok(());
    }

    let id = &args.experiment;
    ensure!(
        !id.is_empty()
            && id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_'),
        "Invalid experiment ID"
    );
    let report: Value = serde_json::from_str(&read(&format!("experiments/{id}/report.json"))?)?;
    ensure!(report["id"] == id.as_str(), "Experiment ID mismatch");
    let history: Value = serde_json::from_str(&read("experiments/history.json")?)?;
    let snapshot =
        json!({"index.json": [id], "history.json": history, (format!("{id}/report.json")): report});
    // Keep JSON data inert even if a label contains a closing script tag.
    let data = snapshot.to_string().replace('<', "\\u003c");
    let mut html = page(&template, args.view);
    for name in ["style.css", "benchmarks.css"] {
        let css = read(name)?.replace("url(\"assets/bench.png\")", "none");
        html = html.replace(
            &format!("<link rel=\"stylesheet\" href=\"{name}\">"),
            &format!("<style>{css}</style>"),
        );
    }
    for name in ["assets/d3.v7.min.js", "benchmarks.js"] {
        html = html.replace(&format!("<script src=\"{name}\" defer></script>"), "");
    }
    let scripts = format!(
        r#"<script id="embedded-data" type="application/json">{data}</script>
<script>{}</script>
<script>{}</script>"#,
        read("assets/d3.v7.min.js")?,
        read("benchmarks.js")?
    );
    html = html.replace("</body>", &format!("{scripts}\n</body>"));
    let output = args.output.context("Missing output file")?;
    fs::write(&output, html)?;
    println!("Wrote {}", output.display());
    Ok(())
}
