"""Prepare the RuleTaker training split separately from the frozen twelve-source benchmark."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq

from .library import checksum, fingerprint, mirror
from .prepare import fetch
from .tokenizer import load_tokenizer, SHA256

PIN = Path(__file__).parents[1] / "datasets/deduction.json"
SOURCE = json.loads(PIN.read_text())
SPLITS = ("train", "validation", "test")
PACK = Path("packed/ruletaker/v1")
RAW = Path("raw/ruletaker/train.parquet")
LABELS = {"entailment":"yes", "not entailment":"no"}
FORMAT = 1


def theory_id(context):
    # RuleTaker sentences end in a period. Group reordered, case-insensitive facts as well.
    sentences = [" ".join(x.casefold().split()) for x in context.split(".") if x.strip()]
    if not sentences:
        raise ValueError("Empty theory")
    return fingerprint(" . ".join(sorted(set(sentences))))


def partition(group):
    bucket = int.from_bytes(group[:8],"little") % 100
    return "validation" if bucket < 2 else "test" if bucket < 4 else "train"


def files(root):
    for path in (RAW,"tokenizer.json","deduction.json",PACK/"manifest.json",
                 *(PACK/f"{s}.bin" for s in SPLITS),"index.html","SHA256SUMS"):
        file = root/path
        if not file.is_file() or file.is_symlink():
            raise ValueError(f"Missing file {path}")
        yield file


def pairs(path, stats):
    seen, contexts = {}, set()
    last = None
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512, use_threads=False):
        for row in batch.to_pylist():
            context, q, label = row["context"],row["question"],row["label"]
            stats["rows"]+=1
            if context!=last:
                clean=" ".join(context.split())
                group=theory_id(clean)
                part=partition(group)
                last=context
            q=" ".join(q.split())
            if not q or label not in LABELS:
                raise ValueError("Invalid RuleTaker row")
            identity=hashlib.sha256(group+fingerprint(q)).digest()
            if identity in seen:
                if seen[identity]!=label:
                    raise ValueError("Conflicting labels for one theory and claim")
                stats["duplicates"]+=1
                continue
            seen[identity]=label
            if group not in contexts:
                contexts.add(group)
                stats["theories"][part]+=1
            yield part,clean,q,LABELS[label]


def pack(root, tokenizer):
    target=root/PACK
    if target.exists():
        info=json.loads((target/"manifest.json").read_text())
        if (info["source"] != SOURCE or info["format"] != FORMAT or info["tokenizer_sha256"] != SHA256 or
            any(checksum(target/f"{s}.bin") != info["checksums"][s] for s in SPLITS)):
            raise ValueError("Snapshot changed. Use a fresh root.")
        return info
    target.parent.mkdir(parents=True,exist_ok=True)
    stats=dict(rows=0,duplicates=0,theories=Counter(),labels={s:Counter() for s in SPLITS},
               fits={s:Counter({str(w):0 for w in (32,128,256,512)}) for s in SPLITS})
    with TemporaryDirectory(dir=target.parent) as tmp:
        work=Path(tmp)
        with ExitStack() as stack:
            handles={s:stack.enter_context((work/f"{s}.bin").open("wb")) for s in SPLITS}
            previous=None
            answers={a:tokenizer.encode(a+".").ids for a in LABELS.values()}
            # Token boundaries separate independent words. Cache repeated theories.
            for part,context,q,answer in pairs(root/RAW,stats):
                if context!=previous:
                    header=tokenizer.encode("Facts: "+context+" Claim:").ids
                    previous=context
                claim=tokenizer.encode(q+" Follows?").ids
                length=len(header)+len(claim)
                ids=header+claim+answers[answer]
                if 40477 in ids:
                    raise ValueError("Unexpected separator")
                stats["labels"][part][answer]+=1
                for width in stats["fits"][part]:
                    stats["fits"][part][width]+=int(length<=int(width))
                handles[part].write(np.array(ids+[40477],dtype="<u2").tobytes())
        info=dict(format=FORMAT,file=RAW.as_posix(),sha256=SOURCE["shard"]["lfs"]["sha256"],source=SOURCE,
                  tokenizer_sha256=SHA256,sampling=stats,documents={s:sum(stats["labels"][s].values()) for s in SPLITS},
                  tokens={s:(work/f"{s}.bin").stat().st_size//2 for s in SPLITS},
                  checksums={s:checksum(work/f"{s}.bin") for s in SPLITS})
        if not all(info["documents"].values()) or sum(info["documents"].values())+stats["duplicates"]!=stats["rows"]:
            raise ValueError("Incomplete split")
        (work/"manifest.json").write_text(json.dumps(info,indent=2)+"\n")
        work.rename(target)
    return info


def index(root, info):
    (root/"deduction.json").write_bytes(PIN.read_bytes())
    details="".join(f'<tr><td>{s}</td><td>{info["sampling"]["theories"][s]:,}</td>'
                    f'<td>{info["documents"][s]:,}</td><td>{info["tokens"][s]:,}</td></tr>' for s in SPLITS)
    (root/"index.html").write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>RuleTaker · Transformer Forge</title>
    <style>body{{background:#0a1520;color:#d9e4f1;margin:8vh auto;width:90%;max-width:880px;font:17px/1.6 system-ui}}
    h1,small{{color:#ffc276}}h1{{font-size:clamp(2rem,6vw,3.5rem);margin:.25em 0}}a{{color:#62e6c8}}table{{width:100%;border-collapse:collapse}}
    td,th{{padding:.65rem;text-align:right;border-bottom:1px solid #334654;font-variant-numeric:tabular-nums}}
    :is(th,td):first-child{{text-align:left}}div{{overflow:auto}}</style>
    <small>TRANSFORMER FORGE / LOGIC SUPPLEMENT</small><h1>RuleTaker</h1>
    <p>Each record asks if a claim follows from the given facts and rules. We keep the same theories together across splits.
    The three splits below all come from the upstream training file.</p>
    <div><table><tr><th>Split</th><th>Theories</th><th>Claims</th><th>Tokens</th></tr>{details}</table></div>
    <p>Use a long enough context for reasoning. Only {info["sampling"]["fits"]["train"]["32"]:,} training claims have a full prompt of at most 32 tokens.</p>
    <p><a href="{RAW}">Training Parquet</a> · <a href="{PACK}/train.bin">Packed IDs</a> · <a href="{PACK}/manifest.json">Manifest</a> · <a href="SHA256SUMS">Checksums</a></p>
    <p><a href="https://huggingface.co/datasets/tasksource/ruletaker">Source and terms</a> · <a href="https://doi.org/10.24963/ijcai.2020/537">Clark, Tafjord and Richardson, 2020</a></p></html>''')
    # The checksum file itself is excluded from the receipt.
    (root/"SHA256SUMS").touch()
    lines=[f"{checksum(p)}  {p.relative_to(root)}\n" for p in files(root) if p.name!="SHA256SUMS"]
    (root/"SHA256SUMS").write_text("".join(lines))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--mirror",type=Path,help="Existing empty or matching supplement directory")
    args=parser.parse_args()
    root=args.root
    tokenizer=load_tokenizer(root)
    fetch(SOURCE,SOURCE["shard"],root/RAW)
    info=pack(root,tokenizer)
    print(info["tokens"],info["documents"],info["sampling"],flush=True)
    index(root,info)
    if args.mirror:
        mirror(root,args.mirror,files=files)
        print("Verified",sum(1 for _ in files(root)),"files",sum(p.stat().st_size for p in files(root)),"bytes")


if __name__=="__main__":
    main()
