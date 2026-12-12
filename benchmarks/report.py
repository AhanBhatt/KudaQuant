#!/usr/bin/env python3
"""Summarize raw CUDA event samples and generate a standalone HTML report."""
import argparse
import csv
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import median, quantiles


PATHS = {"packed": "Packed", "upstream_fp32": "Upstream FP32", "cublas_sgemv": "cuBLAS FP32"}
STYLES = """
:root { color-scheme: light; --ink: #132232; --muted: #4b6072; --line: #d8e4ec;
        --panel: #fff; --bg: #eff5f8; --packed: #007b74; --upstream: #4574a2; --blas: #8b5470; }
* { box-sizing: border-box; }
body { background: var(--bg); color: var(--ink); margin: 0;
       font: 16px/1.5 system-ui, sans-serif; }
main { width: min(1100px, 100% - 2rem); margin: 2.5rem auto 4rem; }
header { background: #102e42; color: #fff; padding: clamp(1.4rem, 5vw, 3rem);
         border-radius: 1rem; }
header p { margin: .45rem 0; color: #d6e4ed; }
header p:last-child { max-width: 68ch; }
h1 { font-size: clamp(2rem, 6vw, 3.25rem); line-height: 1.1; margin: 0 0 .75rem; }
h2 { font-size: 1.38rem; margin: 0 0 .25rem; }
h3 { font-size: 1rem; margin: .9rem 0 .35rem; }
small { color: var(--muted); font-size: .82rem; }
section { background: var(--panel); padding: 1.3rem; border: 1px solid var(--line);
          border-radius: .8rem; margin-top: 1.1rem; }
.charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 25rem), 1fr));
          gap: 1.1rem; }
.bar { display: grid; grid-template-columns: 7.6rem 1fr 4.6rem; gap: .55rem;
       align-items: center; margin: .24rem 0; font-size: .83rem; }
.bar b { text-align: right; font-variant-numeric: tabular-nums; }
.track { background: #edf2f6; border-radius: .25rem; height: .6rem; }
.fill { display: block; height: 100%; border-radius: .25rem; }
.packed { background: var(--packed); } .upstream_fp32 { background: var(--upstream); }
.cublas_sgemv { background: var(--blas); }
.table { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: .88rem; }
caption { text-align: left; color: var(--muted); margin: .25rem 0 .5rem; }
th, td { padding: .55rem .6rem; border-bottom: 1px solid var(--line); text-align: left; }
tbody tr:nth-child(3n+1) { background: #e9f7f5; }
.num { font-variant-numeric: tabular-nums; white-space: nowrap; }
ul { padding-left: 1.2rem; } li + li { margin-top: .4rem; }
"""


def summarize(source):
    grouped = defaultdict(list)
    with source.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            grouped[(row["shape"], row["backend"])].append(row)
    summary = defaultdict(dict)
    for (shape, path), rows in grouped.items():
        first = rows[0]
        times = [float(row["latency_us"]) for row in rows]
        deciles = quantiles(times, n=10, method="inclusive")
        summary[shape][path] = {
            "source": "GGUF tensor" if first["tensor"] != "synthetic" else "Synthetic weights",
            "shape": f'{first["rows"]} × {first["cols"]}',
            "format": first["format"],
            "mib": int(first["weight_allocation_bytes"]) / (1 << 20),
            "median": median(times), "p10": deciles[0], "p90": deciles[-1],
            "error": float(first["max_abs"]), "relative": float(first["relative_l2"]),
            "samples": len(rows), "launches": int(first["launches"]),
        }
    return summary


def chart(data, key, title, unit):
    scale = max(row[key] for paths in data.values() for row in paths.values())
    html = [f"<section><h2>{title}</h2><small>{unit} · common scale across shapes</small>"]
    for name, paths in data.items():
        row = paths["packed"]
        html.append(f'<h3>{escape(name)} <small>{row["shape"]} · {row["format"]}</small></h3>')
        for path, label in PATHS.items():
            val = paths[path][key]
            html.append(f'<div class="bar"><span>{label}</span><span class="track" aria-hidden="true">'
                        f'<i class="fill {path}" style="width:{100 * val / scale:.2f}%"></i>'
                        f'</span><b>{val:.2f}</b></div>')
    return "".join(html) + "</section>"


def render(data, device):
    rows = []
    for name, paths in data.items():
        for path, label in PATHS.items():
            r = paths[path]
            rows.append(
                f"<tr><td>{escape(name)}</td><td>{r['source']}</td><td>{label}</td>"
                f'<td class="num">{r["p10"]:.2f}–{r["p90"]:.2f}</td>'
                f'<td class="num">{r["error"]:.2e}</td><td class="num">{r["relative"]:.2e}</td></tr>'
            )
    m = next(iter(data.values()))["packed"]
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>KudaQuant benchmark report</title><style>{STYLES}</style>
<main><header>
<h1>KudaQuant benchmarks</h1>
<p>{escape(device)}</p>
<p>Single-vector GEMV with GGUF Q8_0 and Q5_K weights, using the same packed kernel sources as EwokOS KUDA.</p>
</header>
<div class="charts">{chart(data, "mib", "Device weight allocation", "MiB")}
{chart(data, "median", "Median CUDA latency", "µs per GEMV")}</div>
<section><h2>Timing spread and numerical error</h2><div class="table"><table>
<caption>Errors against independently unpacked weights with an FP64 dot product.</caption>
<thead><tr><th>Shape</th><th>Weight source</th><th>Backend</th>
<th>p10–p90 (µs)</th><th>Max abs. error</th><th>Relative L2</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div></section>
<section><h2>Measurement method</h2><ul>
<li>{m['samples']} CUDA-event batches per shape and backend, {m['launches']} GEMVs per batch, after 32 warm-up launches.
Backend order rotates across batches. Timings include gaps between device launches in each batch.</li>
<li>The two FP32 paths share weights dequantized once at load time. cuBLAS uses pedantic FP32 SGEMV.
The two FFN tests use seeded synthetic GGUF blocks in the model's FFN shapes.</li>
<li>Weight allocation is the CUDA driver address-range size. The CSV also gives the shared input and
output allocation. CUDA context, library internals, and host memory are outside these figures.</li>
<li>Repeated launches can reuse cached data. Small and large matrices exercise different cache regimes.</li>
</ul></section></main></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--device", default="RTX 5070 Laptop GPU · Windows 11 / WSL2 · CUDA 13.3")
    args = parser.parse_args()
    data = summarize(args.csv)
    if args.output:
        args.output.write_text(render(data, args.device), encoding="utf-8")
    else:
        print(f"{'Shape':<19} {'Backend':<15} {'Weight MiB':>10} {'Median us':>10} {'Relative L2':>12}")
        for name, paths in data.items():
            for path, label in PATHS.items():
                r = paths[path]
                print(f"{name:<19} {label:<15} {r['mib']:>10.2f} {r['median']:>10.2f} {r['relative']:>12.2e}")


if __name__ == "__main__":
    main()
