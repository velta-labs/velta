"""Print saved benchmark results as Markdown tables.

Usage, from the repository root:

python -m bench.report                      # bench/baseline.json
python -m bench.report run.json             # a file saved by bench.bench --save
python -m bench.report --versus ORT --threads 4
"""

import argparse
import json
from pathlib import Path

BASELINE = Path(__file__).with_name("baseline.json")
NAMES = {
    "Torch": "PyTorch",
    "ORT": "ONNX Runtime",
    "ORT-i8": "ONNX Runtime INT8",
    "Velta-f32": "Velta float32",
    "Velta-i8": "Velta BF16/INT8",
    "Velta-i8-fast": "Velta BF16/INT8 (fast)",
    "Velta-i8-cuda": "Velta CUDA (exact)",
    "Velta-i8-cuda-fast": "Velta CUDA (fast)",
    "Velta-i8-metal": "Velta Metal (exact)",
    "Velta-i8-metal-fast": "Velta Metal (fast)",
    "Velta-i8-run_numpy": "Velta NumPy (bf16-int8)",
    "Velta-f32-run_numpy": "Velta NumPy (float32)",
    "Velta-i8-simulate": "Velta arena sim (bf16-int8)",
    "Velta-f32-simulate": "Velta arena sim (float32)",
}


def number(value, digits=2):
    if value is None:
        return "–"
    if abs(value) >= 100:
        return f"{value:,.0f}"
    return f"{value:.{1 if abs(value) >= 10 else digits}f}"


def table(section, versus="Torch", threads=None, base=None):
    """Return Markdown lines for one section ({workload: {engine: {threads: row}}})."""
    engines = [e for workload in section.values() for e in workload.values()]
    counts = sorted({t for e in engines for t in e if t.isdigit()}, key=int)
    t = str(threads) if threads else counts[-1]
    files = any("file_mib" in e for e in engines)
    compare = any(versus in workload for workload in section.values())
    ref_t = "1" if "-cuda" in versus else t
    head = ["Workload", "Engine", *["File MiB"] * files]
    head += [f"{n}T ms" for n in counts] + ["Host RSS MiB"]
    head += [f"vs {NAMES.get(versus, versus)} ({ref_t}T)"] * compare
    head += ["vs baseline"] * (base is not None)
    lines = ["| " + " | ".join(head) + " |", "|---|---|" + "---:|" * (len(head) - 2)]

    def ratio(old, new):
        return f"{old / new:.2f}×" if old and new else "–"

    for name, workload in section.items():
        other = workload.get(versus, {}).get(ref_t, {}).get("median_ms")
        for engine, rows in workload.items():
            selected = "1" if "-cuda" in engine else t
            row = rows.get(selected, {})
            ms = row.get("median_ms")
            cells = [name, NAMES.get(engine, engine)]
            cells += [number(rows.get("file_mib"))] * files
            cells += [number(rows.get(n, {}).get("median_ms")) for n in counts]
            cells.append(number(row.get("peak_rss_mib"), 1))
            cells += [ratio(other, ms)] * compare
            if base is not None:
                old = base.get(name, {}).get(engine, {}).get(selected, {})
                if old.get("identity") != row.get("identity"):
                    old = {}
                cells.append(ratio(old.get("median_ms"), ms))
            lines.append("| " + " | ".join(cells) + " |")
    note = "RSS and speedups use" if compare or base is not None else "RSS uses"
    note += f" {t} CPU thread{'s' if t != '1' else ''}"
    if any("-cuda" in e for workload in section.values() for e in workload):
        note += " and one host thread for CUDA. RSS excludes GPU memory"
    return [note + ".", "", *lines]


def report(data, versus="Torch", threads=None, base=None):
    """Render a baseline or saved run. Speedups divide the other median by this one."""
    lines = []
    if "native" in data:
        native = data["native"]
        lines += [
            f"Measured on an {data['machine']} and {native['gpu']}.",
            f"Native Velta runs on {native['date']} used {native['models']} samples per model "
            f"and {native['synthetic']} per synthetic layer. "
            f"External runs on {data['date']} used {data['samples']} samples.",
            "",
        ]
    elif "machine" in data:
        lines += [
            f"Machine: {data['machine']}, {data['date']}, {data['samples']} samples.",
            "",
        ]
    titles = {"models": "Models", "synthetic": "Synthetic layers"}
    for key, title in titles.items():
        if data.get(key):
            old = None if base is None else base.get(key, {})
            lines += [f"## {title}", "", *table(data[key], versus, threads, old), ""]
    return "\n".join(lines).rstrip() + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "files", nargs="*", type=Path, help="saved results (default baseline)"
    )
    parser.add_argument(
        "--versus", default="Torch", help="engine for the speedup column"
    )
    parser.add_argument("--threads", type=int, help="thread count for RSS and speedups")
    parser.add_argument(
        "--compare", type=Path, default=None, help="baseline for saved runs"
    )
    args = parser.parse_args(argv)
    if not args.files:
        print(
            report(json.loads(BASELINE.read_text()), args.versus, args.threads), end=""
        )
        return
    base = None if args.compare is None else json.loads(args.compare.read_text())
    for path in args.files:
        data = json.loads(path.read_text())
        print(f"# {path.name}\n\n{report(data, args.versus, args.threads, base)}")


if __name__ == "__main__":
    main()
