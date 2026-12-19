"""Render the two public primary metrics from the V17 session as a static SVG."""
import csv
from pathlib import Path
from zipfile import ZipFile


def render():
    run, = Path("results/v17/public").glob("*.zip")
    with ZipFile(run) as archive:
        rows = csv.DictReader(archive.read("results/medians.csv").decode().splitlines())
        primary = {(r["trace"], r["arm"]): float(r[r["primary"]]) for r in rows}

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 222" role="img">',
        '<title>V17 and FIFO, median of three public T4 replays per arm</title>',
        '<rect width="960" height="222" rx="14" fill="#101d31"/>',
        '<g font-family="system-ui, sans-serif" fill="#f3f6ff">',
        '<text x="28" y="32" font-size="14" fill="#adbed5">PUBLIC T4   /   SEED 170001   /   MEDIAN OF THREE REPLAYS</text>',
        '<path d="M480 53V198" stroke="#344760"/>',
    ]
    for x, trace, label in [(28, "burst", "Burst · first token p95"),
                            (506, "pressure", "Pressure · steady gap p95")]:
        fifo = primary[trace, "FIFO"]
        saved = 100 * (1 - primary[trace, "V17"] / fifo)
        svg.append(f'<text x="{x}" y="76" font-size="21" font-weight="600">{label}</text>')
        for y, arm, color in [(112, "FIFO", "#9aafcb"), (148, "V17", "#5ce0c1")]:
            value = primary[trace, arm]
            width = 220 * value / fifo
            svg.extend([
                f'<text x="{x}" y="{y}" font-size="16">{arm}</text>',
                f'<rect x="{x+57}" y="{y-14}" width="{width:.2f}" height="16" rx="4" fill="{color}"/>',
                f'<text x="{x+424}" y="{y}" text-anchor="end" font-size="17">{value:,.2f} ms</text>',
            ])
        svg.append(f'<text x="{x}" y="190" font-size="16" fill="#5ce0c1">{saved:.1f}% lower than same-session FIFO</text>')
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    Path("docs/study/public-comparison.svg").write_text(render(), encoding="utf8", newline="\n")
