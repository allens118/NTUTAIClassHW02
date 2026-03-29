import argparse
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="report_final.md")
    p.add_argument("--output-dir", default="outputs/report_images")
    p.add_argument("--lines-per-page", type=int, default=42)
    p.add_argument("--chars-per-line", type=int, default=95)
    return p.parse_args()


def wrap_lines(lines: list[str], width: int) -> list[str]:
    out = []
    for line in lines:
        if not line.strip():
            out.append("")
            continue
        chunks = textwrap.wrap(line, width=width, replace_whitespace=False, drop_whitespace=False)
        out.extend(chunks if chunks else [""])
    return out


def render(page_lines: list[str], page_no: int, total: int, out_path: Path) -> None:
    fig = plt.figure(figsize=(12, 8), dpi=160)
    ax = fig.add_subplot(111)
    ax.axis("off")
    ax.text(0.01, 0.98, f"HW2 Report Page {page_no}/{total}", fontsize=14, va="top", ha="left", fontweight="bold")
    ax.text(0.01, 0.93, "\n".join(page_lines), fontsize=10, va="top", ha="left", family="monospace")
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    in_path = Path(args.input)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    text = in_path.read_text(encoding="utf-8")
    lines = wrap_lines(text.splitlines(), args.chars_per_line)

    pages = [lines[i:i + args.lines_per_page] for i in range(0, len(lines), args.lines_per_page)]
    for i, page in enumerate(pages, start=1):
        out_path = out_dir / f"report_page_{i:02d}.png"
        render(page, i, len(pages), out_path)
        print(f"generated: {out_path}")


if __name__ == "__main__":
    main()
