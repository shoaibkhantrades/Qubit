"""python -m qb.charts [--write-docs]: print the chart catalog, or refresh the generated table in docs/CLAUDE.md."""
import sys
from pathlib import Path

from . import catalog_md, catalog_text

START, END = "<!-- charts:start -->", "<!-- charts:end -->"


def sync(path, write=False):
    """True when the table between the markers in `path` is current (write=True rewrites it)."""
    s = Path(path).read_text("utf-8")
    a, b = s.index(START) + len(START), s.index(END)
    new = s[:a] + "\n" + catalog_md() + "\n" + s[b:]
    if write and new != s:
        Path(path).write_text(new, "utf-8", newline="\n")
    return new == s


if __name__ == "__main__":
    if "--write-docs" in sys.argv:
        docs = Path(__file__).resolve().parents[2] / "docs" / "CLAUDE.md"
        print("docs/CLAUDE.md updated" if not sync(docs, True) else "docs/CLAUDE.md already current")
    else:
        print(catalog_text())
