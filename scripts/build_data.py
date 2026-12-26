#!/usr/bin/env python3
"""Rebuilds data/cases.csv from the OutbreakTrees source file.

The source is ``Tree_Creation.Rmd`` of
https://github.com/DrakeLab/taube-transmission-trees, which holds every tree
as YAML, and ``tree_metadata.csv`` from the same repository, which names each
tree's disease. The data is CC0; see data/SOURCE.md.

Usage:
    python scripts/build_data.py --source Tree_Creation.Rmd \
                                 --metadata tree_metadata.csv
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import re
from pathlib import Path

import yaml

MISSING = {"unknown", "unkown", "none", "nan", "", "n/a", "na", "asymptomatic", "?"}
TREE_BLOCK = re.compile(
    r"^([a-z]{3}\.\d{4}\.[a-z0-9]+\.\d+\.\d+)\.y\s*<-\s*\n?'(.*?)'\s*$",
    re.DOTALL | re.MULTILINE,
)
# One tree's disease code appears nowhere in the metadata table.
EXTRA_CODES = {"htv": "Hantavirus"}
AMBIGUOUS = re.compile(r"[()]|\bor\b|before|after|~|\?|\+|[-\u2013]")


def walk(node: dict, name: str, parent: str | None, rows: list, tree: str) -> None:
    """Flattens one YAML tree into rows of case and infector."""
    rows.append(
        {
            "tree": tree,
            "case": name,
            "parent": parent or "",
            "onset": node.get("onset", ""),
            "age": node.get("age", ""),
            "sex": node.get("sex", ""),
            "context": node.get("cont", ""),
        }
    )
    for key, value in node.items():
        if isinstance(value, dict):
            walk(value, key, name, rows, tree)


def parse_date(text: str, year0: int) -> dt.date | None:
    """Reads one onset date, taking the start of a range such as 3/1-3/8."""
    text = re.sub(
        r"\(([^)]*)\)", lambda m: (re.findall(r"\d+", m.group(1)) or [""])[0], text
    )
    text = re.split(r"\s*(?:[-\u2013]|to|or)\s*", text)[0]
    nums = [int(x) for x in re.findall(r"\d+", text)]
    if len(nums) < 2:
        return None
    month, day = nums[:2]
    year = nums[2] if len(nums) > 2 else year0
    if year < 100:
        year += 2000 if year < 70 else 1900
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return None
    try:
        return dt.date(year, month, day)
    except ValueError:
        return None


def to_days(rows: list[dict]) -> None:
    """Fills each row's ``day``, the onset as a number of days.

    A tree records onsets either as calendar dates or as day numbers counted
    from its own start, never both, so the style is decided per tree. Where a
    tree's dates carry no year and run past New Year, the early ones are moved
    into the following year.
    """
    by_tree: dict[str, list[dict]] = {}
    for row in rows:
        by_tree.setdefault(row["tree"], []).append(row)
    for tree, group in by_tree.items():
        year0 = int(tree.split(".")[1])
        known = [
            r
            for r in group
            if str(r["onset"]).strip().strip('"').lower() not in MISSING
        ]
        texts = [str(r["onset"]).strip().strip('"').lower() for r in known]
        numeric = sum(bool(re.fullmatch(r"\d{1,3}", t)) for t in texts) > sum(
            "/" in t for t in texts
        )
        dated: list[tuple[dict, float, bool]] = []
        for row, text in zip(known, texts, strict=True):
            if numeric:
                found = re.findall(r"\d+", text)
                if found:
                    dated.append((row, float(found[0]), False))
            else:
                parsed = parse_date(text, year0)
                if parsed is not None:
                    dated.append(
                        (
                            row,
                            float(parsed.toordinal()),
                            len(re.findall(r"\d+", text)) > 2,
                        )
                    )
        if dated and not numeric and not any(has_year for _, _, has_year in dated):
            days = [d for _, d, _ in dated]
            if max(days) - min(days) > 180:
                dated = [
                    (r, d + 365 if dt.date.fromordinal(int(d)).month <= 6 else d, y)
                    for r, d, y in dated
                ]
        for row, day, _ in dated:
            row["day"] = day
        for row, text in zip(known, texts, strict=True):
            row["exact"] = not AMBIGUOUS.search(text)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Tree_Creation.Rmd")
    parser.add_argument("--metadata", required=True, help="tree_metadata.csv")
    parser.add_argument("--out", default="data", help="output directory")
    args = parser.parse_args()

    text = Path(args.source).read_text(encoding="utf-8", errors="replace")
    blocks = TREE_BLOCK.findall(text)
    if not blocks:
        raise SystemExit(f"No tree blocks found in {args.source}")

    with open(args.metadata, newline="", encoding="utf-8-sig") as handle:
        disease = {r["treeID"]: r["Disease"] for r in csv.DictReader(handle)}
    # A few trees are in the source file but not in the metadata table. Their
    # disease is in the tree id, so read it off the trees that do have both.
    by_code: dict[str, str] = dict(EXTRA_CODES)
    for tree_id, name in disease.items():
        by_code.setdefault(tree_id.split(".")[2], name)
    by_code.update(EXTRA_CODES)

    rows: list[dict] = []
    for tree, body in blocks:
        loaded = yaml.safe_load(body)
        walk(loaded, loaded.get("name", "root"), None, rows, tree)
    to_days(rows)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    kept = [r for r in rows if r.get("day") is not None]
    for row in kept:
        row["disease"] = disease.get(row["tree"]) or by_code.get(
            row["tree"].split(".")[2], ""
        )
    fields = [
        "tree",
        "disease",
        "case",
        "parent",
        "onset",
        "day",
        "exact",
        "age",
        "sex",
        "context",
    ]
    with open(out / "cases.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in sorted(kept, key=lambda r: (r["tree"], r["case"])):
            writer.writerow(row)

    info = {
        "source_file": Path(args.source).name,
        "source_sha256": hashlib.sha256(Path(args.source).read_bytes()).hexdigest(),
        "trees_in_source": len(blocks),
        "cases_with_usable_onset": len(kept),
        "built": dt.date.today().isoformat(),
    }
    (out / "build_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"{len(kept)} cases with a usable onset, from {len(blocks)} trees")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
