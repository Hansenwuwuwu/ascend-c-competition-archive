"""Re-read every archived line and verify identities, intervals, trace and Markdown links."""

import collections
import hashlib
import json
import re
from pathlib import Path

from line_trace import BASE, trace

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((BASE / name).read_text(encoding="utf-8"))


def check(condition, what):
    if not condition:
        raise ValueError(what)


def main():
    index = {entry["path"]: entry for entry in read("source_index.json")}
    manifest = {entry["submission_id"]: entry for entry in read("manifest.json")}
    summary = read("deep_audit/COVERAGE_SUMMARY.json")
    paths = set()
    submissions = set()
    counts = []
    for f in sorted((ROOT / "coverage").glob("*.json")):
        record = json.loads(f.read_text(encoding="utf-8"))
        op = record["operator"]
        files = total = spans = 0
        evidence = (ROOT / "problems" / (f.stem + ".md")).read_text(encoding="utf-8")
        review = (ROOT / "problems" / (f.stem + "_REVIEW.md")).read_text(
            encoding="utf-8"
        )
        check([g["rank"] for g in record["submissions"]] == [1, 2, 3], op)
        for group in record["submissions"]:
            key = group["submission"]
            b = manifest[key]
            check(
                key not in submissions
                and b["rank"] == group["rank"]
                and op == b["operator"],
                key,
            )
            check(f.stem == b["problem"] + "_" + op, f.name)
            check(key in evidence and b["team"] in review, key)
            check(evidence.count(b["extracted_path"] + "/code/") >= 4, key)
            submissions.add(key)
            table = (ROOT / "ledger" / (key + ".md")).read_text(encoding="utf-8")
            segments = collections.defaultdict(list)
            for p, a, z in re.findall(
                r"^\| \[[^\]]+\]\(../../(extracted/[^#]+)#L(\d+)-L(\d+)\)", table, re.M
            ):
                segments[p].append([int(a), int(z)])
            for item in group["files"]:
                p = item["path"]
                check(
                    p not in paths and p.startswith(b["extracted_path"] + "/code/"), p
                )
                paths.add(p)
                check(
                    hashlib.sha256((BASE / p).read_bytes()).hexdigest()
                    == item["sha256"]
                    == index[p]["sha256"],
                    p,
                )
                markers = []
                roles = collections.Counter()
                for i, role, hits, _, _ in trace(p):
                    markers.append(f"{i}:{role}:" + ",".join(hits))
                    roles[role] += 1
                check(len(markers) == item["lines"] == index[p]["lines"], p)
                check(roles == item["roles"], p)
                check(
                    hashlib.sha256("\n".join(markers).encode()).hexdigest()
                    == item["trace_hash"],
                    p,
                )
                next_line = 1
                for a, z in item["spans"]:
                    check(a == next_line and a <= z <= len(markers), (p, a, z))
                    next_line = z + 1
                check(
                    next_line == len(markers) + 1 and segments.pop(p) == item["spans"],
                    p,
                )
                total += len(markers)
                files += 1
                spans += len(item["spans"])
            check(not segments, key)
        counts.append(dict(operator=op, files=files, lines=total, spans=spans))
    check(
        paths == set(index) and submissions == set(manifest),
        "Missing submissions or sources",
    )
    check(counts == summary["operators"], "Operator counts")
    for k in ("lines", "files", "spans"):
        check(sum(d[k] for d in counts) == summary[k], k)
    check(
        (len(counts), len(submissions), len(paths), summary["lines"])
        == (15, 45, 480, 328845),
        "Snapshot",
    )
    anchors = 0
    for doc in ROOT.rglob("*.md"):
        for target in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
            path, _, fragment = target.partition("#")
            if path.startswith("https://"):
                continue
            file = (doc.parent / path).resolve()
            check(file.exists(), (doc, target))
            if fragment.startswith("L"):
                src = file.relative_to(BASE).as_posix()
                a, _, b = fragment[1:].partition("-L")
                check(1 <= int(a) <= int(b or a) <= index[src]["lines"], (doc, target))
                anchors += 1
            elif fragment.startswith("rank-"):
                check(
                    "## Rank " + fragment[-1] in file.read_text(encoding="utf-8"),
                    target,
                )
    print(
        f"PASS: {len(counts)} operators, {len(submissions)} submissions, {len(paths)} files, {summary['lines']} lines, {summary['spans']} consecutive spans, {anchors} source links."
    )
    print("Static line classification and file identity only. No device code was run.")


if __name__ == "__main__":
    main()
