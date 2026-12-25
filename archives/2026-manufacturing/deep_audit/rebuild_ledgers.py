"""Rebuild static span ledgers. Run from this directory with tree-sitter 0.25.2 and tree-sitter-cpp 0.23.4."""

import hashlib
import re
import json
import collections
from pathlib import Path
from line_trace import trace, annotations
from tree_sitter import Language, Parser
import tree_sitter_cpp

A = Path(__file__).resolve().parents[1]
J = json.loads((A / "manifest.json").read_text(encoding="utf-8"))
B = {v["problem"] + str(v["rank"]): v for v in J}


def paths(k):
    return sorted((A / B[k]["extracted_path"] / "code").rglob("*.*"))


parser = Parser(Language(tree_sitter_cpp.language()))
D = A / "deep_audit"


def save(name, x):
    (D / name).write_text(
        json.dumps(x, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )


summary = []


def functions(ls):
    s = "\n".join(ls)
    s = re.sub(
        r"\b(?:__aicore__|__global__|__gm__|__ubuf__|__cbuf__|__ca__|__cb__|__cc__|__restrict__|__simd_vf__|__host__|__device__|__inline__|__forceinline__|__noinline__|__attribute__\s*\(\([^\n]*?\)\))",
        " ",
        s,
    )
    root = parser.parse(s.encode()).root_node
    q = [root]
    out = []
    while q:
        n = q.pop()
        if n.type == "function_definition":
            d = n.child_by_field_name("declarator")
            if not d:
                continue
            while d.child_by_field_name("declarator"):
                d = d.child_by_field_name("declarator")
            label = d.text.decode(errors="replace")
            if label not in (
                "if",
                "for",
                "while",
                "switch",
                "ASCEND_IS_AIV",
                "ASCEND_IS_AIC",
            ) and re.fullmatch(r"[a-zA-Z_~][\w:~]*", label):
                out.append((n.start_point.row + 1, n.end_point.row + 1, label))
        else:
            q.extend(reversed(n.named_children))
    return out


def make(k):
    v = B[k]
    items = []
    tab = []
    sid = v["submission_id"]
    op = v["operator"]
    doc = f"{v['problem']}_{op}"
    tab += [
        f"# {op} · 公示第 {v['rank']} 名 · {sid}",
        "",
        f"[设计对照](../problems/{doc}_REVIEW.md) · [证据与复核](../problems/{doc}.md) · [工程](../../{v['extracted_path']}/code/) · [读表说明](../README.md)",
        "",
    ]
    for f in paths(k):
        if not f.is_file():
            continue
        path = str(f.relative_to(A))
        link = "../../" + path
        raw = f.read_bytes()
        data = list(trace(path))
        nr = len(data)
        fn = functions([i[-1] for i in data]) if f.suffix in (".h", ".cpp") else []

        relative = str(f.relative_to(A / v["extracted_path"] / "code"))
        tab.extend([f"## [{relative}]({link}) · {nr} 行", ""])
        groups = collections.defaultdict(list)
        edges = {1, nr + 1}
        for a, b, z in fn:
            if a <= nr and b - a >= 4:
                edges.update([a, min(nr + 1, b + 1)])
                groups[a].append((b, z))
        for i, role, hits, src, code in data:
            if len(src) > 10000 or "__global__" in code:
                edges.update([i, i + 1])
        edges = sorted(edges)
        spans = []
        for a, b in zip(edges, edges[1:]):
            if (
                b - a < 5
                and len(data[a - 1][3]) <= 10000
                and "__global__" not in data[a - 1][4]
                and not groups[a]
                and spans
                and a - spans[-1][0] <= 100
                and b != nr + 1
                and not groups[spans[-1][0]]
            ):
                spans[-1][1] = b - 1
                continue
            start = a
            while start < b:
                stop = min(start + 119, b - 1)
                if b - 1 - stop < 16:
                    stop = b - 1
                spans.append([start, stop])
                start = stop + 1
        dist = collections.Counter(i[1] for i in data)
        rec = dict(
            path=path,
            sha256=hashlib.sha256(raw).hexdigest(),
            lines=nr,
            roles=dict(dist),
            spans=spans,
            trace_hash=hashlib.sha256(
                "\n".join(
                    f"{i}:{role}:" + ",".join(hits) for i, role, hits, _, _ in data
                ).encode()
            ).hexdigest(),
        )
        items.append(rec)
        tab += [
            "| 行段 | 作用域或内容 | 操作线索（首次出现行，括号内为命中行数） |",
            "|---|---|---|",
        ]
        refs = list(annotations(v, path))
        for lo, hi in spans:
            tags = collections.defaultdict(list)
            roles = collections.Counter()
            for i, role, hits, s, c in data[lo - 1 : hi]:
                roles[role] += 1
                for t, w in hits.items():
                    tags[t].append((i, w[0]))
            scope = next(
                (z for a, b, z in reversed(fn) if a <= lo <= b and b - a >= 4), None
            )
            if scope:
                scope = "`" + scope + "`"
            elif f.name == "README.md":
                scope = "工具链、构建命令与工程说明"
            elif f.name == "CMakeLists.txt":
                scope = {
                    "code": "目标芯片、ASC 依赖与子目录",
                    "op_host": "生成接口、tiling 动态库与打包",
                    "op_kernel": "注册设备端源码",
                }[f.parent.name]
            elif "tiling_key" in f.name:
                scope = "模板参数与可选组合，需核对 Host 实际取值"
            else:
                names = [z for a, b, z in fn if lo <= a <= hi]
                scope = "、".join("`" + z + "`" for z in names[:3]) or " / ".join(
                    t + str(n) for t, n in roles.most_common(3)
                )
            clues = []
            for left, right, text in refs:
                if lo <= left <= hi:
                    clues.append(
                        f"**[复核 L{left}–{right}](../problems/{doc}.md#rank-{v['rank']})**　{text}<br>"
                    )
            for t, L in sorted(tags.items(), key=lambda a: a[1][0][0]):
                i, w = L[0]
                if t != "控制" or len(tags) == 1:
                    clues.append(f"{t} [`{w}`@{i}]({link}#L{i}) ({len(L)})")
            if not clues:
                clues = ["、".join(t + str(n) for t, n in roles.items())]
            tab.append(
                f"| [{lo}–{hi}]({link}#L{lo}-L{hi}) | {scope} | "
                + " · ".join(clues)
                + " |"
            )
        tab.append("")
    (D / "ledger" / f"{sid}.md").write_text(
        "\n".join(tab).rstrip() + "\n", encoding="utf-8"
    )
    return dict(submission=sid, rank=v["rank"], files=items)


if __name__ == "__main__":
    for n in range(1, 16):
        v = B[f"{n:02}1"]
        op = v["operator"]
        group = [make(f"{n:02}{j}") for j in range(1, 4)]
        payload = dict(operator=op, submissions=group)
        save(f"coverage/{n:02}_{op}.json", payload)
        allfiles = [f for g in group for f in g["files"]]
        summary.append(
            dict(
                operator=op,
                files=len(allfiles),
                lines=sum(f["lines"] for f in allfiles),
                spans=sum(len(f["spans"]) for f in allfiles),
            )
        )
        print(summary[-1], flush=True)
    save(
        "COVERAGE_SUMMARY.json",
        dict(
            kind="line_static_pass",
            operators=summary,
            **{k: sum(s[k] for s in summary) for k in ["files", "lines", "spans"]},
        ),
    )
