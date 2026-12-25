"""Line-level static reading aid. Python 3.11+, no compiler or execution of submissions."""

import argparse
import collections
import json
import re
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
IDENT = re.compile(r"\b[A-Za-z_]\w*\b")
ALIAS = re.compile(r"^\s*#\s*define\s+(\w+)[ \t]+(.+)$")


# Only object-like aliases in the three heavily compressed submissions.
def aliases(path, lines):
    raw = {}
    if "1817698" in path or "1818015" in path or "1814241" in path:
        common = BASE / path
        if (
            common.parent.name == "op_kernel"
            and (common.parent / "sm_common.h").is_file()
        ):
            extra = (
                (common.parent / "sm_common.h")
                .read_text(encoding="utf-8-sig")
                .splitlines()
            )
        else:
            extra = []
        for line in extra + lines:
            m = ALIAS.match(line)
            if (
                m
                and not line.endswith("\\")
                and len(m[1]) <= 6
                and m[1] not in ("true", "false")
            ):
                raw[m[1]] = m[2].partition("//")[0]
    return raw


def expand(line, mapping):
    # Lexical expansion for reading only. Never resolve includes or evaluate directives.
    if not mapping or line.lstrip().startswith("#"):
        return line
    for _ in range(12):
        s = IDENT.sub(lambda m: mapping.get(m[0], m[0]), line)
        if line == s or len(s) > 600000:
            break
        line = s
    return line


RULES = {
    "分派": r"\b(?:SetBlockDim|SetTilingKey|SetScheduleMode|ASCENDC_TPL_\w+|KERNEL_TASK_TYPE\w*|GET_TILING_DATA\w*|REGISTER_TILING\w*|GetBlockIdx|GetBlockNum|GetCoreNum\w*|GetWorkspaceSizes|GetRawTilingData)\b",
    "规格": r"\b(?:Get\w*(?:Shape|Type|Dim|Attr)\w*|OP_ADD|DataType|SetDim|SetOutput\w*|AICore|Infer\w+)\b",
    "搬运": r"\b(?:DataCopy\w*|copy_\w+|dma_copy\w*|LoadData\w*|Fixpipe\w*|SetGlobalBuffer|GetValue|SetValue|DataCache\w*)\b",
    "同步": r"\b(?:SyncAll\w*|Sync\w*to\w+|[Ss]et_?[Ff]lag\w*|[Ww]ait_?[Ff]lag\w*|[Pp]ipe_?[Bb]arrier|CrossCore\w*|IBSet|IBWait|[Ss]etAtomic\w*|[Ee]nQue|[Dd]eQue)\b",
    "缓存": r"\b(?:GetUB\w*|InitBuffer|GetLocalTensor\w*|AllocTensor|FreeTensor|TBuf|TQue\w*|LocalTensor|__ubuf__|__cbuf__|__ca__|__cb__|__cc__|SetL2CacheHint)\b",
    "重排": r"\b(?:[Gg]ather\w*|[Ss]catter\w*|[Tt]rans[Pp]ose\w*|[Vv][Nn][Cc][Hh][Ww]\w*|v(?:zip|unzip|gather|scatter|brcb|extract|concat)\w*|Brcb|Broadcast\w*)\b",
    "矩阵": r"\b(?:[Mm]mad\w*|[Mm]atmul\w*|[Mm]atMul\w*|[Ll]oad3[Dd]\w*|load_cbuf_to_c[ab]\w*)\b",
    "归约": r"\b(?:(?:Whole|Pair|Block)?Reduce\w*|[Vv](?:cmax|cmin|cadd|cgadd|cgmax|cgmin|cpadd|reduce)\w*|__builtin_(?:ctz|clz|popcount)\w*)\b",
    "精度": r"\b(?:[Vv]conv\w*|Cast|RoundMode|CAST_\w+|[Rr]einterpret[Cc]ast|[Vv]rec\w*|[Vv]rsqrt\w*|[Ss]qrt\w*|[Ee]xp|[Ss]in|[Cc]os|[Ll]og|[Ll]n|v(?:sqrt|exp|ln|abs))\b",
    "比较": r"\b(?:[Cc]ompare\w*|[Ss]elect\w*|[Vv](?:cmp|sel|and|or|not|xor|shl|shr)\w*|[Ss]et_?[Vv]ector_?[Mm]ask\w*|SetMask\w*|ResetMask)\b",
    "算术": r"\b(?:[Vv]?(?:[Mm]ul|[Aa]dd|[Ss]ub|[Dd]iv|[Mm]ax|[Mm]in|[Mm]la|[Mm]add|[Aa]xpy)[sS]?|[Dd]uplicate|vector_dup)\b",
    "控制": r"\b(?:if|for|while|switch|case|return|continue|break|else|do|goto|static_assert)\b",
}
PAT = re.compile("|".join("(?P<g%d>%s)" % (i, v) for i, v in enumerate(RULES.values())))
TAGS = list(RULES)
LEX = re.compile(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'')


def trace(path):
    raw = (BASE / path).read_bytes()
    lines = raw.decode("utf-8-sig").splitlines()
    mapping = aliases(path, lines)
    clean = LEX.sub(lambda m: " " + "\n" * m[0].count("\n"), "\n".join(lines)).split(
        "\n"
    )
    for i, (src, c) in enumerate(zip(lines, clean, strict=True), 1):
        code = expand(c, mapping)
        tags = collections.defaultdict(list)
        if path.endswith(".txt"):
            c = c.partition("#")[0]
        if not src.strip():
            role = "空行"
        elif path.endswith(".md"):
            role = "文档"
        elif not c.strip():
            role = "注释"
        elif path.endswith(".txt"):
            role = "构建"
        elif c.lstrip().startswith("#"):
            role = "预处理"
        elif not c.strip(" \t{}();,\\"):
            role = "结构"
        else:
            role = "声明或表达式"
            for match in PAT.finditer(code):
                tag = TAGS[int(match.lastgroup[1:])]
                if tag == "算术" and not code[match.end() :].lstrip().startswith(
                    ("(", "<")
                ):
                    continue
                tags[tag].append(match[0])
            if tags:
                role = "操作"
        yield i, role, tags, src, code


def annotations(entry, path):
    """Resolve the same evidence ranges used in the public report, by original line."""
    doc = (
        BASE
        / "deep_audit"
        / "problems"
        / (entry["problem"] + "_" + entry["operator"] + ".md")
    )
    pattern = (
        r"^\| \[[^\]]+\]\(\.\./\.\./"
        + re.escape(path)
        + r"#L(\d+)(?:-L(\d+))?\) \| (.*) \|$"
    )
    for m in re.finditer(pattern, doc.read_text(encoding="utf-8"), re.M):
        yield int(m[1]), int(m[2] or m[1]), m[3]


def event_hints(code):
    """Local syntactic directions only. No inference about cross-path event pairing."""
    for m in re.finditer(
        r"\b(set_flag|wait_flag)\s*\(\s*PIPE_(\w+)\s*,\s*PIPE_(\w+)\s*,([^;)]+)\)", code
    ):
        yield (
            ("发出" if m[1] == "set_flag" else "等待")
            + " "
            + m[2]
            + " → "
            + m[3]
            + " 事件 "
            + m[4].strip()
        )
    for m in re.finditer(
        r"\b(SetFlag|WaitFlag)\s*<[^<>]*HardEvent::(\w+)_(\w+)\s*>\s*\(([^;)]+)\)", code
    ):
        yield (
            ("发出" if m[1] == "SetFlag" else "等待")
            + " "
            + m[2]
            + " → "
            + m[3]
            + " 事件 "
            + m[4].strip()
        )
    for m in re.finditer(
        r"\bcopy_(gm|ubuf|cbuf|cc|ca|cb)_to_(gm|ubuf|cbuf|cc|ca|cb)\b", code
    ):
        yield "搬运 " + m[1] + " → " + m[2]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", help="Feishu submission ID")
    parser.add_argument(
        "file", help="File relative to code/, e.g. op_kernel/ball_query.cpp"
    )
    parser.add_argument("start", type=int, nargs="?", default=1)
    parser.add_argument("end", type=int, nargs="?", default=10**9)
    parser.add_argument("--expand", action="store_true")
    args = parser.parse_args()
    entry = next(
        b
        for b in json.loads((BASE / "manifest.json").read_text(encoding="utf-8"))
        if b["submission_id"] == args.submission
    )
    path = entry["extracted_path"] + "/code/" + args.file
    if path not in {
        x["path"]
        for x in json.loads((BASE / "source_index.json").read_text(encoding="utf-8"))
    }:
        parser.error("file is not in this submission")
    if args.start < 1 or args.end < args.start:
        parser.error("invalid interval")
    selected = {
        max(lo, args.start): (lo, hi, text)
        for lo, hi, text in annotations(entry, path)
        if lo <= args.end and hi >= args.start
    }
    for i, role, tags, src, code in trace(path):
        if args.start <= i <= args.end:
            if i in selected:
                lo, hi, text = selected[i]
                print(f"【复核 L{lo}–{hi}】{text}")
            print(i, ",".join(tags) or role, src, sep="\t")
            if role == "操作":
                for hint in dict.fromkeys(event_hints(code)):
                    print("  ↳", hint)
            if args.expand and code != src and role not in ("注释", "空行"):
                print("  ↳", code)
