#!/usr/bin/env python3
"""imatrix の材料の文を、公開されている git の木（既定は blueqat-tutorials の origin/main）から作る。
手元で直したまだ出していない物を混ぜないよう、作業の木ではなく、指定した参照（push 済みの枝）の中身だけを読む。

  python3 tools/qwen4_calib_text.py --repo ~/blueqat-tutorials --ref origin/main --out calib.txt [--ja-first]
  ipynb は markdown と code の cell の文、*.md はそのまま。日本語の多いファイルから先に並べる（--ja-first）。
  ファイルの間は空行 2 つ。出力の頭に、使ったファイルと各々の日本語の字数を書いた表（calib.txt.list）を別に出す。
"""
import argparse
import json
import re
import subprocess

JA = re.compile(r"[぀-ヿ一-鿿]")


def show(repo, ref, path):
    return subprocess.run(["git", "-C", repo, "show", f"{ref}:{path}"], capture_output=True, text=True, check=True).stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--ref", default="origin/main")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ja-first", action="store_true")
    ap.add_argument("--skip", default="api-digest,CHANGELOG", help="名前にこれを含むファイルは読まない（, 区切り）")
    a = ap.parse_args()
    skip = [s for s in a.skip.split(",") if s]
    files = subprocess.run(["git", "-C", a.repo, "ls-tree", "-r", "--name-only", a.ref], capture_output=True, text=True, check=True).stdout.split()
    docs = []
    for f in files:
        if any(s in f for s in skip):
            continue
        if f.endswith(".ipynb"):
            try:
                nb = json.loads(show(a.repo, a.ref, f))
            except (json.JSONDecodeError, subprocess.CalledProcessError):
                continue
            t = "\n\n".join("".join(c.get("source", [])) for c in nb.get("cells", []) if c.get("cell_type") in ("markdown", "code"))
        elif f.endswith(".md"):
            t = show(a.repo, a.ref, f)
        else:
            continue
        t = t.strip()
        if t:
            docs.append((f, len(JA.findall(t)), t))
    if a.ja_first:
        docs.sort(key=lambda d: -d[1] / max(len(d[2]), 1))
    with open(a.out, "w") as o:
        o.write("\n\n\n".join(d[2] for d in docs))
    with open(a.out + ".list", "w") as o:
        for f, ja, t in docs:
            o.write(f"{f}\t{ja}\t{len(t)}\n")
    rev = subprocess.run(["git", "-C", a.repo, "rev-parse", a.ref], capture_output=True, text=True).stdout.strip()
    print(f"{a.out}: {len(docs)} ファイル・{sum(len(d[2]) for d in docs)} 字（日本語 {sum(d[1] for d in docs)} 字）・{a.ref} = {rev[:12]}")


if __name__ == "__main__":
    main()
