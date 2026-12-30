#!/usr/bin/env python3
"""How far the judge's grades can be trusted before they decide anything.

On 28-12-2026 the practical exam's answers were read (experiments log,
section 47): of the four questions the candidate "won" with three texts
retrieved over the texts it needed, three were the judge's, not the
model's. One was two identical answers graded differently; one failed only
for naming the act loosely; one failed the more complete answer. The judge
(Qwen3-30B-A3B-Instruct-2507, greedy, bf16, eight prompts a batch, left
padding) sees only the question, the reference, the rubric and the answer,
so two identical answers to one question are one prompt: when they get two
grades, what changed is the batch around them.

Three measures, from graded files only (no model is loaded here):

* **identical** -- within one grading, the prompts that occur more than once
  (same item, same answer to the letter: the same model asked twice, or two
  conditions where the model wrote the same) and how often their grades
  differ;
* **retest** -- the same answers files graded again (`judge_answers.py
  --batch-size 1`, and `--shuffle-seed` for other neighbours in the batch):
  per file, grades unchanged, Cohen's kappa, and how many answers move
  across "correct";
* **robust** -- every comparison of a model with the baseline (exact McNemar
  on "correct", as compare_graded.py) under each grading, under the majority
  of the gradings, and on the answers all gradings agree on. A difference
  that changes sign or significance from one grading to another is the
  judge's, and decides nothing.

    python forge/scripts/judge_consistency.py \\
        --run batch8=$WORK/eval/retrieval-x \\
        --run batch1=$WORK/eval/retrieval-x/regrade-bs1 \\
        --run shuffled=$WORK/eval/retrieval-x/regrade-shuf1 \\
        --glob "answers-*-q4-[pd]-*.graded.jsonl" --baseline r2l-k850-g1-opd200 \\
        --out $WORK/eval/retrieval-x/judge-consistency.md

The first run is the grading the conclusions were drawn from. Item ids and
counts only: no question or answer is printed. Development sets only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eullm_forge.eval.paired import cohen_kappa, label_of, mcnemar_p  # noqa: E402

GRADES = ("correct", "partial", "wrong")


@dataclass
class Grading:
    """One run of the judge: per answers label, per item, its grade and prompt key."""

    name: str
    grades: dict[str, dict[str, str]] = field(default_factory=dict)
    prompts: dict[str, dict[str, str]] = field(default_factory=dict)


def prompt_key(row: dict) -> str:
    """What the judge is shown, to the letter: question, reference, rubric, answer."""
    h = hashlib.sha256()
    for k in ("id", "question", "reference", "rubric", "answer"):
        h.update(str(row.get(k, "")).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def load_run(name: str, directory: Path, glob: str) -> Grading:
    g = Grading(name)
    for path in sorted(directory.glob(glob)):
        if _held_out(path):
            continue
        label = label_of(path)
        grades, prompts = {}, {}
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                grades[r["id"]] = r.get("grade", "unparsed")
                prompts[r["id"]] = prompt_key(r)
        g.grades[label], g.prompts[label] = grades, prompts
    return g


def _held_out(path: Path) -> bool:
    name = str(path).lower()
    return "heldout" in name or "held-out" in name


def split_label(label: str) -> tuple[str, str]:
    """answers label -> (model, condition): r2l-x-q4-p-k3 -> (r2l-x, p-k3)."""
    m = re.match(r"^(.*?)-q4-(.*)$", label)
    return (m.group(1), m.group(2)) if m else (label, "")


# ---------------------------------------------------------------- identical prompts


def identical(g: Grading) -> dict:
    """Prompts met more than once in a grading, and how often their grades differ."""
    seen: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for label, prompts in g.prompts.items():
        for item, key in prompts.items():
            seen[key].append((label, item, g.grades[label][item]))
    groups = [v for v in seen.values() if len(v) > 1]
    split = [v for v in groups if len({x[2] for x in v}) > 1]
    across = sum(1 for v in split if "correct" in {x[2] for x in v})
    return {"prompts": len(seen), "repeated": len(groups),
            "answers_in_repeats": sum(len(v) for v in groups), "split": len(split),
            "split_across_correct": across,
            "examples": sorted({v[0][1] for v in split})[:8]}


# ---------------------------------------------------------------- retest


@dataclass
class Retest:
    label: str
    n: int
    same: int
    kappa: float
    gained: int      # correct in the other run only
    lost: int        # correct in the reference run only
    moved: list[str]


def retest(ref: Grading, other: Grading) -> list[Retest]:
    out = []
    for label in sorted(set(ref.grades) & set(other.grades)):
        a, b = ref.grades[label], other.grades[label]
        ids = sorted(i for i in set(a) & set(b) if "unparsed" not in (a[i], b[i]))
        if not ids:
            continue
        pairs = [(a[i], b[i]) for i in ids]
        gained = sum(x != "correct" and y == "correct" for x, y in pairs)
        lost = sum(x == "correct" and y != "correct" for x, y in pairs)
        moved = [i for i in ids if (a[i] == "correct") != (b[i] == "correct")]
        out.append(Retest(label, len(ids), sum(x == y for x, y in pairs),
                          cohen_kappa(pairs), gained, lost, moved))
    return out


# ---------------------------------------------------------------- robust comparisons


def right_sets(runs: list[Grading], label: str) -> tuple[list[dict[str, bool]], set[str]]:
    """Per run, item -> right ("correct"), over the items every run graded."""
    per = [r.grades.get(label, {}) for r in runs]
    ids = set.intersection(*(set(p) for p in per)) if per else set()
    ids = {i for i in ids if all(p[i] != "unparsed" for p in per)}
    return [{i: p[i] == "correct" for i in ids} for p in per], ids


def majority(rights: list[dict[str, bool]], ids: set[str]) -> dict[str, bool]:
    return {i: sum(r[i] for r in rights) * 2 > len(rights) for i in ids}


def unanimous(rights: list[dict[str, bool]], ids: set[str]) -> set[str]:
    return {i for i in ids if len({r[i] for r in rights}) == 1}


def mcnemar(a: dict[str, bool], base: dict[str, bool], ids) -> tuple[int, int, float]:
    b = sum(a[i] and not base[i] for i in ids)
    c = sum(base[i] and not a[i] for i in ids)
    return b, c, mcnemar_p(b, c)


def robust(runs: list[Grading], baseline: str) -> list[dict]:
    """Each model against the baseline, condition by condition, under each view."""
    labels = set.intersection(*(set(r.grades) for r in runs)) if runs else set()
    by_cond: dict[str, dict[str, str]] = defaultdict(dict)
    for label in labels:
        model, cond = split_label(label)
        by_cond[cond][model] = label
    rows = []
    for cond in sorted(by_cond):
        models = by_cond[cond]
        if baseline not in models:
            continue
        brights, bids = right_sets(runs, models[baseline])
        for model in sorted(models):
            if model == baseline:
                continue
            arights, aids = right_sets(runs, models[model])
            ids = aids & bids
            if not ids:
                continue
            row = {"condition": cond, "model": model, "n": len(ids), "views": {}}
            for r, ar, br in zip(runs, arights, brights, strict=True):
                row["views"][r.name] = mcnemar(ar, br, ids)
            if len(runs) > 1:
                row["views"]["majority"] = mcnemar(majority(arights, ids),
                                                   majority(brights, ids), ids)
                both = unanimous(arights, ids) & unanimous(brights, ids)
                row["views"]["unanimous"] = mcnemar(arights[0], brights[0], both)
                row["unanimous_n"] = len(both)
            signs = {(b > c) - (b < c) for b, c, _ in row["views"].values()}
            sig = {p < 0.05 for _, _, p in row["views"].values()}
            row["stable"] = len(signs) == 1 and len(sig) == 1
            rows.append(row)
    return rows


# ---------------------------------------------------------------- report


def report(runs: list[Grading], baseline: str | None) -> str:
    lines = ["# How consistent the judge is", "",
             f"Gradings: {', '.join(f'`{r.name}`' for r in runs)} (the first is the one the "
             "conclusions were drawn from). Counts and item ids only.", ""]
    lines += ["## Identical prompts graded differently", "",
              "Within one grading, the prompts met more than once (same item, same answer to "
              "the letter) and how many got more than one grade.", "",
              "| grading | files | prompts | repeated | answers in repeats | graded differently | "
              "of which across `correct` | examples |", "|---|---|---|---|---|---|---|---|"]
    for r in runs:
        d = identical(r)
        lines.append(f"| {r.name} | {len(r.grades)} | {d['prompts']} | {d['repeated']} | "
                     f"{d['answers_in_repeats']} | {d['split']} | {d['split_across_correct']} | "
                     f"{', '.join(d['examples']) or '-'} |")
    lines.append("")
    if len(runs) > 1:
        lines += ["## The same answers graded again", ""]
        for other in runs[1:]:
            rt = retest(runs[0], other)
            if not rt:
                lines += [f"`{other.name}`: no file in common with `{runs[0].name}`.", ""]
                continue
            n = sum(x.n for x in rt)
            same = sum(x.same for x in rt)
            moved = sum(x.gained + x.lost for x in rt)
            lines += [f"### `{runs[0].name}` against `{other.name}`: {same} of {n} grades the "
                      f"same ({100 * same / n:.1f}%), {moved} answers across `correct`, kappa "
                      f"{statistics.fmean(x.kappa for x in rt if x.kappa == x.kappa):.3f} "
                      "(mean of the files)", "",
                      "| answers | n | same grade | kappa | correct only here | correct only "
                      f"in `{runs[0].name}` | moved |", "|---|---|---|---|---|---|---|"]
            for x in rt:
                lines.append(f"| {x.label} | {x.n} | {x.same} | {x.kappa:.3f} | {x.gained} | "
                             f"{x.lost} | {', '.join(x.moved[:6])}"
                             f"{' ...' if len(x.moved) > 6 else ''} |")
            lines.append("")
    if baseline:
        rows = robust(runs, baseline)
        views = [r.name for r in runs] + (["majority", "unanimous"] if len(runs) > 1 else [])
        lines += [f"## Each model against `{baseline}`, under each grading", "",
                  "`b:c p`: answers right only for the model, right only for the baseline, "
                  "exact McNemar p. `unanimous`: on the answers every grading agrees on "
                  "(the first grading's grades). A comparison is **stable** when every view "
                  "gives it the same sign and the same side of p 0.05.", "",
                  "| condition | model | n | " + " | ".join(views) + " | stable |",
                  "|---|---|---|" + "---|" * len(views) + "---|"]
        for row in rows:
            cells = []
            for v in views:
                b, c, p = row["views"][v]
                cells.append(f"{b}:{c} p {p:.3f}")
            n = row["n"] if "unanimous_n" not in row else f"{row['n']} ({row['unanimous_n']})"
            lines.append(f"| {row['condition']} | {row['model']} | {n} | {' | '.join(cells)} | "
                         f"{'yes' if row['stable'] else '**no**'} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, metavar="NAME=DIR",
                    help="a grading: a name and the directory of its .graded.jsonl files; "
                         "the first is the reference")
    ap.add_argument("--glob", default="answers-*.graded.jsonl")
    ap.add_argument("--baseline", help="the model every other is compared with")
    ap.add_argument("--out", type=Path, help="write the report here too")
    a = ap.parse_args(argv)
    runs = []
    for spec in a.run:
        name, _, d = spec.partition("=")
        if not d:
            ap.error(f"--run {spec}: NAME=DIR")
        if not Path(d).is_dir():
            print(f"[consistency] {name}: no directory {d}: left out", file=sys.stderr)
            continue
        runs.append(load_run(name, Path(d), a.glob))
    runs = [r for r in runs if r.grades]
    if not runs:
        print("[consistency] no graded file found", file=sys.stderr)
        return 1
    text = report(runs, a.baseline)
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    print(text)
    counts = Counter(g for r in runs[:1] for d in r.grades.values() for g in d.values())
    print(f"[consistency] {sum(len(d) for d in runs[0].grades.values())} grades in "
          f"`{runs[0].name}`: {dict(counts)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
