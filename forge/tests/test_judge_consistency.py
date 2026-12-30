"""The judge's consistency report, on gradings written by judge_answers.grade_file.

The graded files here come from the real writer (grade_file) with a stand-in
judge whose grade depends on the batch an answer is in, the shape of the
fault the report is there to find; the report then reads them.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from eullm_forge.eval import ReferenceGrader

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ja = _load("judge_answers")
jc = _load("judge_consistency")


class BatchSensitive:
    """Grades "correct" an answer with "giusto" in it, except when it is
    batched with an answer with "rumore" in it: a grade owed to the batch."""

    def __call__(self, prompt):
        return self.batch([prompt])[0]

    def batch(self, prompts):
        noisy = any("rumore" in p for p in prompts)
        return [f"Grade: {'correct' if 'giusto' in p and not noisy else 'wrong'}\nperché"
                for p in prompts]


def _answers(path: Path, answers: list[str]) -> Path:
    with path.open("w", encoding="utf-8") as f:
        for i, a in enumerate(answers):
            f.write(json.dumps({"id": f"q{i}", "question": f"Domanda {i}?", "reference": "r",
                                "answer": a}, ensure_ascii=False) + "\n")
    return path


def test_shuffle_keeps_the_file_order_and_changes_the_batches(tmp_path):
    src = _answers(tmp_path / "answers-m-q4-p-k3.jsonl",
                   ["giusto"] * 3 + ["rumore"] + ["giusto"] * 4)
    plain = ja.grade_file(src, ReferenceGrader(BatchSensitive()), batch_size=4,
                          out_dir=tmp_path / "a")
    shuf = ja.grade_file(src, ReferenceGrader(BatchSensitive()), batch_size=4,
                         out_dir=tmp_path / "b", shuffle_seed=1)
    one = ja.grade_file(src, ReferenceGrader(BatchSensitive()), batch_size=1,
                        out_dir=tmp_path / "c")
    assert [g.label for g in plain] == ["wrong"] * 4 + ["correct"] * 4
    assert [g.label for g in one] == ["correct"] * 3 + ["wrong"] + ["correct"] * 4
    assert [g.label for g in shuf] != [g.label for g in plain]
    rows = [json.loads(x) for x in (tmp_path / "b" / "answers-m-q4-p-k3.graded.jsonl")
            .read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == [f"q{i}" for i in range(8)]
    assert rows[0]["judged"] == {"batch_size": 4, "shuffle_seed": 1}


def test_report_finds_identical_prompts_retests_and_unstable_comparisons(tmp_path):
    base, b1 = tmp_path / "batch8", tmp_path / "bs1"
    base.mkdir()
    grader = ReferenceGrader(BatchSensitive())
    # the baseline and a model write the same answers in two conditions
    for model, answers in (("cand", ["giusto", "giusto", "rumore", "giusto"]),
                           ("m", ["giusto", "rumore", "giusto", "giusto"])):
        for cond in ("p-k3", "p-need6"):
            src = _answers(base / f"answers-{model}-q4-{cond}.jsonl", answers)
            ja.grade_file(src, grader, batch_size=2 if cond == "p-k3" else 4)
            ja.grade_file(src, grader, batch_size=1, out_dir=b1)
    rc = jc.main(["--run", f"batch8={base}", "--run", f"batch1={b1}", "--glob",
                  "answers-*.graded.jsonl", "--baseline", "cand",
                  "--out", str(tmp_path / "r.md")])
    assert rc == 0
    text = (tmp_path / "r.md").read_text(encoding="utf-8")
    g8 = jc.load_run("batch8", base, "answers-*.graded.jsonl")
    d = jc.identical(g8)
    # q0 and q3 are one prompt in all four files; q1 and q2 two prompts each
    assert d["repeated"] == 6 and d["split"] > 0
    assert jc.identical(jc.load_run("batch1", b1, "answers-*.graded.jsonl"))["split"] == 0
    rt = jc.retest(g8, jc.load_run("batch1", b1, "answers-*.graded.jsonl"))
    assert sum(x.gained for x in rt) > 0
    assert "| p-k3 | m |" in text and "unanimous" in text
    assert jc.split_label("r2l-k850-g1-opd200-q4-p-k3") == ("r2l-k850-g1-opd200", "p-k3")
