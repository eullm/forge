"""The retriever bench: its configurations, its lookups, and its four steps in a row.

No model is loaded. The embedders are fixed vectors made from a word hash and
the reranker counts shared words, so every step runs here as it does on
Leonardo (scripts/retrieval_bench.py embed, heads, rerank, report) with the
models swapped. What is pinned: that the bench's current configuration gives
exactly what `HybridIndex.search` gives the exams, that each option changes
only what it says, and that the report reads what the jobs before it wrote.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from eullm_forge.eval import NormIndex
from eullm_forge.eval.dataset import EvalItem
from eullm_forge.eval.dense import HybridIndex, doc_text
from eullm_forge.eval.retrieval import as_codes
from eullm_forge.eval.retrieval_bench import (
    BenchIndex,
    BenchItem,
    Config,
    all_configs,
    bench_item,
    current_config,
    given,
    grid,
    lookup_plus,
    make_index,
    merged,
    named_code_plus,
    outcome,
    selection,
    vote_codes,
)

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[1]
FILLER = " Disposizione di dettaglio sul punto." * 3


def _rec(code: str, art: str, title: str, body: str) -> dict:
    return {"code": code, "article_num": "", "chunk_index": 0,
            "text": f"Art. {art}. \n ({title}) \n {body}" + FILLER}


RECORDS = [
    _rec("codice_civile", "1453", "Risoluzione", "Il contratto si risolve per inadempimento."),
    _rec("codice_civile", "1454", "Diffida", "La diffida ad adempiere fissa un termine."),
    _rec("codice_civile", "2043", "Danno", "Il fatto illecito obbliga al risarcimento del danno."),
    _rec("codice_procedura_civile", "325", "Termini", "Il termine per appellare è di trenta "
         "giorni dalla notificazione della sentenza."),
    _rec("codice_procedura_civile", "327", "Decadenza", "L'appello non può proporsi decorsi "
         "sei mesi dalla pubblicazione della sentenza."),
    _rec("codice_penale", "640", "Truffa", "Chi con artifizi o raggiri induce in errore è "
         "punito con la reclusione."),
    _rec("codice_consumo", "52", "Recesso", "Il consumatore dispone di quattordici giorni per "
         "recedere dal contratto a distanza."),
    _rec("codice_consumo", "33", "Clausole", "Si considerano vessatorie le clausole che "
         "determinano un significativo squilibrio."),
]

ITEMS = [
    # practical: two articles needed, of two codes, none named
    {"id": "p1", "domain": "legal", "lang": "it",
     "question": "Il cliente non paga e voglio sciogliere il contratto dopo avergli dato un "
                 "termine per adempiere: che posso fare?",
     "metadata": {"tipo": "pratica", "articoli": ["codice_civile:1453", "codice_civile:1454"]}},
    {"id": "p2", "domain": "legal", "lang": "it",
     "question": "Ho comprato online e voglio restituire il prodotto: entro quanti giorni "
                 "posso recedere?",
     "metadata": {"tipo": "pratica", "articoli": ["codice_consumo:52"]}},
    # statute exam: an article named with its code, a topic, a missing article
    {"id": "d1", "domain": "legal", "lang": "it",
     "question": "Che cosa prevede l'art. 325 c.p.c.?",
     "metadata": {"tipo": "contenuto", "code": "codice_procedura_civile", "articolo": "325"}},
    {"id": "d2", "domain": "legal", "lang": "it",
     "question": "Quale termine per appellare dopo la notificazione della sentenza?",
     "metadata": {"tipo": "termine_argomento", "code": "codice_procedura_civile",
                  "articolo": "325"}},
    {"id": "d3", "domain": "legal", "lang": "it",
     "question": "Che cosa prevede l'art. 9999 c.c.?",
     "metadata": {"tipo": "inesistente", "code": "codice_civile", "articolo": "9999"}},
    # an article named without its code
    {"id": "d4", "domain": "legal", "lang": "it",
     "question": "Che cosa dispone l'art. 640 sulla truffa con artifizi o raggiri?",
     "metadata": {"tipo": "contenuto", "code": "codice_penale", "articolo": "640"}},
]


def _words(text: str) -> set[str]:
    return {w for w in text.lower().replace("'", " ").split() if len(w) > 3}


def _vec(text: str, dim: int, salt: str) -> np.ndarray:
    """A bag-of-words vector by hashing: similar texts, similar vectors."""
    v = np.zeros(dim, dtype=np.float32)
    for w in _words(text):
        v[int(hashlib.sha256((salt + w).encode()).hexdigest(), 16) % dim] += 1.0
    n = float(np.linalg.norm(v))
    return v / n if n else v


def _score(question: str, doc: str) -> float:
    """The stand-in reranker: words shared, with a tie-break from the text."""
    tie = int(hashlib.sha256(doc.encode()).hexdigest(), 16) % 1000 / 1e6
    return len(_words(question) & _words(doc)) + tie


class FakeReranker:
    def __init__(self, model_id: str):
        self.model_id = model_id

    def scores(self, question, docs):
        return [_score(question, d) for d in docs]


def _items() -> list[BenchItem]:
    return [b for b in (bench_item(EvalItem(**{k: v for k, v in it.items()})) for it in ITEMS)
            if b]


def _vectors(base: NormIndex, dim: int = 64, salt: str = "a"):
    docs = np.stack([_vec(doc_text(r), dim, salt) for r in base.records])
    qv = {it.question: _vec(it.question, dim, salt) for it in _items()}
    return docs, qv


# ---------------------------------------------------------------- retrieval.py


def test_bm25_takes_a_set_of_codes():
    base = NormIndex(RECORDS)
    q = "contratto recedere termine"
    one = {r["code"] for r in base.bm25(q, 8, code="codice_consumo")}
    two = {r["code"] for r in base.bm25(q, 8, code={"codice_consumo", "codice_civile"})}
    assert one == {"codice_consumo"}
    assert two <= {"codice_consumo", "codice_civile"} and "codice_civile" in two
    assert base.bm25(q, 8, code=None) == base.bm25(q, 8)
    assert as_codes("gdpr") == frozenset({"gdpr"}) and as_codes(None) is None
    assert as_codes(()) is None


def test_lookup_is_what_by_article_uses():
    base = NormIndex(RECORDS)
    assert base.lookup("codice_procedura_civile", ["325"]) == base.by_article(
        "Che cosa prevede l'art. 325 c.p.c.?")
    assert base.lookup("codice_penale", ["325"]) == []


# ---------------------------------------------------------------- dense.py options


def _hybrid(**kw) -> HybridIndex:
    base = NormIndex(RECORDS)
    docs, qv = _vectors(base)
    return HybridIndex(base, docs, qv.__getitem__, kw.pop("reranker", None), **kw)


def test_hybrid_defaults_are_the_exams():
    """use_dense, lookup and codes_fn left out: what the exams always ran."""
    idx = _hybrid()
    assert idx.use_dense and idx.lookup and idx.codes_fn is None
    q = ITEMS[2]["question"]
    assert idx.codes_for(q) == {"codice_procedura_civile"}
    assert idx.search(q, 3)[0]["text"].startswith("Art. 325.")


def test_bm25_only_ignores_the_vectors():
    idx = _hybrid(use_dense=False)
    q = ITEMS[1]["question"]
    assert [idx.records[i] for i in idx.ranked(q)] == idx.base.bm25(q, idx.depth)


def test_lookup_off_and_a_code_function():
    q = ITEMS[2]["question"]
    off = _hybrid(lookup=False)
    assert off.search(q, 2) == [off.records[i] for i in off.ranked(q)[:2]]
    pen = _hybrid(codes_fn=lambda question: "codice_penale")
    assert {pen.records[i]["code"] for i in pen.ranked(q)} == {"codice_penale"}
    both = _hybrid(codes_fn=lambda question: {"codice_penale", "codice_consumo"})
    assert {both.records[i]["code"] for i in both.ranked(q)} <= {"codice_penale",
                                                                    "codice_consumo"}


# ---------------------------------------------------------------- the bench's logic


def test_bench_items_from_both_exams():
    items = {b.id: b for b in _items()}
    assert set(items) == {"p1", "p2", "d1", "d2", "d4"}          # d3 has nothing to find
    assert items["p1"].needed == {("codice_civile", "1453"), ("codice_civile", "1454")}
    assert items["p1"].subset == "pratica"
    assert items["d1"].subset == "nominata" and items["d2"].subset == "argomento"
    assert items["d1"].codes == {"codice_procedura_civile"}


def test_named_code_plus_reads_more_ways():
    assert named_code_plus("ai sensi dell'art. 33 cod. cons.") == "codice_consumo"
    assert named_code_plus("il d.lgs. 206/2005 all'art. 52") == "codice_consumo"
    assert named_code_plus("l'art. 24 Cost.") == "costituzione"
    assert named_code_plus("una domanda senza codice") is None


def test_vote_keeps_the_codes_the_head_points_to():
    recs = [{"code": c} for c in ["a", "a", "b", "a", "c", "a", "a", "b", "a", "a"]]
    assert vote_codes(recs, list(range(10))) == {"a"}
    recs2 = [{"code": c} for c in ["a", "b", "a", "b", "a", "b"]]
    assert vote_codes(recs2, list(range(6))) == {"a", "b"}
    assert vote_codes(recs, []) is None


def test_current_config_gives_what_the_exams_gave():
    """The bench's selection for the current retriever is HybridIndex.search's."""
    base = NormIndex(RECORDS)
    docs, qv = _vectors(base)
    items = _items()
    rr = FakeReranker("Qwen3-Reranker-0.6B")
    exam = HybridIndex(base, docs, qv.__getitem__, rr)
    cur = current_config("emb", "Qwen3-Reranker-0.6B")
    scores = {(it.question, i): _score(it.question, doc_text(base.records[i]))
              for it in items for i in range(len(RECORDS))}
    bench = make_index(cur, base, {"emb": docs}, {"emb": qv}, items=items, memo={},
                       scores=scores)
    for it in items:
        for k in (1, 3, 6):
            assert selection(bench, cur, it.question, k) == exam.search(it.question, k)


def test_a_missing_score_raises_never_counts_as_a_miss():
    base = NormIndex(RECORDS)
    docs, qv = _vectors(base)
    items = _items()
    cur = current_config("emb", "rr")
    bench = make_index(cur, base, {"emb": docs}, {"emb": qv}, items=items, memo={}, scores={})
    with pytest.raises(KeyError, match="did not score"):
        outcome(bench, cur, items[0])


def test_options_change_only_what_they_say():
    base = NormIndex(RECORDS)
    docs, qv = _vectors(base)
    items = {b.id: b for b in _items()}
    memo: dict = {}

    def idx(cfg):
        return make_index(cfg, base, {"emb": docs}, {"emb": qv}, items=list(items.values()),
                          memo=memo)

    named = items["d1"]
    on, off = Config("bm25"), Config("bm25", lookup="off")
    assert merged(idx(on), on, named.question)[0]["text"].startswith("Art. 325.")
    assert outcome(idx(on), on, named).full[3]
    oracle = Config("hybrid:emb", codes="oracle")
    o = idx(oracle)
    assert {r["code"] for r in merged(o, oracle, items["p1"].question)} == {"codice_civile"}
    # an article named without its code: found by "plus", not by "on"
    d4 = items["d4"]
    plus = Config("hybrid:emb", lookup="plus")
    assert lookup_plus(idx(plus), d4.question)[0]["text"].startswith("Art. 640.")
    assert merged(idx(plus), plus, d4.question)[0]["text"].startswith("Art. 640.")
    assert idx(on).by_article(d4.question) == []
    del off


def test_grid_measures_each_part_against_the_current():
    cur = current_config("Qwen3-Embedding-0.6B", "Qwen3-Reranker-0.6B")
    sec = grid(["granite-97m", "Qwen3-Embedding-0.6B", "Qwen3-Embedding-8B"],
               ["Qwen3-Reranker-0.6B", "Qwen3-Reranker-8B"], cur)
    allc = all_configs(sec, cur)
    assert allc[0] == cur and len(allc) == len(set(allc))
    assert Config("bm25") in sec["first"] and Config("dense:Qwen3-Embedding-8B") in sec["first"]
    assert Config("bm25", "Qwen3-Reranker-8B", 20) in sec["rerank"]
    assert {c.pool for c in sec["pool"]} == {10, 20, 50, 100}
    assert {c.codes for c in sec["codes"]} == {"off", "named", "named+", "vote", "oracle"}
    assert {c.lookup for c in sec["lookup"]} == {"off", "on", "plus"}
    # a model that did not load is in no section
    sec2 = grid(["Qwen3-Embedding-0.6B"], ["Qwen3-Reranker-0.6B"], cur, "Qwen3-Embedding-8B")
    assert all(c.embedder in (None, "Qwen3-Embedding-0.6B") for s in sec2.values() for c in s)


def test_given_counts_continuation_chunks_under_their_article():
    recs = RECORDS[:1] + [{"code": "codice_civile", "article_num": "", "chunk_index": 1,
                           "text": "Seguito senza intestazione." + FILLER}] + RECORDS[1:]
    base = NormIndex(recs)
    assert given(base, [recs[1]]) == {("codice_civile", "1453")}


def test_bench_index_memo_is_shared_between_embedders():
    base = NormIndex(RECORDS)
    docs, qv = _vectors(base)
    memo: dict = {}
    a = BenchIndex(base, docs, qv.__getitem__, embedder="emb", memo=memo)
    q = ITEMS[1]["question"]
    a.fused(q)
    keys = {k[0] for k in memo}
    assert keys == {"bm25", "dense"}
    a.depth = 3
    assert len(a.fused(q)) <= 6


# ---------------------------------------------------------------- the four steps in a row


def _load_script():
    spec = importlib.util.spec_from_file_location("retrieval_bench_script",
                                                  ROOT / "scripts" / "retrieval_bench.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["retrieval_bench_script"] = mod
    spec.loader.exec_module(mod)
    return mod


class _Param:
    def numel(self):
        return 2_000_000_000          # above the CPU timing's limit: no torch needed


class _Model:
    def parameters(self):
        return [_Param()]


class _Tok:
    def __call__(self, texts, *rest, **kw):
        return {"input_ids": [t.split() for t in texts]}


class FakeEmbedder:
    def __init__(self, model_id, **kw):
        self.model_id = model_id
        self.salt = model_id
        self.max_length = 1024
        self.last_token = True
        self.model = _Model()
        self.tok = _Tok()

    def encode(self, texts, *, query=False):
        return np.stack([_vec(t, 64, self.salt) for t in texts])


class FakeScriptReranker:
    cross = True
    max_length = 512
    task = ""
    prefix: list = []
    suffix: list = []

    def __init__(self, model_id, **kw):
        self.model_id = model_id
        self.model = _Model()
        self.tok = lambda qs, ds, **k: {"input_ids": [d.split() for d in ds]}

    def scores(self, question, docs):
        return [_score(question, d) for d in docs]


class FakeGpu:
    def __init__(self):
        pass

    def sync(self):
        pass

    reset = free = sync

    def now(self):
        return 0.0

    peak = now

    def timed(self, fn):
        return fn(), 0.001


def test_embed_heads_rerank_report_in_a_row(tmp_path, monkeypatch):
    """Each step reads what the one before wrote, and the replay of the exams'
    retriever matches the articles an exam recorded, item by item."""
    import eullm_forge.eval.dense as dense

    script = _load_script()
    monkeypatch.setattr(dense, "Embedder", FakeEmbedder)
    monkeypatch.setattr(dense, "Reranker", FakeScriptReranker)
    monkeypatch.setattr(script, "Gpu", FakeGpu)
    norms = tmp_path / "legislazione_x.chunks.jsonl"
    norms.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in RECORDS),
                     encoding="utf-8")
    items = tmp_path / "practical-dev.jsonl"
    items.write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in ITEMS),
                     encoding="utf-8")
    out, cache = tmp_path / "bench", tmp_path / "cache"
    embs = ["Qwen/Qwen3-Embedding-0.6B", "Qwen/Qwen3-Embedding-8B"]
    rrs = ["Qwen/Qwen3-Reranker-0.6B", "Qwen/Qwen3-Reranker-8B"]
    for e in embs:
        assert script.main(["embed", "--out", str(out), "--items", str(items), "--norms",
                            str(norms), "--cache-dir", str(cache), "--embedder", e]) == 0
    assert script.main(["embed", "--out", str(out), "--items", str(items), "--norms",
                        str(norms), "--cache-dir", str(cache), "--embedder", embs[0]]) == 0
    assert script.main(["heads", "--out", str(out), "--norms", str(norms), "--embedders",
                        *embs, "--rerankers", *rrs]) == 0
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert man["embedders"] == ["Qwen3-Embedding-0.6B", "Qwen3-Embedding-8B"]
    for r in rrs:
        for shard in (0, 1):
            assert script.main(["rerank", "--out", str(out), "--reranker", r, "--shard",
                                str(shard), "--shards", "2"]) == 0
    # run again: nothing left, nothing written twice
    assert script.main(["rerank", "--out", str(out), "--reranker", rrs[0], "--shard", "0",
                        "--shards", "2"]) == 0
    lines = (out / "scores-Qwen3-Reranker-0.6B-0of2.jsonl").read_text(
        encoding="utf-8").splitlines()
    assert len(lines) == len({json.loads(x)["question"] for x in lines})

    # an exam's answers file, written by the exams' own retriever
    base = NormIndex.from_files([norms])
    exam = HybridIndex(base, np.load(next(cache.glob("docvec-Qwen_Qwen3-Embedding-0.6B-*"))),
                       lambda q: FakeEmbedder("Qwen/Qwen3-Embedding-0.6B").encode([q])[0],
                       FakeReranker("Qwen3-Reranker-0.6B"))
    ans = tmp_path / "answers-m-q4-p-k3.jsonl"
    with ans.open("w", encoding="utf-8") as f:
        for it in ITEMS:
            found = exam.search(it["question"], 3)
            f.write(json.dumps({"id": it["id"], "given_articles": sorted(
                f"{r['code']}:{a}" for r in found for a in base.articles_of(r))}) + "\n")
    gguf = tmp_path / "m-q4_k_m.gguf"
    gguf.write_bytes(b"0" * 1024)
    assert script.main(["report", "--out", str(out), "--check", f"{ans}:3",
                        "--llm", f"8b={gguf}"]) == 0
    report = (out / "report.md").read_text(encoding="utf-8")
    n = sum(1 for it in ITEMS if it["metadata"]["tipo"] != "inesistente")
    assert f"| {ans.name} | 3 | {n} | {n} | {n} |" in report
    assert "Qwen3-Reranker-8B" in report and "codes oracle" in report
    assert "lookup plus" in report and "pool 100" in report
    assert (out / "results.csv").read_text(encoding="utf-8").count("\n") > 20


def test_a_held_out_exam_is_refused(tmp_path):
    script = _load_script()
    held = tmp_path / "norm-exam-heldout.jsonl"
    held.write_text("", encoding="utf-8")
    assert script.main(["embed", "--out", str(tmp_path / "o"), "--items", str(held),
                        "--norms", str(held), "--cache-dir", str(tmp_path),
                        "--embedder", "x"]) == 2
