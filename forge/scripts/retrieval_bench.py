#!/usr/bin/env python3
"""Compare retrievers on the development sets: texts found, time, memory, compute.

Four steps, each a job of its own on Leonardo (plans/2026-12-30-retrievers.sh):

    # GPU, one job per embedding model: the legislation's vectors (cached
    # where the exams keep them), each question's vector, what they cost
    python scripts/retrieval_bench.py embed --out DIR --embedder Qwen/Qwen3-Embedding-4B \\
        --items $WORK/eval/practical-dev.jsonl $WORK/eval/norm-exam-devbig.jsonl \\
        --norms $WORK/norms/legislazione_*.chunks.jsonl --cache-dir $WORK/eval/retrieval-cache

    # CPU: the candidates each reranker will read, for every configuration
    python scripts/retrieval_bench.py heads --out DIR --norms ... \\
        --embedders ID ... --rerankers ID ...

    # GPU: one reranker's scores for those candidates, one shard of the questions
    python scripts/retrieval_bench.py rerank --out DIR --reranker ID --shard 0 --shards 4

    # CPU: every configuration, from the vectors and scores above
    python scripts/retrieval_bench.py report --out DIR \\
        --check $WORK/eval/retrieval-x/answers-<model>-q4-p-k3.jsonl:3 --llm 8b=<gguf>

What a configuration is and why each part varies: `eullm_forge.eval.retrieval_bench`.
The report (DIR/report.md, DIR/results.csv) gives, per kind of question, how
often the first k texts hold every article the answer needs, against the
retriever the exams use (exact McNemar p); per model, its parameters, the
GPU memory it took, its time a question on the A100 and, for the models up
to 1.5 B parameters, on the job's CPU cores, and the compute a question
costs (2 x parameters x tokens); and per retriever, the memory of the whole
pipeline beside an answering model's GGUF. ``--check`` replays the exams'
own retriever, with the reranker's scores of the exams' own candidates, and
compares question by question the articles it gives with those an exam
recorded (``given_articles``): if they differ, the bench does not measure
what the exams saw, and the report says so first.

Counts and timings only: no question is printed. Development sets only: a
held-out exam is refused.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import socket
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eullm_forge.eval import NormIndex, load_eval_set  # noqa: E402
from eullm_forge.eval.paired import mcnemar_p  # noqa: E402
from eullm_forge.eval.retrieval_bench import (  # noqa: E402
    KS,
    MAX_DEPTH,
    PROMPT_CHARS,
    BenchItem,
    Config,
    all_configs,
    bench_item,
    current_config,
    given,
    grid,
    heads,
    make_index,
    outcome,
    selection,
    short,
)

# Models up to this size are also timed on the CPU, the consumer's case
# without a GPU; larger ones would take the job's time for a known answer.
CPU_MAX_PARAMS = 1.5e9
CPU_QUERIES = 30
CPU_DOCS = 8
CPU_RERANK_QUESTIONS = 3
CORPUS_SAMPLE = 256
PROBE_ITEMS = 20
POOLS = (10, 20, 50, MAX_DEPTH)


def _held_out(path: Path) -> bool:
    name = str(path).lower()
    return "heldout" in name or "held-out" in name or "norm-exam-answers" in name


def load_items(paths: list[Path]) -> list[BenchItem]:
    items, seen = [], set()
    for p in paths:
        for it in load_eval_set(p):
            b = bench_item(it)
            if b and b.id not in seen:
                items.append(b)
                seen.add(b.id)
    return items


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:   # a line cut by a job's time limit
                continue
    return out


def _gib(n: float) -> float:
    return round(n / 2**30, 3)


class Gpu:
    """Synchronised timing and peak memory, a no-op without CUDA."""

    def __init__(self):
        import torch

        self.torch = torch
        self.cuda = torch.cuda.is_available()

    def sync(self):
        if self.cuda:
            self.torch.cuda.synchronize()

    def reset(self):
        if self.cuda:
            self.torch.cuda.reset_peak_memory_stats()

    def now(self) -> float:
        if self.cuda:
            return _gib(self.torch.cuda.memory_allocated())
        return 0.0

    def peak(self) -> float:
        if self.cuda:
            return _gib(self.torch.cuda.max_memory_allocated())
        return 0.0

    def free(self):
        gc.collect()
        if self.cuda:
            self.torch.cuda.empty_cache()

    def timed(self, fn):
        self.sync()
        t0 = time.perf_counter()
        out = fn()
        self.sync()
        return out, time.perf_counter() - t0


def _ms(xs: list[float]) -> dict:
    if not xs:
        return {}
    s = sorted(xs)
    return {"mean": round(1000 * statistics.fmean(s), 2),
            "median": round(1000 * statistics.median(s), 2),
            "p95": round(1000 * s[min(len(s) - 1, int(0.95 * len(s)))], 2), "n": len(s)}


def _threads() -> int:
    return int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1)


# ---------------------------------------------------------------- prepare

def measure_embedder(model_id: str, base: NormIndex, fingerprint: str, questions: list[str],
                     cache_dir: Path | None, gpu: Gpu):
    """The question vectors of one embedding model, and what they cost."""
    import numpy as np

    from eullm_forge.eval.dense import TASK, Embedder, cached_doc_vectors, doc_text

    gpu.reset()
    t0 = time.perf_counter()
    emb = Embedder(model_id)
    load_s = time.perf_counter() - t0
    params = sum(p.numel() for p in emb.model.parameters())
    vram_load = gpu.now()
    docs = [doc_text(r) for r in base.records]
    doc_tokens = [min(len(ids), emb.max_length) for ids in emb.tok(docs)["input_ids"]]
    emb.encode(docs[:8])                                   # warm-up
    _, sample_s = gpu.timed(lambda: emb.encode(docs[:CORPUS_SAMPLE]))
    sample_tokens = sum(doc_tokens[:CORPUS_SAMPLE])
    t0 = time.perf_counter()
    vecs = cached_doc_vectors(base, emb, cache_dir, fingerprint)
    corpus_s = time.perf_counter() - t0
    vram_corpus = gpu.peak()
    gpu.reset()
    emb.encode([questions[0]], query=True)                 # warm-up
    times, rows = [], []
    for q in questions:                                    # one at a time, as the exams ask
        v, dt = gpu.timed(lambda q=q: emb.encode([q], query=True))
        rows.append(v[0])
        times.append(dt)
    qvecs = np.stack(rows).astype(np.float32)
    q_texts = ([f"Instruct: {TASK}\nQuery:{q}" for q in questions] if emb.last_token
               else questions)
    q_tokens = statistics.fmean(len(ids) for ids in emb.tok(q_texts)["input_ids"])
    vram_query = gpu.peak()
    search = []
    for q in qvecs[:100]:
        t0 = time.perf_counter()
        np.argsort(-(vecs @ q), kind="stable")
        search.append(time.perf_counter() - t0)
    out = {
        "model": model_id, "name": short(model_id), "kind": "embedder",
        "params": params, "dim": int(vecs.shape[1]), "records": int(vecs.shape[0]),
        "load_s": round(load_s, 1), "vram_load_gib": vram_load,
        "vram_corpus_gib": vram_corpus, "vram_query_gib": vram_query,
        "corpus_tokens": int(sum(doc_tokens)),
        "corpus_gpu_s_est": round(sample_s / max(1, sample_tokens) * sum(doc_tokens), 1),
        "corpus_s_this_run": round(corpus_s, 1), "query_ms": _ms(times),
        "query_tokens": round(q_tokens, 1),
        "gflops_query": round(2 * params * q_tokens / 1e9, 2),
        "gflops_corpus": round(2 * params * sum(doc_tokens) / 1e9),
        "index_mib_f32": round(vecs.nbytes / 2**20, 1), "search_ms": _ms(search),
        "docvec_dim": int(vecs.shape[1]),
    }
    emb = None   # the GPU's memory back before the CPU copy loads
    gpu.free()
    if params <= CPU_MAX_PARAMS:
        import torch

        torch.set_num_threads(_threads())
        cpu = Embedder(model_id, device="cpu")
        cpu.encode([questions[0]], query=True)
        ct = []
        for q in questions[:CPU_QUERIES]:
            t0 = time.perf_counter()
            cpu.encode([q], query=True)
            ct.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        cpu.encode(docs[:CPU_DOCS])
        per_tok = (time.perf_counter() - t0) / max(1, sum(doc_tokens[:CPU_DOCS]))
        out |= {"cpu_threads": _threads(), "cpu_query_ms": _ms(ct),
                "corpus_cpu_s_est": round(per_tok * sum(doc_tokens))}
        cpu = None
        gc.collect()
    return qvecs, vecs, out


def questions_hash(questions: list[str]) -> str:
    import hashlib

    return hashlib.sha256("\n".join(questions).encode("utf-8")).hexdigest()[:16]


def write_items(out: Path, items: list[BenchItem], questions: list[str]) -> None:
    """items.jsonl and questions.json, the same from every job that writes them."""
    tag = f".{socket.gethostname()}.{os.getpid()}.tmp"
    lines = [json.dumps({"id": it.id, "question": it.question, "subset": it.subset,
                         "needed": sorted(f"{c}:{n}" for c, n in it.needed)},
                        ensure_ascii=False) for it in items]
    for name, text in (("items.jsonl", "\n".join(lines) + "\n"),
                       ("questions.json", json.dumps(questions, ensure_ascii=False))):
        tmp = out / (name + tag)
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(out / name)


def read_items(out: Path) -> tuple[list[BenchItem], list[str]]:
    items = [BenchItem(r["id"], r["question"], r["subset"],
                       frozenset(tuple(x.split(":", 1)) for x in r["needed"]))
             for r in read_jsonl(out / "items.jsonl")]
    return items, read_json(out / "questions.json")


def cmd_embed(a) -> int:
    """One embedding model: the legislation's vectors (from the exams' cache
    when it holds them), each question's vector, what they cost."""
    import numpy as np

    from eullm_forge.eval.dense import docvec_cache_path, files_fingerprint

    if any(_held_out(p) for p in a.items):
        print("[bench] development sets only: a held-out exam was given", file=sys.stderr)
        return 2
    a.out.mkdir(parents=True, exist_ok=True)
    items = load_items(a.items)
    base = NormIndex.from_files(a.norms)
    fp = files_fingerprint(a.norms)
    questions = sorted({it.question for it in items})
    write_items(a.out, items, questions)
    counts: dict[str, int] = defaultdict(int)
    for it in items:
        counts[it.subset] += 1
    name = short(a.embedder)
    tfile, vfile = a.out / f"timing-emb-{name}.json", a.out / f"emb-{name}.npy"
    if tfile.exists() and vfile.exists():
        info = read_json(tfile)
        if info.get("questions") == questions_hash(questions) and "error" not in info:
            print(f"[bench] {name}: measured already", flush=True)
            return 0
    print(f"[bench] {name}: {len(items)} items ({dict(counts)}), {len(questions)} questions, "
          f"{len(base.records):,} legislation records", flush=True)
    gpu = Gpu()
    try:
        qv, _dv, info = measure_embedder(a.embedder, base, fp, questions, a.cache_dir, gpu)
    except Exception as exc:  # recorded, so that the report says which model and why
        write_json(tfile, {"model": a.embedder, "name": name,
                           "error": f"{type(exc).__name__}: {exc}"})
        print(f"[bench] {name}: FAILED {type(exc).__name__}: {exc}", flush=True)
        return 1
    info |= {"docvec_path": str(docvec_cache_path(a.cache_dir, a.embedder, fp,
                                                   len(base.records))),
             "questions": questions_hash(questions), "fingerprint": fp}
    np.save(vfile, qv)
    write_json(tfile, info)
    print(f"[bench] {name}: {info['params'] / 1e9:.2f} B parameters, a query "
          f"{info['query_ms'].get('median')} ms, {info['vram_query_gib']} GiB at most", flush=True)
    return 0


def load_embedders(out: Path, names: list[str], questions: list[str], notes: list[str]):
    """The vectors and timings of the embedders whose job finished."""
    import numpy as np

    docvecs, qvecs, timing = {}, {}, {}
    qh = questions_hash(questions)
    for name in names:
        tfile, vfile = out / f"timing-emb-{name}.json", out / f"emb-{name}.npy"
        if not tfile.exists():
            notes.append(f"{name}: its embedding job wrote nothing: left out")
            continue
        info = read_json(tfile)
        timing[name] = info
        if "error" in info:
            notes.append(f"{name}: did not load ({info['error'][:120]}): left out")
            continue
        if info.get("questions") != qh or not vfile.exists():
            notes.append(f"{name}: its vectors are of other questions: left out")
            del timing[name]
            continue
        docvecs[name] = np.load(info["docvec_path"])
        qvecs[name] = dict(zip(questions, np.load(vfile), strict=True))
    return docvecs, qvecs, timing


def cmd_heads(a) -> int:
    """The candidates each reranker will read: for each question, the union of
    the heads of every configuration with a reranker. CPU only."""
    items, questions = read_items(a.out)
    base = NormIndex.from_files(a.norms)
    notes: list[str] = []
    docvecs, qvecs, _ = load_embedders(a.out, [short(e) for e in a.embedders], questions, notes)
    for n in notes:
        print(f"[bench] {n}", flush=True)
    ok = list(docvecs)
    rerankers = [short(r) for r in a.rerankers]
    current = current_config(short(a.current_embedder), short(a.current_reranker))
    if current.embedder not in ok:
        print(f"[bench] the current embedder {current.embedder} is missing: no baseline",
              file=sys.stderr)
        return 1
    wide_e = short(a.wide_embedder) or (ok[-1] if ok else None)
    if wide_e not in ok:
        wide_e = ok[-1]
    sections = grid(ok, rerankers, current, wide_e, short(a.wide_reranker) or None)
    configs = [c for c in all_configs(sections, current) if c.reranker]
    memo: dict = {}
    union: dict[str, set[int]] = defaultdict(set)
    t0 = time.perf_counter()
    for cfg in configs:
        idx = make_index(cfg, base, docvecs, qvecs, items=items, memo=memo)
        for q in questions:
            union[q].update(heads(idx, q))
    cur = make_index(current, base, docvecs, qvecs, items=items, memo=memo)
    probe = make_index(Config(current.first, None, depth=MAX_DEPTH), base, docvecs, qvecs,
                       items=items, memo=memo)
    with (a.out / "heads.jsonl").open("w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps({"question": q, "heads": sorted(union[q]),
                                "current_head": heads(cur, q),
                                "probe": probe.fused(q)[:MAX_DEPTH]}, ensure_ascii=False) + "\n")
    bm = []
    for q in questions[:100]:
        t1 = time.perf_counter()
        base.bm25(q, 50)
        bm.append(time.perf_counter() - t1)
    write_json(a.out / "timing-search.json", {"bm25_ms": _ms(bm), "records": len(base.records)})
    pairs = sum(len(v) for v in union.values())
    write_json(a.out / "manifest.json", {
        "norms": [str(p) for p in a.norms], "records": len(base.records),
        "questions": questions_hash(questions), "embedders": ok,
        "rerankers": rerankers, "reranker_ids": a.rerankers,
        "current": {"embedder": current.embedder, "reranker": current.reranker},
        "wide": {"embedder": wide_e, "reranker": short(a.wide_reranker) or None},
        "configs_with_reranker": len(configs), "pairs_per_reranker": pairs, "notes": notes})
    print(f"[bench] {len(configs)} configurations with a reranker, in "
          f"{time.perf_counter() - t0:.0f} s; each reranker scores {pairs:,} (question, text) "
          f"pairs, {pairs / max(1, len(questions)):.0f} a question", flush=True)
    return 0


# ---------------------------------------------------------------- rerank

def pair_tokens(rr, question: str, docs: list[str]) -> list[int]:
    """Tokens of each (question, text) the reranker reads, as it truncates them."""
    if rr.cross:
        enc = rr.tok([question] * len(docs), docs, truncation=True, max_length=rr.max_length)
        return [len(x) for x in enc["input_ids"]]
    room = rr.max_length - len(rr.prefix) - len(rr.suffix)
    pairs = [f"<Instruct>: {rr.task}\n<Query>: {question}\n<Document>: {d}" for d in docs]
    enc = rr.tok(pairs, padding=False, truncation="longest_first",
                 return_attention_mask=False, max_length=room)
    return [len(x) + len(rr.prefix) + len(rr.suffix) for x in enc["input_ids"]]


def probe_latency(rr, base, rows, gpu: Gpu, params: int) -> dict:
    """Per question, at each pool size: the time, tokens, compute and memory
    the reranker takes to read that many candidates, as the exams call it."""
    from eullm_forge.eval.dense import doc_text

    out = {}
    if rows:   # warm-up
        rr.scores(rows[0]["question"], [doc_text(base.records[i]) for i in rows[0]["probe"][:4]])
    for pool in POOLS:
        gpu.reset()
        times, toks = [], []
        for r in rows:
            docs = [doc_text(base.records[i]) for i in r["probe"][:pool]]
            _, dt = gpu.timed(lambda q=r["question"], d=docs: rr.scores(q, d))
            times.append(dt)
            toks.append(sum(pair_tokens(rr, r["question"], docs)))
        mean_tok = statistics.fmean(toks) if toks else 0.0
        out[str(pool)] = {"ms": _ms(times), "tokens": round(mean_tok),
                          "gflops": round(2 * params * mean_tok / 1e9, 1),
                          "vram_peak_gib": gpu.peak()}
    return out


def cmd_rerank(a) -> int:
    """One reranker's scores for the candidates of one shard of the questions.

    Resumable: a question already scored is skipped, so the same job run
    again after a time limit carries on. The reranker of the current
    retriever also scores, for each question, the exams' own head in the
    exams' order (``exact``), so the bench can replay what an exam was given.
    """
    from eullm_forge.eval.dense import Reranker, doc_text

    man = read_json(a.out / "manifest.json")
    rows = read_jsonl(a.out / "heads.jsonl")
    name = short(a.reranker)
    mine = [r for i, r in enumerate(rows) if i % a.shards == a.shard]
    outp = a.out / f"scores-{name}-{a.shard}of{a.shards}.jsonl"
    done = {r["question"] for r in read_jsonl(outp)}
    todo = [r for r in mine if r["question"] not in done]
    lat_file, cpu_file = a.out / f"latency-{name}.json", a.out / f"cpu-{name}.json"
    first = a.shard == 0
    print(f"[bench] {name} shard {a.shard}/{a.shards}: {len(mine)} questions, {len(todo)} "
          f"left", flush=True)
    if not todo and (not first or (lat_file.exists() and cpu_file.exists())):
        return 0
    base = NormIndex.from_files(man["norms"])
    if len(base.records) != man["records"]:
        print(f"[bench] the legislation has {len(base.records)} records, the candidates were "
              f"chosen over {man['records']}: run the bench again", file=sys.stderr)
        return 1
    exact = name == man["current"]["reranker"]
    gpu = Gpu()
    gpu.reset()
    t0 = time.perf_counter()
    rr = Reranker(a.reranker, batch_size=a.batch_size)
    load_s = time.perf_counter() - t0
    params = sum(p.numel() for p in rr.model.parameters())
    vram_load = gpu.now()
    if first and not lat_file.exists():
        write_json(lat_file, {"model": a.reranker, "name": name, "params": params,
                              "cross_encoder": rr.cross, "max_length": rr.max_length,
                              "batch_size": a.batch_size, "load_s": round(load_s, 1),
                              "vram_load_gib": vram_load, "questions": PROBE_ITEMS,
                              "pools": probe_latency(rr, base, rows[:PROBE_ITEMS], gpu,
                                                     params)})
    tokens = pairs = 0
    seconds = 0.0
    gpu.reset()
    with outp.open("a", encoding="utf-8") as f:
        for r in todo:
            q = r["question"]
            docs = [doc_text(base.records[i]) for i in r["heads"]]
            s, dt = gpu.timed(lambda q=q, d=docs: rr.scores(q, d))
            seconds += dt
            pairs += len(docs)
            tokens += sum(pair_tokens(rr, q, docs))
            row = {"question": q, "heads": r["heads"], "scores": [round(x, 6) for x in s]}
            if exact:
                row["exact"] = [round(x, 6) for x in rr.scores(
                    q, [doc_text(base.records[i]) for i in r["current_head"]])]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    tfile = a.out / f"timing-rr-{name}-{a.shard}of{a.shards}.json"
    prev = read_json(tfile) if tfile.exists() else {}
    write_json(tfile, {"name": name, "params": params,
                       "vram_peak_gib": max(gpu.peak(), prev.get("vram_peak_gib", 0)),
                       "pairs": pairs + prev.get("pairs", 0),
                       "tokens": tokens + prev.get("tokens", 0),
                       "seconds": round(seconds + prev.get("seconds", 0), 1)})
    rr = None
    gpu.free()
    print(f"[bench] {name} shard {a.shard}: {pairs:,} pairs, {tokens:,} tokens in "
          f"{seconds:.0f} s", flush=True)
    if first and not cpu_file.exists():
        if params > CPU_MAX_PARAMS:
            write_json(cpu_file, {"skipped": f"{params / 1e9:.1f} B parameters"})
            return 0
        import torch

        torch.set_num_threads(_threads())
        cpu = Reranker(a.reranker, batch_size=a.batch_size, device="cpu")
        ct = []
        for r in rows[:CPU_RERANK_QUESTIONS]:
            docs = [doc_text(base.records[i]) for i in r["probe"][:20]]
            t0 = time.perf_counter()
            cpu.scores(r["question"], docs)
            ct.append(time.perf_counter() - t0)
        write_json(cpu_file, {"threads": _threads(), "pool": 20, "ms": _ms(ct)})
    return 0


# ---------------------------------------------------------------- report

def load_scores(out: Path, name: str, questions: set[str]) -> tuple[dict, dict, int]:
    """A reranker's scores from all its shards (and the exams' own head's,
    for the current reranker), and how many questions lack them."""
    scores, exact, seen = {}, {}, set()
    for p in sorted(out.glob(f"scores-{name}-*of*.jsonl")):
        for r in read_jsonl(p):
            seen.add(r["question"])
            for i, s in zip(r["heads"], r["scores"], strict=True):
                scores[(r["question"], i)] = s
            if "exact" in r:
                exact[r["question"]] = r["exact"]
    return scores, exact, len(questions - seen)


class ExactScores(dict):
    """The scores of the exams' own head for each question, as the exams
    computed them: one batch composition, so the same numbers."""

    @classmethod
    def build(cls, heads_rows: list[dict], exact: dict) -> ExactScores:
        out = cls()
        for r in heads_rows:
            s = exact.get(r["question"])
            if s is not None:
                for i, x in zip(r["current_head"], s, strict=True):
                    out[(r["question"], i)] = x
        return out


def pct(xs: list[bool]) -> str:
    return f"{100 * sum(xs) / len(xs):.1f}" if xs else "-"


SUBSETS = ("pratica", "argomento", "nominata")
TITLES = {
    "first": "First stage alone, no reranker: BM25, an embedding model, the two fused",
    "rerank": "Embedder and reranker apart: each first stage under each reranker",
    "pool": "Candidates the reranker reads (pool; depth 100 for the pool of 100)",
    "codes": "Code filter: none, named, named in more ways, voted, the item's own (oracle)",
    "lookup": "Exact lookup of a named article: off, on, also without its code (plus)",
}


def cmd_report(a) -> int:
    man = read_json(a.out / "manifest.json")
    items, questions = read_items(a.out)
    base = NormIndex.from_files(man["norms"])
    if len(base.records) != man["records"]:
        print("[bench] the legislation changed since the candidates were chosen: run the "
              "bench again", file=sys.stderr)
        return 1
    notes: list[str] = list(man.get("notes", []))
    docvecs, qvecs, timing = load_embedders(a.out, man["embedders"], questions, [])
    qset = set(questions)
    scores, rr_ok = {}, []
    exact_raw: dict = {}
    for name in man["rerankers"]:
        s, ex, missing = load_scores(a.out, name, qset)
        if missing:
            notes.append(f"{name}: {missing} of {len(qset)} questions not scored (a shard did "
                         "not finish): its configurations are left out")
            continue
        scores[name] = s
        rr_ok.append(name)
        if ex:
            exact_raw = ex
    current = current_config(man["current"]["embedder"], man["current"]["reranker"])
    if current.reranker not in rr_ok or current.embedder not in docvecs:
        print(f"[bench] the current retriever ({current.name}) is not complete: no baseline",
              file=sys.stderr)
        return 1
    sections = grid(list(docvecs), rr_ok, current, man["wide"]["embedder"],
                    man["wide"]["reranker"])
    configs = all_configs(sections, current)
    memo: dict = {}
    res: dict[Config, dict] = {}
    t0 = time.perf_counter()
    for cfg in configs:
        idx = make_index(cfg, base, docvecs, qvecs, items=items, memo=memo,
                         scores=scores.get(cfg.reranker))
        res[cfg] = {it.id: outcome(idx, cfg, it) for it in items}
    print(f"[bench] {len(configs)} configurations over {len(items)} items in "
          f"{time.perf_counter() - t0:.0f} s", flush=True)
    exact = ExactScores.build(read_jsonl(a.out / "heads.jsonl"), exact_raw)
    replay = make_index(current, base, docvecs, qvecs, items=items, memo=memo, scores=exact)

    lines = ["# Retrievers on the development sets", "",
             f"{len(items)} questions, {man['records']:,} legislation records; embedders "
             f"{', '.join(docvecs)}; rerankers {', '.join(rr_ok)}. The current retriever "
             f"(the exams'): **{current.name}**. full@k: share of the questions whose first k "
             "texts hold every article the answer needs; any@3: at least one; recall@3: the "
             "share of the needed articles found; chars: characters put in the prompt "
             f"(each text cut at {PROMPT_CHARS}). `b:c p`: questions this configuration covers "
             "fully and the current does not, the reverse, exact McNemar p.", ""]
    if notes:
        lines += ["**Left out:**", "", *[f"- {n}" for n in notes], ""]
    lines += check_section(a.check, replay, current, items, res)
    lines += noise_section(replay, current, items, res)
    lines += dataset_section(items)
    rows_csv = []
    for sec, cfgs in sections.items():
        lines += [f"## {TITLES[sec]}", ""]
        for sub in SUBSETS:
            its = [it for it in items if it.subset == sub]
            if not its:
                continue
            lines += [f"### {sub} ({len(its)} questions)", "", TABLE_HEADER]
            for cfg in [current, *[c for c in cfgs if c != current]]:
                row, csv_row = table_row(cfg, its, res, current)
                lines.append(row)
                rows_csv.append([sec, sub, *csv_row])
            lines.append("")
    rr_timing = reranker_timing(a.out, rr_ok)
    lines += cost_section(a.out, timing, rr_timing)
    lines += pipeline_section(a, timing, rr_timing, configs, current, res, items)
    report = "\n".join(lines) + "\n"
    (a.out / "report.md").write_text(report, encoding="utf-8")
    with (a.out / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["section", "subset", "config", "n", *[f"full@{k}" for k in KS], "any@3",
                    "recall@3", "chars@3", "chars@6", "only_cfg@3", "only_current@3", "p@3",
                    "only_cfg@6", "only_current@6", "p@6"])
        w.writerows(rows_csv)
    print(report)
    return 0


TABLE_HEADER = ("| configuration | full@3 | full@6 | full@10 | any@3 | recall@3 | chars@3 | "
                "chars@6 | vs current @3 | vs current @6 |\n"
                "|---|---|---|---|---|---|---|---|---|---|")


def table_row(cfg: Config, its: list[BenchItem], res, current: Config):
    o = [res[cfg][it.id] for it in its]
    cur = [res[current][it.id] for it in its]
    full = [round(100 * sum(x.full[k] for x in o) / len(o), 1) for k in KS]
    anyp = round(100 * sum(x.any[3] for x in o) / len(o), 1)
    rec = round(100 * statistics.fmean(x.frac[3] for x in o), 1)
    ch3 = round(statistics.fmean(x.chars[3] for x in o))
    ch6 = round(statistics.fmean(x.chars[6] for x in o))
    vs, vs_csv = [], []
    for k in (3, 6):
        b = sum(x.full[k] and not y.full[k] for x, y in zip(o, cur, strict=True))
        c = sum(y.full[k] and not x.full[k] for x, y in zip(o, cur, strict=True))
        p = mcnemar_p(b, c)
        vs.append("-" if cfg == current else f"{b}:{c} p {p:.3f}")
        vs_csv += [b, c, round(p, 4)]
    name = f"**{cfg.name}**" if cfg == current else cfg.name
    row = (f"| {name} | {' | '.join(f'{x:.1f}' for x in full)} | {anyp:.1f} | {rec:.1f} | "
           f"{ch3} | {ch6} | {vs[0]} | {vs[1]} |")
    return row, [cfg.name, len(its), *full, anyp, rec, ch3, ch6, *vs_csv]


def dataset_section(items: list[BenchItem]) -> list[str]:
    from eullm_forge.eval.retrieval import named_articles, named_code
    from eullm_forge.eval.retrieval_bench import named_code_plus

    lines = ["## The questions", "",
             "| subset | n | articles needed (mean) | more than one code | code named | "
             "code named, more ways | article named | both |",
             "|---|---|---|---|---|---|---|---|"]
    for sub in SUBSETS:
        its = [it for it in items if it.subset == sub]
        if not its:
            continue
        lines.append(
            f"| {sub} | {len(its)} | {statistics.fmean(len(it.needed) for it in its):.2f} | "
            f"{sum(len(it.codes) > 1 for it in its)} | "
            f"{sum(bool(named_code(it.question)) for it in its)} | "
            f"{sum(bool(named_code_plus(it.question)) for it in its)} | "
            f"{sum(bool(named_articles(it.question)) for it in its)} | "
            f"{sum(bool(named_code(it.question) and named_articles(it.question)) for it in its)}"
            " |")
    return lines + [""]


def check_section(checks: list[str], replay, current: Config, items, res) -> list[str]:
    """The exams' retriever replayed, with the exams' own reranker scores,
    against the articles an exam recorded, question by question."""
    if not checks:
        return []
    lines = ["## Does the bench give what the exams gave?", "",
             "The current retriever replayed with the reranker's scores of the exams' own "
             "candidates, in the exams' order and batches, against the articles each exam "
             "recorded (`given_articles`).", "",
             "| answers file | k | questions | same articles | same all-needed | "
             "all-needed: exam / bench | first ids that differ |",
             "|---|---|---|---|---|---|---|"]
    by_id = {it.id: it for it in items}
    for spec in checks:
        path, _, k = spec.rpartition(":")
        k = int(k)
        n = same = same_full = full_exam = full_bench = 0
        differ = []
        for r in read_jsonl(Path(path)):
            it = by_id.get(r.get("id"))
            if it is None or r.get("given_articles") is None:
                continue
            n += 1
            mine = given(replay, selection(replay, current, it.question, k))
            theirs = frozenset(tuple(x.split(":", 1)) for x in r["given_articles"])
            same += mine == theirs
            fe, fb = it.needed <= theirs, it.needed <= mine
            full_exam += fe
            full_bench += fb
            same_full += fe == fb
            if mine != theirs and len(differ) < 5:
                differ.append(it.id)
        lines.append(f"| {Path(path).name} | {k} | {n} | {same} | {same_full} | "
                     f"{full_exam} / {full_bench} | {', '.join(differ) or '-'} |")
    return lines + ["", "If `same articles` is well below `questions`, the tables below do "
                    "not describe what the exams' models were given.", ""]


def noise_section(replay, current: Config, items, res) -> list[str]:
    """How much the reranker's batches move the result: the current retriever
    with the scores of the exams' batches against those of the bench's."""
    lines = ["## The reranker's own noise", "",
             "The same retriever, with the reranker's scores computed in the exams' batches and "
             "in the bench's (other texts beside each one, so other padding, in bf16).", "",
             "| subset | n | same 3 texts | full@3 exams' batches | full@3 bench's |",
             "|---|---|---|---|---|"]
    for sub in SUBSETS:
        its = [it for it in items if it.subset == sub]
        if not its:
            continue
        same = full_x = 0
        for it in its:
            mine = [id(r) for r in selection(replay, current, it.question, 3)]
            full_x += it.needed <= given(replay, selection(replay, current, it.question, 3))
            same += mine == [id(replay.records[i]) for i in res[current][it.id].ids[:3]]
        full_b = sum(res[current][it.id].full[3] for it in its)
        lines.append(f"| {sub} | {len(its)} | {same} | {full_x} | {full_b} |")
    return lines + [""]


def reranker_timing(out: Path, names: list[str]) -> dict:
    rr: dict[str, dict] = {}
    for name in names:
        t = {"pairs": 0, "tokens": 0, "seconds": 0.0, "vram_peak_gib": 0.0}
        for p in sorted(out.glob(f"timing-rr-{name}-*of*.json")):
            info = read_json(p)
            for k in ("pairs", "tokens", "seconds"):
                t[k] += info.get(k) or 0
            t["vram_peak_gib"] = max(t["vram_peak_gib"], info.get("vram_peak_gib") or 0)
            t["params"] = info.get("params")
        lat = out / f"latency-{name}.json"
        if lat.exists():
            t |= {"latency": read_json(lat)}
            t["params"] = t["latency"].get("params", t.get("params"))
        cpu = out / f"cpu-{name}.json"
        if cpu.exists():
            t["cpu"] = read_json(cpu)
        rr[name] = t
    return rr


def _get(d: dict, *path, default="-"):
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return default
        d = d[p]
    return d


def cost_section(out: Path, timing: dict, rr_timing: dict) -> list[str]:
    lines = ["## What each model costs", "",
             "Measured in the bench's jobs: one A100 64 GB in bf16, and the job's CPU cores in "
             "float32 for the models up to 1.5 B parameters. GPU memory: what PyTorch held at "
             "most, weights included. GFLOPs: 2 x parameters x tokens. A question is embedded "
             "alone, as the exams do.", "",
             "| embedder | params (B) | dim | GPU GiB: loaded / queries / corpus | query ms "
             "GPU (median, p95) | query ms CPU | GFLOPs a query | corpus tokens | corpus s "
             "GPU / CPU (est.) | index MiB (f32) | dense search ms |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, t in timing.items():
        if "error" in t:
            lines.append(f"| {name} | not loaded: {t['error'][:100]} |  |  |  |  |  |  |  |  |  |")
            continue
        lines.append(
            f"| {name} | {t['params'] / 1e9:.2f} | {t['dim']} | {t['vram_load_gib']} / "
            f"{t['vram_query_gib']} / {t['vram_corpus_gib']} | {_get(t, 'query_ms', 'median')}"
            f", {_get(t, 'query_ms', 'p95')} | {_get(t, 'cpu_query_ms', 'median')} | "
            f"{t['gflops_query']} | {t['corpus_tokens']:,} | {t['corpus_gpu_s_est']} / "
            f"{t.get('corpus_cpu_s_est', '-')} | {t['index_mib_f32']} | "
            f"{_get(t, 'search_ms', 'median')} |")
    search = read_json(out / "timing-search.json") if (out / "timing-search.json").exists() \
        else {}
    lines += ["", f"BM25 (pure Python, one CPU core): {_get(search, 'bm25_ms', 'median')} ms a "
              f"question over {search.get('records', 0):,} records.", "",
              "| reranker | params (B) | GPU GiB: loaded / most | tokens/s GPU | "
              + " | ".join(f"pool {p}: ms / GFLOPs / GiB" for p in POOLS)
              + " | CPU ms, pool 20 |", "|---|---|---|---|" + "---|" * len(POOLS) + "---|"]
    for name, t in rr_timing.items():
        cells = [f"{_get(t, 'latency', 'pools', str(p), 'ms', 'median')} / "
                 f"{_get(t, 'latency', 'pools', str(p), 'gflops')} / "
                 f"{_get(t, 'latency', 'pools', str(p), 'vram_peak_gib')}" for p in POOLS]
        tps = round(t["tokens"] / t["seconds"]) if t.get("seconds") else "-"
        cpu = _get(t, "cpu", "ms", "median", default=_get(t, "cpu", "skipped"))
        params = t.get("params") or 0
        lines.append(f"| {name} | {params / 1e9:.2f} | {_get(t, 'latency', 'vram_load_gib')} / "
                     f"{t['vram_peak_gib']} | {tps} | {' | '.join(cells)} | {cpu} |")
    return lines + [""]


def _llms(specs: list[str]) -> list[tuple[str, float]]:
    out = []
    for spec in specs:
        name, _, path = spec.partition("=")
        p = Path(path or name)
        if p.exists():
            out.append((name if path else p.stem, p.stat().st_size / 2**30))
    return out


def card(gib: float) -> str:
    for cap in (8, 12, 16, 24):
        if gib <= cap:
            return f"{cap} GB"
    return "> 24 GB"


def pipeline_section(a, timing, rr_timing, configs, current, res, items) -> list[str]:
    """Per retriever: texts found on the practical exam, time a question, and
    the GPU memory of the whole pipeline with an answering model."""
    llms = _llms(a.llm)
    search = read_json(a.out / "timing-search.json") if (a.out / "timing-search.json").exists() \
        else {}
    bm25 = _get(search, "bm25_ms", "median", default=0)
    head = ["configuration", "full@3 pratica", "full@6 pratica", "ms GPU", "ms CPU",
            "retrieval GPU GiB"] + [f"with {n} ({g:.1f} GiB + {a.llm_overhead_gib})"
                                    for n, g in llms]
    lines = ["## The whole retrieval, and what it needs beside the answering model", "",
             "Time a question: the measured medians added (query embedding, dense search, "
             "BM25, reranking); CPU: the whole retrieval on the CPU, the GPU left to the "
             "answering model (`-` where a model was not timed on the CPU). Memory: what the "
             "retrieval models took in bf16, plus the answering model's GGUF and "
             f"{a.llm_overhead_gib} GiB assumed for its context (an estimate, not a measure); "
             "in brackets the smallest consumer card it fits (8, 12, 16, 24 GB). A quantised "
             "copy of the retrieval models would take less; that is not measured here.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    prat = [it for it in items if it.subset == "pratica"]
    shown = [c for c in configs
             if c == current or (c.codes == "named" and c.lookup == "on" and c.depth == 50
                                 and (c.reranker is None or c.pool == 20))]
    for cfg in dict.fromkeys(shown):
        e = timing.get(cfg.embedder) if cfg.embedder else None
        r = rr_timing.get(cfg.reranker) if cfg.reranker else None
        kind = cfg.first.partition(":")[0]
        gpu_ms = cpu_ms = bm25 if kind in ("bm25", "hybrid") else 0.0
        gib, cpu_ok = 0.0, True
        if e and "error" not in e:
            dense = _get(e, "search_ms", "median", default=0)
            gpu_ms += _get(e, "query_ms", "median", default=0) + dense
            cq = _get(e, "cpu_query_ms", "median", default=None)
            cpu_ok = cq is not None
            cpu_ms += (cq or 0) + dense
            gib += e["vram_query_gib"]
        if r:
            pool = _get(r, "latency", "pools", str(cfg.pool), default={})
            gpu_ms += _get(pool, "ms", "median", default=0)
            gib += _get(pool, "vram_peak_gib", default=0) or r.get("vram_peak_gib", 0)
            cr = _get(r, "cpu", "ms", "median", default=None)
            if cfg.pool == 20 and cr is not None:
                cpu_ms += cr
            else:
                cpu_ok = False
        o = [res[cfg][it.id] for it in prat]
        cells = [f"**{cfg.name}**" if cfg == current else cfg.name,
                 pct([x.full[3] for x in o]), pct([x.full[6] for x in o]), f"{gpu_ms:.0f}",
                 f"{cpu_ms:.0f}" if cpu_ok else "-", f"{gib:.1f}"]
        for _, g in llms:
            total = gib + g + a.llm_overhead_gib
            cells.append(f"{total:.1f} ({card(total)})")
        lines.append("| " + " | ".join(cells) + " |")
    return lines + [""]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed", help="GPU: one embedding model's vectors and timings")
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--items", type=Path, nargs="+", required=True)
    e.add_argument("--norms", type=Path, nargs="+", required=True)
    e.add_argument("--cache-dir", type=Path, required=True,
                   help="where the legislation's vectors are kept (the exams' cache)")
    e.add_argument("--embedder", required=True)
    h = sub.add_parser("heads", help="CPU: the candidates every reranker reads")
    h.add_argument("--out", type=Path, required=True)
    h.add_argument("--norms", type=Path, nargs="+", required=True)
    h.add_argument("--embedders", nargs="+", required=True, help="smallest first")
    h.add_argument("--rerankers", nargs="+", required=True, help="smallest first")
    h.add_argument("--current-embedder", default="Qwen/Qwen3-Embedding-0.6B")
    h.add_argument("--current-reranker", default="Qwen/Qwen3-Reranker-0.6B")
    h.add_argument("--wide-embedder", default="",
                   help="also measured with every pool and filter (default: the last)")
    h.add_argument("--wide-reranker", default="", help="(default: the last)")
    r = sub.add_parser("rerank", help="GPU: one reranker's scores, one shard")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--reranker", required=True)
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--shards", type=int, default=1)
    r.add_argument("--batch-size", type=int, default=8, help="as the exams (dense.Reranker)")
    s = sub.add_parser("report", help="CPU: every configuration, the costs, report.md")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--check", nargs="*", default=[], metavar="ANSWERS.jsonl:K",
                   help="an exam's answers file and its k: replay the exams' retriever "
                        "against the articles it recorded")
    s.add_argument("--llm", nargs="*", default=[], metavar="NAME=GGUF",
                   help="an answering model, for the memory of the whole pipeline")
    s.add_argument("--llm-overhead-gib", type=float, default=1.5,
                   help="memory assumed for the answering model's context and buffers")
    a = ap.parse_args(argv)
    if a.cmd == "rerank" and not 0 <= a.shard < a.shards:
        ap.error("--shard must be in [0, --shards)")
    if a.cmd == "report" and any(_held_out(Path(c.rpartition(":")[0])) for c in a.check):
        ap.error("development sets only: a held-out answers file was given")
    return {"embed": cmd_embed, "heads": cmd_heads, "rerank": cmd_rerank,
            "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
