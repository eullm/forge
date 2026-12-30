"""Which retriever brings the model the texts it needs, and at what cost.

On 28-12-2026 (experiments log, section 47) the practical exam showed that
the texts given decide more than the model: with three texts retrieved, 43%
of the questions had every article their answer needs in hand, and given
those articles every model answered about twenty more questions right of
145. This measures retrieval alone, without asking any model a question:
for each configuration, how often the first k texts hold every article an
item needs (``full``), at least one (``any``), and how many characters they
put in the prompt.

What varies, one thing at a time, against the retriever the exams use
(`current_config`: BM25 and Qwen3-Embedding-0.6B fused, the first 20
reordered by Qwen3-Reranker-0.6B, a named article first by exact lookup,
the rankings kept inside the code a question names):

* the first stage: BM25 alone, an embedding model alone, the two fused;
* the embedding model and the reranker, each in several sizes, so their
  contributions are measured apart;
* how many candidates the reranker reads (``pool``);
* the code filter (``codes``): none, the code named (as now), named in more
  of the ways lawyers write it (``named+``), a code voted by the first
  candidates when none is named (``vote``), and the item's own codes
  (``oracle``: an upper bound, not a retriever);
* the exact lookup of a named article (``lookup``): off, on (as now), and
  on also for an article named without its code, the code then taken from
  the vote (``plus``).

The reranker's scores are computed once per (question, record) by the GPU
jobs (scripts/retrieval_bench.py) and looked up here: a configuration that
needs a score nobody computed raises, it never counts as a miss. Nothing here
imports torch.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace

from .dense import RRF_K, HybridIndex, rrf
from .metrics import normalize_text
from .retrieval import as_codes, named_articles, named_code

KS = (3, 6, 10)
# Characters of a text the open-book prompt keeps (retrieval.open_book_prompt).
PROMPT_CHARS = 3000
# The deepest candidate list any configuration reads; rankings are computed
# once at this depth and cut, since a shorter list is a prefix of a longer.
MAX_DEPTH = 100

CODE_MODES = ("off", "named", "named+", "vote", "oracle")
LOOKUP_MODES = ("off", "on", "plus")

# More of the ways an act is written, beyond retrieval.CODE_NAMES (which the
# exams use and which stays as it is: changing it changes what every model
# is shown). Normalised as normalize_text writes them, longest first.
EXTRA_CODE_NAMES: list[tuple[str, str]] = [
    ("regolamento generale sulla protezione dei dati", "gdpr"),
    ("regolamento sull intelligenza artificiale", "ai_act"),
    ("carta costituzionale", "costituzione"),
    ("cod proc civ", "codice_procedura_civile"),
    ("cod proc pen", "codice_procedura_penale"),
    ("cod consumo", "codice_consumo"),
    ("cod cons", "codice_consumo"),
    ("cod civ", "codice_civile"),
    ("cod pen", "codice_penale"),
    ("206 2005", "codice_consumo"),
    ("rgpd", "gdpr"),
    ("cost", "costituzione"),
]


def named_code_plus(text: str) -> str | None:
    """The code a question names, reading also `EXTRA_CODE_NAMES`."""
    code = named_code(text)
    if code:
        return code
    norm = f" {normalize_text(text)} "
    for name, c in EXTRA_CODE_NAMES:
        if f" {name} " in norm:
            return c
    return None


def short(model_id: str | None) -> str:
    """A model's name without its organisation or path: Qwen3-Reranker-0.6B."""
    return (model_id or "").rstrip("/").split("/")[-1]


@dataclass(frozen=True)
class BenchItem:
    """A question and the articles a correct answer needs."""

    id: str
    question: str
    subset: str
    needed: frozenset[tuple[str, str]]

    @property
    def codes(self) -> frozenset[str]:
        return frozenset(c for c, _ in self.needed)


def subset_of(meta: dict) -> str:
    """pratica, or the statute exam's kind: an article named (nominata) or a topic."""
    tipo = meta.get("tipo") or "?"
    if tipo == "pratica":
        return "pratica"
    if tipo in ("contenuto", "termine"):
        return "nominata"
    if tipo == "termine_argomento":
        return "argomento"
    return tipo


def bench_item(item) -> BenchItem | None:
    """The `BenchItem` of an exam item, or None for one with no article to
    find (a question on an article that does not exist)."""
    meta = item.metadata or {}
    if meta.get("tipo") == "inesistente":
        return None
    needed = set()
    for ref in meta.get("articoli") or []:
        code, _, art = str(ref).partition(":")
        if code and art:
            needed.add((code, art))
    if not needed and meta.get("code") and meta.get("articolo"):
        needed.add((meta["code"], str(meta["articolo"])))
    if not needed:
        return None
    return BenchItem(item.id, item.question, subset_of(meta), frozenset(needed))


@dataclass(frozen=True)
class Config:
    """One retriever: first stage, reranker and pool, code filter, lookup."""

    first: str                     # "bm25", "dense:<embedder>", "hybrid:<embedder>"
    reranker: str | None = None    # a short model name, or None
    pool: int = 20                 # candidates the reranker reads
    depth: int = 50                # candidates taken from each ranking before fusion
    codes: str = "named"
    lookup: str = "on"

    @property
    def embedder(self) -> str | None:
        return self.first.partition(":")[2] or None

    @property
    def name(self) -> str:
        out = self.first
        if self.reranker:
            out += f" > {self.reranker}@{self.pool}"
        extra = [f"depth {self.depth}"] if self.depth != 50 else []
        extra += [f"codes {self.codes}"] if self.codes != "named" else []
        extra += [f"lookup {self.lookup}"] if self.lookup != "on" else []
        return out + (f" [{', '.join(extra)}]" if extra else "")


def current_config(embedder: str = "Qwen3-Embedding-0.6B",
                   reranker: str = "Qwen3-Reranker-0.6B") -> Config:
    """The retriever every open-book exam has used (dense.build_hybrid)."""
    return Config(f"hybrid:{embedder}", reranker, pool=20, depth=50)


def grid(embedders: list[str], rerankers: list[str], current: Config,
         wide_embedder: str | None = None, wide_reranker: str | None = None
         ) -> dict[str, list[Config]]:
    """The configurations measured, by section of the report.

    ``wide_embedder`` and ``wide_reranker`` (default: the last given, the
    largest when they are given smallest first) are the ones the pool, the
    code filters and the lookup are also measured with, beside the current.
    """
    wide_e = wide_embedder or (embedders[-1] if embedders else None)
    wide_r = wide_reranker or (rerankers[-1] if rerankers else None)
    firsts = ["bm25"] + [f"hybrid:{e}" for e in embedders]
    pairs = [current.first] + ([f"hybrid:{wide_e}"] if wide_e else [])
    pairs = list(dict.fromkeys(pairs))
    out: dict[str, list[Config]] = {
        "first": [Config("bm25")] + [Config(f"{kind}:{e}") for e in embedders
                                     for kind in ("dense", "hybrid")],
        "rerank": [Config(f, r, pool) for r in rerankers for f in firsts for pool in (20, 50)],
        "pool": [Config(f, r, pool, depth=max(50, pool)) for f in pairs for r in rerankers
                 for pool in (10, 20, 50, MAX_DEPTH)],
        "codes": [Config(f, r, 20, codes=c) for f in pairs
                  for r in dict.fromkeys([None, current.reranker, wide_r])
                  for c in CODE_MODES],
        "lookup": [Config(current.first, r, 20, lookup=m)
                   for r in dict.fromkeys([None, current.reranker, wide_r])
                   for m in LOOKUP_MODES],
    }
    # a model that failed to load is left out of every section
    ok = set(embedders) | {None}
    oks = set(rerankers) | {None}
    for sec, cfgs in out.items():
        out[sec] = list(dict.fromkeys(c for c in cfgs if c.embedder in ok and c.reranker in oks))
    return out


def all_configs(sections: dict[str, list[Config]], current: Config) -> list[Config]:
    """Every configuration once, the current first."""
    return list(dict.fromkeys([current, *(c for cfgs in sections.values() for c in cfgs)]))


def vote_weights(records: list[dict], ranking: list[int], top: int = 10
                 ) -> list[tuple[str, float]]:
    """The codes the first ``top`` candidates of a ranking point to, heaviest
    first: each candidate votes for its code with its reciprocal-rank weight
    (the fusion's own, 1/(60 + rank))."""
    w: Counter = Counter()
    for rank, i in enumerate(ranking[:top]):
        w[records[i].get("code") or ""] += 1.0 / (RRF_K + rank + 1)
    return sorted(w.items(), key=lambda x: (-x[1], x[0]))


def vote_codes(records: list[dict], ranking: list[int], top: int = 10, share: float = 0.25,
               most: int = 2) -> frozenset[str] | None:
    """The codes kept by the vote: at most ``most``, each with at least
    ``share`` of the votes, and the heaviest in any case."""
    ordered = vote_weights(records, ranking, top)
    total = sum(s for _, s in ordered)
    if not total:
        return None
    keep = [c for c, s in ordered[:most] if s / total >= share] or [ordered[0][0]]
    return frozenset(keep)


class BenchIndex(HybridIndex):
    """`HybridIndex` with its rankings memoised and its reranker scores looked up.

    ``memo`` is shared between the indexes of one run: the BM25 ranking of a
    question within a set of codes is the same whatever the embedder, and
    is computed once, at `MAX_DEPTH`, then cut to ``depth``. ``scores`` maps
    (question, record index) to the reranker's score.
    """

    def __init__(self, *args, embedder: str | None = None, memo: dict | None = None,
                 scores: dict | None = None, **kw):
        super().__init__(*args, **kw)
        self.embedder = embedder
        self.memo = memo if memo is not None else {}
        self.scores = scores

    def by_article(self, question: str) -> list[dict]:
        key = ("lookup", question)
        if key not in self.memo:
            self.memo[key] = super().by_article(question)
        return self.memo[key]

    def _bm25(self, question: str, codes) -> list[int]:
        key = ("bm25", question, codes)
        if key not in self.memo:
            self.memo[key] = [self._pos[id(r)]
                              for r in self.base.bm25(question, MAX_DEPTH, code=codes)]
        return self.memo[key][:self.depth]

    def _dense(self, question: str, codes) -> list[int]:
        key = ("dense", self.embedder, question, codes)
        if key not in self.memo:
            depth, self.depth = self.depth, MAX_DEPTH
            try:
                self.memo[key] = self.dense_ranking(question, codes)
            finally:
                self.depth = depth
        return self.memo[key][:self.depth]

    def fused(self, question: str) -> list[int]:
        codes = self.codes_for(question)
        rankings = []
        if self.use_dense:
            rankings.append(self._dense(question, codes))
        if self.use_bm25:
            rankings.append(self._bm25(question, codes))
        return rrf(rankings)

    def rerank_scores(self, question: str, head: list[int]) -> list[float]:
        if self.scores is None:
            return super().rerank_scores(question, head)
        missing = [i for i in head if (question, i) not in self.scores]
        if missing:
            raise KeyError(f"no {self.reranker} score for {len(missing)} candidates of "
                           f"{question[:60]!r}: the rerank jobs did not score them")
        return [self.scores[(question, i)] for i in head]


class _Named:
    """The reranker of a configuration whose scores are looked up."""

    def __init__(self, name: str):
        self.model_id = name


def make_index(cfg: Config, base, doc_vectors: dict, query_vectors: dict, *,
               items: list[BenchItem], memo: dict, scores: dict | None = None) -> BenchIndex:
    """The index of one configuration.

    ``doc_vectors`` and ``query_vectors`` are keyed by embedder (short name);
    a question's vector is ``query_vectors[emb][question]``. ``scores`` are
    those of ``cfg.reranker``, keyed (question, record index).
    """
    emb = cfg.embedder
    first = cfg.first.partition(":")[0]
    codes_fn = code_filter(cfg, base, doc_vectors, query_vectors, items, memo)
    return BenchIndex(
        base, doc_vectors.get(emb) if emb else None,
        query_vectors[emb].__getitem__ if emb else (lambda q: None),
        _Named(cfg.reranker) if cfg.reranker else None,
        depth=cfg.depth, rerank_depth=cfg.pool,
        use_bm25=first in ("bm25", "hybrid"), use_dense=first in ("dense", "hybrid"),
        lookup=cfg.lookup != "off", codes_fn=codes_fn,
        embedder=emb, memo=memo, scores=scores)


def code_filter(cfg: Config, base, doc_vectors, query_vectors, items, memo):
    """The ``codes_fn`` of a configuration's code mode."""
    if cfg.codes == "named":
        return None
    if cfg.codes == "off":
        return lambda q: None
    if cfg.codes == "named+":
        return named_code_plus
    if cfg.codes == "oracle":
        by_q: dict[str, set[str]] = {}
        for it in items:
            by_q.setdefault(it.question, set()).update(it.codes)
        return lambda q: frozenset(by_q.get(q, ()))
    if cfg.codes == "vote":
        unfiltered = make_index(replace(cfg, reranker=None, codes="off", lookup="on"), base,
                                doc_vectors, query_vectors, items=items, memo=memo)
        return lambda q: named_code_plus(q) or vote_codes(base.records, unfiltered.fused(q))
    raise ValueError(f"unknown code mode {cfg.codes!r}")


def selection(index: BenchIndex, cfg: Config, question: str, k: int) -> list[dict]:
    """The k records a configuration gives the model for a question.

    The same as `HybridIndex.search` for ``lookup`` on: the named article
    first, then the ranking without repeats. ``plus`` also looks up an
    article named without its code, in the code `named_code_plus` reads or,
    failing that, the first the vote gives.
    """
    return merged(index, cfg, question)[:k]


def merged(index: BenchIndex, cfg: Config, question: str) -> list[dict]:
    """The records in the order a configuration gives them, up to `MAX_DEPTH`."""
    if cfg.lookup == "off":
        first: list[dict] = []
    elif cfg.lookup == "on":
        first = index.by_article(question)
    else:
        first = lookup_plus(index, question)
    out, seen = [], set()
    for r in first:
        if id(r) not in seen:
            out.append(r)
            seen.add(id(r))
    for i in index.ranked(question):
        r = index.records[i]
        if id(r) not in seen:
            out.append(r)
            seen.add(id(r))
        if len(out) >= max(KS):
            break
    return out


def lookup_plus(index: BenchIndex, question: str) -> list[dict]:
    """The articles a question names, also when it names them without their
    code: the code is then the one `named_code_plus` reads or, failing that,
    among the codes that have an article of that number, the one of the
    first such record in the question's fused ranking without a code filter
    (BM25 and the embedder already read the question's words)."""
    nums = named_articles(question)
    if not nums:
        return []
    code = named_code_plus(question)
    if not code:
        have = {r.get("code") for r in index.records
                if set(index.articles_of(r)) & set(nums)}
        if not have:
            return []
        codes_fn, index.codes_fn = index.codes_fn, (lambda q: None)
        try:
            ranking = index.fused(question)
        finally:
            index.codes_fn = codes_fn
        code = next((index.records[i].get("code") for i in ranking
                     if index.records[i].get("code") in have), None)
    return index.base.lookup(code, nums) if code else []


def given(index, records: Iterable[dict]) -> frozenset[tuple[str, str]]:
    """The (code, article) pairs whose texts the records hold, continuation
    chunks under the article they continue (as legal_eval.py records them)."""
    return frozenset((r.get("code"), a) for r in records for a in index.articles_of(r))


@dataclass
class Outcome:
    """One configuration on one item: hits at each k, prompt characters, and
    the positions of the records given, best first."""

    full: dict[int, bool]
    any: dict[int, bool]
    frac: dict[int, float]
    chars: dict[int, int]
    ids: list[int]


def outcome(index: BenchIndex, cfg: Config, item: BenchItem) -> Outcome:
    """What the first k texts of a configuration hold of what the item needs."""
    recs = merged(index, cfg, item.question)
    full, anyhit, frac, chars = {}, {}, {}, {}
    for k in KS:
        g = given(index, recs[:k])
        hit = item.needed & g
        full[k] = hit == item.needed
        anyhit[k] = bool(hit)
        frac[k] = len(hit) / len(item.needed)
        chars[k] = sum(min(len(r.get("text", "")), PROMPT_CHARS) for r in recs[:k])
    return Outcome(full, anyhit, frac, chars, [index._pos[id(r)] for r in recs])


def heads(index: BenchIndex, question: str) -> list[int]:
    """The candidates a configuration's reranker reads for a question."""
    return index.fused(question)[:index.rerank_depth]


__all__ = ["KS", "MAX_DEPTH", "BenchIndex", "BenchItem", "Config", "Outcome", "all_configs",
           "as_codes", "bench_item", "current_config", "given", "grid", "heads", "lookup_plus",
           "make_index", "merged", "named_code_plus", "outcome", "selection", "short",
           "vote_codes", "vote_weights"]
