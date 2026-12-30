#!/bin/bash
# 30 December 2026: which retriever brings the model the texts it needs, at
# what cost, and how far the judge can be trusted before it decides.
#
#   cd $WORK/forge && git pull -q && bash forge/scripts/leonardo/plans/2026-12-30-retrievers.sh
#
# Run from the clone of eullm/forge ($WORK/forge), not from $WORK/eullm: the
# jobs find their code from the path of this file. The models must be in the
# HF cache first (a login node: prefetch_models.py, the list in MODELS_NEW).
#
# 1. Retrievers (scripts/retrieval_bench.py; experiments log, section 48).
#    On 28-12 the texts given decided more than the model: with the three
#    texts retrieved, 43% of the practical questions had every article they
#    need in hand, and given those articles every model answered about
#    twenty more of 145. So, without asking any model a question: BM25, five
#    embedding models (Granite R2 97M and 311M, Qwen3-Embedding 0.6B, 4B,
#    8B) alone and fused with BM25, four rerankers (bge-reranker-v2-m3,
#    Qwen3-Reranker 0.6B, 4B, 8B), pools of 10 to 100 candidates, the code
#    filter (none, named, named in more ways, voted, the item's own), the
#    exact lookup of a named article (off, on, also without its code); per
#    model the GPU memory, the time a question on the A100 and on the CPU,
#    the compute. Jobs: one GPU per embedding model; on the CPU the
#    candidates every reranker reads; one GPU per shard of a reranker's
#    scores (bge 1, 0.6B 2, 4B 4, 8B 8 shards), each run a second time
#    behind itself to finish what a time limit cut; on the CPU the report,
#    $E/retrievers/report.md, which first checks that its replay of the
#    exams' retriever gives the articles the k3 and k6 exams recorded.
# 2. The judge (scripts/judge_consistency.py). Of the four practical
#    questions the candidate "won" at k3 over need6, three were the judge's:
#    two identical answers graded differently among them. Every answers file
#    of the 28-12 series graded again twice: one prompt at a time (no batch,
#    no padding) and in a shuffled order (other neighbours in the batch).
#    The report ($RXO/judge-consistency.md): identical prompts graded
#    differently, grades that move between gradings, and every comparison
#    with the candidate under each grading, the majority and the answers
#    all gradings agree on. A file not graded yet (devbig k6, queued on
#    29-12) is graded again after its own judge.
# Idempotent: run again, it queues only what is missing.
L=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
REPO=$(cd "$L/../../.." && pwd)
cd "$REPO" || exit 1
export EULLM_REPO=$REPO
# shellcheck disable=SC1091
source "$L/env.sh" || exit 1
mkdir -p logs
grep -q "def cmd_heads" forge/scripts/retrieval_bench.py || { echo "!! retrieval_bench.py missing: pull first"; exit 1; }
grep -q -- "--shuffle-seed" forge/scripts/judge_answers.py || { echo "!! judge_answers.py without --shuffle-seed: pull first"; exit 1; }
E=$WORK/eval
RXO=$E/retrieval-x
OUT=$E/retrievers
CACHE=$E/retrieval-cache
NORMS="$WORK/norms/legislazione_*.chunks.jsonl"
PRACTICAL=$E/practical-dev.jsonl
DEVBIG=$E/norm-exam-devbig.jsonl
BASE=r2l-k850-g1-opd200
NAMES="r2l-k850-g1-opd200 r2l-steps-8b-quote cpt-m14-k10-opd200 cpt-m14-k10-opd200s1"
EMBEDDERS="ibm-granite/granite-embedding-97m-multilingual-r2 ibm-granite/granite-embedding-311m-multilingual-r2 Qwen/Qwen3-Embedding-0.6B Qwen/Qwen3-Embedding-4B Qwen/Qwen3-Embedding-8B"
RERANKERS="BAAI/bge-reranker-v2-m3 Qwen/Qwen3-Reranker-0.6B Qwen/Qwen3-Reranker-4B Qwen/Qwen3-Reranker-8B"
shards() { case $1 in *bge*) echo 1 ;; *0.6B) echo 2 ;; *4B) echo 4 ;; *) echo 8 ;; esac; }
GGUF8=$WORK/eullm_runs/grpo/$BASE/gguf/$BASE-q4_k_m.gguf
GGUF14=$WORK/eullm_runs/grpo/cpt-m14-k10-opd200/gguf/cpt-m14-k10-opd200-q4_k_m.gguf

queued() { squeue --me -h -o %j 2>/dev/null | grep -qx -- "$1"; }
qid() { squeue --me -h -n "$1" -o %i 2>/dev/null | head -1; }
lines() { local n; n=$(grep -c . "$1" 2>/dev/null); echo "${n:-0}"; }
sinfo -p lrd_all_serial -h -o %t 2>/dev/null | grep -qE "^(idle|mix|alloc)-?$" || export SERIAL_LIMIT=0
cpu_part() { local n lim; n=$(squeue --me -h -p lrd_all_serial -o %i 2>/dev/null | wc -l)
    lim=${SERIAL_LIMIT:-$(sacctmgr -n -P show qos lrd_all_serial format=MaxSubmitPU 2>/dev/null | head -1)}
    case "$lim" in ""|*[!0-9]*) lim=10 ;; esac
    if [ "$n" -lt "$lim" ]; then echo "-p lrd_all_serial -c 4 --mem=30G"
    else echo "-p boost_usr_prod --gres=gpu:1 -c 8 --mem=120G"; fi; }

# ------------------------------------------------------------ checks
# shellcheck disable=SC2086
ls $NORMS >/dev/null 2>&1 || { echo "!! no legislation in $WORK/norms"; exit 1; }
for f in "$PRACTICAL" "$DEVBIG"; do [ -s "$f" ] || { echo "!! no exam at $f"; exit 1; }; done
# shellcheck disable=SC2086
HF_HUB_OFFLINE=1 python - $EMBEDDERS $RERANKERS Qwen/Qwen3-30B-A3B-Instruct-2507 <<EOF || exit 1
import sys
from huggingface_hub import try_to_load_from_cache
missing = [m for m in sys.argv[1:] if not isinstance(try_to_load_from_cache(m, "config.json"), str)]
if missing:
    print("!! not in the HF cache (prefetch_models.py on a login node):", " ".join(missing))
    sys.exit(1)
print(f"models: all {len(sys.argv) - 1} in the HF cache")
EOF
mkdir -p "$OUT" "$RXO/regrade-bs1" "$RXO/regrade-shuf1"

# ------------------------------------------------------------ 1. retrievers
emb_ids=""
for m in $EMBEDDERS; do
    s=${m##*/}; jn=eullm-rb-emb-$s
    if grep -qs '"params"' "$OUT/timing-emb-$s.json"; then echo "$jn: measured already"; continue; fi
    if queued "$jn"; then emb_ids="$emb_ids:$(qid "$jn")"; echo "$jn: queued already"; continue; fi
    j=$(RB_ARGS="embed --out $OUT --items $PRACTICAL $DEVBIG --norms $NORMS --cache-dir $CACHE --embedder $m" \
        sbatch --parsable -J "$jn" "$L/sbatch_retrieval_bench.slurm") || exit 1
    emb_ids="$emb_ids:$j"; echo "$jn: job $j"
done
heads_id=""
if [ -s "$OUT/manifest.json" ] && [ -s "$OUT/heads.jsonl" ]; then
    echo "eullm-rb-heads: done already"
elif queued eullm-rb-heads; then
    heads_id=$(qid eullm-rb-heads); echo "eullm-rb-heads: queued already"
else
    # shellcheck disable=SC2046
    heads_id=$(sbatch --parsable $(cpu_part) -t 01:00:00 ${emb_ids:+-d afterany$emb_ids} \
        -J eullm-rb-heads -o "$OUT/heads-%j.out" \
        --wrap "source $L/env.sh && python $REPO/forge/scripts/retrieval_bench.py heads --out $OUT --norms $NORMS --embedders $EMBEDDERS --rerankers $RERANKERS") || exit 1
    echo "eullm-rb-heads: job $heads_id"
fi
rr_ids=""
for m in $RERANKERS; do
    s=${m##*/}; n=$(shards "$m")
    for i in $(seq 0 $((n - 1))); do
        jn=eullm-rb-rr-$s-${i}of$n; jn2=eullm-rb-rr2-$s-${i}of$n
        if [ -s "$OUT/timing-rr-$s-${i}of$n.json" ] && { [ "$i" -gt 0 ] || [ -s "$OUT/cpu-$s.json" ]; }; then
            echo "$jn: scored already"; continue
        fi
        if queued "$jn2"; then rr_ids="$rr_ids:$(qid "$jn2")"; echo "$jn: queued already"; continue; fi
        args="rerank --out $OUT --reranker $m --shard $i --shards $n"
        if queued "$jn"; then
            j=$(qid "$jn")
        else
            j=$(RB_ARGS="$args" sbatch --parsable -J "$jn" ${heads_id:+-d afterany:$heads_id} \
                "$L/sbatch_retrieval_bench.slurm") || exit 1
        fi
        j2=$(RB_ARGS="$args" sbatch --parsable -J "$jn2" -d "afterany:$j" \
            "$L/sbatch_retrieval_bench.slurm") || exit 1
        rr_ids="$rr_ids:$j2"; echo "$jn: job $j, then $j2"
    done
done
checks=""
for k in 3 6; do
    f=$RXO/answers-$BASE-q4-p-k$k.jsonl; [ -s "$f" ] && checks="$checks $f:$k"
    f=$RXO/answers-$BASE-q4-d-k$k.jsonl; [ -s "$f" ] && checks="$checks $f:$k"
done
llms=""
[ -s "$GGUF8" ] && llms="$llms 8b=$GGUF8"
[ -s "$GGUF14" ] && llms="$llms 14b=$GGUF14"
if queued eullm-rb-report; then
    echo "eullm-rb-report: queued already"
elif [ -s "$OUT/report.md" ] && [ -z "$rr_ids" ]; then
    echo "eullm-rb-report: written already ($OUT/report.md)"
else
    # shellcheck disable=SC2046
    echo "eullm-rb-report: job $(sbatch --parsable $(cpu_part) -t 01:00:00 ${rr_ids:+-d afterany$rr_ids} \
        -J eullm-rb-report -o "$OUT/report-%j.out" \
        --wrap "source $L/env.sh && python $REPO/forge/scripts/retrieval_bench.py report --out $OUT ${checks:+--check$checks} ${llms:+--llm$llms}")"
fi

# ------------------------------------------------------------ 2. the judge
jc_ids=""
for n in $NAMES; do
    for c in p-k3 p-k6 p-exp3 p-need6 d-k3 d-exp3 d-k6; do
        label=$n-q4-$c; a=$RXO/answers-$label.jsonl; g=${a%.jsonl}.graded.jsonl
        items=$PRACTICAL; case $c in d-*) items=$DEVBIG ;; esac
        dep=""
        if [ -s "$a" ] && [ "$(lines "$a")" -ge "$(lines "$items")" ] && [ "$(lines "$g")" -ge "$(lines "$a")" ]; then
            :
        elif queued "eullm-judge-rx-$c-$n"; then
            dep=afterany:$(qid "eullm-judge-rx-$c-$n")
        else
            echo "!! $label: not graded and its judge not queued: left out"; continue
        fi
        for v in bs1 shuf1; do
            jn=eullm-jc-$v-$label; o=$RXO/regrade-$v/answers-$label.graded.jsonl
            if [ -s "$a" ] && [ "$(lines "$o")" -ge "$(lines "$a")" ]; then continue; fi
            if queued "$jn"; then jc_ids="$jc_ids:$(qid "$jn")"; continue; fi
            case $v in
                bs1) va="--batch-size 1"; t=02:00:00 ;;
                *) va="--shuffle-seed 1"; t=01:00:00 ;;
            esac
            j=$(JUDGE_DIR=$RXO JUDGE_QUIET=1 JUDGE_GLOB=answers-$label.jsonl \
                JUDGE_ARGS="--rubric v3 $va --graded-dir $RXO/regrade-$v" \
                sbatch --parsable -t "$t" -J "$jn" ${dep:+-d $dep} "$L/sbatch_judge.slurm") || exit 1
            jc_ids="$jc_ids:$j"
        done
    done
done
echo "judge: $(tr ":" "\n" <<< "${jc_ids#:}" | grep -c .) gradings queued"
if queued eullm-jc-report; then
    echo "eullm-jc-report: queued already"
elif [ -s "$RXO/judge-consistency.md" ] && [ -z "$jc_ids" ]; then
    echo "eullm-jc-report: written already ($RXO/judge-consistency.md)"
else
    # shellcheck disable=SC2046
    echo "eullm-jc-report: job $(sbatch --parsable $(cpu_part) -t 00:30:00 ${jc_ids:+-d afterany$jc_ids} \
        -J eullm-jc-report -o "$RXO/judge-consistency-%j.out" \
        --wrap "source $L/env.sh && python $REPO/forge/scripts/judge_consistency.py --run batch8=$RXO --run batch1=$RXO/regrade-bs1 --run shuffled=$RXO/regrade-shuf1 --glob \"answers-*-q4-[pd]-*.graded.jsonl\" --baseline $BASE --out $RXO/judge-consistency.md")"
fi

sleep 5
squeue --me -h -o "%j %T" | grep -E "eullm-(rb|jc)-" | sed -E "s/-(r2l|cpt|Qwen|granite|bge).* / /" | sort | uniq -c
