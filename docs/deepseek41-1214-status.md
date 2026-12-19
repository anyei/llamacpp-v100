# #165 status log - DeepSeek-V4.1-Flash-1214 in the fork

Living document. Newest entry on top of "Log". Design: `deepseek41-1214-impl.md`; gate tables: the log section of
`deepseek41-1214-plan.md`. Branch `165`, worktree `~/server/git-projects/llama.cpp-work/165`. Nothing is pushed,
no image is rolled, the launcher and `:latest` are untouched.

User's standing instruction (2026-12-18/19): work through all the steps without stopping, take the decisions that would
need the user, list them here for later review. One commit per step. Bar: max speed on this hardware, no quality loss.

## Where it stands

| Step | State | Commit | Result |
|---|---|---|---|
| P0-P5, P9, P10 port | done | ea9499792..516f1c3a3 | text core = stock within rounding; 7.5 t/s |
| L0 repack check | done | (in 219006e8f) | repack gains nothing |
| L5 Engram O_DIRECT | done | 219006e8f | first request 3.5 -> 10.1 t/s, exact |
| L1 NUMA row split | done | ca6256d84 | 9.9-10.2 -> 15.1-15.4 t/s, exact |
| L3 doorbell NUMA executor | done | 272247c1b | +25 % for the doorbell shape, exact; not the default |
| L2 GPU expert cache | measured | (plan log) | +~5 % at best, changes rounding: off by default |
| L4a Volta small-K GEMV | done | a7e335192 | -1.2 ms/token GPU, exact |
| P6 chat / tool calls | done | 9c1f39885 | renders = stock byte for byte, live tool calls OK |
| L6 prefill | measured, config only | | 17k prompt 60 -> 149 t/s (`-ub 8192` + cutoff 3200); 50-token prompt 10.6 -> 1.4 s |
| P7/L7 DSpark | done | e0d14e91b | 16.70-16.82 t/s (+11 %) with `--spec-draft-n-max 3 --spec-draft-conf-min 0.7`; no quality change (KL at the rounding floor) |
| Saved-state fix (found by the P7 gate) | done | f260e64a9 | exact continuation after a state load |
| P8 vision | done | e4657bbf0 | same image answers as stock |
| L8 two V100s | works; final run queued | | 18.28 t/s with DSpark + 4 expert layers on the cards (stock 15.7-15.9) |

Best setup on 10.5.6.2 (1 V100): `LLAMA_NUMA_SPLIT=1,0.82 LLAMA_MMAP_RANDOM=1`, `-ngl 99 -cmoe -nr -fa on -t 36
-C 0xFFFFFF000FFF --cpu-strict 1 --jinja`, container cpuset 0-95, `--ulimit memlock=-1`.

## Decisions taken for the user (change any of them later)

1. Node 0 keeps 7 DIMMs (the user's own decision).
2. Engram rows read with O_DIRECT, default on (`LLAMA_ENGRAM_DIRECT=0` = old path).
3. Expert split 82/18 (node 1 / node 0), 36 pinned threads; opt-in through `LLAMA_NUMA_SPLIT`.
4. Pages placed by first touch (docker blocks `mbind` without SYS_NICE); load takes ~4 min.
5. GPU expert cache and doorbell off by default (small gain, changes rounding).
6. Earlier reasoning is dropped in multi-turn chats (the template's default; `--preserve-reasoning` = stock's).
7. Volta small-K kernel change default on (exact; `GGML_CUDA_SMALLK2=0` = off).

## For the user to do or decide

- **CPU governor**: it does cost speed (cores average 2.6 of 3.35 GHz while decoding). Try
  `sudo cpupower frequency-set -g performance` (reversible: `-g schedutil`), then re-measure decode.
- Keep `kernel.numa_balancing=0` (/etc/sysctl.d/99-numa-balancing.conf, set 2026-12-09): turning it on would let the
  kernel move the placed expert pages.

## Log

- 2026-12-19 morning (5), box clock 06:03. Queue: q9 (OMP_WAIT_POLICY=active: do spinning threads keep the clocks up?)
  -> q10 (final shapes, 1 and 2 cards) -> q11 (96 prompt threads without the shared-queue code).
  - P7 quality settled: KL of 2- and 4-token steps vs 1-token steps 0.0019 / 0.0036 (rounding floor 0.0035), PPL ratio
    0.998-1.003. P8 vision committed after a 4-question comparison with stock.
  - L6: `GGML_OP_OFFLOAD_MIN_BATCH=3200` (experts on the CPU below 3200 tokens): 50 tokens 10.6 -> 1.4 s, 400 tokens
    19.5 -> 5.4 s. 17k prompt 149.4 t/s. `-tb 96 -Cb 0xFFFFFFFFFFFFFFFFFFFFFFFF`: 800 tokens 9.2 -> 7.5 s.
  - `--poll 100`: no effect (OpenMP build ignores it; the clocks did not change), so it says nothing about the governor.
  - Shared CPU row queues in prefill: no gain at equal threads (92.0 vs 94.8 t/s); kept uncommitted until q11.
  - All other architectures behave as on master (test-llama-archs, 141 archs).

- 2026-12-19 night (4), box clock 04:36. Queue: q4 (two cards) -> q5b (prompt size) -> q6 (KL of 1/2/4-token steps)
  -> p8b (vision, ours; stock's answers in p8-stock.json) -> q7 (--poll 100, best DSpark settings, two cards).
  - DSpark, 10 prompts (off = 15.12 / 14.94): n-max 1 conf 0.5 = 16.22; n-max 1 conf 0.7 = 15.79; **n-max 3 conf 0.7 =
    16.70 t/s (+11 %)**. 5 of 10 n-max 1 texts differ from draft-off; only 2 of the 5 are near ties (logprob gap 0.03,
    0.06; others 0.39-0.68, and at 2 of those the plain run disagrees with its own recomputation). NOT settled: q6
    measures it properly.
  - Expert layers on the GPU: 1 card, 2 layers (`-ncmoe 38`, 25.0 GB): 15.51 t/s (+3 %). 2 cards, 6 layers: ~16.1, but
    out of memory on a longer prompt (the upload buffer needs +4.6 GB at `-ub 2048`): keep 2 layers per card.
    On 2 cards the fused HC pre kernel turns itself off (layer 21 boundary): small loss, to fix.
  - CPU clocks while decoding: cores average ~2.6 GHz, some at 1.5, max 3.35 (governor schedutil). Each layer waits for
    its slowest thread. `--poll 100` is being tested; the real fix needs the user's sudo (below).
  - One of my test scripts used port 8399 (the user's llama-launcher): two POST /tokenize requests got HTTP 400, nothing
    was loaded or changed. Moved to 8411.

- 2026-12-19 night (3), box clock 03:45. Queue on 10.5.6.2 `~/bench165`, each waits for the one before: q3 (DSpark
  confidence thresholds + tie check, q3.log) -> q5 (prompt time by size, experts on GPU vs CPU, q5.log) -> p8 (vision vs
  stock, p8.log) -> q4 (expert layers on 1 and 2 cards, q4.log).
  - L6 TRUE bottleneck (Nsight, 40 s inside a prefill): uploads active 75 % at 6.6 GB/s = the PCIe x8 link limit,
    kernels 17 %. (nvidia-smi's "100 %" counted copies; the note in entry (1) that prefill is compute-bound is WRONG.)
    Cost model that fits: every batch uploads the experts of the layers it runs, ~23 s when the prompt prune skips the
    later layers, ~41 s for the last batch. So bigger batches win, and small last batches / short prompts pay the full
    41 s. Page-locking and the stream ring give nothing (the ring may not engage; not checked).
  - Server flag to adopt: `-b 8192 -ub 8192`.

- 2026-12-19 night (2): P7 coded (design + independent review in impl doc 9c): rollback planes in the dsv4 cache (V4.1
  only), restore/snapshot + feature capture in deepseek41.cpp, the V4.1 drafter graph in dflash.cpp. Offline gate
  `llama.cpp-work/165-tools/rs-rollback` (source in research/165/p7): 153 random rounds, state bytes and logits
  identical, np 1 and np 2; two deliberate bugs (snapshot one token off, persist before snapshot) are both caught.
  V4 and qwen4exp synthetic logits hashes = master.
  - BUG FOUND AND FIXED (f260e64a9): saved state dropped the Engram token history, so the 2-3 tokens after every state
    load (server prompt cache, checkpoints) were slightly wrong on V4.1.
  - Correction: stock's DSpark gain on this box was +10-12 % like for like, not +17 % (that run also had an expert
    layer on the GPU).
- 2026-12-19 night (1): L6 prefill, 17k prompt: streaming uploads 59.5/60.3 t/s (no gain), streaming + page-locked
  54.6/54.7 (slower; change dropped). With streaming the GPU is 93-100 % busy: prefill is GPU compute-bound, not
  copy-bound (an earlier note here said the opposite). Next: profile a prefill batch, try `-ub 4096`.
  On 10.5.6.2 `~/bench165/q1.sh` runs, in order: l6-nsys (profile), ub4096 (l6-ub4096.log), p7.sh n-max 1, 2, off
  (q1.log, texts/).

- 2026-12-19: L6 started. Same 17k prompt, `-ub 2048`: stock 66.1/66.9 t/s, ours 59.8-60.8. (The older 98-102 stock
  figure was another prompt.) Cores are idle in prefill (load ~1): at >= 32 tokens the scheduler computes the experts on
  the GPU and one thread copies the weights over PCIe, so prefill is upload-bound. Letting every CPU thread take every
  row in prefill changed nothing (60.5/60.6) and was reverted. Now testing `GGML_SCHED_PREFILL_STREAM=1` with and
  without `GGML_CUDA_REGISTER_HOST=1` (extended to the `CPU_NUMA` buffer, uncommitted in src/llama-model.cpp).
