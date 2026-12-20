# #165 status - DeepSeek-V4.1-Flash-1214 in the fork

State: 2026-12-20. Branch `165` (worktree `~/server/git-projects/llama.cpp-work/165`), one commit per step.
Pushed as a branch, not merged; no image is built or rolled, the launcher and `:latest` are untouched. Design:
`deepseek41-1214-impl.md`; every gate table: the log section of `deepseek41-1214-plan.md`.

User's standing instruction (2026-12-18/19): work through all the steps, take the decisions, list them here.

## Results (UD-Q4_K_XL, 10.5.6.2, 10 mixed prompts x 300 greedy tokens)

| | decode t/s | note |
|---|---|---|
| this port on day one | 7.5 | |
| stock best, 1 V100 | 13.1 | DSpark n1 + 1 expert layer on the GPU, experts preloaded on node 1 |
| **fork, 1 V100, no drafter** | **15.0-15.4** | bit-exact to the fork's plain path |
| **fork, 1 V100, DSpark** | **17.27** | 15.4-21.3 by prompt |
| stock best, 2 V100s | 15.7-15.9 | |
| **fork, 2 V100s, DSpark** | **18.15-18.28** | 16.0-21.9 by prompt |
| **fork, 3 V100s, DSpark** | **19.15** | 3+3+2 expert layers on the cards, `-ub 2048`; 16.68 without the drafter |
| Lapilli, same file, 1 / 2 V100s | ~29 / ~34 | 2026-12-20, TASKS #166: NOT beaten; 17k prompt 179 / 196 t/s |
| Lapilli, 1 V100 (2-bit file) | 23-30 short chats | NOT beaten on short chats; 10.6-22 after long prompts |

| prompt | before | now | stock |
|---|---|---|---|
| 50 tokens | 10.6 s | 1.4 s | not measured |
| 400 tokens | 19.5 s | 4.4-5.4 s | not measured |
| 800 tokens | 25.5 s | 7.6 s | not measured |
| 17k tokens | 60 t/s | 152 t/s (no drafter, ub 8192), 98.5 (drafter, ub 4096) | 66.9 t/s (ub 2048) |
| 51k tokens | | 120.6 t/s, 13.0 t/s decode | 117.7 t/s, 10.7 t/s decode (ub 8192) |

Quality: text KL vs stock 0.0034 (stock's own rounding floor 0.0032-0.0035); 51k-token needle test answered word for word
like stock; chat prompts byte-identical to stock; vision answers equal in content; DSpark steps KL 0.0019-0.0036.

## How to run (not deployed: dev binaries in 10.5.6.2 `~/bench165/devbins165cuda-final2`)

Environment: `LLAMA_MMAP_RANDOM=1 LLAMA_NUMA_SPLIT=1,0.82 GGML_OP_OFFLOAD_MIN_BATCH=4800`; container cpuset 0-95,
`--ulimit memlock=-1`, `--init`. Load ~3.5 min.

    common:  -m DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf -np 1 -fa on -c 72000 -ngl 99 -nr --jinja
             -t 36 -C 0xFFFFFF000FFF --cpu-strict 1 -tb 96 -Cb 0xFFFFFFFFFFFFFFFFFFFFFFFF --cpu-strict-batch 1
    drafter: -md dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf -ngld 99 --spec-type draft-dspark
             --spec-draft-n-max 3 --spec-draft-conf-min 0.7
    vision:  --mmproj mmproj-F16.gguf

| shape | flags | VRAM |
|---|---|---|
| A: 1 card, fastest answers | common + drafter + `-cmoe -b 4096 -ub 4096` | 25.1 GB |
| B: 1 card, long prompts | common + `-cmoe -b 8192 -ub 8192` | |
| C: 2 cards | common + drafter + `--spec-draft-device CUDA1 -sm layer -ts 1,1 -b 4096 -ub 4096 -ot "blk\.([0-9]\|1[0-7]\|2[0-9]\|3[0-8])\.ffn_(gate\|up\|down)_exps=CPU"` | 23.1 + 26.9 GB |

Do not use the drafter with `-ub 8192` on one card (31.9 of 32 GB). Vision + drafter together is not tested.

## Decisions taken for the user (change any of them)

1. Engram rows read with O_DIRECT, default on (`LLAMA_ENGRAM_DIRECT=0`).
2. Expert rows 82/18 over the CPUs, 36 pinned decode threads; opt-in (`LLAMA_NUMA_SPLIT`). First-touch placement.
3. GPU expert cache and doorbell off: +5 % at best, changes rounding.
4. Earlier reasoning is dropped in multi-turn chats (template default; `--preserve-reasoning` = stock).
5. Volta small-K kernel default on, exact (`GGML_CUDA_SMALLK2=0`).
6. Prompts under 4800 tokens compute their experts on the CPU (env above; this box only, not a code default).
7. DSpark: up to 3 drafts, confidence 0.7.
8. Rejected after measuring, code removed: page-locking the experts, shared CPU queues in prefill. No effect: the
   prefill stream ring, `--poll 100`, `OMP_WAIT_POLICY=active`.

## For the user

- Merge / image build / roll: your call, nothing done.
- CPU governor is `schedutil`; cores average ~2.6 of 3.35 GHz while decoding. Untested whether it costs speed (needs
  sudo): `sudo cpupower frequency-set -g performance`, back with `-g schedutil`.
- Keep `kernel.numa_balancing=0` (/etc/sysctl.d/99-numa-balancing.conf): turning it on could move the placed pages.
- Fixing DIMM slot P1-DIMMG1 is still the largest single gain left: node 0 reads 39 GB/s instead of ~124.

## Known gaps

- Lapilli's speed is not reached, also on the same file. Per token: ~25 ms GPU + ~40 ms CPU memory reads, strictly in turns.
- `-np > 1` with DSpark: covered by synthetic tests only. `LLAMA_SPEC_TREE` must stay off for this model (not guarded).
- The V4 (not 4.1) DSpark drafter applies the SwiGLU clamp in the wrong order (reviewer's finding, not checked or
  changed): could cost it acceptance.
- glm5-next and kimi-linear synthetic models fail to reload, as on master.
- KV state files of deepseek41 saved before f260e64a9 cannot be read.

## 2026-12-20: code review of the merged #165 code (branch `169-ds-review`, local)

User: "code review the changes we did for DeepSeek support", then "go ahead with the review fixes". Range f5ac4044a^1..f5ac4044a,
9 findings, each checked against the code. 8 fixed, 1 was not a bug (V4.1 images: stock decodes them causally on purpose).

| # | Finding | Fix | Checked (CPU, coordinator; the X99 is down) |
|---|---|---|---|
| 1 | After the prompt prune, a layer that reuses the top-k of a layer before it also reused that layer's gather mask, built from the full raw mask | the gather caches are dropped whenever the pruned input takes over | test model with layer 5 reusing layer 4's top-k: before, `comp_kq_mask_sel-5` built once in two graphs (reused); after, twice. Logits identical on 4 shapes (the cells were written in these shapes) |
| 2 | A very long, thin image (100000x1) rounds a side to 0 and aborts the server | the short side is kept at 1 pixel, the pad fills the rest | before: GGML_ASSERT; after: 4 extreme shapes give 1024 tokens |
| 3 | Image spans attend causally | none: stock does the same ("decoded causally"), only V4 images are bidirectional. TODO comment corrected | stock source 6ffc54b77 |
| 4 | `CPU_NUMA` expert buffers were not page-locked (name check) | counted and registered like `CPU` | by reading (needs a GPU); default rule unchanged on the X99 (the Engram table already exceeds half the RAM) |
| 5 | `--mlock` faulted the `CPU_NUMA` pages in on the loading thread before placement | those buffers are locked after `llama_numa_split_place` | by reading (needs two nodes) |
| 6 | A qwen4exp layer-input target died on a bare assert | clear message: this model cannot feed a layer-input drafter (it never could: rows are hc-wide) | by reading |
| 7 | The Engram table was advised random even with `LLAMA_MMAP_RANDOM` off when the O_DIRECT reader failed to open | readers open first; a table the reader does not serve is advised only if the user asked | reader-served tables unchanged (advice, hashes); the failure path could not be forced on this kernel |
| 8 | The NUMA split table (1024) never reused slots: ~8 loads in one process aborted | dead slots are reused (fields first, then the data pointer, release order) | before: assert after 5 loads x 200; after: 50 loads OK |
| 9 | Windows: `aligned_alloc` | `_aligned_malloc` / `_aligned_free` | not built (no Windows toolchain here) |

`test-llama-archs`, every arch on CPU: same as branch 165 (114 OK of 141; the rest are the same skips and the two known load errors).
Tools: `llama.cpp-work/169-tools` (prune-hash, clip-thin, numa-slots, the shared-top-k test model). Not tested on a GPU yet.

### GPU check on the real model (2026-12-20 evening, X99, one V100 = GPU 1, shape A with DSpark; no GPU errors)

Baseline = master's exact code (built from 165 af9ad7047, `build165m`); new = `169-ds-review`.

| Check | master | 169 |
|---|---|---|
| first-token top-5 probabilities, prompts of 4,100 / 4,120 / 8,200 / 600 tokens (`-ub 4096`: last pieces of 4, 24, 8 tokens) | reference | identical on all four |
| same, `LLAMA_DSV41_PRUNE=0` | 0.9643 vs 0.9753 for the top token at 4,100 | (pruning's known batch-size effect, not new) |
| chat, 6 prompts, temp 0, decode t/s | 16.14 | 16.65 / 16.93 |
| chat texts | differ between two runs of the same build (0 of 6 equal): DSpark + threaded CPU experts are not run-to-run exact, so text identity is not a gate on this shape | |
| images 640x480 / 150000x2 / 1x300000 / 300000x1 | 1x300000 kills the server (GGML_ASSERT in resize) | all four answered |

The 1214 file has kv sources 2, 8, 14, 20 and index sources up to 36, so layers 21-23 reuse layer 20's top-k right after the prune: the
finding-1 case exists in the real model. The probabilities did not move on these prompts; the fix is a safety fix with no measured change.
Not checked on a GPU: page-locking of CPU_NUMA (the default rule leaves 1214 unpinned: the Engram table already exceeds half the RAM),
mlock after placement, the reader-failure advice path, Windows.
