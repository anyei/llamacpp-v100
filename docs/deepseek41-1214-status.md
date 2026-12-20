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
