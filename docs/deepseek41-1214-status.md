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
| L6 prefill | in progress | | see log |
| P7/L7 DSpark | open | | V4.1 delta on the fork's existing V4 DSpark |
| P8 vision | open | | |
| L8 two V100s | open | | |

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

- CPU governor is `schedutil`. If the clock samples below show it costs speed, test
  `sudo cpupower frequency-set -g performance` (needs sudo, reversible).
- Keep `kernel.numa_balancing=0` (/etc/sysctl.d/99-numa-balancing.conf, set 2026-12-09): turning it on would let the
  kernel move the placed expert pages.

## Log

- 2026-12-19: L6 started. Same 17k prompt, `-ub 2048`: stock 66.1/66.9 t/s, ours 59.8-60.8. (The older 98-102 stock
  figure was another prompt.) Cores are idle in prefill (load ~1): at >= 32 tokens the scheduler computes the experts on
  the GPU and one thread copies the weights over PCIe, so prefill is upload-bound. Letting every CPU thread take every
  row in prefill changed nothing (60.5/60.6) and was reverted. Now testing `GGML_SCHED_PREFILL_STREAM=1` with and
  without `GGML_CUDA_REGISTER_HOST=1` (extended to the `CPU_NUMA` buffer, uncommitted in src/llama-model.cpp).
