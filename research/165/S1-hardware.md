# #165 S1 — 10.5.6.2 measurements (2026-12-18 ~01:15-01:55)

Box: 2x EPYC 7402 (24C/48T each), node 0 = CPUs 0-23,48-71, node 1 = CPUs 24-47,72-95. 3x V100, all on node 0.
The box was idle: the launcher was up on l7p1 with no model loaded, and GPU memory showed 3 MiB used. Nothing else was touched.
Raw logs: `/tmp/claude-1000/s/306094497271/scratchpad/v41/s1/{bw.out,h2d.out,mmv.out}`. Bench sources are in the same dir.
The binaries are at `/tmp/s1/` on 10.5.6.2.

## (a) RAM bandwidth (GB/s, STREAM-like, 3 x 2 GiB double arrays, best of 5 inside a run; 3 runs)

Command: `OMP_PROC_BIND=close OMP_PLACES=cores OMP_NUM_THREADS=<n> numactl <binding> ./bw`.
It was built with `gcc -O3 -march=native -fopenmp bw.c`. Copy and triad count read+write bytes, STREAM-style, with no write-allocate counted.

| Threads on | Memory on | Threads | Read (3 runs) | Copy | Triad |
|---|---|---|---|---|---|
| node 0 | node 0 | 24 | 37.2 / 37.1 / 37.1 | 21.0 | 23.4 |
| node 1 | node 1 | 24 | 122.6 / 122.5 / 122.2 | 82.6-83.3 | 89.6-90.3 |
| node 0 | node 1 (cross) | 24 | 50.2 / 50.4 / 50.3 | 49.3-49.4 | 50.4-50.5 |
| node 1 | node 0 (cross) | 24 | 15.3 / 15.1 / 15.3 | 14.1-15.6 | 14.6-14.7 |
| both | interleaved 0,1 | 48 | 48.4 / 48.6 / 48.4 | 38.6-38.7 | 40.4-40.5 |
| both | interleaved 0,1 | 47 | 47.5 / 47.5 / 48.4 | 38.4-38.6 | 40.3-40.4 |

Noise is under 1 %.
**Node 0 memory is about 3.3x slower than node 1.** Even node 0's own cores read node 1 faster (50) than their own memory (37).

Possible cause (UNVERIFIED; needs dmidecode or a BIOS look, which needs root):
- In EDAC sysfs, node 0's channel 0 shows one 32 GiB rank, and its csrow-1 rank (rank8) is missing.
- Every other channel on both nodes shows 2 x 16 GiB.
- So EDAC counts 256 GiB on node 0, but the kernel sees only 220 GiB there (node 1: 256 counted, 252 seen).
- A mismatched or half-detected DIMM in node 0 channel 0 could break channel interleave on that node.
- **This is a hardware item for the user.** The GPUs hang off node 0.

## (b) Host -> V100 copy rate (GB/s, CUDA driver API, best of 5 after 1 warm-up; 3 runs)

Command: `numactl --cpunodebind=<n> --membind=<n> ./h2d <pinned|pageable> <gpus> <MiB>`.
- Pinned uses `cuMemHostAlloc` and an async copy on its own stream. Pageable uses malloc and `cuMemcpyHtoD`.
- Multi-GPU runs use one thread per GPU, started together by a barrier.

| Host memory | Mode | GPUs | Size | Per GPU | Total |
|---|---|---|---|---|---|
| node 0 | pinned | 0 | 2 GiB | 6.70 / 6.70 / 6.70 | 6.70 |
| node 0 | pinned | 0,1,2 | 2 GiB | 4.67 / 4.67 / 4.20 | 13.54-13.66 |
| node 0 | pageable | 0 | 2 GiB | 6.57 x3 | 6.57 |
| node 0 | pageable | 0,1,2 | 2 GiB | ~4.7 / 4.7 / 4.1 | 13.52-13.58 |
| node 1 | pinned | 0 | 2 GiB | 6.70 x3 | 6.70 |
| node 1 | pinned | 0,1,2 | 2 GiB | ~4.65 / 4.65 / 4.2 | 13.47-13.51 |
| node 1 | pageable | 0 | 2 GiB | 6.58 x3 | 6.58 |
| node 1 | pageable | 0,1,2 | 2 GiB | ~4.69 / 4.69 / 4.12 | 13.48-13.52 |
| node 1 (cpu node 0) | pinned | 0,1,2 | 2 GiB | ~4.7 / 4.7 / 4.1 | 13.50-13.56 |
| node 0 | pinned | 0 | 2 / 8 / 32 MiB | 6.50 / 6.65 / 6.69 | - |
| node 1 | pinned | 0 | 8 MiB | 6.64-6.65 | - |

Findings:
- One GPU gets **6.7 GB/s** (Gen3 x8; 85 % of the ~7.9 theoretical).
- Three GPUs together get **13.5 GB/s** in total. They share an upstream link: likely the PEX8749 carrier's x16 uplink (UNVERIFIED topology).
- The rate is the **same from node-0 and node-1 memory**. Even node 0's slow RAM can feed 6.7 GB/s.
- Expert-sized copies (2-32 MiB) are within 3 % of the peak.
- Pageable is within 2 % of pinned for big copies here. Small-copy latency and overlap with compute were not measured.

## (c) CPU expert mat-vec (fork master 966de1022 ggml, built for -march=znver2, AVX2, OpenMP)

Bench: `numactl <binding> ./mmv <type> <K> <N> <threads> <plain|repack> 256`.
- 256 distinct expert weights (same bytes in separate memory; 0.8-1.6 GB in all, well over the 128 MB L3 per socket).
- Each weight does one `ggml_mul_mat` with a 1-column f32 vector, in one graph.
- 2 warm-ups, then the median of 10. Numbers are µs per expert matrix; each cell is 3 runs.
- 5120x2304 = gate/up (K=5120 in, 2304 out); 2304x5120 = down.
- "both-il" = 47 threads, memory interleaved over both nodes. "both-m1" = 47 threads on both nodes, memory on node 1 only.

| Type | Shape | Buffer | n0 24t | n1 24t | both-il 47t | both-m1 47t |
|---|---|---|---|---|---|---|
| MXFP4 | 5120x2304 | plain | 182.8 / 184.0 / 180.7 | **56.5 / 56.5 / 56.5** | 151.7 / 148.8 / 149.8 | 99.0 / 86.7 / 87.2 |
| MXFP4 | 2304x5120 | plain | 183.7 / 183.8 / 182.5 | **57.9 / 58.0 / 57.8** | 151.9 / 150.0 / 150.6 | 87.7 / 87.0 / 86.4 |
| MXFP4 | 5120x2304 | repack (mxfp4_8x8_q8_0) | 176.1 / 177.4 / 175.9 | 59.6 / 59.3 / 59.4 | 149.1 / 149.4 / 150.3 | 66.4 / 65.8 / 67.1 |
| MXFP4 | 2304x5120 | repack | 179.2 / 179.2 / 180.7 | 56.8 / 57.1 / 56.9 | 149.1 / 148.3 / 148.6 | 68.2 / 66.8 / 66.8 |
| Q2_K | 5120x2304 | plain | 107.6 / 107.9 / 108.0 | **42.0 / 44.2 / 44.4** | 96.5 / 97.3 / 94.7 | 62.9 / 62.4 / 62.9 |
| Q2_K | 2304x5120 | plain | 109.0 / 108.1 / 108.7 | **41.7 / 41.9 / 41.9** | 97.6 / 98.3 / 97.3 | 62.1 / 61.9 / 62.6 |
| IQ2_XXS | 5120x2304 | plain | 89.6 / 94.2 / 94.6 | 85.3 / 84.9 / 85.7 | 80.0 / 84.2 / 77.7 | **61.2 / 66.0 / 61.4** |
| IQ2_XXS | 2304x5120 | plain | 95.1 / 89.9 / 124.1 | 86.7 / 86.0 / 51.2(?) | 81.4 / 84.8 / 78.6 | **49.7 / 51.6 / 50.2** |

Weight GB/s at the best placement:
- MXFP4 ~110 (node 1, memory-bound, near node 1's 122 read).
- Q2_K ~90 (node 1).
- IQ2_XXS ~35 at 24 threads (**compute-bound**: node 0 and node 1 are nearly the same), ~60 at 47 threads.
- Node-0 memory caps every type at ~34-36 GB/s.

Notes:
- **Q2_K has no AVX2 repack in this tree.** Its `q2_K_8x8_q8_K` repack needs AVX512 (`repack.cpp:4635`). On this box only MXFP4 (and IQ4_NL / Q4_0 / Q4_K) repack.
  - Forcing the repack buffer for Q2_K in the bench segfaults in `set_tensor`. That is a bench artifact: llama.cpp would not pick that buffer for it.
- The MXFP4 repack gives the same speed on one node (n1 56.5 vs 59.4 / 57.9 vs 56.9) but is faster at 47 threads on node-1 memory (66 vs 87 µs).
  - So the plan's L0 (`--no-repack`, to keep the cache and doorbell on) costs nothing at the best placement (24 threads on node 1).
- The IQ2_XXS run marked (?) (51.2) is an outlier against its siblings (86).
- The bench does one mul_mat per expert with a per-op src1 quantize and thread sync. The fork's real MoE path is MUL_MAT_ID; its overheads differ (UNVERIFIED how much).

## Derived (rough, from medians; one token = 6 routed experts x 40 layers = 240 experts, 3 matrices each)

| File's expert type | Best CPU placement | µs per expert (gate+up+down) | All-CPU ceiling (routed experts only) | Copy one expert to GPU at 6.7 GB/s |
|---|---|---|---|---|
| MXFP4 (Q4_K_XL, 18.8 MB) | node 1, 24t | ~171 | ~41 ms/token, ~24 t/s | ~2.8 ms |
| Q2_K (3.87 MB per matrix, 11.6 MB per expert) | node 1, 24t | ~130 | ~31 ms/token, ~32 t/s | ~1.7 ms |
| IQ2_XXS (9.1 MB) | both-m1, 47t | ~173 | ~41 ms/token, ~24 t/s | ~1.4 ms |

What this means:
- At decode, the CPU runs a missed expert **8-16x faster** than copying it to the GPU. Misses belong on the CPU, as Lapilli does.
- **Expert memory should live on node 1, with CPU expert threads on node 1.**
  - Node 1 has 252 GiB; Q2_K_XL needs ~312 GiB of RAM in all, so not everything fits there. Hot-but-not-VRAM experts go to node 1, the coldest to node 0.
  - Node-0 placement is ~3x slower for MXFP4/Q2_K.
- The PCIe copy rate is the same from either node, so node-1 placement costs the GPU path nothing.

UNVERIFIED: the real per-type mix of UD-Q2_K_XL experts (not all Q2_K); the node-0 DIMM cause; the PEX uplink; MUL_MAT_ID overhead; 48 threads per node with SMT; latency of small copies when they overlap compute.
