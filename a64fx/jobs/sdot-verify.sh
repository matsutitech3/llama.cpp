#!/bin/bash
#SBATCH -p fx700 -N 1 --ntasks=1 --cpus-per-task=48 --exclusive -t 00:45:00 -J sdot-verify
# Each PART runs on its own node (submit-verify.sh submits them as one batch after the build).
#   oldA / batA : mirrored A/B, defaults vs everything from this session off / vs GGML_BATCH=0, tg128 r=3 x2   expected ~6 min each
#   ppK    : 1..512-token pass throughput, blocked kernel vs GGML_SDOT_KM=0 (x2)   expected ~12 min
#   specK  : MTP d3/d4, blocked kernel vs KM=0   expected ~8 min
#   test   : test-sdot, test-fa, test-gdn, test-sync (native, all thread counts)                              expected ~4 min
#   dprof  : N=1 decode op profile + roofline table, all new features on                                      expected ~5 min
#   armA   : tg64+pp512, HBAR=0 TINY=0 WPF=0 (central barrier, no tiny chains, no weight prefetch)           expected ~7 min
#   armB   : tg64+pp512, HBAR=2 TINY=0 WPF=0 (flag-tree barrier only)                                        expected ~7 min
#   armC   : tg64+pp512, HBAR=2 TINY=1 WPF=0 (+ tiny-node chains on thread 0, no barriers between them)      expected ~7 min
#   armD   : tg64+pp512, HBAR=2 TINY=1 WPF=1 (+ weight prefetch by idle threads)  == the new default         expected ~7 min
#   bar    : barrier/node-overhead microbenchmark (test-sync bench, HBAR 0/1/2 x TINY 0/1, same node) + node CPU/NUMA/memory info   expected ~4 min
#   hwb    : A64FX hardware-barrier probe + shoot-out of all barrier designs (12 / 24 / 48 threads, verified)            expected ~4 min
#   yield  : HBAR=1 with sched_yield in the spin loops (every 256 / 4096 spins) and with 44 threads (free cores), vs stock, one node        expected ~11 min\n#   next   : f32 GEMV (router) A/B x2 on one node + per-node timeline of one decode token (GGML_NODE_TRACE)                       expected ~9 min\n#   defA   : defaults (router fusion on) vs GGML_FUSE_ROUTE=0, mirrored, one node   expected ~9 min\n#   sweep  : yield 1024 / 16384 / 65536, TINY=1, TINY=1+WPF=1 on top of the defaults, one node                                    expected ~10 min\n#   trace2 : op profile + roofline and one-token node trace with the new defaults                                                    expected ~6 min\n#   hwb2   : Fujitsu xos_hwb driver probe (devices, module, libfjomp strings) + OpenMP barrier latency with fcc/libfjomp FLIB_BARRIER=SOFT/HARD   expected ~3 min
#   pairA/pairB : llama-bench tg128 r=3, 5 configs (c0 stock, c1 flag-tree, c4 CMG counters, c2 tree+tiny, c3 tree+tiny+wpf) mirrored order on ONE node each,
#                 with major faults + page-cache size per run                                                     expected ~18 min each
#   dpair  : N=1 op profile + roofline, stock config then all-on, same node, PLE gather row + roofline footer       expected ~9 min
#   specN  : MTP code d3/d4, prose d2 with everything on, then the N=4 verification-pass profile              expected ~12 min
#   specO  : same MTP runs with PRIV_MAXT=2 GDN=0 HBAR=0 TINY=0 WPF=0 (state before this work)               expected ~9 min
set -u
#   numa   : NUMA nodes, placement of the repacked tiles (normal load and GGML_SDOT_NUMA_MOVE=1), bench-numa per-call bandwidth   expected ~8 min
#   numA   : mirrored A/B tg128, defaults vs GGML_SDOT_NUMA_MOVE=1   expected ~9 min
#   numP   : decode op profile with NUMA_MOVE=1   expected ~7 min
#   gdnA   : mirrored A/B tg128, defaults vs GGML_GDN_NUMA=1 (recurrent state pages on the owning threads' nodes)   expected ~9 min
#   gdnP   : GDN state page placement + decode profiles with and without moving them   expected ~8 min
#   specL  : MTP collapse: LLAMA_ARG_LOAD_MODE unset vs none for llama-speculative-simple, swap/fault counters   expected ~10 min
#   dioA   : mirrored A/B tg128, defaults vs GGML_GETROWS_DIO=1 (PLE rows by direct I/O from the NVMe copy)   expected ~9 min
#   dioP   : direct-I/O PLE rows: greedy output identity, pp512 mirrored, GET_ROWS profile lines   expected ~12 min
#   ubP    : pp512 op profiles at ubatch 256 and 512   expected ~8 min
#   newA   : mirrored A/B tg128, new defaults vs GGML_GETROWS_DIO=0 GGML_GDN_NUMA=0   expected ~9 min
#   ppN    : prefill MoE cost-balanced split + blocked SSM_CONV: greedy identity, mirrored pp512, profiles   expected ~14 min
#   ilvA   : mirrored A/B tg128, defaults vs GGML_CPU_BUF_INTERLEAVE=1   expected ~9 min
#   ilvP   : CPU buffers interleaved over nodes: SDOT placement, greedy identity, mirrored pp512, profile   expected ~13 min
#   tinyB  : tiny-op cost microbenchmark (after weight streaming, page layout, warm/cold) + decode TLB counters   expected ~6 min
#   tpfA   : mirrored A/B tg128, defaults vs GGML_TINY_PF=0   expected ~9 min
#   binA   : mirrored A/B tg128, defaults vs GGML_BINOP_FLAT=0 (row loop for f32 MUL/ADD/SUB/DIV)   expected ~9 min
#   tinyA  : mirrored A/B tg128, defaults vs GGML_TINY=0 (no thread-0 chains: every node parallel)   expected ~9 min
#   pmu2   : instruction-cache refills and TLB walks per op, decode and prefill   expected ~6 min
#   ppX    : prefill fixes of fa83e72+1 (GGML_EXP_UNROLL, GGML_CONCAT_PF, GGML_TINY_ROWS, default on): greedy md5 on/off,
#            mirrored pp512 all-on vs all-off, plus one arm with each option off                         expected ~9 min
#   tgX    : mirrored A/B tg128, defaults vs the three options off                                       expected ~9 min
#   tinyP  : bench-tiny producer table: one op reading a buffer just written by thread 0 / one CMG / all 48 threads  expected ~3 min
#   opsB   : instructions / cycles per node of each decode tiny-op shape alone on one thread (bench-ops), defaults and
#            GGML_BINOP_FLAT=0 GGML_EXP_UNROLL=0                                                         expected ~2 min
#   moeT   : SDOT kernel throughput vs tokens per weight (8..512), expert-shaped 512x2048 weights, 64 copies (sdot_q4)  expected ~4 min
#   moeS   : MoE prefill phases per call (route / wait / quantize / wait / matmul, per thread) and tokens-per-expert histogram,
#            pp512 with GGML_SDOT_MOE_STAT=1                                                              expected ~3 min
#   ppY    : SVE in-place binary ops (GGML_BINOP_SVE) + parallel MoE route / quantize-once (GGML_SDOT_MOE_V2), default on:
#            greedy md5 on/off, pp512 all-on, all-off, each off, and GGML_SDOT_KM_GATHER=1 (blocked kernel for MoE remainders)  ~10 min
#   tgY    : mirrored A/B tg128, defaults vs GGML_BINOP_SVE=0                                             expected ~9 min
#   ppZ    : mirrored A/B pp512 r=5, defaults vs GGML_BINOP_SVE=0 (ppY's unmirrored arms showed SVE=0 faster)   expected ~8 min
#   ppG    : greedy md5 + mirrored A/B pp512 r=5, defaults vs GGML_SDOT_KM_GATHER=1 (blocked kernel for MoE remainders)  ~9 min
#   ppH    : mirrored A/B pp512 r=5, defaults vs GGML_HC_QUAD=0 (one-vector DSV4_HC_PRE)                  expected ~8 min
#   ppK2   : mirrored A/B pp512 r=5, defaults (KM_GATHER now on) vs GGML_SDOT_KM_GATHER=0, a second node     expected ~8 min
#   tlD    : GGML_FZ=1 (flush subnormals) vs defaults: greedy md5, prefill timeline (GDN layers 0-1), pp512 median A/B
#            expected ~9 min
#   tlA    : prefill timeline per op for HC_QUAD and KM_GATHER: defaults, GGML_HC_QUAD=0, GGML_SDOT_KM_GATHER=0, one node,
#            graph wall and the affected op rows (deterministic, far below the pp512 noise floor)            expected ~5 min
#   fzQ    : flush-to-zero (default now) vs GGML_FZ=0: greedy md5 + perplexity (32 chunks of 512)            expected ~6 min
#   fzT    : mirrored tg128 r=5 medians, defaults vs GGML_FZ=0                                             expected ~9 min
#   fzP    : mirrored pp512 r=5 medians, defaults vs GGML_FZ=0 (second node)                              expected ~8 min
#   tlF    : prefill timeline by op, defaults vs GGML_FZ=0: which ops besides GDN had subnormals          expected ~4 min
#   aioP   : mirrored pp512 r=5 medians, defaults (AIO row reads) vs GGML_GETROWS_AIO=0                     expected ~8 min
#   aioT   : prefill timeline per op, defaults vs GGML_GETROWS_AIO=0 (GET_ROWS span)                      expected ~4 min
#   aioT2  : same as aioT, on another node (aioT on fx09 showed GET_ROWS 330 ms in both arms: node problem)  ~4 min
#   fzH    : FPCR.FZ16 too (GGML_FZ=2) vs defaults: greedy md5, perplexity, prefill per-op difference         ~9 min
#   fzHT   : mirrored tg128 r=5 medians, defaults vs GGML_FZ=2                                             ~9 min
#   kpeak  : SDOT prefill kernel ceiling: L1-resident weights (1 thread; 48 threads with one tile each), L2-resident,
#            and streaming, kernels 8 and 88, T = 8 / 64. Tells whether the 8 TOPS limit is the inner loop or memory  ~5 min
#   kpeak2 : new multi-tile g-outer kernels (one activation broadcast feeds 2 or 4 tiles: 241 242 421 222) vs 88 and 181:
#            --check, 1 thread L1-resident, 48 threads L1/L2-resident, 48 threads streaming M=8192 K=2048    expected ~4 min
#   peak   : pure instruction throughput (no loads): SDOT, FMLA, SDOT+FMLA, SDOT+ld1rw, indexed SDOT, SDOT latency, AND,
#            SDOT+AND; measured core clock; 1 and 48 threads. Settles the real SDOT peak                   expected ~2 min
#   kabl   : ablations of the 2-tile x 4-token kernel (timing only): full / no float epilogue / no 4-bit unpack / no
#            activation broadcasts / no -8*sum init / SDOT skeleton only; 1 thread L1-resident and 48 threads streaming  ~3 min
#   kmem   : 24-accumulator kernels with float results in L1 (3800: 3 tiles x 8 tokens, 2800: 2x8, 4600: 4x6) vs 88 / 241
#            and the 905 skeleton: --check, 1 thread L1-resident, 48 threads streaming M=9216 K=2048 T=48   expected ~3 min
#   kasm   : hand-scheduled inline-asm 3-tile x 8-token kernel (3801, gen_k38.py) vs 88 / 241 / 3800 and the 905 skeleton:
#            --check, 1 thread L1-resident, 48 threads streaming M=9216 K=2048 T=48                       expected ~3 min
#   kasm2  : ablations of the hand-scheduled 3x8 kernel 3801 (timing only): no L1 result load/store, no -8*sum init, no unpack,
#            no broadcasts, all four, no epilogue, SDOT + weight loads only; 1 thread L1 and 48 threads streaming  ~3 min
#   kq4k   : Q4_K-semantics SDOT kernels (sdot_q4k.c: 256-value super-blocks, integer sub-scales and mins, TK 4 / 6) vs the
#            q4_0 kernels 88 and 3801 on the same shapes: --check, 1 thread L1-resident, 48 threads streaming   ~3 min
#   (default model: Q4_G64 since 2026-12-13, MODEL=... overrides; $Q40 = the Dec 8 Q4_0 file used as baseline)
#   qg64   : quantize the BF16 GGUF (~/models/Qwen4-35B-A3B-BF16.gguf, made on the login node) to Q4_G64 (fork-local, per-64
#            scale + min, least-squares search; once), then Q4_0 vs Q4_G64: file size, perplexity (32 x 512 tokens, same text),
#            a greedy sample. Q4_G64 runs through the generic SVE dot product (no SDOT path yet).   expected ~30-40 min
#   g64B   : Q4_G64 on the SDOT path vs Q4_0: greedy sample, pp512 and tg128 medians mirrored (A B B A, 3 reps each), perplexity
#            of Q4_G64 on the SDOT path (same 32 x 512 text as qg64; generic path gave 4.8080)            expected ~25 min
#   q40c   : control: quantize the same BF16 GGUF to Q4_0 with the same llama-quantize, perplexity on the same text, so the
#            Q4_G64 gain is measured against Q4_0 from the same source and recipe                            expected ~12 min
#   g64C   : same-recipe speed check: Dec 8 Q4_0 vs Q4_0-from-BF16 vs Q4_G64 (identical tensor-type mix for the last two):
#            tensors on the int8 (bf16/q6_K) path per file, pp512/tg128 medians mirrored, pp512 and tg64 op profiles of
#            Q4_0-from-BF16 vs Q4_G64                                                                        expected ~30 min
#   g64K   : isolated op timing, q4_0 vs q4_g64 on the SDOT buffer (bench-g64: MoE gate/up/down at 512 and 1 tokens, dense
#            shapes from the profile), 48 threads, defaults then one knob at a time (KM_GATHER, MOE_BAL, SPLITK, MOEPF,
#            MOE_V2), then 12 and 1 threads; progress stamps on the first run                                  expected ~30 min
#   g64F   : subnormal fp16 scale/min test: Q4_G64 and Q4_0-from-BF16, pp512/tg128 medians with GGML_FZ=1 (default) vs
#            GGML_FZ=2 (adds FPCR.FZ16: subnormal fp16 inputs flushed), mirrored; pp512 op profile of Q4_G64 with FZ=2;
#            bench-g64 with tiny weights (fp16 subnormal scales) vs normal, FZ=1 vs FZ=2              expected ~30 min
#   g64Z   : skewed routing: bench-g64 MoE gate/up + down at 512 tokens with uniform vs Zipf expert popularity (0.8, 1.2),
#            then per-thread timelines of one pp512 graph, Q4_0-from-BF16 vs Q4_G64 (imbalance / sync by op)   expected ~20 min
#   g64L   : L1-reuse regime (hot experts, dense 512-token passes): bench-g64 under uniform and Zipf 1.2 routing with defaults
#            vs the L1/L2-blocked kernel for all token counts (KM_MAXT=1024, KM_GATHER=1), and its L1 block 16/48 KB  expected ~15 min
#   g64S   : per-thread MoE phase times (GGML_SDOT_MOE_STAT: quantize / matmul mean, min, max over threads) for MoE gate/up at
#            512 tokens, uniform vs Zipf 1.2, q4_0 and q4_g64 run separately                              expected ~6 min
#   g64R   : after the 8-token / blocked kernel addressing fix: bench-g64 (MoE gate/up + down, dense) under uniform and Zipf 1.2
#            routing, defaults and blocked-for-all; in-model pp512 / tg128 medians Q4_0-from-BF16 vs Q4_G64 mirrored  ~25 min
#   g64D   : decode gap: both models warmed up first (n-gram table staged to NVMe, pages faulted), then tg128 medians mirrored,
#            tg64 op profiles (per op us/call) and the decode graph wall, Q4_0-from-BF16 vs Q4_G64                expected ~20 min
#   dsA    : decode synchronization baseline (default model): per-thread timeline of one mid-run decode graph (full analysis:
#            useful / imbalance / sync by op, node-size histogram, thread-0 split, tiny chains), then tg128 medians with each
#            scheduling knob flipped one at a time (HBAR 0/2, TINY=0, BATCH=0, WPF=1, FUSE_ROUTE=0)             expected ~25 min
#   dsB    : steady-state decode timelines (default model): graphs 200 and 240 of a 256-token run (separate processes), summary
#            + by-op tables, then the node sequence of one gated-delta-net layer (5) and one attention layer (7)      expected ~12 min
#   dsC    : fused hc combine (GGML_OP_DSV4_HC_POST_X: 2*sigmoid scatter weights + gated shared expert in the hc post) on vs
#            LLAMA_HC_POST_X=0: pp512 / tg128 mirrored, perplexity (32 x 512) both ways, decode timeline graph 200 with it on
#            (recorder buffers now faulted one graph early)                                                   expected ~25 min
#   dsD    : fused hc combine perplexity shift: GGML_CHK value checksums of the first prefill graph (perplexity, 1 x 512) and of a
#            decode graph (greedy completion), LLAMA_HC_POST_X=1 vs 0, compared by node name (first divergent nodes); then
#            perplexity 32 x 512 both ways and pp512 / tg128 mirrored (prefill fix: sigmoids cached)            expected ~25 min
#   dsT    : MoE sublayer bench under first touch / GGML_SDOT_NUMA_MOVE=1 / interleave, tile vs expert ownership  ~10 min
#   dsU    : the model: where its SDOT weights live (first touch vs NUMA_MOVE), tg128 / pp512 mirrored            ~12 min
#   dsV    : persistent MoE per-phase profile, 48/46/44/36/24/12 threads, spread vs packed pinning              ~14 min
#   dsX    : the model at -t 46 (cpus 0-45) and -t 44 (11 per CMG) vs 48; tg128 / pp512 mirrored               ~9 min
#   dsW    : the model at 36 threads spread (9 per CMG) vs packed, vs 48 and 24; tg128 / pp512 mirrored          ~12 min
#   dsY    : sync cost at 11-12 threads per CMG: per-call distribution, context switches, interrupts per cpu     ~9 min
#   dsZ    : the rare multi-ms calls: NUMA balancing vs preemption; move_pages vs mbind (vs SCHED_FIFO)            ~9 min
#   dsAA   : the multi-ms calls: sched_yield every N spins in the engine (as the graph barriers), N = 0/4096/256/64 ~9 min
#   dsAB   : persistent pass on the OpenMP team (no co-runners) vs extra std::threads; 48/44/36             ~11 min
#   dsAC   : MoE engine node: bench (separate/merged gate/up) and model KLD at -ub 1 vs graph MoE           ~10 min
#   dsAD   : MoE engine node: model tg128 / pp512 on vs off, mirrored                                         ~8 min
#   dsAE   : decode op profile, MoE engine node on vs off                                                  ~6 min
#   dsAF   : decode FA row split and hc mix op: unit correctness and time per call                         ~6 min
#   dsAG   : model KLD at -ub 1: hc mix engine, FA row split, all on, vs all off                           ~14 min
#   dsAH   : tg128/pp512 all new paths on vs off; decode op profile and host breakdown; bf16 with GGML_SPLITK=0 ~14 min
#   dsAI   : GDN fusions, one-sync hc mix, MoE per-CMG h quantization: unit tests and timing               ~7 min
#   dsAJ   : model KLD at -ub 1: GDN fusions, all on, vs all off                                             ~10 min
#   dsAK   : tg128/pp512 all on vs off; plan cache, scheduler, host, op profile; PLE read-ahead timing         ~15 min
#   dsAL   : decode: GDN fusion debug lines, plan cache check cost, tg128 GDN fusions on vs off                ~10 min
#   dsPA   : prefill: kernel issue-mix ceiling on L1 data (bench-kern), pp512 op profile                      ~6 min
#   dsAM   : decode: GDN fusions (device fallback) KLD + tg128, MoE down expert-outer A/B                     ~15 min
#   dsPB   : prefill: kernel issue mix with normal activation scales                                         ~3 min
#   dsSA   : speculative groundwork: k-token pass cost k=1..16 at depth 256; MTP draft 1..4 acceptance/speed  ~10 min
#   dsPC   : prefill: kernel issue mix with lane-indexed SDOT variants                                       ~3 min
#   dsSB   : MTP draft 1..4 with the default load mode (not none), swap/fault counters                       ~9 min
#   dsPD   : prefill: kernel issue mix incl. 2-tile register blocks                                           ~3 min
#   dsSC   : MTP vs plain decode in the same load mode, draft/target timing blocks                            ~7 min
#   dsPE   : prefill: accumulator-chain count and integer sub-scale epilogue variants                         ~3 min
#   dsSD   : spec decoding, whole GGUF staged to SSD: baseline, MTP d1-3, DFlash2 Q8_0 n4/n8, Q4_K_M n4      ~20 min
#   dsSE   : MTP per-step cost: graph calls by size, host breakdown, draft 0/1/3                             ~6 min
#   dsPF   : prefill: full kernel with 24 accumulator chains, float results in L1                            ~3 min
#   dsS    : conv alone (token-split) and the persistent MoE sublayer (hierarchical barrier) vs graph        expected ~7 min
#   dsR    : static decode engine stage 1: one MoE FFN sublayer at decode, ggml graph vs persistent pass   expected ~5 min
#   dsQ    : the delta-net conv alone at model shape (test-dconv bench), with and without silu, strided vs contiguous rows,
#            the old CONCAT -> SSM_CONV -> SILU, a bare SILU; 48 / 12 / 1 threads                             expected ~2 min
#   dsP    : direct conv, delta-net and dilated PLE calls timed apart (LLAMA_DCONV_PLE=0), pp512/pp4096 mirrored  ~12 min
#   dsO    : direct conv (L1-set-aliasing fix: x rows loaded once, 3-row window in registers): test, KL divergence all on vs off, pp512/pp4096 mirrored, per call  ~15 min
#   dsM    : prefill changes after the conv-store ordering fix: KL divergence of each alone and all together vs all off, next to
#            a rounding-only change; 4 x 2048 perplexity at ubatch 512                                       expected ~15 min
#   dsN    : the same, speed: pp512 / pp4096 all on vs off mirrored, DCONV per call                         expected ~8 min
#   dsK    : prefill changes (direct conv, f32 GEMM, one thread group for few tiles, table rows read ahead, staging eviction):
#            tests, KL divergence all on vs off, 4 x 2048 perplexity at ubatch 512, read-ahead landing      expected ~15 min
#   dsL    : the same changes, speed: pp512/pp4096 all on vs off mirrored, each off alone, pp512 op profile  expected ~15 min
#   dsJ    : pp4096 at ubatch 256..768, every op of a pp512 prefill, A/A decode checksums at 1 thread and with GGML_HBAR=0
#                                                                                                          expected ~20 min
#   dsH    : prefill ubatch sweep: pp4096 at ubatch 512..4096, pp512/pp2048, pp8192 at ubatch 8192, perplexity 4 x 2048 at ubatch
#            512 vs 2048, op profile by category at ubatch 512 vs 2048                                                expected ~20 min
#   dsI    : A/A decode checksums (SSM_CONV nondeterminism?), defaults and custom CPU machinery off, full KL divergence  ~20 min
#   dsG    : decode hc mix SCALE -> SILU -> hc_gate MUL_MAT as one node (GGML_FUSE_XSILU=0 disables): bit-identical decode check,
#            KL divergence (8 x 512) of the fused combine vs rounding-only changes, pp512 / tg128 mirrored, timeline   expected ~25 min
#   dsE    : is the fused hc combine's +0.5% perplexity a bug or rounding sensitivity? 32 x 512, LLAMA_HC_POST_X=0/1, with libm
#            sigmoid (GGML_UNARY_FLAT=0), with CPU fusions / batching / tiny nodes / f32 gemv off, and on the Q4_0 model
#                                                                                                          expected ~25 min
#   dsF    : same switch at 8 x 512 with the SDOT kernels and with the generic Q4_G64 kernels (GGML_SDOT_G64=0)
#                                                                                                          expected ~20 min
#   tlG    : are the 17 + 12 ms of GDN imbalance in layers 0-1 per prefill or first-graph only? timeline of graph 4
#            (3 timed reps) with defaults and GGML_GDN_NUMA=0, top nodes by imbalance                  expected ~5 min
#   tlP    : prefill timeline by op, defaults vs GGML_BINOP_SVE=0, same node                              expected ~5 min
#   deep   : per-thread timeline (decode + prefill), hardware counters per node, host phases   expected ~10 min
#   gdnC   : GDN column form for prefill: greedy, perplexity A/B, mirrored pp512+tg64, GDN profile   expected ~16 min
#   dayA   : defaults vs all of today's options off, tg128 + pp512 mirrored, greedy identity, pp512 profile   expected ~16 min
#   pfK    : prefill kernel microbenchmark, new RTxTK plain-SDOT kernels (a64fx/bench/sdot_q4.c)   expected ~5 min
#   pfP    : pp512 op profile at HEAD + prefill throughput against ubatch size                    expected ~9 min
#   stage  : only the NVMe staging report (the header of every part stages too)                                  expected ~1-3 min
SRC=${SRC:-$HOME/llama-sdot}; cd $SRC
B=$SRC/build-sdot; M=${MODEL:-$HOME/models/Qwen4-35B-A3B-Q4_G64.gguf}; [ -s "$M" ] || M=$HOME/models/Qwen4-35B-A3B-Q4_0.gguf; Q40=$HOME/models/Qwen4-35B-A3B-Q4_0.gguf; D=$HOME/models/drafters; MT=$D/ggml-mtp-Qwen4-35B-A3B-Q4_0.gguf
export OMP_NUM_THREADS=48 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=active GGML_SDOT_Q4=1
# srun takes one SIGINT only as a question for its status: TERM goes on to the tasks, then twice INT, then the step is killed (p058 - p060 sat until the time limit)
stop_srun() { kill -TERM $1 2>/dev/null; for i in $(seq 60); do kill -0 $1 2>/dev/null || break; sleep 1; done
  kill -0 $1 2>/dev/null && { kill -INT $1; sleep 0.3; kill -INT $1; sleep 10; }; kill -0 $1 2>/dev/null && kill -KILL $1; wait $1 2>/dev/null; }
PIN="-t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lzm auto"
BENCH0="$B/bin/llama-bench -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto --repack 1"
# non-repacked tensors (token embeddings, f32 router, norms) in RAM instead of Lustre-backed mmap; the PLE table stays lazy (staged)
# dsZS: -lm none is bimodal (458-780 pp, 10-89 tg: the anonymous weights get swapped out, 14k-288k major faults);
# -lm mlock is stable (767-771 pp, 88-89 tg, 1.2k-3k faults); mmap+mlock thrashes (28 GB RSS). mlock is the default.
# dsZa: lock the KV cache too (decode d131k 138 -> 15.2 ms per token): CPU buffers >= 64 MiB (-lm mlock in common tools does this)
BENCH="$BENCH0 -lm mlock"; export LLAMA_ARG_LOAD_MODE=mlock GGML_MLOCK_BUFFERS=${GGML_MLOCK_BUFFERS:-64} LLAMA_BENCH_DEPTH_CACHE=${LLAMA_BENCH_DEPTH_CACHE:-0}
# median of llama-bench's per-rep samples: medrun "<ENV=..>" <llama-bench args>
medrun() { local cfg=$1; shift; echo "-- $cfg"; env $cfg timeout -s KILL 500 $BENCH "$@" -o jsonl 2>/dev/null | python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    l = l.strip()
    if not l.startswith('{'): continue
    d = json.loads(l); s = d.get('samples_ts') or []
    t = 'pp%d' % d['n_prompt'] if d.get('n_prompt') else 'tg%d' % d.get('n_gen', 0)
    if s: print('    %s median %.2f  min %.2f  max %.2f  reps %s' % (t, st.median(s), min(s), max(s), ' '.join('%.1f' % v for v in s)))"; }
S=$B/bin/llama-speculative-simple
CODE='Write a Python module that implements an LRU cache class with get, put and delete methods, full type hints, docstrings and a unittest suite.\n\n```python\n'
PROSE='Explain in detail why the sky is blue and why sunsets are red, then discuss how this differs on Mars.'
echo "== node $(hostname) part ${PART:-?} commit $(git log --oneline -1 | cut -c1-80)"

# ---- PLE table on node-local NVMe instead of Lustre (LLAMA_STAGE_DIR, see src/llama-mmap.cpp) ----
# The first model load on a node copies the PLE byte range from Lustre to the NVMe (logged as LLAMA_STAGE: staged ...); later
# loads map the copy if it is still there. The copy is made by an untimed load below, never inside a measured run.
pick_stage_dir() {
  [ -n "${LLAMA_STAGE_DIR:-}" ] && { echo "$LLAMA_STAGE_DIR"; return; }
  local t src fs d
  for t in $(findmnt -rn -o TARGET 2>/dev/null) /local /scratch /worktmp /tmp; do
    [ -d "$t" ] || continue
    src=$(findmnt -rn -o SOURCE -T "$t" 2>/dev/null | head -n1); fs=$(findmnt -rn -o FSTYPE -T "$t" 2>/dev/null | head -n1)
    case "$fs" in tmpfs|ramfs|lustre|nfs*|overlay|squashfs|proc|sysfs|devtmpfs|cgroup*|autofs|"") continue;; esac
    case "$src" in /dev/*) ;; *) continue;; esac
    lsblk -sno NAME "$src" 2>/dev/null | grep -q nvme || continue
    for d in "$t/$USER/llama-stage" "$t/llama-stage-$USER"; do
      mkdir -p "$d" 2>/dev/null && [ -w "$d" ] && { echo "$d"; return; }
    done
  done
}
SD=$(pick_stage_dir)
if [ -n "$SD" ]; then
  export LLAMA_STAGE_DIR=$SD
  echo "== stage dir $SD on $(findmnt -rn -o SOURCE,FSTYPE -T "$SD" | head -n1), free $(df -h --output=avail "$SD" | tail -n1 | tr -d ' ')"
  n=$(ls "$SD"/llama-stage-*.bin 2>/dev/null | wc -l)
  if [ "$n" -gt 0 ]; then echo "== stage: $n copy(ies) present from an earlier job (NOT cleared between jobs):"; ls -l --time-style=+%F_%T "$SD"/llama-stage-*.bin | awk '{print "   ", $6, $5, $7}'
  else echo "== stage: no copy present (first use on this node, or cleared between jobs)"; fi
  t0=$(date +%s); timeout -s KILL 900 $B/bin/llama-bench -m $M -t 48 -p 1 -n 0 -r 1 -lzm auto 2>&1 | grep LLAMA_STAGE | sed 's/^/   /'
  echo "== stage: untimed load took $(( $(date +%s) - t0 )) s"
else
  echo "== stage: no writable NVMe filesystem found, PLE rows still come from Lustre. Devices / mounts:"
  lsblk -o NAME,TYPE,SIZE,TRAN,MOUNTPOINT 2>/dev/null | sed 's/^/   /'; findmnt -rn -o TARGET,SOURCE,FSTYPE | grep -v -E "cgroup|proc|sys|tmpfs|devpts|mqueue|hugetlb|debugfs|tracefs|bpf|pstore|configfs|fusectl|securityfs|autofs|binfmt" | sed 's/^/   /'
fi
stage_full() {   # src -> $SD/full/<name> (copied once per node; size must match)
  local f=$1 dst="$SD/full/$(basename "$1")"
  [ -s "$f" ] || { echo "   missing $f" >&2; echo ""; return; }
  if [ "$(stat -c %s "$f")" != "$(stat -c %s "$dst" 2>/dev/null)" ]; then
    local t0=$(date +%s.%N); cp "$f" "$dst.tmp" && mv "$dst.tmp" "$dst"; local t1=$(date +%s.%N)
    echo "   staged $(basename "$f") $(stat -c %s "$dst") B in $(python3 -c "print('%.1f' % ($t1 - $t0))") s" >&2
  else echo "   using staged $(basename "$f")" >&2; fi
  echo "$dst"; }
spec() {  # label prompt extra-args...   (environment comes from the caller)
  local label=$1 pr=$2; shift 2; local out=/tmp/verify-$$.txt
  $S -m $M $PIN -p "$(printf "$pr")" -n 128 --temp 0 --top-k 1 -c 2048 -md $MT --spec-type draft-mtp "$@" > $out 2>&1; local rc=$?
  echo "-- $label exit=$rc"
  grep -E "decoded|accept|error|graphs reused" $out | grep -v -E "ctx_other|memory of the extra model" | head -n 6
}
case ${PART:-?} in
stage) ;;
test)
  echo "== test-sdot"; $B/test-sdot 2>&1 | grep -v OK | head -n 8; echo "(lines above are non-OK; none = pass)"
  echo "== test-sdot, Q4_G64 tiles on every path"; SDOT_TEST_G64_ONLY=1 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK"
  echo "== test-sdot, decode hc mix SCALE -> SILU -> MUL_MAT fused vs unfused (bit-identical)"; SDOT_TEST_XSILU_ONLY=1 SDOT_TEST_BIG=1 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK"
  echo "== test-sdot, dense prefill with few tiles on one thread group (GGML_SDOT_G1)"; SDOT_TEST_G1_ONLY=1 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK"
  echo "== test-dconv (direct depthwise causal conv vs reference and vs CONCAT + SSM_CONV + SILU)"; $B/test-dconv 2>&1 | grep -E "FAIL|ALL OK"
  echo "== test-f32gemm (SVE f32 GEMM for prefill, router and shared-expert gate shapes)"; $B/test-f32gemm 2>&1 | grep -E "FAIL|ALL OK"
  echo "== test-sdot, fused gate/up/SwiGLU (dense + MoE)"; SDOT_TEST_GLU_ONLY=1 GGML_FUSE_GLU=1 GGML_FUSE_DEBUG=1 $B/test-sdot 2>&1 | grep -E "glu fused|FAIL|ALL OK"
  echo "== test-sdot, blocked multi-token kernel (dense 2..131 tokens, MoE verification grouped by expert, MoE prefill)"; SDOT_TEST_KM_ONLY=1 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK"
  echo "== test-sdot, batching of independent decode matmuls (gallocr buffer reuse, 4/8/12 threads) + 48 threads"; SDOT_TEST_BATCH_ONLY=1 SDOT_TEST_BIG=1 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK"
  echo "== test-sdot, all paths with the previous kernels (GGML_SDOT_KM=0 GGML_BATCH=0)"; GGML_SDOT_KM=0 GGML_BATCH=0 SDOT_TEST_KM_ONLY=1 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK"
  echo "== test-sdot, stream-K + MoE prefetch + tiny prefetch on"; GGML_SPLITK=1 GGML_SDOT_MOEPF=1 GGML_TINY_PF=1 $B/test-sdot 2>&1 | grep -v " OK$" | head -n 8; echo "(lines above are non-OK; ALL OK = pass)"
  echo "== test-fa"; $B/test-fa 2>&1 | tail -n 1
  echo "== test-binop (scalar-broadcast MUL/ADD/SUB/DIV)"; $B/test-binop 2>&1 | tail -n 1
  echo "== test-aio (GET_ROWS of an O_DIRECT-registered q4_0 table: native AIO batch vs pread, on this node's /tmp)"
  $B/test-aio /tmp 2>&1 | grep -v " (aio)$\| (pread)$" | tail -n 3; $B/test-aio /tmp 2>&1 | grep -c " (aio)$" | sed 's/^/  cases that used AIO: /'
  echo "== test-hcpost (fused hc post with scatter sigmoid and gated shared expert vs the composite ops)"; $B/test-hcpost 2>&1 | tail -n 1
  echo "== test-q4g64 (fork-local Q4_G64 type: error vs q4_0, imatrix path, CPU mul_mat)"; $B/test-q4g64 2>&1 | tail -n 4
  echo "== test-misc (unrolled SVE silu/sigmoid/swiglu, parallel REPEAT, CONCAT tile+prefetch, MoE norm chain not tiny)"
  $B/test-misc 2>&1 | tail -n 2; GGML_EXP_UNROLL=0 GGML_CONCAT_PF=0 GGML_TINY_ROWS=0 GGML_HC_QUAD=0 $B/test-misc 2>&1 | tail -n 2 | sed 's/^/previous paths: /'
  echo "== test-gdn"; $B/test-gdn 2>&1 | grep -v " OK$" | head -n 8
  echo "== test-stage (staging + direct-I/O row reads of the staged copy, on this node's /tmp)"
  mkdir -p /tmp/stt/src /tmp/stt/stage; rm -f /tmp/stt/stage/*; L=$(ls $B/ggml/src/libggml-base.a 2>/dev/null || echo "-L$B/bin -lggml-base -Wl,-rpath,$B/bin")
  clang++ -O1 -std=c++17 -Isrc -Iinclude -Iggml/include a64fx/tools/test-stage.cpp src/llama-mmap.cpp src/llama-impl.cpp $L -fopenmp -o /tmp/test-stage-$$ 2>&1 | grep -E "error" | head -n 4
  /tmp/test-stage-$$ 2>&1 | grep -E "direct-I/O|mismatches|ALL OK|FAIL" | sort | uniq -c; rm -rf /tmp/test-stage-$$ /tmp/stt
  echo "== test-gdn, GGML_GDN_NUMA=1 (state pages moved to the owning threads' nodes)"; GGML_GDN_NUMA=1 $B/test-gdn 2>&1 | grep -v " OK$" | head -n 8
  echo "== test-gemv"; $B/test-gemv 2>&1 | grep -v " OK$" | tail -n 3
  echo "== test-moesum (MoE sum fusion + packed argsort)"; GGML_FUSE_DEBUG=1 timeout -s KILL 300 $B/test-moesum 2>&1 | grep -vE " OK$" | tail -n 6
  echo "== test-sync"; for cfg in "GGML_HBAR=2 GGML_TINY=1 GGML_WPF=1" "GGML_HBAR=1 GGML_TINY=0" "GGML_HBAR=0 GGML_TINY=0"; do echo "cfg $cfg"; env $cfg $B/test-sync 60 40 2>&1 | tail -n 6; done ;;
dprof)
  GGML_OP_PROF=64 timeout -s KILL 400 $BENCH -p 0 -n 128 -r 1 > /dev/null 2> $HOME/sdot-dprof.err
  awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++){ if(L[j]=="") continue; if(j<=50 || L[j] ~ /roofline|category|^MUL_MAT|^FLASH|^GATED|^GET_ROWS|^elementwise|^TOTAL/) print L[j]}}' $HOME/sdot-dprof.err ;;
armA) export GGML_HBAR=0 GGML_TINY=0 GGML_WPF=0; $BENCH -p 512 -n 64 -r 3 2>&1 | grep -E "pp512|tg64" ;;
armB) export GGML_HBAR=2 GGML_TINY=0 GGML_WPF=0; $BENCH -p 512 -n 64 -r 3 2>&1 | grep -E "pp512|tg64" ;;
armC) export GGML_HBAR=2 GGML_TINY=1 GGML_WPF=0; $BENCH -p 512 -n 64 -r 3 2>&1 | grep -E "pp512|tg64" ;;
armD) export GGML_HBAR=2 GGML_TINY=1 GGML_WPF=1; $BENCH -p 512 -n 64 -r 3 2>&1 | grep -E "pp512|tg64" ;;
hwb)
  echo "== hwb environment"; uname -r; id -un; ls -l /dev/fujitsu_hwb 2>&1; lsmod 2>/dev/null | grep -i -E "hwb|fujitsu"
  find /sys -maxdepth 6 \( -iname '*hwb*' -o -iname '*barrier*' \) 2>/dev/null | head -n 20
  find /opt /usr/lib64 /usr/local /lib/modules -maxdepth 6 \( -name 'libfhwb*' -o -name 'fhwb.h' -o -name 'libfjomp*' -o -name '*hwb*.ko*' \) 2>/dev/null | head -n 10
  env | grep -i -E "^FLIB|HWB"; grep -i -E "GGML_OPENMP" $B/CMakeCache.txt | head -n 3
  echo "== probe"; $B/bench-barrier probe 2>&1
  for n in 12 24 48; do echo "== run n=$n (polling)"; $B/bench-barrier run $n 0 100000 2>&1 | tail -n 12; done
  echo "== run n=48 (wfe)"; HWB_WFE=1 $B/bench-barrier run 48 0 100000 2>&1 | grep -E "RUN|HWB|hwb|VERIFY" | head -n 6
  echo "== run n=48 software only (HWB_OFF)"; HWB_OFF=1 $B/bench-barrier run 48 0 100000 2>&1 | tail -n 7 ;;
yield)
  echo "== node info"; grep -E "^(MemAvailable|Cached)" /proc/meminfo | tr '\n' ' '; echo
  B44="$B/bin/llama-bench -m $M -t 44 -C 0xFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto --repack 1"
  runy() { local label=$1 envs=$2 cmd=$3; echo "-- $label  $envs"; env $envs python3 -c "import resource,subprocess,sys; subprocess.call(sys.argv[1:]); u=resource.getrusage(resource.RUSAGE_CHILDREN); print('majflt=%d' % u.ru_majflt)" timeout -s KILL 330 $cmd -p 0 -n 128 -r 3 2>&1 | grep -E "tg128|majflt"; }
  runy c0 "GGML_HBAR=0" "$BENCH"
  runy y256 "GGML_HBAR=1 GGML_HBAR_YIELD=256" "$BENCH"
  runy y4096 "GGML_HBAR=1 GGML_HBAR_YIELD=4096" "$BENCH"
  runy t44 "GGML_HBAR=1" "$B44"
  runy t44y "GGML_HBAR=1 GGML_HBAR_YIELD=256" "$B44"
  runy c4 "GGML_HBAR=1" "$BENCH"
  runy c0 "GGML_HBAR=0" "$BENCH" ;;
next)
  echo "== node info"; grep -E "^(MemAvailable|Cached)" /proc/meminfo | tr '\n' ' '; echo
  runn() { local label=$1 envs=$2; echo "-- $label  $envs"; env $envs python3 -c "import resource,subprocess,sys; subprocess.call(sys.argv[1:]); u=resource.getrusage(resource.RUSAGE_CHILDREN); print('majflt=%d' % u.ru_majflt)" timeout -s KILL 330 $BENCH -p 0 -n 128 -r 3 2>&1 | grep -E "tg128|majflt"; }
  runn gemv0 "GGML_HBAR=0 GGML_F32GEMV_MAXT=1"; runn gemv1 "GGML_HBAR=0 GGML_F32GEMV=1"; runn gemv0 "GGML_HBAR=0 GGML_F32GEMV_MAXT=1"; runn gemv1 "GGML_HBAR=0 GGML_F32GEMV=1"
  echo "== node trace: one decode token, stock barrier, GEMV on (idx op name shape tiny fused comp_us wait_us)"
  env GGML_NODE_TRACE=10 GGML_HBAR=0 GGML_F32GEMV=1 $BENCH -p 0 -n 24 -r 1 2>&1 >/dev/null | awk '/GGML_NODE_TRACE/{f=1} f' | head -n 340 ;;
defA)
  echo "== node info"; grep -E "^(MemAvailable|Cached)" /proc/meminfo | tr '\n' ' '; echo
  runy() { local label=$1 envs=$2; echo "-- $label  $envs"; env $envs python3 -c "import resource,subprocess,sys; subprocess.call(sys.argv[1:]); u=resource.getrusage(resource.RUSAGE_CHILDREN); print('majflt=%d' % u.ru_majflt)" timeout -s KILL 330 $BENCH -p 0 -n 128 -r 3 2>&1 | grep -E "tg128|majflt"; }
  runy default "GGML_X=0"
  runy noroute "GGML_FUSE_ROUTE=0"
  runy default "GGML_X=0"
  runy noroute "GGML_FUSE_ROUTE=0" ;;
skA|pfA|tpA|allA|gluA|gluB|pfd16|pfd64|pfd128|comboA|batA|oldA|faA|numA|gdnA|dioA|newA|ilvA|tpfA|tinyA|binA)
  # mirrored A/B of one new option against the defaults, same node, tg128 r=3 x2                                  expected ~6 min each
  echo "== node info"; grep -E "^(MemAvailable|Cached)" /proc/meminfo | tr '\n' ' '; echo
  timeout -s KILL 300 $BENCH -p 64 -n 64 -r 1 > /dev/null 2>&1   # warm-up: page cache (PLE rows on Lustre) before any measured arm
  case $PART in skA) A="GGML_SPLITK=1";; pfA) A="GGML_SDOT_MOEPF=1";; tpA) A="GGML_TINY_PF=1";; allA) A="GGML_SPLITK=1 GGML_SDOT_MOEPF=1 GGML_TINY_PF=1";;
    gluA) A="GGML_FUSE_GLU=1";; gluB) A="GGML_FUSE_GLU=1 GGML_SDOT_GLUPF=0";;
    pfd16) A="GGML_SDOT_PFD=16";; pfd64) A="GGML_SDOT_PFD=64";; pfd128) A="GGML_SDOT_PFD=128";;
    comboA) A="GGML_FUSE_GLU=1 GGML_SPLITK=1 GGML_SDOT_MOEPF=1 GGML_TINY_PF=1";;
    batA) A="GGML_BATCH=0";; faA) A="GGML_SDOT_FA_SMALL=0";; numA) A="GGML_SDOT_NUMA_MOVE=1";; gdnA) A="GGML_GDN_NUMA=1";; dioA) A="GGML_GETROWS_DIO=1";; newA) A="GGML_GETROWS_DIO=0 GGML_GDN_NUMA=0";; ilvA) A="GGML_CPU_BUF_INTERLEAVE=1";; tpfA) A="GGML_TINY_PF=0";; tinyA) A="GGML_TINY=0";; binA) A="GGML_BINOP_FLAT=0";;
    oldA) A="GGML_BATCH=0 GGML_FUSE_GLU=0 GGML_SPLITK=0 GGML_SDOT_MOEPF=0 GGML_TINY_PF=0 GGML_SDOT_KM=0";; esac
  runy() { local label=$1 envs=$2; echo "-- $label  $envs"; env $envs python3 -c "import resource,subprocess,sys; subprocess.call(sys.argv[1:]); u=resource.getrusage(resource.RUSAGE_CHILDREN); print('majflt=%d' % u.ru_majflt)" timeout -s KILL 330 $BENCH -p 0 -n 128 -r 3 2>&1 | grep -E "tg128|majflt"; }
  # mirrored order A B B A: an A/A run (530091) showed the second slot about 1 tok/s low in A B A B
  runy default "GGML_X=0"
  runy arm "$A"
  runy arm "$A"
  runy default "GGML_X=0" ;;
ppK)
  # blocked multi-token kernel vs previous kernels: throughput of 1..512-token passes (verification and prefill), same node   expected ~12 min
  for cfg in "GGML_X=0" "GGML_SDOT_KM=0" "GGML_X=0"; do echo "-- $cfg"; env $cfg timeout -s KILL 400 $BENCH -p 1,2,3,4,5,8,16,64,512 -n 0 -r 3 2>&1 | grep -E " pp[0-9]+ " | sed 's/|  *//g' | awk '{print $(NF-4), $(NF-3), $(NF-2), $(NF-1)}'; done ;;
numa)
  # where do the repacked weights live, and what can one matmul call reach                                              expected ~8 min
  echo "== NUMA nodes"; for n in /sys/devices/system/node/node[0-9]*; do echo "   $(basename $n) cpus $(cat $n/cpulist) $(grep -E 'MemTotal|MemFree|FilePages' $n/meminfo | awk '{printf "%s %.1fG  ", $3, $4/1048576}')"; done
  echo "   zone_reclaim_mode=$(cat /proc/sys/vm/zone_reclaim_mode)"
  echo "== tile placement after a normal load (bytes of CMG group g's tiles per node)"; GGML_SDOT_NUMA_CHECK=1 timeout -s KILL 400 $BENCH -p 1 -n 0 -r 1 2>&1 | grep SDOT_NUMA
  echo "== node memory with the model loaded (sampled 100 s into a long decode run)"; timeout -s KILL 300 $BENCH -p 0 -n 4096 -r 1 > /dev/null 2>&1 & bp=$!; sleep 100
  for n in /sys/devices/system/node/node[0-9]*; do echo "   $(basename $n) $(grep -E 'MemFree|FilePages|AnonPages' $n/meminfo | awk '{printf "%s %.1fG  ", $3, $4/1048576}')"; done
  kill $bp 2>/dev/null; pkill -f llama-bench 2>/dev/null; sleep 2
  echo "== tile placement with GGML_SDOT_NUMA_MOVE=1"; GGML_SDOT_NUMA_CHECK=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 400 $BENCH -p 1 -n 0 -r 1 2>&1 | grep SDOT_NUMA
  echo "== bandwidth of one matmul-sized call (48 threads, barrier per call, 512 MB rotation)"; $B/bench-numa ;;
numP)
  # decode op profile with the weights migrated to their CMG's node (compare GB/s per matmul with trace3)              expected ~7 min
  GGML_SDOT_NUMA_CHECK=1 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 400 $BENCH -p 0 -n 128 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} /SDOT_NUMA/{print} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' | head -n 50 ;;
lmA)
  # non-repacked tensors (token embeddings 286 MB, f32 router, norms) mmapped from Lustre (-lm auto) vs read into RAM (-lm none);
  # the PLE table stays lazy (staged) either way. tg128 r=3, mirrored, same node                                       expected ~8 min
  timeout -s KILL 300 $BENCH -p 64 -n 64 -r 1 > /dev/null 2>&1
  for lm in auto none auto none; do echo "-- -lm $lm"; timeout -s KILL 400 $BENCH0 -lm $lm -p 0 -n 128 -r 3 2>&1 | grep -E "tg128|error" | sed 's/|  *//g' | awk '{print $(NF-4), $(NF-3), $(NF-2), $(NF-1)}'; done
  grep -E "^(MemAvailable|Cached|AnonPages)" /proc/meminfo | tr '\n' ' '; echo ;;
ppV1|ppV2)
  # pass throughput 4/8/64/512 tokens per arm, KM=0 (old kern_g) as the same-node reference in both jobs        expected ~10 min each
  timeout -s KILL 300 $BENCH -p 64,512 -n 0 -r 1 > /dev/null 2>&1   # warm-up (PLE rows of the prompt tokens come from Lustre)
  if [ $PART = ppV1 ]; then ARMS=("GGML_X=0" "GGML_SDOT_KM=0 GGML_SDOT_TSPLIT=0 GGML_F32GEMV_MAXT=1 GGML_SDOT_FA_SMALL=0" "GGML_X=0" "GGML_SDOT_KM=0 GGML_SDOT_TSPLIT=0 GGML_F32GEMV_MAXT=1 GGML_SDOT_FA_SMALL=0")
  else ARMS=("GGML_SDOT_KM=0" "GGML_SDOT_KM_MAXT=1000 GGML_SDOT_L2KB=36" "GGML_SDOT_KM_MAXT=1000 GGML_SDOT_L1KB=16" "GGML_SDOT_KM_MAXT=1000 GGML_SDOT_KBDUP=1 GGML_SDOT_L2KB=36"); fi
  for cfg in "${ARMS[@]}"; do echo "-- $cfg"; env $cfg timeout -s KILL 300 $BENCH -p 4,8,64,512 -n 0 -r 3 2>&1 | grep -E " pp[0-9]+ " | sed 's/|  *//g' | awk '{print $(NF-4), $(NF-3), $(NF-2), $(NF-1)}'; done ;;
specK)
  timeout -s KILL 300 $BENCH -p 64 -n 64 -r 1 > /dev/null 2>&1
  echo "-- plain decode reference"; timeout -s KILL 200 $BENCH -p 0 -n 128 -r 2 2>&1 | grep tg128 | sed 's/|  *//g' | awk '{print "tg128", $(NF-3), $(NF-2), $(NF-1)}'
  GGML_BATCH=0 timeout -s KILL 200 $BENCH -p 0 -n 128 -r 2 2>&1 | grep tg128 | sed 's/|  *//g' | awk '{print "tg128 BATCH=0", $(NF-3), $(NF-2), $(NF-1)}'
  # MTP speculative decoding (verification passes of 3-5 tokens), defaults vs previous kernels                                expected ~8 min
  spec "code d3" "$CODE" --spec-draft-n-max 3
  spec "code d4" "$CODE" --spec-draft-n-max 4
  GGML_SDOT_TSPLIT=0 GGML_F32GEMV_MAXT=1 spec "code d3 old small-matmul paths" "$CODE" --spec-draft-n-max 3
  GGML_SDOT_FA_SMALL=0 spec "code d3 stock decode attention" "$CODE" --spec-draft-n-max 3
  spec "code d3 (again)" "$CODE" --spec-draft-n-max 3 ;;
ppT)
  # throughput of small prefill / verification passes: ideal is bandwidth-bound, i.e. T tokens in about the time of one          expected ~6 min
  $BENCH -p 1,2,3,4,6,8,16,64,512 -n 0 -r 3 2>&1 | grep -E "pp[0-9]+|tg" | sed 's/|  *//g' | cut -c1-150 ;;
ppP)
  # op profile of a 512-token prefill: TOPS per op against the 24.55 TOPS ceiling, and the same for 8-token passes          expected ~6 min
  timeout -s KILL 300 $BENCH -p 64 -n 0 -r 1 > /dev/null 2>&1
  echo "== f32 GEMV eligibility (should print nothing)"; GGML_FUSE_DEBUG=1 timeout -s KILL 200 $BENCH -p 8 -n 0 -r 1 2>&1 | grep "not eligible" | head -n 4
  for pp in 8 4; do
    echo "== profile pp$pp"
    GGML_OP_PROF=2 timeout -s KILL 300 $BENCH -p $pp -n 0 -r 3 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' | head -n 30
  done ;;
trace3)
  # steady-state profile (first 8 graphs dropped) of the defaults, then with all new options on        expected ~8 min
  $BENCH -p 0 -n 32 -r 1 > /dev/null 2>&1   # warm the page cache / PLE pages first: the first run on a node is cold
  echo "== batch plans (built once per graph shape)"; GGML_FUSE_DEBUG=1 timeout -s KILL 200 $BENCH -p 0 -n 4 -r 1 2>&1 >/dev/null | grep -E "^batch (at|plan)" | head -n 16
  for cfg in "GGML_X=0" "GGML_BATCH=0"; do
    echo "== profile, $cfg"
    env $cfg GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 400 $BENCH -p 0 -n 128 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' | head -n 44
  done
  echo "== time outside the graph, one-token decode"; LLAMA_DECODE_PROF=1 timeout -s KILL 200 $BENCH -p 0 -n 64 -r 1 2>&1 | grep LLAMA_DECODE_PROF
  echo "== node trace by-op summary, defaults"
  GGML_NODE_TRACE=10 timeout -s KILL 300 $BENCH -p 0 -n 24 -r 1 2>&1 >/dev/null | awk '/--- total|--- by op/{f=1} f' | head -n 30 ;;
sweep)
  echo "== node info"; grep -E "^(MemAvailable|Cached)" /proc/meminfo | tr '\n' ' '; echo
  runy() { local label=$1 envs=$2; echo "-- $label  $envs"; env $envs python3 -c "import resource,subprocess,sys; subprocess.call(sys.argv[1:]); u=resource.getrusage(resource.RUSAGE_CHILDREN); print('majflt=%d' % u.ru_majflt)" timeout -s KILL 330 $BENCH -p 0 -n 128 -r 3 2>&1 | grep -E "tg128|majflt"; }
  runy y1024 "GGML_HBAR_YIELD=1024"
  runy y16384 "GGML_HBAR_YIELD=16384"
  runy y65536 "GGML_HBAR_YIELD=65536"
  runy tiny "GGML_TINY=1"
  runy tiny+wpf "GGML_TINY=1 GGML_WPF=1"
  runy default "GGML_X=0" ;;
trace2)
  echo "== op profile + roofline, defaults (128 tokens)"
  GGML_OP_PROF=64 timeout -s KILL 400 $BENCH -p 0 -n 128 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' | head -n 60
  echo "== node trace, defaults, one decode token"
  GGML_NODE_TRACE=10 timeout -s KILL 300 $BENCH -p 0 -n 24 -r 1 2>&1 >/dev/null | awk '/GGML_NODE_TRACE/{f=1} f' | head -n 340 ;;
hwb2)
  echo "== devices"; ls -l /dev | grep -i -E "hwb|xos|fujitsu"; grep -i -E "hwb|xos" /proc/devices
  echo "== module"; modinfo xos_hwb 2>&1 | head -n 20; ls -R /sys/module/xos_hwb 2>&1 | head -n 30; systemctl cat FJSVxoshwb 2>&1 | head -n 20
  echo "== libfjomp strings"; f=$(ls /opt/FJSVstclanga/*/lib64/libfjomp.so 2>/dev/null | head -n 1); echo "lib=$f"; [ -n "$f" ] && strings -a $f | grep -i -E "hwb|FLIB_BARRIER|FLIB_FASTOMP|/dev/|/sys/" | sort -u | head -n 40
  echo "== xos_hwb.ko strings"; strings -a /lib/modules/$(uname -r)/weak-updates/hwb/xos_hwb.ko | grep -i -E "/dev|ioctl|sysfs|barrier|xos" | sort -u | head -n 30
  FCC=$(ls /opt/FJSVstclanga/*/bin/fcc 2>/dev/null | head -n 1); echo "fcc=$FCC"; ls /opt/FJSVstclanga/*/bin 2>/dev/null | head -n 30
  clang -fopenmp -O2 -mcpu=a64fx a64fx/tools/omp-barrier.c -o /tmp/ompbar-clang-$$ 2>&1 | tail -n 3
  for n in 12 48; do echo "clang+system omp n=$n"; /tmp/ompbar-clang-$$ $n 2>&1 | tail -n 1; done
  echo "== libfjomp barrier code"; f=$(ls /opt/FJSVstclanga/*/lib64/libfjomp.so 2>/dev/null | head -n 1)
  [ -n "$f" ] && { nm -D $f 2>/dev/null | grep -i -E "hwb|barrier" | head -n 30; objdump -d --no-show-raw-insn $f 2>/dev/null | grep -i -E "c15_c15|c15_c13|c15_c1[15]|s3_0_c11_c12" | head -n 30; }
  find /dev -maxdepth 2 \( -iname "*hwb*" -o -iname "*xos*" -o -iname "*barrier*" \) 2>/dev/null | head; which strace ltrace gdb 2>&1 | head -n 3
  if [ -n "$FCC" ]; then $FCC -Nclang -fopenmp -O2 -mcpu=a64fx a64fx/tools/omp-barrier.c -o /tmp/ompbar-fcc-$$ 2>&1 | tail -n 5
    for e in "X=1" "FLIB_BARRIER=SOFT" "FLIB_BARRIER=HARD" "FLIB_BARRIER=HARD FLIB_FASTOMP=TRUE" "FLIB_FASTOMP=TRUE"; do for n in 12 48; do echo "fcc/libfjomp cfg $e n=$n"; env $e /tmp/ompbar-fcc-$$ $n 2>&1 | tail -n 2; done; done
    for m in HARD SOFT; do echo "== strace FLIB_BARRIER=$m (n=12)"; FLIB_BARRIER=$m strace -f -tt -e trace=openat,open,ioctl,write,mmap,close,sched_setaffinity -s 200 -o /tmp/hwb-strace-$m-$$.txt /tmp/ompbar-fcc-$$ 12 2>&1 | tail -n 1
      grep -v -E "ENOENT.*(\.so|ld\.so|locale|/etc/)|/usr/lib64|/lib64|PROT_|^[0-9]+ +[0-9:.]+ (mmap|close)" /tmp/hwb-strace-$m-$$.txt | grep -i -E "hwb|xos|barrier|ioctl|/dev/|/sys/|write\([0-9]+, \"[0-9-]" | head -n 40; done
  fi ;;
bar)
  echo "== node"; cat /sys/devices/system/cpu/online; lscpu | grep -E "^CPU\(s\)|NUMA node[0-9]|Thread|Core\(s\)"; numactl -H 2>/dev/null | head -n 12
  lscpu -e=CPU,NODE,CORE,ONLINE 2>/dev/null | sed -n '1p;2p;48,56p'
  echo "== barrier bench (us per dependent ADD node; ne=16384 parallel, ne=2048 tiny-chain eligible)"
  for cfg in "GGML_HBAR=0 GGML_TINY=0" "GGML_HBAR=1 GGML_TINY=0" "GGML_HBAR=2 GGML_TINY=0" "GGML_HBAR=0 GGML_TINY=1" "GGML_HBAR=1 GGML_TINY=1" "GGML_HBAR=2 GGML_TINY=1" "GGML_HBAR=0 GGML_TINY=0" "GGML_HBAR=1 GGML_TINY=0" "GGML_HBAR=2 GGML_TINY=0"; do echo "cfg $cfg"; env $cfg $B/test-sync bench 48 2>&1 | tail -n 3; done
  echo "== 12 threads"; for cfg in "GGML_HBAR=0" "GGML_HBAR=1" "GGML_HBAR=2"; do env $cfg GGML_TINY=0 $B/test-sync bench 12 2>&1 | tail -n 2; done ;;
pairA|pairB)
  if [ "$PART" = pairA ]; then ORDER="c0 c1 c4 c2 c3 c3 c2 c4 c1 c0"; else ORDER="c3 c2 c4 c1 c0 c0 c1 c4 c2 c3"; fi
  echo "== node info"; lscpu | grep -E "^CPU\(s\)"; grep -E "^(MemTotal|MemAvailable|Cached|Mapped)" /proc/meminfo | tr '\n' ' '; echo
  for c in $ORDER; do
    case $c in c0) E="GGML_HBAR=0 GGML_TINY=0 GGML_WPF=0";; c1) E="GGML_HBAR=2 GGML_TINY=0 GGML_WPF=0";; c4) E="GGML_HBAR=1 GGML_TINY=0 GGML_WPF=0";; c2) E="GGML_HBAR=2 GGML_TINY=1 GGML_WPF=0";; c3) E="GGML_HBAR=2 GGML_TINY=1 GGML_WPF=1";; esac
    echo "-- $c  $E"; grep -E "^(MemAvailable|Cached)" /proc/meminfo | tr '\n' ' '; echo
    env $E python3 -c "import resource,subprocess,sys; subprocess.call(sys.argv[1:]); u=resource.getrusage(resource.RUSAGE_CHILDREN); print('majflt=%d minflt=%d' % (u.ru_majflt, u.ru_minflt))" timeout -s KILL 330 $BENCH -p 0 -n 128 -r 3 2>&1 | grep -E "tg128|majflt"
  done ;;
dpair)
  for c in "GGML_HBAR=0 GGML_TINY=0 GGML_WPF=0" "GGML_HBAR=2 GGML_TINY=1 GGML_WPF=1" "GGML_HBAR=0 GGML_TINY=0 GGML_WPF=0"; do
    echo "######## $c"; grep -E "^(MemAvailable|Cached)" /proc/meminfo | tr '\n' ' '; echo
    env $c GGML_OP_PROF=64 timeout -s KILL 400 $BENCH -p 0 -n 128 -r 1 > /dev/null 2> $HOME/sdot-dpair.err
    awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); r=0; for(j=1;j<=c;j++){ if(L[j]=="") continue; if(L[j] ~ /GGML_OP_PROF/ || L[j] ~ /GET_ROWS\[q4_0 ne=128x16/ || L[j] ~ /^op\[/) print L[j]; if(L[j] ~ /roofline/) r=1; if(r) print L[j] }}' $HOME/sdot-dpair.err
  done ;;
specN)
  spec "code d3" "$CODE" --spec-draft-n-max 3
  spec "code d4" "$CODE" --spec-draft-n-max 4
  spec "prose d2" "$PROSE" --spec-draft-n-max 2
  GGML_OP_PROF=40 $S -m $M $PIN -md $MT --spec-type draft-mtp --spec-draft-n-max 3 -p "$(printf "$CODE")" -n 160 --temp 0 --top-k 1 -c 2048 > /dev/null 2> $HOME/sdot-verify-prof.err
  awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++){ if(L[j]=="") continue; if(j<=30 || L[j] ~ /roofline|category|^MUL_MAT|^FLASH|^GATED|^GET_ROWS|^elementwise|^TOTAL/) print L[j]}}' $HOME/sdot-verify-prof.err ;;
specO)
  export GGML_SDOT_PRIV_MAXT=2 GGML_GDN_SVE=0 GGML_HBAR=0 GGML_TINY=0 GGML_WPF=0
  spec "code d3" "$CODE" --spec-draft-n-max 3
  spec "code d4" "$CODE" --spec-draft-n-max 4
  spec "prose d2" "$PROSE" --spec-draft-n-max 2 ;;
tinyB)
  # root cause of the 2-4 us per tiny op on thread 0: a standalone chain of 8 tiny ops (256 or 2048 floats) on thread 0
  # after all 48 threads stream 0..1024 MB (a matmul's weight stream), buffers one per 64 KiB page or packed in one page,
  # cold or warmed by thread 0 just before; then GGML_PMU=3 (L1D/L2D TLB refills, L1I TLB and cache refills) for decode,
  # with thread 0 recorded alone                                                                              expected ~6 min
  clang -O2 -mcpu=a64fx -msve-vector-bits=512 -pthread a64fx/bench/bench-tiny.c -o /tmp/bench-tiny-$$ -lm || { echo "bench-tiny BUILD FAILED"; exit 1; }
  echo "== bench-tiny (48 threads)"; timeout -s KILL 600 /tmp/bench-tiny-$$ 48; rm -f /tmp/bench-tiny-$$
  timeout -s KILL 300 $BENCH -p 64 -n 64 -r 1 > /dev/null 2>&1
  D=/tmp/pmu3-$$; mkdir -p $D
  GGML_PMU=3 GGML_PMU_SKIP=10 GGML_PMU_FILE=$D/pmu3-dec.csv timeout -s KILL 400 $BENCH -p 0 -n 64 -r 1 2>&1 | grep -E "GGML_PMU" | head -n 8
  echo "######## DECODE TLB/ICACHE (GGML_PMU=3)"; [ -s $D/pmu3-dec.csv ] && python3 a64fx/tools/tl-analyze.py pmu $D/pmu3-dec.csv 48
  mkdir -p $HOME/deep-prof && cp $D/*.csv $HOME/deep-prof/; rm -rf $D ;;
pmu2)
  # instruction-cache refills and TLB walks per op (GGML_PMU=2) for decode and prefill: tests whether the 2-4 us of work and post
  # per tiny node is instruction fetch (L1I refills) or page walks (DTLB/ITLB walks after GB-sized weight streams)   expected ~6 min
  timeout -s KILL 300 $BENCH -p 64 -n 64 -r 1 > /dev/null 2>&1
  T=a64fx/tools/tl-analyze.py; D=/tmp/pmu2-$$; mkdir -p $D
  echo "== page sizes: base $(getconf PAGESIZE) B; THP $(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null); hugetlb pools:"; for h in /sys/kernel/mm/hugepages/*; do echo "   $(basename $h) total=$(cat $h/nr_hugepages) free=$(cat $h/free_hugepages)"; done
  GGML_PMU=2 GGML_PMU_SKIP=10 GGML_PMU_FILE=$D/pmu2-dec.csv timeout -s KILL 400 $BENCH -p 0 -n 64 -r 1 2>&1 | grep -E "GGML_PMU" | head -n 8
  echo "######## DECODE ICACHE/TLB"; [ -s $D/pmu2-dec.csv ] && python3 $T pmu $D/pmu2-dec.csv 48
  GGML_PMU=2 GGML_PMU_SKIP=1 GGML_PMU_FILE=$D/pmu2-pp.csv timeout -s KILL 400 $BENCH -p 512 -n 0 -r 2 2>&1 | grep -E "GGML_PMU" | head -n 8
  echo "######## PREFILL ICACHE/TLB"; [ -s $D/pmu2-pp.csv ] && python3 $T pmu $D/pmu2-pp.csv 48
  mkdir -p $HOME/deep-prof && cp $D/*.csv $HOME/deep-prof/; rm -rf $D ;;
opsB)
  echo "== bench-ops, defaults"; timeout -s KILL 300 $B/bench-ops
  echo "== bench-ops, GGML_BINOP_FLAT=0 GGML_EXP_UNROLL=0"; GGML_BINOP_FLAT=0 GGML_EXP_UNROLL=0 timeout -s KILL 300 $B/bench-ops | tail -n +2 ;;
moeT)
  clang -O3 -mcpu=a64fx -msve-vector-bits=512 -pthread a64fx/bench/sdot_q4.c -o /tmp/sdot_q4-$$ -lm || { echo "sdot_q4 BUILD FAILED"; exit 1; }
  echo "== sdot_q4 M=512 K=2048 (one expert's gate or up), 64 weight copies, 48 threads; T = tokens per expert"
  echo "M,K,T,threads,copies,kern,barrier,us_per_op_min,us_per_op_med,GBps,TOPS"
  for k in 8 88; do for T in 8 16 32 64 128 512; do timeout -s KILL 120 /tmp/sdot_q4-$$ 512 2048 $T 48 64 30 $k hier | tail -n 1; done; done
  echo "== same, dense-shaped M=8192 K=2048, 4 copies"
  for k in 8 88; do for T in 16 64 512; do timeout -s KILL 120 /tmp/sdot_q4-$$ 8192 2048 $T 48 4 30 $k hier | tail -n 1; done; done
  rm -f /tmp/sdot_q4-$$ ;;
moeS)
  timeout -s KILL 300 $BENCH -p 64 -n 0 -r 1 > /dev/null 2>&1
  for cfg in "GGML_X=0" "GGML_SDOT_MOE_V2=0"; do echo "-- $cfg"
    env $cfg GGML_SDOT_MOE_STAT=1 timeout -s KILL 400 $BENCH -p 512 -n 0 -r 2 2>&1 | grep -E "MOE_STAT|^   |pp512" | sed 's/ *| */|/g' | cut -c1-220
  done ;;
ppY)
  timeout -s KILL 300 $BENCH -p 64 -n 0 -r 1 > /dev/null 2>&1
  C=$B/bin/llama-completion
  P="The following is a detailed technical comparison of three supercomputers, covering their processors, memory systems, interconnects, cooling, power consumption, programming models and the scientific applications they were designed for. The first machine is"
  OFF="GGML_BINOP_SVE=0 GGML_SDOT_MOE_V2=0"
  for cfg in "GGML_X=0" "$OFF"; do
    env $cfg timeout -s KILL 300 $C -m $M $PIN -lm none -p "$P" -n 32 --temp 0 --top-k 1 -no-cnv 2>/dev/null | md5sum | sed "s/^/greedy md5 $cfg  /"
  done
  for cfg in "GGML_X=0" "$OFF" "GGML_BINOP_SVE=0" "GGML_SDOT_MOE_V2=0" "GGML_SDOT_KM_GATHER=1" "$OFF" "GGML_X=0"; do
    echo "-- $cfg"; env $cfg timeout -s KILL 400 $BENCH -p 512 -n 0 -r 3 2>&1 | grep -E " pp512 " | sed 's/ *| */|/g' | awk -F'|' '{print "   ", $(NF-2), $(NF-1)}'
  done ;;
tgY)
  echo "== node info"; grep -E "^(MemAvailable|Cached)" /proc/meminfo | tr '\n' ' '; echo
  timeout -s KILL 300 $BENCH -p 64 -n 64 -r 1 > /dev/null 2>&1
  runy() { local label=$1 envs=$2; echo "-- $label  $envs"; env $envs python3 -c "import resource,subprocess,sys; subprocess.call(sys.argv[1:]); u=resource.getrusage(resource.RUSAGE_CHILDREN); print('majflt=%d' % u.ru_majflt)" timeout -s KILL 330 $BENCH -p 0 -n 128 -r 3 2>&1 | grep -E "tg128|majflt"; }
  runy default "GGML_X=0"; runy arm "GGML_BINOP_SVE=0"; runy arm "GGML_BINOP_SVE=0"; runy default "GGML_X=0" ;;
ppZ|ppG|ppH|ppK2)
  timeout -s KILL 300 $BENCH -p 64 -n 0 -r 1 > /dev/null 2>&1
  case $PART in ppZ) A="GGML_BINOP_SVE=0";; ppG) A="GGML_SDOT_KM_GATHER=1";; ppH) A="GGML_HC_QUAD=0";; ppK2) A="GGML_SDOT_KM_GATHER=0";; esac
  if [ $PART = ppG ]; then
    C=$B/bin/llama-completion
    P="The following is a detailed technical comparison of three supercomputers, covering their processors, memory systems, interconnects, cooling, power consumption, programming models and the scientific applications they were designed for. The first machine is"
    for cfg in "GGML_X=0" "$A"; do
      env $cfg timeout -s KILL 300 $C -m $M $PIN -lm none -p "$P" -n 32 --temp 0 --top-k 1 -no-cnv 2>/dev/null | md5sum | sed "s/^/greedy md5 $cfg  /"
    done
  fi
  # per-rep samples (llama-bench -o jsonl) and their median: a single collapsed rep (seen: +-33, +-75) no longer moves the arm
  for cfg in "GGML_X=0" "$A" "$A" "GGML_X=0"; do
    echo "-- $cfg"; env $cfg timeout -s KILL 400 $BENCH -p 512 -n 0 -r 5 -o jsonl 2>/dev/null | python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    l = l.strip()
    if not l.startswith('{'): continue
    d = json.loads(l); s = d.get('samples_ts') or []
    if s: print('    pp512 median %.2f  min %.2f  max %.2f  reps %s' % (st.median(s), min(s), max(s), ' '.join('%.1f' % v for v in s)))"
  done ;;
tlP)
  timeout -s KILL 300 $BENCH -p 64 -n 0 -r 1 > /dev/null 2>&1
  D=/tmp/tlp-$$; mkdir -p $D; T=a64fx/tools/tl-analyze.py
  for cfg in "GGML_X=0" "GGML_BINOP_SVE=0"; do
    echo "######## $cfg"
    env $cfg GGML_TL=2 GGML_TL_FILE=$D/tl.csv timeout -s KILL 300 $BENCH -p 512 -n 0 -r 1 2>&1 | grep -E "pp512" | sed 's/ *| */|/g' | cut -c1-160
    python3 $T tl $D/tl.csv | sed -n '/^== timeline/,/^   sync/p;/by op/,/node span histogram/p' | head -n 40
  done
  rm -rf $D ;;
tlG)
  timeout -s KILL 300 $BENCH -p 64 -n 0 -r 1 > /dev/null 2>&1
  D=/tmp/tlg-$$; mkdir -p $D; T=a64fx/tools/tl-analyze.py
  for cfg in "GGML_X=0" "GGML_GDN_NUMA=0"; do
    echo "######## $cfg (graph 4 = third timed pp512)"
    env $cfg GGML_TL=4 GGML_TL_FILE=$D/tl.csv timeout -s KILL 300 $BENCH -p 512 -n 0 -r 3 2>&1 | grep -E "pp512" | sed 's/ *| */|/g' | cut -c1-160
    python3 $T tl $D/tl.csv | sed -n '/^== timeline/p;/GATED_DELTA_NET  /p;/top 20 nodes/,$p' | head -n 12
  done
  rm -rf $D ;;
tlD)
  timeout -s KILL 300 $BENCH -p 64 -n 0 -r 1 > /dev/null 2>&1
  C=$B/bin/llama-completion
  P="The following is a detailed technical comparison of three supercomputers, covering their processors, memory systems, interconnects, cooling, power consumption, programming models and the scientific applications they were designed for. The first machine is"
  for cfg in "GGML_X=0" "GGML_FZ=1"; do
    env $cfg timeout -s KILL 300 $C -m $M $PIN -lm none -p "$P" -n 32 --temp 0 --top-k 1 -no-cnv 2>/dev/null | md5sum | sed "s/^/greedy md5 $cfg  /"
  done
  D=/tmp/tld-$$; mkdir -p $D; T=a64fx/tools/tl-analyze.py
  for cfg in "GGML_X=0" "GGML_FZ=1"; do
    echo "######## $cfg"
    env $cfg GGML_TL=2 GGML_TL_FILE=$D/tl.csv timeout -s KILL 300 $BENCH -p 512 -n 0 -r 1 > /dev/null 2>&1
    python3 $T tl $D/tl.csv | sed -n '/^== timeline/p;/GATED_DELTA_NET  /p;/top 20 nodes/,$p' | head -n 8
  done
  for cfg in "GGML_X=0" "GGML_FZ=1" "GGML_FZ=1" "GGML_X=0"; do
    echo "-- $cfg"; env $cfg timeout -s KILL 400 $BENCH -p 512 -n 0 -r 5 -o jsonl 2>/dev/null | python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    l = l.strip()
    if not l.startswith('{'): continue
    d = json.loads(l); s = d.get('samples_ts') or []
    if s: print('    pp512 median %.2f  min %.2f  max %.2f  reps %s' % (st.median(s), min(s), max(s), ' '.join('%.1f' % v for v in s)))"
  done
  rm -rf $D ;;
tlA)
  timeout -s KILL 300 $BENCH -p 64 -n 0 -r 1 > /dev/null 2>&1
  D=/tmp/tla-$$; mkdir -p $D; T=a64fx/tools/tl-analyze.py
  for cfg in "GGML_X=0" "GGML_HC_QUAD=0" "GGML_SDOT_KM_GATHER=0" "GGML_X=0"; do
    echo "######## $cfg"
    env $cfg GGML_TL=2 GGML_TL_FILE=$D/tl.csv timeout -s KILL 300 $BENCH -p 512 -n 0 -r 1 > /dev/null 2>&1
    python3 $T tl $D/tl.csv | sed -n '/^== timeline/p;/MUL_MAT_ID\[q4_0\]  /p;/DSV4_HC_PRE  /p'
  done
  rm -rf $D ;;
fzQ)
  timeout -s KILL 300 $BENCH -p 64 -n 0 -r 1 > /dev/null 2>&1
  C=$B/bin/llama-completion
  P="The following is a detailed technical comparison of three supercomputers, covering their processors, memory systems, interconnects, cooling, power consumption, programming models and the scientific applications they were designed for. The first machine is"
  cat README.md docs/*.md 2>/dev/null | head -c 400000 > /tmp/ppl-$$.txt
  for cfg in "GGML_X=0" "GGML_FZ=0"; do
    env $cfg timeout -s KILL 300 $C -m $M $PIN -lm none -p "$P" -n 64 --temp 0 --top-k 1 -no-cnv 2>/dev/null | md5sum | sed "s/^/greedy md5 (64 tokens) $cfg  /"
    env $cfg timeout -s KILL 600 $B/bin/llama-perplexity -m $M $PIN -lm none -f /tmp/ppl-$$.txt -c 512 --chunks 32 2>&1 | grep -E "Final estimate" | sed "s/^/ppl $cfg  /"
  done
  rm -f /tmp/ppl-$$.txt ;;
fzT)
  timeout -s KILL 300 $BENCH -p 64 -n 64 -r 1 > /dev/null 2>&1
  for cfg in "GGML_X=0" "GGML_FZ=0" "GGML_FZ=0" "GGML_X=0"; do medrun "$cfg" -p 0 -n 128 -r 5; done ;;
fzP)
  timeout -s KILL 300 $BENCH -p 64 -n 0 -r 1 > /dev/null 2>&1
  for cfg in "GGML_X=0" "GGML_FZ=0" "GGML_FZ=0" "GGML_X=0"; do medrun "$cfg" -p 512 -n 0 -r 5; done ;;
tlF)
  timeout -s KILL 300 $BENCH -p 64 -n 0 -r 1 > /dev/null 2>&1
  D=/tmp/tlf-$$; mkdir -p $D; T=a64fx/tools/tl-analyze.py
  for cfg in "GGML_X=0" "GGML_FZ=0"; do
    env $cfg GGML_TL=2 GGML_TL_FILE=$D/tl-$cfg.csv timeout -s KILL 300 $BENCH -p 512 -n 0 -r 1 > /dev/null 2>&1
  done
  echo "A = defaults (flush-to-zero), B = GGML_FZ=0"; python3 $T tldiff $D/tl-GGML_X=0.csv $D/tl-GGML_FZ=0.csv
  rm -rf $D ;;
aioP)
  timeout -s KILL 300 $BENCH -p 64 -n 0 -r 1 > /dev/null 2>&1
  for cfg in "GGML_X=0" "GGML_GETROWS_AIO=0" "GGML_GETROWS_AIO=0" "GGML_X=0"; do medrun "$cfg" -p 512 -n 0 -r 5; done ;;
aioT|aioT2)
  timeout -s KILL 300 $BENCH -p 64 -n 0 -r 1 > /dev/null 2>&1
  D=/tmp/tla-$$; mkdir -p $D; T=a64fx/tools/tl-analyze.py
  for cfg in "GGML_X=0" "GGML_GETROWS_AIO=0"; do
    env $cfg GGML_TL=2 GGML_TL_FILE=$D/tl-$cfg.csv timeout -s KILL 300 $BENCH -p 512 -n 0 -r 1 > /dev/null 2>&1
  done
  echo "A = defaults (AIO), B = GGML_GETROWS_AIO=0"; python3 $T tldiff $D/tl-GGML_X=0.csv $D/tl-GGML_GETROWS_AIO=0.csv
  rm -rf $D ;;
fzH)
  timeout -s KILL 300 $BENCH -p 64 -n 0 -r 1 > /dev/null 2>&1
  C=$B/bin/llama-completion
  P="The following is a detailed technical comparison of three supercomputers, covering their processors, memory systems, interconnects, cooling, power consumption, programming models and the scientific applications they were designed for. The first machine is"
  cat README.md docs/*.md 2>/dev/null | head -c 400000 > /tmp/ppl-$$.txt
  for cfg in "GGML_X=0" "GGML_FZ=2"; do
    env $cfg timeout -s KILL 300 $C -m $M $PIN -lm none -p "$P" -n 64 --temp 0 --top-k 1 -no-cnv 2>/dev/null | md5sum | sed "s/^/greedy md5 (64 tokens) $cfg  /"
    env $cfg timeout -s KILL 600 $B/bin/llama-perplexity -m $M $PIN -lm none -f /tmp/ppl-$$.txt -c 512 --chunks 32 2>&1 | grep -E "Final estimate" | sed "s/^/ppl $cfg  /"
  done
  rm -f /tmp/ppl-$$.txt
  D=/tmp/fzh-$$; mkdir -p $D; T=a64fx/tools/tl-analyze.py
  for cfg in "GGML_X=0" "GGML_FZ=2"; do
    env $cfg GGML_TL=2 GGML_TL_FILE=$D/tl-$cfg.csv timeout -s KILL 300 $BENCH -p 512 -n 0 -r 1 > /dev/null 2>&1
  done
  echo "A = defaults (FZ), B = GGML_FZ=2 (FZ + FZ16)"; python3 $T tldiff $D/tl-GGML_X=0.csv $D/tl-GGML_FZ=2.csv
  rm -rf $D ;;
fzHT)
  timeout -s KILL 300 $BENCH -p 64 -n 64 -r 1 > /dev/null 2>&1
  for cfg in "GGML_X=0" "GGML_FZ=2" "GGML_FZ=2" "GGML_X=0"; do medrun "$cfg" -p 0 -n 128 -r 5; done ;;
kpeak)
  clang -O3 -mcpu=a64fx -msve-vector-bits=512 -pthread a64fx/bench/sdot_q4.c -o /tmp/sdot_q4-$$ -lm || { echo "sdot_q4 BUILD FAILED"; exit 1; }
  echo "M,K,T,threads,copies,kern,barrier,us_per_op_min,us_per_op_med,GBps,TOPS   (peak: 0.511 TOPS per core, 24.5 per node)"
  for k in 8 88; do
    echo "== kern $k: 1 thread, L1-resident (16 rows x 1024 K = 8 KB of weights)"
    for T in 8 64; do timeout -s KILL 120 /tmp/sdot_q4-$$ 16 1024 $T 1 1 20000 $k none | tail -n 1; done
    echo "== kern $k: 48 threads, one 16-row tile each (L1-resident per thread)"
    for T in 8 64; do timeout -s KILL 120 /tmp/sdot_q4-$$ 768 1024 $T 48 1 5000 $k hier | tail -n 1; done
    echo "== kern $k: 48 threads, M=8192 K=2048, 1 copy (L2-resident per CMG) vs 4 copies (streaming)"
    for c in 1 4; do timeout -s KILL 120 /tmp/sdot_q4-$$ 8192 2048 64 48 $c 30 $k hier | tail -n 1; done
  done
  rm -f /tmp/sdot_q4-$$ ;;
kpeak2)
  clang -O3 -mcpu=a64fx -msve-vector-bits=512 -pthread a64fx/bench/sdot_q4.c -o /tmp/sdot_q4-$$ -lm || { echo "sdot_q4 BUILD FAILED"; exit 1; }
  /tmp/sdot_q4-$$ --check | grep -E "kern=(88|181|241|242|421|222) |FAIL" | grep -c OK | sed 's/^/check OK lines (of 12): /'
  /tmp/sdot_q4-$$ --check | grep FAIL
  echo "M,K,T,threads,copies,kern,barrier,us_per_op_min,us_per_op_med,GBps,TOPS   (peak: 0.511 TOPS per core, 24.5 per node)"
  for k in 88 181 241 242 421 222; do
    echo "== kern $k"
    timeout -s KILL 120 /tmp/sdot_q4-$$ 64 512 64 1 1 5000 $k none | tail -n 1
    timeout -s KILL 120 /tmp/sdot_q4-$$ 3072 512 64 48 1 2000 $k hier | tail -n 1
    timeout -s KILL 120 /tmp/sdot_q4-$$ 8192 2048 64 48 4 30 $k hier | tail -n 1
  done
  rm -f /tmp/sdot_q4-$$ ;;
peak)
  clang -O2 -mcpu=a64fx -msve-vector-bits=512 -pthread a64fx/bench/peak.c -o /tmp/peak-$$ || { echo "peak BUILD FAILED"; exit 1; }
  echo "cpufreq: $(cat /sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq 2>/dev/null) kHz max, $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null) kHz now; lscpu: $(lscpu 2>/dev/null | grep -iE 'MHz|Model name' | tr -s ' ' | tr '\n' ';')"
  for nt in 1 48; do timeout -s KILL 120 /tmp/peak-$$ $nt; done
  rm -f /tmp/peak-$$ ;;
kabl)
  clang -O3 -mcpu=a64fx -msve-vector-bits=512 -pthread a64fx/bench/sdot_q4.c -o /tmp/sdot_q4-$$ -lm || { echo "sdot_q4 BUILD FAILED"; exit 1; }
  echo "M,K,T,threads,copies,kern,barrier,us_per_op_min,us_per_op_med,GBps,TOPS   (SDOT issue ceiling, peak.c: 1.91/cycle at 1.845 GHz = 0.451 TOPS per core)"
  for k in 900 901 902 903 904 905; do
    case $k in 900) n="full";; 901) n="no float epilogue";; 902) n="no 4-bit unpack";; 903) n="no activation broadcasts (24 spills)";; 904) n="no -8*sum init";; 905) n="SDOT skeleton only";; esac
    echo "== $k $n"
    timeout -s KILL 120 /tmp/sdot_q4-$$ 64 512 64 1 1 5000 $k none | tail -n 1
    timeout -s KILL 120 /tmp/sdot_q4-$$ 8192 2048 64 48 4 30 $k hier | tail -n 1
  done
  rm -f /tmp/sdot_q4-$$ ;;
kmem)
  clang -O3 -mcpu=a64fx -msve-vector-bits=512 -pthread a64fx/bench/sdot_q4.c -o /tmp/sdot_q4-$$ -lm || { echo "sdot_q4 BUILD FAILED"; exit 1; }
  /tmp/sdot_q4-$$ --check | grep -E "kern=(3800|2800|4600) " | grep -c OK | sed 's/^/check OK lines (of 6): /'; /tmp/sdot_q4-$$ --check | grep FAIL
  echo "M,K,T,threads,copies,kern,barrier,us_per_op_min,us_per_op_med,GBps,TOPS   (SDOT issue ceiling 0.451 TOPS per core, ~20.9 per node)"
  for k in 88 241 905 3800 2800 4600; do
    echo "== kern $k"
    timeout -s KILL 120 /tmp/sdot_q4-$$ 96 256 48 1 1 20000 $k none | tail -n 1
    timeout -s KILL 120 /tmp/sdot_q4-$$ 9216 2048 48 48 4 30 $k hier | tail -n 1
  done
  rm -f /tmp/sdot_q4-$$ ;;
kasm)
  clang -O3 -mcpu=a64fx -msve-vector-bits=512 -pthread a64fx/bench/sdot_q4.c -o /tmp/sdot_q4-$$ -lm || { echo "sdot_q4 BUILD FAILED"; exit 1; }
  /tmp/sdot_q4-$$ --check | grep -E "kern=3801 "; /tmp/sdot_q4-$$ --check | grep FAIL
  echo "M,K,T,threads,copies,kern,barrier,us_per_op_min,us_per_op_med,GBps,TOPS   (SDOT issue ceiling 0.451 TOPS per core; 3801 instruction-mix bound ~0.30)"
  for k in 88 241 905 3800 3801; do
    echo "== kern $k"
    timeout -s KILL 120 /tmp/sdot_q4-$$ 96 256 48 1 1 20000 $k none | tail -n 1
    timeout -s KILL 120 /tmp/sdot_q4-$$ 9216 2048 48 48 4 30 $k hier | tail -n 1
  done
  rm -f /tmp/sdot_q4-$$ ;;
kasm2)
  clang -O3 -mcpu=a64fx -msve-vector-bits=512 -pthread a64fx/bench/sdot_q4.c -o /tmp/sdot_q4-$$ -lm || { echo "sdot_q4 BUILD FAILED"; exit 1; }
  echo "M,K,T,threads,copies,kern,barrier,us_per_op_min,us_per_op_med,GBps,TOPS   (SDOT issue ceiling 0.451 TOPS per core)"
  for k in 3801 3802 3803 3804 3805 3806 3807 3808; do
    case $k in 3801) n="full (467 instr/block)";; 3802) n="no L1 result ld/st (419)";; 3803) n="no -8*sum init (443)";; 3804) n="no unpack (443)";;
               3805) n="no broadcasts (405)";; 3806) n="all four removed (309)";; 3807) n="no epilogue at all, no result ld/st (333)";; 3808) n="SDOT + weight loads only (223)";; esac
    echo "== $k $n"
    timeout -s KILL 120 /tmp/sdot_q4-$$ 96 256 48 1 1 20000 $k none | tail -n 1
    timeout -s KILL 120 /tmp/sdot_q4-$$ 9216 2048 48 48 4 30 $k hier | tail -n 1
  done
  clang -O2 -mcpu=a64fx -msve-vector-bits=512 -pthread a64fx/bench/peak.c -o /tmp/peak-$$ && { echo "== peak, 1 thread (adds integer MLA and TBL for the Q4_K / IQ4 kernel designs)"; timeout -s KILL 120 /tmp/peak-$$ 1; rm -f /tmp/peak-$$; }
  rm -f /tmp/sdot_q4-$$ ;;
kq4k)
  clang -O3 -mcpu=a64fx -msve-vector-bits=512 -pthread a64fx/bench/sdot_q4k.c -o /tmp/sdot_q4k-$$ -lm || { echo "sdot_q4k BUILD FAILED"; exit 1; }
  clang -O3 -mcpu=a64fx -msve-vector-bits=512 -pthread a64fx/bench/sdot_q4.c -o /tmp/sdot_q4-$$ -lm || { echo "sdot_q4 BUILD FAILED"; exit 1; }
  /tmp/sdot_q4k-$$ --check
  echo "== q4_0 kernels (M,K,T,threads,copies,kern,barrier,us_min,us_med,GBps,TOPS)"
  for k in 88 3801; do
    timeout -s KILL 120 /tmp/sdot_q4-$$ 96 256 48 1 1 20000 $k none | tail -n 1
    timeout -s KILL 120 /tmp/sdot_q4-$$ 9216 2048 48 48 4 30 $k hier | tail -n 1
  done
  echo "== Q4_K kernels (M,K,T,threads,copies,kern,us_min,us_med,TOPS)"
  for k in 4 6; do
    timeout -s KILL 120 /tmp/sdot_q4k-$$ 96 256 48 1 1 20000 $k | tail -n 1
    timeout -s KILL 120 /tmp/sdot_q4k-$$ 9216 2048 48 48 4 30 $k | tail -n 1
  done
  rm -f /tmp/sdot_q4k-$$ /tmp/sdot_q4-$$ ;;
qg64)
  BF=$HOME/models/Qwen4-35B-A3B-BF16.gguf; G=$HOME/models/Qwen4-35B-A3B-Q4_G64.gguf
  [ -s "$BF" ] || { echo "missing $BF: run the convert step on the login node first"; exit 1; }
  if [ ! -s "$G" ]; then
    echo "== quantize BF16 -> Q4_G64 (48 threads)"; t0=$(date +%s)
    timeout -s KILL 5400 $B/bin/llama-quantize "$BF" "$G" Q4_G64 48 > /tmp/qg64-$$.log 2>&1 || { echo "QUANTIZE FAILED"; tail -n 20 /tmp/qg64-$$.log; exit 1; }
    grep -E "model size|quant size|falling back|q4_g64" /tmp/qg64-$$.log | sort | uniq -c | sort -rn | head -n 12; echo "quantize took $(( $(date +%s) - t0 )) s"
  fi
  ls -la "$Q40" "$G" | awk '{print $5/1e9 " GB", $9}'
  C=$B/bin/llama-completion
  P="The following is a detailed technical comparison of three supercomputers, covering their processors, memory systems, interconnects, cooling, power consumption, programming models and the scientific applications they were designed for. The first machine is"
  cat README.md docs/*.md 2>/dev/null | head -c 400000 > /tmp/ppl-$$.txt
  for MM in "$Q40" "$G"; do
    echo "######## $(basename $MM)"
    timeout -s KILL 900 $C -m $MM $PIN -lm none -p "$P" -n 48 --temp 0 --top-k 1 -no-cnv 2>/dev/null | tail -c 400 | tr '\n' ' '; echo
    t0=$(date +%s); timeout -s KILL 3600 $B/bin/llama-perplexity -m $MM $PIN -lm none -f /tmp/ppl-$$.txt -c 512 --chunks 32 2>&1 | grep -E "Final estimate"; echo "perplexity took $(( $(date +%s) - t0 )) s"
  done
  rm -f /tmp/ppl-$$.txt ;;
q40c)
  BF=$HOME/models/Qwen4-35B-A3B-BF16.gguf; Q=$HOME/models/Qwen4-35B-A3B-Q4_0-fromBF16.gguf
  [ -s "$BF" ] || { echo "missing $BF"; exit 1; }
  if [ ! -s "$Q" ]; then
    t0=$(date +%s); timeout -s KILL 3600 $B/bin/llama-quantize "$BF" "$Q" Q4_0 48 > /tmp/q40c-$$.log 2>&1 || { echo "QUANTIZE FAILED"; tail -n 20 /tmp/q40c-$$.log; exit 1; }
    grep -E "model size|quant size" /tmp/q40c-$$.log; echo "quantize took $(( $(date +%s) - t0 )) s"
  fi
  ls -la "$Q" | awk '{print $5/1e9 " GB", $9}'
  cat README.md docs/*.md 2>/dev/null | head -c 400000 > /tmp/ppl-$$.txt
  t0=$(date +%s); timeout -s KILL 1800 $B/bin/llama-perplexity -m $Q $PIN -lm none -f /tmp/ppl-$$.txt -c 512 --chunks 32 2>&1 | grep -E "Final estimate"; echo "perplexity took $(( $(date +%s) - t0 )) s"
  rm -f /tmp/ppl-$$.txt ;;
dsT)
  # where the weights live: SDOT weights are first-touched by the one converting thread (all on one CMG's HBM stack?).
  # MoE sublayer bench under first touch, GGML_SDOT_NUMA_MOVE=1 (each tile quarter on the CMG that computes it), interleave;
  # persistent pass with tile ownership (default) and expert ownership                                              ~10 min
  run() { local nm=$1; shift; echo "== $nm"; env "$@" GGML_SDOT_NUMA_CHECK=1 timeout -s KILL 900 $PRE $B/bench-moe-persist 8 400 48 2>&1 | grep -E "^graph|^persistent \(|SDOT_NUMA +group|local fraction|FAIL" | sed 's/^/   /'; }
  PRE=""; run "first touch (default)"
  PRE=""; run "GGML_SDOT_NUMA_MOVE=1, tile ownership" GGML_SDOT_NUMA_MOVE=1
  PRE=""; run "GGML_SDOT_NUMA_MOVE=1, expert ownership" GGML_SDOT_NUMA_MOVE=1 GGML_MOE_OWN=expert
  if command -v numactl > /dev/null; then PRE="numactl --interleave=all"; run "numactl --interleave=all, tile ownership"; else echo "== numactl not installed"; fi
  echo "== NUMA nodes on this node: $(ls -d /sys/devices/system/node/node* 2>/dev/null | wc -l); node0-3 MemTotal: $(grep -h MemTotal /sys/devices/system/node/node[0-3]/meminfo 2>/dev/null | awk '{printf "%s ", $4}')kB" ;;
dsU)
  # the model under GGML_SDOT_NUMA_MOVE=1: where its weights live by default and with each tile quarter moved to its CMG;
  # tg128 / pp512 mirrored                                                                                          ~12 min
  medu() { python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    l = l.strip()
    if not l.startswith('{'): continue
    d = json.loads(l); s = d.get('samples_ts') or []
    t = 'pp%d' % d['n_prompt'] if d.get('n_prompt') else 'tg%d' % d.get('n_gen', 0)
    if s: print('    %s median %8.2f  min %8.2f  max %8.2f tok/s' % (t, st.median(s), min(s), max(s)))"; }
  echo "== placement of the model's SDOT weights, first touch (default)"
  GGML_SDOT_NUMA_CHECK=1 timeout -s KILL 900 $BENCH -p 8 -n 0 -r 1 2>&1 | grep -E "SDOT_NUMA +group|local fraction" | sed 's/^/   /'
  echo "== placement with GGML_SDOT_NUMA_MOVE=1"
  GGML_SDOT_NUMA_MOVE=1 GGML_SDOT_NUMA_CHECK=1 timeout -s KILL 900 $BENCH -p 8 -n 0 -r 1 2>&1 | grep -E "SDOT_NUMA +group|local fraction" | sed 's/^/   /'
  echo "== tg128 / pp512, 3 reps, mirrored"
  for x in move off off move; do echo "-- $x"; if [ $x = move ]; then E="GGML_SDOT_NUMA_MOVE=1"; else E=""; fi
    env $E timeout -s KILL 900 $BENCH -p 512 -n 128 -r 3 -o jsonl 2>/dev/null | medu; done ;;
dsV)
  # persistent MoE sublayer: where the time goes. Per-phase time per call (mean/min/max over threads), GGML_MOE_PROF=1.
  # 36 and 24 threads both spread (9 / 6 per CMG, every HBM stack) and packed (cpus 0..n-1: fewer CMGs, kernel groups
  # sharing a CMG; dsS's 24-thread 195 us was packed on CMGs 0-1). 46 (not a multiple of 4: one group of 46, cpus 0-45,
  # cores 46-47 left to the OS) and 44 (11 per CMG, one core per CMG left). Then 48 unprofiled for the marks' overhead ~14 min
  for cfg in "48 spread" "46 packed" "44 spread" "36 spread" "36 packed" "24 spread" "24 packed" "12 spread"; do set -- $cfg; echo "== $1 threads, $2, profiled"
    BMP_PIN=$2 GGML_SDOT_NUMA_MOVE=1 GGML_MOE_PROF=1 timeout -s KILL 600 $B/bench-moe-persist 8 400 $1 2>&1 | grep -vE "^setup|^bytes|^batch|affinity|ALL OK" | sed 's/^/   /'; done
  echo "== 48 threads, unprofiled"
  GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $B/bench-moe-persist 8 400 48 2>&1 | grep -E "^graph|^persistent \(|FAIL" | sed 's/^/   /' ;;
dsW)
  # the model at 36 threads: 9 per CMG (spread cpumask, all 4 HBM stacks) vs packed on CMGs 0-2, vs 48 and 24 spread;
  # tg128 / pp512, 3 reps, mirrored order, weights moved to their CMG                                               ~12 min
  medw() { python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    l = l.strip()
    if not l.startswith('{'): continue
    d = json.loads(l); s = d.get('samples_ts') or []
    t = 'pp%d' % d['n_prompt'] if d.get('n_prompt') else 'tg%d' % d.get('n_gen', 0)
    if s: print('    %s median %8.2f  min %8.2f  max %8.2f tok/s' % (t, st.median(s), min(s), max(s)))"; }
  BW="$B/bin/llama-bench -m $M -fa 1 -lzm auto --repack 1 --cpu-strict 1 --poll 100 -lm none"
  for cfg in "48 0xFFFFFFFFFFFF" "36 0x1FF1FF1FF1FF" "36 0x000FFFFFFFFF" "24 0x03F03F03F03F" \
             "24 0x03F03F03F03F" "36 0x000FFFFFFFFF" "36 0x1FF1FF1FF1FF" "48 0xFFFFFFFFFFFF"; do set -- $cfg
    echo "-- -t $1 -C $2"; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BW -t $1 -C $2 -p 512 -n 128 -r 3 -o jsonl 2>/dev/null | medw; done ;;
dsX)
  # the model with cores left to the OS: -t 46 (cpus 0-45; not a multiple of 4, so the SDOT kernels run as one group of 46)
  # and -t 44 (11 per CMG, 4 groups), vs 48; tg128 / pp512, 3 reps, mirrored order, weights moved to their CMG     ~9 min
  medx() { python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    l = l.strip()
    if not l.startswith('{'): continue
    d = json.loads(l); s = d.get('samples_ts') or []
    t = 'pp%d' % d['n_prompt'] if d.get('n_prompt') else 'tg%d' % d.get('n_gen', 0)
    if s: print('    %s median %8.2f  min %8.2f  max %8.2f tok/s' % (t, st.median(s), min(s), max(s)))"; }
  BX="$B/bin/llama-bench -m $M -fa 1 -lzm auto --repack 1 --cpu-strict 1 --poll 100 -lm none"
  for cfg in "48 0xFFFFFFFFFFFF" "46 0x3FFFFFFFFFFF" "44 0x7FF7FF7FF7FF" "44 0x7FF7FF7FF7FF" "46 0x3FFFFFFFFFFF" "48 0xFFFFFFFFFFFF"; do
    set -- $cfg; echo "-- -t $1 -C $2"; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BX -t $1 -C $2 -p 512 -n 128 -r 3 -o jsonl 2>/dev/null | medx; done ;;
dsY)
  # why syncs cost 100-200 us at 11-12 threads per CMG but 5-10 us at 9 (dsV): per-call distribution (rare long calls =
  # a participant preempted while the others spin), context switches per thread, interrupts per cpu during each run,
  # and what else runs on the node. 36 / 40 / 44 / 48 spread, 48 twice                                            ~9 min
  echo "== kernel cmdline: $(cat /proc/cmdline)"
  echo "== nohz_full: $(cat /sys/devices/system/cpu/nohz_full 2>/dev/null)  isolated: $(cat /sys/devices/system/cpu/isolated 2>/dev/null)  default irq affinity: $(cat /proc/irq/default_smp_affinity 2>/dev/null)"
  echo "== busiest other tasks (psr = cpu):"; ps -eLo psr,pcpu,cls,rtprio,comm --sort=-pcpu | head -n 12 | sed 's/^/   /'
  irqs() { python3 -c "
import sys
rows = open('/proc/interrupts').read().split('\n'); n = len(rows[0].split()); s = [0] * n
for r in rows[1:]:
    f = r.split()
    for i in range(n):
        if i + 1 < len(f) and f[i + 1].isdigit(): s[i] += int(f[i + 1])
print(' '.join(map(str, s)))"; }
  irqd() { python3 -c "
import sys
a = list(map(int, sys.argv[1].split())); b = list(map(int, sys.argv[2].split())); d = [y - x for x, y in zip(a, b)]
print('   interrupts during the run: total %d; per CMG %s; top cpus %s' % (sum(d), [sum(d[12*g:12*g+12]) for g in range(4)],
      ', '.join('%d:%d' % (i, d[i]) for i in sorted(range(len(d)), key=lambda i: -d[i])[:6])))" "$1" "$2"; }
  for n in 36 40 44 48 48; do echo "== $n threads, spread, profiled"; i0=$(irqs)
    GGML_SDOT_NUMA_MOVE=1 GGML_MOE_PROF=1 timeout -s KILL 600 $B/bench-moe-persist 8 2000 $n 2>&1 | grep -E "pinning|per call|over 2x|context|^graph|^persistent \(|wait_all|FAIL" | sed 's/^/   /'
    irqd "$i0" "$(irqs)"; done ;;
dsZ)
  # the rare multi-ms calls (dsY: 0.5% of calls take 18-60 ms and are 37-57% of all time; the median call is 69 us at 48
  # threads): NUMA balancing hinting faults or scheduler preemption? Node settings, vmstat NUMA/THP counters and page faults
  # per run; 48 threads with move_pages (default) vs mbind (pages under an explicit policy are not scanned by NUMA
  # balancing) vs mbind under SCHED_FIFO if allowed; both twice, mirrored                                           ~9 min
  for f in kernel/numa_balancing kernel/numa_balancing_scan_period_min_ms kernel/numa_balancing_scan_delay_ms kernel/sched_min_granularity_ns kernel/sched_wakeup_granularity_ns kernel/sched_rt_runtime_us; do
    echo "== /proc/sys/$f: $(cat /proc/sys/$f 2>/dev/null)"; done
  echo "== THP: enabled $(cat /sys/kernel/mm/transparent_hugepage/enabled) defrag $(cat /sys/kernel/mm/transparent_hugepage/defrag) khugepaged defrag $(cat /sys/kernel/mm/transparent_hugepage/khugepaged/defrag)"
  echo "== hugepages: $(grep -E 'HugePages_(Total|Free)|Hugepagesize' /proc/meminfo | tr -s ' ' | tr '\n' ' ')"
  echo "== HZ: $(grep -E '^CONFIG_HZ=|^CONFIG_NO_HZ|^CONFIG_PREEMPT' /boot/config-$(uname -r) 2>/dev/null | tr '\n' ' ')  rtprio limit: $(ulimit -r)"
  vm() { grep -E '^(numa_hint_faults|numa_hint_faults_local|numa_pages_migrated|numa_pte_updates|pgmigrate_success|thp_fault_alloc|thp_collapse_alloc|compact_stall|pgfault) ' /proc/vmstat | awk '{print $1"="$2}' | tr '\n' ' '; }
  vmd() { python3 -c "
import sys
a = dict(x.split('=') for x in sys.argv[1].split()); b = dict(x.split('=') for x in sys.argv[2].split())
print('   vmstat during the run: ' + '  '.join('%s %d' % (k, int(b[k]) - int(a[k])) for k in a if int(b[k]) != int(a[k])))" "$1" "$2"; }
  FIFO=""; if chrt -f 1 true 2>/dev/null; then FIFO="chrt -f 1"; echo "== SCHED_FIFO allowed"; else echo "== SCHED_FIFO not allowed (chrt -f 1 failed)"; fi
  one() { local nm=$1; shift; echo "== $nm"; v0=$(vm)
    env "$@" GGML_MOE_PROF=1 timeout -s KILL 600 $PRE $B/bench-moe-persist 8 2000 48 2>&1 | grep -E "per call|over 2x|context|page faults|^graph|^persistent \(|SDOT_NUMA mbind|FAIL" | sed 's/^/   /'
    vmd "$v0" "$(vm)"; }
  PRE=""; one "48, move_pages" GGML_SDOT_NUMA_MOVE=1
  PRE=""; one "48, mbind" GGML_SDOT_NUMA_BIND=1
  if [ -n "$FIFO" ]; then PRE="$FIFO"; one "48, mbind, SCHED_FIFO 1" GGML_SDOT_NUMA_BIND=1; fi
  PRE=""; one "48, mbind" GGML_SDOT_NUMA_BIND=1
  PRE=""; one "48, move_pages" GGML_SDOT_NUMA_MOVE=1 ;;
dsAA)
  # the multi-ms calls: the graph's barriers sched_yield() every 4096 spins and had no long calls (dsZ), the persistent
  # engine's did not yield and lost 55% of its time to 0.5% of calls. GGML_HBAR_YIELD sets both: 0 (neither yields; the
  # graph should now show long calls too), 4096 (default), 256, 64; 48 threads, mirrored                            ~9 min
  for y in 0 4096 256 64 4096 0; do echo "== 48 threads, GGML_HBAR_YIELD=$y"
    GGML_HBAR_YIELD=$y GGML_SDOT_NUMA_MOVE=1 GGML_MOE_PROF=1 timeout -s KILL 600 $B/bench-moe-persist 8 2000 48 2>&1 | grep -E "per call|over 2x|context|^graph \(|^persistent \(|FAIL" | sed 's/^/   /'; done ;;
dsAB)
  # dsAA: the graph never had long calls, even without sched_yield, and the persistent pass had them on n-1 threads: its extra
  # std::threads shared cores 1..47 with the OpenMP workers spinning forever (OMP_WAIT_POLICY=active), time-sliced at 10 ms.
  # Now the persistent pass runs on the OpenMP team, as it will in the model. Team (default) vs new std::threads; YIELD 4096
  # and 0 on the team; 48, 44, 36 threads                                                                          ~11 min
  for cfg in "48 0 4096" "48 1 4096" "48 0 0" "44 0 4096" "36 0 4096" "48 0 4096"; do set -- $cfg
    echo "== $1 threads, BMP_STD_THREADS=$2, GGML_HBAR_YIELD=$3"
    BMP_STD_THREADS=$2 GGML_HBAR_YIELD=$3 GGML_SDOT_NUMA_MOVE=1 GGML_MOE_PROF=1 timeout -s KILL 600 $B/bench-moe-persist 8 2000 $1 2>&1 | grep -E "pinning|pass on|per call|over 2x|context|^graph \(|^persistent \(|wait_all|FAIL" | sed 's/^/   /'; done ;;
dsAC)
  # the engine as a graph node: bench (op node on the graph's pool, separate and merged gate/up), then the model at decode
  # (-ub 1, every token a one-token ubatch): KL divergence of the engine against the graph, next to a rounding-only change
  # (libm sigmoid); LLAMA_MOE_ENGINE_DEBUG shows whether the model's layers take the engine                        ~10 min
  for m in 0 1; do echo "== bench, 48 threads, BMP_MERGED=$m"
    BMP_MERGED=$m GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $B/bench-moe-persist 8 2000 48 2>&1 | grep -E "engine op|^graph \(|^persistent \(|FAIL" | sed 's/^/   /'; done
  D=/tmp/dsac-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 -ub 1 --chunks 3"
  LLAMA_MOE_ENGINE=0 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld 2>&1 | grep -E "Final estimate" | sed 's/.*Final/== base (graph MoE, -ub 1): Final/'
  kl() { local nm=$1; shift; echo "-- $nm"; env "$@" timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence 2>&1 | grep -E "build_moe_engine|Mean +PPL\(Q\)/PPL|Mean +KLD|Same top p" | sed 's/  */ /g; s/^/     /'; }
  kl "rounding only: libm sigmoid (graph MoE)" LLAMA_MOE_ENGINE=0 GGML_UNARY_FLAT=0
  kl "MoE engine node"                          LLAMA_MOE_ENGINE_DEBUG=1
  rm -rf $D ;;
dsAD)
  # decode speed with the MoE engine node vs the graph MoE: tg128 / pp512 (prefill never takes the engine), 3 reps, mirrored;
  # weights moved to their CMG                                                                                       ~8 min
  medd() { python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    l = l.strip()
    if not l.startswith('{'): continue
    d = json.loads(l); s = d.get('samples_ts') or []
    t = 'pp%d' % d['n_prompt'] if d.get('n_prompt') else 'tg%d' % d.get('n_gen', 0)
    if s: print('    %s median %8.2f  min %8.2f  max %8.2f tok/s' % (t, st.median(s), min(s), max(s)))"; }
  for e in 1 0 0 1; do echo "-- LLAMA_MOE_ENGINE=$e"
    LLAMA_MOE_ENGINE=$e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 512 -n 128 -r 3 -o jsonl 2>/dev/null | medd; done
  echo "-- LLAMA_MOE_ENGINE=1, GGML_OP_PROF (decode ops by time)"
  LLAMA_MOE_ENGINE=1 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=1 timeout -s KILL 900 $BENCH -p 0 -n 32 -r 1 2>&1 | grep -A 16 "=== GGML_OP_PROF" | head -n 18 | cut -c1-140 | sed 's/^/   /' ;;
dsAE)
  # dsAD: tg128 unchanged with the engine node (62.95/63.53 vs 62.91/63.03) although the engine is 2.9x the bench graph.
  # Where decode time goes, engine on vs off: GGML_OP_PROF over graphs 21-100 of tg128 (thread 0: compute and barrier wait
  # per op, per decode graph wall and host gap); MUL_MAT_ID tg entries should move into CUSTOM[...,tg]               ~6 min
  for e in 1 0; do echo "== LLAMA_MOE_ENGINE=$e: decode op profile (graphs 21-100)"
    LLAMA_MOE_ENGINE=$e GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=100 GGML_OP_PROF_SKIP=20 timeout -s KILL 900 $BENCH -p 0 -n 128 -r 1 2>&1 | \
      awk '/=== GGML_OP_PROF/{f=1} f' | head -n 40 | cut -c1-150 | sed 's/^/   /'; done ;;
dsAF)
  # outlier fixes and stage 2, unit level: decode flash attention (KV split by rows, 4-row QK blocks) correctness + time per call
  # (GGML_SDOT_FA_ROWS=64 = the old 64-row tile split); the hc mix op vs the 6-node graph it replaces, correctness + time  ~6 min
  echo "== test-fa decode cases (all thread counts): $(FA_ONLY_SMALL=1 timeout -s KILL 600 $B/test-fa 2>&1 | grep -cE ' OK$') OK, $(FA_ONLY_SMALL=1 timeout -s KILL 600 $B/test-fa 2>&1 | grep -E 'FAIL' | head -n 3)"
  for r in 8 64; do echo "== decode FA time per call, GGML_SDOT_FA_ROWS=$r (one-node graph, includes its launch)"
    GGML_SDOT_FA_ROWS=$r FA_BENCH_REPS=2000 FA_ONLY_SMALL=1 timeout -s KILL 600 $B/test-fa 2>&1 | grep -E "FA_BENCH.*nth=48" | grep -E "N=1 " | sed 's/^/   /'; done
  echo "== test-hcmix (48 threads timed)"; HCMIX_BENCH=4000 timeout -s KILL 600 $B/test-hcmix 2>&1 | sed 's/^/   /' ;;
dsAG)
  # model at decode (-ub 1): KL divergence of each new path against all of them off, next to a rounding-only change     ~14 min
  D=/tmp/dsag-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  OFFN="LLAMA_MOE_ENGINE=0 LLAMA_HC_ENGINE=0 GGML_SDOT_FA_ROWS=64 GGML_ROWS_PREFETCH_DECODE=0"
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 -ub 1 --chunks 3"
  env $OFFN timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld 2>&1 | grep -E "Final estimate" | sed 's/.*Final/== base (all new paths off, -ub 1): Final/'
  kl() { local nm=$1; shift; echo "-- $nm"; env "$@" timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence 2>&1 | grep -E "Mean +PPL\(Q\)/PPL|Mean +KLD|Same top p" | sed 's/  */ /g; s/^/     /'; }
  kl "rounding only: libm sigmoid"   $OFFN GGML_UNARY_FLAT=0
  kl "hc mix engine only"            LLAMA_MOE_ENGINE=0 GGML_SDOT_FA_ROWS=64 GGML_ROWS_PREFETCH_DECODE=0
  kl "FA row split only"             LLAMA_MOE_ENGINE=0 LLAMA_HC_ENGINE=0 GGML_ROWS_PREFETCH_DECODE=0
  kl "all on (defaults)"             LLAMA_MOE_ENGINE_DEBUG=1
  rm -rf $D ;;
dsAH)
  # decode speed: all new paths on (defaults) vs off, tg128 / pp512 mirrored; then decode op profile and host-side breakdown
  # (LLAMA_DECODE_PROF) with all on; then the bf16 2048x128 outlier with stream-K off (GGML_SPLITK=0)                 ~14 min
  medh() { python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    l = l.strip()
    if not l.startswith('{'): continue
    d = json.loads(l); s = d.get('samples_ts') or []
    t = 'pp%d' % d['n_prompt'] if d.get('n_prompt') else 'tg%d' % d.get('n_gen', 0)
    if s: print('    %s median %8.2f  min %8.2f  max %8.2f tok/s' % (t, st.median(s), min(s), max(s)))"; }
  OFFN="LLAMA_MOE_ENGINE=0 LLAMA_HC_ENGINE=0 GGML_SDOT_FA_ROWS=64 GGML_ROWS_PREFETCH_DECODE=0"
  for x in on off off on; do echo "-- $x"; if [ $x = on ]; then E="GGML_SDOT_NUMA_MOVE=1"; else E="GGML_SDOT_NUMA_MOVE=1 $OFFN"; fi
    env $E timeout -s KILL 900 $BENCH -p 512 -n 128 -r 3 -o jsonl 2>/dev/null | medh; done
  echo "== all on: decode op profile (graphs 21-100) and host breakdown"
  F=/tmp/dsah-$$.txt; GGML_SDOT_NUMA_MOVE=1 LLAMA_DECODE_PROF=1 GGML_OP_PROF=100 GGML_OP_PROF_SKIP=20 timeout -s KILL 900 $BENCH -p 0 -n 128 -r 1 > $F 2>&1
  grep -E "LLAMA_DECODE_PROF" $F | cut -c1-220 | sed 's/^/   /'; awk '/=== GGML_OP_PROF/{f=1} f' $F | head -n 40 | cut -c1-150 | sed 's/^/   /'; rm -f $F
  echo "== GGML_SPLITK=0: the bf16 entries"
  GGML_SPLITK=0 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=100 GGML_OP_PROF_SKIP=20 timeout -s KILL 900 $BENCH -p 0 -n 128 -r 1 2>&1 | grep -E "per decode graph|bf16" | head -n 4 | cut -c1-150 | sed 's/^/   /' ;;
dsAI)
  # unit level: GDN fusions (gates, q/k L2, gated norm) vs their graph chains; the one-sync hc mix op (correctness + time);
  # the MoE engine with h quantized once per CMG (GGML_MOE_QSPLIT=1, default) vs per thread                         ~7 min
  echo "== test-gdnfuse"; timeout -s KILL 300 $B/test-gdnfuse 2>&1 | sed 's/^/   /'
  echo "== test-hcmix"; HCMIX_BENCH=4000 timeout -s KILL 600 $B/test-hcmix 2>&1 | grep -E "nth=48|ALL|FAIL" | sed 's/^/   /'
  for q in 1 0 1; do echo "== MoE bench, 48 threads, GGML_MOE_QSPLIT=$q"
    GGML_MOE_QSPLIT=$q GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $B/bench-moe-persist 8 2000 48 2>&1 | grep -E "engine op node|^persistent \(|FAIL" | sed 's/^/   /'; done ;;
dsAJ)
  # model at decode (-ub 1): KLD of the GDN fusions alone and of everything on, against everything new off             ~10 min
  D=/tmp/dsaj-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  OFFN="LLAMA_MOE_ENGINE=0 LLAMA_HC_ENGINE=0 LLAMA_GDN_FUSE=0 GGML_SDOT_FA_ROWS=64 GGML_ROWS_PREFETCH_DECODE=0"
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 -ub 1 --chunks 3"
  env $OFFN timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld 2>&1 | grep -E "Final estimate" | sed 's/.*Final/== base (all new paths off, -ub 1): Final/'
  kl() { local nm=$1; shift; echo "-- $nm"; env "$@" timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence 2>&1 | grep -E "Mean +PPL\(Q\)/PPL|Mean +KLD|Same top p" | sed 's/  */ /g; s/^/     /'; }
  kl "GDN fusions only"  LLAMA_MOE_ENGINE=0 LLAMA_HC_ENGINE=0 GGML_SDOT_FA_ROWS=64 GGML_ROWS_PREFETCH_DECODE=0
  kl "all on (defaults)" GGML_CPLAN_CACHE=1
  rm -rf $D ;;
dsAK)
  # decode speed, everything on (defaults) vs everything new off, tg128 / pp512 mirrored; then (all on) the plan cache and
  # scheduler numbers, the host breakdown, the decode op profile, and the PLE read-ahead's own timing                 ~15 min
  medk() { python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    l = l.strip()
    if not l.startswith('{'): continue
    d = json.loads(l); s = d.get('samples_ts') or []
    t = 'pp%d' % d['n_prompt'] if d.get('n_prompt') else 'tg%d' % d.get('n_gen', 0)
    if s: print('    %s median %8.2f  min %8.2f  max %8.2f tok/s' % (t, st.median(s), min(s), max(s)))"; }
  OFFN="LLAMA_MOE_ENGINE=0 LLAMA_HC_ENGINE=0 LLAMA_GDN_FUSE=0 GGML_SDOT_FA_ROWS=64 GGML_ROWS_PREFETCH_DECODE=0 GGML_CPLAN_CACHE=0 GGML_MOE_QSPLIT=0"
  for x in on off off on; do echo "-- $x"; if [ $x = on ]; then E="GGML_SDOT_NUMA_MOVE=1"; else E="GGML_SDOT_NUMA_MOVE=1 $OFFN"; fi
    env $E timeout -s KILL 900 $BENCH -p 512 -n 128 -r 3 -o jsonl 2>/dev/null | medk; done
  echo "-- on, GGML_CPLAN_CACHE=0 (plan cache alone)"
  GGML_SDOT_NUMA_MOVE=1 GGML_CPLAN_CACHE=0 timeout -s KILL 900 $BENCH -p 0 -n 128 -r 3 -o jsonl 2>/dev/null | medk
  echo "== all on: plan, scheduler, host breakdown, decode op profile (graphs 21-100)"
  F=/tmp/dsak-$$.txt; GGML_SDOT_NUMA_MOVE=1 GGML_CPU_PLAN_PROF=1 LLAMA_DECODE_PROF=1 GGML_OP_PROF=100 GGML_OP_PROF_SKIP=20 timeout -s KILL 900 $BENCH -p 0 -n 128 -r 1 > $F 2>&1
  grep -E "GGML_CPU_PLAN_PROF|LLAMA_DECODE_PROF" $F | cut -c1-220 | sed 's/^/   /'; awk '/=== GGML_OP_PROF/{f=1} f' $F | head -n 34 | cut -c1-150 | sed 's/^/   /'; rm -f $F
  echo "== PLE read-ahead timing (GGML_ROWS_PREFETCH_DEBUG, decode)"
  GGML_SDOT_NUMA_MOVE=1 GGML_ROWS_PREFETCH_DEBUG=1 timeout -s KILL 900 $BENCH -p 0 -n 32 -r 1 2>&1 | grep -E "rows prefetch" | tail -n 5 | sed 's/^/   /'
  echo "   (lines seen: $(GGML_SDOT_NUMA_MOVE=1 GGML_ROWS_PREFETCH_DEBUG=1 timeout -s KILL 900 $BENCH -p 0 -n 32 -r 1 2>&1 | grep -c 'rows prefetch'))" ;;
dsAL)
  # decode: why the GDN fusions did not take (dsAK profile still had SOFTPLUS / RMS_NORM 128x16 / SIGMOID 128x32), the cheaper
  # plan-cache check (snapshot compare instead of a chained hash), tg128 mirrored with the GDN fusions on vs off      ~10 min
  medl() { python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    l = l.strip()
    if not l.startswith('{'): continue
    d = json.loads(l); s = d.get('samples_ts') or []
    t = 'pp%d' % d['n_prompt'] if d.get('n_prompt') else 'tg%d' % d.get('n_gen', 0)
    if s: print('    %s median %8.2f  min %8.2f  max %8.2f tok/s' % (t, st.median(s), min(s), max(s)))"; }
  echo "== debug lines (decode build)"; GGML_SDOT_NUMA_MOVE=1 LLAMA_MOE_ENGINE_DEBUG=1 GGML_CPU_PLAN_PROF=1 timeout -s KILL 900 $BENCH -p 0 -n 16 -r 1 2>&1 | grep -E "GDN fusion|build_moe_engine|hc mix engine|GGML_CPU_PLAN_PROF" | sort | uniq -c | sort -rn | head -n 12 | cut -c1-230 | sed 's/^/   /'
  for x in 1 0 0 1; do echo "-- LLAMA_GDN_FUSE=$x"; LLAMA_GDN_FUSE=$x GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 0 -n 128 -r 3 -o jsonl 2>/dev/null | medl; done
  echo "== decode ops still present (graphs 21-100): SOFTPLUS / RMS_NORM / SIGMOID / CUSTOM"
  GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=100 GGML_OP_PROF_SKIP=20 timeout -s KILL 900 $BENCH -p 0 -n 128 -r 1 2>&1 | grep -E "per decode graph|SOFTPLUS|RMS_NORM|SIGMOID|CUSTOM|SCALE" | cut -c1-150 | sed 's/^/   /' ;;
dsPA)
  # prefill track: the kernel's own ceiling on L1-resident data (bench-kern: kern_g and its loop with the 4-bit unpack and the
  # per-32-block float epilogue switched on/off; 1 thread and 48), then where pp512 time goes now (op profile)       ~6 min
  timeout -s KILL 600 $B/bench-kern 48 64 200000 2>&1 | sed 's/^/   /'
  echo "== pp512 op profile (graphs 2-3)"
  GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=3 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 512 -n 0 -r 2 2>&1 | awk '/=== GGML_OP_PROF/{f=1} f' | head -n 30 | cut -c1-150 | sed 's/^/   /' ;;
dsAM)
  # decode: GDN fusions with the host-buffer device fallback (dsAL: "no device for the weight's buffer type") - debug lines, KLD
  # at -ub 1 vs off, tg128 mirrored; MoE down expert-outer (one stream per expert per thread) vs tile-outer in the bench  ~15 min
  medm() { python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    l = l.strip()
    if not l.startswith('{'): continue
    d = json.loads(l); s = d.get('samples_ts') or []
    t = 'pp%d' % d['n_prompt'] if d.get('n_prompt') else 'tg%d' % d.get('n_gen', 0)
    if s: print('    %s median %8.2f  min %8.2f  max %8.2f tok/s' % (t, st.median(s), min(s), max(s)))"; }
  echo "== debug lines"; GGML_SDOT_NUMA_MOVE=1 LLAMA_MOE_ENGINE_DEBUG=1 timeout -s KILL 900 $BENCH -p 0 -n 8 -r 1 2>&1 | grep -E "GDN fusion|build_moe_engine" | sort | uniq -c | head -n 6 | cut -c1-200 | sed 's/^/   /'
  for e in 1 0 1; do echo "== MoE bench, GGML_MOE_EOUTER=$e"; GGML_MOE_EOUTER=$e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $B/bench-moe-persist 8 2000 48 2>&1 | grep -E "engine op node|^persistent \(|FAIL" | sed 's/^/   /'; done
  for x in 1 0 0 1; do echo "-- LLAMA_GDN_FUSE=$x"; LLAMA_GDN_FUSE=$x GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 0 -n 128 -r 3 -o jsonl 2>/dev/null | medm; done
  echo "== decode ops (graphs 21-100), GDN fusions on"; GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=100 GGML_OP_PROF_SKIP=20 timeout -s KILL 900 $BENCH -p 0 -n 128 -r 1 2>&1 | grep -E "per decode graph|SOFTPLUS|RMS_NORM\[f32 ne=128|SIGMOID\[ne=128|CUSTOM" | cut -c1-150 | sed 's/^/   /'
  D=/tmp/dsam-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 -ub 1 --chunks 3"
  LLAMA_GDN_FUSE=0 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld 2>&1 | grep -E "Final estimate" | sed 's/.*Final/== base (GDN fusions off, -ub 1): Final/'
  echo "-- GDN fusions on"; timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence 2>&1 | grep -E "Mean +PPL\(Q\)/PPL|Mean +KLD|Same top p" | sed 's/  */ /g; s/^/     /'
  rm -rf $D ;;
dsPB)
  # prefill track: kernel issue mix again with normal activation scales (dsPA's records held subnormal / NaN floats)  ~3 min
  timeout -s KILL 600 $B/bench-kern 48 64 200000 2>&1 | sed 's/^/   /' ;;
dsSA)
  # speculative decoding groundwork: (1) cost of one k-token pass (k = 1..16, at context depth 256) vs a 1-token pass: the price
  # of verifying k-1 drafted tokens; k=1 takes the decode engines, k>1 the general graph path. (2) the model's own MTP head:
  # acceptance and end-to-end speed at draft 1..4 on code and prose (greedy), all current decode paths on              ~10 min
  echo "== k-token passes (llama-bench -p k -d 256), ms per pass and relative to k=1"
  GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 1,2,3,4,6,8,12,16 -n 0 -d 256 -r 10 -o jsonl 2>/dev/null | python3 -c "
import sys, json, statistics as st
rows = []
for l in sys.stdin:
    l = l.strip()
    if not l.startswith('{'): continue
    d = json.loads(l); s = d.get('samples_ts') or []
    if s and d.get('n_prompt'): rows.append((d['n_prompt'], d['n_prompt'] / st.median(s) * 1e3))
b = dict(rows).get(1)
for k, ms in rows: print('    k=%2d  %7.2f ms per pass  %5.2fx the 1-token pass  (%6.1f tok/s if all k accepted)' % (k, ms, ms / b if b else 0, k / ms * 1e3))"
  for d in 1 2 3 4; do GGML_SDOT_NUMA_MOVE=1 spec "MTP code draft $d" "$CODE" --spec-draft-n-max $d; done
  for d in 1 2 3; do GGML_SDOT_NUMA_MOVE=1 spec "MTP prose draft $d" "$PROSE" --spec-draft-n-max $d; done ;;
dsPC)
  # prefill track: kernel issue mix incl. lane-indexed SDOT variants (2 LD1RQ per token per 32-block instead of 8 broadcasts) ~3 min
  timeout -s KILL 600 $B/bench-kern 48 64 200000 2>&1 | sed 's/^/   /' ;;
dsSB)
  # MTP again without LLAMA_ARG_LOAD_MODE=none (specL: the exported none also loads target + drafter fully -> memory pressure,
  # 11-16 tok/s; dsSA ran with it and got 13-53 tok/s), with swap / major-fault counters around each run          ~9 min
  vm() { awk '/^(pswpin|pswpout|pgmajfault) /{printf "%s=%s ", $1, $2}' /proc/vmstat; awk '/^(MemAvailable|SwapFree):/{printf "%s=%dMiB ", $1, $2/1024}' /proc/meminfo; echo; }
  echo "== before: $(vm)"
  for d in 1 2 3 4; do (unset LLAMA_ARG_LOAD_MODE; GGML_SDOT_NUMA_MOVE=1 spec "MTP code draft $d (load mode default)" "$CODE" --spec-draft-n-max $d); echo "   vm: $(vm)"; done
  for d in 1 2 3; do (unset LLAMA_ARG_LOAD_MODE; GGML_SDOT_NUMA_MOVE=1 spec "MTP prose draft $d (load mode default)" "$PROSE" --spec-draft-n-max $d); echo "   vm: $(vm)"; done ;;
dsPD)
  # prefill track: + 2-tile register blocks with broadcast loads (each broadcast feeds 2 SDOTs; dsPC: lane-indexed SDOT slower)  ~3 min
  timeout -s KILL 600 $B/bench-kern 48 64 200000 2>&1 | sed 's/^/   /' ;;
dsSC)
  # MTP: why 47-52 tok/s with 62-90% acceptance (dsSB) when plain decode is ~68. Baseline: plain decode in the same (default) load
  # mode; then draft 1 and 3 with the tool's draft / target timing blocks                                            ~7 min
  medc() { python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    l = l.strip()
    if not l.startswith('{'): continue
    d = json.loads(l); s = d.get('samples_ts') or []
    if s: print('    tg%d median %8.2f tok/s' % (d.get('n_gen', 0), st.median(s)))"; }
  echo "== plain decode, default load mode"; (unset LLAMA_ARG_LOAD_MODE; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH0 -p 0 -n 128 -r 3 -o jsonl 2>/dev/null | medc)
  for d in 1 3; do echo "== MTP code draft $d: timing blocks"; out=/tmp/dssc-$$.txt
    (unset LLAMA_ARG_LOAD_MODE; GGML_SDOT_NUMA_MOVE=1 $S -m $M $PIN -p "$(printf "$CODE")" -n 128 --temp 0 --top-k 1 -c 2048 -md $MT --spec-type draft-mtp --spec-draft-n-max $d > $out 2>&1)
    awk '/n_draft  /{f=1} f' $out | grep -vE "^\s*$" | head -n 40 | cut -c1-160 | sed 's/^/   /'; rm -f $out; done ;;
dsPE)
  # prefill track: is the SDOT+loads ceiling latency-bound (more accumulator chains: TK8 NACC3/4, TK12 NACC2) and what does an
  # integer sub-scale epilogue (int MLA per block, float per 8 blocks) cost                                          ~3 min
  timeout -s KILL 600 $B/bench-kern 48 64 200000 2>&1 | sed 's/^/   /' ;;
dsSD)
  # speculative decoding with the whole GGUF (target, MTP head, DFlash2 drafters) staged to the node SSD, so tensors used as-is are
  # mapped from local storage in the default load mode (dsSB: 47-52 tok/s, Lustre-backed). Same tool for all: no drafter
  # (baseline), MTP d1/d2/d3, DFlash2 (unsloth Q8_0 n4/n8, Q4_K_M n4) on code and prose; greedy, 128 tokens          ~20 min
  [ -n "$SD" ] || { echo "no node-local stage dir: cannot stage the model"; exit 0; }
  mkdir -p "$SD/full"
  echo "== staging to $SD/full (free $(df -h --output=avail "$SD" | tail -n1 | tr -d ' '))"
  ML=$(stage_full "$M"); MTL=$(stage_full "$MT"); DQ8=$(stage_full "$D/unsloth-dflash-Qwen4-35B-A3B-Q8_0.gguf"); DQ4=$(stage_full "$D/unsloth-dflash-Qwen4-35B-A3B-Q4_K_M.gguf")
  [ -n "$ML" ] || { echo "target missing"; exit 0; }
  sp() {   # label prompt args...
    local label=$1 pr=$2; shift 2; local out=/tmp/dssd-$$.txt
    (unset LLAMA_ARG_LOAD_MODE; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $S -m $ML $PIN -p "$(printf "$pr")" -n 128 --temp 0 --top-k 1 -c 2048 "$@" > $out 2>&1); local rc=$?
    echo "-- $label exit=$rc"
    grep -E "decoded|n_drafted|n_accept|accept  |error" $out | grep -v -E "ctx_other|memory of the extra" | head -n 5 | sed 's/^/   /'
    awk '/^.*draft:$/{f=1} f && /eval time|prompt eval/' $out | head -n 4 | sed 's/^/   draft  /'
    awk '/^.*target:$/{f=1} f && /eval time|prompt eval/' $out | head -n 4 | sed 's/^/   target /'
    rm -f $out; }
  for pr in CODE PROSE; do P_="${!pr}"; lc=$(echo $pr | tr A-Z a-z)
        sp "$lc: MTP d1" "$P_" -md $MTL --spec-type draft-mtp --spec-draft-n-max 1
    sp "$lc: MTP d2" "$P_" -md $MTL --spec-type draft-mtp --spec-draft-n-max 2
    sp "$lc: MTP d3" "$P_" -md $MTL --spec-type draft-mtp --spec-draft-n-max 3
    [ -n "$DQ8" ] && sp "$lc: DFlash2 Q8_0 n4" "$P_" -md $DQ8 --spec-type draft-dflash2 --spec-draft-n-max 4
    [ -n "$DQ8" ] && [ $pr = CODE ] && sp "$lc: DFlash2 Q8_0 n8" "$P_" -md $DQ8 --spec-type draft-dflash2 --spec-draft-n-max 8
    [ -n "$DQ4" ] && [ $pr = CODE ] && sp "$lc: DFlash2 Q4_K_M n4" "$P_" -md $DQ4 --spec-type draft-dflash2 --spec-draft-n-max 4
  done
  echo "== plain decode reference (llama-bench, staged model, default load mode)"
  (unset LLAMA_ARG_LOAD_MODE; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 ${BENCH0/-m $M/-m $ML} -p 0 -n 128 -r 3 2>/dev/null | grep -E "tg128" | sed 's/^/   /') ;;
dsSE)
  # MTP per-step cost (dsSC: plain decode 70.3 tok/s in the same load mode; MTP d1 47 tok/s with 90% acceptance; 61% of total time
  # outside the target's eval). Per backend graph call by size (draft-head graphs are small), host breakdown, both drafts  ~6 min
  for d in 0 1 3; do out=/tmp/dsse-$$.txt
    if [ $d = 0 ]; then a="--spec-type none"; else a="-md $MT --spec-type draft-mtp --spec-draft-n-max $d"; fi
    (unset LLAMA_ARG_LOAD_MODE; GGML_SDOT_NUMA_MOVE=1 GGML_CPU_PLAN_PROF=1 LLAMA_DECODE_PROF=1 timeout -s KILL 600 $S -m $M $PIN -p "$(printf "$CODE")" -n 128 --temp 0 --top-k 1 -c 2048 $a > $out 2>&1)
    echo "-- MTP draft $d (0 = no drafter)"; grep -E "decoded|accept  |GGML_CPU_PLAN_PROF|LLAMA_DECODE_PROF" $out | cut -c1-230 | sed 's/^/   /'; rm -f $out; done ;;
dsTM)
  # prefill GEMM v2 (kern_p, GGML_SDOT_PK=1 default): 2 tiles x up to 12 tokens per register block (each broadcast feeds 2 SDOTs,
  # 24 chains), one contiguous record stream per token group, balanced groups (no T%8 single-token passes in MoE experts).
  # (1) test-sdot PK suite (vs the stock q4 path); (2) kernel bench on L1 data: kern_g / TK12 / kern_p 2x12, 2x8, 1x12, 2x4, 2x10
  # (2x9-2x10 q4_g64 spill ~30 vectors per block with clang 18); (3) KLD of PK on vs off at -ub 512 (expect 0: same epilogue
  # order); (4) pp512 / pp2048 at -ub 2048, PK on vs off, mirrored                                                     ~16 min
  echo "== test-sdot PK"; GGML_SDOT_Q4=1 SDOT_TEST_PK=1 timeout -s KILL 600 $B/test-sdot > /tmp/dstm-t-$$.txt 2>&1
  echo "   OK cases: $(grep -cE ' OK$' /tmp/dstm-t-$$.txt)"; grep -E "FAIL|ALL OK" /tmp/dstm-t-$$.txt | sed 's/^/   /'; rm -f /tmp/dstm-t-$$.txt
  echo "== kernel bench (L1 data, K=2048; % of 0.4608 TOPS/core = 1.8 GHz peak; FX700 runs ~2.0 GHz)"
  timeout -s KILL 600 $B/bench-kern 48 64 200000 2>&1 | grep -E "==|kern_g \(real\)|TK12 NACC2 full|PK " | sed 's/^/   /'
  D=/tmp/dstm-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 200000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 -ub 512 --chunks 8"
  GGML_SDOT_PK=0 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld 2>&1 | grep -E "Final estimate" | sed 's/.*Final/== base (PK off, -ub 512): Final/'
  echo "-- PK on"; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence 2>&1 | grep -E "Final estimate|Mean +KLD|Same top p" | sed 's/  */ /g; s/^/     /'; rm -rf $D
  echo "== prefill tok/s, -ub 2048 -b 2048, r=3 (mirrored)"
  for e in GGML_SDOT_PK=1 GGML_SDOT_PK=0 GGML_SDOT_PK=0 GGML_SDOT_PK=1; do printf "   %-16s" $e
    env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 512,2048 -n 0 -ub 2048 -b 2048 -r 3 -o jsonl 2>/dev/null | python3 -c "
import sys, json
print('  '.join('pp%d %.1f' % (d['n_prompt'], d['avg_ts']) for d in (json.loads(l) for l in sys.stdin if l.startswith('{'))))"; done ;;
dsWQ)
  # dsWO: MTP in llama-server (-bs) is a net loss: decode after 2.2k tokens 83.4 tok/s off vs 78.9 / 62.8 / 55.6 at draft depth
  # 1 / 2 / 3 (acceptance 0.39-0.84), prompt 775-838 -> ~490 tok/s; a 2-token verify step costs ~1.86x a 1-token step. dsVC:
  # context checkpoints reuse 2258-2317 of each turn's tokens (prefill 2.7 s -> 0.24-0.30 s). Decode acceleration, step 3: what
  # a T-token step costs. (1) llama-bench pp1..pp8 with -ub = T (each a T-token batch, like a verify step), r=5; (2) op
  # profile of a 2-token and a 4-token step (pp2 / pp4 lines) vs 1-token (tg)                                          ~15 min
  echo "== small-batch steps (llama-bench -p T -ub T -n 0, r=5): tok/s and ms per step"
  for T in 1 2 3 4 6 8; do env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p $T -b $T -ub $T -n 0 -r 5 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('   T=%-2s %8.2f tok/s  %7.2f ms per step' % ('$T', json.loads(l)['avg_ts'], 1000.0 * $T / json.loads(l)['avg_ts'])) for l in sys.stdin if l.startswith('{')]"; done
  for T in 2 4; do echo "== op profile, $T-token steps (-p $T -ub $T -r 20; top 18)"
    env GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 600 $BENCH -p $T -b $T -ub $T -n 0 -r 20 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); k=0; for(j=1;j<=c;j++) if(L[j] ~ /GGML_OP_PROF \(|per decode graph wall|op\[type/ || (L[j] ~ /,(pp|tg)\]/ && k++ < 18)) print L[j]}' | cut -c1-170; done
  echo "== op profile, 1-token steps (tg32; top 18)"
  env GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 600 $BENCH -p 0 -n 32 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); k=0; for(j=1;j<=c;j++) if(L[j] ~ /GGML_OP_PROF \(|per decode graph wall|op\[type/ || (L[j] ~ /,tg\]/ && k++ < 18)) print L[j]}' | cut -c1-170 ;;
dsZB)
  # PLE server by RDMA (2 nodes; Fugaku analogue: one node per BoB holds the 10.7 GiB PLE table in DRAM, clients one-sided
  # RDMA GET over TofuD; here InfiniBand verbs RDMA_READ). Node 2 runs ple-server (table in DRAM, registered, no CPU per
  # request); node 1 runs llama with GGML_ROWS_REMOTE=node2:18515, every direct PLE read becomes an RDMA read.
  # (1) bench-dio local NVMe vs remote: QD 1..64 latency and IOPS; (2) greedy md5 short + long local / remote;
  # (3) tg64 d0 x2, pp2048 / pp4096 / pp8192 -ub 1024, real text 3.5k prompt + 128 tokens: local / remote      ~30 min
  SRV=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n 2p); [ -z "$SRV" ] && { echo "dsZB needs 2 nodes"; exit 0; }
  F=$(ls "$LLAMA_STAGE_DIR"/llama-stage-*.bin 2>/dev/null | head -n 1); [ -z "$F" ] && { echo "no staged copy"; exit 0; }
  O0=0x$(basename $F .bin | awk -F- '{print $(NF-1)}'); LEN=0x$(basename $F .bin | awk -F- '{print $NF}')
  echo "== server $SRV: $M range $O0 + $LEN"
  SL=$HOME/ple-server-$SLURM_JOB_ID.log
  srun -N1 -n1 -w $SRV --overlap --cpus-per-task=48 $B/ple-server "$M" $O0 $LEN 18515 > $SL 2>&1 &
  for t in $(seq 1 240); do grep -q "ready" $SL 2>/dev/null && break; grep -q -i "fail\|usage\|cannot\|no RDMA" $SL 2>/dev/null && break; sleep 1; done
  sed 's/^/   /' $SL
  grep -q ready $SL || { echo "== server not ready"; exit 0; }
  export GGML_RDMA_GID=${GGML_RDMA_GID:-}; [ -z "$GGML_RDMA_GID" ] && unset GGML_RDMA_GID
  R="GGML_ROWS_REMOTE=$SRV:18515"
  echo "== bench-dio: local NVMe"; timeout -s KILL 300 $B/bench-dio "$F" 2000 2>&1 | sed 's/^/   /'
  echo "== bench-dio: remote RDMA"; env $R timeout -s KILL 300 $B/bench-dio "$F" 4000 2>&1 | sed 's/^/   /'
  for x in local remote; do E="X=1"; [ $x = remote ] && E=$R
    env GGML_SDOT_NUMA_MOVE=1 $E timeout -s KILL 300 $B/bin/llama-completion -m $M $PIN -lm none -p "The capital cities of Japan, France and Brazil are" -n 48 --temp 0 --top-k 1 -no-cnv 2>/dev/null | md5sum | sed "s/^/   greedy md5 short $x  /"; done
  D=/tmp/dszb-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 14000 > $D/prompt.txt
  for x in local remote; do E="X=1"; [ $x = remote ] && E=$R
    env GGML_SDOT_NUMA_MOVE=1 $E timeout -s KILL 900 $B/bin/llama-completion -m $M $PIN -lm none -c 8192 -ub 1024 -f $D/prompt.txt -n 48 --temp 0 --top-k 1 -no-cnv 2>/dev/null | tail -c 400 | md5sum | sed "s/^/   greedy md5 long  $x  /"; done
  tg() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 1500 $BENCH -p 0 -n 64 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  pp() { local n=$1; shift; env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 1500 $BENCH -p $n -n 0 -ub 1024 -r 2 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d0"; for r in 1 2; do for x in local remote; do E="X=1"; [ $x = remote ] && E=$R; printf "   %-7s " $x; tg $E; done; done
  for n in 2048 4096 8192; do echo "== pp$n -ub 1024"; for x in local remote; do E="X=1"; [ $x = remote ] && E=$R; printf "   %-7s " $x; pp $n $E; done; done
  echo "== real text: 3.5k prompt + 128 greedy tokens"
  for r in 1 2; do for x in local remote; do E="X=1"; [ $x = remote ] && E=$R
    env GGML_SDOT_NUMA_MOVE=1 $E timeout -s KILL 900 $B/bin/llama-completion -m $M $PIN -lm none -c 8192 -ub 1024 -f $D/prompt.txt -n 128 --temp 0 --top-k 1 -no-cnv 2>&1 >/dev/null | grep -E "prompt eval time|  eval time|GGML_ROWS_REMOTE" | tail -n 3 | sed "s/^/   [$x] /" | sed 's/[0-9.]* I common_perf_print: *//' | cut -c1-150; done; done
  rm -rf $D; echo "== server log tail"; tail -n 5 $SL | sed 's/^/   /'; kill %1 2>/dev/null; scancel --signal=TERM "$SLURM_JOB_ID.1" 2>/dev/null; true ;;
dsZG)
  # RDMA PLE server, multi-client (4 nodes: server on node 4, clients on nodes 1-3; Fugaku analogue: one table node per BoB
  # serving 15). dsZB: remote reads 5-6 us (QD1), 1.2-1.5 M IOPS per thread, md5 equal, tg64 99.0 vs 98.8, pp8192 771.9 vs
  # 727.6, but llama-completion hit "endpoint setup failed" (now reported with step / errno / memlock; failed contexts read
  # locally instead of retrying). (1) memlock, single-client real text remote x2; (2) 3 clients at once: bench-dio QD16 / QD64;
  # (3) 3 clients at once: llama-bench pp8192 (-ub 1024) and tg64 d0; per-client numbers vs the single-client run    ~30 min
  SRV=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n 4p); C2=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n 2p); C3=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n 3p)
  [ -z "$SRV" ] && { echo "dsZG needs 4 nodes"; exit 0; }
  F=$(ls "$LLAMA_STAGE_DIR"/llama-stage-*.bin 2>/dev/null | head -n 1); O0=0x$(basename $F .bin | awk -F- '{print $(NF-1)}'); LEN=0x$(basename $F .bin | awk -F- '{print $NF}')
  SL=$HOME/ple-server-$SLURM_JOB_ID.log
  srun -N1 -n1 -w $SRV --overlap --cpus-per-task=48 $B/ple-server "$M" $O0 $LEN 18515 > $SL 2>&1 &
  for t in $(seq 1 240); do grep -q -E "ready|fail|cannot" $SL 2>/dev/null && break; sleep 1; done; sed 's/^/   /' $SL
  R="GGML_ROWS_REMOTE=$SRV:18515"; echo "== memlock $(ulimit -l) KiB (node 1)"
  D=/tmp/dszg-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 14000 > $D/prompt.txt
  echo "== single client, real text 3.5k + 128"
  for r in 1 2; do env GGML_SDOT_NUMA_MOVE=1 $R timeout -s KILL 900 $B/bin/llama-completion -m $M $PIN -lm none -c 8192 -ub 1024 -f $D/prompt.txt -n 128 --temp 0 --top-k 1 -no-cnv 2>&1 >/dev/null | grep -E "prompt eval time|  eval time|GGML_ROWS_REMOTE" | sort | uniq -c | sort -rn | head -6 | sed 's/[0-9.]* I common_perf_print: *//' | cut -c1-170 | sed 's/^/   /'; done
  # staged copies on the client nodes (bench-dio reads the file offsets; remote reads ignore the local data)
  echo "== 3 clients at once: bench-dio remote (each node)"
  pids=""; for n in $C2 $C3; do srun -N1 -n1 -w $n --overlap --cpus-per-task=48 env $R $B/bench-dio "$M" 4000 > $D/dio-$n.txt 2>&1 & pids="$pids $!"; done
  env $R $B/bench-dio "$M" 4000 > $D/dio-1.txt 2>&1; wait $pids 2>/dev/null; sleep 2
  for f in $D/dio-*.txt; do grep -E "bs 4096 B  QD +(1|16|64):" $f | sed "s|^|   $(basename $f .txt) |"; done
  b() { env GGML_SDOT_NUMA_MOVE=1 $R "$@" -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%8.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | tr '\n' ' '; }
  echo "== single client (node 1): pp8192 and tg64 d0"; printf "   "; b $BENCH -p 8192 -n 0 -ub 1024 -r 2; b $BENCH -p 0 -n 64 -r 2; echo
  echo "== each client alone (nodes 2, 3; no staged copy there: weights from Lustre page cache after the first run)"
  for n in $C2 $C3; do srun -N1 -n1 -w $n --overlap --cpus-per-task=48 bash -c "cd $PWD; export LLAMA_STAGE_DIR=; $(declare -f b); R=$R; b $BENCH -p 8192 -n 0 -ub 1024 -r 2; b $BENCH -p 0 -n 64 -r 2" > $D/solo-$n.txt 2>&1; echo "   solo-$n: $(cat $D/solo-$n.txt | tr '\n' ' ')"; done
  echo "== 3 clients at once: pp8192 and tg64 d0 (each node; BENCH paths are shared)"
  pids=""; for n in $C2 $C3; do srun -N1 -n1 -w $n --overlap --cpus-per-task=48 bash -c "cd $PWD; export LLAMA_STAGE_DIR=; $(declare -f b); R=$R; b $BENCH -p 8192 -n 0 -ub 1024 -r 2; b $BENCH -p 0 -n 64 -r 2" > $D/bb-$n.txt 2>&1 & pids="$pids $!"; done
  b $BENCH -p 8192 -n 0 -ub 1024 -r 2 > $D/bb-1.txt; b $BENCH -p 0 -n 64 -r 2 >> $D/bb-1.txt; wait $pids 2>/dev/null
  for f in $D/bb-*.txt; do echo "   $(basename $f .txt): $(cat $f | tr '\n' ' ')"; done
  echo "== server log tail"; tail -n 3 $SL | sed 's/^/   /'; rm -rf $D; kill %1 2>/dev/null; true ;;
dsZO)
  # Multi-sequence fix (FA over KV streams: a non-unified cache gives q / k / v ne[3] = n_seq, which sent every multi-sequence
  # prefill to the stock kernel, 509 ms per call in dsZL). (1) test-fa with 2 streams: prefill, decode, sparse (Nkv 17000);
  # (2) llama-batched-bench -npl 1,2,4 (default and -kvu); (3) llama-server --parallel 1 / 2 / 4, 4 concurrent requests  ~30 min
  for sh in "256,16,2,64,200,48" "256,16,2,1,300,48" "256,16,2,4,2000,48" "256,16,2,256,17000,48"; do printf "   test-fa streams 2 %-22s " $sh; FA_STREAMS=2 FA_BENCH_SHAPE=$sh FA_BENCH_REPS=1 timeout -s KILL 600 $B/test-fa 2>&1 | grep -E "^FA S" | sed 's/.*rel_rms/rel_rms/'; done
  BB="$B/bin/llama-batched-bench -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lzm auto -c 8192 -b 2048 -ub 1024 -npp 512 -ntg 64 -npl 1,2,4"
  for kv in "" "-kvu"; do echo "== batched-bench $kv"; env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BB $kv 2>&1 | grep -E "^\|" | sed 's/^/   /'; done
  [ -x $B/bin/llama-server ] || { echo "llama-server not built"; exit 0; }
  D=/tmp/dszo-$$; mkdir -p $D
  for i in 0 1 2 3; do ls docs/*.md docs/*/*.md 2>/dev/null | sed -n "$((i*3+1)),$((i*3+3))p" | xargs cat 2>/dev/null | head -c $((4000 + i * 2000)) > $D/p$i.txt; done
  for np in 1 2 4; do port=$((18700 + np)); log=$D/srv-$np.log
    (unset LLAMA_ARG_LOAD_MODE; exec env GGML_SDOT_NUMA_MOVE=1 $B/bin/llama-server -m $M $PIN -c $((8192 * np)) -b 2048 -ub 1024 --parallel $np --cont-batching --host 127.0.0.1 --port $port) > $log 2>&1 &
    spid=$!
    for t in $(seq 1 300); do curl -s 127.0.0.1:$port/health 2>/dev/null | grep -q ok && break; sleep 1; done
    python3 - $port $D <<'PYEOF'
import sys, json, time, threading, urllib.request
port, d = sys.argv[1], sys.argv[2]
res = [None] * 4
def go(i):
    txt = open(f"{d}/p{i}.txt", errors="ignore").read()
    body = json.dumps({"prompt": "Summarize the following text in detail.\n\n" + txt + "\n\nSummary:", "n_predict": 256, "temperature": 0, "cache_prompt": False}).encode()
    t0 = time.time()
    r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/completion", body, {"Content-Type": "application/json"}), timeout=1800)
    j = json.loads(r.read()); res[i] = (time.time() - t0, j.get("timings", {}))
t0 = time.time(); th = [threading.Thread(target=go, args=(i,)) for i in range(4)]
[t.start() for t in th]; [t.join() for t in th]; wall = time.time() - t0
gen = sum(r[1].get("predicted_n", 0) for r in res if r); pro = sum(r[1].get("prompt_n", 0) for r in res if r)
print("   --parallel %s: wall %.1f s, prompt %d, generated %d: %.1f generated tok/s, %.1f total tok/s" % (sys.argv[1][-1], wall, pro, gen, gen / wall, (gen + pro) / wall))
for i, r in enumerate(res):
    if r: print("     req %d: %.1f s, prompt %d @ %.1f tok/s, decode %d @ %.1f tok/s" % (i, r[0], r[1].get("prompt_n", 0), r[1].get("prompt_per_second", 0), r[1].get("predicted_n", 0), r[1].get("predicted_per_second", 0)))
PYEOF
    kill $spid 2>/dev/null; wait $spid 2>/dev/null; sleep 3
  done; rm -rf $D ;;
dsZT|dsZk|dsZn)
  # dsZn: everything locked at 229376 (does 224k fit?)
  # q116: weights + KV locked at 262144 -> RSS 28.7 GB idle, OOM-killed on the first request. Now dsZT = serve.sh config: weights
  # locked, CPU buffers not (GGML_MLOCK_BUFFERS=-1), 262144; dsZk = everything locked at -c 196608.
  # q115 ran this with mmap weights (load mode unset) + locked KV: the weights got evicted (prefill 284 vs 504 tok/s); now -lm mlock
  # as serve.sh: weights and KV both locked.
  # 256k service config (serve.sh defaults): llama-server -c 262144 --parallel 4, one KV pool (kv-unified now the server
  # default), --cache-ram 1024, --ctx-checkpoints 4, prompt-cache SSD tier on node NVMe (LLAMA_CACHE_DISK). Multi-turn test:
  # conversation A (16k-token start, 3 turns of +1k), then B / C / D (16k each, pushes A out of the 1 GiB RAM cache to the
  # SSD), then A turn 4 (should restore A from the SSD: few prompt tokens processed); finally one 120k-token prompt. Reports
  # tokens processed and prompt time (time to first token) per request, decode tok/s, server RSS, SSD log lines   ~45 min
  [ -x $B/bin/llama-server ] || { echo "llama-server not built"; exit 0; }
  D=/tmp/dszt-$$; mkdir -p $D $LLAMA_STAGE_DIR/pcache; rm -f $LLAMA_STAGE_DIR/pcache/llama-pc-*.bin
  cat docs/*.md docs/*/*.md src/*.cpp src/*.h common/*.cpp ggml/src/*.c ggml/src/ggml-cpu/*.c ggml/src/ggml-cpu/*.cpp tools/server/*.cpp 2>/dev/null > $D/corpus.txt
  port=18910; log=$D/srv.log
  (exec env GGML_SDOT_NUMA_MOVE=1 GGML_MLOCK_BUFFERS=$([ $PART = dsZT ] && echo -1 || echo 64) LLAMA_CACHE_DISK=$LLAMA_STAGE_DIR/pcache LLAMA_CACHE_DISK_MIB=65536 $B/bin/llama-server -m $M $PIN -lm mlock -c $(case $PART in dsZk) echo 196608 ;; dsZn) echo 229376 ;; *) echo 262144 ;; esac) -b 2048 -ub 1024 --parallel 4 --cont-batching --cache-ram 1024 --ctx-checkpoints 4 --host 127.0.0.1 --port $port) > $log 2>&1 &
  spid=$!
  for t in $(seq 1 600); do curl -s 127.0.0.1:$port/health 2>/dev/null | grep -q ok && break; sleep 1; done
  echo "   server up; RSS $(( $(ps -o rss= -p $(pgrep -f "llama-server.*$port" | head -n1)) / 1024 )) MB; $(grep -o "kv_unified = true[^)]*" $log | head -n1)"
  python3 - $port $D $spid <<'PYEOF'
import sys, json, time, urllib.request, subprocess
port, d, spid = sys.argv[1], sys.argv[2], sys.argv[3]
corpus = open(f"{d}/corpus.txt", errors="ignore").read()
CPT = 3.4   # chars per token (measured on this corpus mix, dsZC)
def rss():
    try: return int(subprocess.check_output(["ps", "-o", "rss=", "-p", spid]).decode().strip()) // 1024
    except Exception: return -1
def ask(tag, prompt, n=64):
    body = json.dumps({"prompt": prompt, "n_predict": n, "temperature": 0, "cache_prompt": True}).encode()
    t0 = time.time()
    r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/completion", body, {"Content-Type": "application/json"}), timeout=3600)
    j = json.loads(r.read()); tm = j.get("timings", {})
    print("   %-10s prompt tokens %7d (cached %7s) processed %6d in %8.2f s (%6.1f tok/s) | decode %3d @ %5.1f tok/s | wall %7.1f s | RSS %d MB"
          % (tag, j.get("tokens_evaluated", 0), tm.get("cache_n", "-"), tm.get("prompt_n", 0), tm.get("prompt_ms", 0) / 1000, tm.get("prompt_per_second", 0),
             tm.get("predicted_n", 0), tm.get("predicted_per_second", 0), time.time() - t0, rss()), flush=True)
    return j.get("content", "")
def chunk(i, ntok): return corpus[int(i * CPT): int((i + ntok) * CPT)]
A = "Read the following material and answer the questions after it.\n\n" + chunk(0, 16000)
A += "\n\nQuestion 1: summarize the main design ideas.\nAnswer:"
A += ask("A turn 1", A)
for t in (2, 3):
    A += "\n\nAdditional material:\n" + chunk(16000 + (t - 2) * 1000, 1000) + f"\n\nQuestion {t}: what changes?\nAnswer:"
    A += ask(f"A turn {t}", A)
for k, name in enumerate("BCD"):
    ask(f"{name} 16k", f"Conversation {name}.\n\n" + chunk(20000 + k * 16500, 16000) + "\n\nSummarize.\nAnswer:")
A += "\n\nAdditional material:\n" + chunk(18000, 1000) + "\n\nQuestion 4: anything else?\nAnswer:"
ask("A turn 4", A)
ask("L 120k", "Long document.\n\n" + chunk(70000, 120000) + "\n\nSummarize in one paragraph.\nAnswer:", n=32)
PYEOF
  echo "== server log: prompt cache / SSD / memory lines"
  grep -E "SSD|prompt cache|cache size limit|failed|error|out of memory" $log | sed 's/^[0-9.]* [IWE] //' | cut -c1-170 | tail -n 14 | sed 's/^/   /'
  ls -la $LLAMA_STAGE_DIR/pcache 2>/dev/null | tail -n +2 | awk '{s+=$5} END {print "   SSD tier files: " NR " (" int(s/1048576) " MiB)"}'
  kill $spid 2>/dev/null; wait $spid 2>/dev/null; rm -rf $D $LLAMA_STAGE_DIR/pcache ;;
dsZS)
  # Bimodality cause (dsZQ: slow runs 465 / 552 tok/s had 14928 / 11164 major page faults, fast runs 784-785 had 2151-2851):
  # weight pages leave RAM and come back from disk/swap mid-prefill. Memory and swap state, then 4 interleaved rounds of
  # -lm none (current) vs -lm mlock (weights locked) vs -lm mmap+mlock: prompt eval, decode, major faults, swap in/out  ~25 min
  free -m | sed 's/^/   /'; swapon --show 2>/dev/null | sed 's/^/   swap /'; grep -E "^(MemAvailable|Cached|SwapTotal|SwapFree|Mlocked)" /proc/meminfo | tr -s ' ' | sed 's/^/   /'
  D=/tmp/dszs-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 14000 > $D/prompt.txt
  PN=$(echo "$PIN" | sed 's/-lm [a-z+]*//')
  for r in 1 2 3 4; do for lm in none mlock mmap+mlock; do
    s0=$(grep -E "^(pswpin|pswpout) " /proc/vmstat | awk '{print $2}' | tr '\n' ' ')
    /usr/bin/time -v env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $B/bin/llama-completion -m $M $PN -lm $lm -c 8192 -ub 1024 -f $D/prompt.txt -n 64 --temp 0 --top-k 1 -no-cnv > /dev/null 2> $D/e
    s1=$(grep -E "^(pswpin|pswpout) " /proc/vmstat | awk '{print $2}' | tr '\n' ' ')
    pe=$(grep "prompt eval time" $D/e | sed 's/.*tokens (.*, *\([0-9.]*\) tokens per second)/\1/'); ev=$(grep "  eval time" $D/e | sed 's/.*runs *(.*, *\([0-9.]*\) tokens per second)/\1/')
    mf=$(grep "Major (requiring" $D/e | awk '{print $NF}'); rss=$(grep "Maximum resident" $D/e | awk '{print $NF}')
    python3 -c "a='$s0'.split(); b='$s1'.split(); print('   round $r  -lm %-10s prompt %8s  decode %7s tok/s | major faults %6s | peak RSS %6d MB | swap in/out %s' % ('$lm', '$pe', '$ev', '$mf', int('${rss:-0}') // 1024, ' / '.join(str(int(y) - int(x)) for x, y in zip(a, b))))"
    grep -i -E "mlock|failed to|warning: failed" $D/e | head -2 | sed 's/^[0-9.]* [IWE] /      /' | cut -c1-140
  done; done
  rm -rf $D ;;
dsZR)
  # llama-server continuous batching after LLAMA_SPLIT_GROUP (split_equal no longer drags a long prompt along at the pace of
  # the 1-token decode steps it shares a batch with): --parallel 1 / 2 / 4, 4 concurrent requests, greedy outputs compared
  #                                                                                                               ~20 min
  [ -x $B/bin/llama-server ] || { echo "llama-server not built"; exit 0; }
  D=/tmp/dszo-$$; mkdir -p $D
  for i in 0 1 2 3; do ls docs/*.md docs/*/*.md 2>/dev/null | sed -n "$((i*3+1)),$((i*3+3))p" | xargs cat 2>/dev/null | head -c $((4000 + i * 2000)) > $D/p$i.txt; done
  for np in 1 2 4; do port=$((18800 + np)); log=$D/srv-$np.log
    (unset LLAMA_ARG_LOAD_MODE; exec env GGML_SDOT_NUMA_MOVE=1 $B/bin/llama-server -m $M $PIN -c $((8192 * np)) -b 2048 -ub 1024 --parallel $np --cont-batching --host 127.0.0.1 --port $port) > $log 2>&1 &
    spid=$!
    for t in $(seq 1 300); do curl -s 127.0.0.1:$port/health 2>/dev/null | grep -q ok && break; sleep 1; done
    python3 - $port $D <<'PYEOF'
import sys, json, time, threading, urllib.request
port, d = sys.argv[1], sys.argv[2]
res = [None] * 4
def go(i):
    txt = open(f"{d}/p{i}.txt", errors="ignore").read()
    body = json.dumps({"prompt": "Summarize the following text in detail.\n\n" + txt + "\n\nSummary:", "n_predict": 256, "temperature": 0, "cache_prompt": False}).encode()
    t0 = time.time()
    r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/completion", body, {"Content-Type": "application/json"}), timeout=1800)
    j = json.loads(r.read()); res[i] = (time.time() - t0, j.get("timings", {})); open(f"{d}/out-{port}-{i}.txt", "w").write(j.get("content", ""))
t0 = time.time(); th = [threading.Thread(target=go, args=(i,)) for i in range(4)]
[t.start() for t in th]; [t.join() for t in th]; wall = time.time() - t0
gen = sum(r[1].get("predicted_n", 0) for r in res if r); pro = sum(r[1].get("prompt_n", 0) for r in res if r)
print("   --parallel %s: wall %.1f s, prompt %d, generated %d: %.1f generated tok/s, %.1f total tok/s" % (sys.argv[1][-1], wall, pro, gen, gen / wall, (gen + pro) / wall))
for i, r in enumerate(res):
    if r: print("     req %d: %.1f s, prompt %d @ %.1f tok/s, decode %d @ %.1f tok/s" % (i, r[0], r[1].get("prompt_n", 0), r[1].get("prompt_per_second", 0), r[1].get("predicted_n", 0), r[1].get("predicted_per_second", 0)))
PYEOF
    kill $spid 2>/dev/null; wait $spid 2>/dev/null; sleep 3
  done
  echo "== greedy outputs, --parallel 2 / 4 vs 1 (same text = batching changed nothing)"
  for i in 0 1 2 3; do printf "   req %s: " $i; for np in 1 2 4; do printf "np%s %s  " $np $(md5sum < $D/out-$((18800 + np))-$i.txt | cut -c1-8); done; echo; done
  rm -rf $D ;;
dsZQ)
  # Run-to-run bimodality (dsZM: real-text prompt eval 571 / 784 local, 800 / 501 remote; dsZN vs dsZP: the depth-32k graph
  # 3.28 s with SET_ROWS / GDN stalls vs 2.08 s without): 6 identical real-text runs with /usr/bin/time -v (major faults,
  # context switches), /proc/vmstat deltas and the top CPU consumers sampled mid-run                           ~15 min
  D=/tmp/dszq-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 14000 > $D/prompt.txt
  for r in 1 2 3 4 5 6; do
    v0=$(grep -E "^(pgmajfault|pgfault|numa_hint_faults|numa_pages_migrated) " /proc/vmstat | awk '{print $2}' | tr '\n' ' ')
    ( sleep 6; ps -eo pcpu,psr,comm --sort=-pcpu | sed -n 2,5p | tr -s ' ' | tr '\n' ';' > $D/ps.txt ) &
    /usr/bin/time -v env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $B/bin/llama-completion -m $M $PIN -lm none -c 8192 -ub 1024 -f $D/prompt.txt -n 32 --temp 0 --top-k 1 -no-cnv > /dev/null 2> $D/e; wait
    v1=$(grep -E "^(pgmajfault|pgfault|numa_hint_faults|numa_pages_migrated) " /proc/vmstat | awk '{print $2}' | tr '\n' ' ')
    pe=$(grep "prompt eval time" $D/e | sed 's/.*tokens (.*, *\([0-9.]*\) tokens per second)/\1/')
    mf=$(grep "Major (requiring" $D/e | awk '{print $NF}'); ic=$(grep "Involuntary context" $D/e | awk '{print $NF}'); vc=$(grep "Voluntary context" $D/e | awk '{print $NF}')
    python3 -c "a='$v0'.split(); b='$v1'.split(); print('   run $r: prompt eval %8s tok/s | major faults %s | ctx sw vol %s invol %s | vmstat d(pgmajfault pgfault numa_hint numa_migr) %s' % ('$pe', '$mf', '$vc', '$ic', ' '.join(str(int(y)-int(x)) for x,y in zip(a,b))))"
    echo "      top: $(cat $D/ps.txt)"
  done; rm -rf $D ;;
dsZP)
  # SET_ROWS / GDN waits at depth 32k (dsZN: every cache_v SET_ROWS has one thread at 20.0 or 30.0 ms while the mean is ~5 ms:
  # 10 ms quanta = a thread preempted, or first-touch faults on KV pages with THP compaction). THP settings, then the depth-32k
  # pp1024 timeline under: default, GGML_SDOT_NUMA_MOVE=0, GGML_ROWS_AHEAD=0: graph span, SET_ROWS max / wait, GDN wait  ~35 min
  for f in enabled defrag khugepaged/defrag; do printf "   THP %-18s %s\n" $f "$(cat /sys/kernel/mm/transparent_hugepage/$f 2>/dev/null)"; done
  grep -E "thp_fault_alloc|thp_fault_fallback|compact_stall|compact_fail" /proc/vmstat | tr '\n' ' ' | sed 's/^/   vmstat before: /'; echo
  D=/tmp/dszp-$$; mkdir -p $D
  for arm in "GGML_SDOT_NUMA_MOVE=1" "GGML_SDOT_NUMA_MOVE=0" "GGML_SDOT_NUMA_MOVE=1 GGML_ROWS_AHEAD=0"; do rm -f $D/tl.csv
    env $arm GGML_TL=34 GGML_TL_FILE=$D/tl.csv timeout -s KILL 1200 $BENCH -p 1024 -n 0 -d 32768 -ub 1024 -r 1 > /dev/null 2>&1
    echo "== $arm"; [ -s $D/tl.csv ] && python3 - $D/tl.csv <<'PYEOF'
import sys, collections
rows = [l.rstrip('\n').split(',') for l in open(sys.argv[1]) if l[0].isdigit()]
span = max(float(r[11]) for r in rows) - min(float(r[9]) for r in rows)
t0 = [r for r in rows if r[0] == '0']
w = collections.Counter(); c = collections.Counter()
for r in t0: w[r[2]] += float(r[11]) - float(r[10]); c[r[2]] += float(r[10]) - float(r[9])
mx = collections.defaultdict(float)
for r in rows:
    if r[2] == 'SET_ROWS': mx[r[1]] = max(mx[r[1]], float(r[10]) - float(r[9]))
print('   span %.0f ms; thread-0 wait: SET_ROWS %.0f, GDN %.0f, CPY %.0f ms; SET_ROWS slowest-thread total %.0f ms over %d nodes; FA comp %.0f ms'
      % (span / 1000, w['SET_ROWS'] / 1000, w['GATED_DELTA_NET'] / 1000, w['CPY'] / 1000, sum(mx.values()) / 1000, len(mx), c['FLASH_ATTN_EXT'] / 1000))
PYEOF
  done
  grep -E "thp_fault_alloc|thp_fault_fallback|compact_stall|compact_fail" /proc/vmstat | tr '\n' ' ' | sed 's/^/   vmstat after: /'; echo
  rm -rf $D ;;
dsZL)
  # Multi-sequence prefill (dsZK: llama-batched-bench prefill 765 tok/s with 1 sequence, 163 with 2, 172 with 4; decode fine:
  # 80.9 -> 94.6 aggregate): timelines of the first graphs of a 2-sequence run (-npp 512 -npl 2: one 1024-token ubatch holding
  # two sequences) with the slowest nodes named, and the same for 1 sequence (-npp 1024 -npl 1) as reference         ~10 min
  D=/tmp/dszl-$$; mkdir -p $D
  BB="$B/bin/llama-batched-bench -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lzm auto -c 8192 -b 2048 -ub 1024 -ntg 4"
  for spec in "512 2" "1024 1"; do set -- $spec
    for g in 1 2 3; do rm -f $D/tl.csv
      GGML_TL=$g GGML_TL_FILE=$D/tl.csv GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BB -npp $1 -npl $2 > /dev/null 2>&1
      [ -s $D/tl.csv ] || continue
      span=$(python3 -c "import sys; r=[l.split(',') for l in open('$D/tl.csv') if l[0].isdigit()]; print('%.0f' % ((max(float(x[11]) for x in r)-min(float(x[9]) for x in r))/1000))")
      echo "== npp $1 npl $2, graph $g: span $span ms"
      [ "$span" -gt 200 ] && { python3 a64fx/tools/tl-top.py $D/tl.csv 10; break; }
    done; done
  rm -rf $D ;;
dsZM)
  # RDMA real text vs local (dsZG after the lock: remote real-text prompt eval 486 / 541 tok/s, decode 90.4 / 91.1, while local
  # real text was 784.7 in dsYS and remote llama-bench pp8192 is 770.6). 2 nodes: local x2, remote x2, remote with read-ahead
  # off x1, with the row-cache / prefetch counters; then the op timeline of one remote prefill ubatch (graph 3)       ~25 min
  SRV=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n 2p); [ -z "$SRV" ] && { echo "dsZM needs 2 nodes"; exit 0; }
  F=$(ls "$LLAMA_STAGE_DIR"/llama-stage-*.bin 2>/dev/null | head -n 1); O0=0x$(basename $F .bin | awk -F- '{print $(NF-1)}'); LEN=0x$(basename $F .bin | awk -F- '{print $NF}')
  SL=$HOME/ple-server-$SLURM_JOB_ID.log
  srun -N1 -n1 -w $SRV --overlap --cpus-per-task=48 $B/ple-server "$M" $O0 $LEN 18515 > $SL 2>&1 &
  for t in $(seq 1 240); do grep -q -E "ready|fail|cannot" $SL 2>/dev/null && break; sleep 1; done; grep -q ready $SL || { cat $SL; exit 0; }
  R="GGML_ROWS_REMOTE=$SRV:18515"
  D=/tmp/dszm-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 14000 > $D/prompt.txt
  run() { env GGML_SDOT_NUMA_MOVE=1 GGML_ROWS_PREFETCH_DEBUG=1 "$@" timeout -s KILL 900 $B/bin/llama-completion -m $M $PIN -lm none -c 8192 -ub 1024 -f $D/prompt.txt -n 64 --temp 0 --top-k 1 -no-cnv 2>&1 >/dev/null | grep -E "prompt eval time|  eval time|rows cache" | tail -n 3 | sed 's/[0-9.]* I common_perf_print: *//' | cut -c1-140 | tr '\n' '|'; echo; }
  for r in 1 2; do printf "   local          "; run X=1; printf "   remote         "; run $R; done
  printf "   remote, AHEAD 0 "; run $R GGML_ROWS_AHEAD=0
  printf "   local,  AHEAD 0 "; run GGML_ROWS_AHEAD=0
  for x in local remote; do E="X=1"; [ $x = remote ] && E=$R; rm -f $D/tl.csv
    env GGML_SDOT_NUMA_MOVE=1 $E GGML_TL=3 GGML_TL_FILE=$D/tl.csv timeout -s KILL 900 $B/bin/llama-completion -m $M $PIN -lm none -c 8192 -ub 1024 -f $D/prompt.txt -n 4 --temp 0 --top-k 1 -no-cnv > /dev/null 2>&1
    echo "== timeline graph 3 ($x)"; [ -s $D/tl.csv ] && python3 a64fx/tools/tl-top.py $D/tl.csv 6; done
  rm -rf $D; kill %1 2>/dev/null; true ;;
dsZN)
  # The SET_ROWS wait at depth 32k (dsZJ: 531 ms of the 3.53 s pp1024 graph; some threads compute 375-441 ms in SET_ROWS):
  # timeline of that graph with the slowest nodes named (which cache tensor, shape, type)                       ~15 min
  D=/tmp/dszn-$$; mkdir -p $D
  GGML_TL=34 GGML_TL_FILE=$D/tl.csv GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 1200 $BENCH -p 1024 -n 0 -d 32768 -ub 1024 -r 1 > /dev/null 2>&1
  [ -s $D/tl.csv ] && python3 a64fx/tools/tl-top.py $D/tl.csv 16
  python3 - $D/tl.csv <<'PYEOF'
import sys, collections
rows = [l.rstrip('\n').split(',') for l in open(sys.argv[1]) if l[0].isdigit()]
by = collections.defaultdict(list)
for r in rows:
    if r[2] == 'SET_ROWS': by[(r[1], r[3], r[4] + ',' + r[5] + ',' + r[6], r[7])].append(float(r[10]) - float(r[9]))
print('   SET_ROWS nodes: name, shape, src0 type, max / mean thread compute (ms), threads > 5 us')
for k, v in sorted(by.items(), key=lambda kv: -max(kv[1]))[:12]:
    print('     #%-5s %-26s %-16s %-5s %8.2f / %6.2f  %2d' % (k[0], k[1][:26], k[2], k[3], max(v) / 1000, sum(v) / len(v) / 1000, sum(1 for x in v if x > 5)))
PYEOF
  rm -rf $D ;;
dsZU)
  # Pipeline stage-boundary precision (PIPELINE-PLAN.md): the residual stream entering the cut layers is rounded to FP16 or BF16
  # and back (LLAMA_PIPE_CUT / LLAMA_PIPE_PREC), as a stage boundary shipping it in that format would. KLD vs FP32 (no cut) for
  # P = 2 / 4 / 5 / 10 stage cuts, (1) prefill path: 4 chunks of 4096, -ub 1024; (2) decode path: -ub 1, 2 chunks of 512 ~35 min
  D=/tmp/dszu-$$; mkdir -p $D; cat README.md docs/*.md docs/*/*.md 2>/dev/null | head -c 300000 > $D/t.txt
  run() { local tag=$1 args=$2; local P="$B/bin/llama-perplexity -m $M $PIN -lm mlock -f $D/t.txt $args"
    env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 1200 $P --kl-divergence-base $D/b-$tag.kld > $D/o 2>&1; grep -E "Final estimate" $D/o | tail -n 1 | sed "s/^/   $tag FP32 base  /"
    for prec in f16 bf16; do for cut in 20 10,20,30 8,16,24,32 4,8,12,16,20,24,28,32,36; do
      printf "   %-7s %-4s cut %-26s" $tag $prec $cut
      env GGML_SDOT_NUMA_MOVE=1 LLAMA_PIPE_PREC=$prec LLAMA_PIPE_CUT=$cut timeout -s KILL 1200 $P --kl-divergence-base $D/b-$tag.kld --kl-divergence > $D/o 2>&1
      grep -E "Mean +KLD|Maximum KLD|Same top p|Mean +PPL\(Q\)/PPL" $D/o | sed 's/  */ /g' | tr '\n' '|'; grep -c "nan" $D/o | sed 's/^/ nan-lines /'; done; done; }
  run prefill "-c 4096 -b 1024 -ub 1024 --chunks 4"
  run decode "-c 512 -b 512 -ub 1 --chunks 2"
  rm -rf $D ;;
dsZV|dsZe)
  # dsZe: the same fill with the KV cache locked (now default) and -c 344064 (336,970-token prompt; 409600 locked may not fit)
  # Real long-context fill on one node: ~380k tokens of real text (sources + docs) in one prompt, -c 409600, -ub 1024, mlock,
  # then 32 greedy tokens. Prompt-eval and decode rates at that depth, peak RSS, faults and swap (/usr/bin/time -v), free
  # memory before; prompt length check first (llama-tokenize)                                                    ~60 min
  D=/tmp/dszv-$$; mkdir -p $D; cat docs/*.md docs/*/*.md src/*.cpp src/*.h ggml/src/*.c ggml/src/ggml-cpu/*.c ggml/src/ggml-cpu/*.cpp tools/server/*.cpp 2>/dev/null | head -c 1150000 > $D/p.txt
  wc -c $D/p.txt | sed 's/^/   prompt bytes /'; free -m | sed 's/^/   /'; ulimit -l | sed 's/^/   memlock /'
  [ -x $B/bin/llama-tokenize ] && $B/bin/llama-tokenize -m $M -f $D/p.txt --ids --log-disable 2>/dev/null | tr ',' '\n' | wc -l | sed 's/^/   prompt tokens ~/'
  /usr/bin/time -v -o $D/tv env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 4000 $B/bin/llama-completion -m $M $PIN -lm mlock -c $([ $PART = dsZe ] && echo 344064 || echo 409600) -b 2048 -ub 1024 \
      -f $D/p.txt -n 32 --temp 0 --top-k 1 -no-cnv > $D/out 2> $D/err; echo "   exit $?"
  grep -E "prompt eval time|eval time|total time|failed|error|out of memory|n_ctx|KV self size|kv.*MiB" $D/err | tail -n 12 | sed 's/^/   /'
  grep -E "Maximum resident|Major|Minor|Elapsed|Swaps|Exit status" $D/tv | sed 's/^/   /'
  tail -c 300 $D/out | tr '\n' ' ' | sed 's/^/   tail of output: /'; echo
  rm -rf $D ;;
dsZW)
  # Noise floor for dsZU: the same KLD runs with no rounding (FP32 rerun vs the FP32 base), 3 reruns per path: how much of
  # dsZU's KLD (0.008-0.020 prefill, 0.011-0.039 decode) is run-to-run nondeterminism rather than FP16/BF16 rounding  ~15 min
  D=/tmp/dszw-$$; mkdir -p $D; cat README.md docs/*.md docs/*/*.md 2>/dev/null | head -c 300000 > $D/t.txt
  run() { local tag=$1 args=$2; local P="$B/bin/llama-perplexity -m $M $PIN -lm mlock -f $D/t.txt $args"
    env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 1200 $P --kl-divergence-base $D/b-$tag.kld > $D/o 2>&1; grep -E "Final estimate" $D/o | tail -n 1 | sed "s/^/   $tag FP32 base  /"
    for r in 1 2 3; do printf "   %-7s FP32 rerun %s  " $tag $r
      env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 1200 $P --kl-divergence-base $D/b-$tag.kld --kl-divergence > $D/o 2>&1
      grep -E "Mean +KLD|Maximum KLD|Same top p" $D/o | sed 's/  */ /g' | tr '\n' '|'; echo; done; }
  run prefill "-c 4096 -b 1024 -ub 1024 --chunks 4"
  run decode "-c 512 -b 512 -ub 1 --chunks 2"
  rm -rf $D ;;
dsZX|dsZY)
  # Decode at long depth (dsZV: 337k-token real fill, decode 20.1 tok/s = 49.7 ms/token vs ~11 ms at short depth; dsZT: 62.4
  # tok/s at 120k): op timeline of one decode graph after a depth fill (llama-bench --no-warmup: graphs = depth/1024 fill
  # ubatches, then the tg graphs; GGML_TL = depth/1024 + 3), with tg16 rate. dsZX: d4096 + d131072 (~10 min); dsZY: d262144 (~20 min)
  D=/tmp/dszx-$$; mkdir -p $D
  case $PART in dsZX) DEPTHS="4096 131072" ;; *) DEPTHS="262144" ;; esac
  for d in $DEPTHS; do k=$((d / 1024 + 3)); rm -f $D/tl.csv
    echo "== depth $d: tg16, timeline of graph $k"
    env GGML_SDOT_NUMA_MOVE=1 GGML_TL=$k GGML_TL_FILE=$D/tl.csv timeout -s KILL 2400 $BENCH -p 0 -n 16 -d $d -ub 1024 -r 1 --no-warmup -o jsonl 2> $D/be \
      | python3 -c "import sys,json; [print('   tg16 @ d%d: %.2f tok/s' % ($d, json.loads(l)['avg_ts'])) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "   failed"; tail -n 3 $D/be | sed 's/^/      /'; }
    [ -s $D/tl.csv ] && python3 a64fx/tools/tl-top.py $D/tl.csv 14 || echo "   no timeline"
  done
  rm -rf $D ;;
dsZZ)
  # Why decode FA is dense-cost under llama-bench at depth (dsZX: 18.5 ms per FA layer at d131072, graph 195 ms) but not in the
  # server (dsZT: 62.4 tok/s at 120k) or llama-completion (dsZV: 49.7 ms/token at 337k): GGML_FA_DEC_LOG=1 prints the decode
  # path taken and the visible-key count, (1) llama-bench -d 131072 -n 16, (2) llama-completion, ~125k-token real prompt, -n 16  ~20 min
  D=/tmp/dszz-$$; mkdir -p $D
  echo "== llama-bench -d 131072 -n 16"
  env GGML_SDOT_NUMA_MOVE=1 GGML_FA_DEC_LOG=1 timeout -s KILL 1500 $BENCH -p 0 -n 16 -d 131072 -ub 1024 -r 1 -o jsonl > $D/bo 2> $D/be
  python3 -c "import json; [print('   tg16: %.2f tok/s' % json.loads(l)['avg_ts']) for l in open('$D/bo') if l.startswith('{')]"
  grep FA_DEC $D/be | tail -n 6 | sed 's/^/   /'
  cat src/*.cpp src/models/*.cpp ggml/src/ggml-cpu/*.c 2>/dev/null | head -c 420000 > $D/p.txt
  echo "== llama-completion, $(wc -c < $D/p.txt) bytes prompt"
  env GGML_SDOT_NUMA_MOVE=1 GGML_FA_DEC_LOG=1 timeout -s KILL 1500 $B/bin/llama-completion -m $M $PIN -lm mlock -c 135168 -b 2048 -ub 1024 \
      -f $D/p.txt -n 16 --temp 0 --top-k 1 -no-cnv > /dev/null 2> $D/ce
  grep -E "prompt eval time|  eval time" $D/ce | sed 's/^/   /'
  grep FA_DEC $D/ce | tail -n 6 | sed 's/^/   /'
  rm -rf $D ;;
dsZU2)
  # dsZU follow-up: FP16 and BF16 gave the same KLD per cut (0.008 for one cut, prefill) and FP32 reruns give 0 (dsZW), so is it
  # the rounding or the graph change at the cut? LLAMA_PIPE_PREC=copy: an f32 copy at the same cuts, no rounding         ~25 min
  D=/tmp/dszu2-$$; mkdir -p $D; cat README.md docs/*.md docs/*/*.md 2>/dev/null | head -c 300000 > $D/t.txt
  run() { local tag=$1 args=$2; local P="$B/bin/llama-perplexity -m $M $PIN -lm mlock -f $D/t.txt $args"
    env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 1200 $P --kl-divergence-base $D/b-$tag.kld > $D/o 2>&1; grep -E "Final estimate" $D/o | tail -n 1 | sed "s/^/   $tag FP32 base  /"
    for cut in 20 10,20,30 4,8,12,16,20,24,28,32,36; do printf "   %-7s copy cut %-26s" $tag $cut
      env GGML_SDOT_NUMA_MOVE=1 LLAMA_PIPE_PREC=copy LLAMA_PIPE_CUT=$cut timeout -s KILL 1200 $P --kl-divergence-base $D/b-$tag.kld --kl-divergence > $D/o 2>&1
      grep -E "Mean +KLD|Maximum KLD|Same top p" $D/o | sed 's/  */ /g' | tr '\n' '|'; echo; done; }
  run prefill "-c 4096 -b 1024 -ub 1024 --chunks 4"
  run decode "-c 512 -b 512 -ub 1 --chunks 2"
  rm -rf $D ;;
dsZa)
  # Decode FA at depth is 18 ms per layer with only ~2049 visible keys (dsZZ: bal list 2049, dsZX/dsZY: flat from 131k to 262k)
  # while the same op is 0.07 ms at d4096: hypothesis, the KV cache (anonymous, not locked) is swapped out and the scattered
  # top-k rows come back by swap-in. llama-bench -d 131072 -n 32, without / with GGML_MLOCK_BUFFERS=64 (lock CPU buffers
  # >= 64 MiB): decode graph span and FA time (timeline graph 131), major faults and swap use                      ~15 min
  D=/tmp/dsza-$$; mkdir -p $D
  for cfg in "X=0" "GGML_MLOCK_BUFFERS=64"; do rm -f $D/tl.csv
    echo "== $cfg"; free -m | grep -E "Mem|Swap" | sed 's/^/   before /'
    /usr/bin/time -v -o $D/tv env GGML_SDOT_NUMA_MOVE=1 $cfg GGML_TL=131 GGML_TL_FILE=$D/tl.csv timeout -s KILL 1500 $BENCH -p 0 -n 32 -d 131072 -ub 1024 -r 1 --no-warmup -o jsonl > $D/bo 2> $D/be
    python3 -c "import json; [print('   tg32: %.2f tok/s (includes first-call overhead)' % json.loads(l)['avg_ts']) for l in open('$D/bo') if l.startswith('{')]"
    grep -E "locked a|mlock of" $D/be | sort | uniq -c | head -5 | sed 's/^/   /'
    grep -E "Maximum resident|Major|Swaps" $D/tv | sed 's/^/   /'
    free -m | grep -E "Swap" | sed 's/^/   after  /'
    [ -s $D/tl.csv ] && python3 a64fx/tools/tl-top.py $D/tl.csv 4 | head -8
  done
  rm -rf $D ;;
dsZb|dsZc|dsZd|dsZf)
  # Decode vs depth with the KV cache locked (GGML_MLOCK_BUFFERS=64, now default; dsZa: d131k 138 -> 15.2 ms per token):
  # decode graph span from the timeline of graph depth/1024 + 3 (llama-bench --no-warmup), peak RSS and major faults.
  # dsZb: d4096, d32768, d131072 (~15 min); dsZc: d262144 (~25 min); dsZd: d393216 (does a 384k KV fit locked? ~40 min)
  D=/tmp/dszb-$$; mkdir -p $D
  case $PART in dsZb) DEPTHS="4096 32768 131072" ;; dsZc) DEPTHS="262144" ;; dsZf) DEPTHS="327680" ;; *) DEPTHS="393216" ;; esac
  for d in $DEPTHS; do k=$((d / 1024 + 3)); rm -f $D/tl.csv
    /usr/bin/time -v -o $D/tv env GGML_SDOT_NUMA_MOVE=1 GGML_TL=$k GGML_TL_FILE=$D/tl.csv timeout -s KILL 3600 $BENCH -p 0 -n 32 -d $d -ub 1024 -r 1 --no-warmup -o jsonl > $D/bo 2> $D/be
    sp=$( [ -s $D/tl.csv ] && python3 -c "r=[l.split(',') for l in open('$D/tl.csv') if l[0].isdigit()]; print('%.2f' % ((max(float(x[11]) for x in r)-min(float(x[9]) for x in r))/1000))" || echo NA)
    fa=$( [ -s $D/tl.csv ] && python3 -c "r=[l.split(',') for l in open('$D/tl.csv') if l[0]=='0' and l.split(',')[2]=='FLASH_ATTN_EXT']; print('%.2f' % (sum(float(x[11])-float(x[9]) for x in r)/1000))" || echo NA)
    echo "   depth $d: decode graph $sp ms (FA $fa ms) | $(grep -E 'Maximum resident' $D/tv | sed 's/.*: //') kB peak | $(grep -E 'Major' $D/tv | sed 's/.*: //') major faults | $(grep -c 'locked a' $D/be) buffers locked"
    grep -E "mlock of|failed|out of memory" $D/be | head -3 | sed 's/^/      /'
    [ "$sp" = NA ] && { echo "      stderr tail:"; tail -n 12 $D/be | sed 's/^/        /'; }
  done
  rm -rf $D ;;
dsZg|dsZh)
  # Long-context prefill profile with the KV cache locked: pp4096 after a depth fill (llama-bench --no-warmup -r 1), rate and the op
  # timeline of one prefill ubatch (graph depth/1024 + 2), peak RSS, major faults. dsZg: d32768 (~8 min); dsZh: d131072 (~15 min)
  D=/tmp/dszg-$$; mkdir -p $D
  case $PART in dsZg) d=32768 ;; *) d=131072 ;; esac; k=$((d / 1024 + 2))
  /usr/bin/time -v -o $D/tv env GGML_SDOT_NUMA_MOVE=1 GGML_TL=$k GGML_TL_FILE=$D/tl.csv timeout -s KILL 2400 $BENCH -p 4096 -n 0 -d $d -ub 1024 -r 1 --no-warmup -o jsonl > $D/bo 2> $D/be
  python3 -c "import json; [print('   pp4096 @ d$d: %.1f tok/s' % json.loads(l)['avg_ts']) for l in open('$D/bo') if l.startswith('{')]" | grep . || { echo "   failed"; tail -n 8 $D/be | sed 's/^/      /'; }
  grep -E "Maximum resident|Major" $D/tv | sed 's/^/   /'
  [ -s $D/tl.csv ] && python3 a64fx/tools/tl-top.py $D/tl.csv 12 || echo "   no timeline"
  rm -rf $D ;;
dsZi|dsZj)
  # LI-TB (GGML_LI_TB=1): the lightning indexer packs 16/H tokens into the 16 lanes (H = 4 heads used 4 of 16 lanes). dsZh: indexer
  # 1072 ms of a 3050 ms pp ubatch at d131072. dsZi: pp4096 @ d131072, LI_TB 0 vs 1, indexer time from the timeline (~20 min).
  # dsZj: test-li (correctness + LI_BENCH H=4 T=1024 NKV=8768), pp4096 @ d32768 0 vs 1, KLD LI_TB=1 vs 0 (4 x 4096)  (~15 min)
  D=/tmp/dszi-$$; mkdir -p $D
  if [ $PART = dsZj ]; then
    for x in 0 1; do echo "   test-li GGML_LI_TB=$x: $(GGML_LI_TB=$x LI_BENCH_REPS=5 timeout -s KILL 600 $B/test-li 2>&1 | grep -E 'H=4 T=1024|ALL OK|FAIL' | tr '\n' ' ')"; done
    d=32768
  else d=131072; fi
  k=$((d / 1024 + 2))
  for x in 0 1; do rm -f $D/tl.csv
    env GGML_SDOT_NUMA_MOVE=1 GGML_LI_TB=$x GGML_TL=$k GGML_TL_FILE=$D/tl.csv timeout -s KILL 2400 $BENCH -p 4096 -n 0 -d $d -ub 1024 -r 1 --no-warmup -o jsonl > $D/bo 2> $D/be
    r=$(python3 -c "import json; [print('%.1f' % json.loads(l)['avg_ts']) for l in open('$D/bo') if l.startswith('{')]")
    li=$( [ -s $D/tl.csv ] && python3 -c "r=[l.split(',') for l in open('$D/tl.csv') if l[0]=='0' and l.split(',')[2]=='LIGHTNING_INDEXER']; print('%.1f' % (sum(float(x[11])-float(x[9]) for x in r)/1000))" || echo NA)
    sp=$( [ -s $D/tl.csv ] && python3 -c "r=[l.split(',') for l in open('$D/tl.csv') if l[0].isdigit()]; print('%.1f' % ((max(float(x[11]) for x in r)-min(float(x[9]) for x in r))/1000))" || echo NA)
    echo "   pp4096 @ d$d GGML_LI_TB=$x: ${r:-failed} tok/s | ubatch $sp ms, indexer $li ms"
  done
  if [ $PART = dsZj ]; then
    cat README.md docs/*.md docs/*/*.md 2>/dev/null | head -c 300000 > $D/t.txt
    P="$B/bin/llama-perplexity -m $M $PIN -lm mlock -f $D/t.txt -c 4096 -b 1024 -ub 1024 --chunks 4"
    env GGML_SDOT_NUMA_MOVE=1 GGML_LI_TB=0 timeout -s KILL 1200 $P --kl-divergence-base $D/b.kld > $D/o 2>&1; grep -E "Final estimate" $D/o | tail -n 1 | sed 's/^/   LI_TB=0 base /'
    env GGML_SDOT_NUMA_MOVE=1 GGML_LI_TB=1 timeout -s KILL 1200 $P --kl-divergence-base $D/b.kld --kl-divergence > $D/o 2>&1
    echo "   LI_TB=1 vs 0: $(grep -E 'Mean +KLD|Maximum KLD|Same top p' $D/o | sed 's/  */ /g' | tr '\n' '|')"
  fi
  rm -rf $D ;;
dsZl)
  # Prefill at d131072 after LI-TB: full op table + top nodes of one ubatch (where do FA 657 ms and CUSTOM l_last-39 114 ms go),
  # and the sparse-prefill union sizes (GGML_FA_PSPARSE_LOG=1: visible keys per 4-query block vs the 2048 each query needs) ~12 min
  D=/tmp/dszl-$$; mkdir -p $D; d=131072; k=$((d / 1024 + 2))
  env GGML_SDOT_NUMA_MOVE=1 GGML_FA_PSPARSE_LOG=1 GGML_TL=$k GGML_TL_FILE=$D/tl.csv timeout -s KILL 2400 $BENCH -p 4096 -n 0 -d $d -ub 1024 -r 1 --no-warmup -o jsonl > $D/bo 2> $D/be
  python3 -c "import json; [print('   pp4096 @ d$d: %.1f tok/s' % json.loads(l)['avg_ts']) for l in open('$D/bo') if l.startswith('{')]"
  grep -i "psparse" $D/be | tail -n 12 | sed 's/^/   /'
  [ -s $D/tl.csv ] && python3 a64fx/tools/tl-top.py $D/tl.csv 24 || echo "   no timeline"
  rm -rf $D ;;
dsZm)
  # Sparse-prefill waste: per 4-query block the union of visible keys (dsZl: ~5500 at d131k) vs one query's own and a query
  # pair's union (GGML_FA_PSPARSE_LOG=1), pp1024 after d32768 and d131072: decides whether a 2-query FA-T block pays    ~15 min
  for d in 32768 131072; do
    env GGML_SDOT_NUMA_MOVE=1 GGML_FA_PSPARSE_LOG=1 timeout -s KILL 2400 $BENCH -p 1024 -n 0 -d $d -ub 1024 -r 1 --no-warmup -o jsonl 2>&1 >/dev/null | grep FA_PSPARSE | tail -n 3 | sed "s/^/   d$d /"
  done ;;
dsZo|dsZp)
  # PSPARSE_QB2: sparse prefill in 2-query blocks (16 rows, one lane vector) instead of 4 (dsZm: pair union ~3300 vs 4-block
  # ~5500 keys, per query 2049). pp4096 after a depth fill, GGML_FA_PSPARSE_QB2 0 vs 1, FA time from the ubatch timeline.
  # dsZo: d131072 (~20 min); dsZp: d32768 + KLD QB2=1 vs 0 with psparse forced at -c 4096 (GGML_FA_PSPARSE_MIN=1025) (~20 min)
  D=/tmp/dszo-$$; mkdir -p $D
  case $PART in dsZo) d=131072 ;; *) d=32768 ;; esac; k=$((d / 1024 + 2))
  for x in 0 1; do rm -f $D/tl.csv
    env GGML_SDOT_NUMA_MOVE=1 GGML_FA_PSPARSE_QB2=$x GGML_TL=$k GGML_TL_FILE=$D/tl.csv timeout -s KILL 2400 $BENCH -p 4096 -n 0 -d $d -ub 1024 -r 1 --no-warmup -o jsonl > $D/bo 2> $D/be
    r=$(python3 -c "import json; [print('%.1f' % json.loads(l)['avg_ts']) for l in open('$D/bo') if l.startswith('{')]")
    fa=$( [ -s $D/tl.csv ] && python3 -c "r=[l.split(',') for l in open('$D/tl.csv') if l[0]=='0' and l.split(',')[2]=='FLASH_ATTN_EXT']; print('%.1f' % (sum(float(x[11])-float(x[9]) for x in r)/1000))" || echo NA)
    sp=$( [ -s $D/tl.csv ] && python3 -c "r=[l.split(',') for l in open('$D/tl.csv') if l[0].isdigit()]; print('%.1f' % ((max(float(x[11]) for x in r)-min(float(x[9]) for x in r))/1000))" || echo NA)
    echo "   pp4096 @ d$d QB2=$x: ${r:-failed} tok/s | ubatch $sp ms, FA $fa ms"
  done
  if [ $PART = dsZp ]; then
    cat README.md docs/*.md docs/*/*.md 2>/dev/null | head -c 300000 > $D/t.txt
    P="$B/bin/llama-perplexity -m $M $PIN -lm mlock -f $D/t.txt -c 4096 -b 1024 -ub 1024 --chunks 4"
    env GGML_SDOT_NUMA_MOVE=1 GGML_FA_PSPARSE_MIN=1025 GGML_FA_PSPARSE_QB2=0 timeout -s KILL 1200 $P --kl-divergence-base $D/b.kld > $D/o 2>&1; grep -E "Final estimate" $D/o | tail -n 1 | sed 's/^/   QB2=0 base /'
    env GGML_SDOT_NUMA_MOVE=1 GGML_FA_PSPARSE_MIN=1025 GGML_FA_PSPARSE_QB2=1 timeout -s KILL 1200 $P --kl-divergence-base $D/b.kld --kl-divergence > $D/o 2>&1
    echo "   QB2=1 vs 0: $(grep -E 'Mean +KLD|Maximum KLD|Same top p' $D/o | sed 's/  */ /g' | tr '\n' '|')"
  fi
  rm -rf $D ;;
dsZq)
  # Short-context regression check vs q095 dsYU (commit a80af1d, 2026-12-21: tg64 d0 98.63 / 99.01, pp4096 -ub 1024 847.08 tok/s),
  # same llama-bench commands, three load configs: A -lm none (yesterday), B -lm mlock, C -lm mlock + GGML_MLOCK_BUFFERS=64 (today's
  # bench default). tg64 d0 -r 3, pp512 -r 3, pp4096 -ub 1024 -r 2                                                    ~20 min
  for cfg in "A none -1" "B mlock -1" "C mlock 64"; do set -- $cfg
    for t in "-p 0 -n 64 -r 3" "-p 512 -n 0 -r 3" "-p 4096 -n 0 -ub 1024 -r 2"; do
      r=$(env GGML_SDOT_NUMA_MOVE=1 GGML_MLOCK_BUFFERS=$3 timeout -s KILL 1500 $BENCH0 -lm $2 $t -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]")
      echo "   $1 -lm $2 buffers $3 | $t: ${r:-failed} tok/s"
    done
  done ;;
dsZr)
  # Buffer locking scoped to the memory modules (KV cache, recurrent and indexer state; compute buffers no longer locked). q121:
  # locking all buffers >= 64 MiB cost tg64 d0 99.1 -> 93.8 tok/s. Same node: A (-lm none) vs C (-lm mlock + GGML_MLOCK_BUFFERS=64,
  # scoped) short-context tg64 d0 / pp512 / pp4096, then C decode at d131072 (must stay ~15 ms per token, dsZa)          ~25 min
  for cfg in "A none -1" "C mlock 64"; do set -- $cfg
    for t in "-p 0 -n 64 -r 3" "-p 512 -n 0 -r 3" "-p 4096 -n 0 -ub 1024 -r 2"; do
      r=$(env GGML_SDOT_NUMA_MOVE=1 GGML_MLOCK_BUFFERS=$3 timeout -s KILL 1500 $BENCH0 -lm $2 $t -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]")
      echo "   $1 -lm $2 buffers $3 | $t: ${r:-failed} tok/s"
    done
  done
  D=/tmp/dszr-$$; mkdir -p $D; d=131072; k=$((d / 1024 + 3))
  /usr/bin/time -v -o $D/tv env GGML_SDOT_NUMA_MOVE=1 GGML_MLOCK_BUFFERS=64 GGML_TL=$k GGML_TL_FILE=$D/tl.csv timeout -s KILL 2400 $BENCH0 -lm mlock -p 0 -n 32 -d $d -ub 1024 -r 1 --no-warmup -o jsonl > /dev/null 2> $D/be
  sp=$( [ -s $D/tl.csv ] && python3 -c "r=[l.split(',') for l in open('$D/tl.csv') if l[0].isdigit()]; print('%.2f' % ((max(float(x[11]) for x in r)-min(float(x[9]) for x in r))/1000))" || echo NA)
  echo "   C decode @ d$d: graph $sp ms | $(grep -E 'Major' $D/tv | sed 's/.*: //') major faults | $(grep -E 'Maximum resident' $D/tv | sed 's/.*: //') kB peak"
  rm -rf $D ;;
dsZs)
  # Compute buffers locked too (LLAMA_MLOCK_COMPUTE=1), repack buffer not: does decode at d131k return to ~15 ms (q122 memory
  # modules only: 20.9 ms, 33k major faults) without the short-context loss (q121 all buffers: tg64 93.8; q122 scoped: 98.9)?
  # tg64 d0 -r 3, pp4096 -r 2, then decode @ d131072 timeline                                                         ~20 min
  for t in "-p 0 -n 64 -r 3" "-p 4096 -n 0 -ub 1024 -r 2"; do
    r=$(env GGML_SDOT_NUMA_MOVE=1 GGML_MLOCK_BUFFERS=64 LLAMA_MLOCK_COMPUTE=1 timeout -s KILL 1500 $BENCH0 -lm mlock $t -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]")
    echo "   memory + compute locked | $t: ${r:-failed} tok/s"
  done
  D=/tmp/dszs2-$$; mkdir -p $D; d=131072; k=$((d / 1024 + 3))
  /usr/bin/time -v -o $D/tv env GGML_SDOT_NUMA_MOVE=1 GGML_MLOCK_BUFFERS=64 LLAMA_MLOCK_COMPUTE=1 GGML_TL=$k GGML_TL_FILE=$D/tl.csv timeout -s KILL 2400 $BENCH0 -lm mlock -p 0 -n 32 -d $d -ub 1024 -r 1 --no-warmup -o jsonl > /dev/null 2> $D/be
  sp=$( [ -s $D/tl.csv ] && python3 -c "r=[l.split(',') for l in open('$D/tl.csv') if l[0].isdigit()]; print('%.2f' % ((max(float(x[11]) for x in r)-min(float(x[9]) for x in r))/1000))" || echo NA)
  echo "   decode @ d$d: graph $sp ms | $(grep -E 'Major' $D/tv | sed 's/.*: //') major faults | $(grep -E 'Maximum resident' $D/tv | sed 's/.*: //') kB peak"
  rm -rf $D ;;
dsZt)
  # Prefill at d131072 with the new lock default (KV + compute locked, repack not) and the indexer's dynamic unit queue
  # (GGML_LI_TB_DYN 0 vs 1): pp4096 rate, ubatch span, indexer and CUSTOM ms, the l_last-39 node (80-114 ms in dsZh/dsZl)  ~25 min
  D=/tmp/dszt2-$$; mkdir -p $D; d=131072; k=$((d / 1024 + 2))
  for x in 0 1; do rm -f $D/tl.csv
    env GGML_SDOT_NUMA_MOVE=1 GGML_LI_TB_DYN=$x GGML_TL=$k GGML_TL_FILE=$D/tl.csv timeout -s KILL 2400 $BENCH -p 4096 -n 0 -d $d -ub 1024 -r 1 --no-warmup -o jsonl > $D/bo 2> $D/be
    r=$(python3 -c "import json; [print('%.1f' % json.loads(l)['avg_ts']) for l in open('$D/bo') if l.startswith('{')]")
    echo "   pp4096 @ d$d LI_TB_DYN=$x: ${r:-failed} tok/s"
    [ -s $D/tl.csv ] && python3 a64fx/tools/tl-top.py $D/tl.csv 6 | grep -E "span|LIGHTNING|CUSTOM|FLASH|MUL_MAT|l_last|#" | head -12
  done
  rm -rf $D ;;
dsZu3)
  # The last layer's CUSTOM l_last-39 (ffn_half engine at 1 output token in a 1024-token ubatch) costs 80-114 ms at d131k (dsZh,
  # dsZl, dsZt) and little at d32k: LLAMA_FFN_HALF=0 (separate nodes) vs 1 at d131072, with LLAMA_MOE_ENGINE_DEBUG; timeline
  # top nodes and the l_last / ffn_moe_out nodes of layer 39                                                          ~25 min
  D=/tmp/dszu3-$$; mkdir -p $D; d=131072; k=$((d / 1024 + 2))
  for x in 1 0; do rm -f $D/tl.csv
    env GGML_SDOT_NUMA_MOVE=1 LLAMA_FFN_HALF=$x GGML_TL=$k GGML_TL_FILE=$D/tl.csv timeout -s KILL 2400 $BENCH -p 4096 -n 0 -d $d -ub 1024 -r 1 --no-warmup -o jsonl > $D/bo 2> $D/be
    r=$(python3 -c "import json; [print('%.1f' % json.loads(l)['avg_ts']) for l in open('$D/bo') if l.startswith('{')]")
    echo "   pp4096 @ d$d LLAMA_FFN_HALF=$x: ${r:-failed} tok/s"
    [ -s $D/tl.csv ] && python3 a64fx/tools/tl-top.py $D/tl.csv 8 | grep -E "span|CUSTOM|MUL_MAT_ID|#" | head -10
    [ -s $D/tl.csv ] && python3 -c "
import collections
r=[l.rstrip('\n').split(',') for l in open('$D/tl.csv') if l[0].isdigit()]
nm=collections.defaultdict(float)
for x in r:
    if x[3].endswith('-39'): nm[x[3]+' '+x[2]]=max(nm[x[3]+' '+x[2]], (float(x[10])-float(x[9]))/1000)
for k,v in sorted(nm.items(), key=lambda t:-t[1])[:8]: print('      layer39 %-40s max %.2f ms' % (k,v))"
  done
  rm -rf $D ;;
dsZv)
  # LLAMA_CROP_LATE: in prefill ubatches the last layer runs on all rows and the non-output rows are dropped after it (q125: the
  # one-row tail through the one-token engines cost 80-114 ms per ubatch at d131k). pp4096 @ d131072 and pp4096 / pp512 @ d0,
  # CROP_LATE 0 vs 1, layer-39 node times; greedy 64-token continuation of a 3k prompt compared between the two           ~30 min
  D=/tmp/dszv2-$$; mkdir -p $D; d=131072; k=$((d / 1024 + 2))
  for x in 0 1; do rm -f $D/tl.csv
    env GGML_SDOT_NUMA_MOVE=1 LLAMA_CROP_LATE=$x GGML_TL=$k GGML_TL_FILE=$D/tl.csv timeout -s KILL 2400 $BENCH -p 4096 -n 0 -d $d -ub 1024 -r 1 --no-warmup -o jsonl > $D/bo 2> $D/be
    r=$(python3 -c "import json; [print('%.1f' % json.loads(l)['avg_ts']) for l in open('$D/bo') if l.startswith('{')]")
    sp=$( [ -s $D/tl.csv ] && python3 -c "r=[l.split(',') for l in open('$D/tl.csv') if l[0].isdigit()]; print('%.1f' % ((max(float(x[11]) for x in r)-min(float(x[9]) for x in r))/1000))" || echo NA)
    l39=$( [ -s $D/tl.csv ] && python3 -c "r=[l.split(',') for l in open('$D/tl.csv') if l[0]=='0' and l.split(',')[3].endswith('-39')]; print('%.1f' % (sum(float(x[11])-float(x[9]) for x in r)/1000))" || echo NA)
    echo "   pp4096 @ d$d CROP_LATE=$x: ${r:-failed} tok/s | ubatch $sp ms, layer-39 nodes $l39 ms (thread 0, incl. wait)"
    for t in "-p 4096 -n 0 -ub 1024 -r 2" "-p 512 -n 0 -r 3"; do
      r=$(env GGML_SDOT_NUMA_MOVE=1 LLAMA_CROP_LATE=$x timeout -s KILL 1500 $BENCH $t -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]")
      echo "      d0 $t: ${r:-failed} tok/s"
    done
  done
  cat README.md docs/*.md 2>/dev/null | head -c 10000 > $D/p.txt
  for x in 0 1; do env GGML_SDOT_NUMA_MOVE=1 LLAMA_CROP_LATE=$x timeout -s KILL 900 $B/bin/llama-completion -m $M $PIN -lm mlock -c 8192 -b 2048 -ub 1024 -f $D/p.txt -n 64 --temp 0 --top-k 1 -no-cnv 2>/dev/null | tail -c 400 > $D/out$x; done
  cmp -s $D/out0 $D/out1 && echo "   greedy continuation: identical" || { echo "   greedy continuation differs:"; tail -c 200 $D/out0 | tr '\n' ' ' | sed 's/^/      0: /'; echo; tail -c 200 $D/out1 | tr '\n' ' ' | sed 's/^/      1: /'; echo; }
  rm -rf $D ;;
dsZw|dsZw2)
  # dsZw2: the same with GGML_LI_I8=2 (one int8 scale per 32-element group of queries and keys) in place of 1
  # LI-TB8 (GGML_LI_I8=1): int8 SDOT indexer (keys quantized once per node, queries per token-head; 4x the f32 MAC rate per lane).
  # qemu test-li: rel_rms 3-5e-3 vs the double reference (int8 rounding). test-li bench H=4 T=1024 NKV=8768, pp4096 @ d131072
  # I8 0 vs 1 with the indexer time, KLD I8=1 vs 0 at -c 16384 (2 chunks; the indexer's top-k decides there)          ~35 min
  D=/tmp/dszw2-$$; mkdir -p $D
  I8ON=$([ $PART = dsZw2 ] && echo 2 || echo 1)
  for x in 0 $I8ON; do echo "   test-li GGML_LI_I8=$x: $(GGML_LI_I8=$x LI_BENCH_REPS=5 timeout -s KILL 600 $B/test-li 2>&1 | grep -E 'H=4 T=1024' | tail -n 1)"; done
  d=131072; k=$((d / 1024 + 2))
  for x in 0 $I8ON; do rm -f $D/tl.csv
    env GGML_SDOT_NUMA_MOVE=1 GGML_LI_I8=$x GGML_TL=$k GGML_TL_FILE=$D/tl.csv timeout -s KILL 2400 $BENCH -p 4096 -n 0 -d $d -ub 1024 -r 1 --no-warmup -o jsonl > $D/bo 2> $D/be
    r=$(python3 -c "import json; [print('%.1f' % json.loads(l)['avg_ts']) for l in open('$D/bo') if l.startswith('{')]")
    li=$( [ -s $D/tl.csv ] && python3 -c "r=[l.split(',') for l in open('$D/tl.csv') if l[0]=='0' and l.split(',')[2]=='LIGHTNING_INDEXER']; print('%.1f' % (sum(float(x[11])-float(x[9]) for x in r)/1000))" || echo NA)
    sp=$( [ -s $D/tl.csv ] && python3 -c "r=[l.split(',') for l in open('$D/tl.csv') if l[0].isdigit()]; print('%.1f' % ((max(float(x[11]) for x in r)-min(float(x[9]) for x in r))/1000))" || echo NA)
    echo "   pp4096 @ d$d GGML_LI_I8=$x: ${r:-failed} tok/s | ubatch $sp ms, indexer $li ms"
  done
  cat README.md docs/*.md docs/*/*.md src/*.cpp 2>/dev/null | head -c 400000 > $D/t.txt
  P="$B/bin/llama-perplexity -m $M $PIN -lm mlock -f $D/t.txt -c 16384 -b 2048 -ub 1024 --chunks 2"
  env GGML_SDOT_NUMA_MOVE=1 GGML_LI_I8=0 timeout -s KILL 1500 $P --kl-divergence-base $D/b.kld > $D/o 2>&1; grep -E "Final estimate" $D/o | tail -n 1 | sed 's/^/   I8=0 base /'
  env GGML_SDOT_NUMA_MOVE=1 GGML_LI_I8=$I8ON timeout -s KILL 1500 $P --kl-divergence-base $D/b.kld --kl-divergence > $D/o 2>&1
  echo "   I8=$I8ON vs 0: $(grep -E 'Mean +KLD|Maximum KLD|Same top p|Mean +PPL\(Q\)/PPL' $D/o | sed 's/  */ /g' | tr '\n' '|')"
  rm -rf $D ;;
dsZx2)
  # Defaults at head (KV + compute locked, LI-TB, PSPARSE_QB2, CROP_LATE gated at 16384 cells): d0 tg64 / pp512 / pp4096 and
  # pp4096 @ d32768 / d131072, one node                                                                               ~30 min
  for t in "-p 0 -n 64 -r 3" "-p 512 -n 0 -r 3" "-p 4096 -n 0 -ub 1024 -r 2" "-p 4096 -n 0 -ub 1024 -d 32768 -r 1 --no-warmup" "-p 4096 -n 0 -ub 1024 -d 131072 -r 1 --no-warmup"; do
    r=$(env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 2400 $BENCH $t -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]")
    echo "   $t: ${r:-failed} tok/s"
  done ;;
dsZx3)
  # q128 pp512 d0 840.8 tok/s vs 922-926 in q121/q122/q126 on the same node: repeat pp512 / pp1024 / pp2048 -r 5 at head with
  # LLAMA_CROP_LATE 1 (gated at 16384) and 0, and GGML_LI_TB 1 / 0                                                    ~15 min
  for e in "X=0" "LLAMA_CROP_LATE=0" "GGML_LI_TB=0" "X=0"; do
    for t in "-p 512 -n 0 -r 5" "-p 1024 -n 0 -r 3" "-p 2048 -n 0 -ub 1024 -r 3"; do
      r=$(env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1500 $BENCH $t -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f +- %.2f' % (json.loads(l)['avg_ts'], json.loads(l)['stddev_ts'])) for l in sys.stdin if l.startswith('{')]")
      echo "   $e | $t: ${r:-failed} tok/s"
    done
  done ;;
dsP0)
  # Pipeline P0 (PIPELINE-PLAN.md), one node: (1) what MPI / IB tools the FX700 nodes have; (2) per-layer cost of one graph for
  # stage balancing (a64fx/tools/tl-layers.py): pp ubatch (1024) at d4096 / d32768 / d131072 and decode at d4096 / d131072 ~30 min
  echo "== MPI and IB tools"
  for c in mpicc mpifcc mpirun mpiexec srun ib_write_bw ib_send_lat ibv_devinfo ibstat; do printf "   %-12s %s\n" $c "$(command -v $c || echo -)"; done
  (module avail 2>&1 | tr -s ' ' '\n' | grep -iE 'mpi|ucx|fj' | sort -u | head -20 | tr '\n' ' ') 2>/dev/null | sed 's/^/   modules: /'; echo
  srun --mpi=list 2>&1 | tr '\n' ' ' | sed 's/^/   srun --mpi=list: /'; echo
  ls -d /opt/FJSV* /usr/mpi/* /opt/openmpi* /opt/hpcx* 2>/dev/null | head -8 | sed 's/^/   /'
  ibv_devinfo 2>/dev/null | grep -E "hca_id|state|active_mtu|link_layer" | head -6 | sed 's/^/   /'
  D=/tmp/dsp0-$$; mkdir -p $D
  for spec in "pp 4096" "pp 32768" "pp 131072" "tg 4096" "tg 131072"; do set -- $spec; d=$2; rm -f $D/tl.csv
    if [ $1 = pp ]; then k=$((d / 1024 + 1)); t="-p 2048 -n 0"; else k=$((d / 1024 + 3)); t="-p 0 -n 8"; fi
    env GGML_SDOT_NUMA_MOVE=1 GGML_TL=$k GGML_TL_FILE=$D/tl.csv timeout -s KILL 2400 $BENCH $t -d $d -ub 1024 -r 1 --no-warmup -o jsonl > /dev/null 2> $D/be
    echo "== $1 at depth $d (graph $k)"
    [ -s $D/tl.csv ] && python3 a64fx/tools/tl-layers.py $D/tl.csv || { echo "   no timeline"; tail -n 3 $D/be | sed 's/^/      /'; }
  done
  rm -rf $D ;;
dsP1)
  # Pipeline P0, two nodes: point-to-point latency / bandwidth 8 B .. 64 MiB between two FX700 nodes (stage boundary: a 1024-token
  # ubatch of the hc residual is tens of MiB, a decode token tens of KiB). MPI ping-pong if mpicc and srun --mpi work, else
  # perftest (ib_send_lat / ib_write_bw) between the two nodes                                                       ~10 min
  D=$HOME/dsp1-$$; mkdir -p $D
  scontrol show hostnames "$SLURM_JOB_NODELIST" | tr '\n' ' ' | sed 's/^/   nodes: /'; echo
  if command -v mpicc > /dev/null; then
    mpicc -O2 -o $D/pp a64fx/tools/mpi-pingpong.c > $D/cc 2>&1 && echo "   mpicc OK" || { echo "   mpicc failed:"; tail -n 5 $D/cc | sed 's/^/      /'; }
    for m in pmix pmi2 none; do
      [ -x $D/pp ] || break
      echo "== srun --mpi=$m"
      timeout 300 srun --mpi=$m -N 2 --ntasks-per-node=1 $D/pp > $D/o 2>&1; tail -n 16 $D/o | sed 's/^/   /'
      grep -q "GB/s" $D/o && break
    done
  else echo "   no mpicc"; fi
  if command -v ib_write_bw > /dev/null; then
    H1=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n 1p)
    for t in ib_send_lat ib_write_bw; do
      echo "== $t (server ${H1}, client on the second node)"
      srun -N 1 -n 1 -w $H1 timeout 120 $t -a -F > $D/s 2>&1 &
      sleep 3
      srun -N 1 -n 1 -x $H1 timeout 120 $t -a -F $H1 > $D/c 2>&1; wait
      grep -E "^ +[0-9]+ " $D/c | awk '{print "   " $0}' | head -24
    done
  else echo "   no perftest"; fi
  rm -rf $D ;;
dsZy)
  # Persistent SSD prompt cache across server launches (LLAMA_CACHE_DISK_PERSIST, default on). Launch 1: conversation A (16k, 2
  # turns), B / C / D 16k (A goes to the SSD), then SIGTERM (RAM entries written at shutdown). Between launches: a stale .tmp (an
  # interrupted write) and one byte flipped in the newest file. Launch 2: the scan log, A turn 3 (should restore from the SSD,
  # hash checked), C turn 2 (the damaged file: hash mismatch, full prefill), D turn 2 (in a slot at SIGTERM: idle slots are
  # saved at shutdown), new E. All at -c 196608, everything locked   ~40 min
  [ -x $B/bin/llama-server ] || { echo "llama-server not built"; exit 0; }
  D=/tmp/dszy-$$; PC=$LLAMA_STAGE_DIR/pcache-persist; mkdir -p $D; rm -rf $PC; mkdir -p $PC
  cat docs/*.md docs/*/*.md src/*.cpp src/*.h common/*.cpp ggml/src/*.c ggml/src/ggml-cpu/*.c ggml/src/ggml-cpu/*.cpp tools/server/*.cpp 2>/dev/null > $D/corpus.txt
  port=18911
  start() { (exec env GGML_SDOT_NUMA_MOVE=1 GGML_MLOCK_BUFFERS=64 LLAMA_CACHE_DISK=$PC LLAMA_CACHE_DISK_MIB=65536 $B/bin/llama-server -m $M $PIN -lm mlock -c 196608 -b 2048 -ub 1024 --parallel 4 --cont-batching --cache-ram 1024 --ctx-checkpoints 4 --host 127.0.0.1 --port $port) > $1 2>&1 &
    spid=$!; for t in $(seq 1 600); do curl -s 127.0.0.1:$port/health 2>/dev/null | grep -q ok && break; sleep 1; done; }
  cat > $D/drv.py <<'PYEOF'
import sys, json, time, urllib.request
port, d, phase = sys.argv[1], sys.argv[2], sys.argv[3]
corpus = open(f"{d}/corpus.txt", errors="ignore").read()
CPT = 3.4
def ask(tag, prompt, n=48):
    body = json.dumps({"prompt": prompt, "n_predict": n, "temperature": 0, "cache_prompt": True}).encode()
    t0 = time.time()
    r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/completion", body, {"Content-Type": "application/json"}), timeout=3600)
    j = json.loads(r.read()); tm = j.get("timings", {})
    print("   %-12s prompt %6d (cached %6s) processed %6d in %7.2f s | wall %6.1f s" % (tag, j.get("tokens_evaluated", 0), tm.get("cache_n", "-"),
          tm.get("prompt_n", 0), tm.get("prompt_ms", 0) / 1000, time.time() - t0), flush=True)
    return j.get("content", "")
def chunk(i, ntok): return corpus[int(i * CPT): int((i + ntok) * CPT)]
st = f"{d}/convs.json"
if phase == "1":
    A = "Read the following material and answer the questions after it.\n\n" + chunk(0, 16000) + "\n\nQuestion 1: summarize.\nAnswer:"
    A += ask("A turn 1", A)
    A += "\n\nAdditional material:\n" + chunk(16000, 1000) + "\n\nQuestion 2: what changes?\nAnswer:"
    A += ask("A turn 2", A)
    conv = {"A": A}
    for k, name in enumerate("BCD"):
        p = f"Conversation {name}.\n\n" + chunk(20000 + k * 16500, 16000) + "\n\nSummarize.\nAnswer:"
        conv[name] = p + ask(f"{name} 16k", p)
    json.dump(conv, open(st, "w"))
else:
    conv = json.load(open(st))
    ask("A turn 3", conv["A"] + "\n\nAdditional material:\n" + chunk(17000, 1000) + "\n\nQuestion 3: anything else?\nAnswer:")
    ask("C turn 2", conv["C"] + "\n\nFollow-up: list three details.\nAnswer:")   # damaged file: hash mismatch, full prefill
    ask("D turn 2", conv["D"] + "\n\nFollow-up: list three details.\nAnswer:")   # D sat in a slot at SIGTERM: saved at shutdown
    ask("B turn 2", conv["B"] + "\n\nFollow-up: list three details.\nAnswer:")
    ask("E 16k (new)", "Conversation E.\n\n" + chunk(90000, 16000) + "\n\nSummarize.\nAnswer:")
PYEOF
  echo "== launch 1"
  start $D/srv1.log; python3 $D/drv.py $port $D 1
  t0=$(date +%s.%N); kill -TERM $spid; wait $spid 2>/dev/null; echo "   SIGTERM -> exit in $(python3 -c "import time; print('%.1f' % (time.time() - $t0))") s"
  grep -E "SSD|prompt cache|next launch" $D/srv1.log | sed 's/^[0-9.]* [IWE] //' | cut -c1-150 | tail -n 9 | sed 's/^/   /'
  ls -la --time-style=+%T $PC | tail -n +2 | awk '{print "   " $5 "  " $6 "  " $7}'
  echo "== between launches: stale tmp + one byte flipped in the largest .bin (C)"
  echo partial > $PC/pc-00000000deadbeef.12345.tmp
  NEW=$(ls -S $PC/pc-*.bin | head -n 1)   # the largest file: conversation C, which launch 2 asks for
  python3 - "$NEW" <<'PYEOF'
import sys, os
p = sys.argv[1]; n = os.path.getsize(p); off = n - n // 3
with open(p, "r+b") as f:
    f.seek(off); b = f.read(1); f.seek(off); f.write(bytes([b[0] ^ 0x5A]))
print("   flipped byte %d of %s (%d bytes)" % (off, os.path.basename(p), n))
PYEOF
  echo "== launch 2"
  start $D/srv2.log
  grep -E "SSD tier opened|another server" $D/srv2.log | sed 's/^[0-9.]* [IWE] //' | cut -c1-220 | sed 's/^/   /'
  python3 $D/drv.py $port $D 2
  grep -E "restored|hash mismatch|dropped|failed" $D/srv2.log | sed 's/^[0-9.]* [IWE] //' | cut -c1-150 | sed 's/^/   /'
  kill -TERM $spid; wait $spid 2>/dev/null
  rm -rf $D $PC ;;
dsZz)
  # Decode at depth: LI-D4 (decode indexer, head dim in the lanes, GGML_LI_DEC4) + parallel decode top-k scan (GGML_TOPK_PSCAN),
  # both default on, vs both off. test-topk / test-li correctness + bench, then decode graph span and indexer / TOP_K ms from the
  # timeline at d4096 and d131072, and a greedy 64-token continuation compared between on and off                   ~35 min
  echo "   test-topk: $(timeout -s KILL 600 $B/test-topk 2>&1 | grep -cE ': OK') OK, $(timeout -s KILL 600 $B/test-topk 2>&1 | grep -cE 'FAIL') FAIL"
  TOPK_BENCH=200 timeout -s KILL 600 $B/test-topk 2>&1 | grep -E "BENCH n=(131072|33344)" | sed 's/^/   PSCAN=1 /'
  GGML_TOPK_PSCAN=0 TOPK_BENCH=200 timeout -s KILL 600 $B/test-topk 2>&1 | grep -E "BENCH n=(131072|33344)" | sed 's/^/   PSCAN=0 /'
  echo "   test-li: $(timeout -s KILL 600 $B/test-li 2>&1 | grep -E 'ALL OK|FAIL' | head -n 3 | tr '\n' ' ')"
  D=/tmp/dszz-$$; mkdir -p $D
  for d in 4096 131072; do k=$((d / 1024 + 3))
    for x in 1 0; do rm -f $D/tl.csv
      env GGML_SDOT_NUMA_MOVE=1 GGML_LI_DEC4=$x GGML_TOPK_PSCAN=$x GGML_TL=$k GGML_TL_FILE=$D/tl.csv timeout -s KILL 2400 $BENCH -p 0 -n 32 -d $d -ub 1024 -r 1 --no-warmup -o jsonl > /dev/null 2> $D/be
      [ -s $D/tl.csv ] && python3 - $D/tl.csv $d $x <<'PYEOF' || echo "   no timeline d$d"
import sys
r=[l.split(',') for l in open(sys.argv[1]) if l[0].isdigit()]
sp=(max(float(x[11]) for x in r)-min(float(x[9]) for x in r))/1000
def op(n): return sum(float(x[11])-float(x[9]) for x in r if x[0]=='0' and x[2]==n)/1000
print("   decode @ d%s DEC4+PSCAN=%s: %.2f ms per token | LIGHTNING_INDEXER %.2f ms, TOP_K %.2f ms, FA %.2f ms" % (sys.argv[2], sys.argv[3], sp, op('LIGHTNING_INDEXER'), op('TOP_K'), op('FLASH_ATTN_EXT')))
PYEOF
    done
  done
  cat README.md docs/*.md 2>/dev/null | head -c 10000 > $D/p.txt
  for x in 1 0; do env GGML_SDOT_NUMA_MOVE=1 GGML_LI_DEC4=$x GGML_TOPK_PSCAN=$x timeout -s KILL 900 $B/bin/llama-completion -m $M $PIN -lm mlock -c 8192 -b 2048 -ub 1024 -f $D/p.txt -n 64 --temp 0 --top-k 1 -no-cnv 2>/dev/null | tail -c 400 > $D/out$x; done
  cmp -s $D/out0 $D/out1 && echo "   greedy continuation (d~3k): identical" || echo "   greedy continuation differs (summation order of LI-D4)"
  rm -rf $D ;;
dsZz2)
  # Long-prefill ubatch size at depth: pp4096 @ d131072 with -ub 512 / 1024 / 2048 (larger ubatches amortize weight reads in the
  # expert matmuls; the indexer and sparse FA work per query is unchanged)                                            ~30 min
  for ub in 512 1024 2048; do
    r=$(env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 2400 $BENCH -p 4096 -n 0 -d 131072 -b 4096 -ub $ub -r 1 --no-warmup -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.1f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]")
    echo "   pp4096 @ d131072 -ub $ub: ${r:-failed} tok/s"
  done ;;
dsP2)
  # Pipeline P1 (PIPELINE-PLAN.md): stages in one process (llama_set_pipe_stage; the residual crosses each cut in f32 as the
  # next stage's state embedding). pipe-eval runs a whole-model reference, then the stages, on the same prompt and the same 32
  # greedy steps: worst logit difference, argmax agreement, and each stage's share of the time. Two stages (cut 20) at n_batch
  # 1024, four stages (10,20,30) at 512 (each stage is a context with its own buffers)                               ~25 min
  [ -x $B/pipe-eval ] || echo "   no pipe-eval in this build"
  [ -x $B/pipe-eval ] && cat README.md docs/*.md 2>/dev/null | head -c 20000 > /tmp/dsp2-$$.txt
  env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 1200 $B/pipe-eval $M 20 2048 32 48 1024 /tmp/dsp2-$$.txt 2>/tmp/dsp2-$$.err | sed 's/^/   /' || tail -5 /tmp/dsp2-$$.err
  grep -E "pipeline stage|set_pipe_stage|error|failed|GGML_ASSERT" /tmp/dsp2-$$.err | head -6 | sed 's/^/   err: /'
  env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 1200 $B/pipe-eval $M 10,20,30 2048 32 48 512 /tmp/dsp2-$$.txt 2>/tmp/dsp2-$$.err | sed 's/^/   /' || tail -5 /tmp/dsp2-$$.err
  grep -E "error|failed|GGML_ASSERT" /tmp/dsp2-$$.err | head -6 | sed 's/^/   err: /'
  # memory per context: the whole-model reference first, then the stages (P2: each stage's memory holds its layers only)
  grep -E "(KV|RS) buffer size|kv_cache: size|memory_recurrent: size|size = .*MiB" /tmp/dsp2-$$.err | sed 's/^[^:]*: *//' | cut -c1-120 | head -12 | sed 's/^/   mem: /'
  echo "== P1 path for comparison (whole-model memory per stage, PIPE_EVAL_SET=1), 4 stages"
  env PIPE_EVAL_SET=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 1200 $B/pipe-eval $M 10,20,30 2048 32 48 512 /tmp/dsp2-$$.txt 2>/tmp/dsp2-$$.err | grep -E "stages|PIPE_EVAL" | sed 's/^/   /'
  grep -E "(KV|RS) buffer size|kv_cache: size|memory_recurrent: size|size = .*MiB" /tmp/dsp2-$$.err | sed 's/^[^:]*: *//' | cut -c1-120 | head -12 | sed 's/^/   mem: /'
  rm -f /tmp/dsp2-$$.* ;;
dsZz3)
  # Decode at depth: where the 3.7 ms between d4096 (11.4 ms) and d131072 (15.1 ms) goes. Per-layer table plus the unattributed
  # ("other") nodes by op and name pattern (tl-layers.py), decode at d4096 and d131072, defaults                    ~25 min
  D=/tmp/dszz3-$$; mkdir -p $D
  for d in 4096 131072; do k=$((d / 1024 + 3)); rm -f $D/tl.csv
    env GGML_SDOT_NUMA_MOVE=1 GGML_TL=$k GGML_TL_FILE=$D/tl.csv timeout -s KILL 2400 $BENCH -p 0 -n 8 -d $d -ub 1024 -r 1 --no-warmup -o jsonl > /dev/null 2> $D/be
    echo "== tg at depth $d (graph $k)"
    [ -s $D/tl.csv ] && python3 a64fx/tools/tl-layers.py $D/tl.csv | grep -vE "^ +[0-9]+  (gdn|attn) " | sed 's/^//' || echo "   no timeline"
    [ -s $D/tl.csv ] && python3 a64fx/tools/tl-layers.py $D/tl.csv | grep -E "^ +(3|7|39)  " 
  done
  rm -rf $D ;;
dsP3)
  # Pipeline P2 on two nodes (run with @2): pipe-node, one stage per node (cut 20), the stream over TCP (async sender thread), the
  # greedy token back to stage 0. The whole model on one node first (the reference), the same 4096-token prompt and 32 greedy
  # steps; the token and logits-hash lines must match. Links: IPoIB addresses (ib*) if the nodes have them, else the node names
  # (Ethernet; p004: 0.07 GB/s). End-to-end prefill and decode, each stage's compute / wait / send                     ~35 min
  [ -x $B/pipe-node ] || echo "   no pipe-node in this build"
  if [ -x $B/pipe-node ]; then
    D=$HOME/dsp3-$$; mkdir -p $D
    cat README.md docs/*.md 2>/dev/null | head -c 40000 > $D/p.txt
    H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}
    IBH=$(srun -N 2 --ntasks-per-node=1 -l sh -c 'ip -4 -o addr show 2>/dev/null | awk "\$2 ~ /^ib/ {print \$4}" | cut -d/ -f1 | head -n 1' 2>/dev/null | sort -n | awk '{print $2}' | paste -sd, -)
    srun -N 1 -n 1 -w $H1 sh -c 'ip -4 -o addr show | awk "{print \$2, \$4}"' 2>/dev/null | sed 's/^/   if: /' | head -n 6
    echo "   nodes: $H   IPoIB: ${IBH:-none}"
    srun -N 1 -n 1 -w $H1 env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 1200 $B/pipe-node $M - 4096 32 48 1024 $D/p.txt > $D/ref 2> $D/ref.err
    grep RESULT $D/ref | sed 's/^/   reference (one node): /'
    grep TOK $D/ref | sort -n -k2 > $D/b
    # verbs: the data over InfiniBand RC SENDs, set up over a TCP connection between the node names (p005: TCP to the IPoIB
    # addresses was refused); tcp: everything over TCP between the node names, for comparison
    CFG="verbs:$H:1024 verbs:$H:512 tcp:$H:1024"
    for c in $CFG; do
      lk=${c%%:*}; rest=${c#*:}; hl=${rest%:*}; nb=${rest##*:}
      srun -N 2 --ntasks-per-node=1 env GGML_SDOT_NUMA_MOVE=1 PIPE_HOSTS=$hl PIPE_LINK=$lk timeout -s KILL 1200 $B/pipe-node $M 20 4096 32 48 $nb $D/p.txt > $D/pipe 2> $D/pipe.err
      echo "== two nodes, cut 20, link $lk, n_batch $nb"
      grep RESULT $D/pipe | sed 's/^/   /'
      grep -hE "^STAGE|verbs" $D/pipe.err | sort | sed 's/^/   /'
      grep -hE "GGML_ASSERT|failed|error|refused" $D/pipe.err | head -n 4 | sed 's/^/   err: /'
      grep TOK $D/pipe | sort -n -k2 > $D/a
      if [ "$nb" = 1024 ]; then
        if [ -s $D/a ] && cmp -s $D/a $D/b; then echo "   tokens and logits hashes: IDENTICAL to the reference ($(wc -l < $D/a) steps)"
        else echo "   tokens/hashes differ from the reference: $(diff $D/a $D/b | grep -c '^<') lines"; diff $D/a $D/b | head -n 6 | sed 's/^/      /'; fi
      else
        echo "   greedy tokens vs reference: $(paste -d' ' <(awk '{print $3}' $D/a) <(awk '{print $3}' $D/b) | awk '$1==$2' | wc -l)/$(wc -l < $D/b) same (n_batch 512: other prefill sums)"
      fi
    done
    rm -rf $D
  fi ;;
dsZz4)
  # Decode at depth, GET_ROWS (dsZz3: 0.46 ms at d4096 -> 2.10 ms at d131072, the largest growth). Hypothesis: the PLE table is
  # mmap'd (lazy read, not locked), the locked 131k KV pushes its pages out of the page cache, so each decode token's PLE rows
  # come from the SSD. Per GET_ROWS node (shape, source type) at d4096 / d131072 on two graphs each, major faults per decode
  # token (-n 72 minus -n 8), and decode with the PLE row prefetch on (LLAMA_PREFETCH=1) at d131072                 ~45 min
  D=/tmp/dszz4-$$; mkdir -p $D
  for d in 4096 131072; do
    for k in $((d / 1024 + 3)) $((d / 1024 + 7)); do rm -f $D/tl.csv
      env GGML_SDOT_NUMA_MOVE=1 GGML_TL=$k GGML_TL_FILE=$D/tl.csv timeout -s KILL 2400 $BENCH -p 0 -n 8 -d $d -ub 1024 -r 1 --no-warmup -o jsonl > /dev/null 2> $D/be
      [ -s $D/tl.csv ] && python3 - $D/tl.csv $d $k <<'PYEOF' || echo "   no timeline d$d graph $k"
import sys, collections
r = [l.rstrip('\n').split(',') for l in open(sys.argv[1]) if l[:1].isdigit()]
sp = (max(float(x[11]) for x in r) - min(float(x[9]) for x in r)) / 1000
per = collections.defaultdict(lambda: [0.0, 0.0, None])   # node -> [thread-0 compute+wait, max over threads of compute, row]
for x in r:
    if x[2] != 'GET_ROWS': continue
    e = per[int(x[1])]; e[2] = x
    if x[0] == '0': e[0] += float(x[11]) - float(x[9])
    e[1] = max(e[1], float(x[10]) - float(x[9]))
tot = sum(v[0] for v in per.values()) / 1000
print("   d%s graph %s: span %.2f ms, GET_ROWS %.2f ms over %d nodes; the largest:" % (sys.argv[2], sys.argv[3], sp, tot, len(per)))
for n, v in sorted(per.items(), key=lambda kv: -kv[1][0])[:5]:
    x = v[2]; print("     node %4d %-28s ne %s x %s x %s src %-6s t0 %.3f ms (slowest thread compute %.3f ms)" % (n, x[3][:28], x[4], x[5], x[6], x[7], v[0] / 1000, v[1] / 1000))
PYEOF
    done
  done
  for n in 8 72; do
    /usr/bin/time -f "%F %R %e" -o $D/t$n env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 2400 $BENCH -p 0 -n $n -d 131072 -ub 1024 -r 1 --no-warmup -o jsonl > $D/j$n 2>/dev/null
  done
  python3 - $D <<'PYEOF'
import sys, json
d = sys.argv[1]
f = {n: [float(v) for v in open(f"{d}/t{n}").read().split()[-3:]] for n in (8, 72)}
ts = {n: [json.loads(l)['avg_ts'] for l in open(f"{d}/j{n}") if l.startswith('{')] for n in (8, 72)}
print("   d131072: major faults -n 8 %d, -n 72 %d -> %.1f major faults per decode token (minor %.1f); tg8 %s tg72 %s tok/s"
      % (f[8][0], f[72][0], (f[72][0] - f[8][0]) / 64, (f[72][1] - f[8][1]) / 64, ts[8], ts[72]))
PYEOF
  r=$(env LLAMA_PREFETCH=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 2400 $BENCH -p 0 -n 64 -d 131072 -ub 1024 -r 1 --no-warmup -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]")
  echo "   tg64 @ d131072 with LLAMA_PREFETCH=1: ${r:-failed} tok/s"
  rm -rf $D ;;
dsZz5)
  # LI-IND (default on, LLAMA_LI_IND_MAX=8): decode reads the pooled indexer keys in place instead of gathering all n_pool of them
  # (dsZz4: 10 x 0.17 ms per token at d131072). test-li (in-place == gathered, bit for bit) and its bench at n_pool 32832; tg64
  # at d4096 / d131072 on vs off (LLAMA_LI_IND_MAX=0); GET_ROWS and indexer ms from the timeline at d131072; greedy continuation
  # on vs off                                                                                                         ~45 min
  echo "   test-li: $(timeout -s KILL 900 $B/test-li 2>&1 | grep -cE 'identical to the gathered') in-place cases identical, $(timeout -s KILL 900 $B/test-li 2>&1 | grep -E 'ALL OK|FAIL' | head -n 2 | tr '\n' ' ')"
  LI_BENCH_REPS=50 timeout -s KILL 900 $B/test-li 2>&1 | grep -E "LI_BENCH (in-place|gather)" | sed 's/^/   /'
  D=/tmp/dszz5-$$; mkdir -p $D
  for d in 4096 131072; do
    for x in 8 0; do
      r=$(env GGML_SDOT_NUMA_MOVE=1 LLAMA_LI_IND_MAX=$x timeout -s KILL 2400 $BENCH -p 0 -n 64 -d $d -ub 1024 -r 1 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]")
      echo "   tg64 @ d$d LLAMA_LI_IND_MAX=$x: ${r:-failed} tok/s"
    done
  done
  k=$((131072 / 1024 + 7))
  for x in 8 0; do rm -f $D/tl.csv
    env GGML_SDOT_NUMA_MOVE=1 LLAMA_LI_IND_MAX=$x GGML_TL=$k GGML_TL_FILE=$D/tl.csv timeout -s KILL 2400 $BENCH -p 0 -n 8 -d 131072 -ub 1024 -r 1 --no-warmup -o jsonl > /dev/null 2> $D/be
    [ -s $D/tl.csv ] && python3 - $D/tl.csv $x <<'PYEOF' || echo "   no timeline"
import sys
r = [l.split(',') for l in open(sys.argv[1]) if l[:1].isdigit()]
sp = (max(float(x[11]) for x in r) - min(float(x[9]) for x in r)) / 1000
op = lambda n: sum(float(x[11]) - float(x[9]) for x in r if x[0] == '0' and x[2] == n) / 1000
print("   d131072 graph %s LLAMA_LI_IND_MAX=%s: span %.2f ms | GET_ROWS %.2f, LIGHTNING_INDEXER %.2f, TOP_K %.2f, FA %.2f ms" % ("+7", sys.argv[2], sp, op('GET_ROWS'), op('LIGHTNING_INDEXER'), op('TOP_K'), op('FLASH_ATTN_EXT')))
PYEOF
  done
  cat README.md docs/*.md 2>/dev/null | head -c 10000 > $D/p.txt
  for x in 8 0; do env GGML_SDOT_NUMA_MOVE=1 LLAMA_LI_IND_MAX=$x timeout -s KILL 900 $B/bin/llama-completion -m $M $PIN -lm mlock -c 8192 -b 2048 -ub 1024 -f $D/p.txt -n 64 --temp 0 --top-k 1 -no-cnv 2>/dev/null | tail -c 400 > $D/out$x; done
  cmp -s $D/out0 $D/out8 && echo "   greedy continuation: identical on vs off" || echo "   greedy continuation DIFFERS on vs off"
  rm -rf $D ;;
dsZz6a|dsZz6b|dsZz6c|dsZz6d)
  # Performance vs context length, current defaults (LI-IND, PSCAN, LI-TB, QB2, CROP_LATE, locked KV): pp4096 (prefill of 4096
  # new tokens) and tg64 (decode) after a context of D tokens. Depths split over four nodes: a 0/4k/16k/32k/64k, b 131k,
  # c 196k, d 262k (the locked bench limit)                                                         a ~30, b ~20, c ~30, d ~45 min
  case "$PART" in dsZz6a) DL="0,4096,16384,32768,65536" ;; dsZz6b) DL="131072" ;; dsZz6c) DL="196608" ;; *) DL="262144" ;; esac
  env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 4800 $BENCH -p 4096 -n 64 -d $DL -ub 1024 -r 1 -o jsonl 2>/dev/null | python3 -c "
import sys, json
for l in sys.stdin:
    if not l.startswith('{'): continue
    j = json.loads(l)
    kind = 'pp%d' % j['n_prompt'] if j['n_prompt'] else 'tg%d' % j['n_gen']
    print('   CTXPERF depth %7d %-6s %8.2f tok/s %8.2f ms/token' % (j.get('n_depth', 0), kind, j['avg_ts'], 1000.0 / j['avg_ts']))
" ;;
dsZz5b)
  # LI-IND A/B again, alternating (q135 ran on first; the first decode run after a fill pays for cold PLE pages, 42 vs 91 tok/s
  # at d4096 there): tg64 at d4096 and d131072, LLAMA_LI_IND_MAX 0 8 8 0, -r 2 each                                    ~50 min
  for d in 4096 131072; do
    for x in 0 8 8 0; do
      r=$(env GGML_SDOT_NUMA_MOVE=1 LLAMA_LI_IND_MAX=$x timeout -s KILL 2400 $BENCH -p 0 -n 64 -d $d -ub 1024 -r 2 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f +- %.2f' % (json.loads(l)['avg_ts'], json.loads(l)['stddev_ts'])) for l in sys.stdin if l.startswith('{')]")
      echo "   tg64 @ d$d LLAMA_LI_IND_MAX=$x: ${r:-failed} tok/s"
    done
  done ;;
dsZz7)
  # Decode at depth, the jump from 14.9 ms/token (d65536) to 31.6 (d131072) in q136, flat to 262144: graph span is 13.6-15 ms at
  # d131k (timelines), so the rest is outside the graph or in faults. While tg128 runs after the fill, sample the process every
  # second: major / minor faults, user / system CPU time, and the node's MemFree / Cached / Mlocked; at d65536 and d131072  ~35 min
  D=/tmp/dszz7-$$; mkdir -p $D
  for d in 65536 131072; do
    env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 2400 $BENCH -p 0 -n 128 -d $d -ub 1024 -r 1 -o jsonl > $D/j 2>/dev/null &
    bp=$!; sleep 2; pid=$(pgrep -P $bp -f llama-bench | head -n 1); [ -z "$pid" ] && pid=$(pgrep -n -f "llama-bench.*-d $d")
    : > $D/s
    while kill -0 $bp 2>/dev/null; do
      if [ -n "$pid" ] && [ -r /proc/$pid/stat ]; then
        st=$(awk '{print $12, $10, $14, $15}' /proc/$pid/stat 2>/dev/null)   # majflt minflt utime stime
        mi=$(awk '/^MemFree:|^Cached:|^Mlocked:/ {printf "%s ", $2}' /proc/meminfo)
        echo "$(date +%s) $st $mi" >> $D/s
      fi
      sleep 1
    done
    wait $bp
    ts=$(python3 -c "import sys,json; [print('%.2f' % json.loads(l)['avg_ts']) for l in open('$D/j') if l.startswith('{')]")
    python3 - $D/s $d "$ts" <<'PYEOF'
import sys
r = [list(map(int, l.split())) for l in open(sys.argv[1]) if len(l.split()) == 8]
tk = 100.0
print("   d%s tg128 %s tok/s; %d samples" % (sys.argv[2], sys.argv[3], len(r)))
if len(r) > 3:
    # the last 30 s are the decode phase (tg128 at ~30 ms/token: ~4 s; at 15: ~2 s) plus exit; show the last 12 one-second steps
    for a, b in zip(r[-13:-1], r[-12:]):
        dt = b[0] - a[0] or 1
        print("     t-%3d s: majflt %6d/s minflt %7d/s user %5.2f sys %5.2f CPU-s/s | MemFree %6d MB Cached %6d MB Mlocked %6d MB"
              % (r[-1][0] - b[0], (b[1] - a[1]) / dt, (b[2] - a[2]) / dt, (b[3] - a[3]) / tk / dt, (b[4] - a[4]) / tk / dt, b[5] // 1024, b[6] // 1024, b[7] // 1024))
PYEOF
  done
  rm -rf $D ;;
dsZz8|dsZz8x)
  # dsZz8: code locked with the weights (LLAMA_MLOCK_TEXT default); dsZz8x: LLAMA_MLOCK_TEXT=0, as q139
  MTX=1; [ "$PART" = dsZz8x ] && MTX=0
  # Decode at depth, the stall at the start of decode after a long fill (q138 d131072: ~4000 major faults in 2 s with the CPU
  # idle, Cached 169 -> 91 MB; steady decode then 15.0 ms/token with no faults). Which file mappings fault: per-mapping Rss of
  # every file-backed mapping (/proc/PID/smaps) each second during tg128 at d131072; the mappings that gain most in the stall ~30 min
  D=/tmp/dszz8-$$; mkdir -p $D
  env GGML_SDOT_NUMA_MOVE=1 LLAMA_MLOCK_TEXT=$MTX timeout -s KILL 2400 $BENCH -p 0 -n 128 -d 131072 -ub 1024 -r 1 -o jsonl > $D/j 2> $D/e &
  bp=$!; sleep 2; pid=$(pgrep -P $bp -f llama-bench | head -n 1); [ -z "$pid" ] && pid=$(pgrep -n -f "llama-bench.*-d 131072")
  n=0
  while kill -0 $bp 2>/dev/null; do
    [ -r /proc/$pid/smaps ] && { echo "T $(date +%s) $(awk '{print $12}' /proc/$pid/stat)"; awk '/^[0-9a-f]+-[0-9a-f]+ / {name=$6; if (name=="") name="[anon]"} /^Rss:/ {rss[name]+=$2} END {for (k in rss) if (k !~ /^\[/) print "M", rss[k], k}' /proc/$pid/smaps; } >> $D/s 2>/dev/null
    sleep 1
  done
  wait $bp
  echo "   LLAMA_MLOCK_TEXT=$MTX: $(grep -m1 'code/rodata mappings' $D/e | sed 's/^.*locked/locked/')  VmLck at exit-time sample: see Mlocked"
  python3 - $D/s "$(python3 -c "import json; [print('%.2f' % json.loads(l)['avg_ts']) for l in open('$D/j') if l.startswith('{')]")" <<'PYEOF'
import sys, collections
snaps = []; cur = None
for l in open(sys.argv[1]):
    f = l.split()
    if f[0] == 'T': cur = (int(f[1]), int(f[2]), {}); snaps.append(cur)
    elif f[0] == 'M' and cur: cur[2][f[2]] = int(f[1])
print("   tg128 @ d131072: %s tok/s, %d snapshots" % (sys.argv[2], len(snaps)))
# the stall: the second with the most new major faults
best = max(range(1, len(snaps)), key=lambda i: snaps[i][1] - snaps[i - 1][1]) if len(snaps) > 1 else 0
lo, hi = max(0, best - 3), min(len(snaps) - 1, best + 3)
print("   largest fault second: %d major faults; file mappings by Rss gain over +-3 s around it (KiB):" % (snaps[best][1] - snaps[best - 1][1] if best else 0))
gain = {k: snaps[hi][2].get(k, 0) - snaps[lo][2].get(k, 0) for k in set(snaps[hi][2]) | set(snaps[lo][2])}
for k, v in sorted(gain.items(), key=lambda kv: -abs(kv[1]))[:8]:
    print("     %+9d  now %9d  %s" % (v, snaps[hi][2].get(k, 0), k[-90:]))
first = snaps[0][2] if snaps else {}
print("   file mappings with the largest Rss drop from the first snapshot to the one before the stall (evicted during the fill):")
pre = snaps[best - 1][2] if best else {}
for k, v in sorted(((k, pre.get(k, 0) - first.get(k, 0)) for k in first), key=lambda kv: kv[1])[:5]:
    print("     %+9d  %s" % (v, k[-90:]))
PYEOF
  rm -rf $D ;;
dsP4)
  # Pipeline decode with sequences in flight (run with @2): PIPE_SEQS=1 and 2, two nodes over verbs, cut 20, 2048-token prompts,
  # 32 steps each. With 2 sequences the two stages work on different sequences at once, so decode throughput (tok/s over the
  # sequences) should approach twice the one-sequence rate. Each against a one-node reference with the same PIPE_SEQS (tokens
  # and logits hashes per sequence and step)                                                                             ~30 min
  [ -x $B/pipe-node ] || echo "   no pipe-node in this build"
  if [ -x $B/pipe-node ]; then
    D=$HOME/dsp4-$$; mkdir -p $D
    cat README.md docs/*.md 2>/dev/null | head -c 40000 > $D/p.txt
    H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}
    for P in 1 2 3; do
      srun -N 1 -n 1 -w $H1 env GGML_SDOT_NUMA_MOVE=1 PIPE_SEQS=$P timeout -s KILL 1200 $B/pipe-node $M - 2048 64 48 1024 $D/p.txt > $D/ref 2> $D/ref.err
      srun -N 2 --ntasks-per-node=1 env GGML_SDOT_NUMA_MOVE=1 PIPE_SEQS=$P PIPE_LINK=verbs PIPE_HOSTS=$H timeout -s KILL 1200 $B/pipe-node $M 20 2048 64 48 1024 $D/p.txt > $D/pipe 2> $D/pipe.err
      echo "== PIPE_SEQS=$P"
      grep RESULT $D/ref | sed 's/^/   one node:  /'
      grep RESULT $D/pipe | sed 's/^/   two nodes: /'
      grep -hE "^STAGE" $D/pipe.err | sort | sed 's/^/   /'
      grep -hE "GGML_ASSERT|failed|error" $D/pipe.err $D/ref.err | head -n 4 | sed 's/^/   err: /'
      grep TOK $D/pipe | sort -k2,2n -k3,3n > $D/a; grep TOK $D/ref | sort -k2,2n -k3,3n > $D/b
      if [ -s $D/a ] && cmp -s $D/a $D/b; then echo "   tokens and logits hashes: IDENTICAL to the one-node run ($(wc -l < $D/a) lines)"
      else echo "   differ from the one-node run: $(diff $D/a $D/b | grep -c '^<') lines"; diff $D/a $D/b | head -n 4 | sed 's/^/      /'; fi
    done
    rm -rf $D
  fi ;;
dsP4b)
  # PIPE_SEQS=2 prefill on two nodes (p008: 9515 ms vs 5391 on one node; stage 1 compute 9135 ms vs 1608 for one sequence, the
  # link at 0.03 GB/s): per-chunk compute times on both stages (PIPE_LOG=1), verbs; then the same with PIPE_LINK=tcp     ~20 min
  if [ -x $B/pipe-node ]; then
    D=$HOME/dsp4b-$$; mkdir -p $D
    cat README.md docs/*.md 2>/dev/null | head -c 40000 > $D/p.txt
    H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -)
    for lk in verbs tcp; do
      srun -N 2 --ntasks-per-node=1 env GGML_SDOT_NUMA_MOVE=1 PIPE_SEQS=2 PIPE_LOG=1 PIPE_LINK=$lk PIPE_HOSTS=$H timeout -s KILL 1200 $B/pipe-node $M 20 2048 8 48 1024 $D/p.txt > $D/pipe 2> $D/pipe.err
      echo "== PIPE_SEQS=2, link $lk"
      grep RESULT $D/pipe | sed 's/^/   /'
      grep -hE "^STEP|^STAGE" $D/pipe.err | sort -t' ' -k3,3n -s | sed 's/^/   /'
      grep -hE "GGML_ASSERT|failed|error" $D/pipe.err | head -n 4 | sed 's/^/   err: /'
    done
    rm -rf $D
  fi ;;
dsZz9|dsZz9w)
  # dsZz9w: GGML_CPU_WORK_MB=1024 (the work buffer allocated at its decode size before the fill)
  WMB=""; [ "$PART" = dsZz9w ] && WMB=1024
  # The decode-start stall after a 131k fill is still there with the code locked (q141: 19.2 MiB locked, 2449 major faults/s,
  # no file mapping gains Rss in the stall). Swap? Each second during tg128 at d131072: the process's major faults, VmSwap,
  # RssAnon, RssFile, and the node's pswpin / pswpout / pgmajfault and SwapFree                                        ~25 min
  echo "   swap devices: $(cat /proc/swaps | tail -n +2 | awk '{printf "%s %s KiB; ", $1, $3}')  swappiness $(cat /proc/sys/vm/swappiness)"
  D=/tmp/dszz9-$$; mkdir -p $D
  env GGML_SDOT_NUMA_MOVE=1 GGML_ALLOC_LOG=1 ${WMB:+GGML_CPU_WORK_MB=$WMB} timeout -s KILL 2400 $BENCH -p 0 -n 128 -d 131072 -ub 1024 -r 1 -o jsonl > $D/j 2> $D/e &
  bp=$!; sleep 2; pid=$(pgrep -P $bp -f llama-bench | head -n 1); [ -z "$pid" ] && pid=$(pgrep -n -f "llama-bench.*-d 131072")
  while kill -0 $bp 2>/dev/null; do
    if [ -r /proc/$pid/status ]; then
      echo "$(date +%s) $(awk '{print $12}' /proc/$pid/stat) $(awk '/^VmSwap:/ {w=$2} /^RssAnon:/ {a=$2} /^RssFile:/ {f=$2} END {printf "%s %s %s ", w, a, f}' /proc/$pid/status) $(awk '/^pswpin |^pswpout |^pgmajfault / {printf "%s ", $2}' /proc/vmstat) $(awk '/^SwapFree:/ {print $2}' /proc/meminfo)" >> $D/s
    fi
    sleep 1
  done
  wait $bp
  python3 - $D/s "$(python3 -c "import json; [print('%.2f' % json.loads(l)['avg_ts']) for l in open('$D/j') if l.startswith('{')]")" <<'PYEOF'
import sys
r = [list(map(int, l.split())) for l in open(sys.argv[1]) if len(l.split()) == 9]
print("   tg128 @ d131072: %s tok/s, %d samples (columns: t, majflt, VmSwap, RssAnon, RssFile KiB, pswpin, pswpout, pgmajfault, SwapFree)" % (sys.argv[2], len(r)))
if len(r) > 2:
    best = max(range(1, len(r)), key=lambda i: r[i][1] - r[i - 1][1])
    lo, hi = max(1, best - 6), min(len(r), best + 5)
    for i in range(lo, hi):
        a, b = r[i - 1], r[i]
        print("     t%+3d s: majflt %5d/s | VmSwap %8d RssAnon %8d RssFile %7d MB*1024 | pswpin %6d/s pswpout %6d/s | SwapFree %8d KiB"
              % (i - best, b[1] - a[1], b[2], b[3], b[4], b[5] - a[5], b[6] - a[6], b[8]))
    print("   whole run: pswpout %d pages, pswpin %d pages, peak VmSwap %d KiB" % (r[-1][6] - r[0][6], r[-1][5] - r[0][5], max(x[2] for x in r)))
PYEOF
  echo "   GGML_CPU_WORK_MB=${WMB:-unset}: work buffer allocations: $(grep -c 'work buffer allocated' $D/e), last: $(grep 'work buffer allocated' $D/e | tail -n 1)"
  rm -rf $D ;;
dsZz10)
  # q142: at the start of decode after a 131k fill the process's anonymous memory grows by ~4.6 GB in a second, the kernel swaps
  # ~160 MB of unlocked heap out (pswpout 2609/s), drops the binary's pages, and the first decode seconds swap and fault back in
  # (pswpin 2338/s, 6154 major faults/s). Which allocation: every compute-buffer growth (GGML_ALLOC_LOG=1) with the second
  # it happens, against the decode start, tg16 at d131072                                                              ~15 min
  D=/tmp/dszz10-$$; mkdir -p $D
  env GGML_SDOT_NUMA_MOVE=1 GGML_ALLOC_LOG=1 timeout -s KILL 2400 $BENCH -p 0 -n 16 -d 131072 -ub 1024 -r 1 -o jsonl 2>&1 >$D/j | while IFS= read -r l; do echo "$(date +%s) $l"; done > $D/e
  grep -E "ggml-alloc|ggml-cpu: work|failed to mlock|mlock" $D/e | head -n 30 | sed 's/^/   /'
  echo "   tg16: $(python3 -c "import json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in open('$D/j') if l.startswith('{')]")"
  rm -rf $D ;;
dsP4c)
  # Four stages on four nodes (run with @4): cuts 10,20,30, verbs ring, PIPE_SEQS 1, 2 and 4, 2048-token prompts, 64 steps, each
  # against a one-node reference with the same PIPE_SEQS (tokens and logits hashes)                                       ~45 min
  if [ -x $B/pipe-node ]; then
    D=$HOME/dsp4c-$$; mkdir -p $D
    cat README.md docs/*.md 2>/dev/null | head -c 40000 > $D/p.txt
    H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}
    echo "   nodes: $H"
    for P in 1 2 4; do
      srun -N 1 -n 1 -w $H1 env GGML_SDOT_NUMA_MOVE=1 PIPE_SEQS=$P timeout -s KILL 1500 $B/pipe-node $M - 2048 64 48 1024 $D/p.txt > $D/ref 2> $D/ref.err
      srun -N 4 --ntasks-per-node=1 env GGML_SDOT_NUMA_MOVE=1 PIPE_SEQS=$P PIPE_LINK=verbs PIPE_HOSTS=$H timeout -s KILL 1500 $B/pipe-node $M 10,20,30 2048 64 48 1024 $D/p.txt > $D/pipe 2> $D/pipe.err
      echo "== PIPE_SEQS=$P"
      grep RESULT $D/ref | sed 's/^/   one node:   /'
      grep RESULT $D/pipe | sed 's/^/   four nodes: /'
      grep -hE "^STAGE" $D/pipe.err | sort | sed 's/^/   /'
      grep -hE "GGML_ASSERT|failed|error" $D/pipe.err $D/ref.err | head -n 4 | sed 's/^/   err: /'
      grep TOK $D/pipe | sort -k2,2n -k3,3n > $D/a; grep TOK $D/ref | sort -k2,2n -k3,3n > $D/b
      if [ -s $D/a ] && cmp -s $D/a $D/b; then echo "   tokens and logits hashes: IDENTICAL to the one-node run ($(wc -l < $D/a) lines)"
      else echo "   differ from the one-node run: $(diff $D/a $D/b | grep -c '^<') lines"; fi
    done
    rm -rf $D
  fi ;;
dsP4d)
  # Why decode on 4 stages reaches only half the ideal rate (p011, 4 sequences: 9.77 ms per token against ~5.6 ideal). Per decode
  # step on each stage (PIPE_LOG=2): batch prep, llama_process, rows out, and the idle gap before the next step; the one-node
  # reference the same way. 4 nodes, cuts 10/20/30, 4 sequences, 64 steps                                                ~25 min
  if [ -x $B/pipe-node ]; then
    D=$HOME/dsp4d-$$; mkdir -p $D
    cat README.md docs/*.md 2>/dev/null | head -c 40000 > $D/p.txt
    H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}
    srun -N 1 -n 1 -w $H1 env GGML_SDOT_NUMA_MOVE=1 PIPE_SEQS=4 PIPE_LOG=2 timeout -s KILL 1500 $B/pipe-node $M - 2048 64 48 1024 $D/p.txt > $D/ref 2> $D/ref.err
    srun -N 4 --ntasks-per-node=1 env GGML_SDOT_NUMA_MOVE=1 PIPE_SEQS=4 PIPE_LOG=2 PIPE_LINK=verbs PIPE_HOSTS=$H timeout -s KILL 1500 $B/pipe-node $M 10,20,30 2048 64 48 1024 $D/p.txt > $D/pipe 2> $D/pipe.err
    grep RESULT $D/ref | sed 's/^/   one node:   /'; grep RESULT $D/pipe | sed 's/^/   four nodes: /'
    python3 - $D/ref.err $D/pipe.err <<'PYEOF'
import sys, re, collections
for f, lab in ((sys.argv[1], "one node"), (sys.argv[2], "four nodes")):
    st = collections.defaultdict(list)
    for l in open(f):
        m = re.match(r"DSTEP stage (\d+) seq (\d+) step (\d+): prep ([\d.]+) compute ([\d.]+) out ([\d.]+) at ([\d.]+)", l)
        if m and int(m.group(3)) >= 8: st[int(m.group(1))].append(tuple(float(x) for x in m.groups()[3:]))
    for s in sorted(st):
        v = sorted(st[s], key=lambda x: x[3])
        n = len(v); pr = sum(x[0] for x in v) / n; co = sum(x[1] for x in v) / n; ou = sum(x[2] for x in v) / n
        span = (v[-1][3] - v[0][3]) / max(1, n - 1)   # time between consecutive decode steps on this stage
        print("   %-10s stage %d: %3d steps | prep %.3f  compute %.3f  out %.3f ms | one step every %.3f ms -> busy %.0f%%, idle %.3f ms per step"
              % (lab, s, n, pr, co, ou, span, 100 * (pr + co + ou) / span if span else 0, span - pr - co - ou))
PYEOF
    grep TOK $D/pipe | sort -k2,2n -k3,3n > $D/a; grep TOK $D/ref | sort -k2,2n -k3,3n > $D/b
    cmp -s $D/a $D/b && echo "   tokens and logits hashes: IDENTICAL ($(wc -l < $D/a) lines)" || echo "   tokens/hashes differ"
    rm -rf $D
  fi ;;
dsP4e)
  # Four stages after p012: the last stage was the bottleneck (compute 4.59 ms + 4.58 ms of byte-wise logits hashing per token,
  # busy 99%; stages 0-2 at 36-42%). Word-wise hash now. 4 nodes, verbs, 64 steps: one node vs 4 stages for 4 and 8 sequences,
  # cuts 10,20,30 and 10,20,31 (one layer off the head stage); per-stage step phases (PIPE_LOG=2)                       ~60 min
  if [ -x $B/pipe-node ]; then
    D=$HOME/dsp4e-$$; mkdir -p $D
    cat README.md docs/*.md 2>/dev/null | head -c 40000 > $D/p.txt
    H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}
    for P in 4 8; do
      srun -N 1 -n 1 -w $H1 env GGML_SDOT_NUMA_MOVE=1 PIPE_SEQS=$P PIPE_LOG=2 timeout -s KILL 1500 $B/pipe-node $M - 2048 64 48 1024 $D/p.txt > $D/ref 2> $D/ref.err
      grep RESULT $D/ref | sed "s/^/   P=$P one node:        /"
      grep TOK $D/ref | sort -k2,2n -k3,3n > $D/b
      for C in 10,20,30 10,20,31; do
        srun -N 4 --ntasks-per-node=1 env GGML_SDOT_NUMA_MOVE=1 PIPE_SEQS=$P PIPE_LOG=2 PIPE_LINK=verbs PIPE_HOSTS=$H timeout -s KILL 1500 $B/pipe-node $M $C 2048 64 48 1024 $D/p.txt > $D/pipe 2> $D/pipe.err
        grep RESULT $D/pipe | sed "s/^/   P=$P cuts $C: /"
        python3 - $D/pipe.err <<'PYEOF'
import sys, re, collections
st = collections.defaultdict(list)
for l in open(sys.argv[1]):
    m = re.match(r"DSTEP stage (\d+) seq (\d+) step (\d+): prep ([\d.]+) compute ([\d.]+) out ([\d.]+) at ([\d.]+)", l)
    if m and int(m.group(3)) >= 8: st[int(m.group(1))].append(tuple(float(x) for x in m.groups()[3:]))
print("      " + " | ".join("s%d compute %.2f out %.2f busy %.0f%%" % (s, sum(x[1] for x in v) / len(v), sum(x[2] for x in v) / len(v),
      100 * sum(x[0] + x[1] + x[2] for x in v) / len(v) / (((sorted(v, key=lambda x: x[3])[-1][3] - sorted(v, key=lambda x: x[3])[0][3]) / max(1, len(v) - 1)) or 1))
      for s, v in sorted(st.items())))
PYEOF
        grep TOK $D/pipe | sort -k2,2n -k3,3n > $D/a
        cmp -s $D/a $D/b && echo "      tokens and hashes IDENTICAL ($(wc -l < $D/a) lines)" || echo "      tokens/hashes differ"
      done
    done
    rm -rf $D
  fi ;;
dsP4f)
  # Decode groups (PIPE_GROUPS): p013 had each stage run one token per llama_process call (4 stages, 4/8 sequences: 155/159 tok/s
  # vs one node 62, stage 3 busy 99% with compute 4.2 + out 1.5 ms). Now G groups of P/G sequences, one call per group per stage,
  # G groups in flight; 8-lane hash + 16-lane argmax. One node vs 4 stages (cuts 10,20,31) with the same grouping (tokens and
  # hashes must match), and one node with all sequences in one call (G=1, the batched single-node baseline)            ~70 min
  if [ -x $B/pipe-node ]; then
    D=$HOME/dsp4f-$$; mkdir -p $D
    cat README.md docs/*.md 2>/dev/null | head -c 40000 > $D/p.txt
    H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}
    for PG in 8:1 8:8 8:4 8:2 16:1 16:4; do
      P=${PG%%:*}; G=${PG##*:}
      srun -N 1 -n 1 -w $H1 env GGML_SDOT_NUMA_MOVE=1 PIPE_SEQS=$P PIPE_GROUPS=$G PIPE_LOG=2 timeout -s KILL 1500 $B/pipe-node $M - 2048 64 48 1024 $D/p.txt > $D/ref 2> $D/ref.err
      grep RESULT $D/ref | sed "s/^/   P=$P G=$G one node:  /"
      grep TOK $D/ref | sort -k2,2n -k3,3n > $D/b
      [ "$G" = 1 ] && continue
      srun -N 4 --ntasks-per-node=1 env GGML_SDOT_NUMA_MOVE=1 PIPE_SEQS=$P PIPE_GROUPS=$G PIPE_LOG=2 PIPE_LINK=verbs PIPE_HOSTS=$H timeout -s KILL 1500 $B/pipe-node $M 10,20,31 2048 64 48 1024 $D/p.txt > $D/pipe 2> $D/pipe.err
      grep RESULT $D/pipe | sed "s/^/   P=$P G=$G 4 stages: /"
      python3 - $D/pipe.err <<'PYEOF'
import sys, re, collections
st = collections.defaultdict(list)
for l in open(sys.argv[1]):
    m = re.match(r"DSTEP stage (\d+) seq (\d+) step (\d+): prep ([\d.]+) compute ([\d.]+) out ([\d.]+) at ([\d.]+)", l)
    if m and int(m.group(3)) >= 8: st[int(m.group(1))].append(tuple(float(x) for x in m.groups()[3:]))
print("      " + " | ".join("s%d compute %.2f out %.2f busy %.0f%%" % (s, sum(x[1] for x in v) / len(v), sum(x[2] for x in v) / len(v),
      100 * sum(x[0] + x[1] + x[2] for x in v) / len(v) / (((sorted(v, key=lambda x: x[3])[-1][3] - sorted(v, key=lambda x: x[3])[0][3]) / max(1, len(v) - 1)) or 1))
      for s, v in sorted(st.items())))
PYEOF
      grep TOK $D/pipe | sort -k2,2n -k3,3n > $D/a
      cmp -s $D/a $D/b && echo "      tokens and hashes IDENTICAL ($(wc -l < $D/a) lines)" || echo "      tokens/hashes differ ($(diff $D/a $D/b | grep -c '^<') lines)"
    done
    rm -rf $D
  fi ;;
dsP4g)
  # Decode groups, second pass. p014 (P=8, 4 stages): G=4 232 tok/s, G=8 190, G=2 184; one node G=1 144; the pipe run P=16 G=4
  # left no output. Now default G (one group per stage) and: P=16 / P=32 with G=4 vs one node with the same grouping
  # (equality); data-parallel baseline = one node with P/4 sequences in one call (what each of 4 independent nodes would
  # do with the same total); stderr tail kept when a run fails                                                    ~80 min
  if [ -x $B/pipe-node ]; then
    D=$HOME/dsp4g-$$; mkdir -p $D
    cat README.md docs/*.md 2>/dev/null | head -c 40000 > $D/p.txt
    H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}
    for P in 2 4 8; do
      srun -N 1 -n 1 -w $H1 env GGML_SDOT_NUMA_MOVE=1 PIPE_SEQS=$P PIPE_GROUPS=1 timeout -s KILL 1500 $B/pipe-node $M - 2048 64 48 1024 $D/p.txt > $D/ref 2> $D/ref.err
      grep -q RESULT $D/ref && grep RESULT $D/ref | sed "s/^/   data-parallel node P=$P G=1: /" || tail -n 3 $D/ref.err | sed 's/^/      err: /'
    done
    for P in 8 16 32; do
      srun -N 1 -n 1 -w $H1 env GGML_SDOT_NUMA_MOVE=1 PIPE_SEQS=$P PIPE_GROUPS=4 timeout -s KILL 1500 $B/pipe-node $M - 2048 64 48 1024 $D/p.txt > $D/ref 2> $D/ref.err
      grep -q RESULT $D/ref && grep RESULT $D/ref | sed "s/^/   P=$P G=4 one node:  /" || tail -n 3 $D/ref.err | sed 's/^/      err: /'
      grep TOK $D/ref | sort -k2,2n -k3,3n > $D/b
      srun -N 4 --ntasks-per-node=1 env GGML_SDOT_NUMA_MOVE=1 PIPE_SEQS=$P PIPE_LOG=2 PIPE_LINK=verbs PIPE_HOSTS=$H timeout -s KILL 1500 $B/pipe-node $M 10,20,31 2048 64 48 1024 $D/p.txt > $D/pipe 2> $D/pipe.err
      echo "   srun exit $?"
      grep -q RESULT $D/pipe && grep RESULT $D/pipe | sed "s/^/   P=$P default G 4 stages: /" || { grep -v DSTEP $D/pipe.err | tail -n 8 | cut -c1-200 | sed 's/^/      err: /'; }
      python3 - $D/pipe.err <<'PYEOF'
import sys, re, collections
st = collections.defaultdict(list)
for l in open(sys.argv[1]):
    m = re.match(r"DSTEP stage (\d+) seq (\d+) step (\d+): prep ([\d.]+) compute ([\d.]+) out ([\d.]+) at ([\d.]+)", l)
    if m and int(m.group(3)) >= 8: st[int(m.group(1))].append(tuple(float(x) for x in m.groups()[3:]))
if st: print("      " + " | ".join("s%d compute %.2f out %.2f busy %.0f%%" % (s, sum(x[1] for x in v) / len(v), sum(x[2] for x in v) / len(v),
      100 * sum(x[0] + x[1] + x[2] for x in v) / len(v) / (((sorted(v, key=lambda x: x[3])[-1][3] - sorted(v, key=lambda x: x[3])[0][3]) / max(1, len(v) - 1)) or 1))
      for s, v in sorted(st.items())))
PYEOF
      grep TOK $D/pipe | sort -k2,2n -k3,3n > $D/a
      cmp -s $D/a $D/b && echo "      tokens and hashes IDENTICAL ($(wc -l < $D/a) lines)" || echo "      tokens/hashes differ ($(wc -l < $D/a) vs $(wc -l < $D/b) lines)"
    done
    rm -rf $D
  fi ;;
dsP4h)
  # One user: one sequence, long prompt. p011 (P=1, 2048 tokens = 2 chunks of 1024) gave no prefill gain on 4 stages (571 vs 582
  # tok/s), since 2 chunks cannot fill 4 stages; decode 47.9 vs 56.0 tok/s (one token goes through all stages in turn). Now 16k
  # and 32k prompts (16-64 chunks), n_batch 1024 and 512, one node vs 4 stages, 64 decode steps                     ~45 min
  if [ -x $B/pipe-node ]; then
    D=$HOME/dsp4h-$$; mkdir -p $D
    cat README.md docs/*.md 2>/dev/null | head -c 40000 > $D/p.txt
    H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}
    for NB in 16384:1024 32768:1024 32768:512; do
      N=${NB%%:*}; NBT=${NB##*:}
      srun -N 1 -n 1 -w $H1 env GGML_SDOT_NUMA_MOVE=1 PIPE_SEQS=1 timeout -s KILL 1500 $B/pipe-node $M - $N 64 48 $NBT $D/p.txt > $D/ref 2> $D/ref.err
      grep -q RESULT $D/ref && grep RESULT $D/ref | sed "s/^/   prompt $N chunk $NBT one node: /" || tail -n 3 $D/ref.err | sed 's/^/      err: /'
      grep TOK $D/ref | sort -k2,2n -k3,3n > $D/b
      srun -N 4 --ntasks-per-node=1 env GGML_SDOT_NUMA_MOVE=1 PIPE_SEQS=1 PIPE_LINK=verbs PIPE_HOSTS=$H timeout -s KILL 1500 $B/pipe-node $M 10,20,31 $N 64 48 $NBT $D/p.txt > $D/pipe 2> $D/pipe.err
      grep -q RESULT $D/pipe && grep RESULT $D/pipe | sed "s/^/   prompt $N chunk $NBT 4 stages: /" || { grep -v DSTEP $D/pipe.err | tail -n 6 | cut -c1-200 | sed 's/^/      err: /'; }
      grep TOK $D/pipe | sort -k2,2n -k3,3n > $D/a
      cmp -s $D/a $D/b && echo "      tokens and hashes IDENTICAL ($(wc -l < $D/a) lines)" || echo "      tokens/hashes differ ($(wc -l < $D/a) vs $(wc -l < $D/b) lines)"
    done
    rm -rf $D
  fi ;;
dsP4i)
  # Stage-only weights: p015's P=16 / P=32 runs on 4 stages were killed (out of memory: every stage loaded and repacked all 40
  # layers). Now a stage repacks only its layers (the rest stay file-mapped, untouched). Per-stage RssAnon/RssFile, then
  # P=8 / 16 / 32 with 4 groups, one node vs 4 stages (cuts 10,20,31), tokens and hashes                             ~60 min
  if [ -x $B/pipe-node ]; then
    D=$HOME/dsp4i-$$; mkdir -p $D
    cat README.md docs/*.md 2>/dev/null | head -c 40000 > $D/p.txt
    H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}
    for P in 8 16 32; do
      srun -N 1 -n 1 -w $H1 env GGML_SDOT_NUMA_MOVE=1 PIPE_SEQS=$P PIPE_GROUPS=4 timeout -s KILL 1500 $B/pipe-node $M - 2048 64 48 1024 $D/p.txt > $D/ref 2> $D/ref.err
      grep -q RESULT $D/ref && grep RESULT $D/ref | sed "s/^/   P=$P G=4 one node:  /" || tail -n 3 $D/ref.err | sed 's/^/      err: /'
      grep "^MEM" $D/ref.err | sed 's/^/      /'
      grep TOK $D/ref | sort -k2,2n -k3,3n > $D/b
      srun -N 4 --ntasks-per-node=1 env GGML_SDOT_NUMA_MOVE=1 PIPE_SEQS=$P PIPE_LOG=2 PIPE_LINK=verbs PIPE_HOSTS=$H timeout -s KILL 1500 $B/pipe-node $M 10,20,31 2048 64 48 1024 $D/p.txt > $D/pipe 2> $D/pipe.err
      echo "   srun exit $?"
      grep -q RESULT $D/pipe && grep RESULT $D/pipe | sed "s/^/   P=$P G=4 4 stages: /" || { grep -v "DSTEP\|STEP" $D/pipe.err | tail -n 6 | cut -c1-200 | sed 's/^/      err: /'; }
      grep "^MEM" $D/pipe.err | sort | sed 's/^/      /'
      python3 - $D/pipe.err <<'PYEOF'
import sys, re, collections
st = collections.defaultdict(list)
for l in open(sys.argv[1]):
    m = re.match(r"DSTEP stage (\d+) seq (\d+) step (\d+): prep ([\d.]+) compute ([\d.]+) out ([\d.]+) at ([\d.]+)", l)
    if m and int(m.group(3)) >= 8: st[int(m.group(1))].append(tuple(float(x) for x in m.groups()[3:]))
if st: print("      " + " | ".join("s%d compute %.2f out %.2f busy %.0f%%" % (s, sum(x[1] for x in v) / len(v), sum(x[2] for x in v) / len(v),
      100 * sum(x[0] + x[1] + x[2] for x in v) / len(v) / (((sorted(v, key=lambda x: x[3])[-1][3] - sorted(v, key=lambda x: x[3])[0][3]) / max(1, len(v) - 1)) or 1))
      for s, v in sorted(st.items())))
PYEOF
      grep TOK $D/pipe | sort -k2,2n -k3,3n > $D/a
      cmp -s $D/a $D/b && echo "      tokens and hashes IDENTICAL ($(wc -l < $D/a) lines)" || echo "      tokens/hashes differ ($(wc -l < $D/a) vs $(wc -l < $D/b) lines)"
    done
    rm -rf $D
  fi ;;
dsP4j)
  # p014/p015/p017: P >= 16 on 4 stages was a deadlock (return edge with 2 buffers), ended by the 1500 s timeout, not memory. Fixed
  # with a buffer per sequence. Stage-only weights, second try: p017 still had 19.4 GB anonymous per stage. P=8/16/32, one node
  # vs 4 stages; then the 32k single-user decode outlier of p016 (19.5 ms) three times. Elapsed time printed per run   ~40 min
  if [ -x $B/pipe-node ]; then
    D=$HOME/dsp4j-$$; mkdir -p $D
    cat README.md docs/*.md 2>/dev/null | head -c 40000 > $D/p.txt
    H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}
    for P in 8 16 32; do
      srun -N 1 -n 1 -w $H1 env GGML_SDOT_NUMA_MOVE=1 PIPE_SEQS=$P PIPE_GROUPS=4 timeout -s KILL 1500 $B/pipe-node $M - 2048 64 48 1024 $D/p.txt > $D/ref 2> $D/ref.err
      grep -q RESULT $D/ref && grep RESULT $D/ref | sed "s/^/   P=$P G=4 one node:  /" || tail -n 3 $D/ref.err | sed 's/^/      err: /'
      grep "^MEM" $D/ref.err | sed 's/^/      /'
      grep TOK $D/ref | sort -k2,2n -k3,3n > $D/b
      t0=$SECONDS
      srun -N 4 --ntasks-per-node=1 env GGML_SDOT_NUMA_MOVE=1 PIPE_SEQS=$P PIPE_LOG=2 PIPE_LINK=verbs PIPE_HOSTS=$H timeout -s KILL 400 $B/pipe-node $M 10,20,31 2048 64 48 1024 $D/p.txt > $D/pipe 2> $D/pipe.err
      rc=$?; echo "   srun exit $rc after $((SECONDS - t0)) s (timeout is 400 s)"
      grep -q RESULT $D/pipe && grep RESULT $D/pipe | sed "s/^/   P=$P G=4 4 stages: /" || { grep -v "DSTEP\|STEP" $D/pipe.err | tail -n 6 | cut -c1-200 | sed 's/^/      err: /'; }
      grep "^MEM" $D/pipe.err | sort | sed 's/^/      /'
      python3 - $D/pipe.err <<'PYEOF'
import sys, re, collections
st = collections.defaultdict(list)
for l in open(sys.argv[1]):
    m = re.match(r"DSTEP stage (\d+) seq (\d+) step (\d+): prep ([\d.]+) compute ([\d.]+) out ([\d.]+) at ([\d.]+)", l)
    if m and int(m.group(3)) >= 8: st[int(m.group(1))].append(tuple(float(x) for x in m.groups()[3:]))
if st: print("      " + " | ".join("s%d compute %.2f out %.2f busy %.0f%%" % (s, sum(x[1] for x in v) / len(v), sum(x[2] for x in v) / len(v),
      100 * sum(x[0] + x[1] + x[2] for x in v) / len(v) / (((sorted(v, key=lambda x: x[3])[-1][3] - sorted(v, key=lambda x: x[3])[0][3]) / max(1, len(v) - 1)) or 1))
      for s, v in sorted(st.items())))
PYEOF
      grep TOK $D/pipe | sort -k2,2n -k3,3n > $D/a
      cmp -s $D/a $D/b && echo "      tokens and hashes IDENTICAL ($(wc -l < $D/a) lines)" || echo "      tokens/hashes differ ($(wc -l < $D/a) vs $(wc -l < $D/b) lines)"
    done
    for r in 1 2 3; do
      srun -N 4 --ntasks-per-node=1 env GGML_SDOT_NUMA_MOVE=1 PIPE_SEQS=1 PIPE_LINK=verbs PIPE_HOSTS=$H timeout -s KILL 400 $B/pipe-node $M 10,20,31 32768 64 48 1024 $D/p.txt 2>/dev/null | grep RESULT | sed "s/^/   one user 32k chunk 1024 run $r: /"
    done
    rm -rf $D
  fi ;;
dsP4k)
  # Where the pipeline loses against 4 separate nodes (p018: 0.70 / 0.75 / 0.69 at 8 / 16 / 32 sequences). P=16 and 32: base, no
  # logits hash, unified KV, both, and 8 groups; graphs reused, per-stage compute mean and p90. One node: P=16 in 4 groups, split
  # vs unified KV (4 groups cost 10% more per call than one group). One user, 32k: decode per stage after chunks of 1024 vs 512
  # (p016/p018: 19 ms vs 15.6 ms per token)                                                                          ~25 min
  if [ -x $B/pipe-node ]; then
    D=$HOME/dsp4k-$$; mkdir -p $D
    cat README.md docs/*.md 2>/dev/null | head -c 40000 > $D/p.txt
    H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}
    cat > $D/st.py <<'PYEOF'
import sys, re, collections
st = collections.defaultdict(list); ru = {}
for l in open(sys.argv[1]):
    m = re.match(r"DSTEP stage (\d+) seq (\d+) step (\d+): prep ([\d.]+) compute ([\d.]+) out ([\d.]+) at ([\d.]+)", l)
    if m and int(m.group(3)) >= 8: st[int(m.group(1))].append(tuple(float(x) for x in m.groups()[3:]))
    m = re.match(r"REUSE stage (\d+): graphs reused (\d+)", l)
    if m: ru[int(m.group(1))] = int(m.group(2))
for s, v in sorted(st.items()):
    c = sorted(x[1] for x in v); at = sorted(x[3] for x in v); per = (at[-1] - at[0]) / max(1, len(at) - 1)
    print("      s%d prep %.2f compute mean %.2f p90 %.2f out %.2f | period %.2f | reused %s" % (s, sum(x[0] for x in v) / len(v),
          sum(c) / len(c), c[int(0.9 * (len(c) - 1))], sum(x[2] for x in v) / len(v), per, ru.get(s)))
PYEOF
    run() {  # label, nodes, cuts, n_prompt, chunk, env...
      local lab=$1 nn=$2 cu=$3 np=$4 ch=$5; shift 5; local w="-N $nn"; [ $nn = 1 ] && w="-N 1 -w $H1"
      srun $w --ntasks-per-node=1 env GGML_SDOT_NUMA_MOVE=1 PIPE_LOG=2 PIPE_LINK=verbs PIPE_HOSTS=$H "$@" timeout -s KILL 400 $B/pipe-node $M $cu $np 64 48 $ch $D/p.txt > $D/o 2> $D/e
      local rc=$?; grep RESULT $D/o | sed "s/^/   $lab: /"
      grep -q RESULT $D/o || { echo "   $lab: no result, exit $rc"; grep -v "STEP" $D/e | tail -n 4 | cut -c1-200 | sed 's/^/      err: /'; }
      python3 $D/st.py $D/e; grep TOK $D/o | awk '{print $2,$3,$4}' | sort -k1,1n -k2,2n > $D/t.$tag
    }
    for P in 16 32; do
      tag=base; run "P=$P base" 4 10,20,31 2048 1024 PIPE_SEQS=$P PIPE_GROUPS=4
      for v in "nohash PIPE_HASH=0" "unified PIPE_UNIFIED=1" "both PIPE_HASH=0 PIPE_UNIFIED=1"; do
        set -- $v; tag=$1; shift; run "P=$P $tag" 4 10,20,31 2048 1024 PIPE_SEQS=$P PIPE_GROUPS=4 "$@"
        cmp -s $D/t.base $D/t.$tag && echo "      tokens as base" || echo "      TOKENS DIFFER from base"
      done
      tag=g8; run "P=$P 8 groups, no hash" 4 10,20,31 2048 1024 PIPE_SEQS=$P PIPE_GROUPS=8 PIPE_HASH=0
    done
    for u in 0 1; do tag=o$u; run "one node P=16 G=4 unified=$u" 1 - 2048 1024 PIPE_SEQS=16 PIPE_GROUPS=4 PIPE_HASH=0 PIPE_UNIFIED=$u; done
    for ch in 1024 512; do tag=u$ch; run "one user 32k chunk $ch" 4 10,20,31 32768 $ch PIPE_SEQS=1; done
    rm -rf $D
  fi ;;
dsP4l)
  # After p019. (1) decode rows of 8 sequences went through the sender thread (>= 256 KB): inline now, vs PIPE_INLINE=0. (2) What a
  # graph rebuild costs per call (4 groups reuse no graph, one group does): one node, P=4 in one call, reuse on / off. (3) Unified
  # KV gave other tokens: one node, sequence 0 alone and 4 sequences in one call, split vs unified, against sequence 0 alone.
  # (4) One user 32k: chunks 1024 / 512 alternating, slow steps, page faults, preemptions, hosts                       ~25 min
  if [ -x $B/pipe-node ]; then
    D=$HOME/dsp4l-$$; mkdir -p $D
    cat README.md docs/*.md 2>/dev/null | head -c 40000 > $D/p.txt
    H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}; echo "   hosts $H"
    cat > $D/st.py <<'PYEOF'
import sys, re, collections
st = collections.defaultdict(list); ru = {}
for l in open(sys.argv[1]):
    m = re.match(r"DSTEP stage (\d+) seq (\d+) step (\d+): prep ([\d.]+) compute ([\d.]+) out ([\d.]+) at ([\d.]+)", l)
    if m and int(m.group(3)) >= 8: st[int(m.group(1))].append(tuple(float(x) for x in m.groups()[3:]))
    m = re.match(r"REUSE stage (\d+): graphs reused (\d+)", l)
    if m: ru[int(m.group(1))] = int(m.group(2))
for s, v in sorted(st.items()):
    c = sorted(x[1] for x in v); at = sorted(x[3] for x in v); per = (at[-1] - at[0]) / max(1, len(at) - 1)
    m2 = c[len(c) // 2]; slow = [(round(x[1]), i) for i, x in enumerate(v) if x[1] > 2 * m2]
    if slow: print("      s%d median %.2f, %d of %d steps over twice that: (ms, step) %s" % (s, m2, len(slow), len(v), slow[:6]))
    print("      s%d prep %.2f compute mean %.2f p90 %.2f out %.2f | period %.2f | reused %s" % (s, sum(x[0] for x in v) / len(v),
          sum(c) / len(c), c[int(0.9 * (len(c) - 1))], sum(x[2] for x in v) / len(v), per, ru.get(s)))
PYEOF
    run() {  # label, nodes, cuts, n_prompt, chunk, env...
      local lab=$1 nn=$2 cu=$3 np=$4 ch=$5; shift 5; local w="-N $nn"; [ $nn = 1 ] && w="-N 1 -w $H1"
      srun $w --ntasks-per-node=1 env GGML_SDOT_NUMA_MOVE=1 PIPE_LOG=2 PIPE_LINK=verbs PIPE_HOSTS=$H "$@" timeout -s KILL 400 $B/pipe-node $M $cu $np 64 48 $ch $D/p.txt > $D/o 2> $D/e
      local rc=$?; grep RESULT $D/o | sed "s/^/   $lab: /"
      grep -q RESULT $D/o || { echo "   $lab: no result, exit $rc"; grep -v "STEP" $D/e | tail -n 4 | cut -c1-200 | sed 's/^/      err: /'; }
      python3 $D/st.py $D/e; grep "^FAULTS" $D/e | sort | sed "s/^/      /"; grep TOK $D/o | awk '{print $2,$3,$4}' | sort -k1,1n -k2,2n > $D/t.$tag
    }
    for P in 16 32; do for il in 0 1; do tag=i$P$il; run "P=$P inline=$il" 4 10,20,31 2048 1024 PIPE_SEQS=$P PIPE_GROUPS=4 PIPE_HASH=0 PIPE_INLINE=$il; done
      cmp -s $D/t.i${P}0 $D/t.i${P}1 && echo "      tokens equal" || echo "      TOKENS DIFFER"; done
    grep -m1 "row " $D/e | sed 's/^/      /'
    for r in 0 1; do tag=r$r; run "one node P=4 one call, reuse off=$r" 1 - 2048 1024 PIPE_SEQS=4 PIPE_GROUPS=1 PIPE_HASH=0 LLAMA_GRAPH_REUSE_DISABLE=$r; done
    for P in 1 4; do for u in 0 1; do tag=k$P$u; run "one node P=$P unified=$u" 1 - 2048 1024 PIPE_SEQS=$P PIPE_GROUPS=1 PIPE_HASH=0 PIPE_UNIFIED=$u
      awk '$1==0' $D/t.k$P$u > $D/s0.k$P$u; echo "      sequence 0 vs alone, split KV: $(paste -d' ' $D/s0.k10 $D/s0.k$P$u | awk '$3!=$6{n++; if(f==""||$2<f)f=$2} END{print n+0 " tokens differ, first at step " (f==""?"-":f)}')"; done; done
    for r in 1 2; do for ch in 1024 512; do tag=u$ch; run "one user 32k chunk $ch run $r" 4 10,20,31 32768 $ch PIPE_SEQS=1; done; done
    rm -rf $D
  fi ;;
dsP4m|dsP4r)
  # One allocated graph per group of sequences (LLAMA_GRAPH_CACHE, 8 in pipe-node). p020: a rebuild costs 4.5 ms per 4-token call on
  # one node, and with 4 groups every call rebuilt. Cache off / on: tokens and logits hashes must match; then without the hash
  # for speed, against separate nodes also without the hash                                                        ~20 min
  if [ -x $B/pipe-node ]; then
    D=$HOME/dsp4m-$$; mkdir -p $D
    cat README.md docs/*.md 2>/dev/null | head -c 40000 > $D/p.txt
    H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}; echo "   hosts $H"
    cat > $D/st.py <<'PYEOF'
import sys, re, collections
st = collections.defaultdict(list); ru = {}
for l in open(sys.argv[1]):
    m = re.match(r"DSTEP stage (\d+) seq (\d+) step (\d+): prep ([\d.]+) compute ([\d.]+) out ([\d.]+) at ([\d.]+)", l)
    if m and int(m.group(3)) >= 8: st[int(m.group(1))].append(tuple(float(x) for x in m.groups()[3:]))
    m = re.match(r"REUSE stage (\d+): graphs reused (\d+)", l)
    if m: ru[int(m.group(1))] = int(m.group(2))
for s, v in sorted(st.items()):
    c = sorted(x[1] for x in v); at = sorted(x[3] for x in v); per = (at[-1] - at[0]) / max(1, len(at) - 1)
    m2 = c[len(c) // 2]; slow = [(round(x[1]), i) for i, x in enumerate(v) if x[1] > 2 * m2]
    if slow: print("      s%d median %.2f, %d of %d steps over twice that: (ms, step) %s" % (s, m2, len(slow), len(v), slow[:6]))
    print("      s%d prep %.2f compute mean %.2f p90 %.2f out %.2f | period %.2f | reused %s" % (s, sum(x[0] for x in v) / len(v),
          sum(c) / len(c), c[int(0.9 * (len(c) - 1))], sum(x[2] for x in v) / len(v), per, ru.get(s)))
PYEOF
    run() {  # label, nodes, cuts, n_prompt, chunk, env...
      local lab=$1 nn=$2 cu=$3 np=$4 ch=$5; shift 5; local w="-N $nn"; [ $nn = 1 ] && w="-N 1 -w $H1"
      srun $w --ntasks-per-node=1 env GGML_SDOT_NUMA_MOVE=1 PIPE_LOG=2 PIPE_LINK=verbs PIPE_HOSTS=$H "$@" timeout -s KILL 400 $B/pipe-node $M $cu $np 64 48 $ch $D/p.txt > $D/o 2> $D/e
      local rc=$?; grep RESULT $D/o | sed "s/^/   $lab: /"
      grep -q RESULT $D/o || { echo "   $lab: no result, exit $rc"; grep -v "STEP" $D/e | tail -n 4 | cut -c1-200 | sed 's/^/      err: /'; }
      python3 $D/st.py $D/e; grep "^FAULTS" $D/e | sort | sed "s/^/      /"; grep TOK $D/o | awk '{print $2,$3,$4,$5}' | sort -k1,1n -k2,2n > $D/t.$tag
    }
    if [ $PART = dsP4r ]; then
      # stage balance: the last stage (9 layers + output) is the slowest, 6.01 ms against a mean of 5.64 (p021); one layer is ~0.55 ms
      for r in 1 2; do for cu in 10,20,31 10,21,32 10,21,31; do for P in 8 16; do tag=x; run "cuts $cu P=$P no hash" 4 $cu 2048 1024 PIPE_SEQS=$P PIPE_GROUPS=4 PIPE_HASH=0; done; done; done
      rm -rf $D; exit 0
    fi
    for c in 0 8; do tag=o$c; run "one node P=16 G=4 cache=$c" 1 - 2048 1024 PIPE_SEQS=16 PIPE_GROUPS=4 LLAMA_GRAPH_CACHE=$c; done
    cmp -s $D/t.o0 $D/t.o8 && echo "      tokens and hashes IDENTICAL ($(wc -l < $D/t.o8) lines)" || echo "      TOKENS/HASHES DIFFER"
    for P in 8 16 32; do
      for c in 0 8; do tag=c$P$c; run "P=$P cache=$c" 4 10,20,31 2048 1024 PIPE_SEQS=$P PIPE_GROUPS=4 LLAMA_GRAPH_CACHE=$c; done
      cmp -s $D/t.c${P}0 $D/t.c${P}8 && echo "      tokens and hashes IDENTICAL ($(wc -l < $D/t.c${P}8) lines)" || echo "      TOKENS/HASHES DIFFER"
      tag=n$P; run "P=$P cache=8 no hash" 4 10,20,31 2048 1024 PIPE_SEQS=$P PIPE_GROUPS=4 PIPE_HASH=0
    done
    for P in 2 4 8; do tag=d$P; run "separate node P=$P one call, no hash" 1 - 2048 1024 PIPE_SEQS=$P PIPE_GROUPS=1 PIPE_HASH=0; done
    rm -rf $D
  fi ;;
dsP4n)
  # Prompt cache per stage on each node's SSD (PIPE_CACHE), 4 sequences of 16k tokens, separate launches: cold (saves), all restored,
  # one node's files deleted (all prompts must be prefilled again), one file damaged and one cut short (only those two again).
  # Tokens and logits hashes of every launch against the cold one                                                       ~12 min
  if [ -x $B/pipe-node ]; then
    D=$HOME/dsp4n-$$; mkdir -p $D; PC=$LLAMA_STAGE_DIR/pipe-cache
    cat README.md docs/*.md 2>/dev/null | head -c 40000 > $D/p.txt
    H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); set -- ${H//,/ }; N2=$2; N3=$3; N4=$4; echo "   hosts $H, cache $PC"
    srun -N 4 --ntasks-per-node=1 bash -c "rm -rf $PC; mkdir -p $PC; df -h $PC | tail -1"
    run() {
      srun -N 4 --ntasks-per-node=1 env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_SEQS=4 PIPE_CACHE=$PC timeout -s KILL 400 $B/pipe-node $M 10,20,31 16384 64 48 1024 $D/p.txt > $D/o 2> $D/e
      local rc=$?; echo "   == $1 (exit $rc)"; grep -E "RESULT|CACHE" $D/o | sed 's/^/      /'; grep "^CACHE" $D/e | sort | sed 's/^/      /'
      [ $rc = 0 ] || grep -v STEP $D/e | tail -n 5 | cut -c1-200 | sed 's/^/      err: /'
      grep TOK $D/o | awk '$3>=0{print $2,$3,$4,$5}' | sort -k1,1n -k2,2n > $D/t
      if [ "$1" = cold ]; then cp $D/t $D/t0; else cmp -s $D/t $D/t0 && echo "      tokens and hashes IDENTICAL to cold ($(wc -l < $D/t) lines)" || echo "      TOKENS/HASHES DIFFER ($(diff $D/t $D/t0 | grep -c '^<') lines)"; fi
    }
    run cold; run "all restored"
    srun -N 1 -n 1 -w $N3 bash -c "rm -f $PC/*.bin"; run "stage 2 files deleted"
    srun -N 1 -n 1 -w $N2 bash -c "f=\$(ls $PC/*.bin | sed -n 1p); printf 'XXXX' | dd of=\$f bs=1 seek=1000000 conv=notrunc 2>/dev/null"
    srun -N 1 -n 1 -w $N4 bash -c "f=\$(ls $PC/*.bin | sed -n 2p); truncate -s 1000000 \$f"
    run "one file damaged, one cut short"; run "all restored again"
    srun -N 4 --ntasks-per-node=1 bash -c "ls $PC | grep -c tmp; rm -rf $PC" | sort | uniq -c | sed 's/^/   leftover tmp files per node (count, value): /'
    rm -rf $D
  fi ;;
dsP4p|dsP4q)
  # llama-server as a pipeline (run with @4; PIPELINE-PLAN.md item 4 step b): the same command line on 4 nodes, stage 0 serves HTTP, one
  # batch in flight. Same requests as to a server on one node: tokens and log probabilities compared (prefix reuse, checkpoints, prompt
  # cache, JSON grammar, client abort, 4 and 10 at once); then speeds of both                                              ~35 min
  # dsP4q: several batches in flight (step c, PIPE_GROUPS = 4 stages), 8 slots, up to 8 users; then one at a time (PIPE_GROUPS=1) for its speed
  [ -x $B/bin/llama-server ] || { echo "llama-server not built"; exit 0; }
  D=$HOME/dsp4p-$$; mkdir -p $D; PT=a64fx/tools/pipe-server-test.py
  cat docs/*.md docs/*/*.md README.md src/*.cpp 2>/dev/null | head -c 400000 > $D/text
  H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}; echo "   hosts $H, client on $(hostname -s)"
  NP=4 US=1,2,4 PL=2048,16384,32768 GR=1; [ $PART = dsP4q ] && { NP=8 US=1,2,4,8 PL=2048,16384 GR=4; }
  A="-m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lzm auto -c 196608 -b 1024 -ub 1024 -np $NP -no-kvu --ctx-checkpoints 4 --cache-ram 1024 --jinja --host 0.0.0.0 --port 18080"
  up() { local T=$SECONDS; for i in $(seq 900); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' http://$H1:18080/health)" = 200 ] && { echo "   $1: ready after $((SECONDS - T)) s"; return 0; }
      kill -0 $P 2>/dev/null || break; sleep 1; done; echo "   $1: NOT READY"; tail -n 15 $D/$1.log | cut -c1-220 | sed 's/^/      | /'; return 1; }
  down() { srun --overlap -N 1 -n 1 -w $H1 pkill -INT -u $USER -x llama-server; for i in $(seq 60); do kill -0 $P 2>/dev/null || break; sleep 1; done
      kill -0 $P 2>/dev/null && { echo "   $1: did not end by itself"; kill $P; }; wait $P 2>/dev/null; }
  use() { timeout -s KILL 900 python3 $PT run http://$H1:18080 $D/$1.json $D/text 1 | sed "s/^/   $1: /"; timeout -s KILL 700 python3 $PT bench http://$H1:18080 $D/text $PL $US | sed "s/^/   $1: /"; }
  srun --overlap -N 1 -n 1 -c 48 -w $H1 env GGML_SDOT_NUMA_MOVE=1 $B/bin/llama-server $A -lm mlock > $D/one.log 2>&1 & P=$!
  up one && use one; down one
  srun --overlap -K -N 4 --ntasks-per-node=1 -c 48 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_CUTS=10,20,31 PIPE_GROUPS=$GR $B/bin/llama-server $A > $D/pipe.log 2>&1 & P=$!
  up pipe && use pipe; down pipe
  python3 $PT compare $D/one.json $D/pipe.json | sed 's/^/   /'
  grep -h -E "pipeline: |no longer has state|error|abort" $D/pipe.log | cut -c1-200 | tail -n 15 | sed 's/^/      /'
  if [ $PART = dsP4q ]; then
    srun --overlap -K -N 4 --ntasks-per-node=1 -c 48 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_CUTS=10,20,31 PIPE_GROUPS=1 $B/bin/llama-server $A > $D/g1.log 2>&1 & P=$!
    up g1 && timeout -s KILL 500 python3 $PT bench http://$H1:18080 $D/text 2048 $US | sed "s/^/   g1: /"; down g1
  fi
  rm -rf $D ;;
dsBP)
  # bring ~/llama-pipe up to its branch and rebuild it while its own job (p055, 14 nodes) waits in the queue; not while one runs   ~25 min
  if squeue -h -u "$USER" -t RUNNING -o %j | grep -qE '^pipe-'; then echo "== a pipe job runs: nothing done"; exit 0; fi
  ( cd $HOME/llama-pipe && git fetch -q origin a64fx-pipe && git reset -q --hard origin/a64fx-pipe && SRC=$HOME/llama-pipe bash a64fx/jobs/sdot-build.sh 2>&1 | tail -n 4; git log --oneline -1; ls -la --time-style=+%F_%T build-sdot/pipe-node build-sdot/bin/llama-server | awk '{print "  ", $6, $7}' ) ;;
dsD5)
  # DeepSeek V4.1 Flash, the first layers only (LLAMA_PIPE_TRUNC: the text is garbage, the time per layer is real): 3 layers on one node, 6 on
  # two, with the shared-key-head attention and the grouped q8 matrices (s003: 1257 / 149.3 for 3 layers, 854 / 96.1 for 6)             ~30 min
  MM=$(ls $HOME/models/deepseek41/*-00001-of-00008.gguf 2>/dev/null | head -n 1); [ -s "$MM" ] || { echo "no DeepSeek file"; exit 0; }
  D=$HOME/dsd5-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); echo "   hosts $H"
  cat docs/*.md docs/*/*.md README.md src/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
  printf '#!/bin/bash\ncase $SLURM_PROCID in 0) mkdir -p "$DS_STAGE" 2>/dev/null; export LLAMA_STAGE_DIR=$DS_STAGE;; *) unset LLAMA_STAGE_DIR;; esac\nexec "$@"\n' > $D/w.sh; chmod +x $D/w.sh; export DS_STAGE=$SD
  one() { local lab=$1 n=$2 cuts=$3 tr=$4 np=$5 g=$6; shift 6; local t=$SECONDS
    srun -K1 -N $n --ntasks-per-node=1 -l env LLAMA_PIPE_TRUNC=$tr GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_SEQS=1 "$@" timeout -s KILL 900 $D/w.sh $B/pipe-node $MM "$cuts" $np $g 48 1024 $D/p.txt > $D/o 2> $D/e; local rc=$?
    echo "== $lab: exit $rc, $((SECONDS - t)) s in all; $(grep -m1 RESULT $D/o | sed 's/^.*groups: //' | cut -c1-200)"
    grep -hE "STAGE [0-9]" $D/e | sed 's/^ *[0-9]*: /      /' | cut -c1-110 | sort -V
    [ $rc = 0 ] || grep -E "assert|ASSERT|bort|rror|fail|missing|what\(\)|illed" $D/e | grep -v "slurmstepd" | cut -c1-220 | head -n 14 | sed 's/^/      /'; }
  prof() { for g in "$@"; do echo "   -- stage $g"; grep "^ *$g: " $D/e | sed 's/^ *[0-9]*: //' | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{for(k=1;k<=n;k++) if (k==1||k==n){c=split(b[k],L,"\n"); for(j=1;j<=c&&j<=48;j++) if(L[j]!="") print "   " substr(L[j],1,150)}}'; done; }
  echo "== test-fa, one shared key head: $(FA_MQA=1 timeout -s KILL 600 $B/test-fa > $D/t 2>&1; tail -n 1 $D/t), $(grep -c ' OK' $D/t) OK"; grep FAIL $D/t | head -n 5
  echo "== test-misc: $($B/test-misc 2>&1 | tail -n 1)"
  echo "== test-sdot, q8 per group: $(SDOT_TEST_GRP_ONLY=1 GGML_SDOT_Q4=1 timeout -s KILL 300 $B/test-sdot > $D/t 2>&1; tail -n 1 $D/t), $(grep -c ' OK' $D/t) OK"; grep FAIL $D/t | head -n 5
  # decode by operation, largest first: a short prompt, many steps
  dprof() { echo "   -- stage $1, decode only"; grep "^ *$1: " $D/e | sed 's/^ *[0-9]*: //' | awk '/=== GGML_OP_PROF/{b=""} {b=b"\n"$0} END{print b}' | grep -vE "T=1024|x1024x|Nq=1024|tok=1024" | head -n 62 | cut -c1-150 | sed 's/^/   /'; }
  one "3 layers, one node, 1k" 1 "" 3 1024 400
  one "3 layers, one node, 1k, groups one by one" 1 "" 3 1024 400 GGML_SDOT_GRP1=0
  one "3 layers, one node, 1k, input row prefetch" 1 "" 3 1024 400 GGML_SDOT_XPF=1
  one "3 layers, one node, 1k, whole tiles below 4000 blocks per CMG" 1 "" 3 1024 400 GGML_SDOT_SK_MIN=4000
  one "3 layers, one node, 1k, matvec timers" 1 "" 3 1024 400 GGML_PK_PROF=1; grep -iE "K=(5120|8192|4096|1280|2304)" $D/e | tail -n 16 | cut -c1-200 | sed 's/^/   /'
  one "6 layers, two nodes, 1k" 2 3 6 1024 400
  one "6 layers, two nodes, 1k, op profile" 2 3 6 1024 400 GGML_OP_PROF=2; dprof 1
  rm -rf $D ;;
ctxA|ctxB|ctxC|ctxD)
  # The longest context that fits, one user, llama-server with weights, cache and buffers locked, batches of 1024 (asked for by the user for 1 .. 4 nodes): ctxA 1 node, ctxB 2, ctxC 3, ctxD 4.
  # For each length: does the server come up and answer (speed of a 300-token answer shows paging), memory still available on every node. The cache is allocated and locked, not filled      ~30 min
  Q=$HOME/models/Qwen4-35B-A3B-Q4_G64.gguf; U_=$HOME/models/muse-glimmer15/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; Z=$HOME/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
  D=$HOME/ctx-$PART-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); echo "   hosts $H"; U=http://127.0.0.1:18090
  try() { local lab=$1 m=$2 n=$3 cut=$4 c=$5; local pe="PIPE_X=1"; [ $n -gt 1 ] && pe="PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_CUTS=$cut"
    srun --overlap -K -N $n --ntasks-per-node=1 -c 48 -l env GGML_SDOT_NUMA_MOVE=1 GGML_MLOCK_BUFFERS=64 $pe $B/bin/llama-server -m $m -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mlock -c $c -b 1024 -ub 1024 -np 1 --cache-ram 0 --jinja --host 127.0.0.1 --port 18090 > $D/s.log 2>&1 & local P=$!
    local ok=0; for i in $(seq 420); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $U/health)" = 200 ] && { ok=1; break; }; kill -0 $P 2>/dev/null || break; sleep 1; done
    printf "   %-10s %d node(s), context %8d: " "$lab" $n $c
    if [ $ok = 1 ]; then curl --noproxy '*' -s -m 240 $U/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Explain in detail how a supercomputer network is built."}],"max_tokens":300,"temperature":0}' > $D/r
      python3 -c "import json,sys; t=json.load(open(sys.argv[1]))['timings']; print('answers at %.1f tok/s' % t['predicted_per_second'], end='')" $D/r 2>/dev/null || printf "no answer"
      echo "; memory available: $(srun --overlap -N $n --ntasks-per-node=1 awk '/MemAvailable/{printf "%.1f GB\n", $2/1048576}' /proc/meminfo 2>/dev/null | paste -sd' ' -)"
    else echo "does not start: $(grep -hiE "killed|failed to|cannot|oom|assert" $D/s.log | tail -n 1 | cut -c1-120)"; fi
    stop_srun $P; [ $ok = 1 ] && [ -s $D/r ] && grep -q predicted_per_second $D/r; local rc=$?; rm -f $D/r; return $rc; }
  up() { local lab=$1 m=$2 n=$3 cut=$4; shift 4; for c in "$@"; do try $lab $m $n $cut $c || break; done; }   # lengths rising, stop at the first that fails
  case $PART in
    ctxA) up Qwen4 $Q 1 - 196608 229376 262144; up Muse $U_ 1 - 393216 524288 655360 786432 1048576 ;;
    ctxB) up Qwen4 $Q 2 20 786432 917504 1048576; up Muse $U_ 2 26 1048576; up Mistral $Z 2 21 65536 98304 131072 196608 ;;
    ctxC) up Qwen4 $Q 3 13,27 1048576; up Muse $U_ 3 17,34 1048576; up Mistral $Z 3 15,28 524288 786432 917504 1048576 ;;
    ctxD) up Qwen4 $Q 4 10,21,32 1048576; up Muse $U_ 4 13,26,39 1048576; up Mistral $Z 4 10,20,30 1048576 ;;
  esac; rm -rf $D ;;
pdA|pdB|pdC)
  # Prefill on one node, decode on another, with two ordinary servers (asked for by the user): Qwen4, prompts of 2k .. 64k: time to read, save, move (network, shared folder) and load the state,
  # tokens as on one node; then what a 32k prompt does to another user's running answer, with one server and with two                                             ~30 min
  D=$HOME/pd-$$; L=/tmp/$USER/pd-$$; mkdir -p $D/s; HL=($(scontrol show hostnames "$SLURM_JOB_NODELIST")); echo "   prefill on ${HL[0]}, decode on ${HL[1]}"; export PD_KEY=$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n')
  srun --overlap -N 2 --ntasks-per-node=1 mkdir -p $L; T=a64fx/tools/pd-test.py
  # pdB: the file over InfiniBand verbs (state-send), and the answer against one node with the same split of the prompt                                              ~20 min
  TO=${HL[1]}; IPS=${HL[0]}; LS=2048,8192,32768,65536; RC="python3 $T recv"; [ $PART != pdA ] && { LS=2048,8192,32768; [ $PART = pdC ] && LS=8192,32768,65536; RC="$B/state-send recv"; export PD_SEND=$B/state-send; [ -x $PD_SEND ] || { echo "no state-send"; exit 0; }; }
  sv() { srun --overlap -K -N 1 -w $1 --ntasks-per-node=1 -c 48 env GGML_SDOT_NUMA_MOVE=1 LLAMA_API_KEY=$PD_KEY $B/bin/llama-server -m $M $PIN -c 81920 -b 1024 -ub 1024 -np 2 --kv-unified --cache-ram 0 --slot-save-path $L/ --host 0.0.0.0 --port 18091 > $D/$1.log 2>&1 & }
  sv ${HL[0]}; PA=$!; sv ${HL[1]}; PB=$!; srun --overlap -N 1 -w ${HL[1]} --ntasks-per-node=1 $RC 18095 $L $IPS > $D/recv.log 2>&1 & PR=$!
  for h in ${HL[0]} ${HL[1]}; do for i in $(seq 600); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' http://$h:18091/health)" = 200 ] && break; sleep 1; done; done
  UA=http://${HL[0]}:18091; UB=http://${HL[1]}:18091; A="$TO 18095 $L $D/s"
  timeout -s KILL 1500 python3 $T run $UA $UB $A $LS 128 2>&1 | tail -n 14 | cut -c1-420
  if [ $PART = pdC ]; then   # pd-router.py, one address for both: chat API, prompts of 3000 and 12000 words, against the decode server alone                         ~25 min in all
    PD_KEY=$PD_KEY python3 a64fx/tools/pd-router.py 18092 $UA $UB $TO 18095 $L 2> $D/router.log & RR=$!; sleep 3; export CHAT_KW='{ "enable_thinking": false }'
    for w in 3000 12000; do timeout -s KILL 500 python3 a64fx/tools/pd-chat-test.py router http://127.0.0.1:18092 $w 128; timeout -s KILL 500 python3 a64fx/tools/pd-chat-test.py "one node" $UB $w 128; done 2>&1 | cut -c1-200
    sed 's/^/   /' $D/router.log | cut -c1-200 | tail -n 20; kill $RR; else
  timeout -s KILL 400 python3 $T stall $UA $UB $A 32768 7000 2>&1 | tail -n 3 | cut -c1-300; timeout -s KILL 400 python3 $T stall $UB $UB - - - - 32768 7000 2>&1 | tail -n 3 | cut -c1-300; fi
  grep -hiE "error|fail" $D/*.log | tail -n 5 | cut -c1-200 | sed 's/^/   log: /'; stop_srun $PA; stop_srun $PB; kill -TERM $PR 2>/dev/null; sleep 1; kill -KILL $PR 2>/dev/null; srun --overlap -N 2 --ntasks-per-node=1 rm -rf $L; rm -rf $D ;;
muG|muH|muI|muJ|muK|muL|muM)
  # muD / muE / muF again (p066: 4 / 3 / 2 nodes 49.5 / 46.5 / 43.0 on code, simulated drafts 70 / 58 / 53) with the drafter's context rows waiting for the next draft instead of one pass of the drafter
  # per token, its times and the drafts right by place, and fewer layers on the last stage, which also drafts                                                       ~25 / 20 / 20 min
  MM=$HOME/models/muse-glimmer15/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; DR=$HOME/models/muse-glimmer15/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; [ -s $MM ] && [ -s $DR ] || { echo "model missing"; exit 0; }
  case $PART in muI) N=2; SET="7:0:26 7:0:28 7:0:30 4:0:28" ;; muH) N=3; SET="7:1:17,34 7:1:18,36 7:1:19,38 7:0:18,36" ;; *) N=4; SET="7:2:13,26,39 7:2:14,28,41 7:2:14,28,42 7:2:15,30,44 7:1:14,28,42 7:0:14,28,42" ;; esac
  # muJ, muK: still fewer layers on the last stage of 4 / 3 nodes, and what that costs prompts of 8k and 32k                                                         ~30 / 25 min
  case $PART in muJ) N=4; SET="7:2:15,30,44 7:2:16,31,46 7:2:16,32,47 7:2:17,34,50 7:2:13,26,39" ;; muK) N=3; SET="7:1:19,38 7:1:20,40 7:1:21,42 7:1:17,34" ;; muL) N=4; SET="7:2:14,28,42 7:2:13,26,39 7:2:14,28,42" ;; muM) N=3; SET="7:1:18,36 7:1:17,34 7:1:18,36" ;; esac   # muL, muM: the middle way, ~20 min
  D=$HOME/mu-$PART-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); echo "   hosts $H"; U=http://127.0.0.1:18090; export CHAT_KW='{ "reasoning_effort": "low" }'; first=1
  for c in $SET; do IFS=: read BL K CT <<< "$c"; L="B$BL K$K $CT"
    srun --overlap -K -N $N --ntasks-per-node=1 -c 48 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_CUTS=$CT PIPE_DSPARK=$DR PIPE_SPEC_B=$BL PIPE_DSPARK_KEEP=$K PIPE_DSPARK_STAT=1 PIPE_TRACE=2 $B/bin/llama-server -m $MM -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mlock -c 40960 -b 1024 -ub 1024 -np 1 --cache-ram 0 --jinja --host 127.0.0.1 --port 18090 > $D/s.log 2>&1 & P=$!
    ok=0; for i in $(seq 500); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $U/health)" = 200 ] && { ok=1; break; }; kill -0 $P 2>/dev/null || break; sleep 1; done
    if [ $ok = 1 ]; then timeout -s KILL 600 python3 a64fx/tools/draft-chat.py speed $U "$L" x | sed 's/, no drafts//'; grep -h "DRAFTER:" $D/s.log | tail -n 1 | sed 's/^ *[0-9]*: DRAFTER: /      /' | cut -c1-330; grep -h TRACE $D/s.log | head -n 6 | cut -c1-260 | sed 's/^/      /'
      case $PART in muJ|muK|muL|muM) timeout -s KILL 900 python3 a64fx/tools/length-chat.py $U "$L" 8192,32768 256 | grep -v " edit " ;; *) [ $first = 1 ] && timeout -s KILL 900 python3 a64fx/tools/length-chat.py $U "$L" 2048,8192 256; first=0 ;; esac
    else echo "== server not ready"; grep -E "PIPE|rror|fail|assert|DSPARK" $D/s.log | tail -n 10 | cut -c1-220 | sed 's/^/   /'; fi; stop_srun $P; done; rm -rf $D ;;
muN|muO)
  # Single requests of Muse on several nodes come out 2 - 4 times slower (p068 - p070: 6 in ~3 h), cause unknown: ten prompts and one of 32k over and over for 35 min, every stage's times and every node's
  # state second by second (PIPE_TRACE, node-watch.py), then only the slow requests and the slow seconds. muN 4 nodes, muO 3                                                    ~40 min
  MM=$HOME/models/muse-glimmer15/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; DR=$HOME/models/muse-glimmer15/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; [ -s $MM ] && [ -s $DR ] || { echo "model missing"; exit 0; }
  if [ $PART = muO ]; then N=3; CT=18,36; else N=4; CT=14,28,42; fi
  D=$HOME/mu-$PART-$$; mkdir -p $D/w; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); echo "   hosts $H"; U=http://127.0.0.1:18090; export CHAT_KW='{ "reasoning_effort": "low" }'
  srun --overlap -N $N --ntasks-per-node=1 bash -c "exec python3 a64fx/tools/node-watch.py watch 3000 > $D/w/\$SLURM_PROCID" & W=$!
  srun --overlap -K -N $N --ntasks-per-node=1 -c 48 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_CUTS=$CT PIPE_DSPARK=$DR PIPE_TRACE=1 $B/bin/llama-server -m $MM -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mlock -c 40960 -b 1024 -ub 1024 -np 1 --cache-ram 0 --jinja --host 127.0.0.1 --port 18090 > $D/s.log 2>&1 & P=$!
  for i in $(seq 500); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $U/health)" = 200 ] && break; kill -0 $P 2>/dev/null || break; sleep 1; done
  t0=$SECONDS; k=0; while [ $((SECONDS - t0)) -lt 2100 ]; do k=$((k + 1)); timeout -s KILL 600 python3 a64fx/tools/draft-chat.py speed $U r$k x | while IFS= read -r l; do echo "$(date +%T) $l"; done
    timeout -s KILL 900 python3 a64fx/tools/length-chat.py $U r$k 32768 256 | grep " code " | while IFS= read -r l; do echo "$(date +%T) $l"; done; done > $D/r
  echo "   $k rounds; requests under 75% of the same prompt's median:"; python3 - $D/r <<'PY'
import re, statistics, sys
v = {}
for l in open(sys.argv[1]):
    m = re.match(r"(\S+)\s+(?:LEN )?r\d+\s+(.*?)\s\s+.*?([\d.]+) tok/s(?:, first.*decode\s+\d+ tokens\s+([\d.]+) tok/s)?", l)
    if m and "all code" not in l:
        for k, x in (("", m.group(3)), (" after 32k", m.group(4))):
            if x: v.setdefault(m.group(2)[:24] + k, []).append((float(x), m.group(1)))
for k, a in v.items():
    md = statistics.median(x for x, _ in a); print("   %-36s median %7.1f of %2d  %s" % (k, md, len(a), "  ".join("%.1f at %s" % x for x in a if x[0] < 0.75 * md)))
PY
  python3 a64fx/tools/node-watch.py slow $D/s.log $D/w | cut -c1-520; stop_srun $P; kill $W 2>/dev/null; rm -rf $D ;;
pdD|pdE|pdF)
  # A pipeline of 4 nodes reads the prompts, a 5th node answers (server-pipe.cpp message 26, llama_io_read_parts; tiny models: the state is the one server's, byte for byte). pdD: Qwen4 (one node 52 s for 32k,
  # 4 nodes ~3.2 times faster), pdE: Muse (209 s; 4 nodes 63 s), its decode node without and with the drafter. Tokens against one node, times, then the chat API through pd-router.py     ~25 / 35 min
  if [ $PART = pdE ]; then MM=$HOME/models/muse-glimmer15/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; CT=13,26,39; LS=8192,32768; export CHAT_KW='{ "reasoning_effort": "low" }'; ARMS="plain drafts"
  else MM=$M; CT=10,20,30; LS=8192,32768,65536; export CHAT_KW='{ "enable_thinking": false }'; ARMS=plain; fi
  # pdF: Muse at 8k answered differently from token 12 on (p073; 32k and Qwen4 were exact): where do the states differ, and does one node repeat itself?                ~15 min
  [ $PART = pdF ] && { MM=$HOME/models/muse-glimmer15/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; CT=13,26,39; ARMS=exact; }
  DR=$HOME/models/muse-glimmer15/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf
  D=$HOME/pd-$$; L=/tmp/$USER/pd-$$; mkdir -p $D; HL=($(scontrol show hostnames "$SLURM_JOB_NODELIST")); HP=$(IFS=,; echo "${HL[*]:0:4}"); HD=${HL[4]}; echo "   prompts on $HP (layers from $CT), answers on $HD"
  export PD_KEY=$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n') PD_SEND=$B/state-send; T=a64fx/tools; UP=http://${HL[0]}:18091; UD=http://$HD:18091
  srun --overlap -N 5 --ntasks-per-node=1 mkdir -p $L; X="-m $MM -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mlock -c 81920 -b 1024 -ub 1024 --kv-unified --cache-ram 0 --jinja --slot-save-path $L/ --host 0.0.0.0 --port 18091"
  srun --overlap -K -N 4 -w $HP --ntasks-per-node=1 -c 48 -l env GGML_SDOT_NUMA_MOVE=1 LLAMA_API_KEY=$PD_KEY PIPE_LINK=verbs PIPE_HOSTS=$HP PIPE_CUTS=$CT PIPE_TRACE=2 PD_TO=$HD:18095 $B/bin/llama-server $X -np 1 > $D/p.log 2>&1 & PA=$!
  srun --overlap -N 1 -w $HD --ntasks-per-node=1 $B/state-send recv 18095 $L $HP > $D/recv.log 2>&1 & PR=$!
  up() { for i in $(seq 600); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $1/health)" = 200 ] && return 0; sleep 1; done; echo "== not ready: $1"; grep -hE "PIPE|rror|fail|assert" $D/*.log | tail -n 8 | cut -c1-200; return 1; }
  for a in $ARMS; do echo "== answers: $a"; E=; [ $a = drafts ] && E="-md $DR --spec-type draft-dflash2 --spec-draft-n-max 11"
    srun --overlap -K -N 1 -w $HD --ntasks-per-node=1 -c 48 env GGML_SDOT_NUMA_MOVE=1 LLAMA_API_KEY=$PD_KEY $B/bin/llama-server $X -np 2 $E > $D/d-$a.log 2>&1 & PB=$!
    [ $a = exact ] && { up $UP && up $UD && for q in "8192 0" "8192 8192" "2048 0"; do echo "   prompt $q"; srun --overlap -N 1 -w $HD --ntasks-per-node=1 -c 1 env PD_SELF="srun --overlap -N 1 -w ${HL[0]} --ntasks-per-node=1 $PD_SEND send $HD 18095 $L/ex.bin" \
      timeout -s KILL 900 python3 $T/pd-exact.py $UP $UD $L $q 2>&1 | tail -n 5 | cut -c1-500; done; stop_srun $PB; continue; }
    up $UP && up $UD && { [ $a = plain ] && timeout -s KILL 1500 python3 $T/pd-test.py run $UP $UD $HD 18095 $L x $LS 128 2>&1 | tail -n 5 | cut -c1-420
      python3 $T/pd-router.py 18092 $UP $UD $HD 18095 $L 2> $D/router.log & RR=$!; sleep 3
      timeout -s KILL 700 python3 $T/pd-chat-test.py router http://127.0.0.1:18092 12000 128 2>&1 | cut -c1-200; timeout -s KILL 900 python3 $T/pd-chat-test.py "one node" $UD 12000 128 2>&1 | cut -c1-200
      sed 's/^/   /' $D/router.log | cut -c1-200 | tail -n 9; kill $RR; }; stop_srun $PB; done
  grep -h TRACE $D/p.log | head -n 12 | cut -c1-260 | sed 's/^/   /'; grep -hiE "error|failed" $D/*.log | tail -n 6 | cut -c1-200 | sed 's/^/   log: /'; stop_srun $PA; kill -TERM $PR 2>/dev/null; sleep 1; kill -KILL $PR 2>/dev/null; srun --overlap -N 5 --ntasks-per-node=1 rm -rf $L; rm -rf $D ;;
pgS)
  # The answering node for prompts read on an L40S (part gpS of gpu-verify.sh runs all tests; they meet in ~/gpl-rdv/$RDV)                                       as long as gpS, ~25 min
  R=$HOME/gpl-rdv/${RDV:-x}; L=/tmp/$USER/pd-$$; D=$HOME/pd-$$; mkdir -p $L $D; echo "   waiting for the GPU's side"; for i in $(seq 2400); do [ -e $R/gpu ] && break; sleep 1; done; [ -e $R/gpu ] || { echo "== the GPU's side did not come"; exit 0; }
  PD_KEY=$(cat $R/key); G=$(cat $R/gpu.ips); $B/state-send recv 18095 $L $G > $D/recv.log 2>&1 & PR=$!; PIPE_LINK=tcp $B/state-send recv 18096 $L $G > $D/recvt.log 2>&1 & PT=$!
  env GGML_SDOT_NUMA_MOVE=1 LLAMA_API_KEY=$PD_KEY $B/bin/llama-server -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mlock -c 81920 -b 1024 -ub 1024 -np 2 --kv-unified --cache-ram 0 --jinja --slot-save-path $L/ --host 0.0.0.0 --port 18091 > $D/d.log 2>&1 & PB=$!
  for i in $(seq 600); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:18091/health)" = 200 ] && break; kill -0 $PB 2>/dev/null || break; sleep 1; done
  if kill -0 $PB 2>/dev/null; then hostname -I | tr ' ' '\n' | grep -F . | paste -sd, > $R/d.ips; touch $R/d; echo "   ready after $SECONDS s"; for i in $(seq 3000); do [ -e $R/stop ] && break; sleep 1; done; else echo "== no server"; tail -n 6 $D/d.log | cut -c1-200; fi
  for d in /sys/class/infiniband/*; do echo "   ${d##*/}: $(cat $d/ports/1/state), $(cat $d/ports/1/rate), $(cat $d/ports/1/link_layer)"; done; sort $D/recv.log $D/recvt.log | sed 's/refused.*/refused a host/' | uniq -c | head -n 6; grep -hiE "error|failed" $D/d.log | tail -n 5 | cut -c1-200
  kill $PB $PT $PR 2>/dev/null; sleep 5; kill -KILL $PB $PT $PR 2>/dev/null; rm -rf $L $D $R ;;
pg[PQRTUVW])
  # (servers by srun itself, not through one(): stop_srun has to reach srun; p091: the second server met the first one's port)
  # Answering nodes, each a server of its own, for prompts read on an L40S (parts gpQ, gpT .. gpW of gpu-verify.sh run the tests); settings as in piC / piD                       as long as those
  N=${SLURM_JOB_NUM_NODES:-1}; R=$HOME/gpl-rdv/${RDV:-x}; L=/tmp/$USER/pd-$$; D=$HOME/pd-$$; mkdir -p $D; echo "   waiting for the GPU's side"; for i in $(seq 2400); do [ -e $R/gpu ] && break; sleep 1; done; [ -e $R/gpu ] && [ ! -e $R/stop ] || { echo "== the GPU's side did not come"; rm -rf $D; exit 0; }
  PD_KEY=$(cat $R/key); G=$(cat $R/gpu.ips); one() { srun --overlap -N $N --ntasks-per-node=1 "$@"; }; case $PART in pgR|pgT|pgV) W=249088 ;; *) W=262144 ;; esac
  one bash -c "find /tmp/$USER -maxdepth 1 -name 'pd-*' -mmin +20 -exec rm -rf {} +; mkdir -p $L/c"; GB=$(one df -BG --output=avail $L | awk '/G/{gsub("G",""); if (!m || $1 < m) m = $1} END{print int(m * 0.85)}'); [ "$GB" -gt 400 ] && GB=400
  srun --overlap -N $N --ntasks-per-node=1 $B/state-send recv 18095 $L $G > $D/recv.log 2>&1 & PR=$!; av() { one awk '/MemAvailable/{printf "%.2f\n", $2/1048576}' /proc/meminfo | sort -n | paste -sd' ' -; }
  ok=0; NPS="3 2"; case $PART in pgR|pgT) NPS=2 ;; esac   # three answers and a window of 249k leave too little memory: passes of seconds (a019, s048)
  SC=1; case $PART in pg[PQ]) NPS=1; SC=0 ;; esac; MQ=$M; [ $PART = pgP ] && MQ=$HOME/models/Qwen4-35B-A3B-IQ4_NL.gguf; for NP in $NPS; do srun --overlap -N $N --ntasks-per-node=1 -c 48 -l env MALLOC_ARENA_MAX=2 GGML_ROWS_CACHE_MB=16 LLAMA_CACHE_DISK=$L/c LLAMA_CACHE_DISK_MIB=$((GB * 1000)) LLAMA_SLOT_CACHE=$SC GGML_SDOT_NUMA_MOVE=1 GGML_MLOCK_BUFFERS=64 LLAMA_API_KEY=$PD_KEY \
      $B/bin/llama-server -m $MQ -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mlock -c $W -b 64 -ub 64 -np $NP --kv-unified --cache-ram 1 --jinja --slot-save-path $L/ --host 0.0.0.0 --port 18091 --threads-http 24 --ctx-checkpoints 1 > $D/d.log 2>&1 & PB=$!
    ok=1; for h in $(scontrol show hostnames "$SLURM_JOB_NODELIST"); do r=0; for i in $(seq 600); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' http://$h:18091/health)" = 200 ] && { r=1; break; }; [ $i -gt 20 ] && ! kill -0 $PB 2>/dev/null && break; sleep 1; done; [ $r = 1 ] || ok=0
      curl --noproxy '*' -s -m 120 -H "Authorization: Bearer $PD_KEY" http://$h:18091/completion -d '{"prompt":"The","n_predict":40}' > /dev/null; done
    m=$(av); echo "   window $W, $NP answers at once per node, GB left: $m"; [ $ok = 1 ] && awk "BEGIN{exit !(${m%% *} > 0.4)}" && break; [ $NP = ${NPS##* } ] && break; ok=0; stop_srun $PB; sleep 3; done
  if [ $ok = 1 ]; then one bash -c 'hostname -I | cut -d" " -f1' | paste -sd, > $R/d.hosts; echo $W > $R/d.window; echo $GB > $R/d.gb; touch $R/d; echo "   ready after $SECONDS s"; for i in $(seq 7000); do [ -e $R/stop ] && break; kill -0 $PB 2>/dev/null || { echo "== a server is gone"; break; }; sleep 1; done
  else echo "== no server"; tail -n 6 $D/d.log | cut -c1-200; fi; echo "   GB left at the end: $(av)"; echo "   to SSD $(grep -c "straight to SSD" $D/d.log), from SSD $(grep -c "from SSD" $D/d.log)"
  grep -hiE "error|failed|exceeded" $D/d.log | grep -v "locked in" | cut -c1-180 | sed 's/^[0-9]*: [0-9. ]*//' | sort | uniq -c | sort -rn | head -n 6 | sed 's/^/   log: /'
  stop_srun $PB; kill -TERM $PR 2>/dev/null; sleep 1; kill -KILL $PR 2>/dev/null; one rm -rf $L; rm -rf $D $R ;;
lw[A-Z])
  # Decode in a window of ~250k tokens, filled for real (the user's target for every model, 12-29: 30 - 50 tok/s per user, ~250k of context): lwI Inkling 2 Mini NVFP4 (1 node), lwM Muse with drafts (1 node), lwU Muse with
  # drafts (4 nodes), lwN Mistral with its MTP head (4 nodes), lwO the same on 3 nodes, lwQ Qwen4 (1 node)                                                         single nodes up to ~2 h, others ~30 - 40 min
  D=$HOME/lw-$PART-$$; mkdir -p $D; U=http://127.0.0.1:18090; N=${SLURM_JOB_NUM_NODES:-1}; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); E="GGML_SDOT_NUMA_MOVE=1 GGML_MLOCK_BUFFERS=64 MALLOC_ARENA_MAX=2"; X=; C=249088; [ $PART = lwJ ] && C=131072; BU=1024; G=$HOME/models/muse-glimmer15; S=$HOME/models/nemochonk
  export CHAT_KW='{ "reasoning_effort": "low" }'; case $PART in
    lwI) MM=$HOME/models/inkling2-mini/Inkling-2-Mini-NVFP4.gguf; LB="Inkling, 1 node"; BU=512 ;;
    lwQ) MM=$M; LB="Qwen4, 1 node"; BU=256; export CHAT_KW='{ "enable_thinking": false }' ;;
    lwM) MM=$G/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; LB="Muse, drafts, 1 node"; X="-md $G/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf --spec-type draft-dflash2 --spec-draft-n-max 11" ;;
    lwF) MM=$G/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; LB="Muse, 1 node, lane kernel for every pass"; E="$E GGML_FA_DEC3=1" ;;
    lwG) MM=$HOME/models/inkling2-mini/Inkling-2-Mini-NVFP4.gguf; LB="Inkling, 1 node, fp16"; BU=512 ;;
    lwJ) MM=$HOME/models/inkling2-mini/Inkling-2-Mini-NVFP4.gguf; LB="Inkling, drafts, 1 node"; BU=512; X="-md $HOME/models/inkling2-mini/dspark-Inkling-2-Mini-Q8_0.gguf --spec-type draft-dspark --spec-draft-n-max 7" ;;
    lwP) MM=$G/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; LB="Muse, 1 node" ;;
    lwU) MM=$G/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; LB="Muse, drafts, 4 nodes"; E="$E PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_CUTS=14,28,42 PIPE_TRACE=2 PIPE_DSPARK=$G/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf" ;;
    lwW) MM=$HOME/models/inkling2-mini/Inkling-2-Mini-NVFP4-h-tp0of$N.gguf; LB="Inkling, tensor parallel, $N nodes"; E="$E TP_HOSTS=$H PIPE_LINK=verbs"; BU=512 ;;   # the files of tqI, tqJ
    lwR|lwT|lwV) MM=$G/Muse-Glimmer-1.5-30B-INT4-Q4_G64-h-tp0of$N.gguf; LB="Muse, tensor parallel, drafts, $N nodes"; E="$E TP_HOSTS=$H PIPE_LINK=verbs"; X="-md $G/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf --spec-type draft-dflash2 --spec-draft-n-max 11"
      [ $PART = lwV ] && { X=; LB="Muse, tensor parallel, $N nodes"; } ;;   # lwR, lwT: with drafts, lwV without; the files of tqH
    lwN) MM=$S/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf; LB="Mistral, MTP, 4 nodes"; E="$E PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_CUTS=11,22,33 PIPE_TRACE=2 PIPE_DSPARK=$S/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf" ;;
    lwO) MM=$S/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf; LB="Mistral, MTP, 3 nodes"; E="$E PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_CUTS=16,32 PIPE_TRACE=2 PIPE_DSPARK=$S/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf" ;; esac
  TPL=; case $MM in *-h-tp0of*) TPL=/tmp/$USER/tp-$SLURM_JOB_ID; clang++ -O2 -mcpu=a64fx -std=c++17 -Iggml/include a64fx/tools/tp-split.cpp $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a -fopenmp -ldl -lm $( [ -e /usr/lib64/libibverbs.so ] && echo -libverbs ) -o $D/tps   # tensor parallelism: every node makes its own file on its local SSD
    srun --overlap -N $N --ntasks-per-node=1 -c 48 bash -c "mkdir -p $TPL && $D/tps ${MM%-h-tp0of*}.gguf $TPL/m $N \$SLURM_PROCID" 2>&1 | grep -v " cut over " | sort -u | sed 's/^/   /' | cut -c1-160; MM=$TPL/m-tp0of$N.gguf ;; esac
  srun --overlap -K -N $N --ntasks-per-node=1 -c 48 -l env $E $B/bin/llama-server -m $MM -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mlock -c $C -b $BU -ub $BU -np 1 --cache-ram 0 --ctx-checkpoints 1 --jinja --host 127.0.0.1 --port 18090 $X > $D/s.log 2>&1 & P=$!
  ok=0; for i in $(seq 700); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $U/health)" = 200 ] && { ok=1; break; }; kill -0 $P 2>/dev/null || break; sleep 1; done; av() { srun --overlap -N $N --ntasks-per-node=1 awk '/MemAvailable/{printf "%.2f\n", $2/1048576}' /proc/meminfo | sort -n | paste -sd' ' -; }
  if [ $ok = 1 ]; then echo "   $LB, window $C, GB left $(av)"; timeout -s KILL 10500 python3 a64fx/tools/window-chat.py $U "$LB" ${LWD:-$([ $PART = lwJ ] && echo 8192,32768,65536,120000 || echo 8192,32768,65536,131072,240000)} 200 2>&1 | grep -E "WIN|Error" | cut -c1-260; echo "   GB left $(av)"; else echo "== no server"; grep -E "ASSERT|ABORT|abort|pipeline:|tensor par" $D/s.log | head -n 6 | cut -c1-240; tail -n 8 $D/s.log | cut -c1-200; fi
  kill -0 $P 2>/dev/null || { echo "== the server is gone"; tail -n 6 $D/s.log | cut -c1-220; }; grep -hiE "error|failed" $D/s.log | tail -n 4 | cut -c1-200; grep -h TRACE $D/s.log | tail -n $N | cut -c1-260; stop_srun $P; [ -n "$TPL" ] && srun --overlap -N $N --ntasks-per-node=1 rm -rf $TPL; rm -rf $D ;;
pgY)
  # Four nodes with tensor parallelism that answer for Muse read on an L40S (gpY of gpu-verify.sh): every node gets the state of its own heads. Without drafts, then with DFlash-2            ~45 min
  N=4; R=$HOME/gpl-rdv/${RDV:-x}; L=/tmp/$USER/pd-$$; D=$HOME/pd-$$; mkdir -p $D; echo "   waiting for the GPU's side"; for i in $(seq 2400); do [ -e $R/gpu ] && break; sleep 1; done; [ -e $R/gpu ] && [ ! -e $R/stop ] || { echo "== the GPU's side did not come"; rm -rf $D; exit 0; }
  PD_KEY=$(cat $R/key); G=$(cat $R/gpu.ips); S=$HOME/models/muse-glimmer15; MM=$S/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; TPL=/tmp/$USER/tp-$SLURM_JOB_ID; HL=($(scontrol show hostnames "$SLURM_JOB_NODELIST")); H=$(IFS=,; echo "${HL[*]}"); srun --overlap -N $N --ntasks-per-node=1 mkdir -p $L
  srun --overlap -N $N --ntasks-per-node=1 $B/state-send recv 18095 $L $G > $D/recv.log 2>&1 & PR=$!; for h in ${HL[@]}; do srun --overlap -N 1 -w $h --ntasks-per-node=1 bash -c 'hostname -I | cut -d" " -f1'; done | paste -sd+ > $R/d.hosts
  clang++ -O2 -mcpu=a64fx -std=c++17 -Iggml/include a64fx/tools/tp-split.cpp $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a -fopenmp -ldl -lm $( [ -e /usr/lib64/libibverbs.so ] && echo -libverbs ) -o $D/tps
  srun --overlap -N $N --ntasks-per-node=1 -c 48 bash -c "mkdir -p $TPL && $D/tps $MM $TPL/m $N \$SLURM_PROCID" 2>&1 | grep -v " cut over " | sort -u | sed 's/^/   /' | cut -c1-160
  for a in none drafts; do X=; [ $a = drafts ] && X="-md $S/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf --spec-type draft-dflash2 --spec-draft-n-max 11"
    srun --overlap -K -N $N --ntasks-per-node=1 -c 48 -l env LLAMA_SLOT_CACHE=1 GGML_SDOT_NUMA_MOVE=1 GGML_MLOCK_BUFFERS=64 LLAMA_API_KEY=$PD_KEY PIPE_LINK=verbs TP_HOSTS=$H $B/bin/llama-server -m $TPL/m-tp0of$N.gguf -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 \
      -fa on -lm mlock -c 249088 -b 1024 -ub 1024 -np 1 --cache-ram 0 --ctx-checkpoints 1 --jinja --slot-save-path $L/ --host 0.0.0.0 --port 18091 $X > $D/d.log 2>&1 & PB=$!; ok=0
    for i in $(seq 700); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:18091/health)" = 200 ] && { ok=1; break; }; kill -0 $PB 2>/dev/null || break; sleep 1; done; [ $ok = 1 ] || { echo "== no server ($a)"; tail -n 8 $D/d.log | cut -c1-200; touch $R/gone; break; }
    echo "   $a: ready after $SECONDS s"; touch $R/d-$a; for i in $(seq 4000); do [ -e $R/next-$a ] || [ -e $R/stop ] && break; sleep 1; done; grep -hiE "error|failed|cannot read" $D/d.log | tail -n 4 | cut -c1-200; stop_srun $PB; done
  kill -TERM $PR 2>/dev/null; sleep 1; kill -KILL $PR 2>/dev/null; srun --overlap -N $N --ntasks-per-node=1 rm -rf $L $TPL; rm -rf $D; for i in $(seq 60); do [ -e $R/stop ] && break; sleep 1; done; rm -rf $R ;;
pgZ)
  # Four nodes with tensor parallelism that answer for Inkling read on an L40S (gpZ of gpu-verify.sh)                                                              ~40 min
  N=4; R=$HOME/gpl-rdv/${RDV:-x}; L=/tmp/$USER/pd-$$; D=$HOME/pd-$$; mkdir -p $D; echo "   waiting for the GPU's side"; for i in $(seq 2400); do [ -e $R/gpu ] && break; sleep 1; done; [ -e $R/gpu ] && [ ! -e $R/stop ] || { echo "== the GPU's side did not come"; rm -rf $D; exit 0; }
  PD_KEY=$(cat $R/key); G=$(cat $R/gpu.ips); S=$HOME/models/inkling2-mini; MM=$S/Inkling-2-Mini-NVFP4.gguf; TPL=/tmp/$USER/tp-$SLURM_JOB_ID; HL=($(scontrol show hostnames "$SLURM_JOB_NODELIST")); H=$(IFS=,; echo "${HL[*]}"); srun --overlap -N $N --ntasks-per-node=1 mkdir -p $L
  srun --overlap -N $N --ntasks-per-node=1 $B/state-send recv 18095 $L $G > $D/recv.log 2>&1 & PR=$!; for h in ${HL[@]}; do srun --overlap -N 1 -w $h --ntasks-per-node=1 bash -c 'hostname -I | cut -d" " -f1'; done | paste -sd+ > $R/d.hosts
  clang++ -O2 -mcpu=a64fx -std=c++17 -Iggml/include a64fx/tools/tp-split.cpp $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a -fopenmp -ldl -lm $( [ -e /usr/lib64/libibverbs.so ] && echo -libverbs ) -o $D/tps
  srun --overlap -N $N --ntasks-per-node=1 -c 48 bash -c "mkdir -p $TPL && $D/tps $MM $TPL/m $N \$SLURM_PROCID" 2>&1 | grep -v " cut over " | sort -u | sed 's/^/   /' | cut -c1-160
  for a in none; do X=; [ $a = drafts ] && X="-md $S/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf --spec-type draft-dflash2 --spec-draft-n-max 11"
    srun --overlap -K -N $N --ntasks-per-node=1 -c 48 -l env LLAMA_SLOT_CACHE=1 GGML_SDOT_NUMA_MOVE=1 GGML_MLOCK_BUFFERS=64 LLAMA_API_KEY=$PD_KEY PIPE_LINK=verbs TP_HOSTS=$H $B/bin/llama-server -m $TPL/m-tp0of$N.gguf -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 \
      -fa on -lm mlock -c 249088 -b 512 -ub 512 -np 1 --cache-ram 0 --ctx-checkpoints 1 --jinja --slot-save-path $L/ --host 0.0.0.0 --port 18091 $X > $D/d.log 2>&1 & PB=$!; ok=0
    for i in $(seq 700); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:18091/health)" = 200 ] && { ok=1; break; }; kill -0 $PB 2>/dev/null || break; sleep 1; done; [ $ok = 1 ] || { echo "== no server ($a)"; tail -n 8 $D/d.log | cut -c1-200; touch $R/gone; break; }
    echo "   $a: ready after $SECONDS s"; touch $R/d-$a; for i in $(seq 4000); do [ -e $R/next-$a ] || [ -e $R/stop ] && break; sleep 1; done; grep -hiE "error|failed|cannot read" $D/d.log | tail -n 4 | cut -c1-200; stop_srun $PB; done
  kill -TERM $PR 2>/dev/null; sleep 1; kill -KILL $PR 2>/dev/null; srun --overlap -N $N --ntasks-per-node=1 rm -rf $L $TPL; rm -rf $D; for i in $(seq 60); do [ -e $R/stop ] && break; sleep 1; done; rm -rf $R ;;
pgI)
  # The answering group of the load test gpI: Muse, 4 full windows, prompt cache on every node's SSD                                                            ~70 min
  N=4; R=$HOME/gpl-rdv/${RDV:-x}; L=/tmp/$USER/pd-$$; D=$HOME/pd-$$; mkdir -p $D; echo "   waiting for the GPU's side"; for i in $(seq 2400); do [ -e $R/gpu ] && break; sleep 1; done; [ -e $R/gpu ] && [ ! -e $R/stop ] || { echo "== the GPU's side did not come"; rm -rf $D; exit 0; }
  PD_KEY=$(cat $R/key); G=$(cat $R/gpu.ips); S=$HOME/models/muse-glimmer15; MM=$S/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; TPL=/tmp/$USER/tp-$SLURM_JOB_ID; HL=($(scontrol show hostnames "$SLURM_JOB_NODELIST")); H=$(IFS=,; echo "${HL[*]}"); srun --overlap -N $N --ntasks-per-node=1 mkdir -p $L
  srun --overlap -N $N --ntasks-per-node=1 $B/state-send recv 18095 $L $G > $D/recv.log 2>&1 & PR=$!; for h in ${HL[@]}; do srun --overlap -N 1 -w $h --ntasks-per-node=1 bash -c 'hostname -I | cut -d" " -f1'; done | paste -sd+ > $R/d.hosts
  clang++ -O2 -mcpu=a64fx -std=c++17 -Iggml/include a64fx/tools/tp-split.cpp $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a -fopenmp -ldl -lm $( [ -e /usr/lib64/libibverbs.so ] && echo -libverbs ) -o $D/tps
  srun --overlap -N $N --ntasks-per-node=1 -c 48 bash -c "mkdir -p $TPL && $D/tps $MM $TPL/m $N \$SLURM_PROCID" 2>&1 | grep -v " cut over " | sort -u | sed 's/^/   /' | cut -c1-160
  for a in none; do X=; [ $a = drafts ] && X="-md $S/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf --spec-type draft-dflash2 --spec-draft-n-max 11"
    srun --overlap -K -N $N --ntasks-per-node=1 -c 48 -l env LLAMA_SLOT_CACHE=1 LLAMA_CACHE_DISK=/tmp/$USER/tpc-$SLURM_JOB_ID LLAMA_CACHE_DISK_MIB=100000 GGML_SDOT_NUMA_MOVE=1 GGML_MLOCK_BUFFERS=64 LLAMA_API_KEY=$PD_KEY PIPE_LINK=verbs TP_HOSTS=$H $B/bin/llama-server -m $TPL/m-tp0of$N.gguf -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 \
      -fa on -lm mlock -c 996352 -b 1024 -ub 1024 -np 4 --kv-unified --cache-ram 1 --ctx-checkpoints 4 --jinja --slot-save-path $L/ --host 0.0.0.0 --port 18091 $X > $D/d.log 2>&1 & PB=$!; ok=0
    for i in $(seq 700); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:18091/health)" = 200 ] && { ok=1; break; }; kill -0 $PB 2>/dev/null || break; sleep 1; done; [ $ok = 1 ] || { echo "== no server ($a)"; tail -n 8 $D/d.log | cut -c1-200; touch $R/gone; break; }
    echo "   $a: ready after $SECONDS s, GB left $(srun --overlap -N $N --ntasks-per-node=1 awk '/MemAvailable/{printf "%.1f ", $2 / 1048576}' /proc/meminfo | paste -sd' ')"; touch $R/d-$a; for i in $(seq 7000); do [ -e $R/next-$a ] || [ -e $R/stop ] && break; sleep 1; done; grep -hiE "error|failed|cannot read" $D/d.log | tail -n 4 | cut -c1-200; stop_srun $PB; done
  kill -TERM $PR 2>/dev/null; sleep 1; kill -KILL $PR 2>/dev/null; srun --overlap -N $N --ntasks-per-node=1 rm -rf $L $TPL /tmp/$USER/tpc-$SLURM_JOB_ID; rm -rf $D; for i in $(seq 60); do [ -e $R/stop ] && break; sleep 1; done; rm -rf $R ;;
pgJ)
  # The answering group of the load test gpJ: Inkling, 4 full windows (its experts cut over the nodes: 5.7 GB a node), prompt cache on every node's SSD                                                            ~70 min
  N=4; R=$HOME/gpl-rdv/${RDV:-x}; L=/tmp/$USER/pd-$$; D=$HOME/pd-$$; mkdir -p $D; echo "   waiting for the GPU's side"; for i in $(seq 2400); do [ -e $R/gpu ] && break; sleep 1; done; [ -e $R/gpu ] && [ ! -e $R/stop ] || { echo "== the GPU's side did not come"; rm -rf $D; exit 0; }
  PD_KEY=$(cat $R/key); G=$(cat $R/gpu.ips); S=$HOME/models/inkling2-mini; MM=$S/Inkling-2-Mini-NVFP4.gguf; TPL=/tmp/$USER/tp-$SLURM_JOB_ID; HL=($(scontrol show hostnames "$SLURM_JOB_NODELIST")); H=$(IFS=,; echo "${HL[*]}"); srun --overlap -N $N --ntasks-per-node=1 mkdir -p $L
  srun --overlap -N $N --ntasks-per-node=1 $B/state-send recv 18095 $L $G > $D/recv.log 2>&1 & PR=$!; for h in ${HL[@]}; do srun --overlap -N 1 -w $h --ntasks-per-node=1 bash -c 'hostname -I | cut -d" " -f1'; done | paste -sd+ > $R/d.hosts
  clang++ -O2 -mcpu=a64fx -std=c++17 -Iggml/include a64fx/tools/tp-split.cpp $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a -fopenmp -ldl -lm $( [ -e /usr/lib64/libibverbs.so ] && echo -libverbs ) -o $D/tps
  srun --overlap -N $N --ntasks-per-node=1 -c 48 bash -c "mkdir -p $TPL && $D/tps $MM $TPL/m $N \$SLURM_PROCID" 2>&1 | grep -v " cut over " | sort -u | sed 's/^/   /' | cut -c1-160
  for a in none; do X=; [ $a = drafts ] && X="-md $S/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf --spec-type draft-dflash2 --spec-draft-n-max 11"
    srun --overlap -K -N $N --ntasks-per-node=1 -c 48 -l env LLAMA_SLOT_CACHE=1 LLAMA_CACHE_DISK=/tmp/$USER/tpc-$SLURM_JOB_ID LLAMA_CACHE_DISK_MIB=100000 GGML_SDOT_NUMA_MOVE=1 GGML_MLOCK_BUFFERS=64 LLAMA_API_KEY=$PD_KEY PIPE_LINK=verbs TP_HOSTS=$H $B/bin/llama-server -m $TPL/m-tp0of$N.gguf -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 \
      -fa on -lm mlock -c 996352 -b 512 -ub 512 -np 4 --kv-unified --cache-ram 1 --ctx-checkpoints 4 --jinja --slot-save-path $L/ --host 0.0.0.0 --port 18091 $X > $D/d.log 2>&1 & PB=$!; ok=0
    for i in $(seq 700); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:18091/health)" = 200 ] && { ok=1; break; }; kill -0 $PB 2>/dev/null || break; sleep 1; done; [ $ok = 1 ] || { echo "== no server ($a)"; tail -n 8 $D/d.log | cut -c1-200; touch $R/gone; break; }
    echo "   $a: ready after $SECONDS s, GB left $(srun --overlap -N $N --ntasks-per-node=1 awk '/MemAvailable/{printf "%.1f ", $2 / 1048576}' /proc/meminfo | paste -sd' ')"; touch $R/d-$a; for i in $(seq 7000); do [ -e $R/next-$a ] || [ -e $R/stop ] && break; sleep 1; done; grep -hiE "error|failed|cannot read" $D/d.log | tail -n 4 | cut -c1-200; stop_srun $PB; done
  kill -TERM $PR 2>/dev/null; sleep 1; kill -KILL $PR 2>/dev/null; srun --overlap -N $N --ntasks-per-node=1 rm -rf $L $TPL /tmp/$USER/tpc-$SLURM_JOB_ID; rm -rf $D; for i in $(seq 60); do [ -e $R/stop ] && break; sleep 1; done; rm -rf $R ;;
pr[ABOL])
  # The production launcher itself (a64fx/serve/node.sh, PROD_TEST=1), one configuration after the other: prA one node, prB four nodes, prO four nodes behind a card (with gpO of gpu-verify.sh)         ~50 / ~60 / ~40 min
  case $PART in prA) L="qwen4-1 qwen4-1-solo muse-1 inkling-1" ;; prB) L="qwen4-4-solo qwen4-4 muse-4 muse-2 inkling-4 mistral-4 mistral-3" ;; prO) L="qwen4-gpu muse-4-gpu inkling-4-gpu" ;; prL) L="mistral-4-gpu" ;; esac
  for c in $L; do Q=$HOME/gpl-rdv/prod-${RDV:-$SLURM_JOB_ID}-$c; echo "== $c"; SRC=$SRC PROD_TEST=1 PROD_DIR=$Q timeout -s KILL 2400 bash a64fx/serve/node.sh $c 2>&1 | grep -v "first line of\|Bearer" | cut -c1-240; [ $PART = prO ] || [ $PART = prL ] || rm -rf $Q; done ;;
prM)
  # Mistral with several users (p110: 49 / 29 / 15 tok/s each at 1 / 2 / 4): the indexer and its top k looked through the whole cache of 4 windows; now through the user's own cells. One layer alone, then the
  # server: as in p110, with the change, with the change and without drafts                                                                                  ~25 min
  O=/tmp/prm-$$; mkdir -p $O; clang++ -O2 -mcpu=a64fx -std=c++17 -Iggml/include a64fx/tools/test-li-range.cpp $(for k in 1 2; do echo $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a; done) -fopenmp -ldl -lm $([ -e /usr/lib64/libibverbs.so ] && echo -libverbs) -o $O/t && {
    $O/t; for b in 249088,8192 996352,8192 996352,240000; do LI_BENCH=$b numactl --interleave=all $O/t 2>/dev/null || LI_BENCH=$b $O/t; done; }; rm -rf $O
  for v in "as in p110|GGML_LI_RANGE=0|" "own cells only|GGML_LI_RANGE=1|" "own cells only, no drafts|GGML_LI_RANGE=1|1"; do IFS='|' read l e nd <<< "$v"; Q=$HOME/gpl-rdv/prod-$SLURM_JOB_ID-m; rm -rf $Q; echo "== $l"
    SRC=$SRC PROD_TEST=1 PROD_XENV="$e PIPE_DSPARK_STAT=1" PROD_NODRAFT=$nd PROD_DIR=$Q timeout -s KILL 1500 bash a64fx/serve/node.sh mistral-4 2>&1 | grep -v "first line of\|Bearer" | cut -c1-240
    grep -hE "prompt eval time" $Q/server.log | grep -oE "/ +[0-9]+ tokens|[0-9.]+ tokens per second" | paste -sd' ' | cut -c1-700; done; rm -rf $Q ;;
prS)
  # One user with the full window has no room for the HQ8 file (0.9 GB left): the hyper-connections alone in 8 bits take 0.18 GB more and name the reference's token at 87 % instead of 81 %. Makes
  # ~/models/Qwen4-35B-A3B-Q4_G64-HC8.gguf (32.1 GB) and runs it against today's file up to a full window                                                              ~45 min
  O=$HOME/models/Qwen4-35B-A3B-Q4_G64.gguf; N=$HOME/models/Qwen4-35B-A3B-Q4_G64-HC8.gguf
  if [ ! -e $N ]; then clang++ -O2 -mcpu=a64fx -std=c++17 -fopenmp -Iggml/include a64fx/tools/gguf-mix.cpp $(for k in 1 2; do echo $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a; done) -ldl -lm $([ -e /usr/lib64/libibverbs.so ] && echo -libverbs) -o /tmp/mix-$$ || exit 1
    /tmp/mix-$$ $O $N.part -from $HOME/models/Qwen4-35B-A3B-Q8_0.gguf "hc_" | tail -n 1; [ "$(stat -c %s $N.part)" -gt 32000000000 ] && mv $N.part $N; rm -f /tmp/mix-$$; fi; ls -la $N | awk '{print "   " $5}'
  for m in $N $O; do Q=$HOME/gpl-rdv/prod-$SLURM_JOB_ID-s; rm -rf $Q; echo "== qwen4-1-solo $(basename $m)"
    SRC=$SRC PROD_TEST=1 PROD_ASK=1 PROD_MODEL=$m PROD_MODES=code,prose PROD_DEPTHS=8192,32768,120000,240000 PROD_DIR=$Q timeout -s KILL 2400 bash a64fx/serve/node.sh qwen4-1-solo 2>&1 | grep -v "first line of\|Bearer" | cut -c1-900; done; rm -rf $Q
  lfs quota -h -u "$USER" "$HOME" 2>/dev/null | tail -n 1 | awk '{print "   quota: " $2 " of " $4}' ;;
prT)
  # One user with the more accurate Qwen4 file and a smaller window (qwen4-1-solo-hq): what is left of the memory at 208896 and 221184 tokens, with the window almost full                    ~35 min
  for c in 208896 221184; do Q=$HOME/gpl-rdv/prod-$SLURM_JOB_ID-t; rm -rf $Q; echo "== qwen4-1-solo-hq, window $c"
    SRC=$SRC PROD_TEST=1 PROD_CTX=$c PROD_MODES=code,prose PROD_DEPTHS=8192,32768,120000,$((c - 8896)) PROD_DIR=$Q timeout -s KILL 2400 bash a64fx/serve/node.sh qwen4-1-solo-hq 2>&1 | grep -v "first line of\|Bearer" | cut -c1-400; awk '/MemAvailable/{printf "   GB free after the stop %.1f\n", $2/1048576}' /proc/meminfo; done; rm -rf $Q ;;
prQ|prR)
  # The more accurate Qwen4 file (HQ8, a029) in the launcher against today's: prQ one node (a smaller window for it: 1.2 GB more weights, 1.4 GB were left), prR the pipeline of four nodes with the MTP
  # head; answers to read                                                                                                                                            ~25 / ~35 min
  O=$HOME/models/Qwen4-35B-A3B-Q4_G64.gguf; N=$HOME/models/Qwen4-35B-A3B-Q4_G64-HQ8.gguf
  case $PART in prQ) L=("qwen4-1 $O 196608" "qwen4-1 $N 131072" "qwen4-1 $O 131072" "qwen4-1 $N 163840") ;; prR) L=("qwen4-4 $N" "qwen4-4 $O") ;; esac
  for x in "${L[@]}"; do set -- $x; Q=$HOME/gpl-rdv/prod-$SLURM_JOB_ID-q; rm -rf $Q; echo "== $1 $(basename $2) ${3:-}"
    SRC=$SRC PROD_TEST=1 PROD_ASK=1 PROD_MODEL=$2 PROD_CTX=${3:-} PROD_MODES=code,prose PROD_XENV="PIPE_DSPARK_STAT=1" PROD_DIR=$Q timeout -s KILL 1500 bash a64fx/serve/node.sh $1 2>&1 | grep -v "first line of\|Bearer" | cut -c1-900
    grep -hE "DRAFTER|rror|unsupported" $Q/server.log | tail -n 3 | cut -c1-240; done; rm -rf $Q ;;
prV)
  # The same server right after the copy of the tables to the SSD and after one more start (70 and 82 tok/s in s053): three starts of qwen4-1-solo-hq, the copy made anew for the first and the last   ~25 min
  N=$HOME/models/Qwen4-35B-A3B-Q4_G64-HQ8.gguf; S=/tmp/$USER/llama-stage; I=$(printf '%x' $(stat -c %i $N))
  for v in "the copy made in this start|1|1" "copy present||1" "the copy made, then the launcher's second start|1|"; do IFS='|' read l c no <<< "$v"; [ -z "$c" ] || rm -f $S/llama-stage-*$I*.bin; Q=$HOME/gpl-rdv/prod-$SLURM_JOB_ID-v; rm -rf $Q; echo "== $l"
    SRC=$SRC PROD_TEST=1 PROD_NORESTART=$no PROD_MODES=code,prose PROD_DEPTHS=8192 PROD_DIR=$Q timeout -s KILL 1500 bash a64fx/serve/node.sh qwen4-1-solo-hq 2>&1 | grep -v "first line of\|Bearer" | cut -c1-300; grep -c "LLAMA_STAGE: staged" $Q/server.log; done; rm -rf $Q ;;
prU)
  # Why Flash-Next writes 12 - 28 tok/s on 4 nodes and reads 43 (p118): each stage's time per pass and page faults, then the operations of a token and of a prompt on every stage; memory on the nodes   ~25 min
  export PROD_CTX=65536 PROD_USERS=1 PROD_NODRAFT=1
  for v in "trace|PIPE_TRACE=1|8192" "operations, one token|GGML_OP_PROF=128 GGML_OP_PROF_SKIP=8 LLAMA_MOE_ENGINE_DEBUG=1|512" "operations, 512 tokens|GGML_OP_PROF=4 GGML_OP_PROF_SKIP=1|4096"; do IFS='|' read l e d <<< "$v"; Q=$HOME/gpl-rdv/prod-$SLURM_JOB_ID-u; rm -rf $Q; echo "== $l"
    SRC=$SRC PROD_TEST=1 PROD_XENV="$e" PROD_DEPTHS=$d PROD_WT=500 PROD_DIR=$Q timeout -s KILL 1500 bash a64fx/serve/node.sh flashnext-4 2>&1 | grep -v "first line of\|Bearer\|^srun\|slurmstepd" | cut -c1-300
    grep -E "LLAMA_STAGE|lazy read|per_layer" $Q/server.log | cut -c1-240 | head -n 8; grep -E "engine|MoE FFN|FFN half|factors of gate|separate nodes|hc mix|fused .*(not|disab)" $Q/server.log | cut -c1-230 | sort -u -t: -k1,3 | head -n 16
    case $l in trace) for r in 0 1 2 3; do grep "^$r:" $Q/server.log | grep -iE "trace|a pass|faults" | awk 'NR % 6 == 0' | tail -n 12 | cut -c1-260; done ;;
      *) for r in 0 1 2 3; do grep "^$r:" $Q/server.log | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{k = n > 1 ? n - 1 : n; c=split(b[k],L,"\n"); for(j=1;j<=c && j<=42;j++) if(L[j]!="") print substr(L[j],1,210)}'; done ;; esac
  done; rm -rf $Q ;;
qoB|qoC|qoD)
  # Qwen3.8-Flash-Next (NVFP4) with every layer split over the nodes (tensor parallelism: each node has a share of the heads and of every expert's hidden units, two sums a layer). qoB: 4 nodes, first the
  # one-node steps against the same step in one process, then no drafts (with and without those steps), a full window, MTP, DFlash-2   ~70 min; qoC: 8 nodes, no drafts and MTP with a full window   ~35 min
  FN=$HOME/models/qwen38-fn; DD=$(ls $FN/*DFlash2*.gguf 2>/dev/null | head -n 1); XP="LLAMA_MOE_ENGINE_DEBUG=1 GGML_XG_PROF=1"
  if [ $PART = qoB ]; then P=flashnext-tp4; for k in 2 4; do env OMP_PROC_BIND=false OMP_WAIT_POLICY=passive GGML_SDOT_Q4=1 GGML_SDOT_YIELD=1 timeout -s KILL 600 $B/test-tp $k > /tmp/ttp-$$ 2>&1; echo "== test-tp, $k processes: exit $?, $(grep -c 'OK$' /tmp/ttp-$$) OK"; grep -v "OK$" /tmp/ttp-$$ | sort | uniq -c | head -n 6; tail -n 2 /tmp/ttp-$$; done; rm -f /tmp/ttp-$$
    V=("no drafts|1|||65536|4|2048,8192,32768" "no drafts, separate steps|1||LLAMA_FFN_HALF=0 LLAMA_MIXER_HALF=0|65536|1|2048" "no drafts, operations of a token|1||GGML_OP_PROF=128 GGML_OP_PROF_SKIP=8|16384|1|512" "no drafts, full window|1|||249088|4|2048,32768,120000,240000" "MTP||||249088|4|2048,8192,32768,120000,240000" "DFlash-2||$DD|PROD_SPEC=draft-dflash2 PROD_NMAX=7|249088|4|2048,8192,32768,120000,240000")
  else P=flashnext-tp8; V=("no drafts|1|||249088|4|2048,8192,32768,120000,240000" "MTP||||249088|4|2048,8192,32768,120000,240000" "DFlash-2||$DD|PROD_SPEC=draft-dflash2 PROD_NMAX=7|249088|4|2048,32768,120000"); fi
  # qoD: 4 nodes with the experts' memory balanced: where the time of a token goes, behind 2k and behind 120k, then windows of 131k and 249k with and without drafts   ~70 min
  [ $PART = qoD ] && { P=flashnext-tp4; V=("no drafts, operations of a token|1||GGML_OP_PROF=128 GGML_OP_PROF_SKIP=8 LLAMA_DECODE_PROF=2 LLAMA_SERVER_PROF=1|131072|1|2048" "no drafts, operations of a token behind 120k|1||GGML_OP_PROF=128 GGML_OP_PROF_SKIP=8 LLAMA_DECODE_PROF=2 LLAMA_SERVER_PROF=1|131072|1|120000"
    "no drafts|1|||131072|4|2048,32768,120000" "DFlash-2||$DD|PROD_SPEC=draft-dflash2 PROD_NMAX=7|131072|4|2048,8192,32768,120000" "MTP||||65536|2|2048,32768" "no drafts, full window|1|||249088|2|2048,120000,240000" "DFlash-2, full window||$DD|PROD_SPEC=draft-dflash2 PROD_NMAX=7|249088|2|2048,120000,240000"); }
  for v in "${V[@]}"; do IFS='|' read l nd dr e cx us d <<< "$v"; Q=$HOME/gpl-rdv/prod-$SLURM_JOB_ID-t; rm -rf $Q; echo "== $P, $l, window $cx"; unset PROD_SPEC PROD_NMAX; for x in $e; do case $x in PROD_*) export "$x"; e=${e/$x/} ;; esac; done
    SRC=$SRC PROD_TEST=1 PROD_ASK=1 PROD_CTX=$cx PROD_USERS=$us PROD_DRAFTER=$dr PROD_XENV="$e $XP" PROD_NODRAFT=$nd PROD_MODES=code,prose PROD_DEPTHS=$d PROD_DIR=$Q timeout -s KILL 2400 bash a64fx/serve/node.sh $P 2>&1 | grep -v "first line of\|Bearer" | cut -c1-900
    grep -hE "tensor parallelism|FFN half|mixer half|separate nodes|factors of gate|xgroup|XG_SUM|draft acceptance|DECODE_PROF|rror|unsupported|unknown|ASSERT" $Q/server.log | sort -u | head -n 26 | cut -c1-260
    awk '/^ *0:.*=== GGML_OP_PROF/{n++; b[n]=""} /^ *0:/{b[n]=b[n]"\n"$0} END{k = n > 1 ? n - 1 : n; if (k) {c=split(b[k],L,"\n"); for(j=1;j<=c && j<=34;j++) if(L[j]!="") print substr(L[j],1,200)}}' $Q/server.log; done; rm -rf $Q ;;
prZ|qoA)
  # Qwen3.8-Flash-Next (NVFP4) with the experts in the one-node step, and DFlash-2 for a single user. prZ: 4 nodes (is the step used, no drafts, MTP, DFlash-2)   ~45 min; qoA: 8 nodes, DFlash-2 with two full
  # windows for up to 16 users (with four it did not fit, p122)                                                                                                       ~25 min
  FN=$HOME/models/qwen38-fn; DD=$(ls $FN/*DFlash2*.gguf 2>/dev/null | head -n 1); DE="PIPE_SPEC_W=3 PIPE_SPEC_B=7 PIPE_DSPARK_KEEP=2"
  if [ $PART = prZ ]; then P=flashnext-4; V=("no drafts|1||LLAMA_MOE_ENGINE_DEBUG=1|249088|4|2048,8192,32768,120000" "MTP, only user|||PIPE_SPEC_W=1|249088|4|2048,8192,32768,120000,240000" "DFlash-2, only user||$DD|$DE|249088|4|2048,8192,32768,120000,240000"); C=13,26,40
  else P=flashnext-8; V=("DFlash-2, only user||$DD|$DE|498176|16|2048,8192,32768,120000,248000"); C=7,13,20,27,34,41,46; fi
  for v in "${V[@]}"; do IFS='|' read l nd dr e cx us d <<< "$v"; Q=$HOME/gpl-rdv/prod-$SLURM_JOB_ID-z; rm -rf $Q; echo "== $P, $l, window $cx"
    SRC=$SRC PROD_TEST=1 PROD_ASK=1 PROD_CUTS=$C PROD_CTX=$cx PROD_USERS=$us PROD_DRAFTER=$dr PROD_XENV="$e PIPE_DSPARK_STAT=1" PROD_NODRAFT=$nd PROD_MODES=code,prose PROD_DEPTHS=$d PROD_DIR=$Q timeout -s KILL 2400 bash a64fx/serve/node.sh $P 2>&1 | grep -v "first line of\|Bearer" | cut -c1-900
    grep -hE "DRAFTER|FFN half|separate nodes|factors of gate|rror|unsupported|unknown" $Q/server.log | sort -u | head -n 14 | cut -c1-260; done; rm -rf $Q ;;
prY)
  # Agnes 3.1 Flash (48 layers of Qwen4-35B-A3B's shape, layers 16 .. 27 a loop of 4 layers written out 3 times): waits for the file, converts its experts to the fast 4-bit format on this node's SSD and runs the
  # single-node Qwen4 server with it: three answers to read, 1 and 2 users, code and prose, and one user behind 2k .. 120k tokens; then the operations of a token                                 ~60 min
  I=$HOME/models/agnes31/Agnes-3.1-Flash-Q4_K_M.gguf; N=/tmp/$USER/agnes/Agnes-3.1-Flash-Q4_G64-HQ8-loop.gguf; rm -f /tmp/$USER/agnes/Agnes-3.1-Flash-Q4_G64-HQ8.gguf; mkdir -p ${N%/*}; for k in $(seq 40); do [ -s $I ] && break; sleep 60; done; [ -s $I ] || { echo "the file is not there"; exit 0; }
  if [ ! -s $N ]; then clang++ -O2 -mcpu=a64fx -std=c++17 -fopenmp -Iggml/include a64fx/tools/gguf-mix.cpp $(for k in 1 2; do echo $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a; done) -ldl -lm $([ -e /usr/lib64/libibverbs.so ] && echo -libverbs) -o /tmp/mix-$$ || exit 1
    t0=$SECONDS; OMP_NUM_THREADS=48 /tmp/mix-$$ $I $N.part -loop 16 4 3 -to q4_g64 '_exps|_shexp' | tail -n 2 && mv $N.part $N; rm -f /tmp/mix-$$; echo "   converted in $((SECONDS - t0)) s"; fi; ls -la $N | awk '{print "   " $5}'
  for v in "163840 tokens|163840|PIPE_X=1|2048,8192,32768,120000" "131072 tokens|131072|PIPE_X=1|2048,8192,32768,120000" "operations of a token|32768|GGML_OP_PROF=128 GGML_OP_PROF_SKIP=8 LLAMA_MOE_ENGINE_DEBUG=1|512"; do IFS='|' read l c e d <<< "$v"; [ $c -gt 32768 ] && [ -n "${big:-}" ] && continue; Q=$HOME/gpl-rdv/prod-$SLURM_JOB_ID-y; rm -rf $Q; echo "== $l"
    SRC=$SRC PROD_TEST=1 PROD_ASK=1 PROD_MODEL=$N PROD_CTX=$c PROD_XENV="$e" PROD_MODES=code,prose PROD_DEPTHS=$d PROD_DIR=$Q timeout -s KILL 2400 bash a64fx/serve/node.sh qwen4-1-solo 2>&1 | grep -v "first line of\|Bearer" | cut -c1-900 | tee /tmp/pry-$$; sleep 20; mkdir -p $Q
    [ $c -gt 32768 ] && awk -v s=1 '/WIN .*120000:/{ if ($(NF - 1) > 20) s = 0 } END{exit s}' /tmp/pry-$$ && big=1   # the window fits: no swapping
    grep -E "n_layer |times with one|file type|model size|engine|FFN half|separate nodes|one SDOT|rror" $Q/server.log | cut -c1-200 | sort -u | head -n 24
    awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{k = n > 1 ? n - 1 : n; if (k) {c=split(b[k],L,"\n"); for(j=1;j<=c && j<=30;j++) if(L[j]!="") print substr(L[j],1,200)}}' $Q/server.log; done; rm -rf $Q ;;
prX)
  # The one-node expert step with NVFP4 experts (a factor per expert) and a BF16 shared expert, Qwen3.8-Flash-Next's shapes: against the graph's matmuls, then its time with weights from memory; the 4-bit
  # Qwen4 shapes as before                                                                                                                                                     ~15 min
  export OMP_NUM_THREADS=48 OMP_PROC_BIND=close OMP_PLACES=cores GGML_SDOT_Q4=1 GGML_SDOT_NUMA_MOVE=1 FFNHALF_ROTATE=1
  for e in "FFNHALF_NV=1 FFNHALF_BENCH=1000" "FFNHALF_NV=2" "FFNHALF_NV=3 FFNHALF_BENCH=1000" "FFNHALF_BENCH=1000"; do echo "== $e"; env $e timeout -s KILL 900 $B/test-ffnhalf 2>&1 | cut -c1-200 | tail -n 45; done ;;
prW)
  # Attention with 12 query heads on a key head (Qwen3.8-Flash-Next) in the fast kernel against the double-precision reference, dense, sparse and by user, then its time against the stock kernel     ~15 min
  export OMP_NUM_THREADS=48 OMP_PROC_BIND=close OMP_PLACES=cores GGML_SDOT_Q4=1
  for r in "" 1; do for sp in 0 1 2; do for x in 256,24,2,1,70 256,24,2,1,2000 256,24,2,2,300 256,24,2,5,1100 256,24,2,8,20000 256,24,2,16,300 256,24,2,37,700 256,24,2,512,512 256,24,2,511,4000 256,24,2,100,17000; do
    env ${r:+FA_ROWS=1} FA_SPARSE=$sp FA_BENCH_SHAPE=$x,48 FA_BENCH_REPS=2 timeout -s KILL 200 $B/test-fa 2>&1 | grep -E "rel_rms|FAIL|ASSERT" | sed "s/^/   rows=${r:-0} mask=$sp /" | cut -c1-190; done; done; done
  for o in 0 1; do for x in 256,24,2,1,8192 256,24,2,512,4096 256,24,2,512,32768; do echo "   == GGML_SDOT_FA_ODDG=$o $x"; env FA_ROWS=1 FA_SPARSE=2 FA_NO_CHECK=1 GGML_SDOT_FA_ODDG=$o FA_BENCH_SHAPE=$x,48 FA_BENCH_REPS=5 timeout -s KILL 200 $B/test-fa 2>&1 | tail -n 2 | cut -c1-190; done; done ;;
prF)
  # Qwen3.8-Flash-Next (NVFP4) on 4 nodes through the launcher: without drafts, then with its MTP head for the only user; two answers to read                                          ~35 min
  for v in "no drafts|1|PIPE_X=1" "MTP, only user||PIPE_SPEC_W=1 PROD_CTX=249088 PROD_CUTS=13,26,40"; do IFS='|' read l nd e <<< "$v"; Q=$HOME/gpl-rdv/prod-$SLURM_JOB_ID-f; rm -rf $Q; echo "== $l"
    for x in $e; do case $x in PROD_*) export "$x"; e=${e/$x/} ;; esac; done   # (the MTP head did not fit on the last node beside 12 layers, p118)
    SRC=$SRC PROD_TEST=1 PROD_ASK=1 PROD_XENV="$e PIPE_DSPARK_STAT=1" PROD_NODRAFT=$nd PROD_DEPTH=32768,120000 PROD_DIR=$Q timeout -s KILL 2400 bash a64fx/serve/node.sh flashnext-4 2>&1 | grep -v "first line of\|Bearer" | cut -c1-900
    grep -hE "DRAFTER|rror|unsupported|unknown" $Q/server.log | tail -n 6 | cut -c1-260; done; rm -rf $Q ;;
prG|prH)
  # Qwen3.8-Flash-Next on 8 nodes, for a comparison under fixed conditions: one user behind 2k .. 255k tokens and 1 .. 32 at once, code and prose; no drafts, the MTP head, DFlash-2 (if there). prG: the 4-bit
  # file, prH: the 8-bit one                                                                                                                                         ~60 min each
  FN=$HOME/models/qwen38-fn; DM=$FN/mtp-Qwen3.8-Flash-Next-Q8_0.gguf; FM=$FN/Qwen3.8-Flash-Next-NVFP4-00001-of-00002.gguf; [ $PART = prH ] && { FM=$(ls $FN/Q8_0/*-00001-of-*.gguf 2>/dev/null | head -n 1); ls $FN/mtp-*Q8_0.gguf > /dev/null 2>&1 && DM=$(ls $FN/mtp-*Q8_0.gguf | head -n 1); }
  DD=$(ls $FN/*DFlash2*.gguf 2>/dev/null | head -n 1); [ -s "$FM" ] || { echo "model missing"; exit 0; }
  for v in "no drafts|1||PIPE_X=1" "MTP, only user||$DM|PIPE_SPEC_W=1" "DFlash-2, 3 of 7, only user||$DD|PIPE_SPEC_W=3 PIPE_SPEC_B=7 PIPE_DSPARK_KEEP=2|7,13,20,27,34,41,46|249088"; do IFS='|' read l nd dr e cu cx <<< "$v"; [ -n "$nd" ] || [ -s "$dr" ] || { echo "== $l: no drafter"; continue; }
    export PROD_CUTS=$cu   # p121: beside 5 layers DFlash-2 did not fit into the last node's memory: 2 layers there
    [ -z "$cu" ] || ls -laL "$dr" | awk '{print "   drafter", $5, "bytes"}'
    Q=$HOME/gpl-rdv/prod-$SLURM_JOB_ID-g; rm -rf $Q; echo "== $l"; SRC=$SRC PROD_TEST=1 PROD_MODEL=$FM PROD_DRAFTER=$dr PROD_XENV="$e PIPE_DSPARK_STAT=1" PROD_NODRAFT=$nd PROD_MODES=code,prose PROD_DEPTHS=2048,8192,16384,32768,65536,131072,248000 PROD_CTX=${cx:-996352} PROD_USERS=$([ -n "$cx" ] && echo 8 || echo 32) PROD_WT=2400 \
      PROD_DIR=$Q timeout -s KILL 3600 bash a64fx/serve/node.sh flashnext-8 2>&1 | grep -v "first line of\|Bearer" | cut -c1-240; grep -hE "DRAFTER" $Q/server.log | tail -n 1 | cut -c1-260; done; rm -rf $Q ;;
qaR)
  # Accuracy of the production files with today's kernels, before the comparison files are deleted (12-31). qaR: Q8_0 (weights read from its file again for every pass) writes its logits for 2 x 4096 tokens to
  # ~/models/kld; the 8 x 512 of 12-20 are kept. Then qaG / qaN / qaK: Q4_G64 (production), IQ4_NL, Q4_K_M against both                                                        ~70 min, then ~25 each
  KD=$HOME/models/kld; F=$HOME/models/Qwen4-35B-A3B-Q8_0.gguf; [ -s $F ] && [ -s $KD/ppl.txt ] || { echo "missing file"; exit 0; }; ls -la $KD | awk '{print "   " $5, $9}'; o=/tmp/qar-$$; t0=$SECONDS
  GGML_SDOT_Q8=0 GGML_SDOT_Q6=0 GGML_SDOT_BF16=0 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 7800 $B/bin/llama-perplexity -m $F $PIN -nr -lzm on -lm mmap -f $KD/ppl.txt -c 4096 -b 2048 -ub 2048 --chunks 2 --kl-divergence-base $KD/ref4k.tmp > $o 2>&1 && mv $KD/ref4k.tmp $KD/ref-2x4096.kld
  grep -E "Final estimate" $o | cut -c1-160; [ -s $KD/ref-2x4096.kld ] || { echo "== failed"; tail -n 6 $o | cut -c1-200; rm -f $KD/ref4k.tmp; }; echo "   $((SECONDS - t0)) s, $(ls -la $KD/ref-2x4096.kld | awk '{print $5}') bytes"; rm -f $o ;;
qaG|qaN|qaK)
  KD=$HOME/models/kld; X="-nr"; case $PART in qaG) F=Q4_G64; X= ;; qaN) F=IQ4_NL ;; *) F=Q4_K_M ;; esac; export GGML_SDOT_Q6=0; o=/tmp/qa-$$
  for c in "8x512 512 8" "2x4096 4096 2"; do read r n k <<< "$c"; [ -s $KD/ref-$r.kld ] || { echo "== no reference $r"; continue; }
    GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 3000 $B/bin/llama-perplexity -m $HOME/models/Qwen4-35B-A3B-$F.gguf $PIN $X -lm none -f $KD/ppl.txt -c $n -b 1024 -ub 512 --chunks $k --kl-divergence-base $KD/ref-$r.kld --kl-divergence > $o 2>&1
    echo "== $F against Q8_0, $r tokens"; grep -E "PPL\(Q\) |PPL\(base\) |KLD|KL divergence|Same top" $o | tail -n 14 | cut -c1-120; grep -q "Mean *KLD" $o || tail -n 4 $o | cut -c1-200; done; rm -f $o ;;
qmA|qmB|qmC)
  # Which tensors cost the 4-bit files their accuracy (a026: Q4_G64 and Q4_K_M both have the most likely token of Q8_0 at only 80 % of the places)? Q4_G64 with one group of tensors from Q8_0 at a time,
  # KL divergence to Q8_0 over 8 x 512 tokens                                                                                                                         ~30 min each
  KD=$HOME/models/kld; W=/tmp/$USER/qm-$$; mkdir -p $W; export GGML_SDOT_Q6=0; unset LLAMA_STAGE_DIR
  clang++ -O2 -mcpu=a64fx -std=c++17 -fopenmp -Iggml/include a64fx/tools/gguf-mix.cpp $(for k in 1 2; do echo $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a; done) -ldl -lm $([ -e /usr/lib64/libibverbs.so ] && echo -libverbs) -o $W/mix || exit 1
  case $PART in
    qmA) L=("n-gram table|^per_layer_token_embd" "token_embd and output|^(token_embd|output)[.]weight" "all but the experts|^(?!.*_exps)") ;;
    qmB) L=("attention and DeltaNet|[.](attn_|ssm_|indexer)" "hyper-connections|hc_" "shared experts, gates, n-gram layer|_shexp|ple_|gate_inp") ;;
    qmC) L=("experts of layers 0 - 9|^blk[.][0-9][.].*_exps" "experts of layers 30 - 39|^blk[.]3[0-9][.].*_exps") ;; esac
  for x in "${L[@]}"; do l=${x%%|*}; r=${x#*|}; echo "== $l from Q8_0"; $W/mix $HOME/models/Qwen4-35B-A3B-Q4_G64.gguf $W/m.gguf -from $HOME/models/Qwen4-35B-A3B-Q8_0.gguf "$r" | tail -n 1
    GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 1500 $B/bin/llama-perplexity -m $W/m.gguf $PIN -lm none -f $KD/ppl.txt -c 512 -b 1024 -ub 512 --chunks 8 --kl-divergence-base $KD/ref-8x512.kld --kl-divergence > $W/o 2>&1
    grep -E "Mean PPL\(Q\) *:|Mean PPL\(base\) *:|Mean +KLD|Median +KLD|Same top p *:" $W/o | cut -c1-90; grep -qE "Mean +KLD" $W/o || tail -n 5 $W/o | cut -c1-200; rm -f $W/m.gguf; done; rm -rf $W ;;
qnA|qnB|qnC)
  # Cheap ways to a better Qwen4 file: more and more of Q4_G64 replaced by Q8_0, from what costs no memory (the n-gram table stays on the SSD) to what costs most. Size, KL divergence to Q8_0 over
  # 8 x 512 and 2 x 4096 tokens, and speed: reading 2048 tokens, writing alone and behind 32k. qnC: the candidates after a027: the
  # hyper-connections did half of it, the n-gram table nothing                                                                                                          ~30 - 45 min each
  KD=$HOME/models/kld; W=/tmp/$USER/qn-$$; mkdir -p $W; export GGML_SDOT_Q6=0; unset LLAMA_STAGE_DIR; N='^per_layer_token_embd'; S='^(token_embd|output)|hc_|_shexp|ple_|gate_inp|indexer|ssm_(alpha|beta|conv1d)'
  clang++ -O2 -mcpu=a64fx -std=c++17 -fopenmp -Iggml/include a64fx/tools/gguf-mix.cpp $(for k in 1 2; do echo $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a; done) -ldl -lm $([ -e /usr/lib64/libibverbs.so ] && echo -libverbs) -o $W/mix || exit 1
  case $PART in qnA) L=("as in production|^nothing\$" "n-gram table|$N" "n-gram table, all small tensors|$N|$S") ;; qnC) L=("hyper-connections, shared experts, gates, attention, embeddings|^(?!per_layer_token_embd|.*_exps)" "hyper-connections only|hc_") ;; qnB) L=("all but the experts|^(?!.*_exps)" "all but the gate and up experts|^(?!.*(gate|up)_exps)") ;; esac
  for x in "${L[@]}"; do l=${x%%|*}; r=${x#*|}; echo "== $l from Q8_0"; $W/mix $HOME/models/Qwen4-35B-A3B-Q4_G64.gguf $W/m.gguf -from $HOME/models/Qwen4-35B-A3B-Q8_0.gguf "$r" | tail -n 1
    for c in "8x512 512 8" "2x4096 4096 2"; do read t n k <<< "$c"; [ -s $KD/ref-$t.kld ] || continue; echo "   -- $t tokens"
      GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 1500 $B/bin/llama-perplexity -m $W/m.gguf $PIN -lm none -f $KD/ppl.txt -c $n -b 1024 -ub 512 --chunks $k --kl-divergence-base $KD/ref-$t.kld --kl-divergence > $W/o 2>&1
      grep -E "Mean PPL\(Q\)/PPL|Mean +KLD|99.0% +KLD|Median +KLD|Same top p *:" $W/o | cut -c1-90; grep -qE "Mean +KLD" $W/o || tail -n 5 $W/o | cut -c1-200; done
    for a in "-p 2048 -n 128" "-p 0 -n 64 -d 32768"; do GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $B/bin/llama-bench -m $W/m.gguf -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto --repack 1 -lm none -b 2048 -ub 1024 $a -r 2 -o jsonl 2>/dev/null | python3 -c "
import sys, json
for l in sys.stdin:
    j = json.loads(l); print('   SPEED %s %5d tokens behind %6d: %.1f tok/s' % ('reads ' if j['n_prompt'] else 'writes', j['n_prompt'] or j['n_gen'], j.get('n_depth', 0), j['avg_ts']))"; done
    awk '/MemAvailable/{printf "   GB free now %.1f\n", $2/1048576}' /proc/meminfo; rm -f $W/m.gguf; done; rm -rf $W ;;
qnD|qnE)
  # The fused hyper-connection and delta-net nodes with 8-bit weights (s051: without them reading 697 -> 550 and writing 76 -> 61 tok/s): the unit tests at the model's size, then three files:
  # as in production, hyper-connections in 8 bits, and also attention and embeddings (the shared experts stay 4-bit: no gain in a027). The last one is kept if it names the reference's token at
  # 88 % of the places or more (8 x 512) and writes at 90 % of the present speed or more: ~/models/Qwen4-35B-A3B-Q4_G64-HQ8.gguf (~33 GB)                                                ~45 min
  export OMP_NUM_THREADS=48 OMP_PROC_BIND=close OMP_PLACES=cores
  # qnE: which of these parts are needed (one node has 1 GB to spare, the kept file takes 1.2 GB more), and today's file once more at the end: qnD wrote faster with the larger file (87 against 76)
  [ $PART = qnD ] && for w in 0 8; do echo "== nodes, weights $([ $w = 8 ] && echo q8_0 || echo q4_g64)"
    for x in "HCMIX_BENCH=2000 HCMIX_WT=$w test-hcmix" "HCMIX_T=2,4,512,1024 HCMIX_BENCH=20 HCMIX_WT=$w test-hcmix" "MIXER_BENCH=1000 MIXER_WT=$w test-mixer" "MIXER_RP=1 MIXER_WT=$w test-mixer" "FFNHALF_BENCH=1000 FFNHALF_HC_WT=$w test-ffnhalf"; do
      env GGML_SDOT_Q4=1 ${x% *} timeout -s KILL 400 $B/${x##* } 2>&1 | grep -E "BENCH|FAIL|ALL OK|ASSERT" | cut -c1-200; done; done
  unset OMP_NUM_THREADS OMP_PROC_BIND OMP_PLACES; KD=$HOME/models/kld; W=/tmp/$USER/qn-$$; mkdir -p $W; export GGML_SDOT_Q6=0; unset LLAMA_STAGE_DIR
  clang++ -O2 -mcpu=a64fx -std=c++17 -fopenmp -Iggml/include a64fx/tools/gguf-mix.cpp $(for k in 1 2; do echo $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a; done) -ldl -lm $([ -e /usr/lib64/libibverbs.so ] && echo -libverbs) -o $W/mix || exit 1
  L=("as in production|^nothing\$" "hyper-connections|hc_" "hyper-connections, attention, embeddings|^(?!per_layer_token_embd|.*_exps|.*shexp)")
  [ $PART = qnE ] && L=("hyper-connections, attention, output|^(?!per_layer_token_embd|token_embd|.*_exps|.*shexp)" "hyper-connections, attention|^(?!per_layer_token_embd|token_embd|output|.*_exps|.*shexp)" "hyper-connections, output|hc_|^output" "as in production|^nothing\$")
  for x in "${L[@]}"; do l=${x%%|*}; r=${x#*|}; echo "== $l from Q8_0"; $W/mix $HOME/models/Qwen4-35B-A3B-Q4_G64.gguf $W/m.gguf -from $HOME/models/Qwen4-35B-A3B-Q8_0.gguf "$r" | tail -n 1
    for c in "8x512 512 8" "2x4096 4096 2"; do read t n k <<< "$c"; echo "   -- $t tokens"
      GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 1500 $B/bin/llama-perplexity -m $W/m.gguf $PIN -lm none -f $KD/ppl.txt -c $n -b 1024 -ub 512 --chunks $k --kl-divergence-base $KD/ref-$t.kld --kl-divergence > $W/o 2>&1; [ $n = 512 ] && cp $W/o $W/o512
      grep -E "Mean PPL\(Q\)/PPL|Mean +KLD|Same top p *:" $W/o | cut -c1-90; grep -qE "Mean +KLD" $W/o || tail -n 5 $W/o | cut -c1-200; done
    for a in "-p 2048 -n 128" "-p 0 -n 64 -d 32768"; do GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $B/bin/llama-bench -m $W/m.gguf -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto --repack 1 -lm none -b 2048 -ub 1024 $a -r 3 -o jsonl 2>/dev/null | python3 -c "
import sys, json
for l in sys.stdin:
    j = json.loads(l); print('   SPEED %s %5d tokens behind %6d: %.1f tok/s' % ('reads ' if j['n_prompt'] else 'writes', j['n_prompt'] or j['n_gen'], j.get('n_depth', 0), j['avg_ts']))"; done | tee $W/sp
    v=$(awk '/writes/ && /behind      0/{print $(NF-1)}' $W/sp); [ "$l" = "as in production" ] && v0=$v; top=$(sed -n 's/^Same top p *: *\([0-9.]*\).*/\1/p' $W/o512 | head -n 1)
    awk '/MemAvailable/{printf "   GB free now %.1f\n", $2/1048576}' /proc/meminfo
    case $l in *embeddings) O=$HOME/models/Qwen4-35B-A3B-Q4_G64-HQ8.gguf; if awk -v t="${top:-0}" -v v="${v:-0}" -v b="${v0:-999}" 'BEGIN{exit !(t >= 88 && v >= 0.9 * b)}' && [ ! -e $O ]; then cp $W/m.gguf $O.part && cmp $W/m.gguf $O.part && mv $O.part $O && echo "== kept: $(ls -la $O | awk '{print $5}') bytes"; else echo "== not kept (same token ${top:-?} %, writes ${v:-?} of ${v0:-?} tok/s)"; fi ;; esac
    rm -f $W/m.gguf; done; rm -rf $W; lfs quota -h -u "$USER" "$HOME" 2>/dev/null | tail -n 1 | awk '{print "   quota: " $2 " of " $4}' ;;
rmA)
  # Deletes three model files that nothing uses any more (approved by the user on 2026-12-31, after their last test, a026). These names only; Q8_0 stays                               ~1 min
  for f in Qwen4-35B-A3B-Q4_K_M.gguf Qwen4-35B-A3B-IQ4_NL.gguf inkling2-mini/Inkling-2-Mini-IQ4_NL.gguf; do p=$HOME/models/$f; [ -f "$p" ] && [ ! -L "$p" ] || { echo "$f: not there"; continue; }; z=$(stat -c %s "$p"); rm -- "$p" && echo "$f: deleted, $z bytes"; done
  ls -la $HOME/models/*.gguf $HOME/models/inkling2-mini/*.gguf | awk '{print "   " $5, $9}' | sed "s#$HOME/##"; lfs quota -h -u "$USER" "$HOME" 2>/dev/null | tail -n 1 | awk '{print "   quota: " $2 " of " $4}' ;;
rmB)
  # Deletes the two files of f015, which cannot be used (no scale tensors; approved by the user on 2026-12-31). These names only                                                     ~1 min
  for f in qwen3.8-flash-next-nvfp4.gguf mtp-nvfp4.gguf; do p=$HOME/models/qwen38-fn/$f; [ -f "$p" ] && [ ! -L "$p" ] || { echo "$f: not there"; continue; }; z=$(stat -c %s "$p"); rm -- "$p" && echo "$f: deleted, $z bytes"; done
  ls -la $HOME/models/qwen38-fn | awk '{print "   " $5, $9}'; lfs quota -h -u "$USER" "$HOME" 2>/dev/null | tail -n 1 | awk '{print "   quota: " $2 " of " $4}' ;;
prD)
  # DeepSeek V4.1 Flash as a service on 14 nodes: a full window for up to 8 users, drafts for the only user against drafts for everybody (a pass walks through 14 nodes: with few users most of them wait)      ~50 min
  for v in "249088 1" "249088 8"; do set -- $v; Q=$HOME/gpl-rdv/prod-$SLURM_JOB_ID-ds$2; echo "== deepseek-14, window $1, drafts for up to $2 users"; k=0
    for c in $1 131072; do [ $k = 1 ] && break; rm -rf $Q; SRC=$SRC PROD_TEST=1 PROD_CTX=$c PROD_XENV="PIPE_SPEC_USERS=$2" PROD_DEPTH=$([ $2 = 1 ] && echo 120000 || echo 32768) PROD_DIR=$Q timeout -s KILL 3000 bash a64fx/serve/node.sh deepseek-14 2>&1 | grep -v "first line of\|Bearer" | cut -c1-240 | tee $HOME/prd-$$; grep -q "ready after" $HOME/prd-$$ && k=1; done; rm -rf $Q $HOME/prd-$$; done ;;
pgN)
  # A pipeline of four nodes that answers for Mistral 5 Nano read on two L40S (gpN of gpu-verify.sh): every node gets the state of its own layers. Without drafts, then with the MTP head          ~40 min
  N=4; R=$HOME/gpl-rdv/${RDV:-x}; L=/tmp/$USER/pd-$$; D=$HOME/pd-$$; mkdir -p $D; echo "   waiting for the GPU's side"; for i in $(seq 2400); do [ -e $R/gpu ] && break; sleep 1; done; [ -e $R/gpu ] && [ ! -e $R/stop ] || { echo "== the GPU's side did not come"; rm -rf $D; exit 0; }
  PD_KEY=$(cat $R/key); G=$(cat $R/gpu.ips); S=$HOME/models/nemochonk; HL=($(scontrol show hostnames "$SLURM_JOB_NODELIST")); H=$(IFS=,; echo "${HL[*]}"); srun --overlap -N $N --ntasks-per-node=1 mkdir -p $L
  srun --overlap -N $N --ntasks-per-node=1 $B/state-send recv 18095 $L $G > $D/recv.log 2>&1 & PR=$!; for h in ${HL[@]}; do srun --overlap -N 1 -w $h --ntasks-per-node=1 bash -c 'hostname -I | cut -d" " -f1'; done | paste -sd+ > $R/d.hosts
  for a in none mtp; do X=PIPE_X=1; [ $a = mtp ] && X=PIPE_DSPARK=$S/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
    srun --overlap -K -N $N --ntasks-per-node=1 -c 48 -l env GGML_SDOT_NUMA_MOVE=1 GGML_MLOCK_BUFFERS=64 LLAMA_API_KEY=$PD_KEY PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_CUTS=11,22,33 PIPE_TRACE=2 $X $B/bin/llama-server -m $S/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 \
      -fa on -lm mlock -c 131072 -b 1024 -ub 1024 -np 2 --kv-unified --cache-ram 0 --ctx-checkpoints 1 --jinja --slot-save-path $L/ --host 0.0.0.0 --port 18091 > $D/d.log 2>&1 & PB=$!; ok=0
    for i in $(seq 700); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:18091/health)" = 200 ] && { ok=1; break; }; kill -0 $PB 2>/dev/null || break; sleep 1; done; [ $ok = 1 ] || { echo "== no server ($a)"; tail -n 8 $D/d.log | cut -c1-200; touch $R/gone; break; }
    echo "   $a: ready after $SECONDS s"; touch $R/d-$a; for i in $(seq 4000); do [ -e $R/next-$a ] || [ -e $R/stop ] && break; sleep 1; done; grep -hiE "error|failed|cannot read" $D/d.log | tail -n 4 | cut -c1-200; stop_srun $PB; done
  kill -TERM $PR 2>/dev/null; sleep 1; kill -KILL $PR 2>/dev/null; srun --overlap -N $N --ntasks-per-node=1 rm -rf $L; rm -rf $D; for i in $(seq 60); do [ -e $R/stop ] && break; sleep 1; done; rm -rf $R ;;
dpB)
  # The same for dense attention without a bias (Muse: 13 full layers, 32 heads on 2 key heads): units by page (GGML_FA_PG) against a slice of the keys per thread, 1 / 4 / 12 tokens; exactness first       ~10 min
  O=/tmp/dpb-$$; mkdir -p $O; clang++ -O2 -mcpu=a64fx -std=c++17 -Iggml/include a64fx/tools/test-fa.cpp $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a -fopenmp -ldl -lm $( [ -e /usr/lib64/libibverbs.so ] && echo -libverbs ) -o $O/fa || exit 1
  export OMP_NUM_THREADS=48 OMP_PROC_BIND=close OMP_PLACES=cores; FA_PAGES=1 timeout -s KILL 300 $O/fa | grep -v " OK" | tail -n 4
  export GGML_FA_PG_N=15; for n in 8448 33024 131072 245760; do for N in 1 2 4 12; do for v in "GGML_FA_PG=0" "GGML_FA_PG=16384" "GGML_FA_PG=0 GGML_FA_F16=1 GGML_FA_DEC3=1" "GGML_FA_PG=16384 GGML_FA_F16=1" "GGML_FA_PG=16384 GGML_FA_F16=1 GGML_FA_DEC3_PF=32" "GGML_FA_PG=16384 GGML_FA_F16=1 GGML_FA_DEC3_PF=128"; do
    echo "   $v: $(env $v FA_ROWS=1 FA_NO_CHECK=1 FA_BENCH_REPS=20 FA_BENCH_SHAPE=128,32,2,$N,$n,48 timeout -s KILL 200 $O/fa | grep BENCH)"; done; done; done; rm -rf $O ;;
dpD)
  # Qwen4 with its IQ4_NL weights on the A64FX: the server ended with no candidates left (NaN?) in a001 pgP. Perplexity with the kernels switched off one by one                                 ~25 min
  cat README.md docs/*.md 2>/dev/null | head -c 200000 > /tmp/nq-$$.txt; Q=$HOME/models/Qwen4-35B-A3B-IQ4_NL.gguf; export GGML_SDOT_NUMA_MOVE=1
  for v in X=1 GGML_SDOT_NL=0 GGML_SDOT_NL_TG=0 GGML_SDOT_Q4=0 LLAMA_ARG_NO_REPACK=1; do echo "== $v: $(env $v timeout -s KILL 500 $B/bin/llama-perplexity -m $Q $PIN -lm none -f /tmp/nq-$$.txt -c 512 --chunks 2 2>&1 | grep -aE "Final estimate|\[1\]|nan|rror" | head -n 3 | cut -c1-160 | paste -sd' ' -)"; done; rm -f /tmp/nq-$$.txt ;;
dpE)
  # Inkling 2 read 2 tokens at a time: perplexity 39.8 (dpC) against 4.94 in one batch. Which short-pass path is wrong? By pass size, then with paths off one by one; Qwen4 IQ4_NL (its server found no token: NaN?) too     ~40 min
  D=/tmp/ep-$$; mkdir -p $D; cat docs/*.md docs/*/*.md README.md 2>/dev/null | head -c 60000 > $D/t.txt; export GGML_SDOT_NUMA_MOVE=1; I=$HOME/models/inkling2-mini/Inkling-2-Mini-NVFP4.gguf; QN=$HOME/models/Qwen4-35B-A3B-IQ4_NL.gguf
  pl() { local m=$1 u=$2 c=$3 t=$SECONDS; shift 3; echo "   $(basename $m .gguf) ctx $c, $u tokens a pass, $*: $(env "$@" timeout -s KILL 420 $B/bin/llama-perplexity -m $m $PIN -lm none -f $D/t.txt -c $c -b 512 -ub $u --chunks 2 2>&1 | grep -aE "Final|nan|\[1\]" | cut -c1-120 | paste -sd' ' -) ($((SECONDS - t)) s)"; }
  for u in 512 64 16 12 8 4 3 2 1; do pl $I $u 512 X=1; done
  for v in GGML_FA_BIAS_PG=0 GGML_SDOT_FA_BIAS=0 GGML_SDOT_FA_SMALL=0 GGML_SDOT_NV=0 GGML_SDOT_NV_PANEL=0 GGML_SDOT_Q8_MOE=0 GGML_F32GEMM=0 GGML_F32GEMM_SK=0 LLAMA_INK_ONE=0 LLAMA_INK_PACK=0 GGML_SSM_CONV_SVE=0 GGML_SDOT_Q4=0; do pl $I 2 512 $v; done
  pl $I 2 2048 GGML_FA_BIAS_PG=0; pl $I 2 2048 GGML_FA_BIAS_PG=64; pl $I 1 2048 X=1
  for u in 512 8 2 1; do pl $QN $u 512 X=1; done; pl $QN 1 512 GGML_SDOT_NL=0; rm -rf $D ;;
dpH)
  # Where the time of Inkling's decode attention goes: keys in L2 (1 thread), one memory group (12), all; blocks asked for ahead                                                            ~8 min
  O=/tmp/dph-$$; mkdir -p $O; clang++ -O2 -mcpu=a64fx -std=c++17 -Iggml/include a64fx/tools/test-rba.cpp $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a -fopenmp -ldl -lm $( [ -e /usr/lib64/libibverbs.so ] && echo -libverbs ) -o $O/rba || exit 1
  export OMP_PROC_BIND=close OMP_PLACES=cores GGML_FA_PROF=1 GGML_FA_BIAS_PG=64
  t() { local n=$1 th=$2; shift 2; echo "   $n keys, $th threads, $*: $(env "$@" OMP_NUM_THREADS=$th RBA_SHAPE=$n,$th timeout -s KILL 200 $O/rba 2>&1 | grep -E " ms|FA_PROF" | sed 's/.*window [0-9]*: //' | paste -sd' ' -)"; }
  for v in "GGML_FA_BIAS_32=0" "GGML_FA_BIAS_PF=1" "GGML_FA_BIAS_PF=2" "GGML_FA_BIAS_PF=3" "GGML_FA_BIAS_PF=1 GGML_FA_BIAS_L1=1"; do t 128 1 $v; t 512 1 $v; t 16384 1 $v; t 65536 12 $v; t 245760 48 $v; done; rm -rf $O ;;
dpG)
  # Where the time of the fp16 lane kernel goes (GGML_FA_PROF): keys in L2 (one thread, 256 keys again and again), in memory (one thread, one CMG, all), prefetch distances; memory speed of the same access         ~10 min
  O=/tmp/dpg-$$; mkdir -p $O; clang++ -O2 -mcpu=a64fx -std=c++17 -Iggml/include a64fx/tools/test-fa.cpp $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a -fopenmp -ldl -lm $( [ -e /usr/lib64/libibverbs.so ] && echo -libverbs ) -o $O/fa || exit 1
  export OMP_PROC_BIND=close OMP_PLACES=cores GGML_FA_F16=1 GGML_FA_DEC3=1 GGML_FA_PROF=1 FA_ROWS=1 FA_NO_CHECK=1
  t() { local n=$1 th=$2 r=$3; shift 3; echo "   $n keys, $th threads, $*: $(env "$@" OMP_NUM_THREADS=$th FA_BENCH_REPS=$r FA_BENCH_SHAPE=128,32,2,1,$n,$th timeout -s KILL 200 $O/fa 2>&1 | grep -E "BENCH|FA_PROF" | sed 's/.*nth=[0-9]*: //' | paste -sd' ' -)"; }
for v in "GGML_FA_DEC3_EXPA=0" "GGML_FA_DEC3_EXPA=1" "GGML_FA_DEC3_L1=1" "GGML_FA_DEC3_L1=2" "GGML_FA_DEC3_W=64" "GGML_FA_DEC3_W=64 GGML_FA_DEC3_L1=2"; do t 32 1 20000 $v; t 1024 1 2000 $v; t 32768 12 100 $v; t 245760 48 50 $v GGML_FA_PG=16384; done
  export GGML_FA_PROF=0; for v in "GGML_FA_F16=0" "GGML_FA_DEC3_EXPA=1" "GGML_FA_DEC3_W=64 GGML_FA_DEC3_L1=2"; do t 8448 48 400 $v; t 245760 48 50 $v GGML_FA_PG=16384; done
  objdump -d --no-show-raw-insn -C $O/fa | awk '/^[0-9a-f]+ <.*fa_dec3h<1>.*>:$/{p=1} p{print} p&&/ret$/{exit}' > $O/d; echo "   instructions: $(wc -l < $O/d), fmla $(grep -c "fmla" $O/d), ld1rw $(grep -c ld1rw $O/d)"; n=$(grep -n "fmla.*\.h" $O/d | sed -n 20p | cut -d: -f1); sed -n "$((n - 24)),$((n + 30))p" $O/d | cut -f3- | cut -c1-70; rm -rf $O ;;
dpF)
  # After the fix of the missing barrier: perplexity must not depend on the tokens of a pass, for every production model (2 x 512 tokens)                                                       ~30 min
  D=/tmp/ep-$$; mkdir -p $D; cat docs/*.md docs/*/*.md README.md 2>/dev/null | head -c 60000 > $D/t.txt; export GGML_SDOT_NUMA_MOVE=1; I=$HOME/models/inkling2-mini/Inkling-2-Mini-NVFP4.gguf; G=$HOME/models/muse-glimmer15/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf
  pl() { local m=$1 u=$2 t=$SECONDS; shift 2; echo "   $(basename $m .gguf), $u tokens a pass, $*: $(env "$@" timeout -s KILL 420 $B/bin/llama-perplexity -m $m $PIN -lm none -f $D/t.txt -c 512 -b 512 -ub $u --chunks 2 2>&1 | grep -aoE "PPL = .*|nan" | head -n 1) ($((SECONDS - t)) s)"; }
  for u in 512 8 4 3 2 1; do pl $I $u X=1; done; pl $I 2 GGML_FA_F16=1 GGML_FA_BIAS_PG=64; for u in 512 8 3 2 1; do pl $M $u X=1; done; for u in 512 3 2 1; do pl $G $u X=1; done; for u in 512 2 1; do pl $HOME/models/Qwen4-35B-A3B-IQ4_NL.gguf $u X=1; done; rm -rf $D ;;
dpC)
  # fp16 attention arithmetic of short passes (GGML_FA_F16) in the models: perplexity read 4 (Muse) or 2 (Inkling) tokens at a time, off and on                                                    ~40 min
  cat README.md docs/*.md 2>/dev/null | head -c 200000 > /tmp/fq-$$.txt; export GGML_SDOT_NUMA_MOVE=1
  for v in 0 1; do echo "== Muse GGML_FA_F16=$v: $(GGML_FA_F16=$v GGML_FA_DEC3=1 timeout -s KILL 1500 $B/bin/llama-perplexity -m $HOME/models/muse-glimmer15/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf $PIN -lm none -f /tmp/fq-$$.txt -c 4096 -b 512 -ub 4 --chunks 3 2>&1 | grep -E "Final estimate|\[1\]" | paste -sd' ' -)"
    echo "== Inkling GGML_FA_F16=$v: $(GGML_FA_F16=$v GGML_FA_BIAS_PG=64 timeout -s KILL 1500 $B/bin/llama-perplexity -m $HOME/models/inkling2-mini/Inkling-2-Mini-NVFP4.gguf $PIN -lm none -f /tmp/fq-$$.txt -c 2048 -b 512 -ub 2 --chunks 4 2>&1 | grep -E "Final estimate|\[1\]" | paste -sd' ' -)"; done; rm -f /tmp/fq-$$.txt ;;
dpA)
  # Decode attention with a position bias behind long caches (Inkling 2: 8 of its layers, 8.9 ms each at 240k keys, 110 GB/s): units by page of the cache against one key head per thread, with memory asked for
  # 1 - 6 blocks ahead; the pages' nodes                                                                                                                                           ~10 min
  O=/tmp/dpa-$$; mkdir -p $O; clang++ -O2 -mcpu=a64fx -std=c++17 -Iggml/include a64fx/tools/test-rba.cpp $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a -fopenmp -ldl -lm $( [ -e /usr/lib64/libibverbs.so ] && echo -libverbs ) -o $O/rba || exit 1
  export OMP_NUM_THREADS=48 OMP_PROC_BIND=close OMP_PLACES=cores RBA_DEEP=1; grep -i "hugepage\|thp" /proc/meminfo | head -n 4; cat /sys/kernel/mm/transparent_hugepage/enabled; getconf PAGESIZE; ls -d /sys/devices/system/node/node*
  for r in 1 2; do for v in GGML_FA_BIAS_PG=0 GGML_FA_BIAS_PF=2; do echo "== $v"; env $v timeout -s KILL 300 $O/rba; done; done; for v in "GGML_FA_BIAS_L1=0" "GGML_FA_BIAS_L1=1" "GGML_FA_BIAS_L1=0 GGML_FA_F16=1" "GGML_FA_BIAS_L1=1 GGML_FA_F16=1" "GGML_FA_BIAS_L1=1 GGML_FA_F16=1 GGML_FA_BIAS_PF=1" "GGML_FA_BIAS_L1=1 GGML_FA_F16=1 GGML_FA_BIAS_PF=3"; do echo "== $v"; env $v timeout -s KILL 300 $O/rba; done
  RBA_PAGES=1 timeout -s KILL 300 $O/rba | grep -i node; rm -rf $O ;;
pdM)
  # The answering node with a window of 256k has 0.2 - 0.6 GB left (p076): where does the memory go, and which batch sizes, slots and server settings leave room? One node, buffers locked, ~1.5 min each   ~15 min
  D=$HOME/pdm-$$; mkdir -p $D; U=http://127.0.0.1:18090; echo "   before: $(awk '/MemTotal|MemFree|MemAvailable|^Slab|^Shmem:|Mlocked/{printf "%s %.2f  ", $1, $2/1048576}' /proc/meminfo) GB"
  for c in "1024 256 8 32" "256 256 8 32" "128 128 8 4" "64 64 8 4" "128 128 12 4" "128 128 1 4"; do read b ub np th <<< "$c"
    srun --overlap -K -N 1 --ntasks-per-node=1 -c 48 env GGML_SDOT_NUMA_MOVE=1 GGML_MLOCK_BUFFERS=64 MALLOC_ARENA_MAX=2 LLAMA_SLOT_CACHE=1 $B/bin/llama-server -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mlock -c 262144 -b $b -ub $ub -np $np --threads-http $th --kv-unified \
      --cache-ram 1 --ctx-checkpoints 1 --jinja --host 127.0.0.1 --port 18090 -lv 4 > $D/s.log 2>&1 & P=$!
    for i in $(seq 300); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $U/health)" = 200 ] && break; [ $i -gt 20 ] && ! kill -0 $P 2>/dev/null && break; sleep 1; done
    echo "== -b $b -ub $ub -np $np, $th HTTP threads"; for k in $(seq $np); do curl --noproxy '*' -s -m 200 $U/completion -d "{\"prompt\":\"Story $k: the lighthouse\",\"n_predict\":150,\"ignore_eos\":true}" > $D/r$k & W[$k]=$!; done; for k in $(seq $np); do wait ${W[$k]}; done
    python3 -c "import json,sys; v=[json.load(open(f))['timings']['predicted_per_second'] for f in sys.argv[1:]]; print('   %d answers at once: %.1f tok/s each, %.1f in all' % (len(v), sum(v)/len(v), sum(v)))" $(for k in $(seq $np); do echo $D/r$k; done) 2>/dev/null
    q=$(pgrep -u $USER -x llama-server | head -n 1); echo "   left: $(awk '/MemAvailable|MemFree|Mlocked|^Slab/{printf "%s %.2f  ", $1, $2/1048576}' /proc/meminfo) GB; server: $(awk '/VmRSS|RssAnon|RssFile|VmLck/{printf "%s %.2f  ", $1, $2/1048576}' /proc/$q/status) GB"
    grep -hE "buffer size|n_outputs_max " $D/s.log | sed 's/^[0-9. ]*[A-Z] //' | sort | uniq -c | cut -c1-150 | head -n 16; stop_srun $P; rm -f $D/r*; sleep 2; done; rm -rf $D ;;
pdZ)
  # pdR: the growth is one or two blocks of 64 MB - 1 GB, no matter whether blocks are given back or checkpoints are off. Who asks for them? (bigalloc.c)                    ~12 min
  T=a64fx/tools; D=$HOME/pd-$$; L=/tmp/$USER/pd-$$; mkdir -p $D; HL=($(scontrol show hostnames "$SLURM_JOB_NODELIST")); HA=${HL[0]}; HC=${HL[1]}; U=http://$HA:18091; export PD_KEY=$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n') CHAT_KW='{ "enable_thinking": false }'; echo "   server on $HA, clients on $HC"
  kinds() { srun --overlap -N 1 -w $HA --ntasks-per-node=1 bash -c 'P=$(pgrep -n -x llama-server); awk "/^[0-9a-f]+-/{n=\$6; split(\$1,a,\"-\")} /^Size:/{z=\$2} /^Anonymous:/{k=n==\"[heap]\"?\"heap\":n~/stack/?\"stack\":n!=\"\"?\"file\":z>=1048576?\"over 1 GB\":z>=65536?\"64 MB - 1 GB\":z>=1024?\"1 - 64 MB\":\"small\"; s[k]+=\$2; c[k]++} END{for(k in s) printf \"%s %.3f GB (%d)  \", k, s[k]/1048576, c[k]; print \"\"}" /proc/$P/smaps; awk "/MemAvailable/{printf \"available %.2f GB\n\", \$2/1048576}" /proc/meminfo' | paste -sd' ' -; }
  clang -shared -fPIC -O1 a64fx/tools/bigalloc.c -o $D/ba.so -ldl || exit 0; for c in "call chains|1|LD_PRELOAD=$D/ba.so BIGALLOC_LOG=$D/ba.log"; do IFS='|' read lab ck e <<< "$c"
    srun --overlap -N 1 -w $HA --ntasks-per-node=1 bash -c "rm -rf $L; mkdir -p $L/c"
    srun --overlap -N 1 -w $HA --ntasks-per-node=1 -c 48 env $e LLAMA_CACHE_DISK=$L/c LLAMA_CACHE_DISK_MIB=300000 LLAMA_SLOT_CACHE=1 MALLOC_ARENA_MAX=2 GGML_SDOT_NUMA_MOVE=1 GGML_MLOCK_BUFFERS=64 GGML_ALLOC_LOG=1 LLAMA_API_KEY=$PD_KEY $B/bin/llama-server -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 \
      -fa on -lm mlock -c 262144 -b 64 -ub 64 -np 2 --kv-unified --cache-ram 1 --jinja --host 0.0.0.0 --port 18091 --threads-http 24 --ctx-checkpoints $ck > $D/d.log 2>&1 & PA=$!
    ok=0; for i in $(seq 600); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $U/health)" = 200 ] && { ok=1; break; }; [ $i -gt 20 ] && ! kill -0 $PA 2>/dev/null && break; sleep 1; done
    echo "== $lab"; [ $ok = 1 ] || { echo "   no server"; tail -n 5 $D/d.log | cut -c1-200; stop_srun $PA; continue; }
    curl --noproxy '*' -s -m 120 -H "Authorization: Bearer $PD_KEY" $U/completion -d '{"prompt":"The","n_predict":40}' > /dev/null; echo "   start: $(kinds)"
    for u in 8; do srun --overlap -N 1 -w $HC --ntasks-per-node=1 -c 16 timeout -s KILL 1100 python3 $T/pd-load.py "$lab" $U $u 8000 512 262144 3 2>&1 | stdbuf -oL cut -c1-420; echo "   after $u users: $(kinds)"; done
    stop_srun $PA; done; grep -h 'work buffer' $D/d.log | cut -c1-160 | sort | uniq -c | sed 's/^/   /' | head -n 12; python3 - $D/ba.log $B/bin/llama-server <<'PY'
import re, subprocess, sys
live, top, seen = {}, 0, {}
for l in open(sys.argv[1]):
    f = l.split(); a = f[2]; n = int(f[3])
    if f[0] == '-': live.pop(a, None); continue
    live[a] = (n, f[1], f[4:]); s = sum(v[0] for v in live.values()); k = tuple(f[4:]); seen.setdefault(k, []).append((f[1], n))
    if s > top: top, at = s, dict(live)
names = {}; fixed = open(sys.argv[2], 'rb').read(18)[16] == 2   # ET_EXEC: linked to 0x400000
def nm(fr):
    if fr not in names:
        m = re.match(r'llama-server\+0x([0-9a-f]+)', fr); names[fr] = fr
        if m:
            for x in ((int(m.group(1), 16) + 0x400000,) if fixed else (int(m.group(1), 16),)):
                o = subprocess.run(['addr2line', '-f', '-C', '-e', sys.argv[2], hex(x - 4)], stdout=subprocess.PIPE).stdout.decode().split('\n')[0]
                if o and o[0] != '?': names[fr] = o[:70]; break
    return names[fr]
def show(k): return ' < '.join(x for x in (nm(y) for y in k) if not re.match(r'(std::|void std::|operator new|__gnu)', x))[:420]
print('   at the peak, %.2f GB in large blocks:' % (top / 2**30))
for a, (n, t, k) in sorted(at.items(), key=lambda x: -x[1][0]): print('   %8.1f MB since %s  %s' % (n / 2**20, t, show(k)))
print('   at the end:'); 
for a, (n, t, k) in sorted(live.items(), key=lambda x: -x[1][0]): print('   %8.1f MB since %s  %s' % (n / 2**20, t, show(k)[:120]))
print('   how often:')
for k, v in sorted(seen.items(), key=lambda x: -max(y[1] for y in x[1]))[:14]: print('   %4d times, up to %8.1f MB, first %s  %s' % (len(v), max(y[1] for y in v) / 2**20, v[0][0], show(k)[:260]))
PY
  srun --overlap -N 1 -w $HA --ntasks-per-node=1 rm -rf $L; rm -rf $D ;;
pdV3)
  # s020: it is the cache of embedding rows (256 MB, pages touched as it fills), the work buffer (97 MB) and the checkpoints (63 MB per slot). Smaller row caches; a window 5% smaller (asked for by the user as a last resort)
  # What grows by 0.3 - 0.5 GB on an answering node under load (p081) and can it be kept down? One server as in pdL (window 256k, SSD cache, -ub 64, 2 answers at once), clients on the second node, very mixed work at 8 and 32
  # users: as it is; every block from 256 kB on given back to the system at once (glibc keeps up to 32 MB blocks in its heap); that without context checkpoints (63 MB per slot). Memory by kind of mapping       ~55 min
  T=a64fx/tools; D=$HOME/pd-$$; L=/tmp/$USER/pd-$$; mkdir -p $D; HL=($(scontrol show hostnames "$SLURM_JOB_NODELIST")); HA=${HL[0]}; HC=${HL[1]}; U=http://$HA:18091; export PD_KEY=$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n') CHAT_KW='{ "enable_thinking": false }'; echo "   server on $HA, clients on $HC"
  kinds() { srun --overlap -N 1 -w $HA --ntasks-per-node=1 bash -c 'P=$(pgrep -n -x llama-server); awk "/^[0-9a-f]+-/{n=\$6; split(\$1,a,\"-\")} /^Size:/{z=\$2} /^Anonymous:/{k=n==\"[heap]\"?\"heap\":n~/stack/?\"stack\":n!=\"\"?\"file\":z>=1048576?\"over 1 GB\":z>=65536?\"64 MB - 1 GB\":z>=1024?\"1 - 64 MB\":\"small\"; s[k]+=\$2; c[k]++} END{for(k in s) printf \"%s %.3f GB (%d)  \", k, s[k]/1048576, c[k]; print \"\"}" /proc/$P/smaps; awk "/MemAvailable/{printf \"available %.2f GB\n\", \$2/1048576}" /proc/meminfo' | paste -sd' ' -; }
  for c in "rows 64|1|GGML_ROWS_CACHE_MB=64" "rows 16|1|GGML_ROWS_CACHE_MB=16" "rows 256, window 249k|1|GGML_ROWS_CACHE_MB=256" "rows 64, window 249k|1|GGML_ROWS_CACHE_MB=64"; do IFS='|' read lab ck e <<< "$c"
    srun --overlap -N 1 -w $HA --ntasks-per-node=1 bash -c "rm -rf $L; mkdir -p $L/c"
    srun --overlap -N 1 -w $HA --ntasks-per-node=1 -c 48 env $e LLAMA_CACHE_DISK=$L/c LLAMA_CACHE_DISK_MIB=300000 LLAMA_SLOT_CACHE=1 MALLOC_ARENA_MAX=2 GGML_SDOT_NUMA_MOVE=1 GGML_MLOCK_BUFFERS=64 GGML_ALLOC_LOG=1 LLAMA_API_KEY=$PD_KEY $B/bin/llama-server -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 \
      -fa on -lm mlock -c $([ "${lab%249k}" = "$lab" ] && echo 262144 || echo 249088) -b 64 -ub 64 -np 2 --kv-unified --cache-ram 1 --jinja --host 0.0.0.0 --port 18091 --threads-http 24 --ctx-checkpoints $ck > $D/d.log 2>&1 & PA=$!
    ok=0; for i in $(seq 600); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $U/health)" = 200 ] && { ok=1; break; }; [ $i -gt 20 ] && ! kill -0 $PA 2>/dev/null && break; sleep 1; done
    echo "== $lab"; [ $ok = 1 ] || { echo "   no server"; tail -n 5 $D/d.log | cut -c1-200; stop_srun $PA; continue; }
    curl --noproxy '*' -s -m 120 -H "Authorization: Bearer $PD_KEY" $U/completion -d '{"prompt":"The","n_predict":40}' > /dev/null; echo "   start: $(kinds)"
    for u in 8; do srun --overlap -N 1 -w $HC --ntasks-per-node=1 -c 16 timeout -s KILL 1100 python3 $T/pd-load.py "$lab" $U $u 8000 512 262144 3 2>&1 | stdbuf -oL cut -c1-420; echo "   after $u users: $(kinds)"; done
    stop_srun $PA; sleep 3; done; srun --overlap -N 1 -w $HA --ntasks-per-node=1 rm -rf $L; rm -rf $D ;;
pdV2)
  # What grows by 0.3 - 0.5 GB on an answering node under load (p081) and can it be kept down? One server as in pdL (window 256k, SSD cache, -ub 64, 2 answers at once), clients on the second node, very mixed work at 8 and 32
  # users: as it is; every block from 256 kB on given back to the system at once (glibc keeps up to 32 MB blocks in its heap); that without context checkpoints (63 MB per slot). Memory by kind of mapping       ~55 min
  T=a64fx/tools; D=$HOME/pd-$$; L=/tmp/$USER/pd-$$; mkdir -p $D; HL=($(scontrol show hostnames "$SLURM_JOB_NODELIST")); HA=${HL[0]}; HC=${HL[1]}; U=http://$HA:18091; export PD_KEY=$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n') CHAT_KW='{ "enable_thinking": false }'; echo "   server on $HA, clients on $HC"
  kinds() { srun --overlap -N 1 -w $HA --ntasks-per-node=1 bash -c 'P=$(pgrep -n -x llama-server); awk "/^[0-9a-f]+-/{n=\$6; split(\$1,a,\"-\")} /^Size:/{z=\$2} /^Anonymous:/{k=n==\"[heap]\"?\"heap\":n~/stack/?\"stack\":n!=\"\"?\"file\":z>=1048576?\"over 1 GB\":z>=65536?\"64 MB - 1 GB\":z>=1024?\"1 - 64 MB\":\"small\"; s[k]+=\$2; c[k]++} END{for(k in s) printf \"%s %.3f GB (%d)  \", k, s[k]/1048576, c[k]; print \"\"}" /proc/$P/smaps; awk "/MemAvailable/{printf \"available %.2f GB\n\", \$2/1048576}" /proc/meminfo' | paste -sd' ' -; }
  for c in "as it is|1|X=1" "blocks given back|1|MALLOC_MMAP_THRESHOLD_=262144 MALLOC_TRIM_THRESHOLD_=1048576" "given back, no checkpoints|0|MALLOC_MMAP_THRESHOLD_=262144 MALLOC_TRIM_THRESHOLD_=1048576"; do IFS='|' read lab ck e <<< "$c"
    srun --overlap -N 1 -w $HA --ntasks-per-node=1 bash -c "rm -rf $L; mkdir -p $L/c"
    srun --overlap -N 1 -w $HA --ntasks-per-node=1 -c 48 env $e LLAMA_CACHE_DISK=$L/c LLAMA_CACHE_DISK_MIB=300000 LLAMA_SLOT_CACHE=1 MALLOC_ARENA_MAX=2 GGML_SDOT_NUMA_MOVE=1 GGML_MLOCK_BUFFERS=64 GGML_ALLOC_LOG=1 LLAMA_API_KEY=$PD_KEY $B/bin/llama-server -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 \
      -fa on -lm mlock -c 262144 -b 64 -ub 64 -np 2 --kv-unified --cache-ram 1 --jinja --host 0.0.0.0 --port 18091 --threads-http 24 --ctx-checkpoints $ck > $D/d.log 2>&1 & PA=$!
    ok=0; for i in $(seq 600); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $U/health)" = 200 ] && { ok=1; break; }; [ $i -gt 20 ] && ! kill -0 $PA 2>/dev/null && break; sleep 1; done
    echo "== $lab"; [ $ok = 1 ] || { echo "   no server"; tail -n 5 $D/d.log | cut -c1-200; stop_srun $PA; continue; }
    curl --noproxy '*' -s -m 120 -H "Authorization: Bearer $PD_KEY" $U/completion -d '{"prompt":"The","n_predict":40}' > /dev/null; echo "   start: $(kinds)"
    for u in 8 32; do srun --overlap -N 1 -w $HC --ntasks-per-node=1 -c 16 timeout -s KILL 1100 python3 $T/pd-load.py "$lab" $U $u 8000 512 262144 3 2>&1 | stdbuf -oL cut -c1-420; echo "   after $u users: $(kinds)"; done
    stop_srun $PA; sleep 3; done; srun --overlap -N 1 -w $HA --ntasks-per-node=1 rm -rf $L; rm -rf $D ;;
pdK|pdL)
  # The load of pdG - pdQ on independent single nodes, for comparison: each a server of its own (window 256k, SSD cache), users spread over them and staying on theirs, clients on one more node.
  # pdK: one window filled, then uniform work; pdL: very mixed                                                                                                          ~35 - 50 min each
  [ $PART = pdK ] && LV=9,0 || LV=3; US=1,2,4,8,16,32,64; T=a64fx/tools; D=$HOME/pd-$$; L=/tmp/$USER/pd-$$; mkdir -p $D; HL=($(scontrol show hostnames "$SLURM_JOB_NODELIST")); N=$((SLURM_NNODES - 1)); ALL=$(IFS=,; echo "${HL[*]:0:$N}"); HC=${HL[$N]}
  export PD_KEY=$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n') CHAT_KW='{ "enable_thinking": false }'; UL=$(for h in ${HL[@]:0:$N}; do echo http://$h:18091; done | paste -sd,); echo "   $N servers on $ALL, clients on $HC"
  srun --overlap -N $N -w $ALL --ntasks-per-node=1 bash -c "find /tmp/$USER -maxdepth 1 -name 'pd-*' -mmin +20 -exec rm -rf {} +; mkdir -p $L/c"; GB=$(srun --overlap -N $N -w $ALL --ntasks-per-node=1 df -BG --output=avail $L | awk '/G/{gsub("G",""); if (!m || $1 < m) m = $1} END{print int(m * 0.85)}'); [ "$GB" -gt 400 ] && GB=400
  av() { srun --overlap -N $N -w $ALL --ntasks-per-node=1 awk '/MemAvailable/{printf "%.2f\n", $2/1048576}' /proc/meminfo | sort -n | paste -sd' ' -; }
  ok=0; for c in 128:3 64:3 64:2; do UB=${c%:*}; NP=${c#*:}
    srun --overlap -N $N -w $ALL --ntasks-per-node=1 -c 48 -l env LLAMA_CACHE_DISK=$L/c LLAMA_CACHE_DISK_MIB=$((GB * 1000)) LLAMA_SLOT_CACHE=1 MALLOC_ARENA_MAX=2 GGML_SDOT_NUMA_MOVE=1 GGML_MLOCK_BUFFERS=64 LLAMA_API_KEY=$PD_KEY $B/bin/llama-server -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 \
      -fa on -lm mlock -c 262144 -b $UB -ub $UB -np $NP --kv-unified --cache-ram 1 --jinja --host 0.0.0.0 --port 18091 --threads-http 24 --ctx-checkpoints 1 > $D/d.log 2>&1 & PA=$!; ok=1
    for u in ${UL//,/ }; do r=0; for i in $(seq 600); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $u/health)" = 200 ] && { r=1; break; }; [ $i -gt 20 ] && ! kill -0 $PA 2>/dev/null && break; sleep 1; done; [ $r = 1 ] || ok=0; done
    if [ $ok = 1 ]; then for u in ${UL//,/ }; do curl --noproxy '*' -s -m 120 -H "Authorization: Bearer $PD_KEY" $u/completion -d '{"prompt":"The","n_predict":40}' > /dev/null; done; m=$(av); echo "   -c 262144 -ub $UB, $NP answers at once per node, GB left: $m"; awk "BEGIN{exit !(${m%% *} > 0.7)}" && break; fi
    ok=0; stop_srun $PA; sleep 3; done
  # memory of every node each 20 s: is it what runs out when a node stalls for minutes (p080: 0.00 GB left, answers at 0.3 tok/s)?
  srun --overlap -N $N -w $ALL --ntasks-per-node=1 bash -c 'P=$(pgrep -n -x llama-server); while sleep 20; do awk -v h=$(hostname -s) -v t=$(date +%T) -v f="$(cut -d" " -f12 /proc/$P/stat)" "/^(MemAvailable|MemFree|AnonPages|Mapped|Dirty|Writeback|Slab|Shmem):/{v[\$1]=\$2/1048576} END{printf \"%s %s avail %.2f free %.2f anon %.2f mapped %.2f dirty %.2f wb %.2f slab %.2f shmem %.2f majflt %s\\n\", h, t, v[\"MemAvailable:\"], v[\"MemFree:\"], v[\"AnonPages:\"], v[\"Mapped:\"], v[\"Dirty:\"], v[\"Writeback:\"], v[\"Slab:\"], v[\"Shmem:\"], f}" /proc/meminfo; done' > $D/mem 2>/dev/null & MW=$!
  if [ $ok = 1 ]; then srun --overlap -N 1 -w $HC --ntasks-per-node=1 -c 16 env PD_JSON=$D/j timeout -s KILL 5000 python3 $T/pd-load.py "$N single" $UL $US 8000 512 262144 $LV 2>&1 | stdbuf -oL cut -c1-420
    echo "   GB left on all nodes: $(av)"; echo "   to SSD $(grep -c "straight to SSD" $D/d.log), from SSD $(grep -c "from SSD" $D/d.log)"; sed 's/^/J /' $D/j; else echo "== no server"; tail -n 5 $D/d.log | cut -c1-200; fi
  grep -hiE "error|failed|exceeded|preempt" $D/d.log | grep -v "locked in" | cut -c1-180 | sed 's/^[0-9]*: [0-9. ]*//' | sort | uniq -c | sort -rn | head -n 8 | sed 's/^/   log: /'
  stop_srun $MW; for h in ${HL[@]:0:$N}; do grep "^${h%%.*} " $D/mem | awk 'NR == 1 || NR % 15 == 0 {print} {l = $0} END{print l}' | sed 's/^/   mem /'; done; echo "   lowest:"; sort -k4,4n $D/mem | head -n 5 | sed 's/^/   mem /'
  stop_srun $PA; srun --overlap -N $N -w $ALL --ntasks-per-node=1 rm -rf $L; rm -rf $D ;;
pdG|pdH|pdI|pdJ|pdN|pdO|pdP|pdQ|pdW|pdX|pdY|piA|piB|piC|piD)
  # A deployment in small (asked for by the user): Qwen4, a pipeline of 4 nodes reads, a 5th answers, router and clients on a 6th; 1 .. 64 users in conversations with pauses (pd-load.py), windows of 256k, context
  # caching on SSD at the size of the disks (LLAMA_CACHE_DISK on all 5 nodes, LLAMA_SLOT_CACHE). pdG: one window filled, then uniform work; pdH slightly mixed, pdI mixed, pdJ very mixed       ~35 - 50 min each
  # pdW / pdX (asked for by the user): 6 reading + 2 answering nodes, uniform / very mixed; pdY: 4 + 4, uniform
  # piA / piB: 4 reading nodes and 2 answering nodes that are servers of their own (uniform / very mixed); piC / piD: 4 and 4
  # pdN - pdQ: the same work with two answering nodes, a pipeline as well (786432 tokens of context together: three full windows; one node: one)
  case $PART in pdG|pdN|pdW|pdY|piA|piC) LV=9,0 ;; pdH|pdO) LV=1 ;; pdI|pdP) LV=2 ;; *) LV=3 ;; esac; IND=0; NR=4; CT=10,20,30; CA2=20; case $PART in pdN|pdO|pdP|pdQ) ND=2 ;; pdW|pdX) ND=2; NR=6; CT=7,14,20,27,34 ;; pdY) ND=4; CA2=10,20,30 ;; piA|piB) ND=2; IND=1 ;; piC|piD) ND=4; IND=1 ;; *) ND=1 ;; esac; LAB=$NR+$ND; [ $IND = 1 ] && LAB="$NR+${ND}x1"; US=1,2,4,8,16,32,64; W=262144; T=a64fx/tools   # the cuts of the reading side have to include those of the answering side: s015 pdW - pdY are void
  [ $IND = 0 ] && [ $ND -ge 2 ] && for c in ${CA2//,/ }; do case ",$CT," in *,$c,*) ;; *) echo "== cut $c of the answering side is none of the reading side ($CT)"; exit 1 ;; esac; done
  D=$HOME/pd-$$; L=/tmp/$USER/pd-$$; mkdir -p $D; HL=($(scontrol show hostnames "$SLURM_JOB_NODELIST")); HP=$(IFS=,; echo "${HL[*]:0:$NR}"); HD=${HL[$NR]}; HA=$(IFS=,; echo "${HL[*]:$NR:$ND}"); HC=${HL[$((NR + ND))]}; TO=$(for h in ${HL[@]:$NR:$ND}; do echo $h:18095; done | paste -sd,); echo "   prompts on $HP (layers from $CT), answers on $HA, clients on $HC"
  export PD_KEY=$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n') PD_SEND=$B/state-send CHAT_KW='{ "enable_thinking": false }'; UP=http://${HL[0]}:18091; UD=http://$HD:18091; UDS=$UD; [ $IND = 1 ] && UDS=$(for h in ${HL[@]:$NR:$ND}; do echo http://$h:18091; done | paste -sd,); NA=$((NR + ND)); ALL=$(IFS=,; echo "${HL[*]:0:$NA}")
  srun --overlap -N $NA -w $ALL --ntasks-per-node=1 bash -c "find /tmp/$USER -maxdepth 1 -name 'pd-*' -mmin +20 -exec rm -rf {} +; mkdir -p $L/c"; GB=$(srun --overlap -N $NA -w $ALL --ntasks-per-node=1 df -BG --output=avail $L | awk '/G/{gsub("G",""); if (!m || $1 < m) m = $1} END{print int(m * 0.85)}'); [ "$GB" -gt 400 ] && GB=400
  echo "   SSD cache: $GB GB on each node"; CA="LLAMA_CACHE_DISK=$L/c LLAMA_CACHE_DISK_MIB=$((GB * 1000)) LLAMA_SLOT_CACHE=1 GGML_SDOT_NUMA_MOVE=1 GGML_MLOCK_BUFFERS=64 LLAMA_API_KEY=$PD_KEY"
  X="-m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mlock -b 1024 --kv-unified --cache-ram 1 --jinja --slot-save-path $L/ --host 0.0.0.0 --port 18091"
  srun --overlap -K -N $NR -w $HP --ntasks-per-node=1 -c 48 -l env $CA PIPE_LINK=verbs PIPE_HOSTS=$HP PIPE_CUTS=$CT PIPE_TRACE=2 PD_SEND_ALL=1 PD_TO=$TO $B/bin/llama-server $X -c 524288 -ub 1024 -np 4 --ctx-checkpoints 4 > $D/p.log 2>&1 & PA=$!
  srun --overlap -N $ND -w $HA --ntasks-per-node=1 $B/state-send recv 18095 $L $HP > $D/recv.log 2>&1 & PR=$!
  up() { for i in $(seq 600); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $1/health)" = 200 ] && return 0; [ $i -gt 20 ] && ! kill -0 $2 2>/dev/null && break; sleep 1; done; echo "   not ready: $1"; return 1; }
  av() { srun --overlap -N $NA -w $ALL --ntasks-per-node=1 awk '/MemAvailable/{printf "%.1f\n", $2/1048576}' /proc/meminfo | sort -n | paste -sd' ' -; }
  if [ $IND = 1 ]; then NPS="3 2"; DA="-c ${PD_C:-$W} -b 64 -ub 64"; DE="MALLOC_ARENA_MAX=2 GGML_ROWS_CACHE_MB=${PD_ROWS:-16}"; [ $PART = piD ] && DA="-c ${PD_C:-249088} -b 64 -ub 64"; elif [ $ND -ge 2 ]; then NPS="16 12 8"; DA="-c 786432 -b 256 -ub 256"; DE="PIPE_LINK=verbs PIPE_HOSTS=$HA PIPE_CUTS=$CA2"; else NPS="5 4 3"; DA="-c $W -b 64 -ub 64"; DE=PIPE_X=1; fi; X=${X/-b 1024 /}
  ok=0; for NPD in $NPS; do   # s012: 4 answers at once give the same total as 8 (161 tok/s), and at 256k every further one costs 70 MB of the last few hundred; batches of 64 save 0.25 GB
    srun --overlap -K -N $ND -w $HA --ntasks-per-node=1 -c 48 -l env $CA $DE $B/bin/llama-server $X $DA -np $NPD --threads-http 24 --ctx-checkpoints 1 > $D/d.log 2>&1 & PB=$!
    if for u in ${UDS//,/ }; do up $u $PB || break; done && up $UD $PB && up ${UDS##*,} $PB; then for u in ${UDS//,/ }; do curl --noproxy '*' -s -m 120 -H "Authorization: Bearer $PD_KEY" $u/completion -d '{"prompt":"The","n_predict":40}' > /dev/null; done; curl --noproxy '*' -s -m 120 -H "Authorization: Bearer $PD_KEY" $UD/completion -d '{"prompt":"The","n_predict":40}' > /dev/null; m=$(srun --overlap -N $ND -w $HA --ntasks-per-node=1 awk '/MemAvailable/{printf "%.2f\n", $2/1048576}' /proc/meminfo | sort -n | head -n 1)
      echo "   answering side: $DA, $NPD answers at once, $m GB left"; awk "BEGIN{exit !($m > ($IND ? 0.5 : 0.45))}" && { ok=1; break; }; fi; stop_srun $PB; sleep 3; done
  if [ $ok = 1 ]; then n0=$(grep -c "straight to SSD" $D/d.log)   # does the SSD cache work at all? One conversation, dropped, has to be in a file
    curl --noproxy '*' -s -m 200 -H "Authorization: Bearer $PD_KEY" $UD/completion -d "{\"prompt\":\"$(head -c 3000 README.md | tr -dc 'a-zA-Z .\n' | tr '\n' ' ')\",\"n_predict\":4,\"id_slot\":0}" > /dev/null
    curl --noproxy '*' -s -m 60 -X POST -H "Authorization: Bearer $PD_KEY" "$UD/slots/0?action=erase" -d '{}' > /dev/null; sleep 2; [ $(grep -c "straight to SSD" $D/d.log) -gt $n0 ] || { ok=0; echo "== the SSD cache does not take dropped conversations"; }; fi
  if [ $ok = 1 ] && up $UP $PA; then echo "   GB left on all nodes: $(av)"
    srun --overlap -N 1 -w $HC --ntasks-per-node=1 -c 8 env PD_REMOTE=1 PD_CACHE_GB=$((GB * 9 / 10)) PD_KB=30 python3 $T/pd-router.py 18092 $UP $UDS $HD 18095 $L 2> $D/router.log & RR=$!; sleep 5
    srun --overlap -N 1 -w $HC --ntasks-per-node=1 -c 8 timeout -s KILL 300 python3 $T/pd-chat-test.py "hand-over check" http://127.0.0.1:18092 3000 32 2>&1 | cut -c1-200
    if grep -q "not used" $D/router.log; then echo "== the hand-over fails, no load test"; grep "not used" $D/router.log | head -n 2; grep -hiE "error|failed|stage" $D/d.log | tail -n 6 | cut -c1-240; US=; fi
    [ -n "$US" ] && srun --overlap -N 1 -w $HC --ntasks-per-node=1 -c 16 env PD_JSON=$D/j timeout -s KILL 5400 python3 $T/pd-load.py "$LAB" http://127.0.0.1:18092 $US 8000 512 $W $LV 2>&1 | stdbuf -oL cut -c1-420
    echo "   GB left on all nodes: $(av)"; echo "   read by the answering side itself: $(grep -c "reads them itself" $D/router.log)"; grep -E "of .* tokens through P" $D/router.log | awk '{n++; r+=$(NF-15)} END{print "   prompts through the pipeline: " n}'; grep -E "not used|no tokens" $D/router.log | cut -c1-200 | sort | uniq -c | sort -rn | head -n 4
    echo "   to SSD: answering side $(grep -c "straight to SSD" $D/d.log), pipeline $(grep -c "straight to SSD" $D/p.log)"; echo "   from SSD: answering node $(grep -c "from SSD" $D/d.log), pipeline $(grep -c "from SSD" $D/p.log)"; grep -h "from SSD" $D/d.log | awk '{print $(NF-1), $0}' | sort -rn | head -n 2 | cut -c1-200; kill $RR; sed 's/^/J /' $D/j
  else echo "== no server"; tail -n 5 $D/d.log $D/p.log | cut -c1-200; fi
  grep -h TRACE $D/p.log | head -n 8 | cut -c1-240 | sed 's/^/   /'; grep -hiE "error|failed|exceeded" $D/*.log | grep -v "locked in" | cut -c1-180 | sort | uniq -c | sort -rn | head -n 8 | sed 's/^/   log: /'
  stop_srun $PB; stop_srun $PA; kill -TERM $PR 2>/dev/null; sleep 1; kill -KILL $PR 2>/dev/null; srun --overlap -N $NA -w $ALL --ntasks-per-node=1 rm -rf $L; rm -rf $D ;;
muD|muE|muF)
  # Muse with its DFlash-2 drafter on the last stage of a pipeline (tiny model: tokens and drafts as with the layers cut elsewhere), llama-server, greedy, the ten prompts: muD 4 nodes, muE 3, muF 2.
  # W drafts in flight, blocks of B, new block at K left. One node: none 36.5, drafts 47 - 48 on code, 34 prose, 80 edit; simulated drafts, 70% right, no drafter's time: 70 / 58 / 53
  # on 4 / 3 / 2 nodes. Then prompts of 2k, 8k and 32k with the first setting                                                                                   muD ~40 min, others ~25
  MM=$HOME/models/muse-glimmer15/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; DR=$HOME/models/muse-glimmer15/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; [ -s $MM ] && [ -s $DR ] || { echo "model missing"; exit 0; }
  case $PART in muF) N=2; CT=26; SET="1:7:0 1:4:0 2:7:1" ;; muE) N=3; CT=17,34; SET="2:7:1 2:11:1 3:7:2" ;; *) N=4; CT=13,26,39; SET="3:7:2 3:11:2 3:7:1 3:5:2 4:7:3" ;; esac
  D=$HOME/mu-$PART-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); echo "   hosts $H, first layers of the later nodes $CT"; U=http://127.0.0.1:18090; export CHAT_KW='{ "reasoning_effort": "low" }'
  up() { srun --overlap -K -N $N --ntasks-per-node=1 -c 48 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_CUTS=$CT "$@" $B/bin/llama-server -m $MM -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mlock -c 40960 -b 1024 -ub 1024 -np 1 --cache-ram 0 --jinja --host 127.0.0.1 --port 18090 > $D/s.log 2>&1 & P=$!
    for i in $(seq 500); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $U/health)" = 200 ] && return 0; kill -0 $P 2>/dev/null || break; sleep 1; done; echo "== server not ready"; grep -E "PIPE|rror|fail|assert|DSPARK" $D/s.log | tail -n 10 | cut -c1-220 | sed 's/^/   /'; return 1; }
  down() { stop_srun $P; grep -hE "drafter:|drafts" $D/s.log | tail -n 2 | sed 's/^.*pipeline: /      /' | cut -c1-200; }
  up PIPE_X=1 && { timeout -s KILL 600 python3 a64fx/tools/draft-chat.py speed $U "none" x; timeout -s KILL 1200 python3 a64fx/tools/length-chat.py $U "none" 2048,8192,32768 256; }; down
  first=1; for c in $SET; do IFS=: read W BL K <<< "$c"; up PIPE_DSPARK=$DR PIPE_SPEC_W=$W PIPE_SPEC_B=$BL PIPE_DSPARK_KEEP=$K && { timeout -s KILL 600 python3 a64fx/tools/draft-chat.py speed $U "W$W B$BL K$K" x
      [ $first = 1 ] && timeout -s KILL 1200 python3 a64fx/tools/length-chat.py $U "W$W B$BL K$K" 2048,8192,32768 256; first=0; }; down; done; rm -rf $D ;;
muQ|muR|muS|muT)
  # Qwen4 as a pipeline on 4 nodes with drafts (asked for by the user on 12-31: pipeline + MTP as the default, DFlash-2 again?): none, the MTP head 1 / 2 / 3 ahead, DFlash; ten prompts alone, then 1 .. 6, 8
  # answers at once, code and prose (asked for by the user), prompts of 8k and 32k                                             muQ ~100 min, muR (only the answers at once) ~60
  CT=10,21,32; N=4; D=$HOME/mu-$PART-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); echo "   hosts $H, first layers of the later nodes $CT"; U=http://127.0.0.1:18090; export CHAT_KW='{ "enable_thinking": false }'
  MTG=$HOME/models/drafters/ggml-mtp-Qwen4-35B-A3B-Q4_G64.gguf; DF=$HOME/models/drafters/unsloth-dflash-Qwen4-35B-A3B-Q8_0.gguf; ls -la $MTG $DF | awk '{print "   " $5, $NF}'
  up() { srun --overlap -K -N $N --ntasks-per-node=1 -c 48 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_CUTS=$CT PIPE_DSPARK_STAT=1 "$@" $B/bin/llama-server -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mlock -c 163840 -b 1024 -ub 1024 -np 8 --cache-ram 0 --jinja --host 127.0.0.1 --port 18090 > $D/s.log 2>&1 & P=$!
    for i in $(seq 500); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $U/health)" = 200 ] && return 0; kill -0 $P 2>/dev/null || break; sleep 1; done; echo "== server not ready"; grep -E "PIPE|rror|fail|assert|DSPARK" $D/s.log | tail -n 10 | cut -c1-220 | sed 's/^/   /'; return 1; }
  down() { stop_srun $P; grep -hE "drafter:|DRAFTER" $D/s.log | tail -n 2 | sed 's/^.*pipeline: /      /' | cut -c1-260; grep -hE "PIPE|ASSERT|GGML_ABORT| E |does not load|cannot|killed" $D/s.log | grep -v "locked in" | head -n 6 | cut -c1-240 | sed 's/^/      log: /'; }
  # muR: drafts for the only user (as before 12-31), for up to 3 (the default on 4 nodes) and for up to 4
  V=("none:PIPE_X=1" "MTP, 1 ahead:PIPE_DSPARK=$MTG PIPE_SPEC_W=1" "MTP, 2 ahead:PIPE_DSPARK=$MTG PIPE_SPEC_W=2" "MTP, 3 ahead:PIPE_DSPARK=$MTG PIPE_SPEC_W=3" "DFlash, 3 of 7:PIPE_DSPARK=$DF PIPE_SPEC_W=3 PIPE_SPEC_B=7 PIPE_DSPARK_KEEP=2"); [ $PART = muR ] && V=("none:PIPE_X=1" "MTP, 1 ahead, only user:PIPE_DSPARK=$MTG PIPE_SPEC_W=1 PIPE_SPEC_USERS=1" "MTP, 1 ahead, 3 users:PIPE_DSPARK=$MTG PIPE_SPEC_W=1 PIPE_SPEC_USERS=3" "MTP, 2 ahead, 3 users:PIPE_DSPARK=$MTG PIPE_SPEC_W=2 PIPE_SPEC_USERS=3" "MTP, 1 ahead, 4 users:PIPE_DSPARK=$MTG PIPE_SPEC_W=1 PIPE_SPEC_USERS=4 PIPE_SPEC_FLIGHT=6" "DFlash-2, 3 of 7, 3 users:PIPE_DSPARK=$DF PIPE_SPEC_W=3 PIPE_SPEC_B=7 PIPE_DSPARK_KEEP=2 PIPE_SPEC_USERS=3")
  [ $PART = muS ] && V=("DFlash-2, 3 of 7, 3 users:PIPE_DSPARK=$DF PIPE_SPEC_W=3 PIPE_SPEC_B=7 PIPE_DSPARK_KEEP=2 PIPE_SPEC_USERS=3" "DFlash-2, 2 of 7, 3 users:PIPE_DSPARK=$DF PIPE_SPEC_W=2 PIPE_SPEC_B=7 PIPE_DSPARK_KEEP=1 PIPE_SPEC_USERS=3" "MTP, 1 ahead, 3 users:PIPE_DSPARK=$MTG PIPE_SPEC_W=1 PIPE_SPEC_USERS=3")   # with a1461f5d5: the layer inputs that DFlash-2 reads
  # muT: only drafts keep the state before them, all other tokens are computed in place (p107: the loaded head cost users who got no drafts 10 - 26%); fewer layers on the last node, which also drafts
  [ $PART = muT ] && V=("none:PIPE_X=1" "MTP, only user:PIPE_DSPARK=$MTG PIPE_SPEC_W=1" "MTP, 2 users:PIPE_DSPARK=$MTG PIPE_SPEC_W=1 PIPE_SPEC_USERS=2" "MTP, 3 users:PIPE_DSPARK=$MTG PIPE_SPEC_W=1 PIPE_SPEC_USERS=3" "MTP, 3 users, last node 6 layers:PIPE_CUTS=11,23,34 PIPE_DSPARK=$MTG PIPE_SPEC_W=1 PIPE_SPEC_USERS=3" "none, last node 6 layers:PIPE_CUTS=11,23,34")
  for v in "${V[@]}"; do l=${v%%:*}
    up ${v#*:} && { [ $PART != muQ ] && [ "${l%%-*}" != DFlash ] || timeout -s KILL 600 python3 a64fx/tools/draft-chat.py speed $U "$l" x; [ $PART != muQ ] || [ "$l" = "MTP, 2 ahead" ] || timeout -s KILL 600 python3 a64fx/tools/length-chat.py $U "$l" 8192,32768 256
      echo "   answers at once, $l:"; timeout -s KILL 900 python3 a64fx/tools/at-once.py $U 1,2,3,4,5,6,8 code,prose 0 300; }; down; done; rm -rf $D ;;
miC|miD|miE|miF)
  # Mistral 5 Nano with TensorFold's DFlash-2 drafter (asked for by the user on 12-28) on 4 (miC) and 3 nodes (miD). First the cost of the cells for old states: copied once by all threads
  # (rs_copy_state) against twice (LLAMA_RS_COPY2, p082: 24 -> 31 ms per token). Then llama-server, ten prompts: none, then W drafts in flight, blocks of 7; one arm with fewer layers on the last
  # node, one with the drafter in q8_0; prompts of 2k, 8k and 32k. Known: 44.5 tok/s without, 55 - 68 with the MTP head one token ahead                          ~50 / 45 min
  # miE (4 nodes) / miF (3): the MTP head as the drafter, several tokens ahead, on the last stage of the server (p083: the DFlash-2 drafter is right 57% of the time, 11 ms a block, 47 ms at 32k: slower
  # than no drafts); W in flight : cuts : least probability of a draft                                                                                        ~45 min each
  MD=$HOME/models/nemochonk; MM=$MD/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf; DS=$MD/dflash2; [ -s $MM ] && [ -s $DS/model.safetensors ] || { echo "model missing"; exit 0; }
  for t in q4_g64 q8_0; do ( flock 9; [ -s $DS/dflash2-$t.gguf ] || { $B/st-dflash $DS $MM $DS/$t.part $t && mv $DS/$t.part $DS/dflash2-$t.gguf; } ) 9> $DS/lock; done; ls -l $DS/*.gguf | awk '{print "   " $5, $NF}' | sed "s#$HOME/##"
  DR=$DS/dflash2-q4_g64.gguf; [ -s $DR ] || { echo "conversion failed"; exit 0; }
  case $PART in miC) N=4; CT=10,20,30; SET="3:$CT:q4_g64 2:$CT:q4_g64 3:11,22,32:q4_g64 3:$CT:q8_0 4:$CT:q4_g64" ;; miD) N=3; CT=14,28; SET="2:$CT:q4_g64 1:$CT:q4_g64 2:15,30:q4_g64 3:$CT:q4_g64" ;;
    miE) N=4; CT=10,20,30; SET="3:11,22,33:0 2:11,22,33:0 3:12,23,34:0 3:11,22,33:0.4 2:11,22,33:0.4 1:11,22,33:0" ;; *) N=3; CT=14,28; SET="2:16,32:0 2:15,31:0 1:16,32:0 2:16,32:0.4 3:16,32:0" ;; esac
  D=$HOME/mi-$PART-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); echo "   hosts $H, first layers of the later nodes $CT"; U=http://127.0.0.1:18090; export CHAT_KW='{ "reasoning_effort": "low" }'
  cat docs/*.md docs/*/*.md README.md src/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
  case $PART in miE|miF) ;; *) for c in "no cells" "cells, copied once|LLAMA_RS_HIST=5" "cells, copied twice|LLAMA_RS_HIST=5 LLAMA_RS_COPY2=1"; do e=; [ "$c" = "${c#*|}" ] || e=${c#*|}
    srun --overlap -K1 -N $N --ntasks-per-node=1 -c 48 -l env GGML_SDOT_NUMA_MOVE=1 LLAMA_GRAPH_CACHE=14 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_SEQS=1 $e timeout -s KILL 900 $B/pipe-node $MM $CT 2048 128 48 1024 $D/p.txt > $D/o 2> $D/e; rc=$?
    echo "== 2048, ${c%|*}: exit $rc; $(grep -m1 RESULT $D/o | sed 's/^.*groups: //' | cut -c1-200); tokens $(sed 's/^ *[0-9]*: //' $D/o | grep "^TOK 0" | sort -k3n | awk '{print $4}' | md5sum | cut -c1-8)"; done ;; esac
  up() { srun --overlap -K -N $N --ntasks-per-node=1 -c 48 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H "$@" $B/bin/llama-server -m $MM -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mlock -c 40960 -b 1024 -ub 1024 -np 1 --cache-ram 0 --jinja --host 127.0.0.1 --port 18090 > $D/s.log 2>&1 & P=$!
    for i in $(seq 500); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $U/health)" = 200 ] && return 0; kill -0 $P 2>/dev/null || break; sleep 1; done; echo "== server not ready"; grep -E "PIPE|rror|fail|assert|DSPARK" $D/s.log | tail -n 10 | cut -c1-220 | sed 's/^/   /'; return 1; }
  down() { stop_srun $P; grep -hE "DRAFTER:|drafter:" $D/s.log | tail -n 2 | sed 's/^ *[0-9]*: /      /; s/^.*pipeline: /      /' | cut -c1-330; grep -h TRACE $D/s.log | head -n $N | cut -c1-260 | sed 's/^/      /'; }
  same() { curl --noproxy '*' -s -m 300 $U/completion -d '{"prompt":"#include <stdio.h>\n/* red-black tree: insert, delete, traversal */\n","n_predict":200,"temperature":0,"ignore_eos":true,"return_tokens":true}' | python3 -c 'import sys,json,hashlib; r=json.load(sys.stdin); print("      200 greedy tokens: %s, %.1f tok/s" % (hashlib.md5(str(r["tokens"]).encode()).hexdigest()[:8], r["timings"]["predicted_per_second"]))'; }
  run() { timeout -s KILL 700 python3 a64fx/tools/draft-chat.py speed $U "$1" x; same; [ "$2" = 1 ] && timeout -s KILL 1200 python3 a64fx/tools/length-chat.py $U "$1" 2048,8192,32768 256; }
  up PIPE_CUTS=$CT PIPE_TRACE=2 && run none 1; down; first=1
  for c in $SET; do IFS=: read W C2 t <<< "$c"; F=$DS/dflash2-$t.gguf; case $PART in miE|miF) F=$MD/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf; export PIPE_DSPARK_PMIN=$t ;; esac; up PIPE_CUTS=$C2 PIPE_TRACE=2 PIPE_DSPARK=$F PIPE_SPEC_W=$W PIPE_DSPARK_STAT=1 && run "W$W $C2 $t" $first; first=0; down; done; rm -rf $D ;;
miA|miB)
  # Mistral 5 Nano on 4 (miA) and 3 nodes (miB): what several drafts in flight can give before its DFlash-2 drafter is built in (asked for by the user on 12-28). The states of the last
  # batches stay in cells of their own (LLAMA_RS_HIST), so any number of drafts can be taken back. Drafts from the run without them, right with 0.5 / 0.7 / 0.85, 1 / 2 / 3 / 5 in
  # flight, no drafter's time; tokens against the run without drafts. Known: 44.5 tok/s without, 55 - 68 with the MTP head one token ahead                 ~20 min
  MM=$HOME/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf; [ -s $MM ] || { echo "no $MM"; exit 0; }
  case $PART in miA) N=4; CT=10,20,30 ;; *) N=3; CT=14,28 ;; esac
  D=$HOME/mi-$PART-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); echo "   hosts $H, first layers of the later nodes $CT"
  cat docs/*.md docs/*/*.md README.md src/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
  one() { local lab=$1 np=$2 g=$3; shift 3; local t=$SECONDS
    srun --overlap -K1 -N $N --ntasks-per-node=1 -c 48 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_SEQS=1 "$@" timeout -s KILL 900 $B/pipe-node $MM $CT $np $g 48 1024 $D/p.txt > $D/o 2> $D/e; local rc=$?
    echo "== $lab: exit $rc, $((SECONDS - t)) s in all; $(grep -m1 RESULT $D/o | sed 's/^.*groups: //' | cut -c1-200)"
    [ $rc = 0 ] || grep -E "assert|ASSERT|bort|rror|fail|missing|illed|what\(\)" $D/e | grep -v "slurmstepd" | cut -c1-220 | head -n 10 | sed 's/^/      /'; }
  for np in 2048 16384; do one "$np, no drafts" $np 128; sed 's/^ *[0-9]*: //' $D/o | grep "^TOK 0" | sort -k3n > $D/ref; one "$np, no drafts, with room for states" $np 128 LLAMA_RS_HIST=7
    grep -hE "MEM stage" $D/e | cut -c1-90 | sort | sed 's/^/      /'
    for q in 0.5 0.7 0.85; do one "$np, drafts right with $q" $np 128 LLAMA_RS_HIST=7 PIPE_SPEC=1 PIPE_SPEC_W=5 PIPE_ORACLE=$D/ref PIPE_ORACLE_P=$q PIPE_ROUNDS=1:99:0:1024,2:99:0:1024,3:99:0:1024,5:99:0:1024
      grep -hE "^ *0: (ROUND|DECODE|SPEC )" $D/o | sed 's/^ *0: /      /' | cut -c1-120; grep -hE "STAGE [0-9]|REUSE" $D/e | cut -c1-130 | sort | sed 's/^/      /'
      sed 's/^ *[0-9]*: //' $D/o | awk '/^SPEC_TOK 0/{print $4}' > $D/x; awk '{print $4}' $D/ref > $D/y; echo "      tokens as without drafts: $(paste $D/x $D/y | awk '$1==$2' | wc -l) of $(wc -l < $D/y)"; done; done
  rm -rf $D ;;
muA|muB|muC)
  # Muse Glimmer 1.5 30B as a pipeline on 2, 3 and 4 nodes (asked for by the user; one node: prefill 238 .. 158 tok/s at 0.5k .. 32k, decode 36 .. 26, with drafts 47 on code): prompt and decode by length
  # without drafts; then what deep drafts would give: drafts from the run without them, right with probability 0.5 / 0.7 / 0.9 (DFlash-2 on Muse: 0.7 on the ten prompts), 1, 3, 6 or 12
  # behind the newest token, no drafter's time; tokens against the run without drafts; the ten prompts through llama-server without drafts                       ~25 min
  MM=$HOME/models/muse-glimmer15/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; [ -s $MM ] || { echo "no $MM"; exit 0; }
  case $PART in muA) N=2; CT=26 ;; muB) N=3; CT=17,34 ;; *) N=4; CT=13,26,39 ;; esac
  D=$HOME/mu-$PART-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); echo "   hosts $H, first layers of the later nodes $CT"
  cat docs/*.md docs/*/*.md README.md src/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
  one() { local lab=$1 np=$2 g=$3; shift 3; local t=$SECONDS
    srun --overlap -K1 -N $N --ntasks-per-node=1 -c 48 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_SEQS=1 "$@" timeout -s KILL 900 $B/pipe-node $MM $CT $np $g 48 1024 $D/p.txt > $D/o 2> $D/e; local rc=$?
    echo "== $lab: exit $rc, $((SECONDS - t)) s in all; $(grep -m1 RESULT $D/o | sed 's/^.*groups: //' | cut -c1-200)"
    [ $rc = 0 ] || grep -E "assert|ASSERT|bort|rror|fail|missing|illed|what\(\)" $D/e | grep -v "slurmstepd" | cut -c1-220 | head -n 10 | sed 's/^/      /'; }
  for np in 512 2048 8192 32768; do one "$np, no drafts" $np 128; [ $np = 2048 ] && { grep -h "MEM stage" $D/e | cut -c1-90 | sort | sed 's/^/      /'; grep -hE "STAGE [0-9]" $D/e | sed 's/^ *[0-9]*: /      /' | cut -c1-110 | sort; }
    case $np in 2048|32768) sed 's/^ *[0-9]*: //' $D/o | grep "^TOK 0" | sort -k3n > $D/ref
      for q in 0.5 0.7 0.9; do one "$np, drafts right with $q" $np 128 PIPE_SPEC=1 PIPE_SPEC_W=12 PIPE_ORACLE=$D/ref PIPE_ORACLE_P=$q PIPE_ROUNDS=1:99:0:1024,3:99:0:1024,6:99:0:1024
        grep -hE "^ *0: (ROUND|DECODE|SPEC )" $D/o | sed 's/^ *0: /      /' | cut -c1-120; sed 's/^ *[0-9]*: //' $D/o | awk '/^SPEC_TOK 0/{print $4}' > $D/x; awk '{print $4}' $D/ref > $D/y; echo "      tokens as without drafts: $(paste $D/x $D/y | awk '$1==$2' | wc -l) of $(wc -l < $D/y)"; done ;; esac; done
  srun --overlap -K -N $N --ntasks-per-node=1 -c 48 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_CUTS=$CT $B/bin/llama-server -m $MM -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mlock -c 16384 -b 1024 -ub 1024 -np 1 --jinja --host 127.0.0.1 --port 18090 > $D/s.log 2>&1 & P=$!
  U=http://127.0.0.1:18090; ok=0; for i in $(seq 500); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $U/health)" = 200 ] && { ok=1; break; }; kill -0 $P 2>/dev/null || break; sleep 1; done
  if [ $ok = 1 ]; then timeout -s KILL 600 python3 a64fx/tools/draft-chat.py speed $U "server, no drafts" x; else echo "== server not ready"; grep -vE "print_info|kv " $D/s.log | tail -n 15 | cut -c1-200 | sed 's/^/   /'; fi
  stop_srun $P; rm -rf $D ;;
dsM6|dsM7|dsM8|dsM9)
  # dsM8: 2 nodes, the MTP runs that dsM6 lost to the memory limit (second node: 20 layers, head and drafter), first node with 21 or 22 layers, and none at cut 21    ~25 min
  # Mistral 5 Nano with its MTP head, the prompts of the Muse and Qwen4 draft tests (asked for by the user on 12-27). dsM6: the nine greedy ones of draft-chat.py, 400 tokens;
  # dsM7: length-chat.py, code at 512 .. 65536, edit and prose at 2048 / 8192 / 32768, 256 tokens. The server writes the prompts in the chat template (and answers the ten prompts
  # without drafts in dsM6), then pipe-node: 4 nodes without and with drafts, then two pairs of 2 nodes at a time, one without, one with. Speed up to the end of the
  # answer (ANSWER). The head drafts one token ahead per result; no drafts in the pipeline server for this model yet          dsM6 ~40 min, dsM7 ~65 min
  MD=$HOME/models/nemochonk; MM=$MD/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf; MH=$MD/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf; [ -s $MM ] && [ -s $MH ] || { echo "model missing"; exit 0; }
  D=$HOME/dsm6-$$; mkdir -p $D/p; HL=($(scontrol show hostnames "$SLURM_JOB_NODELIST")); H=$(IFS=,; echo "${HL[*]}"); echo "   hosts $H"; U=http://127.0.0.1:18090; export CHAT_KW='{ "reasoning_effort": "low" }'
  A="-m $MM -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mlock -c 16384 -b 1024 -ub 1024 -np 1 --jinja --host 127.0.0.1 --port 18090"
  NN=4; CT=10,20,30; [ "$PART" = dsM8 ] && { NN=2; CT=21; }; [ "$PART" = dsM9 ] && { NN=3; CT=14,28; }   # dsM9: 3 nodes, as 2 are too tight; ~20 min
  srun --overlap -K -N $NN --ntasks-per-node=1 -c 48 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_CUTS=$CT $B/bin/llama-server $A > $D/s.log 2>&1 & P=$!
  ok=0; for i in $(seq 500); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $U/health)" = 200 ] && { ok=1; break; }; kill -0 $P 2>/dev/null || break; sleep 1; done
  [ $ok = 1 ] || { echo "== server not ready"; grep -vE "print_info|kv " $D/s.log | tail -n 15 | cut -c1-200 | sed 's/^/   /'; stop_srun $P; exit 0; }
  if [ "$PART" != dsM7 ]; then N=400; DUMP=$D/p python3 a64fx/tools/draft-chat.py speed $U x x; echo "== server, $NN nodes"; timeout -s KILL 900 python3 a64fx/tools/draft-chat.py speed $U "server, no drafts" x
  else N=256; DUMP=$D/p python3 a64fx/tools/length-chat.py $U x 512,2048,4096,8192,16384,32768,65536 $N 2048,8192,32768; fi
  stop_srun $P; ls $D/p | wc -l
  one() { local lab=$1 hosts=$2 cuts=$3 port=$4 f=$5 o=$6; shift 6; local n=$(echo $hosts | tr ',' '\n' | wc -l)
    srun --overlap -K1 -N $n -w $hosts --ntasks-per-node=1 -c 48 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$hosts PIPE_PORT=$port PIPE_HASH=0 PIPE_SEQS=1 PIPE_SPECIAL=1 "$@" timeout -s KILL 700 $B/pipe-node $MM $cuts 0 $N 48 1024 $f > $o.o 2> $o.e; local rc=$?
    printf "   %-16s %-14s " "$lab" "$(basename $f .txt)"; grep -m1 ANSWER $o.o | sed 's/^.*ANSWER //' | grep . || { echo "failed, exit $rc"; grep -E "assert|ASSERT|bort|rror|fail|missing|illed|what\(\)" $o.e | cut -c1-200 | head -n 6 | sed 's/^/      /'; }
    [ -e $D/mem-$n ] || { touch $D/mem-$n; grep -h "MEM stage" $o.e | cut -c1-90 | sort | sed 's/^/      /'; }; }
  SP="PIPE_SPEC=1 PIPE_MTP=$MH"
  if [ "$PART" = dsM9 ]; then for f in $D/p/*.txt; do one "3 nodes" $H 14,28 29400 $f $D/a; one "3 nodes, MTP" $H 14,28 29400 $f $D/a $SP; done; rm -rf $D; exit 0; fi
  if [ "$PART" = dsM8 ]; then for f in $D/p/*.txt; do one "2 nodes, cut 21" $H 21 29400 $f $D/a; for c in 21 22; do one "2, MTP, cut $c" $H $c 29400 $f $D/a $SP; [ $f = $D/p/C_code.txt ] && grep -h "MEM stage" $D/a.e | cut -c1-90 | sort | sed 's/^/      /'; done; done; rm -rf $D; exit 0; fi
  for f in $D/p/*.txt; do one "4 nodes" $H 10,20,30 29400 $f $D/a; one "4 nodes, MTP" $H 10,20,30 29400 $f $D/a $SP; done
  H1=${HL[0]},${HL[1]}; H2=${HL[2]},${HL[3]}
  for f in $D/p/*.txt; do one "2 nodes" $H1 20 29410 $f $D/b > $D/b.t & Q=$!; one "2 nodes, MTP" $H2 20 29420 $f $D/c $SP > $D/c.t & R=$!; wait $Q $R; cat $D/b.t $D/c.t; done
  rm -rf $D ;;
dsD16)
  # DeepSeek V4.1 Flash on 14 nodes with DSpark, as p059 plus the four small changes, matrices cut evenly, up tiles during the wait (p059: 50 tok/s at 2k, 20.6 without
  # drafts, chat 42-57): 2k of text, then chat through llama-server                                                                       ~25 min
  MM=$(ls $HOME/models/deepseek41/*-00001-of-00008.gguf 2>/dev/null | head -n 1); [ -s "$MM" ] || { echo "no DeepSeek file"; exit 0; }
  D=$HOME/dsd16-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}; echo "   hosts $H"; CUTS=3,6,9,12,15,18,21,24,27,30,33,36,39
  cat docs/*.md docs/*/*.md README.md src/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
  printf '#!/bin/bash\ncase $SLURM_PROCID in 0|4) mkdir -p "$DS_STAGE" 2>/dev/null; export LLAMA_STAGE_DIR=$DS_STAGE;; *) unset LLAMA_STAGE_DIR;; esac\nexec "$@"\n' > $D/w.sh; chmod +x $D/w.sh; export DS_STAGE=$SD
  one() { local lab=$1 np=$2 g=$3; shift 3; local t=$SECONDS
    srun -K1 -N 14 --ntasks-per-node=1 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_SEQS=1 "$@" timeout -s KILL 1200 $D/w.sh $B/pipe-node $MM $CUTS $np $g 48 1024 $D/p.txt > $D/o 2> $D/e; local rc=$?
    echo "== $lab: exit $rc, $((SECONDS - t)) s in all; $(grep -m1 RESULT $D/o | sed 's/^.*groups: //' | cut -c1-200)"
    grep -hE "STAGE [0-9]" $D/e | sed 's/^ *[0-9]*: /      /' | cut -c1-110 | sort -V
    [ $rc = 0 ] || grep -E "assert|ASSERT|bort|rror|fail|missing|what\(\)|illed" $D/e | grep -v "slurmstepd" | cut -c1-220 | head -n 14 | sed 's/^/      /'; }
  prof() { for g in "$@"; do echo "   -- stage $g"; grep "^ *$g: " $D/e | sed 's/^ *[0-9]*: //' | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{for(k=1;k<=n;k++) if (k==1||k==n){c=split(b[k],L,"\n"); for(j=1;j<=c&&j<=44;j++) if(L[j]!="") print "   " substr(L[j],1,150)}}'; done; }
  DR=$HOME/models/deepseek41/dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf; [ -s "$DR" ] || { echo "no drafter"; exit 0; }
  spec() { local lab=$1 np=$2 g=$3 rd=$4; shift 4; one "$lab" $np $g PIPE_SPEC=1 PIPE_DSPARK=$DR LLAMA_PIPE_FEATS=37,38 PIPE_ROUNDS=$rd "$@"
    grep -hE "^ *0: (ROUND|DECODE|SPEC )" $D/o | sed 's/^ *0: /   /'; grep -hE "DSPARK|MEM stage 13" $D/e | sed 's/^ *[0-9]*: /   /' | cut -c1-160
    grep -hoE "SPEC_TOK[0-9]* 0 .*" $D/o | awk '{r=$1; sub("SPEC_TOK","",r); if (r=="") r=0; t[r","$3]=$4; if (r+0>m) m=r+0; if ($3+0>n) n=$3+0} END{for(k=1;k<=m;k++){d=0; f=-1; for(i=-1;i<=n;i++) if (t[k","i]!=t["0,"i]) {d++; if (f<0) f=i} printf "   round %d against round 0: %d tokens differ, first at %d\n", k, d, f}}'; }
  spec "2k, DSpark" 2048 256 0,5:3:0:256,0,5:3:0:256 PIPE_LOG=2
  for g in $(seq 0 13); do grep "DSTEP stage $g seq" $D/e | sed 's/^.*step //' | awk -v g=$g '{gsub(":","",$1); if ($1+0>=8) {n++; p+=$3; c+=$5; o+=$7}} END{if(n) printf "   stage %2d: %d steps, prepare %.3f compute %.3f out %.3f ms\n", g, n, p/n, c/n, o/n}'; done
  A="-m $MM -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mmap -c 16384 -b 256 -ub 256 -np 1 --jinja --host 127.0.0.1 --port 18090"
  srun --overlap -K -N 14 --ntasks-per-node=1 -c 48 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_CUTS=$CUTS PIPE_DSPARK=$DR $D/w.sh $B/bin/llama-server $A > $D/s.log 2>&1 & P=$!
  ok=0; for i in $(seq 700); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:18090/health)" = 200 ] && { ok=1; break; }; kill -0 $P 2>/dev/null || break; sleep 1; done
  if [ $ok = 1 ]; then for q in "What is the capital of Japan, and what is it known for? Answer in two sentences." "Write a Python function that returns the n-th Fibonacci number." "Explain in one paragraph why the sky is blue." "Summarize the following text in three sentences. $(head -c 24000 $D/p.txt)"; do
    curl --noproxy '*' -s -m 400 http://127.0.0.1:18090/v1/chat/completions -H 'Content-Type: application/json' -d "$(python3 -c 'import json,sys; print(json.dumps(dict(messages=[dict(role="user",content=sys.argv[1])],max_tokens=300,temperature=0)))' "$q")" | python3 -c "
import json,sys; j=json.load(sys.stdin); m=j['choices'][0]['message']; t=j.get('timings',{}); print('== chat: %.0f prompt tok/s, %.1f tok/s, %d tokens' % (t.get('prompt_per_second',0), t.get('predicted_per_second',0), t.get('predicted_n',0))); print('   thinks:', (m.get('reasoning_content') or '')[:300].replace('\n',' ')); print('   answers:', (m.get('content') or '')[:500].replace('\n',' '))"; done
  else echo "== server not ready"; grep -vE "print_info|kv " $D/s.log | tail -n 15 | cut -c1-200 | sed 's/^/   /'; fi
  stop_srun $P; grep -h "drafter:" $D/s.log | sed 's/^.*pipeline: /   /'; rm -rf $D ;;
dsD13)
  # DeepSeek V4.1 Flash on 14 nodes with DSpark, one thread pool kept, shared input rows, fused gate + up (p058: 46 tok/s at 2k, 18.9 without
  # drafts, chat 40-53): 2k of text, then chat through llama-server                                                                       ~25 min
  MM=$(ls $HOME/models/deepseek41/*-00001-of-00008.gguf 2>/dev/null | head -n 1); [ -s "$MM" ] || { echo "no DeepSeek file"; exit 0; }
  D=$HOME/dsd13-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}; echo "   hosts $H"; CUTS=3,6,9,12,15,18,21,24,27,30,33,36,39
  cat docs/*.md docs/*/*.md README.md src/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
  printf '#!/bin/bash\ncase $SLURM_PROCID in 0|4) mkdir -p "$DS_STAGE" 2>/dev/null; export LLAMA_STAGE_DIR=$DS_STAGE;; *) unset LLAMA_STAGE_DIR;; esac\nexec "$@"\n' > $D/w.sh; chmod +x $D/w.sh; export DS_STAGE=$SD
  one() { local lab=$1 np=$2 g=$3; shift 3; local t=$SECONDS
    srun -K1 -N 14 --ntasks-per-node=1 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_SEQS=1 "$@" timeout -s KILL 1200 $D/w.sh $B/pipe-node $MM $CUTS $np $g 48 1024 $D/p.txt > $D/o 2> $D/e; local rc=$?
    echo "== $lab: exit $rc, $((SECONDS - t)) s in all; $(grep -m1 RESULT $D/o | sed 's/^.*groups: //' | cut -c1-200)"
    grep -hE "STAGE [0-9]" $D/e | sed 's/^ *[0-9]*: /      /' | cut -c1-110 | sort -V
    [ $rc = 0 ] || grep -E "assert|ASSERT|bort|rror|fail|missing|what\(\)|illed" $D/e | grep -v "slurmstepd" | cut -c1-220 | head -n 14 | sed 's/^/      /'; }
  prof() { for g in "$@"; do echo "   -- stage $g"; grep "^ *$g: " $D/e | sed 's/^ *[0-9]*: //' | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{for(k=1;k<=n;k++) if (k==1||k==n){c=split(b[k],L,"\n"); for(j=1;j<=c&&j<=44;j++) if(L[j]!="") print "   " substr(L[j],1,150)}}'; done; }
  DR=$HOME/models/deepseek41/dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf; [ -s "$DR" ] || { echo "no drafter"; exit 0; }
  spec() { local lab=$1 np=$2 g=$3 rd=$4; shift 4; one "$lab" $np $g PIPE_SPEC=1 PIPE_DSPARK=$DR LLAMA_PIPE_FEATS=37,38 PIPE_ROUNDS=$rd "$@"
    grep -hE "^ *0: (ROUND|DECODE|SPEC )" $D/o | sed 's/^ *0: /   /'; grep -hE "DSPARK|MEM stage 13" $D/e | sed 's/^ *[0-9]*: /   /' | cut -c1-160
    grep -hoE "SPEC_TOK[0-9]* 0 .*" $D/o | awk '{r=$1; sub("SPEC_TOK","",r); if (r=="") r=0; t[r","$3]=$4; if (r+0>m) m=r+0; if ($3+0>n) n=$3+0} END{for(k=1;k<=m;k++){d=0; f=-1; for(i=-1;i<=n;i++) if (t[k","i]!=t["0,"i]) {d++; if (f<0) f=i} printf "   round %d against round 0: %d tokens differ, first at %d\n", k, d, f}}'; }
  spec "2k, DSpark" 2048 256 0,5:3:0:256,0,5:3:0:256 PIPE_LOG=2
  for g in $(seq 0 13); do grep "DSTEP stage $g seq" $D/e | sed 's/^.*step //' | awk -v g=$g '{gsub(":","",$1); if ($1+0>=8) {n++; p+=$3; c+=$5; o+=$7}} END{if(n) printf "   stage %2d: %d steps, prepare %.3f compute %.3f out %.3f ms\n", g, n, p/n, c/n, o/n}'; done
  A="-m $MM -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mmap -c 16384 -b 256 -ub 256 -np 1 --jinja --host 127.0.0.1 --port 18090"
  srun --overlap -K -N 14 --ntasks-per-node=1 -c 48 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_CUTS=$CUTS PIPE_DSPARK=$DR $D/w.sh $B/bin/llama-server $A > $D/s.log 2>&1 & P=$!
  ok=0; for i in $(seq 700); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:18090/health)" = 200 ] && { ok=1; break; }; kill -0 $P 2>/dev/null || break; sleep 1; done
  if [ $ok = 1 ]; then for q in "What is the capital of Japan, and what is it known for? Answer in two sentences." "Write a Python function that returns the n-th Fibonacci number." "Explain in one paragraph why the sky is blue." "Summarize the following text in three sentences. $(head -c 24000 $D/p.txt)"; do
    curl --noproxy '*' -s -m 400 http://127.0.0.1:18090/v1/chat/completions -H 'Content-Type: application/json' -d "$(python3 -c 'import json,sys; print(json.dumps(dict(messages=[dict(role="user",content=sys.argv[1])],max_tokens=300,temperature=0)))' "$q")" | python3 -c "
import json,sys; j=json.load(sys.stdin); m=j['choices'][0]['message']; t=j.get('timings',{}); print('== chat: %.0f prompt tok/s, %.1f tok/s, %d tokens' % (t.get('prompt_per_second',0), t.get('predicted_per_second',0), t.get('predicted_n',0))); print('   thinks:', (m.get('reasoning_content') or '')[:300].replace('\n',' ')); print('   answers:', (m.get('content') or '')[:500].replace('\n',' '))"; done
  else echo "== server not ready"; grep -vE "print_info|kv " $D/s.log | tail -n 15 | cut -c1-200 | sed 's/^/   /'; fi
  stop_srun $P; grep -h "drafter:" $D/s.log | sed 's/^.*pipeline: /   /'; rm -rf $D ;;
dsD8)
  # DeepSeek V4.1 Flash on 14 nodes with DSpark, second round (p057: 47.7 tok/s at 2k, 32.0 at 32k; prefill 126 -> 506 with chunks of 256):
  # faster drafter steps, prompt chunks 128 / 256 / 512 at 2k and 32k, then chat through llama-server with drafts                    ~30 min
  MM=$(ls $HOME/models/deepseek41/*-00001-of-00008.gguf 2>/dev/null | head -n 1); [ -s "$MM" ] || { echo "no DeepSeek file"; exit 0; }
  D=$HOME/dsd8-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}; echo "   hosts $H"; CUTS=3,6,9,12,15,18,21,24,27,30,33,36,39
  cat docs/*.md docs/*/*.md README.md src/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
  printf '#!/bin/bash\ncase $SLURM_PROCID in 0|4) mkdir -p "$DS_STAGE" 2>/dev/null; export LLAMA_STAGE_DIR=$DS_STAGE;; *) unset LLAMA_STAGE_DIR;; esac\nexec "$@"\n' > $D/w.sh; chmod +x $D/w.sh; export DS_STAGE=$SD
  one() { local lab=$1 np=$2 g=$3; shift 3; local t=$SECONDS
    srun -K1 -N 14 --ntasks-per-node=1 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_SEQS=1 "$@" timeout -s KILL 1200 $D/w.sh $B/pipe-node $MM $CUTS $np $g 48 1024 $D/p.txt > $D/o 2> $D/e; local rc=$?
    echo "== $lab: exit $rc, $((SECONDS - t)) s in all; $(grep -m1 RESULT $D/o | sed 's/^.*groups: //' | cut -c1-200)"
    grep -hE "STAGE [0-9]" $D/e | sed 's/^ *[0-9]*: /      /' | cut -c1-110 | sort -V
    [ $rc = 0 ] || grep -E "assert|ASSERT|bort|rror|fail|missing|what\(\)|illed" $D/e | grep -v "slurmstepd" | cut -c1-220 | head -n 14 | sed 's/^/      /'; }
  prof() { for g in "$@"; do echo "   -- stage $g"; grep "^ *$g: " $D/e | sed 's/^ *[0-9]*: //' | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{for(k=1;k<=n;k++) if (k==1||k==n){c=split(b[k],L,"\n"); for(j=1;j<=c&&j<=44;j++) if(L[j]!="") print "   " substr(L[j],1,150)}}'; done; }
  DR=$HOME/models/deepseek41/dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf; [ -s "$DR" ] || { echo "no drafter"; exit 0; }
  spec() { local lab=$1 np=$2 g=$3 rd=$4; shift 4; one "$lab" $np $g PIPE_SPEC=1 PIPE_DSPARK=$DR LLAMA_PIPE_FEATS=37,38 PIPE_ROUNDS=$rd "$@"
    grep -hE "^ *0: (ROUND|DECODE|SPEC )" $D/o | sed 's/^ *0: /   /'; grep -hE "DSPARK|MEM stage 13" $D/e | sed 's/^ *[0-9]*: /   /' | cut -c1-160
    grep -hoE "SPEC_TOK[0-9]* 0 .*" $D/o | awk '{r=$1; sub("SPEC_TOK","",r); if (r=="") r=0; t[r","$3]=$4; if (r+0>m) m=r+0; if ($3+0>n) n=$3+0} END{for(k=1;k<=m;k++){d=0; f=-1; for(i=-1;i<=n;i++) if (t[k","i]!=t["0,"i]) {d++; if (f<0) f=i} printf "   round %d against round 0: %d tokens differ, first at %d\n", k, d, f}}'; }
  spec "2k, DSpark" 2048 256 0,5:3:0:256,5:3:0:128,5:2:0:256,5:3:0.3:256 PIPE_LOG=2
  for g in $(seq 0 13); do grep "DSTEP stage $g seq" $D/e | sed 's/^.*step //' | awk -v g=$g '{gsub(":","",$1); if ($1+0>=8) {n++; p+=$3; c+=$5; o+=$7}} END{if(n) printf "   stage %2d: %d steps, prepare %.3f compute %.3f out %.3f ms\n", g, n, p/n, c/n, o/n}'; done
  spec "32k, DSpark" 32768 200 5:3:0:256,5:3:0:512
  A="-m $MM -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mmap -c 16384 -b 256 -ub 256 -np 1 --jinja --host 127.0.0.1 --port 18090"
  srun --overlap -K -N 14 --ntasks-per-node=1 -c 48 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_CUTS=$CUTS PIPE_DSPARK=$DR $D/w.sh $B/bin/llama-server $A > $D/s.log 2>&1 & P=$!
  ok=0; for i in $(seq 700); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:18090/health)" = 200 ] && { ok=1; break; }; kill -0 $P 2>/dev/null || break; sleep 1; done
  if [ $ok = 1 ]; then for q in "What is the capital of Japan, and what is it known for? Answer in two sentences." "Write a Python function that returns the n-th Fibonacci number." "Explain in one paragraph why the sky is blue." "Summarize the following text in three sentences. $(head -c 24000 $D/p.txt)"; do
    curl --noproxy '*' -s -m 400 http://127.0.0.1:18090/v1/chat/completions -H 'Content-Type: application/json' -d "$(python3 -c 'import json,sys; print(json.dumps(dict(messages=[dict(role="user",content=sys.argv[1])],max_tokens=300,temperature=0)))' "$q")" | python3 -c "
import json,sys; j=json.load(sys.stdin); m=j['choices'][0]['message']; t=j.get('timings',{}); print('== chat: %.0f prompt tok/s, %.1f tok/s, %d tokens' % (t.get('prompt_per_second',0), t.get('predicted_per_second',0), t.get('predicted_n',0))); print('   thinks:', (m.get('reasoning_content') or '')[:300].replace('\n',' ')); print('   answers:', (m.get('content') or '')[:500].replace('\n',' '))"; done
  else echo "== server not ready"; grep -vE "print_info|kv " $D/s.log | tail -n 15 | cut -c1-200 | sed 's/^/   /'; fi
  stop_srun $P; grep -h "drafter:" $D/s.log | sed 's/^.*pipeline: /   /'; rm -rf $D ;;
dsD7)
  # DeepSeek V4.1 Flash on 14 nodes with its DSpark block drafter on the last stage (p056 without: 18.7 tok/s, prefill 148 at 2k): several
  # settings in one load (PIPE_ROUNDS drafts:keep:pmin:chunk), one user, 2k of text; the tokens must be the same in every round     ~25 min
  MM=$(ls $HOME/models/deepseek41/*-00001-of-00008.gguf 2>/dev/null | head -n 1); [ -s "$MM" ] || { echo "no DeepSeek file"; exit 0; }
  D=$HOME/dsd7-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}; echo "   hosts $H"; CUTS=3,6,9,12,15,18,21,24,27,30,33,36,39
  cat docs/*.md docs/*/*.md README.md src/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
  printf '#!/bin/bash\ncase $SLURM_PROCID in 0|4) mkdir -p "$DS_STAGE" 2>/dev/null; export LLAMA_STAGE_DIR=$DS_STAGE;; *) unset LLAMA_STAGE_DIR;; esac\nexec "$@"\n' > $D/w.sh; chmod +x $D/w.sh; export DS_STAGE=$SD
  one() { local lab=$1 np=$2 g=$3; shift 3; local t=$SECONDS
    srun -K1 -N 14 --ntasks-per-node=1 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_SEQS=1 "$@" timeout -s KILL 1200 $D/w.sh $B/pipe-node $MM $CUTS $np $g 48 1024 $D/p.txt > $D/o 2> $D/e; local rc=$?
    echo "== $lab: exit $rc, $((SECONDS - t)) s in all; $(grep -m1 RESULT $D/o | sed 's/^.*groups: //' | cut -c1-200)"
    grep -hE "STAGE [0-9]" $D/e | sed 's/^ *[0-9]*: /      /' | cut -c1-110 | sort -V
    [ $rc = 0 ] || grep -E "assert|ASSERT|bort|rror|fail|missing|what\(\)|illed" $D/e | grep -v "slurmstepd" | cut -c1-220 | head -n 14 | sed 's/^/      /'; }
  prof() { for g in "$@"; do echo "   -- stage $g"; grep "^ *$g: " $D/e | sed 's/^ *[0-9]*: //' | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{for(k=1;k<=n;k++) if (k==1||k==n){c=split(b[k],L,"\n"); for(j=1;j<=c&&j<=44;j++) if(L[j]!="") print "   " substr(L[j],1,150)}}'; done; }
  DR=$HOME/models/deepseek41/dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf; [ -s "$DR" ] || { echo "no drafter"; exit 0; }
  spec() { local lab=$1 np=$2 g=$3 rd=$4; shift 4; one "$lab" $np $g PIPE_SPEC=1 PIPE_DSPARK=$DR LLAMA_PIPE_FEATS=37,38 PIPE_ROUNDS=$rd "$@"
    grep -hE "^ *0: (ROUND|DECODE|SPEC )" $D/o | sed 's/^ *0: /   /'; grep -hE "DSPARK|MEM stage 13" $D/e | sed 's/^ *[0-9]*: /   /' | cut -c1-160
    grep -hoE "SPEC_TOK[0-9]* 0 .*" $D/o | awk '{r=$1; sub("SPEC_TOK","",r); if (r=="") r=0; t[r","$3]=$4; if (r+0>m) m=r+0; if ($3+0>n) n=$3+0} END{for(k=1;k<=m;k++){d=0; f=-1; for(i=-1;i<=n;i++) if (t[k","i]!=t["0,"i]) {d++; if (f<0) f=i} printf "   round %d against round 0: %d tokens differ, first at %d\n", k, d, f}}'; }
  spec "2k, DSpark" 2048 256 0,5:99:0.3,5:99:0.6,5:3,5:1,3,0:99:0:512,5:99:0:256
  one "32k, one user, DSpark" 32768 200 PIPE_SPEC=1 PIPE_DSPARK=$DR LLAMA_PIPE_FEATS=37,38; grep -hE "^ *0: (DECODE|SPEC )" $D/o | sed 's/^ *0: /   /'; grep -hE "DSPARK" $D/e | cut -c1-160
  one "2k, DSpark, op profile" 1024 100 PIPE_SPEC=1 PIPE_DSPARK=$DR LLAMA_PIPE_FEATS=37,38 GGML_OP_PROF=2; grep -hE "^ *0: (DECODE|SPEC )" $D/o | sed 's/^ *0: /   /'; prof 13 | tail -n 70
  rm -rf $D ;;
dsD6)
  # DeepSeek V4.1 Flash (292B, native mxfp4 experts), first runs: 14 nodes, 3 layers each (the last stage 1); one user at 2k, op profiles
  # of three kinds of stage, 32k, then a chat through llama-server. The n-gram table (110 GB) goes to the NVMe of the two stages
  # whose layers read it (layers 1 and 14: stages 0 and 4)                                                                ~45 min
  MM=$(ls $HOME/models/deepseek41/*-00001-of-00008.gguf 2>/dev/null | head -n 1); [ -s "$MM" ] || { echo "no DeepSeek file"; exit 0; }
  D=$HOME/dsd6-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}; echo "   hosts $H"; CUTS=3,6,9,12,15,18,21,24,27,30,33,36,39
  cat docs/*.md docs/*/*.md README.md src/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
  printf '#!/bin/bash\ncase $SLURM_PROCID in 0|4) mkdir -p "$DS_STAGE" 2>/dev/null; export LLAMA_STAGE_DIR=$DS_STAGE;; *) unset LLAMA_STAGE_DIR;; esac\nexec "$@"\n' > $D/w.sh; chmod +x $D/w.sh; export DS_STAGE=$SD
  one() { local lab=$1 np=$2 g=$3; shift 3; local t=$SECONDS
    srun -K1 -N 14 --ntasks-per-node=1 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_SEQS=1 "$@" timeout -s KILL 1200 $D/w.sh $B/pipe-node $MM $CUTS $np $g 48 1024 $D/p.txt > $D/o 2> $D/e; local rc=$?
    echo "== $lab: exit $rc, $((SECONDS - t)) s in all; $(grep -m1 RESULT $D/o | sed 's/^.*groups: //' | cut -c1-200)"
    grep -hE "STAGE [0-9]" $D/e | sed 's/^ *[0-9]*: /      /' | cut -c1-110 | sort -V
    [ $rc = 0 ] || grep -E "assert|ASSERT|bort|rror|fail|missing|what\(\)|illed" $D/e | grep -v "slurmstepd" | cut -c1-220 | head -n 14 | sed 's/^/      /'; }
  prof() { for g in "$@"; do echo "   -- stage $g"; grep "^ *$g: " $D/e | sed 's/^ *[0-9]*: //' | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{for(k=1;k<=n;k++) if (k==1||k==n){c=split(b[k],L,"\n"); for(j=1;j<=c&&j<=44;j++) if(L[j]!="") print "   " substr(L[j],1,150)}}'; done; }
  one "2k, one user" 2048 128
  one "2k, 14 users" 2048 64 PIPE_SEQS=14
  A="-m $MM -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mmap -c 16384 -b 1024 -ub 1024 -np 1 --jinja --host 127.0.0.1 --port 18090"
  srun --overlap -K -N 14 --ntasks-per-node=1 -c 48 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_CUTS=$CUTS $D/w.sh $B/bin/llama-server $A > $D/s.log 2>&1 & P=$!
  ok=0; for i in $(seq 700); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:18090/health)" = 200 ] && { ok=1; break; }; kill -0 $P 2>/dev/null || break; sleep 1; done
  if [ $ok = 1 ]; then for q in "What is the capital of Japan, and what is it known for? Answer in two sentences." "Write a Python function that returns the n-th Fibonacci number."; do
    curl --noproxy '*' -s -m 400 http://127.0.0.1:18090/v1/chat/completions -H 'Content-Type: application/json' -d "$(python3 -c 'import json,sys; print(json.dumps(dict(messages=[dict(role="user",content=sys.argv[1])],max_tokens=300,temperature=0)))' "$q")" | python3 -c "
import json,sys; j=json.load(sys.stdin); m=j['choices'][0]['message']; t=j.get('timings',{}); print('== chat: %.0f prompt tok/s, %.1f tok/s, %d tokens' % (t.get('prompt_per_second',0), t.get('predicted_per_second',0), t.get('predicted_n',0))); print('   thinks:', (m.get('reasoning_content') or '')[:300].replace('\n',' ')); print('   answers:', (m.get('content') or '')[:500].replace('\n',' '))"; done
  else echo "== server not ready"; grep -vE "print_info|kv " $D/s.log | tail -n 15 | cut -c1-200 | sed 's/^/   /'; fi
  stop_srun $P; rm -rf $D ;;
dsD15)
  # DeepSeek V4.1 Flash, 6 layers on two nodes (s010: 8.0-8.2 ms per step): prefetch into the next tile / expert (GGML_SDOT_PFX; int8 tiles: both lines of a
  # block, before only the first), the next matrix at a node's end (GGML_NEXT_PF), two rounds, then the profile with both                       ~25 min
  MM=$(ls $HOME/models/deepseek41/*-00001-of-00008.gguf 2>/dev/null | head -n 1); [ -s "$MM" ] || { echo "no DeepSeek file"; exit 0; }
  D=$HOME/dsd15-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); echo "   hosts $H"
  cat docs/*.md docs/*/*.md README.md src/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
  printf '#!/bin/bash\ncase $SLURM_PROCID in 0) mkdir -p "$DS_STAGE" 2>/dev/null; export LLAMA_STAGE_DIR=$DS_STAGE;; *) unset LLAMA_STAGE_DIR;; esac\nexec "$@"\n' > $D/w.sh; chmod +x $D/w.sh; export DS_STAGE=$SD
  one() { local lab=$1 n=$2 cuts=$3 tr=$4 np=$5 g=$6; shift 6; local t=$SECONDS
    srun -K1 -N $n --ntasks-per-node=1 -l env LLAMA_PIPE_TRUNC=$tr GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_SEQS=1 "$@" timeout -s KILL 900 $D/w.sh $B/pipe-node $MM "$cuts" $np $g 48 1024 $D/p.txt > $D/o 2> $D/e; local rc=$?
    echo "== $lab: exit $rc, $((SECONDS - t)) s in all; $(grep -m1 RESULT $D/o | sed 's/^.*groups: //' | cut -c1-200)"
    grep -hE "STAGE [0-9]" $D/e | sed 's/^ *[0-9]*: /      /' | cut -c1-110 | sort -V
    [ $rc = 0 ] || grep -E "assert|ASSERT|bort|rror|fail|missing|what\(\)|illed" $D/e | grep -v "slurmstepd" | cut -c1-220 | head -n 14 | sed 's/^/      /'; }
  prof() { for g in "$@"; do echo "   -- stage $g"; grep "^ *$g: " $D/e | sed 's/^ *[0-9]*: //' | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{for(k=1;k<=n;k++) if (k==1||k==n){c=split(b[k],L,"\n"); for(j=1;j<=c&&j<=48;j++) if(L[j]!="") print "   " substr(L[j],1,150)}}'; done; }
  hostp() { grep -h "LLAMA_DECODE_PROF" $D/e | sed 's/^ *\([0-9]*\): /   stage \1: /' | cut -c1-330 | sort; }
  pl() { grep -h "GGML_CPU_PLAN_PROF" $D/e | sed 's/^ *\([0-9]*\): /   stage \1: /' | cut -c1-200 | sort; }
  for r in 1 2; do for e in GGML_SDOT_PFX=0 GGML_SDOT_PFX=1 GGML_SDOT_PFX=2 "GGML_SDOT_PFX=2 GGML_NEXT_PF=32"; do one "round $r, $e" 2 3 6 1024 300 LLAMA_N_RS_SEQ=7 $e; done; done
  export GGML_SDOT_PFX=2 GGML_NEXT_PF=32
  one "times around the graph" 2 3 6 1024 300 LLAMA_N_RS_SEQ=7 LLAMA_DECODE_PROF=1 GGML_CPU_PLAN_PROF=1; hostp; pl
  one "decode profile" 2 3 6 1024 200 LLAMA_N_RS_SEQ=7 GGML_OP_PROF=200 GGML_OP_PROF_SKIP=20
  for g in 0 1; do echo "   -- stage $g"; grep "^ *$g: " $D/e | sed 's/^ *[0-9]*: //' | awk '/=== GGML_OP_PROF \(/{b=""} {b=b"\n"$0} END{print b}' | head -n 50 | cut -c1-135 | sed 's/^/   /'; done
  rm -rf $D ;;
dsD14)
  # DeepSeek V4.1 Flash, 6 layers on two nodes (s009: 8.17 / 8.32 ms per step): long f32 rows split over K (GGML_F32GEMV_SPLITK=0: as before), 512
  # gathered keys converted by all threads, rope table reused for the way back, batch plan found by graph uid                            ~20 min
  MM=$(ls $HOME/models/deepseek41/*-00001-of-00008.gguf 2>/dev/null | head -n 1); [ -s "$MM" ] || { echo "no DeepSeek file"; exit 0; }
  D=$HOME/dsd14-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); echo "   hosts $H"
  cat docs/*.md docs/*/*.md README.md src/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
  printf '#!/bin/bash\ncase $SLURM_PROCID in 0) mkdir -p "$DS_STAGE" 2>/dev/null; export LLAMA_STAGE_DIR=$DS_STAGE;; *) unset LLAMA_STAGE_DIR;; esac\nexec "$@"\n' > $D/w.sh; chmod +x $D/w.sh; export DS_STAGE=$SD
  one() { local lab=$1 n=$2 cuts=$3 tr=$4 np=$5 g=$6; shift 6; local t=$SECONDS
    srun -K1 -N $n --ntasks-per-node=1 -l env LLAMA_PIPE_TRUNC=$tr GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_SEQS=1 "$@" timeout -s KILL 900 $D/w.sh $B/pipe-node $MM "$cuts" $np $g 48 1024 $D/p.txt > $D/o 2> $D/e; local rc=$?
    echo "== $lab: exit $rc, $((SECONDS - t)) s in all; $(grep -m1 RESULT $D/o | sed 's/^.*groups: //' | cut -c1-200)"
    grep -hE "STAGE [0-9]" $D/e | sed 's/^ *[0-9]*: /      /' | cut -c1-110 | sort -V
    [ $rc = 0 ] || grep -E "assert|ASSERT|bort|rror|fail|missing|what\(\)|illed" $D/e | grep -v "slurmstepd" | cut -c1-220 | head -n 14 | sed 's/^/      /'; }
  prof() { for g in "$@"; do echo "   -- stage $g"; grep "^ *$g: " $D/e | sed 's/^ *[0-9]*: //' | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{for(k=1;k<=n;k++) if (k==1||k==n){c=split(b[k],L,"\n"); for(j=1;j<=c&&j<=48;j++) if(L[j]!="") print "   " substr(L[j],1,150)}}'; done; }
  hostp() { grep -h "LLAMA_DECODE_PROF" $D/e | sed 's/^ *\([0-9]*\): /   stage \1: /' | cut -c1-330 | sort; }
  pl() { grep -h "GGML_CPU_PLAN_PROF" $D/e | sed 's/^ *\([0-9]*\): /   stage \1: /' | cut -c1-200 | sort; }
  for r in 1 2; do
    one "round $r, new" 2 3 6 1024 300 LLAMA_N_RS_SEQ=7
    one "round $r, GGML_F32GEMV_SPLITK=0" 2 3 6 1024 300 LLAMA_N_RS_SEQ=7 GGML_F32GEMV_SPLITK=0
  done
  one "times around the graph" 2 3 6 1024 300 LLAMA_N_RS_SEQ=7 LLAMA_DECODE_PROF=1 GGML_CPU_PLAN_PROF=1; hostp; pl
  one "decode profile" 2 3 6 1024 200 LLAMA_N_RS_SEQ=7 GGML_OP_PROF=200 GGML_OP_PROF_SKIP=20
  for g in 0 1; do echo "   -- stage $g"; grep "^ *$g: " $D/e | sed 's/^ *[0-9]*: //' | awk '/=== GGML_OP_PROF \(/{b=""} {b=b"\n"$0} END{print b}' | head -n 50 | cut -c1-135 | sed 's/^/   /'; done
  one "one step node by node" 2 3 6 1024 100 LLAMA_N_RS_SEQ=7 GGML_NODE_TRACE=40 GGML_NODE_TRACE_MIN=100
  for g in 0 1; do echo "   -- stage $g"; grep "^ *$g: " $D/e | sed 's/^ *[0-9]*: //' | awk '/=== GGML_NODE_TRACE/{f=1} f' | head -n 640 | cut -c1-120 | sed 's/^/   /'; done
  rm -rf $D ;;
dsD12)
  # DeepSeek V4.1 Flash, 6 layers on two nodes: s008 found that every step made a new thread pool (100 us) and with it new shared input rows (170 us in
  # the first matrix). Now the pool is kept; as before with GGML_POOL_KEEP=0, and without shared rows                                      ~25 min
  MM=$(ls $HOME/models/deepseek41/*-00001-of-00008.gguf 2>/dev/null | head -n 1); [ -s "$MM" ] || { echo "no DeepSeek file"; exit 0; }
  D=$HOME/dsd12-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); echo "   hosts $H"
  cat docs/*.md docs/*/*.md README.md src/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
  printf '#!/bin/bash\ncase $SLURM_PROCID in 0) mkdir -p "$DS_STAGE" 2>/dev/null; export LLAMA_STAGE_DIR=$DS_STAGE;; *) unset LLAMA_STAGE_DIR;; esac\nexec "$@"\n' > $D/w.sh; chmod +x $D/w.sh; export DS_STAGE=$SD
  one() { local lab=$1 n=$2 cuts=$3 tr=$4 np=$5 g=$6; shift 6; local t=$SECONDS
    srun -K1 -N $n --ntasks-per-node=1 -l env LLAMA_PIPE_TRUNC=$tr GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_SEQS=1 "$@" timeout -s KILL 900 $D/w.sh $B/pipe-node $MM "$cuts" $np $g 48 1024 $D/p.txt > $D/o 2> $D/e; local rc=$?
    echo "== $lab: exit $rc, $((SECONDS - t)) s in all; $(grep -m1 RESULT $D/o | sed 's/^.*groups: //' | cut -c1-200)"
    grep -hE "STAGE [0-9]" $D/e | sed 's/^ *[0-9]*: /      /' | cut -c1-110 | sort -V
    [ $rc = 0 ] || grep -E "assert|ASSERT|bort|rror|fail|missing|what\(\)|illed" $D/e | grep -v "slurmstepd" | cut -c1-220 | head -n 14 | sed 's/^/      /'; }
  prof() { for g in "$@"; do echo "   -- stage $g"; grep "^ *$g: " $D/e | sed 's/^ *[0-9]*: //' | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{for(k=1;k<=n;k++) if (k==1||k==n){c=split(b[k],L,"\n"); for(j=1;j<=c&&j<=48;j++) if(L[j]!="") print "   " substr(L[j],1,150)}}'; done; }
  hostp() { grep -h "LLAMA_DECODE_PROF" $D/e | sed 's/^ *\([0-9]*\): /   stage \1: /' | cut -c1-330 | sort; }
  pl() { grep -h "GGML_CPU_PLAN_PROF" $D/e | sed 's/^ *\([0-9]*\): /   stage \1: /' | cut -c1-200 | sort; }
  for r in 1 2; do
    one "round $r, new" 2 3 6 1024 300 LLAMA_N_RS_SEQ=7
    one "round $r, GGML_POOL_KEEP=0" 2 3 6 1024 300 LLAMA_N_RS_SEQ=7 GGML_POOL_KEEP=0
    one "round $r, GGML_SDOT_CMGQ=0" 2 3 6 1024 300 LLAMA_N_RS_SEQ=7 GGML_SDOT_CMGQ=0
  done
  one "times around the graph" 2 3 6 1024 300 LLAMA_N_RS_SEQ=7 LLAMA_DECODE_PROF=1 GGML_CPU_PLAN_PROF=1; hostp; pl
  one "decode profile" 2 3 6 1024 200 LLAMA_N_RS_SEQ=7 GGML_OP_PROF=200 GGML_OP_PROF_SKIP=20
  for g in 0 1; do echo "   -- stage $g"; grep "^ *$g: " $D/e | sed 's/^ *[0-9]*: //' | awk '/=== GGML_OP_PROF \(/{b=""} {b=b"\n"$0} END{print b}' | head -n 50 | cut -c1-135 | sed 's/^/   /'; done
  one "one step node by node" 2 3 6 1024 100 LLAMA_N_RS_SEQ=7 GGML_NODE_TRACE=40 GGML_NODE_TRACE_MIN=100
  for g in 0 1; do echo "   -- stage $g"; grep "^ *$g: " $D/e | sed 's/^ *[0-9]*: //' | awk '/=== GGML_NODE_TRACE/{f=1} f' | head -n 640 | cut -c1-120 | sed 's/^/   /'; done
  rm -rf $D ;;
dsD11)
  # DeepSeek V4.1 Flash, 6 layers on two nodes: s007 lost 0.4 ms with the shared input rows (first matrix of a stage 130 us, not 29). Now without
  # sched_yield in the short waits; with it (GGML_SDOT_YIELD=1024), without shared rows, time into and out of the graph, one step node by node  ~30 min
  MM=$(ls $HOME/models/deepseek41/*-00001-of-00008.gguf 2>/dev/null | head -n 1); [ -s "$MM" ] || { echo "no DeepSeek file"; exit 0; }
  D=$HOME/dsd11-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); echo "   hosts $H"
  cat docs/*.md docs/*/*.md README.md src/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
  printf '#!/bin/bash\ncase $SLURM_PROCID in 0) mkdir -p "$DS_STAGE" 2>/dev/null; export LLAMA_STAGE_DIR=$DS_STAGE;; *) unset LLAMA_STAGE_DIR;; esac\nexec "$@"\n' > $D/w.sh; chmod +x $D/w.sh; export DS_STAGE=$SD
  one() { local lab=$1 n=$2 cuts=$3 tr=$4 np=$5 g=$6; shift 6; local t=$SECONDS
    srun -K1 -N $n --ntasks-per-node=1 -l env LLAMA_PIPE_TRUNC=$tr GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_SEQS=1 "$@" timeout -s KILL 900 $D/w.sh $B/pipe-node $MM "$cuts" $np $g 48 1024 $D/p.txt > $D/o 2> $D/e; local rc=$?
    echo "== $lab: exit $rc, $((SECONDS - t)) s in all; $(grep -m1 RESULT $D/o | sed 's/^.*groups: //' | cut -c1-200)"
    grep -hE "STAGE [0-9]" $D/e | sed 's/^ *[0-9]*: /      /' | cut -c1-110 | sort -V
    [ $rc = 0 ] || grep -E "assert|ASSERT|bort|rror|fail|missing|what\(\)|illed" $D/e | grep -v "slurmstepd" | cut -c1-220 | head -n 14 | sed 's/^/      /'; }
  prof() { for g in "$@"; do echo "   -- stage $g"; grep "^ *$g: " $D/e | sed 's/^ *[0-9]*: //' | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{for(k=1;k<=n;k++) if (k==1||k==n){c=split(b[k],L,"\n"); for(j=1;j<=c&&j<=48;j++) if(L[j]!="") print "   " substr(L[j],1,150)}}'; done; }
  hostp() { grep -h "LLAMA_DECODE_PROF" $D/e | sed 's/^ *\([0-9]*\): /   stage \1: /' | cut -c1-330 | sort; }
  pl() { grep -h "GGML_CPU_PLAN_PROF" $D/e | sed 's/^ *\([0-9]*\): /   stage \1: /' | cut -c1-200 | sort; }
  for r in 1 2; do
    one "round $r, new" 2 3 6 1024 300 LLAMA_N_RS_SEQ=7
    one "round $r, GGML_SDOT_YIELD=1024" 2 3 6 1024 300 LLAMA_N_RS_SEQ=7 GGML_SDOT_YIELD=1024
    one "round $r, GGML_SDOT_CMGQ=0" 2 3 6 1024 300 LLAMA_N_RS_SEQ=7 GGML_SDOT_CMGQ=0
  done
  one "times around the graph" 2 3 6 1024 300 LLAMA_N_RS_SEQ=7 LLAMA_DECODE_PROF=1 GGML_CPU_PLAN_PROF=1; hostp; pl
  one "decode profile" 2 3 6 1024 200 LLAMA_N_RS_SEQ=7 GGML_OP_PROF=200 GGML_OP_PROF_SKIP=20
  for g in 0 1; do echo "   -- stage $g"; grep "^ *$g: " $D/e | sed 's/^ *[0-9]*: //' | awk '/=== GGML_OP_PROF \(/{b=""} {b=b"\n"$0} END{print b}' | head -n 50 | cut -c1-135 | sed 's/^/   /'; done
  one "one step node by node" 2 3 6 1024 100 LLAMA_N_RS_SEQ=7 GGML_NODE_TRACE=40 GGML_NODE_TRACE_MIN=100
  for g in 0 1; do echo "   -- stage $g"; grep "^ *$g: " $D/e | sed 's/^ *[0-9]*: //' | awk '/=== GGML_NODE_TRACE/{f=1} f' | head -n 640 | cut -c1-120 | sed 's/^/   /'; done
  rm -rf $D ;;
dsD10)
  # DeepSeek V4.1 Flash, 6 layers on two nodes: input rows quantized once per CMG, fused int8 gate + up (GGML_SDOT_CMGQ=0: as before), the time
  # outside the graph (LLAMA_DECODE_PROF), profile and one step node by node                                                       ~25 min
  MM=$(ls $HOME/models/deepseek41/*-00001-of-00008.gguf 2>/dev/null | head -n 1); [ -s "$MM" ] || { echo "no DeepSeek file"; exit 0; }
  D=$HOME/dsd10-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); echo "   hosts $H"
  cat docs/*.md docs/*/*.md README.md src/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
  printf '#!/bin/bash\ncase $SLURM_PROCID in 0) mkdir -p "$DS_STAGE" 2>/dev/null; export LLAMA_STAGE_DIR=$DS_STAGE;; *) unset LLAMA_STAGE_DIR;; esac\nexec "$@"\n' > $D/w.sh; chmod +x $D/w.sh; export DS_STAGE=$SD
  one() { local lab=$1 n=$2 cuts=$3 tr=$4 np=$5 g=$6; shift 6; local t=$SECONDS
    srun -K1 -N $n --ntasks-per-node=1 -l env LLAMA_PIPE_TRUNC=$tr GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_SEQS=1 "$@" timeout -s KILL 900 $D/w.sh $B/pipe-node $MM "$cuts" $np $g 48 1024 $D/p.txt > $D/o 2> $D/e; local rc=$?
    echo "== $lab: exit $rc, $((SECONDS - t)) s in all; $(grep -m1 RESULT $D/o | sed 's/^.*groups: //' | cut -c1-200)"
    grep -hE "STAGE [0-9]" $D/e | sed 's/^ *[0-9]*: /      /' | cut -c1-110 | sort -V
    [ $rc = 0 ] || grep -E "assert|ASSERT|bort|rror|fail|missing|what\(\)|illed" $D/e | grep -v "slurmstepd" | cut -c1-220 | head -n 14 | sed 's/^/      /'; }
  prof() { for g in "$@"; do echo "   -- stage $g"; grep "^ *$g: " $D/e | sed 's/^ *[0-9]*: //' | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{for(k=1;k<=n;k++) if (k==1||k==n){c=split(b[k],L,"\n"); for(j=1;j<=c&&j<=48;j++) if(L[j]!="") print "   " substr(L[j],1,150)}}'; done; }
  hostp() { grep -h "LLAMA_DECODE_PROF" $D/e | sed 's/^ *\([0-9]*\): /   stage \1: /' | cut -c1-330 | sort; }
  one "6 layers, 1k" 2 3 6 1024 300 LLAMA_N_RS_SEQ=7 LLAMA_DECODE_PROF=1; hostp
  one "6 layers, 1k, GGML_SDOT_CMGQ=0" 2 3 6 1024 300 LLAMA_N_RS_SEQ=7 LLAMA_DECODE_PROF=1 GGML_SDOT_CMGQ=0; hostp
  one "6 layers, 1k, again" 2 3 6 1024 300 LLAMA_N_RS_SEQ=7
  one "6 layers, 1k, decode profile" 2 3 6 1024 200 LLAMA_N_RS_SEQ=7 GGML_OP_PROF=200 GGML_OP_PROF_SKIP=20
  for g in 0 1; do echo "   -- stage $g"; grep "^ *$g: " $D/e | sed 's/^ *[0-9]*: //' | awk '/=== GGML_OP_PROF \(/{b=""} {b=b"\n"$0} END{print b}' | head -n 50 | cut -c1-135 | sed 's/^/   /'; done
  one "6 layers, 1k, one step node by node" 2 3 6 1024 100 LLAMA_N_RS_SEQ=7 GGML_NODE_TRACE=40 GGML_NODE_TRACE_MIN=100
  for g in 0 1; do echo "   -- stage $g"; grep "^ *$g: " $D/e | sed 's/^ *[0-9]*: //' | awk '/=== GGML_NODE_TRACE/{f=1} f' | head -n 640 | cut -c1-120 | sed 's/^/   /'; done
  rm -rf $D ;;
dsD9)
  # DeepSeek V4.1 Flash, 6 layers on two nodes: where a decode step goes, decode graphs only (OP_PROF_SKIP), one graph node by node, and what the
  # snapshots for taking drafts back cost (LLAMA_N_RS_SEQ=7)                                                                       ~25 min
  MM=$(ls $HOME/models/deepseek41/*-00001-of-00008.gguf 2>/dev/null | head -n 1); [ -s "$MM" ] || { echo "no DeepSeek file"; exit 0; }
  D=$HOME/dsd9-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); echo "   hosts $H"
  cat docs/*.md docs/*/*.md README.md src/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
  printf '#!/bin/bash\ncase $SLURM_PROCID in 0) mkdir -p "$DS_STAGE" 2>/dev/null; export LLAMA_STAGE_DIR=$DS_STAGE;; *) unset LLAMA_STAGE_DIR;; esac\nexec "$@"\n' > $D/w.sh; chmod +x $D/w.sh; export DS_STAGE=$SD
  one() { local lab=$1 n=$2 cuts=$3 tr=$4 np=$5 g=$6; shift 6; local t=$SECONDS
    srun -K1 -N $n --ntasks-per-node=1 -l env LLAMA_PIPE_TRUNC=$tr GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_SEQS=1 "$@" timeout -s KILL 900 $D/w.sh $B/pipe-node $MM "$cuts" $np $g 48 1024 $D/p.txt > $D/o 2> $D/e; local rc=$?
    echo "== $lab: exit $rc, $((SECONDS - t)) s in all; $(grep -m1 RESULT $D/o | sed 's/^.*groups: //' | cut -c1-200)"
    grep -hE "STAGE [0-9]" $D/e | sed 's/^ *[0-9]*: /      /' | cut -c1-110 | sort -V
    [ $rc = 0 ] || grep -E "assert|ASSERT|bort|rror|fail|missing|what\(\)|illed" $D/e | grep -v "slurmstepd" | cut -c1-220 | head -n 14 | sed 's/^/      /'; }
  prof() { for g in "$@"; do echo "   -- stage $g"; grep "^ *$g: " $D/e | sed 's/^ *[0-9]*: //' | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{for(k=1;k<=n;k++) if (k==1||k==n){c=split(b[k],L,"\n"); for(j=1;j<=c&&j<=48;j++) if(L[j]!="") print "   " substr(L[j],1,150)}}'; done; }
  one "6 layers, 1k" 2 3 6 1024 300
  one "6 layers, 1k, snapshots of 7 tokens" 2 3 6 1024 300 LLAMA_N_RS_SEQ=7
  one "6 layers, 1k, decode profile" 2 3 6 1024 200 LLAMA_N_RS_SEQ=7 GGML_OP_PROF=200 GGML_OP_PROF_SKIP=20
  for g in 0 1; do echo "   -- stage $g"; grep "^ *$g: " $D/e | sed 's/^ *[0-9]*: //' | awk '/=== GGML_OP_PROF \(/{b=""} {b=b"\n"$0} END{print b}' | head -n 75 | cut -c1-135 | sed 's/^/   /'; done
  one "6 layers, 1k, one step node by node" 2 3 6 1024 100 LLAMA_N_RS_SEQ=7 GGML_NODE_TRACE=40 GGML_NODE_TRACE_MIN=100
  echo "   -- stage 1"; grep "^ *1: " $D/e | sed 's/^ *[0-9]*: //' | awk '/=== GGML_NODE_TRACE/{f=1} f' | head -n 620 | cut -c1-120 | sed 's/^/   /'
  rm -rf $D ;;
dsD4)
  # DeepSeek V4.1 Flash, the first layers only (LLAMA_PIPE_TRUNC: the text is garbage, the time per layer is real): 3 layers on one node, 6 on
  # two, with the shared-key-head attention and the grouped q8 matrices (s003: 1257 / 149.3 for 3 layers, 854 / 96.1 for 6)             ~30 min
  MM=$(ls $HOME/models/deepseek41/*-00001-of-00008.gguf 2>/dev/null | head -n 1); [ -s "$MM" ] || { echo "no DeepSeek file"; exit 0; }
  D=$HOME/dsd4-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); echo "   hosts $H"
  cat docs/*.md docs/*/*.md README.md src/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
  printf '#!/bin/bash\ncase $SLURM_PROCID in 0) mkdir -p "$DS_STAGE" 2>/dev/null; export LLAMA_STAGE_DIR=$DS_STAGE;; *) unset LLAMA_STAGE_DIR;; esac\nexec "$@"\n' > $D/w.sh; chmod +x $D/w.sh; export DS_STAGE=$SD
  one() { local lab=$1 n=$2 cuts=$3 tr=$4 np=$5 g=$6; shift 6; local t=$SECONDS
    srun -K1 -N $n --ntasks-per-node=1 -l env LLAMA_PIPE_TRUNC=$tr GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_SEQS=1 "$@" timeout -s KILL 900 $D/w.sh $B/pipe-node $MM "$cuts" $np $g 48 1024 $D/p.txt > $D/o 2> $D/e; local rc=$?
    echo "== $lab: exit $rc, $((SECONDS - t)) s in all; $(grep -m1 RESULT $D/o | sed 's/^.*groups: //' | cut -c1-200)"
    grep -hE "STAGE [0-9]" $D/e | sed 's/^ *[0-9]*: /      /' | cut -c1-110 | sort -V
    [ $rc = 0 ] || grep -E "assert|ASSERT|bort|rror|fail|missing|what\(\)|illed" $D/e | grep -v "slurmstepd" | cut -c1-220 | head -n 14 | sed 's/^/      /'; }
  prof() { for g in "$@"; do echo "   -- stage $g"; grep "^ *$g: " $D/e | sed 's/^ *[0-9]*: //' | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{for(k=1;k<=n;k++) if (k==1||k==n){c=split(b[k],L,"\n"); for(j=1;j<=c&&j<=48;j++) if(L[j]!="") print "   " substr(L[j],1,150)}}'; done; }
  echo "== test-fa, one shared key head: $(FA_MQA=1 timeout -s KILL 600 $B/test-fa > $D/t 2>&1; tail -n 1 $D/t), $(grep -c ' OK' $D/t) OK"; grep FAIL $D/t | head -n 5
  for x in 48 96 144 192 256; do for r in 1 2; do printf "   keys per chunk %-4s 1024 queries: " $x; GGML_FA_MQA_KC=$x FA_SPARSE=1 FA_BENCH_SHAPE=512,64,1,1024,3584,48 FA_BENCH_REPS=20 FA_NO_CHECK=1 timeout -s KILL 200 $B/test-fa | grep -o '[0-9.]* us per call'; done; done
  # decode by operation, largest first: a short prompt, many steps
  dprof() { echo "   -- stage $1, decode only"; grep "^ *$1: " $D/e | sed 's/^ *[0-9]*: //' | awk '/=== GGML_OP_PROF/{b=""} {b=b"\n"$0} END{print b}' | grep -vE "T=1024|x1024x|Nq=1024|tok=1024" | head -n 62 | cut -c1-150 | sed 's/^/   /'; }
  one "3 layers, one node, 2k" 1 "" 3 2048 64
  one "6 layers, two nodes, 2k" 2 3 6 2048 64
  one "6 layers, two nodes, 1k, op profile" 2 3 6 1024 400 GGML_OP_PROF=2; dprof 0; dprof 1
  one "6 layers, two nodes, 32k" 2 3 6 32768 200
  rm -rf $D ;;
dsD3)
  # DeepSeek V4.1 Flash, the first layers only (LLAMA_PIPE_TRUNC: the text is garbage, the time per layer is real): 3 layers on one node, 6 on
  # two, with the shared-key-head attention and the grouped q8 matrices (s002: 85.9 / 53.0 tok/s for 3 layers)               ~30 min
  MM=$(ls $HOME/models/deepseek41/*-00001-of-00008.gguf 2>/dev/null | head -n 1); [ -s "$MM" ] || { echo "no DeepSeek file"; exit 0; }
  D=$HOME/dsd3-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); echo "   hosts $H"
  cat docs/*.md docs/*/*.md README.md src/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
  printf '#!/bin/bash\ncase $SLURM_PROCID in 0) mkdir -p "$DS_STAGE" 2>/dev/null; export LLAMA_STAGE_DIR=$DS_STAGE;; *) unset LLAMA_STAGE_DIR;; esac\nexec "$@"\n' > $D/w.sh; chmod +x $D/w.sh; export DS_STAGE=$SD
  one() { local lab=$1 n=$2 cuts=$3 tr=$4 np=$5 g=$6; shift 6; local t=$SECONDS
    srun -K1 -N $n --ntasks-per-node=1 -l env LLAMA_PIPE_TRUNC=$tr GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_SEQS=1 "$@" timeout -s KILL 900 $D/w.sh $B/pipe-node $MM "$cuts" $np $g 48 1024 $D/p.txt > $D/o 2> $D/e; local rc=$?
    echo "== $lab: exit $rc, $((SECONDS - t)) s in all; $(grep -m1 RESULT $D/o | sed 's/^.*groups: //' | cut -c1-200)"
    grep -hE "STAGE [0-9]" $D/e | sed 's/^ *[0-9]*: /      /' | cut -c1-110 | sort -V
    [ $rc = 0 ] || grep -E "assert|ASSERT|bort|rror|fail|missing|what\(\)|illed" $D/e | grep -v "slurmstepd" | cut -c1-220 | head -n 14 | sed 's/^/      /'; }
  prof() { for g in "$@"; do echo "   -- stage $g"; grep "^ *$g: " $D/e | sed 's/^ *[0-9]*: //' | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{for(k=1;k<=n;k++) if (k==1||k==n){c=split(b[k],L,"\n"); for(j=1;j<=c&&j<=48;j++) if(L[j]!="") print "   " substr(L[j],1,150)}}'; done; }
  echo "== test-fa, one shared key head: $(FA_MQA=1 timeout -s KILL 600 $B/test-fa > $D/t 2>&1; tail -n 1 $D/t), $(grep -c ' OK' $D/t) OK"; grep FAIL $D/t | head -n 5
  echo "== test-sdot, q8 per group: $(SDOT_TEST_GRP_ONLY=1 GGML_SDOT_Q4=1 timeout -s KILL 300 $B/test-sdot > $D/t 2>&1; tail -n 1 $D/t), $(grep -c ' OK' $D/t) OK"; grep FAIL $D/t | head -n 5
  one "3 layers, one node, 2k" 1 "" 3 2048 64
  one "3 layers, one node, 2k, op profile" 1 "" 3 2048 64 GGML_OP_PROF=2; prof 0
  one "3 layers, one node, 2k, gate and up apart" 1 "" 3 2048 64 GGML_FUSE_GLU=0
  one "6 layers, two nodes, 2k" 2 3 6 2048 64
  one "6 layers, two nodes, 32k" 2 3 6 32768 64
  one "6 layers, two nodes, 32k, op profile" 2 3 6 32768 64 GGML_OP_PROF=2; prof 1
  rm -rf $D ;;
dsD2)
  # DeepSeek V4.1 Flash, the first layers only (LLAMA_PIPE_TRUNC: the text is garbage, the time per layer is real): 3 layers on one node, 6 on
  # two; op profiles; the fused mxfp4 step on / off                                                                        ~30 min
  MM=$(ls $HOME/models/deepseek41/*-00001-of-00008.gguf 2>/dev/null | head -n 1); [ -s "$MM" ] || { echo "no DeepSeek file"; exit 0; }
  D=$HOME/dsd2-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); echo "   hosts $H"
  cat docs/*.md docs/*/*.md README.md src/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
  printf '#!/bin/bash\ncase $SLURM_PROCID in 0) mkdir -p "$DS_STAGE" 2>/dev/null; export LLAMA_STAGE_DIR=$DS_STAGE;; *) unset LLAMA_STAGE_DIR;; esac\nexec "$@"\n' > $D/w.sh; chmod +x $D/w.sh; export DS_STAGE=$SD
  one() { local lab=$1 n=$2 cuts=$3 tr=$4 np=$5 g=$6; shift 6; local t=$SECONDS
    srun -K1 -N $n --ntasks-per-node=1 -l env LLAMA_PIPE_TRUNC=$tr GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_SEQS=1 "$@" timeout -s KILL 900 $D/w.sh $B/pipe-node $MM "$cuts" $np $g 48 1024 $D/p.txt > $D/o 2> $D/e; local rc=$?
    echo "== $lab: exit $rc, $((SECONDS - t)) s in all; $(grep -m1 RESULT $D/o | sed 's/^.*groups: //' | cut -c1-200)"
    grep -hE "STAGE [0-9]" $D/e | sed 's/^ *[0-9]*: /      /' | cut -c1-110 | sort -V
    [ $rc = 0 ] || grep -E "assert|ASSERT|bort|rror|fail|missing|what\(\)|illed" $D/e | grep -v "slurmstepd" | cut -c1-220 | head -n 14 | sed 's/^/      /'; }
  prof() { for g in "$@"; do echo "   -- stage $g"; grep "^ *$g: " $D/e | sed 's/^ *[0-9]*: //' | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{for(k=1;k<=n;k++) if (k==1||k==n){c=split(b[k],L,"\n"); for(j=1;j<=c&&j<=48;j++) if(L[j]!="") print "   " substr(L[j],1,150)}}'; done; }
  one "3 layers, one node, 2k" 1 "" 3 2048 64; grep -hE "MEM stage|LLAMA_STAGE" $D/e | cut -c1-170 | sort -V | sed 's/^/   /'
  one "3 layers, one node, 2k, op profile" 1 "" 3 2048 32 GGML_OP_PROF=2; prof 0
  one "3 layers, one node, 2k, gate and up apart" 1 "" 3 2048 64 GGML_FUSE_GLU=0
  one "6 layers, two nodes, 2k" 2 3 6 2048 64
  one "6 layers, two nodes, 16k" 2 3 6 16384 64
  one "6 layers, two nodes, 16k, op profile" 2 3 6 16384 32 GGML_OP_PROF=2; prof 1
  rm -rf $D ;;
dsD1)
  # DeepSeek V4.1 Flash (292B, native mxfp4 experts), first runs: 14 nodes, 3 layers each (the last stage 1); one user at 2k, op profiles
  # of three kinds of stage, 32k, then a chat through llama-server. The n-gram table (110 GB) goes to the NVMe of the two stages
  # whose layers read it (layers 1 and 14: stages 0 and 4)                                                                ~45 min
  MM=$(ls $HOME/models/deepseek41/*-00001-of-00008.gguf 2>/dev/null | head -n 1); [ -s "$MM" ] || { echo "no DeepSeek file"; exit 0; }
  D=$HOME/dsd1-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}; echo "   hosts $H"; CUTS=3,6,9,12,15,18,21,24,27,30,33,36,39
  cat docs/*.md docs/*/*.md README.md src/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
  printf '#!/bin/bash\ncase $SLURM_PROCID in 0|4) mkdir -p "$DS_STAGE" 2>/dev/null; export LLAMA_STAGE_DIR=$DS_STAGE;; *) unset LLAMA_STAGE_DIR;; esac\nexec "$@"\n' > $D/w.sh; chmod +x $D/w.sh; export DS_STAGE=$SD
  one() { local lab=$1 np=$2 g=$3; shift 3; local t=$SECONDS
    srun -K1 -N 14 --ntasks-per-node=1 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_SEQS=1 "$@" timeout -s KILL 1200 $D/w.sh $B/pipe-node $MM $CUTS $np $g 48 1024 $D/p.txt > $D/o 2> $D/e; local rc=$?
    echo "== $lab: exit $rc, $((SECONDS - t)) s in all; $(grep -m1 RESULT $D/o | sed 's/^.*groups: //' | cut -c1-200)"
    grep -hE "STAGE [0-9]" $D/e | sed 's/^ *[0-9]*: /      /' | cut -c1-110 | sort -V
    [ $rc = 0 ] || grep -E "assert|ASSERT|bort|rror|fail|missing|what\(\)|illed" $D/e | grep -v "slurmstepd" | cut -c1-220 | head -n 14 | sed 's/^/      /'; }
  prof() { for g in "$@"; do echo "   -- stage $g"; grep "^ *$g: " $D/e | sed 's/^ *[0-9]*: //' | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{for(k=1;k<=n;k++) if (k==1||k==n){c=split(b[k],L,"\n"); for(j=1;j<=c&&j<=44;j++) if(L[j]!="") print "   " substr(L[j],1,150)}}'; done; }
  one "2k" 2048 64; grep -hE "MEM stage|LLAMA_STAGE" $D/e | cut -c1-170 | sort -V | sed 's/^/   /'
  one "2k, op profile" 2048 32 GGML_OP_PROF=2; prof 0 1 9
  one "32k" 32768 64
  A="-m $MM -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mmap -c 16384 -b 1024 -ub 1024 -np 1 --jinja --host 127.0.0.1 --port 18090"
  srun --overlap -K -N 14 --ntasks-per-node=1 -c 48 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_CUTS=$CUTS $D/w.sh $B/bin/llama-server $A > $D/s.log 2>&1 & P=$!
  ok=0; for i in $(seq 700); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:18090/health)" = 200 ] && { ok=1; break; }; kill -0 $P 2>/dev/null || break; sleep 1; done
  if [ $ok = 1 ]; then for q in "What is the capital of Japan, and what is it known for? Answer in two sentences." "Write a Python function that returns the n-th Fibonacci number."; do
    curl --noproxy '*' -s -m 400 http://127.0.0.1:18090/v1/chat/completions -H 'Content-Type: application/json' -d "$(python3 -c 'import json,sys; print(json.dumps(dict(messages=[dict(role="user",content=sys.argv[1])],max_tokens=300,temperature=0)))' "$q")" | python3 -c "
import json,sys; j=json.load(sys.stdin); m=j['choices'][0]['message']; t=j.get('timings',{}); print('== chat: %.0f prompt tok/s, %.1f tok/s, %d tokens' % (t.get('prompt_per_second',0), t.get('predicted_per_second',0), t.get('predicted_n',0))); print('   thinks:', (m.get('reasoning_content') or '')[:300].replace('\n',' ')); print('   answers:', (m.get('content') or '')[:500].replace('\n',' '))"; done
  else echo "== server not ready"; grep -vE "print_info|kv " $D/s.log | tail -n 15 | cut -c1-200 | sed 's/^/   /'; fi
  stop_srun $P; rm -rf $D ;;
dsM5)
  # Mistral 5 Nano: LI-GEMM indexer and split RMS_NORM, new / old / new at 32k (p053: 820 / 34.2 tok/s), 64k, MTP head at 32k    ~20 min
  MM=$HOME/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf; MH=$HOME/models/nemochonk/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
  D=$HOME/dsm5-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); echo "   hosts $H"
  cat docs/*.md docs/*/*.md README.md src/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
  one() { local lab=$1 np=$2 g=$3; shift 3; local t=$SECONDS
    srun -K1 -N 4 --ntasks-per-node=1 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_SEQS=1 "$@" timeout -s KILL 600 $B/pipe-node $MM 10,20,30 $np $g 48 1024 $D/p.txt > $D/o 2> $D/e; local rc=$?
    echo "== $lab: exit $rc, $((SECONDS - t)) s in all; $(grep -m1 RESULT $D/o | sed 's/^.*groups: //' | cut -c1-200)"; grep -hE "SPEC drafts|^[0-9]: MTP" $D/o $D/e | sed 's/^[0-9]: /      /' | cut -c1-200
    grep -hE "STAGE [0-9]" $D/e | sed 's/^[0-9]: /      /' | cut -c1-90 | sort
    [ $rc = 0 ] || grep -E "assert|ASSERT|bort|rror|fail|missing|PIPE_MTP|what\(\)" $D/e | grep -v "slurmstepd" | cut -c1-220 | tail -n 14 | sed 's/^/      /'; }
  toks() { sed 's/^[0-9]: //' $D/o | grep -E "^$1 " | awk '{print $3, $4}' | sort -n; }
  one "32k, new" 32768 128; toks TOK > $D/n
  one "32k, old" 32768 128 GGML_LI_GEMM=0 GGML_RMS_SPLIT=0; toks TOK > $D/b; echo "      tokens new = old: $(paste -d' ' $D/n $D/b | awk '$2==$4' | wc -l) of $(wc -l < $D/b)"
  one "32k, new again" 32768 128
  one "64k, new" 65536 128
  one "2k, new" 2048 128
  one "32k, MTP head" 32768 128 PIPE_SPEC=1 PIPE_MTP=$MH; toks SPEC_TOK > $D/a; echo "      tokens as without drafts: $(paste -d' ' $D/a $D/n | awk '$2==$4' | wc -l) of $(wc -l < $D/n)"
  one "32k, op profile" 32768 64 GGML_OP_PROF=2
  for g in 1; do echo "   -- stage $g"; grep "^$g: " $D/e | sed 's/^[0-9]: //' | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c&&j<=60;j++) if(L[j]!="") print "   " substr(L[j],1,140)}'; done
  rm -rf $D ;;
dsM4)
  # Mistral 5 Nano: indexer with f16 keys on the SVE kernel, new / old / new at 32k (p052: 822 / 30.2 tok/s), 64k, MTP head at 32k    ~20 min
  MM=$HOME/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf; MH=$HOME/models/nemochonk/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
  D=$HOME/dsm4-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); echo "   hosts $H"
  cat docs/*.md docs/*/*.md README.md src/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
  one() { local lab=$1 np=$2 g=$3; shift 3; local t=$SECONDS
    srun -K1 -N 4 --ntasks-per-node=1 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_SEQS=1 "$@" timeout -s KILL 600 $B/pipe-node $MM 10,20,30 $np $g 48 1024 $D/p.txt > $D/o 2> $D/e; local rc=$?
    echo "== $lab: exit $rc, $((SECONDS - t)) s in all; $(grep -m1 RESULT $D/o | sed 's/^.*groups: //' | cut -c1-200)"; grep -hE "SPEC drafts|^[0-9]: MTP" $D/o $D/e | sed 's/^[0-9]: /      /' | cut -c1-200
    grep -hE "STAGE [0-9]" $D/e | sed 's/^[0-9]: /      /' | cut -c1-90 | sort
    [ $rc = 0 ] || grep -E "assert|ASSERT|bort|rror|fail|missing|PIPE_MTP|what\(\)" $D/e | grep -v "slurmstepd" | cut -c1-220 | tail -n 14 | sed 's/^/      /'; }
  toks() { sed 's/^[0-9]: //' $D/o | grep -E "^$1 " | awk '{print $3, $4}' | sort -n; }
  one "32k, new" 32768 128; toks TOK > $D/n
  one "32k, old" 32768 128 GGML_LI_F16=0; toks TOK > $D/b; echo "      tokens new = old: $(paste -d' ' $D/n $D/b | awk '$2==$4' | wc -l) of $(wc -l < $D/b)"
  one "32k, new again" 32768 128
  one "64k, new" 65536 128
  one "2k, new" 2048 128
  one "32k, MTP head" 32768 128 PIPE_SPEC=1 PIPE_MTP=$MH; toks SPEC_TOK > $D/a; echo "      tokens as without drafts: $(paste -d' ' $D/a $D/n | awk '$2==$4' | wc -l) of $(wc -l < $D/n)"
  one "32k, op profile" 32768 64 GGML_OP_PROF=2
  for g in 1; do echo "   -- stage $g"; grep "^$g: " $D/e | sed 's/^[0-9]: //' | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c&&j<=60;j++) if(L[j]!="") print "   " substr(L[j],1,140)}'; done
  rm -rf $D ;;
dsM3)
  # Mistral 5 Nano, second round: delta-net without the zero-padded rows, SVE SSM_CONV, router in K blocks; new, old, new on the same nodes at
  # 32k (p050: 766 / 29.8 tok/s), compute per stage (which one limits prefill), op profile of all stages, MTP head at 32k          ~20 min
  MM=$HOME/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf; MH=$HOME/models/nemochonk/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
  D=$HOME/dsm3-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); echo "   hosts $H"
  cat docs/*.md docs/*/*.md README.md src/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
  one() { local lab=$1 np=$2 g=$3; shift 3; local t=$SECONDS
    srun -K1 -N 4 --ntasks-per-node=1 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_SEQS=1 "$@" timeout -s KILL 600 $B/pipe-node $MM 10,20,30 $np $g 48 1024 $D/p.txt > $D/o 2> $D/e; local rc=$?
    echo "== $lab: exit $rc, $((SECONDS - t)) s in all; $(grep -m1 RESULT $D/o | sed 's/^.*groups: //' | cut -c1-200)"; grep -hE "SPEC drafts|^[0-9]: MTP" $D/o $D/e | sed 's/^[0-9]: /      /' | cut -c1-200
    grep -hE "STAGE [0-9]" $D/e | sed 's/^[0-9]: /      /' | cut -c1-90 | sort
    [ $rc = 0 ] || grep -E "assert|ASSERT|bort|rror|fail|missing|PIPE_MTP|what\(\)" $D/e | grep -v "slurmstepd" | cut -c1-220 | tail -n 14 | sed 's/^/      /'; }
  toks() { sed 's/^[0-9]: //' $D/o | grep -E "^$1 " | awk '{print $3, $4}' | sort -n; }
  OLD="GGML_GDN_DEAD=0 GGML_SSM_CONV_SVE=0 GGML_F32GEMM_KB=0"
  one "32k, new" 32768 128; toks TOK > $D/n
  one "32k, old" 32768 128 $OLD; toks TOK > $D/b; echo "      tokens new = old: $(paste -d' ' $D/n $D/b | awk '$2==$4' | wc -l) of $(wc -l < $D/b)"
  one "32k, new again" 32768 128
  one "2k, new" 2048 128
  one "8k, op profile" 8192 32 GGML_OP_PROF=2
  for g in 0 1 2 3; do echo "   -- stage $g"; grep "^$g: " $D/e | sed 's/^[0-9]: //' | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c&&j<=34;j++) if(L[j]!="") print "   " substr(L[j],1,140)}'; done
  one "32k, rollback mode, no drafts" 32768 128 LLAMA_N_RS_SEQ=1 LLAMA_RS_KEEP1=1; toks TOK > $D/b
  one "32k, MTP head" 32768 128 PIPE_SPEC=1 PIPE_MTP=$MH; toks SPEC_TOK > $D/a; echo "      tokens as without drafts: $(paste -d' ' $D/a $D/b | awk '$2==$4' | wc -l) of $(wc -l < $D/b)"
  rm -rf $D ;;
dsM2)
  # Mistral 5 Nano after the first fixes (SVE tanh, stream mixes, 24-row matrices): 2k (p048: 138 / 18.6 tok/s), 32k (288 / 16.7), op profile of
  # stage 1 (decode and prefill lines), and its MTP head as drafter in the idle stages, tokens against the run without drafts       ~15 min
  MM=$HOME/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf; MH=$HOME/models/nemochonk/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
  D=$HOME/dsm2-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); echo "   hosts $H"
  cat docs/*.md docs/*/*.md README.md src/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
  one() { local lab=$1 np=$2 g=$3; shift 3; local t=$SECONDS
    srun -K1 -N 4 --ntasks-per-node=1 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_SEQS=1 "$@" timeout -s KILL 600 $B/pipe-node $MM 10,20,30 $np $g 48 1024 $D/p.txt > $D/o 2> $D/e; local rc=$?
    echo "== $lab: exit $rc, $((SECONDS - t)) s in all; $(grep -m1 RESULT $D/o | sed 's/^.*groups: //' | cut -c1-200)"; grep -hE "SPEC drafts|^[0-9]: MTP" $D/o $D/e | sed 's/^[0-9]: /      /' | cut -c1-200
    [ $rc = 0 ] || grep -E "assert|ASSERT|bort|rror|fail|missing|PIPE_MTP|what\(\)" $D/e | grep -v "slurmstepd" | cut -c1-220 | tail -n 14 | sed 's/^/      /'; }
  toks() { sed 's/^[0-9]: //' $D/o | grep -E "^$1 " | awk '{print $3, $4}' | sort -n; }
  one "2k" 2048 128
  one "32k" 32768 128
  one "2k, op profile" 2048 64 GGML_OP_PROF=2; grep "^1: " $D/e | sed 's/^[0-9]: //' | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c&&j<=75;j++) if(L[j]!="") print "   " substr(L[j],1,160)}'
  one "2k, rollback mode, no drafts" 2048 128 LLAMA_N_RS_SEQ=1 LLAMA_RS_KEEP1=1; toks TOK > $D/b
  one "2k, MTP head" 2048 128 PIPE_SPEC=1 PIPE_MTP=$MH; toks SPEC_TOK > $D/a; echo "      tokens as without drafts: $(paste -d' ' $D/a $D/b | awk '$2==$4' | wc -l) of $(wc -l < $D/b)"
  rm -rf $D ;;
dsM1)
  # Mistral 5 Nano (NemoChonk 95B-A7B, native mxfp4 experts), first runs, 4 nodes as a pipeline: kernel test; one user at 2k, experts on the
  # generic kernels and on the SDOT ones, where the time goes (op profile of stage 1); 32k; then a chat through llama-server       ~30 min
  echo "== test-sdot mxfp4: $(SDOT_TEST_FP4_ONLY=1 timeout -s KILL 600 $B/test-sdot 2>&1 | tail -n 1)"
  MM=$HOME/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf; [ -s $MM ] || { echo "no $MM"; exit 0; }
  D=$HOME/dsm1-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}; echo "   hosts $H"
  cat docs/*.md docs/*/*.md README.md src/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
  one() { local lab=$1 np=$2 g=$3; shift 3; local t=$SECONDS
    srun -K1 -N 4 --ntasks-per-node=1 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_SEQS=1 "$@" timeout -s KILL 900 $B/pipe-node $MM 10,20,30 $np $g 48 1024 $D/p.txt > $D/o 2> $D/e; local rc=$?
    echo "== $lab: exit $rc, $((SECONDS - t)) s in all; $(grep -m1 RESULT $D/o | sed 's/^.*groups: //' | cut -c1-200)"; grep -h "MEM stage" $D/e | cut -c1-100 | sort | sed 's/^/   /'
    [ $rc = 0 ] || grep -E "assert|ASSERT|bort|rror|fail|missing|what\(\)" $D/e | grep -v "slurmstepd" | cut -c1-220 | tail -n 14 | sed 's/^/      /'; }
  one "2k, experts generic" 2048 64 GGML_SDOT_FP4=0
  one "2k, experts SDOT" 2048 128
  one "2k, op profile" 2048 64 GGML_OP_PROF=2; for g in 2 1; do grep "^$g: " $D/e | sed 's/^[0-9]: //' | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{for(k=1;k<=n;k++) if (k==1||k==n){c=split(b[k],L,"\n"); for(j=1;j<=c&&j<=34;j++) if(L[j]!="") print "   " substr(L[j],1,190)}}'; done
  one "32k, experts SDOT" 32768 128
  A="-m $MM -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mlock -c 16384 -b 1024 -ub 1024 -np 1 --jinja --host 127.0.0.1 --port 18090"
  srun --overlap -K -N 4 --ntasks-per-node=1 -c 48 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_CUTS=10,20,30 $B/bin/llama-server $A > $D/s.log 2>&1 & P=$!
  ok=0; for i in $(seq 500); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:18090/health)" = 200 ] && { ok=1; break; }; kill -0 $P 2>/dev/null || break; sleep 1; done
  if [ $ok = 1 ]; then for q in "What is the capital of Japan, and what is it known for? Answer in two sentences." "Write a Python function that returns the n-th Fibonacci number."; do
    curl --noproxy '*' -s -m 400 http://127.0.0.1:18090/v1/chat/completions -H 'Content-Type: application/json' -d "$(python3 -c 'import json,sys; print(json.dumps(dict(messages=[dict(role="user",content=sys.argv[1])],max_tokens=300,temperature=0)))' "$q")" | python3 -c "
import json,sys; j=json.load(sys.stdin); m=j['choices'][0]['message']; t=j.get('timings',{}); print('== chat: %.0f prompt tok/s, %.1f tok/s, %d tokens' % (t.get('prompt_per_second',0), t.get('predicted_per_second',0), t.get('predicted_n',0))); print('   thinks:', (m.get('reasoning_content') or '')[:400]); print('   says:', (m.get('content') or '')[:700])"; done
  else echo "== server not ready"; grep -vE "print_info|kv " $D/s.log | tail -n 15 | cut -c1-200 | sed 's/^/   /'; fi
  stop_srun $P; rm -rf $D ;;
dsP5j)
  # 64k decode is slow in some runs only: without drafts 47 (p047) against 66-69 tok/s, with the MTP head 13 (p049) against 106. Every step of
  # every stage is logged, three runs each: one long stall or slow throughout, on which node; page faults, memory                      ~25 min
  D=$HOME/dsp5j-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); echo "   hosts $H"
  cat docs/*.md docs/*/*.md README.md src/*.cpp ggml/src/ggml-cpu/*.cpp common/*.cpp 2>/dev/null | head -c 1600000 > $D/p0.txt
  MTG=$HOME/models/drafters/ggml-mtp-Qwen4-35B-A3B-Q4_G64.gguf
  cat > $D/st.py <<'PY'
import re, sys
from collections import defaultdict
c = defaultdict(list); o = defaultdict(list)
for l in open(sys.argv[1], errors="replace"):
    m = re.search(r"DSTEP stage (\d+) seq \d+ step (-?\d+): prep ([\d.]+) compute ([\d.]+) out ([\d.]+) at ([\d.]+)", l)
    if m: c[int(m[1])].append((float(m[4]), int(m[2]), float(m[6]))); o[int(m[1])].append(float(m[3]) + float(m[5]))
q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
for s in sorted(c):
    v = [x[0] for x in c[s]]; at = [x[2] for x in c[s]]; gap = sorted(((b - a, i) for i, (a, b) in enumerate(zip(at, at[1:]))), reverse=True)[:3]
    print("      stage %d: %d steps, compute p50 %.2f p90 %.2f p99 %.1f sum %.0f ms | slowest (ms@step) %s | prep+out p50 %.2f max %.1f | longest gaps between starts %s" % (s, len(v), q(v, .5), q(v, .9), q(v, .99), sum(v),
        " ".join("%.0f@%d" % (a, b) for a, b, _ in sorted(c[s], reverse=True)[:4]), q(o[s], .5), max(o[s]), " ".join("%.0f after %d" % g for g in gap)))
PY
  one() { local lab=$1; shift
    srun -K1 -N 4 --ntasks-per-node=1 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_SEQS=1 PIPE_LOG=2 "$@" timeout -s KILL 400 $B/pipe-node $M 10,21,32 65536 256 48 1024 $D/p0.txt > $D/o 2> $D/e; local rc=$?
    echo "== $lab: exit $rc $(grep -m1 RESULT $D/o | cut -d: -f3- | cut -c1-200)"; python3 $D/st.py $D/e
    grep -hE "FAULTS|MEM stage|: MTP:|STAGE [0-9]" $D/e | sed 's/^[0-9]: /      /' | cut -c1-200
    srun -N 4 --ntasks-per-node=1 -l bash -c 'awk "/^(MemFree|Cached|SwapFree|SwapTotal|AnonPages):/{printf \"%s %d MB  \", \$1, \$2/1024} END{print \"\"}" /proc/meminfo' | sed 's/^/      /'; }
  for i in 1 2 3; do one "run $i, no drafts" LLAMA_N_RS_SEQ=1 LLAMA_RS_KEEP1=1; one "run $i, MTP head" PIPE_SPEC=1 PIPE_MTP=$MTG; done
  rm -rf $D ;;
dsP5i)
  # The MTP head as the drafter of the idle pipeline stages (p046: it was loaded without its weights, load_mtp is off by default): hit rate,
  # ms per draft, tok/s at 2k and 64k, tokens against the run without drafts; two kinds of text (documentation, source code)     ~15 min
  D=$HOME/dsp5i-$$; mkdir -p $D; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); echo "   hosts $H"
  cat docs/*.md docs/*/*.md README.md src/*.cpp ggml/src/ggml-cpu/*.cpp common/*.cpp 2>/dev/null | head -c 1600000 > $D/p0.txt; cat src/*.cpp common/*.cpp | head -c 400000 > $D/p1.txt
  MTG=$HOME/models/drafters/ggml-mtp-Qwen4-35B-A3B-Q4_G64.gguf
  one() { local lab=$1 np=$2 tx=$3; shift 3
    srun -K1 -N 4 --ntasks-per-node=1 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_SEQS=1 "$@" timeout -s KILL 400 $B/pipe-node $M 10,21,32 $np 256 48 1024 $D/p$tx.txt > $D/o 2> $D/e; local rc=$?
    echo "   $lab: exit $rc $(grep -m1 RESULT $D/o | sed 's/^.*end to end), //' | cut -c1-120)"; grep -hE "SPEC drafts|^[0-9]: MTP" $D/o $D/e | sed 's/^[0-9]: /      /' | cut -c1-200
    [ $rc = 0 ] || grep -E "assert|ASSERT|bort|rror|fail|missing|PIPE_MTP|terminate|what\(\)" $D/e | grep -v "srun\|slurmstepd" | cut -c1-220 | tail -n 14 | sed 's/^/      /'; }
  toks() { sed 's/^[0-9]: //' $D/o | grep -E "^$1 " | awk '{print $3, $4}' | sort -n; }
  for c in "2048 0" "2048 1" "65536 0"; do set -- $c
    one "$1 tokens, text $2, no drafts" $1 $2 LLAMA_N_RS_SEQ=1 LLAMA_RS_KEEP1=1; toks TOK > $D/b
    one "$1 tokens, text $2, MTP head" $1 $2 PIPE_SPEC=1 PIPE_MTP=$MTG; toks SPEC_TOK > $D/a; echo "      tokens as without drafts: $(paste -d' ' $D/a $D/b | awk '$2==$4' | wc -l) of $(wc -l < $D/b)"; done
  rm -rf $D ;;
dsP5h)
  # p044: with the rollback mode (LLAMA_N_RS_SEQ=1 LLAMA_RS_KEEP1=1) stage 1 aborted after the prompt on the real model. Its message (the
  # files of p044 are still there), then the shortest runs that can show it: one node alone, 4 stages, each with the engines off   ~10 min
  for f in $HOME/dsp5g-*/e; do [ -s $f ] && { echo "== $f"; grep -vE "^DSTEP|DECODE_PROF" $f | grep -nE "assert|ASSERT|abort|Abort|error|fail|terminate|what\(\)|#[0-9]+ |\(\+0x|libggml" | cut -c1-220 | head -30; }; done
  D=$HOME/dsp5h-$$; mkdir -p $D; cat docs/*.md docs/*/*.md 2>/dev/null | head -c 200000 > $D/p.txt; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}
  one() { local n=$1 cu=$2; shift 2; local w="-N $n"; [ $n = 1 ] && w="-N 1 -w $H1"
    srun -K1 $w --ntasks-per-node=1 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_SEQS=1 "$@" timeout -s KILL 200 $B/pipe-node $M $cu 2048 48 48 1024 $D/p.txt > $D/o 2> $D/e; local rc=$?
    echo "== $n node(s) $*: exit $rc $(grep -m1 RESULT $D/o | cut -c1-230)"; [ $rc = 0 ] || grep -vE "DSTEP|DECODE_PROF" $D/e | grep -E "assert|ASSERT|bort|error|fail|terminate|what\(\)|#[0-9]+ |\(\+0x" | cut -c1-220 | head -14 | sed 's/^/      /'; }
  R="LLAMA_N_RS_SEQ=1 LLAMA_RS_KEEP1=1"
  one 1 - $R; one 4 10,21,32 $R; one 4 10,21,32 LLAMA_N_RS_SEQ=1; one 4 10,21,32 $R LLAMA_MIXER_HALF=0; one 4 10,21,32 $R LLAMA_MIXER_HALF=0 LLAMA_FFN_HALF=0; one 4 10,21,32 $R GGML_CPU_DISABLE_FUSION=1
  rm -rf $D ;;
dsP5g)
  # Speculative decoding in the idle stages, one user, 4 nodes (PIPE_SPEC): a draft token goes in as a batch of its own right behind the
  # token it follows and is taken back when wrong. Oracle drafts (0 / 70 / 100% right) for the speed of the pipeline alone, then the MTP
  # head on the last stage, at 2k and 64k; tokens against the run without drafts (same rollback mode)                             ~35 min
  if [ -x $B/pipe-node ]; then
    D=$HOME/dsp5g-$$; mkdir -p $D; cat docs/*.md docs/*/*.md README.md src/*.cpp ggml/src/ggml-cpu/*.cpp common/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
    H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}; echo "   hosts $H"
    cat > $D/st.py <<'PY'
import re, sys
from collections import defaultdict
c = defaultdict(list); at = []
for l in open(sys.argv[1], errors="replace"):
    m = re.search(r"DSTEP stage (\d+) seq \d+ step (-?\d+): prep [\d.]+ compute ([\d.]+) out [\d.]+ at ([\d.]+)", l)
    if m:
        c[int(m[1])].append(float(m[3]))
        if m[1] == "0" and " seq 0 " in l: at.append(float(m[4]))
med = lambda v: sorted(v)[len(v) // 2] if v else 0
for s in sorted(c):
    v = c[s]; print("      stage %d compute ms: first 6: %s | steps 16+: p50 %.2f p90 %.2f max %.1f | sum of all %.0f" % (s, " ".join("%.1f" % x for x in v[:6]), med(v[16:]), sorted(v[16:])[int(.9 * len(v[16:]))] if len(v) > 17 else 0, max(v[16:] or [0]), sum(v)))
p = [b - a for a, b in zip(at, at[1:])]
if len(p) > 20: print("      step period ms: first 6: %s | steps 16+: p50 %.2f = %.1f tok/s, mean %.2f = %.1f tok/s" % (" ".join("%.1f" % x for x in p[:6]), med(p[16:]), 1000 / med(p[16:]), sum(p[16:]) / len(p[16:]), 1000 * len(p[16:]) / sum(p[16:])))
PY
    run() { local lab=$1 nn=$2 cu=$3 np=$4; shift 4; local w="-N $nn"; [ $nn = 1 ] && w="-N 1 -w $H1"
      srun -K1 $w --ntasks-per-node=1 env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_LOG=2 "$@" bash -c 'export GGML_TL_FILE='$D'/tl$SLURM_PROCID.csv; exec timeout -s KILL 1500 '"$B/pipe-node $M $cu $np ${GEN:-160} 48 1024 $D/p.txt" > $D/o 2> $D/e
      local rc=$?; grep RESULT $D/o | sed "s/^/   $lab: /"; grep -q RESULT $D/o || { echo "   $lab: no result, exit $rc"; grep -v STEP $D/e | tail -n 5 | cut -c1-200 | sed 's/^/      err: /'; }
      python3 $D/st.py $D/e; }
    pr() { grep -h "DECODE_PROF one" $D/e | sed 's/.*one-token decodes/      host profile: decodes/' | cut -c1-230; }
    MTG=$HOME/models/drafters/ggml-mtp-Qwen4-35B-A3B-Q4_G64.gguf; [ -s $MTG ] || { $B/bin/llama-quantize --allow-requantize $MT $MTG Q4_G64 48 > $D/q 2>&1 || { tail -3 $D/q; MTG=$MT; }; }; ls -la $MTG | awk '{print "   draft head", $5, $9}'
    same() { grep "^SPEC_TOK" $D/o | awk '{print $3, $4}' > $D/a; awk '{print $3, $4}' $D/ref > $D/b; grep "^SPEC " $D/o | sed 's/^/      /'; grep -h "^MTP" $D/e | sed 's/^/      /'
      echo "      tokens as without drafts: $(paste -d' ' $D/a $D/b | awk '$2==$4' | wc -l) of $(wc -l < $D/b)"; }
    export GEN=256
    for np in 2048 65536; do
      run "$np, no rollback mode" 4 10,21,32 $np PIPE_SEQS=1
      run "$np, no drafts" 4 10,21,32 $np PIPE_SEQS=1 LLAMA_N_RS_SEQ=1 LLAMA_RS_KEEP1=1; grep "^TOK 0" $D/o | sed 's/^[0-9]*: //' > $D/ref
      for p in 0 0.7 1; do [ $np = 65536 ] && [ $p != 0.7 ] && continue; run "$np, oracle $p" 4 10,21,32 $np PIPE_SEQS=1 PIPE_SPEC=1 PIPE_ORACLE=$D/ref PIPE_ORACLE_P=$p; same; done
      run "$np, MTP head" 4 10,21,32 $np PIPE_SEQS=1 PIPE_SPEC=1 PIPE_MTP=$MTG; same
    done
    # the expert split once more without context: the table of p042 lost these lines (two nodes' output in one line)
    for r in 1 2; do for n in 1 4; do hs=$(echo $H | cut -d, -f1-$n); echo "   experts over $n node(s), no context: $(srun --overlap -K -N $n --ntasks-per-node=1 -c 48 -w $hs env GGML_SDOT_NUMA_MOVE=1 $([ $n -gt 1 ] && echo GGML_XG_HOSTS=$hs GGML_XG_PORT=$((29900 + r * 8))) \
      bash -c "timeout -s KILL 400 $BENCH -p 0 -n 64 -r 5 -o jsonl 2>/dev/null | python3 -c 'import sys,re; print(*re.findall(r\"avg_ts.: ([0-9.]+)\", sys.stdin.read()))'" | tr '\n' ' ') tok/s"; done; done
    rm -rf $D
  fi ;;
tq[A-UW])
  # Tensor parallelism, Muse Glimmer 1.5 30B: 1 node, then all nodes of the job on one token (each its own file, a64fx/tools/tp-split.cpp; two sums a layer by RDMA write). tqA, tqB: decode at 0 / 8k / 64k,
  # the cost of the sums and the log probability of a text against one node; tqC, tqD: decode behind 240k                                      tqA, tqB ~45 min, tqC, tqD ~60 min
  N=$SLURM_NNODES; H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); echo "   hosts $H"; G=$HOME/models/muse-glimmer15; W=$G/Muse-Glimmer-1.5-30B-INT4-Q4_G64; case $PART in tqI|tqJ|tqO|tqS|tqU|tqW) G=$HOME/models/inkling2-mini; W=$G/Inkling-2-Mini-NVFP4 ;; esac; D=$HOME/dtp-$$; mkdir -p $D
  clang++ -O2 -mcpu=a64fx -std=c++17 -Iggml/include a64fx/tools/tp-split.cpp $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a -fopenmp -ldl -lm $( [ -e /usr/lib64/libibverbs.so ] && echo -libverbs ) -o $D/tps || exit 1
  TPL=/tmp/$USER/tp-$SLURM_JOB_ID; trap 'srun --overlap -N $SLURM_NNODES --ntasks-per-node=1 rm -rf $TPL; rm -rf $D' EXIT   # every node makes its own file on its local SSD: nothing of this in the home directory
  cat docs/*.md README.md 2>/dev/null | head -c 60000 > $D/p.txt; BB="${BENCH/-m $M/}"
  # $1 nodes; the file by rank
  cat > $D/run.sh <<'R'
#!/bin/bash
if [ $TPN = 1 ]; then f=$TPW.gguf; else f=$TPL/m-tp${SLURM_PROCID}of$TPN.gguf; fi; a=(); for x in "$@"; do a+=("${x/@MODEL@/$f}"); done; exec "${a[@]}"
R
  chmod +x $D/run.sh
  grp() { local n=$1 hs; shift; hs=$(echo $H | cut -d, -f1-$n); PORT=$(( ${PORT:-29800} + 8 )); if [ $n = 1 ]; then srun --overlap -N 1 -n 1 -c 48 -w $hs env TPN=1 TPW=$W TPL=$TPL GGML_SDOT_NUMA_MOVE=1 $D/run.sh "$@"; else
    [ -e $D/ok$n ] || { srun --overlap -N $n --ntasks-per-node=1 -c 48 -w $hs bash -c "mkdir -p $TPL && $D/tps $W.gguf $TPL/m $n \$SLURM_PROCID" > $D/split$n 2>&1 < /dev/null && touch $D/ok$n || sed 's/^/   /' $D/split$n >&2; }
    srun --overlap -K -N $n --ntasks-per-node=1 -c 48 -w $hs -l env TPN=$n TPW=$W TPL=$TPL GGML_SDOT_NUMA_MOVE=1 GGML_XG_PROF=1 GGML_XG_HOSTS=$hs GGML_XG_PORT=$PORT $D/run.sh "$@"; fi; }
  tg() { grep -aE "\| +(pp|tg)[0-9]" | awk -F'|' '{print $(NF-2), $(NF-1)}' | sed -E 's/ +/ /g; s/ ± [0-9.]+//' | paste -sd';' -; }   # one line per node and test: long json lines are cut by srun -l
  if [ $PART = tqI ]; then   # Inkling 2 Mini, the attention cut over the nodes: decode at 0 / 8k / 64k on 1, 2 and N nodes, log probability, profile                 ~45 min
    for d in 0 8192 65536; do for n in 1 2 $N; do echo "   TP Inkling, $n node(s), $d tokens: $(grp $n timeout -s KILL 1500 $BB -m @MODEL@ -p 0 -n 128 -d $d -b 2048 -ub 512 -r 1 2>$D/e | tg)"; grep -E "XG_SUM|ASSERT|rror:" $D/e | sort | head -2 | cut -c1-200; done; done
    for n in 1 $N; do echo "   TP log probability, $n node(s): $(grp $n timeout -s KILL 1500 $B/batch-nll @MODEL@ $D/p.txt 512 96 48 2>/dev/null | grep "NLL 1 per batch:" | sed 's/^[0-9]*: //' | sort -u | cut -c1-70 | paste -sd'|' -)"; done
    for n in 1 $N; do echo "== profile, $n node(s)"; grp $n env GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 900 $BB -m @MODEL@ -p 0 -n 128 -d 8192 -ub 512 -r 1 2>&1 | sed 's/^0: *//' | grep -vE "^ *[1-9]: " | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); k=0; for(j=1;j<=c&&k<40;j++) if(L[j]!=""){print L[j]; k++}}' | cut -c1-150; done; rm -rf $D; exit 0; fi
  if [ $PART = tqJ ]; then   # the same behind 240k on all nodes                                                                                              ~40 min
    echo "   TP Inkling, $N nodes, 240000 tokens: $(grp $N timeout -s KILL 7000 $BB -m @MODEL@ -p 0 -n 128 -d 240000 -b 2048 -ub 512 -r 1 2>$D/e | tg)"; grep -E "XG_SUM|ASSERT|rror:" $D/e | sort | head -4 | cut -c1-200; rm -rf $D; exit 0; fi
  if [ $PART = tqK ]; then   # reading on 1, 2 and N nodes: the sum of prompts with 32 / 16 bits, by ubatch, log probability                                      ~30 min
    for n in 1 2 $N; do for h in 0 1; do [ $n$h = 10 ] && continue; for u in 1024 2048; do echo "   TP Muse reads, $n node(s), 16 bits $h, ubatch $u: $(grp $n env GGML_XG_F16_PP=$h timeout -s KILL 900 $BB -m @MODEL@ -p 4096 -n 0 -b 2048 -ub $u -r 3 2>$D/e | tg | cut -d';' -f1)"; grep -h XG_PP $D/e | sort | tail -n 1 | cut -c1-230; done; done; done
    for h in 0 1; do echo "   TP log probability, $N nodes, prompts with 16 bits $h: $(grp $N env GGML_XG_F16_PP=$h timeout -s KILL 1500 $B/batch-nll @MODEL@ $D/p.txt 512 96 48 2>/dev/null | grep "NLL" | sed 's/^[0-9]*: //' | sort -u | cut -c1-90 | paste -sd'|' -)"; done
    grp $N env GGML_OP_PROF=64 timeout -s KILL 900 $BB -m @MODEL@ -p 4096 -n 0 -b 2048 -ub 1024 -r 2 2>&1 | sed 's/^0: *//' | grep -vE "^ *[1-9]: " | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); k=0; for(j=1;j<=c&&k<30;j++) if(L[j]!=""){print L[j]; k++}}' | cut -c1-150; exit 0; fi
  if [ $PART = tqL ]; then   # answers at once: 1, 2, 4, 8 sequences behind 2048 tokens each, one node and N nodes, with the profile of every size                     ~30 min
    PRF="awk '/=== GGML_OP_PROF/{n++; b[n]=\"\"} {b[n]=b[n]\"\\n\"\$0} END{c=split(b[n],L,\"\\n\"); k=0; for(j=1;j<=c&&k<26;j++) if(L[j]!=\"\"){print L[j]; k++}}'"
    for n in 1 $N; do for q in 1 2 3 4 8; do echo "== Muse, $n node(s), $q sequences"; grp $n env GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 900 $B/bin/llama-batched-bench -m @MODEL@ -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -kvu -c $((q * 2300 + 256)) -b 2048 -ub 1024 -npp 2048 -ntg 128 -npl $q > $D/o 2>&1; grep -vE "^ *[1-9]: " $D/o | sed 's/^ *0: *//' > $D/p; grep -E "^\| +(2048|PP)" $D/p | cut -c1-140; eval "$PRF" < $D/p | grep -v ",pp\]" | cut -c1-140; done; done; exit 0; fi
  if [ $PART = tqM ]; then   # rows of the profile for 1, 2 and 4 answers at once (tqL left them out)                     ~8 min
    PRF="awk '/=== GGML_OP_PROF/{n++; b[n]=\"\"} {b[n]=b[n]\"\\n\"\$0} END{c=split(b[n],L,\"\\n\"); k=0; for(j=1;j<=c&&k<24;j++) if(L[j]!=\"\"){print L[j]; k++}}'"
    for n in 1 $N; do for q in 2 4; do echo "== Muse, $n node(s), $q sequences"; grp $n env GGML_OP_PROF=64 GGML_OP_PROF_SKIP=${SKP:-8} timeout -s KILL 900 $B/bin/llama-batched-bench -m @MODEL@ -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -kvu -c 2048 -b 256 -ub 256 -npp 64 -ntg 128 -npl $q > $D/o 2>&1; grep -vE "^ *[1-9]: " $D/o | sed 's/^ *0: *//' > $D/p; grep -E "^\| +64" $D/p | cut -c1-140; eval "$PRF" < $D/p | cut -c1-120; done; done; exit 0; fi
  if [ $PART = tqN ]; then   # several answers at once: shared rows, 4 accumulators, norm chain over several rows, each switched off once                     ~20 min
    PRF="awk '/=== GGML_OP_PROF/{n++; b[n]=\"\"} {b[n]=b[n]\"\\n\"\$0} END{c=split(b[n],L,\"\\n\"); k=0; for(j=1;j<=c&&k<18;j++) if(L[j]!=\"\"){print L[j]; k++}}'"
    bb() { local n=$1 q=$2 t=$3 c=$4; shift 4; grp $n env "$@" timeout -s KILL 900 $B/bin/llama-batched-bench -m @MODEL@ -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -kvu -c $c -b 1024 -ub 1024 -npp $t -ntg 128 -npl $q > $D/o 2>&1; grep -vE "^ *[1-9]: " $D/o | sed 's/^ *0: *//' > $D/p; }
    for n in 1 $N; do for w in "none:X=1" "no shared rows:GGML_SDOT_SKT_CQ=0" "2 accumulators:GGML_SDOT_KT_ACC=2" "norm chain for one row:GGML_NORM_CHAIN_ROWS=1" "all three:GGML_SDOT_SKT_CQ=0 GGML_SDOT_KT_ACC=2 GGML_NORM_CHAIN_ROWS=1" "none:X=1"; do echo "== Muse, $n node(s), switched off: ${w%%:*}"; bb $n 1,2,3,4,8 64 2048 ${w#*:}; grep -E "^\| +64" $D/p | cut -c1-140; done
      echo "== Muse, $n node(s), behind 8k tokens"; bb $n 1,2,4 8192 34000; grep -E "^\| +8192" $D/p | cut -c1-140
      for q in 2 4; do bb $n $q 64 2048 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8; eval "$PRF" < $D/p | cut -c1-120; done; done; exit 0; fi
  if [ $PART = tqO ]; then   # Inkling, several answers at once: speed and profile                     ~20 min
    PRF="awk '/=== GGML_OP_PROF/{n++; b[n]=\"\"} {b[n]=b[n]\"\\n\"\$0} END{c=split(b[n],L,\"\\n\"); k=0; for(j=1;j<=c&&k<26;j++) if(L[j]!=\"\"){print L[j]; k++}}'"
    bb() { local n=$1 q=$2 t=$3 c=$4; shift 4; grp $n env "$@" timeout -s KILL 900 $B/bin/llama-batched-bench -m @MODEL@ -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -kvu -c $c -b 1024 -ub 1024 -npp $t -ntg 128 -npl $q > $D/o 2>&1; grep -vE "^ *[1-9]: " $D/o | sed 's/^ *0: *//' > $D/p; }
    for n in 1 $N; do echo "== Inkling, $n node(s)"; bb $n 1,2,3,4 64 2048; grep -E "^\| +64" $D/p | cut -c1-140; bb $n 1,2 8192 17000; grep -E "^\| +8192" $D/p | cut -c1-140
      for q in 1 2 4; do bb $n $q 64 2048 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8; eval "$PRF" < $D/p | cut -c1-120; done; done; exit 0; fi
  if [ $PART = tqP ]; then   # 4 - 8 answers at once: from which pass on the packed kernels, 16 accumulators                     ~12 min
    PRF="awk '/=== GGML_OP_PROF/{n++; b[n]=\"\"} {b[n]=b[n]\"\\n\"\$0} END{c=split(b[n],L,\"\\n\"); k=0; for(j=1;j<=c&&k<18;j++) if(L[j]!=\"\"){print L[j]; k++}}'"
    bb() { local n=$1 q=$2 t=$3 c=$4; shift 4; grp $n env "$@" timeout -s KILL 900 $B/bin/llama-batched-bench -m @MODEL@ -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -kvu -c $c -b 1024 -ub 1024 -npp $t -ntg 128 -npl $q > $D/o 2>&1; grep -vE "^ *[1-9]: " $D/o | sed 's/^ *0: *//' > $D/p; }
    for n in 1 $N; do for w in "as is:X=1" "packed from 5 on:GGML_SDOT_PK_MINT=5" "packed from 5 on, 16 accumulators:GGML_SDOT_PK_MINT=5 GGML_SDOT_KT_ACC44=1" "16 accumulators:GGML_SDOT_KT_ACC44=1" "as is:X=1"; do echo "== Muse, $n node(s), ${w%%:*}"; bb $n 4,5,6,8 64 2048 ${w#*:}; grep -E "^\| +64" $D/p | cut -c1-140; done
      for q in 4 8; do bb $n $q 64 2048 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 GGML_SDOT_PK_MINT=5; eval "$PRF" < $D/p | cut -c1-120; done; done; exit 0; fi
  if [ $PART = tqR ] || [ $PART = tqS ]; then   # users with long contexts of their own: attention of each over its own keys only (GGML_FA_SPLIT) or over all; tqR Muse, tqS Inkling (merged small ops too)     ~50 min
    PRF="awk '/=== GGML_OP_PROF/{n++; b[n]=\"\"} {b[n]=b[n]\"\\n\"\$0} END{c=split(b[n],L,\"\\n\"); k=0; for(j=1;j<=c&&k<20;j++) if(L[j]!=\"\"){print L[j]; k++}}'"
    bb() { local n=$1 q=$2 t=$3 c=$4; shift 4; grp $n env "$@" timeout -s KILL 1500 $B/bin/llama-batched-bench -m @MODEL@ -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -kvu -c $c -b 1024 -ub 1024 -npp $t -ntg 128 -npl $q > $D/o 2>&1; grep -vE "^ *[1-9]: " $D/o | sed 's/^ *0: *//' > $D/p; }
    row() { grep -E "^\| *$1 " $D/p | cut -c1-140; }
    if [ $PART = tqS ]; then for w in "as is:X=1" "small ops merged for one token only:LLAMA_INK_ONE_T=1" "4 queries as a prompt:GGML_FA_BIAS_DEC=3"; do echo "== $N nodes, ${w%%:*}"; bb $N 1,2,3,4 64 2048 ${w#*:}; row 64; done; echo "== 1 node"; bb 1 1,2,3,4 64 2048; row 64
      for q in 2 4; do bb $N $q 64 2048 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8; eval "$PRF" < $D/p | cut -c1-120; done; fi
    for w in "each over its own keys:X=1" "over all keys:GGML_FA_SPLIT=0"; do echo "== $N nodes, ${w%%:*}"; bb $N 1,2,4 8192 34000 ${w#*:}; row 8192; bb $N 2 32768 66500 ${w#*:}; row 32768; done
    echo "== $N nodes, 100k each"; bb $N 1,2 100000 201000; row 100000; exit 0; fi
  if [ $PART = tqT ] || [ $PART = tqU ]; then   # two users with 100k tokens each (Muse, Inkling)                     ~35 min
    for w in "each over its own keys:X=1" "over all keys:GGML_FA_SPLIT=0"; do echo "== $N nodes, ${w%%:*}"; grp $N env ${w#*:} timeout -s KILL 2400 $B/bin/llama-batched-bench -m @MODEL@ -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -kvu -c 201000 -b 1024 -ub 1024 -npp 100000 -ntg 128 -npl 2 > $D/o 2>&1; grep -vE "^ *[1-9]: " $D/o | sed 's/^ *0: *//' | grep -E "^\| *100000 " | cut -c1-140; done; exit 0; fi
  if [ $PART = tqW ]; then   # Inkling with the experts cut over the nodes too, against attention alone: log probability, 1 - 4 answers at once, reading, profile                     ~50 min
    PRF="awk '/=== GGML_OP_PROF/{n++; b[n]=\"\"} {b[n]=b[n]\"\\n\"\$0} END{c=split(b[n],L,\"\\n\"); k=0; for(j=1;j<=c&&k<16;j++) if(L[j]!=\"\"){print L[j]; k++}}'"
    bb() { local n=$1 q=$2 t=$3 c=$4; shift 4; grp $n env "$@" timeout -s KILL 1500 $B/bin/llama-batched-bench -m @MODEL@ -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -kvu -c $c -b 1024 -ub 1024 -npp $t -ntg 128 -npl $q > $D/o 2>&1; grep -vE "^ *[1-9]: " $D/o | sed 's/^ *0: *//' > $D/p; grep -E "^\\| *$t " $D/p | cut -c1-140; grep -hE "ASSERT|rror:" $D/o | sort -u | head -3 | cut -c1-200; }
    for x in 1 0; do export TP_EXPERTS=$x; rm -f $D/ok$N; srun --overlap -N $N --ntasks-per-node=1 rm -rf $TPL; echo "== $N nodes, experts cut: $x"
      echo "   log probability: $(grp $N timeout -s KILL 1500 $B/batch-nll @MODEL@ $D/p.txt 512 96 48 2>/dev/null | grep "NLL" | sed 's/^[0-9]*: //' | sort -u | cut -c1-90 | paste -sd'|' -)"; srun --overlap -N 1 -n 1 ls -la $TPL | awk '/gguf/{print "   " $5 / 1e9 " GB on the first node"}'
      bb $N 1,2,3,4 64 2048 X=1; bb $N 1,2,4 8192 34000 X=1; [ $x = 1 ] && { bb $N 2 32768 66500 X=1; bb $N 1,2,4 64 2048 GGML_XG_T=12; }
      for q in 1 2; do bb $N $q 64 2048 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 > /dev/null; eval "$PRF" < $D/p | cut -c1-120; done; done; exit 0; fi
  if [ $PART = tqH ]; then   # the output head cut over the nodes too: decode at 0 / 8k / 64k, log probability, profile at 8k                           ~35 min
    for r in 1 2; do for n in 2 $N; do for d in 0 8192 65536; do echo "   TP Muse, $n nodes, $d tokens, head cut: $(grp $n timeout -s KILL 1500 $BB -m @MODEL@ -p 0 -n 64 -d $d -b 2048 -ub 1024 -r 3 2>/dev/null | tg)"; done; done; done
    echo "   TP log probability, $N nodes: $(grp $N timeout -s KILL 1500 $B/batch-nll @MODEL@ $D/p.txt 512 96 48 2>/dev/null | grep "NLL 1 per batch:" | sed 's/^[0-9]*: //' | sort -u | cut -c1-70 | paste -sd'|' -)"
    grp $N env GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 900 $BB -m @MODEL@ -p 0 -n 128 -d 8192 -r 1 2>&1 | sed 's/^0: *//' | grep -vE "^ *[1-9]: " | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); k=0; for(j=1;j<=c&&k<34;j++) if(L[j]!=""){print L[j]; k++}}' | cut -c1-150; rm -rf $D; exit 0; fi
  if [ $PART = tqG ]; then   # norm, residual, norm as one node (GGML_NORM_CHAIN) off / on for 1, 2 and N nodes, then the sum by 8 / 48 threads; log probability; profile         ~35 min
    for r in 1 2; do for n in 1 2 $N; do for d in 0 8192; do for v in 0 1; do echo "   TP Muse, $n node(s), $d tokens, norm chain $v: $(grp $n env GGML_NORM_CHAIN=$v timeout -s KILL 900 $BB -m @MODEL@ -p 0 -n 64 -d $d -b 2048 -ub 1024 -r 3 2>/dev/null | tg)"; done; done; done; done
    for t in 8 16 48; do echo "   TP Muse, $N nodes, 8192 tokens, sum with $t threads: $(grp $N env GGML_XG_T=$t timeout -s KILL 900 $BB -m @MODEL@ -p 0 -n 64 -d 8192 -b 2048 -ub 1024 -r 3 2>$D/e | tg)"; grep -h XG_SUM $D/e | sort | head -1 | cut -c1-200; done
    for v in 0 1; do echo "   TP log probability, 1 node, norm chain $v: $(grp 1 env GGML_NORM_CHAIN=$v timeout -s KILL 1500 $B/batch-nll @MODEL@ $D/p.txt 512 96 48 2>/dev/null | grep "NLL 1 per batch:" | sort -u | cut -c1-70 | paste -sd'|' -)"; done
    grp $N env GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 900 $BB -m @MODEL@ -p 0 -n 128 -r 1 2>&1 | sed 's/^0: *//' | grep -vE "^ *[1-9]: " | grep -A24 "=== GGML_OP_PROF" | cut -c1-140; rm -rf $D; exit 0; fi
  if [ $PART = tqF ]; then   # the sum over the nodes: 1 thread and 32 bits / 4 threads / 4 threads and 16 bits / 8 threads and 16 bits; then log probability                   ~25 min
    for v in "1 0" "4 0" "4 1" "8 1"; do set -- $v; for n in 2 $N; do for d in 0 8192; do echo "   TP Muse, $n nodes, $d tokens, sum with $1 threads, 16 bits $2: $(grp $n env GGML_XG_T=$1 GGML_XG_F16=$2 timeout -s KILL 900 $BB -m @MODEL@ -p 0 -n 64 -d $d -b 2048 -ub 1024 -r 3 2>$D/e | tg)"; grep -h XG_SUM $D/e | sort | head -1 | cut -c1-200; done; done; done
    for h in 0 1; do echo "   TP log probability, $N nodes, 16 bits $h: $(grp $N env GGML_XG_F16=$h timeout -s KILL 1500 $B/batch-nll @MODEL@ $D/p.txt 512 96 48 2>/dev/null | grep "NLL 1 per batch:" | sed 's/^[0-9]*: //' | sort -u | cut -c1-70 | paste -sd'|' -)"; done; rm -rf $D; exit 0; fi
  if [ $PART = tqE ]; then   # where a token's time goes on 1, 2 and N nodes (op profile of node 0), at 0 and 8k; new 8-query attention off / on                                            ~20 min
    for n in 1 2 $N; do for d in 0 8192; do echo "== TP $n node(s), depth $d"
      grp $n env GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 900 $BB -m @MODEL@ -p 0 -n 128 -d $d -b 2048 -ub 1024 -r 1 >$D/o 2>&1; tg < $D/o; sed 's/^0: *//' $D/o | grep -vE "^ *[1-9]: " | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); k=0; for(j=1;j<=c&&k<34;j++) if(L[j]!=""){print L[j]; k++}}' | cut -c1-150; done; done
    for v in 0 1; do for d in 0 8192 65536; do echo "   TP Muse, $N nodes, $d tokens, GGML_FA_Q8=$v: $(grp $N env GGML_FA_Q8=$v timeout -s KILL 3000 $BB -m @MODEL@ -p 0 -n 64 -d $d -b 2048 -ub 1024 -r 2 2>/dev/null | tg)"; done; done; rm -rf $D; exit 0; fi
  case $PART in tqA|tqB) L="0 8192 65536"; NS="1 $N" ;; *) L=240000; NS=$N ;; esac
  for n in $NS; do for d in $L; do t0=$SECONDS; r=$(grp $n timeout -s KILL 7000 $BB -m @MODEL@ -p 0 -n 64 -d $d -b 2048 -ub 1024 -r 2 2>$D/e | tg)
    echo "   TP Muse, $n node(s), $d tokens in the context, each node: $r ($((SECONDS - t0)) s)"; grep -E "XG_SUM|xgroup:.*(no|cannot|lost|away)|ASSERT|srun: error|rror:" $D/e | sort | head -5 | cut -c1-230 | sed 's/^/      /'; done; done
  case $PART in tqA|tqB) for n in 1 $N; do echo "   TP log probability, $n node(s): $(grp $n timeout -s KILL 1500 $B/batch-nll @MODEL@ $D/p.txt 512 96 48 2>/dev/null | grep "NLL 1 per batch:" | sed 's/^[0-9]*: //' | sort -u | cut -c1-70 | paste -sd'|' -)"; grp $n timeout -s KILL 600 $BB -m @MODEL@ -p 1024,4096 -n 0 -ub 1024 -b 2048 -r 1 2>/dev/null | tg | sed 's/^/   TP reading 1024, 4096: /'; done ;; esac
  rm -rf $D ;;
ncA)
  # norm, residual, norm as one node (GGML_NORM_CHAIN) off / on, one node, no drafts                                                                  ~40 min
  for m in "$M" $HOME/models/muse-glimmer15/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf $(ls $HOME/models/inkling2-mini/*NVFP4*.gguf | head -1); do for d in 0 8192; do for v in 0 1 0 1; do
    echo "   $(basename $m .gguf | cut -c1-28), $d tokens, norm chain $v: $(GGML_NORM_CHAIN=$v GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 ${BENCH/-m $M/-m $m} -p 0 -n 128 -d $d -b 2048 -ub 1024 -r 2 -o jsonl 2>/dev/null | python3 -c "import sys,json; print(' '.join('%.2f tok/s' % json.loads(l)['avg_ts'] for l in sys.stdin if l.startswith('{')))")"; done; done; done ;;
tqY|tqZ)
  # tqX for the 4-node groups (tensor parallelism; 5 nodes: the client on the last one): why answers of mixed work are slower than in llama-batched-bench (Inkling about 28 tok/s each at 1.7 at once in a020, bench 45): the bench, then the server
  # with a small cache and with production's settings, random words / real code / real prose, times per pass. tqY Muse, tqZ Inkling                                                     ~45 min each
  N=4; HL=($(scontrol show hostnames "$SLURM_JOB_NODELIST")); HC=${HL[4]}; H=$(IFS=,; echo "${HL[*]:0:4}"); D=$HOME/tqy-$PART-$$; mkdir -p $D; TPL=/tmp/$USER/tp-$SLURM_JOB_ID; PD_KEY=$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n'); export PD_KEY; export CHAT_KW='{ "reasoning_effort": "low" }'
  if [ $PART = tqY ]; then MM=$HOME/models/muse-glimmer15/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; BU=1024; else MM=$HOME/models/inkling2-mini/Inkling-2-Mini-NVFP4.gguf; BU=512; fi
  clang++ -O2 -mcpu=a64fx -std=c++17 -Iggml/include a64fx/tools/tp-split.cpp $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a -fopenmp -ldl -lm $( [ -e /usr/lib64/libibverbs.so ] && echo -libverbs ) -o $D/tps || exit 1
  g() { srun --overlap -K -N $N -w $H --ntasks-per-node=1 -c 48 "$@"; }; g bash -c "mkdir -p $TPL && $D/tps $MM $TPL/m $N \$SLURM_PROCID" 2>&1 | grep -v " cut over " | sort -u | sed 's/^/   /' | cut -c1-160
  echo "== llama-batched-bench"; cat > $D/bb.sh <<'R'
#!/bin/bash
export GGML_XG_RANK=$SLURM_PROCID; f=$1; shift; exec "$@" -m $f/m-tp${SLURM_PROCID}of4.gguf
R
  chmod +x $D/bb.sh; g -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs GGML_XG_HOSTS=$H GGML_XG_PORT=29930 $D/bb.sh $TPL $B/bin/llama-batched-bench -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -kvu -c 16384 -b $BU -ub $BU -npp 1024 -ntg 128 -npl 1,2,3,4 2>&1 | grep -E "^0: *\| *1024 " | cut -c1-140
  for v in "small cache:32768:LLAMA_SLOT_CACHE=0:--cache-ram 0 --ctx-checkpoints 1" "as in production:996352:LLAMA_SLOT_CACHE=1 LLAMA_CACHE_DISK=/tmp/$USER/tpc-$SLURM_JOB_ID LLAMA_CACHE_DISK_MIB=100000:--cache-ram 1 --ctx-checkpoints 4"; do IFS=: read name C e x <<< "$v"
    g -l env $e LLAMA_SERVER_PROF=1 LLAMA_DECODE_PROF=2 GGML_SDOT_NUMA_MOVE=1 GGML_MLOCK_BUFFERS=64 LLAMA_API_KEY=$PD_KEY PIPE_LINK=verbs TP_HOSTS=$H $B/bin/llama-server -m $TPL/m-tp0of$N.gguf -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mlock -c $C -b $BU -ub $BU -np 4 --kv-unified $x --jinja --host 0.0.0.0 --port 18091 > $D/d.log 2>&1 & PB=$!
    ok=0; for i in $(seq 700); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' http://${HL[0]}:18091/health)" = 200 ] && { ok=1; break; }; kill -0 $PB 2>/dev/null || break; sleep 1; done; echo "== server, $name"; [ $ok = 1 ] || { tail -n 6 $D/d.log | cut -c1-200; continue; }
    srun --overlap -N 1 -w $HC --ntasks-per-node=1 -c 8 --export=ALL timeout -s KILL 1200 python3 a64fx/tools/at-once.py http://${HL[0]}:18091 1,2,3,4 chat,code,prose 700 300 2>&1 | cut -c1-200
    grep -h "^0:.*prof:" $D/d.log | sed 's/.*prof: /   /' | awk 'NR % 3 == 1' | head -n 16; stop_srun $PB; grep -h "^0:.*LLAMA_DECODE_PROF" $D/d.log | cut -c1-330; sleep 3; done; g rm -rf $TPL /tmp/$USER/tpc-$SLURM_JOB_ID; rm -rf $D ;;
tqX)
  # Why an answer among others is slower from the server than in llama-batched-bench: Qwen4 on one node, the client on another; where a pass goes (LLAMA_SERVER_PROF), 48 / 47 threads          ~35 min
  set -- $(scontrol show hostnames "$SLURM_JOB_NODELIST"); HA=$1; HC=$2; O=$HOME/tqx-$$; mkdir -p $O; PD_KEY=$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n'); export PD_KEY
  echo "== llama-batched-bench"; srun --overlap -N 1 -w $HA --ntasks-per-node=1 -c 48 env GGML_SDOT_NUMA_MOVE=1 $B/bin/llama-batched-bench -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -kvu -c 16384 -b 2048 -ub 1024 -npp 1024 -ntg 128 -npl 1,2,3,4 2>&1 | grep -E "^\| *1024 " | cut -c1-140
  for v in "48 threads:48:0xFFFFFFFFFFFF:X=1" "48 threads, large cache, idle conversations kept:48:0xFFFFFFFFFFFF:LLAMA_SLOT_CACHE=1" "47 threads:47:0x7FFFFFFFFFFF:X=1" "44 threads:44:0x7FF7FF7FF7FF:X=1"; do IFS=: read name t mask e <<< "$v"; C=32768; [ "$e" = LLAMA_SLOT_CACHE=1 ] && C=249088
    srun --overlap -N 1 -w $HA --ntasks-per-node=1 -c 48 env $e LLAMA_SERVER_PROF=1 LLAMA_DECODE_PROF=2 MALLOC_ARENA_MAX=2 GGML_SDOT_NUMA_MOVE=1 GGML_MLOCK_BUFFERS=64 LLAMA_API_KEY=$PD_KEY $B/bin/llama-server -m $M -t $t -C $mask --cpu-strict 1 --poll 100 -fa on -lm mlock -c $C -b 1024 -ub 1024 -np 4 --kv-unified --cache-ram 0 --jinja --host 0.0.0.0 --port 18091 --threads-http 24 --ctx-checkpoints 1 > $O/d.log 2>&1 & PB=$!
    for i in $(seq 600); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' http://$HA:18091/health)" = 200 ] && break; sleep 1; done; echo "== server, $name"
    srun --overlap -N 1 -w $HC --ntasks-per-node=1 -c 8 --export=ALL timeout -s KILL 900 python3 a64fx/tools/at-once.py http://$HA:18091 1,2,3,4 raw,stream,chat 2>&1 | cut -c1-200
    grep -h "prof:" $O/d.log | sed 's/.*prof: /   /' | sort | uniq | awk 'NR % 4 == 1' | head -n 14; stop_srun $PB; grep -h "LLAMA_DECODE_PROF" $O/d.log | cut -c1-330; sleep 3; done; rm -rf $O ;;
tqV)
  # Qwen4, several answers at once on one node: speeds, each change of s042 - s045 off, profile                     ~25 min
  O=/tmp/$USER-tqv-$$; bb() { local q=$1 t=$2 c=$3; shift 3; env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 1500 $B/bin/llama-batched-bench -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -kvu -c $c -b 2048 -ub 1024 -npp $t -ntg 128 -npl $q > $O 2>&1; grep -E "^\\| *$t " $O | cut -c1-140; }
  for w in "as is:X=1" "attention over all keys:GGML_FA_SPLIT=0" "rows quantized by every thread, 2 accumulators:GGML_SDOT_SKT_CQ=0 GGML_SDOT_KT_ACC=2 GGML_SDOT_KT_ACC44=0"; do echo "== Qwen4, 1 node, ${w%%:*}"; bb 1,2,3,4,8 64 2048 ${w#*:}; bb 1,2,4 8192 34000 ${w#*:}; done
  echo "== 32k each"; bb 1,2,4 32768 133000
  for q in 1 2 4; do bb $q 64 2048 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 > /dev/null; awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); k=0; for(j=1;j<=c&&k<28;j++) if(L[j]!=""){print L[j]; k++}}' $O | cut -c1-120; done; rm -f $O ;;
tqQ)
  # Qwen4 (8 queries on a key head too): the new attention kernel off / on behind long contexts, one node                                          ~45 min
  for d in 32768 131072; do for v in 0 1; do echo "   Qwen4, 1 node, $d tokens in the context, GGML_FA_Q8=$v: $(GGML_FA_Q8=$v GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 2400 $BENCH -p 0 -n 64 -d $d -b 2048 -ub 1024 -r 2 -o jsonl 2>/dev/null | python3 -c "import sys,json; print(' '.join('%.2f tok/s' % json.loads(l)['avg_ts'] for l in sys.stdin if l.startswith('{')))")"; done; done ;;
dsP5f)
  # Expert parallelism, first version: the same model in lockstep on 1 / 2 / 4 nodes (GGML_XG_HOSTS), each computes every 2nd / 4th of the 8
  # selected experts of a decode token, the parts (8 KB) by RDMA write. Speed with 0 and 32k of context, engine phases, and the log
  # probability of a real text: the same on every node of a group, and as good as on one node                                  ~30 min
  H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); echo "   hosts $H"; D=$HOME/dsp5f-$$; mkdir -p $D; cat docs/*.md README.md 2>/dev/null | head -c 60000 > $D/p.txt
  grp() { local n=$1 hs; shift; hs=$(echo $H | cut -d, -f1-$n); PORT=$(( ${PORT:-29800} + 8 )); [ $n = 1 ] && { srun --overlap -N 1 -n 1 -c 48 -w $hs env GGML_SDOT_NUMA_MOVE=1 "$@"; return; }
    srun --overlap -K -N $n --ntasks-per-node=1 -c 48 -w $hs -l env GGML_SDOT_NUMA_MOVE=1 GGML_XG_HOSTS=$hs GGML_XG_PORT=$PORT "$@"; }
  tg() { python3 -c "import sys,json; [print('%.2f' % json.loads(l[l.index('{'):])['avg_ts'], end=' ') for l in sys.stdin if '{' in l and 'avg_ts' in l]; print('tok/s')"; }
  for r in 1 2; do for n in 1 2 4; do for d in 0 32768; do printf "   %d node(s), %5d context, tok/s on each node: " $n $d
    grp $n timeout -s KILL 600 $BENCH -p 0 -n 64 -d $d -ub 1024 -r $([ $d = 0 ] && echo 3 || echo 1) -o jsonl 2>$D/e | tg; grep -E "xgroup|srun: error" $D/e | grep -v "node . of" | head -3 | sed 's/^/      /'; done; done; done
  for n in 1 2 4; do echo "== engine phases, $n node(s)"; grp $n env GGML_MOE_PROF=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 1 2>&1 | sed 's/^0: //' | grep -vE "^[1-3]: " | grep -E "^ +(B|C|A)[: 1-9]|group:|per call \(thread 0" | cut -c1-130 | head -n 16 | sed 's/^/   /'; done
  for n in 1 2 4; do echo "== log probability, $n node(s)"; grp $n timeout -s KILL 900 $B/batch-nll $M $D/p.txt 512 128 48 2>/dev/null | grep "NLL 1 per batch:" | sort -u -k2 | cut -c1-60 | sed 's/^/   /'; done
  rm -rf $D ;;
dsP5e)
  # p039: the batch sizes differ from the first forced step on, whichever engine is off. Is it one path that is less exact, or do 8-bit
  # activations turn any change of the input into the same noise? One token per batch, the rotary base times 1 + 1e-6 and 1 + 1e-4  ~8 min
  if [ -x $B/batch-nll ]; then
    D=$HOME/dsp5e-$$; mkdir -p $D; cat docs/*.md README.md 2>/dev/null | head -c 60000 > $D/p.txt
    GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $B/batch-nll $M $D/p.txt 512 256 48 2>&1 | grep -E "^(NLL|PAIR|rotary)|fail|short" | sed 's/^/   /'; rm -rf $D
  fi ;;
dsP5c)
  # Expert parallelism, step (c): the cost of one exchange between 2 and 4 nodes (RDMA write + flag, one thread spinning)     ~3 min
  if [ -x $B/bench-xchg ]; then
    H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); echo "   hosts $H"
    for n in 2 4; do srun -N 4 --ntasks-per-node=1 env PIPE_HOSTS=$H XCHG_NODES=$n PIPE_PORT=$((29700 + n * 10)) timeout -s KILL 200 taskset -c 12 $B/bench-xchg 20000 2>&1 | sed 's/^/   /'; done
  fi ;;
dsP5d)
  # p037: batches of 2 / 4 / 8 give other first choices in 4.4% of the positions (rms 0.23 in log p), far more than rounding, though the
  # mean log probability is the same. Between which batch sizes, from the first step on? Then with engines switched off, one at a time ~25 min
  if [ -x $B/batch-nll ]; then
    D=$HOME/dsp5d-$$; mkdir -p $D; cat docs/*.md README.md 2>/dev/null | head -c 60000 > $D/p.txt
    for e in "X=0" "LLAMA_FFN_HALF=0" "LLAMA_MIXER_HALF=0" "LLAMA_FFN_HALF=0 LLAMA_MIXER_HALF=0" "LLAMA_FFN_HALF=0 LLAMA_MIXER_HALF=0 GGML_SDOT_MOE_OP=0" "GGML_SDOT_FA=0" "GGML_CPU_DISABLE_FUSION=1"; do echo "== $e"
      env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $B/batch-nll $M $D/p.txt 512 48 48 2>&1 | grep -E "^(NLL|PAIR)|fail|short" | sed 's/^/   /'; done
    rm -rf $D
  fi ;;
dsP5a)
  # Timeline of a decode batch of 2 and 4 sequences on stage 1 with the multi-sequence delta-net engine, at 2k and 64k: what is left ~15 min
  if [ -x $B/pipe-node ]; then
    D=$HOME/dsp5a-$$; mkdir -p $D; cat docs/*.md docs/*/*.md README.md src/*.cpp ggml/src/ggml-cpu/*.cpp common/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
    H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}; echo "   hosts $H"
    cat > $D/st.py <<'PY'
import re, sys
from collections import defaultdict
c = defaultdict(list); at = []
for l in open(sys.argv[1], errors="replace"):
    m = re.search(r"DSTEP stage (\d+) seq \d+ step (-?\d+): prep [\d.]+ compute ([\d.]+) out [\d.]+ at ([\d.]+)", l)
    if m:
        c[int(m[1])].append(float(m[3]))
        if m[1] == "0" and " seq 0 " in l: at.append(float(m[4]))
med = lambda v: sorted(v)[len(v) // 2] if v else 0
for s in sorted(c):
    v = c[s]; print("      stage %d compute ms: first 6: %s | steps 16+: p50 %.2f p90 %.2f max %.1f | sum of all %.0f" % (s, " ".join("%.1f" % x for x in v[:6]), med(v[16:]), sorted(v[16:])[int(.9 * len(v[16:]))] if len(v) > 17 else 0, max(v[16:] or [0]), sum(v)))
p = [b - a for a, b in zip(at, at[1:])]
if len(p) > 20: print("      step period ms: first 6: %s | steps 16+: p50 %.2f = %.1f tok/s, mean %.2f = %.1f tok/s" % (" ".join("%.1f" % x for x in p[:6]), med(p[16:]), 1000 / med(p[16:]), sum(p[16:]) / len(p[16:]), 1000 * len(p[16:]) / sum(p[16:])))
PY
    run() { local lab=$1 nn=$2 cu=$3 np=$4; shift 4; local w="-N $nn"; [ $nn = 1 ] && w="-N 1 -w $H1"
      srun $w --ntasks-per-node=1 env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_LOG=2 "$@" bash -c 'export GGML_TL_FILE='$D'/tl$SLURM_PROCID.csv; exec timeout -s KILL 900 '"$B/pipe-node $M $cu $np ${GEN:-160} 48 1024 $D/p.txt" > $D/o 2> $D/e
      local rc=$?; grep RESULT $D/o | sed "s/^/   $lab: /"; grep -q RESULT $D/o || { echo "   $lab: no result, exit $rc"; grep -v STEP $D/e | tail -n 5 | cut -c1-200 | sed 's/^/      err: /'; }
      python3 $D/st.py $D/e; }
    pr() { grep -h "DECODE_PROF one" $D/e | sed 's/.*one-token decodes/      host profile: decodes/' | cut -c1-230; }
    for np in 2048 65536; do for P in 8 16; do [ $np = 65536 ] && [ $P = 16 ] && continue
      run "$np tokens, $((P / 4)) per batch" 4 10,21,32 $np PIPE_SEQS=$P PIPE_GROUPS=4 GGML_TL=$((P * np / 1024 + 60))
      echo "== timeline stage 1, $np tokens, $((P / 4)) per batch"; python3 a64fx/tools/tl-analyze.py tl $D/tl1.csv 2>&1 | head -n 32 | sed 's/^/   /'; rm -f $D/tl*
    done; done
    rm -rf $D
  fi ;;
dsP5b)
  # Quality of batched decoding: the text's own next tokens, 8 sequences, 1 / 2 / 4 / 8 per batch: log probability against one per batch.
  # One node, defaults, then the delta-net engine for one sequence only                                                    ~10 min
  if [ -x $B/batch-nll ]; then
    D=$HOME/dsp5b-$$; mkdir -p $D; cat docs/*.md README.md 2>/dev/null | head -c 60000 > $D/p.txt
    for e in "LLAMA_MIXER_MS=16" "LLAMA_MIXER_MS=1 GGML_LI_VIS=0"; do echo "== $e"
      env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $B/batch-nll $M $D/p.txt 512 256 48 2>&1 | grep -E "^NLL|fail|short" | sed 's/^/   /'; done
    rm -rf $D
  fi ;;
dsP4z)
  # Cached prompts on every stage's SSD across launches (LLAMA_CACHE_DISK). Three chats of 150k / 32k / 4k tokens, the server ends, the
  # files leave the page cache, a new launch goes on with the second turns; the same second turns without a cache for the time and
  # the answers; then the three chats while the server runs with one slot, so that each pushes the last one out              ~25 min
  [ -x $B/bin/llama-server ] || { echo "llama-server not built"; exit 0; }
  D=$HOME/dsp4z-$$; mkdir -p $D; CC=a64fx/tools/pipe-chat-cache.py; SD=$LLAMA_STAGE_DIR/pcache-dsp4z
  cat docs/*.md docs/*/*.md README.md src/*.cpp ggml/src/ggml-cpu/*.cpp common/*.cpp 2>/dev/null | head -c 1600000 > $D/text
  H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}; echo "   hosts $H"; U=http://$H1:18080
  each() { srun --overlap -N 4 --ntasks-per-node=1 bash -c "$1"; }
  each "rm -rf $SD; mkdir -p $SD"
  up() { local lab=$1 np=$2; shift 2; srun --overlap -K -N 4 --ntasks-per-node=1 -c 48 -l env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_CUTS=10,21,32 "$@" $B/bin/llama-server -m $M -t 48 -C 0xFFFFFFFFFFFF \
      --cpu-strict 1 --poll 100 -fa on -lzm auto -c $((np * 196608)) -b 1024 -ub 1024 -np $np -no-kvu --ctx-checkpoints 4 --cache-ram 1024 --jinja --host 0.0.0.0 --port 18080 > $D/$lab.log 2>&1 & P=$!
    local T=$SECONDS; for i in $(seq 900); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $U/health)" = 200 ] && { echo "   $lab: ready after $((SECONDS - T)) s"; return 0; }
      kill -0 $P 2>/dev/null || break; sleep 1; done; echo "   $lab: NOT READY"; tail -n 15 $D/$lab.log | cut -c1-220 | sed 's/^/      | /'; return 1; }
  down() { local T=$SECONDS; srun --overlap -N 1 -n 1 -w $H1 pkill -INT -u $USER -x llama-server; for i in $(seq 120); do kill -0 $P 2>/dev/null || break; sleep 1; done
      kill -0 $P 2>/dev/null && { echo "   $1: did not end by itself"; kill $P; }; wait $P 2>/dev/null; echo "   $1: ended after $((SECONDS - T)) s"
      grep -h -E "SSD|whole on all|no longer has|damaged|straight to|from SSD|abort|failed" $D/$1.log | sed 's/^ *\([0-9]*\): [0-9.]* [IWE] /\1: /' | cut -c1-210 | sort | tail -n 22 | sed 's/^/      /'; }
  C="LLAMA_CACHE_DISK=$SD LLAMA_CACHE_DISK_MIB=65536"
  up first 4 $C && timeout -s KILL 900 python3 $CC first $U $D/text $D/st.json 150000,32000,4000 | sed 's/^/   /'; down first
  each "for f in $SD/*.bin; do dd if=\$f of=/dev/null iflag=nocache count=0 2>/dev/null; done; echo \"      \$(hostname -s): \$(ls $SD/*.bin | wc -l) files, \$(du -sm $SD | cut -f1) MiB\""
  up again 4 $C && timeout -s KILL 900 python3 $CC go $U $D/st.json $D/a.json | sed 's/^/   again: /'; down again
  up nocache 4 X=1 && timeout -s KILL 900 python3 $CC go $U $D/st.json $D/n.json | sed 's/^/   no cache: /'; down nocache
  python3 $CC compare $D/n.json $D/a.json | sed 's/^/   /'
  each "rm -rf $SD; mkdir -p $SD"
  up oneslot 1 $C && { timeout -s KILL 900 python3 $CC first $U $D/text $D/s1.json 150000,32000,4000 | sed 's/^/   one slot: /'; timeout -s KILL 900 python3 $CC go $U $D/s1.json | sed 's/^/   one slot: /'; }; down oneslot
  each "rm -rf $SD"; rm -rf $D ;;
dsP4y)
  # Several sequences per batch: the delta-net engine for NS sequences and the balanced indexer, off (as before) and on. 2k with 1 / 2 / 4 per
  # batch, 128k with 2 per batch, then 8 users with 192k each (1.5M tokens of context). Tokens of the first 4 sequences: 2 per batch
  # against 1 per batch                                                                                                        ~50 min
  if [ -x $B/pipe-node ]; then
    D=$HOME/dsp4y-$$; mkdir -p $D; cat docs/*.md docs/*/*.md README.md src/*.cpp ggml/src/ggml-cpu/*.cpp common/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
    H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}; echo "   hosts $H"
    cat > $D/st.py <<'PY'
import re, sys
from collections import defaultdict
c = defaultdict(list); at = []
for l in open(sys.argv[1], errors="replace"):
    m = re.search(r"DSTEP stage (\d+) seq \d+ step (-?\d+): prep [\d.]+ compute ([\d.]+) out [\d.]+ at ([\d.]+)", l)
    if m:
        c[int(m[1])].append(float(m[3]))
        if m[1] == "0" and " seq 0 " in l: at.append(float(m[4]))
med = lambda v: sorted(v)[len(v) // 2] if v else 0
for s in sorted(c):
    v = c[s]; print("      stage %d compute ms: first 6: %s | steps 16+: p50 %.2f p90 %.2f max %.1f | sum of all %.0f" % (s, " ".join("%.1f" % x for x in v[:6]), med(v[16:]), sorted(v[16:])[int(.9 * len(v[16:]))] if len(v) > 17 else 0, max(v[16:] or [0]), sum(v)))
p = [b - a for a, b in zip(at, at[1:])]
if len(p) > 20: print("      step period ms: first 6: %s | steps 16+: p50 %.2f = %.1f tok/s, mean %.2f = %.1f tok/s" % (" ".join("%.1f" % x for x in p[:6]), med(p[16:]), 1000 / med(p[16:]), sum(p[16:]) / len(p[16:]), 1000 * len(p[16:]) / sum(p[16:])))
PY
    run() { local lab=$1 nn=$2 cu=$3 np=$4; shift 4; local w="-N $nn"; [ $nn = 1 ] && w="-N 1 -w $H1"
      srun $w --ntasks-per-node=1 env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_LOG=2 "$@" bash -c 'export GGML_TL_FILE='$D'/tl$SLURM_PROCID.csv; exec timeout -s KILL 1500 '"$B/pipe-node $M $cu $np ${GEN:-160} 48 1024 $D/p.txt" > $D/o 2> $D/e
      local rc=$?; grep RESULT $D/o | sed "s/^/   $lab: /"; grep -q RESULT $D/o || { echo "   $lab: no result, exit $rc"; grep -v STEP $D/e | tail -n 5 | cut -c1-200 | sed 's/^/      err: /'; }
      python3 $D/st.py $D/e; }
    pr() { grep -h "DECODE_PROF one" $D/e | sed 's/.*one-token decodes/      host profile: decodes/' | cut -c1-230; }
    OFF="LLAMA_MIXER_MS=1 GGML_LI_VIS=0"
    run "2k, 4 users" 4 10,21,32 2048 PIPE_SEQS=4 PIPE_GROUPS=4; grep "^TOK" $D/o | cut -d' ' -f2-4 | sort > $D/t1
    run "2k, 8 users, before" 4 10,21,32 2048 PIPE_SEQS=8 PIPE_GROUPS=4 $OFF; grep "^TOK" $D/o | cut -d' ' -f2-4 | sort > $D/t0
    run "2k, 8 users, now" 4 10,21,32 2048 PIPE_SEQS=8 PIPE_GROUPS=4; grep "^TOK" $D/o | cut -d' ' -f2-4 | sort > $D/t2
    echo "   tokens of 4 sequences the same as with 1 per batch: before $(comm -12 $D/t1 $D/t0 | wc -l), now $(comm -12 $D/t1 $D/t2 | wc -l) of $(wc -l < $D/t1)"
    run "2k, 16 users, before" 4 10,21,32 2048 PIPE_SEQS=16 PIPE_GROUPS=4 $OFF
    run "2k, 16 users, now" 4 10,21,32 2048 PIPE_SEQS=16 PIPE_GROUPS=4
    run "128k, 8 users, now" 4 10,21,32 131072 PIPE_SEQS=8 PIPE_GROUPS=4
    run "192k, 8 users, now" 4 10,21,32 196608 PIPE_SEQS=8 PIPE_GROUPS=4; grep "^MEM" $D/e | sort | sed 's/^/      /'
    rm -rf $D
  fi ;;
dsP4x)
  # p032: a stage takes 4.0-4.5 ms for a batch of one token, 7.2-8.3 ms for two (two sequences). Timeline by op of a decode batch of 1, 2 and
  # 4 sequences on stage 1, at 2k and at 64k (graph number: prompt chunks of all sequences, then +60)                             ~20 min
  if [ -x $B/pipe-node ]; then
    D=$HOME/dsp4x-$$; mkdir -p $D; cat docs/*.md docs/*/*.md README.md src/*.cpp ggml/src/ggml-cpu/*.cpp common/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
    H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}; echo "   hosts $H"
    cat > $D/st.py <<'PY'
import re, sys
from collections import defaultdict
c = defaultdict(list); at = []
for l in open(sys.argv[1], errors="replace"):
    m = re.search(r"DSTEP stage (\d+) seq \d+ step (-?\d+): prep [\d.]+ compute ([\d.]+) out [\d.]+ at ([\d.]+)", l)
    if m:
        c[int(m[1])].append(float(m[3]))
        if m[1] == "0" and " seq 0 " in l: at.append(float(m[4]))
med = lambda v: sorted(v)[len(v) // 2] if v else 0
for s in sorted(c):
    v = c[s]; print("      stage %d compute ms: first 6: %s | steps 16+: p50 %.2f p90 %.2f max %.1f | sum of all %.0f" % (s, " ".join("%.1f" % x for x in v[:6]), med(v[16:]), sorted(v[16:])[int(.9 * len(v[16:]))] if len(v) > 17 else 0, max(v[16:] or [0]), sum(v)))
p = [b - a for a, b in zip(at, at[1:])]
if len(p) > 20: print("      step period ms: first 6: %s | steps 16+: p50 %.2f = %.1f tok/s, mean %.2f = %.1f tok/s" % (" ".join("%.1f" % x for x in p[:6]), med(p[16:]), 1000 / med(p[16:]), sum(p[16:]) / len(p[16:]), 1000 * len(p[16:]) / sum(p[16:])))
PY
    run() { local lab=$1 nn=$2 cu=$3 np=$4; shift 4; local w="-N $nn"; [ $nn = 1 ] && w="-N 1 -w $H1"
      srun $w --ntasks-per-node=1 env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_LOG=2 "$@" bash -c 'export GGML_TL_FILE='$D'/tl$SLURM_PROCID.csv; exec timeout -s KILL 900 '"$B/pipe-node $M $cu $np ${GEN:-160} 48 1024 $D/p.txt" > $D/o 2> $D/e
      local rc=$?; grep RESULT $D/o | sed "s/^/   $lab: /"; grep -q RESULT $D/o || { echo "   $lab: no result, exit $rc"; grep -v STEP $D/e | tail -n 5 | cut -c1-200 | sed 's/^/      err: /'; }
      python3 $D/st.py $D/e; }
    pr() { grep -h "DECODE_PROF one" $D/e | sed 's/.*one-token decodes/      host profile: decodes/' | cut -c1-230; }
    for np in 2048 65536; do for P in 4 8 16; do [ $np = 65536 ] && [ $P = 16 ] && continue
      run "$np tokens, $((P / 4)) per batch" 4 10,21,32 $np PIPE_SEQS=$P PIPE_GROUPS=4 GGML_TL=$((P * np / 1024 + 60))
      echo "== timeline stage 1, $np tokens, $((P / 4)) per batch"; python3 a64fx/tools/tl-analyze.py tl $D/tl1.csv 2>&1 | head -n 32 | sed 's/^/   /'; rm -f $D/tl*
    done; done
    rm -rf $D
  fi ;;
dsP4w)
  # dsP4v with the decode work area fixed (no 1.3 GiB buffer, no reallocation when the graph grows): 256k over 320 steps (crosses a graph
  # change), first steps, then the production loads: 4 users with 256k each, 8 users with 128k each (2 per batch); memory per stage ~40 min
  if [ -x $B/pipe-node ]; then
    D=$HOME/dsp4w-$$; mkdir -p $D; cat docs/*.md docs/*/*.md README.md src/*.cpp ggml/src/ggml-cpu/*.cpp common/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
    H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}; echo "   hosts $H"
    cat > $D/st.py <<'PY'
import re, sys
from collections import defaultdict
c = defaultdict(list); at = []
for l in open(sys.argv[1], errors="replace"):
    m = re.search(r"DSTEP stage (\d+) seq \d+ step (-?\d+): prep [\d.]+ compute ([\d.]+) out [\d.]+ at ([\d.]+)", l)
    if m:
        c[int(m[1])].append(float(m[3]))
        if m[1] == "0" and " seq 0 " in l: at.append(float(m[4]))
med = lambda v: sorted(v)[len(v) // 2] if v else 0
for s in sorted(c):
    v = c[s]; print("      stage %d compute ms: first 6: %s | steps 16+: p50 %.2f p90 %.2f max %.1f | sum of all %.0f" % (s, " ".join("%.1f" % x for x in v[:6]), med(v[16:]), sorted(v[16:])[int(.9 * len(v[16:]))] if len(v) > 17 else 0, max(v[16:] or [0]), sum(v)))
p = [b - a for a, b in zip(at, at[1:])]
if len(p) > 20: print("      step period ms: first 6: %s | steps 16+: p50 %.2f = %.1f tok/s, mean %.2f = %.1f tok/s" % (" ".join("%.1f" % x for x in p[:6]), med(p[16:]), 1000 / med(p[16:]), sum(p[16:]) / len(p[16:]), 1000 * len(p[16:]) / sum(p[16:])))
PY
    run() { local lab=$1 nn=$2 cu=$3 np=$4; shift 4; local w="-N $nn"; [ $nn = 1 ] && w="-N 1 -w $H1"
      srun $w --ntasks-per-node=1 env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_LOG=2 "$@" bash -c 'export GGML_TL_FILE='$D'/tl$SLURM_PROCID.csv; exec timeout -s KILL 900 '"$B/pipe-node $M $cu $np ${GEN:-160} 48 1024 $D/p.txt" > $D/o 2> $D/e
      local rc=$?; grep RESULT $D/o | sed "s/^/   $lab: /"; grep -q RESULT $D/o || { echo "   $lab: no result, exit $rc"; grep -v STEP $D/e | tail -n 5 | cut -c1-200 | sed 's/^/      err: /'; }
      python3 $D/st.py $D/e; }
    pr() { grep -h "DECODE_PROF one" $D/e | sed 's/.*one-token decodes/      host profile: decodes/' | cut -c1-230; }
    mem() { grep "^MEM" $D/e | sort | sed 's/^/      /'; grep -h "work buffer allocated" $D/e | sort | uniq -c | tail -n 3 | cut -c1-120; }
    run "128k, 4 stages" 4 10,21,32 131072 PIPE_SEQS=1
    GEN=320 run "256k, 4 stages, 320 steps" 4 10,21,32 260000 PIPE_SEQS=1 GGML_ALLOC_LOG=1; mem
    run "4 users 256k, 4 stages" 4 10,21,32 260000 PIPE_SEQS=4 PIPE_GROUPS=4; mem
    run "8 users 128k, 4 stages" 4 10,21,32 131072 PIPE_SEQS=8 PIPE_GROUPS=4; mem
    rm -rf $D
  fi ;;
dsP4v)
  # After dsP4u: steady decode 55 tok/s at 128k, 45 at 256k on 4 stages; at 256k a stage took 5.5 ms, its graph 4.0: the k-pool input lists
  # were rebuilt for the whole context per token and stage. Now kept across batches (LLAMA_KPOOL_CACHE=0: as before). 2k / 128k / 256k,
  # 256k rebuilt, host profile of each stage; 4 users with 256k each (production target)                                       ~40 min
  if [ -x $B/pipe-node ]; then
    D=$HOME/dsp4v-$$; mkdir -p $D; cat docs/*.md docs/*/*.md README.md src/*.cpp ggml/src/ggml-cpu/*.cpp common/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
    H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}; echo "   hosts $H"
    cat > $D/st.py <<'PY'
import re, sys
from collections import defaultdict
c = defaultdict(list); at = []
for l in open(sys.argv[1], errors="replace"):
    m = re.search(r"DSTEP stage (\d+) seq \d+ step (-?\d+): prep [\d.]+ compute ([\d.]+) out [\d.]+ at ([\d.]+)", l)
    if m:
        c[int(m[1])].append(float(m[3]))
        if m[1] == "0" and " seq 0 " in l: at.append(float(m[4]))
med = lambda v: sorted(v)[len(v) // 2] if v else 0
for s in sorted(c):
    v = c[s]; print("      stage %d compute ms: first 6: %s | steps 16+: p50 %.2f p90 %.2f max %.1f | sum of all %.0f" % (s, " ".join("%.1f" % x for x in v[:6]), med(v[16:]), sorted(v[16:])[int(.9 * len(v[16:]))] if len(v) > 17 else 0, max(v[16:] or [0]), sum(v)))
p = [b - a for a, b in zip(at, at[1:])]
if len(p) > 20: print("      step period ms: first 6: %s | steps 16+: p50 %.2f = %.1f tok/s, mean %.2f = %.1f tok/s" % (" ".join("%.1f" % x for x in p[:6]), med(p[16:]), 1000 / med(p[16:]), sum(p[16:]) / len(p[16:]), 1000 * len(p[16:]) / sum(p[16:])))
PY
    run() { local lab=$1 nn=$2 cu=$3 np=$4; shift 4; local w="-N $nn"; [ $nn = 1 ] && w="-N 1 -w $H1"
      srun $w --ntasks-per-node=1 env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_LOG=2 "$@" bash -c 'export GGML_TL_FILE='$D'/tl$SLURM_PROCID.csv; exec timeout -s KILL 900 '"$B/pipe-node $M $cu $np 160 48 1024 $D/p.txt" > $D/o 2> $D/e
      local rc=$?; grep RESULT $D/o | sed "s/^/   $lab: /"; grep -q RESULT $D/o || { echo "   $lab: no result, exit $rc"; grep -v STEP $D/e | tail -n 5 | cut -c1-200 | sed 's/^/      err: /'; }
      python3 $D/st.py $D/e; }
    pr() { grep -h "DECODE_PROF one" $D/e | sed 's/.*one-token decodes/      host profile: decodes/' | cut -c1-230; }
    run "2k, 4 stages" 4 10,21,32 2048 PIPE_SEQS=1
    run "128k, 4 stages" 4 10,21,32 131072 PIPE_SEQS=1
    run "256k, 4 stages" 4 10,21,32 260000 PIPE_SEQS=1 LLAMA_DECODE_PROF=1; pr
    run "256k, 4 stages, lists rebuilt" 4 10,21,32 260000 PIPE_SEQS=1 LLAMA_KPOOL_CACHE=0 LLAMA_DECODE_PROF=1; pr
    run "4 users 256k, 4 stages" 4 10,21,32 260000 PIPE_SEQS=4 PIPE_GROUPS=4; grep "^MEM" $D/e | sort | sed 's/^/      /'
    rm -rf $D
  fi ;;
dsP4u)
  # dsP4s: decode after a 128k / 256k prompt averaged 25 / 32 ms per step over 64 steps, one node 51 ms at 128k where llama-bench has ~16.
  # Per step: the first steps against the steady rate, per stage, and the timeline of a steady step; cuts 10,21,32                ~25 min
  if [ -x $B/pipe-node ]; then
    D=$HOME/dsp4u-$$; mkdir -p $D; cat docs/*.md docs/*/*.md README.md src/*.cpp ggml/src/ggml-cpu/*.cpp common/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
    H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}; echo "   hosts $H"
    cat > $D/st.py <<'PY'
import re, sys
from collections import defaultdict
c = defaultdict(list); at = []
for l in open(sys.argv[1], errors="replace"):
    m = re.search(r"DSTEP stage (\d+) seq \d+ step (-?\d+): prep [\d.]+ compute ([\d.]+) out [\d.]+ at ([\d.]+)", l)
    if m:
        c[int(m[1])].append(float(m[3]))
        if m[1] == "0": at.append(float(m[4]))
med = lambda v: sorted(v)[len(v) // 2] if v else 0
for s in sorted(c):
    v = c[s]; print("      stage %d compute ms: first 6: %s | steps 16+: p50 %.2f p90 %.2f max %.1f | sum of all %.0f" % (s, " ".join("%.1f" % x for x in v[:6]), med(v[16:]), sorted(v[16:])[int(.9 * len(v[16:]))] if len(v) > 17 else 0, max(v[16:] or [0]), sum(v)))
p = [b - a for a, b in zip(at, at[1:])]
if len(p) > 20: print("      step period ms: first 6: %s | steps 16+: p50 %.2f = %.1f tok/s, mean %.2f = %.1f tok/s" % (" ".join("%.1f" % x for x in p[:6]), med(p[16:]), 1000 / med(p[16:]), sum(p[16:]) / len(p[16:]), 1000 * len(p[16:]) / sum(p[16:])))
PY
    run() { local lab=$1 nn=$2 cu=$3 np=$4; shift 4; local w="-N $nn"; [ $nn = 1 ] && w="-N 1 -w $H1"
      srun $w --ntasks-per-node=1 env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 PIPE_LOG=2 "$@" bash -c 'export GGML_TL_FILE='$D'/tl$SLURM_PROCID.csv; exec timeout -s KILL 900 '"$B/pipe-node $M $cu $np 160 48 1024 $D/p.txt" > $D/o 2> $D/e
      local rc=$?; grep RESULT $D/o | sed "s/^/   $lab: /"; grep -q RESULT $D/o || { echo "   $lab: no result, exit $rc"; grep -v STEP $D/e | tail -n 5 | cut -c1-200 | sed 's/^/      err: /'; }
      python3 $D/st.py $D/e; }
    run "2k, 4 stages" 4 10,21,32 2048 PIPE_SEQS=1
    run "128k, 4 stages" 4 10,21,32 131072 PIPE_SEQS=1 GGML_TL=220
    echo "== timeline of a steady step at 128k, stage 1"; python3 a64fx/tools/tl-analyze.py tl $D/tl1.csv 2>&1 | head -n 20 | sed 's/^/   /'; rm -f $D/tl*
    run "256k, 4 stages" 4 10,21,32 260000 PIPE_SEQS=1 GGML_TL=340
    for s in 1 3; do echo "== timeline of a steady step at 256k, stage $s"; python3 a64fx/tools/tl-analyze.py tl $D/tl$s.csv 2>&1 | head -n 20 | sed 's/^/   /'; done
    run "128k, one node" 1 - 131072 PIPE_SEQS=1
    rm -rf $D
  fi ;;
dsP4t)
  # p026 / p027: requests sent at once differ between one node and the pipeline in some cases. Is that the pipeline or the batch mix?
  # One node (@1) runs the same request list twice on fresh servers: the same kind of difference must then show between its own runs  ~15 min
  [ -x $B/bin/llama-server ] || { echo "llama-server not built"; exit 0; }
  D=$HOME/dsp4t-$$; mkdir -p $D; PT=a64fx/tools/pipe-server-test.py
  cat docs/*.md docs/*/*.md README.md src/*.cpp 2>/dev/null | head -c 400000 > $D/text
  for np in 4 8; do for r in a b; do
    env GGML_SDOT_NUMA_MOVE=1 $B/bin/llama-server -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lzm auto -c 196608 -b 1024 -ub 1024 -np $np -no-kvu --ctx-checkpoints 4 --cache-ram 1024 --jinja --port 18080 -lm mlock > $D/log 2>&1 & P=$!
    for i in $(seq 900); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:18080/health)" = 200 ] && break; kill -0 $P 2>/dev/null || break; sleep 1; done
    timeout -s KILL 900 python3 $PT run http://127.0.0.1:18080 $D/$np$r.json $D/text 1 | tail -n 2 | sed "s/^/   np $np run $r: /"
    kill -INT $P; for i in $(seq 60); do kill -0 $P 2>/dev/null || break; sleep 1; done; kill -9 $P 2>/dev/null; wait $P 2>/dev/null
  done; echo "== one node against itself, $np slots"; python3 $PT compare $D/${np}a.json $D/${np}b.json | sed 's/^/   /'; done
  rm -rf $D ;;
dsP4s)
  # Production target 256k context: one user's prompt of 128k and 256k tokens on 4 stages, 64 decode steps: prefill, decode at that
  # depth, memory per stage (RssAnon); then 4 users of 128k each. One node for 128k only (a 256k context does not fit beside the
  # weights)                                                                                                                 ~25 min
  if [ -x $B/pipe-node ]; then
    D=$HOME/dsp4s-$$; mkdir -p $D; cat docs/*.md docs/*/*.md README.md src/*.cpp ggml/src/ggml-cpu/*.cpp common/*.cpp 2>/dev/null | head -c 1600000 > $D/p.txt
    H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}; echo "   hosts $H"
    run() { local lab=$1 nn=$2 cu=$3 np=$4; shift 4; local w="-N $nn"; [ $nn = 1 ] && w="-N 1 -w $H1"
      srun $w --ntasks-per-node=1 env GGML_SDOT_NUMA_MOVE=1 PIPE_LINK=verbs PIPE_HOSTS=$H PIPE_HASH=0 "$@" timeout -s KILL 900 $B/pipe-node $M $cu $np 64 48 1024 $D/p.txt > $D/o 2> $D/e
      local rc=$?; grep RESULT $D/o | sed "s/^/   $lab: /"; grep -q RESULT $D/o || { echo "   $lab: no result, exit $rc"; grep -v STEP $D/e | tail -n 5 | cut -c1-200 | sed 's/^/      err: /'; }
      grep "^MEM" $D/e | sort | sed 's/^/      /'; }
    run "1 user 128k, 4 stages" 4 10,20,31 131072 PIPE_SEQS=1
    run "1 user 256k, 4 stages" 4 10,20,31 260000 PIPE_SEQS=1
    run "4 users 128k, 4 stages" 4 10,20,31 131072 PIPE_SEQS=4 PIPE_GROUPS=4
    run "1 user 128k, one node" 1 - 131072 PIPE_SEQS=1
    rm -rf $D
  fi ;;
dsP4o)
  # What a server on stage 0 needs: the full logits of every token returned to it (PIPE_LOGITS=1, 1 MB per token) and sampling there
  # (PIPE_LOGITS=2: also a top-k/top-p/min-p/temp chain, timed). P=8/16/32 against argmax on the last stage; tokens must match; cuts
  # that give stage 0 fewer layers for the sampling time                                                                    ~12 min
  if [ -x $B/pipe-node ]; then
    D=$HOME/dsp4o-$$; mkdir -p $D
    cat README.md docs/*.md 2>/dev/null | head -c 40000 > $D/p.txt
    H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -); H1=${H%%,*}; echo "   hosts $H"
    cat > $D/st.py <<'PYEOF'
import sys, re, collections
st = collections.defaultdict(list); ru = {}
for l in open(sys.argv[1]):
    m = re.match(r"DSTEP stage (\d+) seq (\d+) step (\d+): prep ([\d.]+) compute ([\d.]+) out ([\d.]+) at ([\d.]+)", l)
    if m and int(m.group(3)) >= 8: st[int(m.group(1))].append(tuple(float(x) for x in m.groups()[3:]))
    m = re.match(r"REUSE stage (\d+): graphs reused (\d+)", l)
    if m: ru[int(m.group(1))] = int(m.group(2))
for s, v in sorted(st.items()):
    c = sorted(x[1] for x in v); at = sorted(x[3] for x in v); per = (at[-1] - at[0]) / max(1, len(at) - 1)
    m2 = c[len(c) // 2]; slow = [(round(x[1]), i) for i, x in enumerate(v) if x[1] > 2 * m2]
    if slow: print("      s%d median %.2f, %d of %d steps over twice that: (ms, step) %s" % (s, m2, len(slow), len(v), slow[:6]))
    print("      s%d prep %.2f compute mean %.2f p90 %.2f out %.2f | period %.2f | reused %s" % (s, sum(x[0] for x in v) / len(v),
          sum(c) / len(c), c[int(0.9 * (len(c) - 1))], sum(x[2] for x in v) / len(v), per, ru.get(s)))
PYEOF
    run() {  # label, nodes, cuts, n_prompt, chunk, env...
      local lab=$1 nn=$2 cu=$3 np=$4 ch=$5; shift 5; local w="-N $nn"; [ $nn = 1 ] && w="-N 1 -w $H1"
      srun $w --ntasks-per-node=1 env GGML_SDOT_NUMA_MOVE=1 PIPE_LOG=2 PIPE_LINK=verbs PIPE_HOSTS=$H "$@" timeout -s KILL 400 $B/pipe-node $M $cu $np 64 48 $ch $D/p.txt > $D/o 2> $D/e
      local rc=$?; grep RESULT $D/o | sed "s/^/   $lab: /"
      grep -q RESULT $D/o || { echo "   $lab: no result, exit $rc"; grep -v "STEP" $D/e | tail -n 4 | cut -c1-200 | sed 's/^/      err: /'; }
      python3 $D/st.py $D/e; grep -E "^(FAULTS|SAMPLE)" $D/e | sort | sed "s/^/      /"; grep TOK $D/o | awk '{print $2,$3,$4,$5}' | sort -k1,1n -k2,2n > $D/t.$tag
    }
    for P in 8 16 32; do
      for l in 0 1 2; do tag=l$l; run "P=$P logits=$l" 4 10,20,31 2048 1024 PIPE_SEQS=$P PIPE_GROUPS=4 PIPE_HASH=0 PIPE_LOGITS=$l
        [ $l = 0 ] || { cmp -s $D/t.l0 $D/t.l$l && echo "      tokens IDENTICAL" || echo "      TOKENS DIFFER"; }; done
    done
    tag=c1; run "P=32 logits=2 cuts 8,19,30" 4 8,19,30 2048 1024 PIPE_SEQS=32 PIPE_GROUPS=4 PIPE_HASH=0 PIPE_LOGITS=2
    rm -rf $D
  fi ;;
dsZy2|dsZy3)
  # dsZy3: the same at ~170k tokens (a ~4.3 GB state, 196k context nearly full): the direct save writes through the page cache
  # while the model and context are locked; swap and dirty-page counters around the save
  # Long prompts in the persistent SSD prompt cache: a state over the RAM limit (1 GiB, ~30k tokens) is written straight to an SSD
  # file through a shared mapping (no heap copy) instead of being skipped. Launch 1: conversation L of ~100k tokens, then
  # SIGTERM (the idle slot is saved at shutdown: should take the direct path). Launch 2: L + a follow-up (should restore
  # ~100k tokens from the SSD instead of a full prefill), and the swap counters over both launches                      ~35 min
  [ -x $B/bin/llama-server ] || { echo "llama-server not built"; exit 0; }
  CH=340000; [ $PART = dsZy3 ] && CH=580000
  D=/tmp/dszy2-$$; PC=$LLAMA_STAGE_DIR/pcache-direct; mkdir -p $D; rm -rf $PC; mkdir -p $PC
  cat docs/*.md docs/*/*.md src/*.cpp src/*.h common/*.cpp ggml/src/*.c ggml/src/ggml-cpu/*.c ggml/src/ggml-cpu/*.cpp tools/server/*.cpp 2>/dev/null > $D/corpus.txt
  port=18913
  start() { (exec env GGML_SDOT_NUMA_MOVE=1 GGML_MLOCK_BUFFERS=64 LLAMA_CACHE_DISK=$PC LLAMA_CACHE_DISK_MIB=65536 $B/bin/llama-server -m $M $PIN -lm mlock -c 196608 -b 2048 -ub 1024 --parallel 4 --cont-batching --kv-unified --cache-ram 1024 --ctx-checkpoints 4 --host 127.0.0.1 --port $port) > $1 2>&1 &
    spid=$!; for t in $(seq 1 600); do curl -s 127.0.0.1:$port/health 2>/dev/null | grep -q ok && break; sleep 1; done; }
  cat > $D/drv.py <<'PYEOF'
import sys, json, time, urllib.request
port, d, phase = sys.argv[1], sys.argv[2], sys.argv[3]
corpus = open(f"{d}/corpus.txt", errors="ignore").read()
def ask(tag, prompt, n=32):
    body = json.dumps({"prompt": prompt, "n_predict": n, "temperature": 0, "cache_prompt": True}).encode()
    t0 = time.time()
    r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/completion", body, {"Content-Type": "application/json"}), timeout=3600)
    j = json.loads(r.read()); tm = j.get("timings", {})
    print("   %-10s prompt %6d (cached %6s) processed %6d in %7.2f s | wall %6.1f s" % (tag, j.get("tokens_evaluated", 0), tm.get("cache_n", "-"),
          tm.get("prompt_n", 0), tm.get("prompt_ms", 0) / 1000, time.time() - t0), flush=True)
    return j.get("content", "")
L = "Read the following material and answer the question after it.\n\n" + corpus[:int(sys.argv[4])] + "\n\nQuestion 1: summarize.\nAnswer:"
if phase == "1":
    L += ask("L turn 1", L); open(f"{d}/L.txt", "w").write(L)
else:
    L = open(f"{d}/L.txt").read()
    ask("L turn 2", L + "\n\nQuestion 2: what is missing?\nAnswer:")
PYEOF
  sw0=$(awk '/^pswpout /{print $2}' /proc/vmstat)
  start $D/srv1.log; python3 $D/drv.py $port $D 1 $CH
  sw1=$(awk '/^pswpout /{print $2}' /proc/vmstat); grep -E "^(MemFree|Dirty|SwapFree):" /proc/meminfo | tr -s ' ' | paste -sd' ' | sed 's/^/   before save: /'
  kill -TERM $spid; wait $spid 2>/dev/null
  echo "   pages swapped out during the shutdown save: $(( $(awk '/^pswpout /{print $2}' /proc/vmstat) - sw1 ))"
  grep -E "straight to SSD|direct write|idle slot|exceeds cache size" $D/srv1.log | sed 's/^.*prompt cache/   srv1: prompt cache/' | head -n 4
  ls -la $PC | grep -c "pc-.*\.bin" | sed 's/^/   files on SSD: /'
  start $D/srv2.log; python3 $D/drv.py $port $D 2 $CH
  kill -TERM $spid; wait $spid 2>/dev/null
  grep -E "SSD tier opened|restored|hash" $D/srv2.log | head -n 4 | cut -c1-160 | sed 's/^/   srv2: /'
  echo "   pages swapped out over both launches: $(( $(awk '/^pswpout /{print $2}' /proc/vmstat) - sw0 ))"
  rm -rf $D $PC ;;
dsZz11)
  # Unified KV is the server default here, but p019 (pipe-node, P=16/32) had decode 1.4x / 1.9x slower with it. llama-batched-bench,
  # split vs unified, 1 / 4 / 8 / 16 sequences of 2048 tokens                                                             ~20 min
  BB="$B/bin/llama-batched-bench -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lzm auto -c 36864 -b 2048 -ub 1024 -npp 2048 -ntg 64 -npl 1,4,8,16"
  for kv in "-no-kvu" "-kvu"; do echo "== batched-bench $kv"; env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 1200 $BB $kv 2>&1 | grep -E "^\|" | sed 's/^/   /'; done ;;
dsZz12)
  # Exact top-k prefilter in the common sampler (p023: a sampler chain over the 248k vocabulary takes 0.75 ms per token, serial).
  # llama-server, off / on: one user (same seed: same text) and 8 users at once (-no-kvu), 256 tokens each, top-k 40, temp 0.8  ~15 min
  [ -x $B/bin/llama-server ] || { echo "llama-server not built"; exit 0; }
  D=/tmp/dszz12-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 60000 > $D/c.txt; port=18914
  cat > $D/drv.py <<'PYEOF'
import sys, json, time, threading, hashlib, urllib.request
port, d, lab = sys.argv[1:4]; c = open(f"{d}/c.txt", errors="ignore").read(); out = {}
def ask(i, n=256):
    b = json.dumps({"prompt": c[i * 5000:i * 5000 + 2000] + "\n\nSummary:", "n_predict": n, "temperature": 0.8, "top_k": 40, "seed": 7 + i, "ignore_eos": True, "cache_prompt": False}).encode()
    j = json.loads(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/completion", b, {"Content-Type": "application/json"}), timeout=1200).read())
    out[i] = (j["timings"]["predicted_n"], j["timings"]["predicted_ms"], j["content"])
ask(9, 16)
for r in range(2):
    ask(0); n, ms, t = out[0]
    print("   %s one user: %.2f ms per token, %.1f tok/s, text %s" % (lab, ms / n, n * 1000 / ms, hashlib.md5(t.encode()).hexdigest()[:12]), flush=True)
th = [threading.Thread(target=ask, args=(i,)) for i in range(8)]
[x.start() for x in th]; [x.join() for x in th]
ms = sum(out[i][1] / out[i][0] for i in range(8)) / 8
print("   %s 8 users: %.2f ms per token each, %.1f tok/s in total" % (lab, ms, 8000 / ms), flush=True)
PYEOF
  for f in 0 1; do
    (exec env LLAMA_TOPK_PREFILTER=$f GGML_SDOT_NUMA_MOVE=1 GGML_MLOCK_BUFFERS=64 $B/bin/llama-server -m $M $PIN -lm mlock -c 16384 -b 2048 -ub 1024 --parallel 8 --cont-batching -no-kvu --cache-ram 0 --host 127.0.0.1 --port $port) > $D/srv$f.log 2>&1 &
    spid=$!; for t in $(seq 1 600); do curl -s 127.0.0.1:$port/health 2>/dev/null | grep -q ok && break; sleep 1; done
    timeout 900 python3 $D/drv.py $port $D "prefilter=$f" || tail -n 5 $D/srv$f.log | cut -c1-200
    kill -TERM $spid; wait $spid 2>/dev/null
  done
  rm -rf $D ;;
syA|syB|syC)
  # upstream merged (branch a64fx-sync, ~/llama-sync) against the base branch's build (~/llama-sdot/build-sdot) on one node, A B B A
  # syA: kernel tests, perplexity (same text), tg at 0 / 4096 / 32768, pp4096                                                    ~30 min
  # syB: tg at 131072 (its prefill rate too), the sparse attention's K/V row lists (upstream's way, LLAMA_KV_ROWS=1) at 32768    ~40 min
  # syC: the bandwidth-free part: Qwen4 loads, greedy text of both builds side by side, llama-server answers                      ~10 min
  BASEB=${BASEB:-$HOME/llama-sdot/build-sdot}
  sybench() { local b=$1; shift; local o; o=$(GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 1500 ${BENCH/$B/$b} "$@" -b 4096 -ub 1024 -r ${SYR:-2} -o jsonl 2>/tmp/sy.$$); echo "$o" | python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    try: j = json.loads(l)
    except Exception: continue
    print('      d%-7d p%-5d n%-4d  median %8.2f tok/s   %s' % (j['n_depth'], j['n_prompt'], j['n_gen'], st.median(j['samples_ts']), ' '.join('%.1f' % x for x in j['samples_ts'])))"
    grep -m3 -iE "error|failed|abort" /tmp/sy.$$ | cut -c1-200; rm -f /tmp/sy.$$; }
  for b in $BASEB $B; do echo "== $b: $(git -C ${b%/build-sdot} log -1 --format='%h %s' | cut -c1-100)"; ls -la $b/bin/llama-bench | cut -c1-150; done
  if [ $PART = syA ]; then
    for t in test-sdot test-fa test-gdn test-mixer test-li; do r=$(timeout -s KILL 600 $B/$t 2>&1); echo "== $t: $(echo "$r" | grep -cE '\bOK\b') OK lines, $(echo "$r" | grep -c FAIL) FAIL; $(echo "$r" | tail -n 1 | cut -c1-140)"; done
    cat docs/*.md README.md | head -c 400000 > /tmp/sy-$$.txt
    for b in $BASEB $B; do echo "== perplexity $b: $(timeout -s KILL 1200 $b/bin/llama-perplexity -m $M $PIN -lm mlock -f /tmp/sy-$$.txt -c 512 --chunks 32 2>&1 | grep -E 'Final estimate')"; done; rm -f /tmp/sy-$$.txt
    for b in $BASEB $B $B $BASEB; do echo "== $b"; sybench $b -p 4096 -n 0; sybench $b -p 0 -n 128 -d 0,4096,32768; done
  elif [ $PART = syB ]; then
    SYR=1; for b in $BASEB $B; do echo "== $b"; T=$SECONDS; sybench $b -p 0 -n 128 -d 131072; echo "      wall $((SECONDS - T)) s (prefill of 131072 tokens + load + decode)"; sybench $b -p 4096 -n 0 -d 65536; done
    for e in LLAMA_KV_ROWS=0 LLAMA_KV_ROWS=1; do echo "== merged, $e"; export $e; sybench $B -p 0 -n 128 -d 32768; sybench $B -p 4096 -n 0 -d 32768; unset ${e%%=*}; done
  else
    D=/tmp/syc-$$; mkdir -p $D; cat docs/build.md | head -c 12000 > $D/p; printf '\n\nThe three most important points of the text above are:\n1.' >> $D/p
    for b in $BASEB $B; do n=$([ $b = $B ] && echo new || echo old); GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $b/bin/llama-completion -m $M $PIN -lm mlock -c 8192 -b 1024 -ub 1024 -f $D/p -n 200 --temp 0 --no-display-prompt -no-cnv > $D/$n 2> $D/$n.e
      echo "== $n"; tail -c 900 $D/$n | sed 's/^/   /'; grep -E "eval time|error" $D/$n.e | sed 's/^/   /' | cut -c1-160; done
    cmp $D/old $D/new && echo "greedy text identical" || echo "greedy text differs from byte $(cmp $D/old $D/new | sed 's/.*byte \([0-9]*\).*/\1/') of $(wc -c < $D/old)"
    rm -rf $D
  fi ;;
mgC)
  # Muse Glimmer 1.5 30B on one node: RMS_NORM of one long row split over the threads (new / old / new, tg64), long contexts (prompt 16k,
  # decode at 16k and 32k), the indexer kernels alone (test-li, f16 keys, H = 64)                                             ~25 min
  MG=$HOME/models/muse-glimmer15/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; [ -s $MG ] || { echo "no $MG"; exit 0; }; export GGML_SDOT_NUMA_MOVE=1
  bn() { local lab=$1; shift; timeout -s KILL 1200 $B/bin/llama-bench -m $MG -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -b 1024 -ub 1024 "$@" -o jsonl 2> /tmp/mgc-$$ | python3 -c "
import sys, json
for l in sys.stdin:
    if l.startswith('{'):
        j = json.loads(l); print('   $lab: prompt %d, generated %d, depth %d: %.2f tok/s (+- %.2f)' % (j['n_prompt'], j['n_gen'], j['n_depth'], j['avg_ts'], j['stddev_ts']))" | grep . || { echo "   $lab: failed"; tail -4 /tmp/mgc-$$ | cut -c1-200; }; }
  for v in 1 0 1; do GGML_RMS_SPLIT=$v bn "RMS_SPLIT=$v" -p 0 -n 64 -r 3; done
  bn long -p 16384 -n 0 -r 1; bn long -p 0 -n 64 -d 16384 -r 1; bn long -p 0 -n 64 -d 32768 -r 1
  for v in 1 0; do echo "== test-li, GGML_LI_GEMM=$v"; GGML_LI_GEMM=$v LI_TEST_F16=1 LI_BENCH_F16=1 LI_BENCH_REPS=20 timeout -s KILL 300 $B/test-li 2>&1 | grep -E "LI_BENCH|FAIL|ALL" | cut -c1-150 | sed 's/^/   /'; done
  echo "== test-rmsnorm"; for v in 1 0; do GGML_RMS_SPLIT=$v RMSNORM_BENCH=100 timeout -s KILL 300 $B/test-rmsnorm 2>&1 | grep -E "D=6656 H=1 .*nth=48:|FAIL|ALL" | cut -c1-120 | sed "s/^/   split=$v /"; done ;;
mgO)
  # Muse, prefill: the record prefetch is off now where the weights share a scale over 256 (q174: 231 -> 257 tok/s at 2048): 512 .. 16384 tokens, small batches as
  # drafts have them, perplexity; Qwen4 without it; then where a decode step goes outside the matrix products, at depth 0 and 8192                      ~35 min
  MG=$HOME/models/muse-glimmer15/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; [ -s $MG ] || { echo "no $MG"; exit 0; }; export GGML_SDOT_NUMA_MOVE=1
  R="-t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100"; mb="$B/bin/llama-bench -m $MG $R -fa 1 -lzm auto -b 1024 -ub 1024"
  js() { python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  for r in 1 2; do for p in 512 4096 16384; do for e in X=default GGML_SDOT_PK_PF=1; do printf "   Muse  %-6s %-18s " $p $e; env $e timeout -s KILL 900 $mb -p $p -n 0 -r $([ $p = 16384 ] && echo 1 || echo 2) -o jsonl 2>/dev/null | js; done; done; done
  for p in 4 6 8 12 24; do for e in X=default GGML_SDOT_PK_PF=5 GGML_SDOT_PK_PF=0; do printf "   Muse  %-6s %-18s " $p $e; env $e timeout -s KILL 300 $mb -p $p -n 0 -r 20 -o jsonl 2>/dev/null | js; done; done
  for r in 1 2; do for e in GGML_SDOT_PK_PF=1 GGML_SDOT_PK_PF=0; do printf "   Qwen4 %-6s %-18s " 4096 $e; env $e timeout -s KILL 900 $BENCH -p 4096 -n 0 -r 2 -o jsonl 2>/dev/null | js; done; done
  for d in 0 8192; do echo "== decode profile at depth $d"
    GGML_OP_PROF=60 GGML_OP_PROF_SKIP=3 timeout -s KILL 900 $mb -p 0 -n 64 -d $d -r 1 2>&1 | awk '/=== GGML_OP_PROF \(/{b=""} {b=b"\n"$0} END{print b}' | head -n 45 | cut -c1-135 | sed 's/^/   /'; done ;;
qwK)
  # Qwen4, why a pass of 2 tokens takes 22 ms where one takes 10 and each further one adds ~4 (q183 qwJ: 22.0 / 25.5 / 30 ms for 2 / 3 / 4): op profile of passes of 1 .. 4 tokens, on an empty context and at 8k.
  # Were it 10 + 4 per token, MTP would pay                                                                                                                                 ~15 min
  export GGML_SDOT_NUMA_MOVE=1
  for d in 0 8192; do for T in 1 2 3 4; do [ $d = 8192 ] && [ $T -gt 2 ] && continue; echo "== passes of $T at depth $d"
    GGML_OP_PROF=40 GGML_OP_PROF_SKIP=6 timeout -s KILL 400 $BENCH -p $T -n 0 -d $d -r 40 2>&1 | awk '/=== GGML_OP_PROF \(/{b=""} {b=b"\n"$0} END{print b}' | head -n 44 | cut -c1-150 | sed 's/^/   /'; done; done
  echo "== one token as decode"; GGML_OP_PROF=40 GGML_OP_PROF_SKIP=6 timeout -s KILL 400 $BENCH -p 0 -n 40 -r 1 2>&1 | awk '/=== GGML_OP_PROF \(/{b=""} {b=b"\n"$0} END{print b}' | head -n 44 | cut -c1-150 | sed 's/^/   /' ;;
pdS)
  # p077 and s013 (the load tests with the SSD cache switched off by mistake): end these eight jobs of this loop, by number and name, so that the corrected ones get the nodes; then the raw files once more   ~1 min
  for j in 560936 560937 560938 560939 560801 560802 560803 560804; do l=$(squeue -h -j $j -u $USER -o "%i %j %T" 2>/dev/null); case "$l" in "$j pipe-verify "*|"$j sync-verify "*) echo "   ending $l"; scancel $j ;; *) echo "   $j: gone (${l:-not in the queue})" ;; esac; done; sleep 5
  squeue -h -u $USER -o "   %i %j %T %M" ;;
pdR)
  # What the load tests (pipe branch, pdG - pdQ) have measured so far, also the running and the timed-out ones: their raw files lie in $HOME/pd-*/ until they end                                  ~1 min
  for D in $HOME/pd-[0-9]*/; do [ -s $D/router.log ] || continue; echo "== $(basename $D), last written $(date -r $D/router.log +%T), now $(date +%T)"; grep -h "ready:" $D/router.log | cut -c1-200
    [ -s $D/j ] && sed 's/^/J /' $D/j
    grep -E "through P" $D/router.log | tail -n 400 | awk '{n++; for (i = 1; i <= NF; i++) { if ($i == "read") r += $(i+1); if ($i == "saved") s += $(i+1); if ($i == "moved") m += $(i+1); if ($i == "D") w += $(i+1); if ($i == "loaded") l += $(i+1); if ($i == "tokens") t += $(i-1)}} END{if (n) printf "   last %d prompts through P: %.0f tokens, read %.1f s, saved %.2f, moved %.2f, waited for D %.1f, loaded %.2f on average\n", n, t/n, r/n, s/n, m/n, w/n, l/n}'
    grep -vE "through P|, slot [0-9]+$|ready:" $D/router.log | cut -c1-220 | sort | uniq -c | sort -rn | head -n 6; tail -n 3 $D/router.log | cut -c1-240
    grep -hE "from SSD|straight to SSD" $D/d.log | tail -n 4 | cut -c1-200; echo "   SSD: $(grep -c "straight to SSD" $D/d.log) written, $(grep -c "from SSD" $D/d.log) read on the answering side, $(grep -c "from SSD" $D/p.log) on the pipeline"
    grep -hE "TRACE" $D/p.log | grep -v busiest | tail -n 4 | cut -c1-240; grep -hiE " E |exceeded|failed" $D/d.log $D/p.log | grep -v "locked in" | cut -c1-180 | sort | uniq -c | sort -rn | head -n 5; done ;;
qwF|qwG|qwH|mgU|qwI|qwJ)
  # qwI: ten prompts again after q181: the rule let no draft of fewer than 4 tokens through, so none of the MTP ones; now it does. The head's confidence is honest (0.9 and up: 96% right):
  # drafts of up to 3 that stop below 0.7 / 0.8 (--spec-draft-p-min; replay of q181's rounds: 103 against 93 always and 96 - 99 without), always and with the switch, two rounds   ~35 min
  # qwJ: none and the 0.8 arm by length; then why a pass of 2 tokens gets slow in long contexts and a plain one costs 13 instead of 10.5 ms with the rollback state             ~45 min
  # Qwen4 on one node against prompt length, 512 .. 65536 tokens, with and without MTP, through llama-server (asked for by the user on 12-27): qwF none, MTP 1, MTP 1 with the
  # switch off; qwG none, MTP 2, MTP 3: code at every length, edit and prose at 2048 / 8192 / 32768, 256 tokens generated. qwH: the ten prompts of the Muse draft test (code, edits,
  # prose; draft-chat.py), none, always 1 / 2 / 3 and the adaptive rule 1 / 2 / 3, two rounds; always-3 leaves its rounds with the drafter's confidence in the log. qwH ~35 min, others                                                                       ~25 min each
  # mgU: the same length sweep for Muse with its DFlash-2 drafter (asked for by the user), 512 .. 32768: none, always 7, rule up to 11 (its ten prompts: q179 mgS)     ~55 min
  X=""; CTX=73728; SOME=2048,8192,32768
  MTG=$(dirname "$MT")/ggml-mtp-Qwen4-35B-A3B-Q4_G64.gguf; [ -s "$MTG" ] || { echo "no Q4_G64 MTP drafter"; ls -la $(dirname "$MT"); exit 0; }; echo "   target $(basename $M), drafter $(basename $MTG)"
  D=$HOME/qwf-$$; mkdir -p $D; U=http://127.0.0.1:18091; LN=512,2048,4096,8192,16384,32768,65536
  if [ "$PART" = mgU ]; then MD=$HOME/models/muse-glimmer15; M=$MD/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; MTG=$MD/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; [ -s $M ] && [ -s $MTG ] || { echo "model missing"; exit 0; }
    echo "   target $(basename $M), drafter $(basename $MTG)"; X="-lm mlock"; CTX=40960; LN=512,2048,4096,8192,16384,32768; export CHAT_KW='{ "reasoning_effort": "low" }'; fi
  up() { local lab=$1; shift; (exec env GGML_SDOT_NUMA_MOVE=1 $B/bin/llama-server -m $M $PIN -c $CTX $X -b 1024 -ub 1024 -bs -np 1 --jinja --cache-ram 0 --host 127.0.0.1 --port 18091 "$@" > $D/$lab.log 2>&1) & P=$!
    for i in $(seq 900); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $U/health)" = 200 ] && return 0; kill -0 $P 2>/dev/null || break; sleep 1; done; echo "   $lab: NOT READY"; grep -iE "error|fail|assert|unknown|invalid" $D/$lab.log | tail -8 | cut -c1-220; return 1; }
  down() { kill -INT $P 2>/dev/null; for i in $(seq 60); do kill -0 $P 2>/dev/null || break; sleep 1; done; kill -9 $P 2>/dev/null; wait $P 2>/dev/null; }
  go() { local lab=$1; shift; up $lab "$@" && timeout -s KILL 2400 python3 a64fx/tools/length-chat.py $U $lab $LN 256 $SOME; down
    grep -h "drafts in the last request" $D/$lab.log | sed 's/^.*request: /      /' | cut -c1-200; }
  DF="-md $MTG --spec-type draft-mtp --spec-draft-n-max"
  if [ "$PART" = qwH ]; then export CHAT_KW='{ "enable_thinking": false }'; T=a64fx/tools/draft-chat.py
    for r in 1 2; do up none$r && timeout -s KILL 900 python3 $T speed $U "no MTP" x; down
      for c in "3 1 always-1" "3 2 always-2" "3 3 always-3" "2 1 rule-1" "2 2 rule-2" "2 3 rule-3"; do set -- $c; export LLAMA_SPEC_ADAPT=$1; up $3-$r $DF $2 && timeout -s KILL 900 python3 $T speed $U $3 x; down
        [ $1 = 3 ] || grep -h "drafts in the last request" $D/$3-$r.log | sed 's/^.*request: /      /' | cut -c1-200; done; unset LLAMA_SPEC_ADAPT; done
    echo "== rounds, always-3"; grep -h SPECTRACE $D/always-3-1.log | sed 's/^.*SPECTRACE/T3/'; rm -rf $D; exit 0; fi
  if [ "$PART" = qwI ]; then export CHAT_KW='{ "enable_thinking": false }'; T=a64fx/tools/draft-chat.py
    for r in 1 2; do up none$r && timeout -s KILL 900 python3 $T speed $U "no MTP" x; down
      for c in "0 3 0.7" "0 3 0.8" "1 3 0.8" "2 3 0.0" "2 3 0.8" "0 5 0.8"; do set -- $c; export LLAMA_SPEC_ADAPT=$1; L=adapt$1-n$2-p$3; up $L-$r $DF $2 --spec-draft-p-min $3 && timeout -s KILL 900 python3 $T speed $U $L x; down
        [ $1 = 0 ] || grep -h "drafts in the last request" $D/$L-$r.log | sed 's/^.*request: /      /' | cut -c1-200; done; unset LLAMA_SPEC_ADAPT; done; rm -rf $D; exit 0; fi
  go no-drafts
  if [ "$PART" = qwJ ]; then export LLAMA_SPEC_ADAPT=0; go n3-p0.8 $DF 3 --spec-draft-p-min 0.8; unset LLAMA_SPEC_ADAPT; export GGML_SDOT_NUMA_MOVE=1
    for r in 1 2; do for d in 0 8192 32768; do for e in LLAMA_N_RS_SEQ=0 LLAMA_N_RS_SEQ=3; do printf "   depth %-6s %-17s one token: " $d $e; env $e timeout -s KILL 900 $BENCH -p 0 -n 64 -d $d -r 1 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f ms' % (1000/json.loads(l)['avg_ts']), end='') for l in sys.stdin if l.startswith('{')]"
      env $e timeout -s KILL 900 $BENCH -p 2,3,4 -n 0 -d $d -r 15 -o jsonl 2>/dev/null | python3 -c "import sys,json; print('   passes of 2, 3, 4 tokens: ' + '  '.join('%.1f' % (json.loads(l)['avg_ns']/1e6) for l in sys.stdin if l.startswith('{')) + ' ms')"; done; done; done
    for d in 0 32768; do echo "== 2 tokens at depth $d"; GGML_OP_PROF=20 GGML_OP_PROF_SKIP=5 timeout -s KILL 600 $BENCH -p 2 -n 0 -d $d -r 40 2>&1 | awk '/=== GGML_OP_PROF \(/{b=""} {b=b"\n"$0} END{print b}' | head -n 30 | cut -c1-135 | sed 's/^/   /'; done; rm -rf $D; exit 0; fi
  if [ "$PART" = mgU ]; then DF="-md $MTG --spec-type draft-dflash2 --spec-draft-n-max"; go rule-11 $DF 11; export LLAMA_SPEC_ADAPT=0; go always-7 $DF 7; rm -rf $D; exit 0; fi
  if [ "$PART" = qwF ]; then go MTP-1 $DF 1; export LLAMA_SPEC_ADAPT=0; go MTP-1-always $DF 1; unset LLAMA_SPEC_ADAPT; else go MTP-2 $DF 2; go MTP-3 $DF 3; fi
  rm -rf $D ;;
mgX|mgY)
  # Muse, long drafts (7 .. 15 tokens: passes of 8 .. 16), where the matrix kernel is limited by its arithmetic. mgX: ms per pass of 8, 9, 10, 12, 13, 16, 24 tokens over the kernel's
  # shape: token group (TG), tiles (RT), chunks along K (KC, for a second group), smallest pass for it (MINT)                                                   ~30 min
  # mgY: ten prompts, rule with drafts up to 11 / 15 and always 11, two rounds, with the settings of today                                                      ~35 min
  MD=$HOME/models/muse-glimmer15; MG=$MD/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; DG=$MD/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; [ -s $MG ] && [ -s $DG ] || { echo "model missing"; exit 0; }
  export GGML_SDOT_NUMA_MOVE=1
  if [ "$PART" = mgX ]; then mb="$B/bin/llama-bench -m $MG -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto -b 1024 -ub 1024"
    ms() { python3 -c "import sys,json; print('  '.join('%6.1f' % (json.loads(l)['avg_ns']/1e6) for l in sys.stdin if l.startswith('{')))" | grep . || echo failed; }
    for r in 1 2; do for e in X=default GGML_SDOT_PK_HEAD=1 GGML_SDOT_PK_TG=6 GGML_SDOT_PK_TG=8 GGML_SDOT_PK_TG=10 GGML_SDOT_PK_RT=1 GGML_SDOT_PK_KC=16 GGML_SDOT_PK_KC=32 GGML_SDOT_PK_KC=64 "GGML_SDOT_PK_KC=32 GGML_SDOT_PK_TG=8"; do
      printf "   %-40s " "$e"; env $e timeout -s KILL 300 $mb -p 8,9,10,12,13,16,24 -n 0 -r 25 -o jsonl 2>/dev/null | ms; done; done; exit 0; fi
  D=$HOME/mgy-$$; mkdir -p $D; U=http://127.0.0.1:18090; T=a64fx/tools/draft-chat.py
  up() { local lab=$1; shift; (exec $B/bin/llama-server -m $MG -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mlock -c 16384 -b 1024 -ub 1024 -np 1 --jinja --host 127.0.0.1 --port 18090 "$@" > $D/$lab.log 2>&1) & P=$!
    for i in $(seq 600); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $U/health)" = 200 ] && return 0; kill -0 $P 2>/dev/null || break; sleep 1; done; echo "   $lab: NOT READY"; grep -iE "error|fail|assert|unknown|invalid" $D/$lab.log | tail -8 | cut -c1-220; return 1; }
  down() { kill -INT $P 2>/dev/null; for i in $(seq 60); do kill -0 $P 2>/dev/null || break; sleep 1; done; kill -9 $P 2>/dev/null; wait $P 2>/dev/null; }
  DF="-md $DG --spec-type draft-dflash2 --spec-draft-n-max"
  for r in 1 2; do up p$r && timeout -s KILL 900 python3 $T speed $U "no drafts" x; down
    for c in "2 11 rule-11" "2 15 rule-15" "3 15 always-15"; do set -- $c; export LLAMA_SPEC_ADAPT=$1; up $3-$r $DF $2 && timeout -s KILL 900 python3 $T speed $U "$3" x; down; done; unset LLAMA_SPEC_ADAPT; done
  echo "== rounds, always-15"; grep -h SPECTRACE $D/always-15-1.log | sed 's/^.*SPECTRACE/T15/'; rm -rf $D ;;
mgW)
  # Muse: what q180 lost to the time limit: passes of a few tokens with the lane attention kernel for passes of several tokens only (GGML_FA_DEC3=2; 4 tokens at depth 8192: 72.7 -> 65.6 ms)
  # at depth 0, 2048 and 8192, and GGML_SDOT_PK_HEAD on Qwen4 (Muse: -1%)                                                                          ~30 min
  MG=$HOME/models/muse-glimmer15/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; [ -s $MG ] || { echo "no $MG"; exit 0; }; export GGML_SDOT_NUMA_MOVE=1
  mb="$B/bin/llama-bench -m $MG -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto -b 1024 -ub 1024"
  ms() { python3 -c "import sys,json; print('  '.join('%6.1f' % (json.loads(l)['avg_ns']/1e6) for l in sys.stdin if l.startswith('{')))" | grep . || echo failed; }
  for r in 1 2; do for e in GGML_SDOT_PK_HEAD=0 GGML_SDOT_PK_HEAD=1; do printf "   Qwen4, 4 / 8 / 12 tokens, %-24s " "$e"; env $e timeout -s KILL 600 $BENCH -p 4,8,12 -n 0 -r 40 -o jsonl 2>/dev/null | ms; done; done
  for r in 1 2; do for d in 0 2048 8192; do for e in GGML_FA_DEC3=0 GGML_FA_DEC3=2; do printf "   Muse, depth %-5s 2 / 4 / 8 / 12 tokens, %-16s " $d $e; env $e timeout -s KILL 900 $mb -p 2,4,8,12 -n 0 -d $d -r 15 -o jsonl 2>/dev/null | ms; done; done; done ;;
mgT)
  # Muse, the pass that checks a draft (4 tokens 53 ms, 8 56, 12 65; one token 27): how far ahead the weights are requested (GGML_SDOT_PK_L2D, in 256 B, 16 now) and the
  # start of the next tiles (GGML_SDOT_PK_HEAD); then op profiles of the best cases and passes of 8 tokens at depth 8192 with the lane attention kernel                ~35 min
  MG=$HOME/models/muse-glimmer15/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; [ -s $MG ] || { echo "no $MG"; exit 0; }; export GGML_SDOT_NUMA_MOVE=1
  mb="$B/bin/llama-bench -m $MG -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto -b 1024 -ub 1024"
  ms() { python3 -c "import sys,json; print('  '.join('%6.1f' % (json.loads(l)['avg_ns']/1e6) for l in sys.stdin if l.startswith('{')))" | grep . || echo failed; }
  echo "== ms per pass of 4, 5, 6, 8, 12, 16 tokens"
  for r in 1 2; do for h in 0 1; do for d in 8 16 32 48 64 96 128 192; do printf "   distance %-4s head %s   " $d $h; GGML_SDOT_PK_L2D=$d GGML_SDOT_PK_HEAD=$h timeout -s KILL 300 $mb -p 4,5,6,8,12,16 -n 0 -r 40 -o jsonl 2>/dev/null | ms; done; done; done
  for e in "GGML_SDOT_PK_HEAD=0" "GGML_SDOT_PK_HEAD=1 GGML_SDOT_PK_L2D=64"; do for t in 4 8; do echo "== $t tokens, $e"
    env $e GGML_OP_PROF=20 GGML_OP_PROF_SKIP=5 timeout -s KILL 300 $mb -p $t -n 0 -r 40 2>&1 | awk '/=== GGML_OP_PROF \(/{b=""} {b=b"\n"$0} END{print b}' | head -n 18 | cut -c1-135 | sed 's/^/   /'; done; done
  for r in 1 2; do for t in 4 8; do for e in GGML_FA_DEC3=0 GGML_FA_DEC3=2; do printf "   depth 8192, %s tokens, %-16s " $t $e; env $e timeout -s KILL 900 $mb -p $t -n 0 -d 8192 -r 20 -o jsonl 2>/dev/null | ms; done; done; done
  for r in 1 2; do for e in GGML_SDOT_PK_HEAD=0 GGML_SDOT_PK_HEAD=1 "GGML_SDOT_PK_HEAD=1 GGML_SDOT_PK_L2D=64"; do printf "   Qwen4, 4 / 8 / 12 tokens, %-42s " "$e"; env $e timeout -s KILL 600 $BENCH -p 4,8,12 -n 0 -r 40 -o jsonl 2>/dev/null | ms; done; done ;;
mgR)
  # Muse: why GGML_FA_DEC3 loses in the model (q178: alone 164 -> 124 us at 8448 keys, decode 32.4 -> 31.2 tok/s): the op over 52 layers with cold caches, op profiles
  # with and without; then where a pass of 4, 8 and 12 tokens (a draft being checked: 57 - 75 ms against 27 for one token) spends its time                          ~25 min
  for sh in 128,32,2,1,256 128,32,2,1,3072 128,32,2,1,8448 128,32,2,8,256 128,32,2,8,3072 128,32,2,8,8448; do for e in GGML_FA_DEC3=0 GGML_FA_DEC3=1 "GGML_FA_DEC3=1 GGML_FA_DEC3_PF=0" "GGML_FA_DEC3=1 GGML_FA_DEC3_PF=16" "GGML_FA_DEC3=1 GGML_FA_DEC3_PF=32"; do
    printf "   %-40s " "$e"; env $e FA_BENCH_LAYERS=52 FA_BENCH_SHAPE=$sh,48 timeout -s KILL 200 $B/test-fa 2>&1 | grep FA_BENCH; done; done
  MG=$HOME/models/muse-glimmer15/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; [ -s $MG ] || { echo "no $MG"; exit 0; }; export GGML_SDOT_NUMA_MOVE=1
  mb="$B/bin/llama-bench -m $MG -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto -b 1024 -ub 1024"
  prof() { GGML_OP_PROF=60 GGML_OP_PROF_SKIP=3 timeout -s KILL 900 $mb "$@" 2>&1 | awk '/=== GGML_OP_PROF \(/{b=""} {b=b"\n"$0} END{print b}' | head -n 26 | cut -c1-135 | sed 's/^/   /'; }
  for e in 0 1; do echo "== decode at depth 0, GGML_FA_DEC3=$e"; GGML_FA_DEC3=$e prof -p 0 -n 64 -r 1; done
  for t in 2 4 8 12; do echo "== passes of $t tokens"; prof -p $t -n 0 -r 40; done
  for r in 1 2; do for t in 2 3 4 5 8 12; do for e in GGML_FA_DEC3=0 GGML_FA_DEC3=2; do printf "   %-3s tokens %-18s " $t $e
    env $e timeout -s KILL 300 $mb -p $t -n 0 -r 40 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.1f ms' % (json.loads(l)['avg_ns']/1e6)) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; done; done; done ;;
mgS)
  # Muse, drafts: the rule fitted on the recorded rounds of q178 (a draft is checked only where the square of the drafter's confidence says that it pays; replay: code 48 / 50 against
  # 45 / 43, prose 37 / 35 against 31 / 26), ten prompts, nine of them code, two rounds                                                                               ~35 min
  MD=$HOME/models/muse-glimmer15; MG=$MD/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; DG=$MD/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; [ -s $MG ] && [ -s $DG ] || { echo "model missing"; exit 0; }
  D=$HOME/mgs-$$; mkdir -p $D; U=http://127.0.0.1:18090; T=a64fx/tools/draft-chat.py; PC=/tmp/$USER/mgs-pc-$$; mkdir -p $PC
  up() { local lab=$1; shift; (exec env GGML_SDOT_NUMA_MOVE=1 GGML_SDOT_PK_G256=1 $B/bin/llama-server -m $MG -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mlock -c 16384 -b 1024 -ub 1024 -np 1 --jinja --host 127.0.0.1 --port 18090 "$@" > $D/$lab.log 2>&1) & P=$!
    for i in $(seq 600); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $U/health)" = 200 ] && return 0; kill -0 $P 2>/dev/null || break; sleep 1; done; echo "   $lab: NOT READY"; grep -iE "error|fail|assert|unknown|invalid" $D/$lab.log | tail -8 | cut -c1-220; return 1; }
  down() { kill -INT $P 2>/dev/null; for i in $(seq 60); do kill -0 $P 2>/dev/null || break; sleep 1; done; kill -9 $P 2>/dev/null; wait $P 2>/dev/null; }
  DF="-md $DG --spec-type draft-dflash2 --spec-draft-n-max"
  for r in 1 2; do up p$r && timeout -s KILL 900 python3 $T speed $U "no drafts" x; down
    for c in "0 7 always-7" "2 7 rule-7" "2 11 rule-11" "1 7 switch-7"; do set -- $c; export LLAMA_SPEC_ADAPT=$1; up s$1$2 $DF $2 && timeout -s KILL 900 python3 $T speed $U "$3" x; down
      [ $1 = 0 ] || grep -h "drafts in the last request" $D/s$1$2.log | sed 's/^.*request: /      /' | cut -c1-230; done; done
  unset LLAMA_SPEC_ADAPT; rm -rf $D $PC ;;
mgQ)
  # Muse: (1) the lane kernel of decode attention (GGML_FA_DEC3; q176: 219 us per layer at 8448 keys, 11 of 31 ms per token at depth 8192): kernel tests, op alone, decode at
  # depth 0 .. 8192; (2) drafts of fixed length 2 .. 11, all rounds with the drafter's confidence into the log (LLAMA_SPEC_ADAPT=3), to fit the switch and the cut offline      ~45 min
  for e in GGML_FA_DEC3=1; do for sp in 0 1; do env $e FA_SPARSE=$sp timeout -s KILL 300 $B/test-fa decode > /tmp/mgq-$$ 2>&1; echo "== test-fa sparse $sp: $(grep -c ' OK' /tmp/mgq-$$) OK, $(grep -c FAIL /tmp/mgq-$$) FAIL, $(tail -n 1 /tmp/mgq-$$ | cut -c1-80)"; done; done; rm -f /tmp/mgq-$$
  for n in 256 3072 8448 16384; do for e in GGML_FA_DEC3=0 GGML_FA_DEC3=1 "GGML_FA_DEC3=1 GGML_FA_DEC3_PF=0" "GGML_FA_DEC3=1 GGML_FA_DEC3_PF=32" "GGML_FA_DEC3=1 GGML_FA_DEC3_PF=128"; do
    printf "   %-40s " "$e"; env $e FA_NO_CHECK=1 FA_BENCH_REPS=300 FA_BENCH_SHAPE=128,32,2,1,$n,48 timeout -s KILL 200 $B/test-fa 2>&1 | grep FA_BENCH; done; done
  for e in GGML_FA_DEC3=0 GGML_FA_DEC3=1; do printf "   %-40s " "8 tokens, $e"; env $e FA_NO_CHECK=1 FA_BENCH_REPS=100 FA_BENCH_SHAPE=128,32,2,8,8448,48 timeout -s KILL 200 $B/test-fa 2>&1 | grep FA_BENCH; done
  MG=$HOME/models/muse-glimmer15/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; [ -s $MG ] || { echo "no $MG"; exit 0; }
  mb="$B/bin/llama-bench -m $MG -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto -b 1024 -ub 1024"
  for r in 1 2; do for d in 0 2048 8192; do for e in GGML_FA_DEC3=0 GGML_FA_DEC3=1; do printf "   decode at depth %-6s %-16s " $d $e
    env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 900 $mb -p 0 -n 64 -d $d -r 2 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; done; done; done
  MD=$HOME/models/muse-glimmer15; MG=$MD/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; DG=$MD/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; [ -s $MG ] && [ -s $DG ] || { echo "model missing"; exit 0; }
  D=$HOME/mgq-$$; mkdir -p $D; U=http://127.0.0.1:18090; T=a64fx/tools/draft-chat.py; PC=/tmp/$USER/mgq-pc-$$; mkdir -p $PC
  up() { local lab=$1; shift; (exec env GGML_SDOT_NUMA_MOVE=1 GGML_SDOT_PK_G256=1 $B/bin/llama-server -m $MG -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mlock -c 16384 -b 1024 -ub 1024 -np 1 --jinja --host 127.0.0.1 --port 18090 "$@" > $D/$lab.log 2>&1) & P=$!
    for i in $(seq 600); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $U/health)" = 200 ] && return 0; kill -0 $P 2>/dev/null || break; sleep 1; done; echo "   $lab: NOT READY"; grep -iE "error|fail|assert|unknown|invalid" $D/$lab.log | tail -8 | cut -c1-220; return 1; }
  down() { kill -INT $P 2>/dev/null; for i in $(seq 60); do kill -0 $P 2>/dev/null || break; sleep 1; done; kill -9 $P 2>/dev/null; wait $P 2>/dev/null; }
  DF="-md $DG --spec-type draft-dflash2 --spec-draft-n-max"; export LLAMA_SPEC_ADAPT=3
  for n in 2 3 4 5 6 7 9 11; do up f$n $DF $n && timeout -s KILL 900 python3 $T speed $U "always $n" x; down
    grep -h "SPECTRACE" $D/f$n.log | sed "s/^.*SPECTRACE/   T$n/" > $D/t$n; echo "   rounds of length $n: $(awk '{n++; d+=$4; v+=$5; a+=$3} END{if(n) printf "%d, accepted %.2f, drafter %.1f ms, verify %.1f ms", n, a/n, d/n/1000, v/n/1000}' $D/t$n)"; done
  cat $D/t7 $D/t11; unset LLAMA_SPEC_ADAPT; rm -rf $D $PC ;;
mgP)
  # Muse, adaptive drafts again with the costs that q175 measured (a stop after 12 lost plain tokens instead of 3, up to 30 of earlier gains kept, verify time fitted without plain
  # rounds, drafts cut to the best length or to nothing), against always 7 (q175: code 49.2, prose 30.4; first version 43-46 / 36.6; no drafts 36.5 / 36.8 tok/s); then the
  # cache through RAM after a restart, where an older, shorter state had stood before the newer one                                                  ~25 min
  MD=$HOME/models/muse-glimmer15; MG=$MD/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; DG=$MD/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; [ -s $MG ] && [ -s $DG ] || { echo "model missing"; exit 0; }
  D=$HOME/mgp-$$; mkdir -p $D; U=http://127.0.0.1:18090; T=a64fx/tools/draft-chat.py; PC=/tmp/$USER/mgp-pc-$$; mkdir -p $PC
  up() { local lab=$1; shift; (exec env GGML_SDOT_NUMA_MOVE=1 GGML_SDOT_PK_G256=1 $B/bin/llama-server -m $MG -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mlock -c 16384 -b 1024 -ub 1024 -np 1 --jinja --host 127.0.0.1 --port 18090 "$@" > $D/$lab.log 2>&1) & P=$!
    for i in $(seq 600); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $U/health)" = 200 ] && return 0; kill -0 $P 2>/dev/null || break; sleep 1; done; echo "   $lab: NOT READY"; grep -iE "error|fail|assert|unknown|invalid" $D/$lab.log | tail -8 | cut -c1-220; return 1; }
  down() { kill -INT $P 2>/dev/null; for i in $(seq 60); do kill -0 $P 2>/dev/null || break; sleep 1; done; kill -9 $P 2>/dev/null; wait $P 2>/dev/null; }
  DF="-md $DG --spec-type draft-dflash2 --spec-draft-n-max"
  for r in 1 2; do
    for c in "2 7 adaptive-7" "2 11 adaptive-11" "2 15 adaptive-15" "0 7 always-7"; do set -- $c; export LLAMA_SPEC_ADAPT=$1; up s$1$2 $DF $2 && timeout -s KILL 900 python3 $T speed $U "$3" x; down
      grep -h "drafts in the last request" $D/s$1$2.log | sed 's/^.*request: /      /' | cut -c1-230; done; done
  unset LLAMA_SPEC_ADAPT; export LLAMA_CACHE_DISK=$PC LLAMA_CACHE_DISK_MIB=20000 LLAMA_CACHE_DISK_PERSIST=1
  for l in ram; do rm -rf $PC/*; rm -f $D/st.json; [ $l = ram ] && CR=4096 || CR=32
    for k in 1 2; do up c$l$k $DF 7 --cache-ram $CR && timeout -s KILL 900 python3 $T cache $U "$l, launch $k" $D/st.json; down; grep -hE "SSD tier opened|from SSD|failed to|does not match|pos_max=" $D/c$l$k.log | sed 's/^.*srv */      /' | cut -c1-200 | head -8; done; done
  unset LLAMA_CACHE_DISK LLAMA_CACHE_DISK_MIB LLAMA_CACHE_DISK_PERSIST; rm -rf $D $PC ;;
mgN)
  # Muse with adaptive drafts (the switch of the Snapdragon port: off after a loss of 3 plain tokens, silent guesses while off; and drafts cut by the drafter's own
  # confidence), six prompts, mostly code: none / always 7 / switch / switch + cut, two rounds. Then the context cache with drafts: two conversations that push each
  # other out of the slot, through RAM and SSD, and after a restart (q173: code 37 / 43, prose 37 / 35, edit 36 / 67 tok/s)                          ~40 min
  MD=$HOME/models/muse-glimmer15; MG=$MD/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; DG=$MD/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; [ -s $MG ] && [ -s $DG ] || { echo "model missing"; exit 0; }
  D=$HOME/mgn-$$; mkdir -p $D; U=http://127.0.0.1:18090; T=a64fx/tools/draft-chat.py; PC=/tmp/$USER/mgn-pc-$$; mkdir -p $PC
  up() { local lab=$1; shift; (exec env GGML_SDOT_NUMA_MOVE=1 GGML_SDOT_PK_G256=1 $B/bin/llama-server -m $MG -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mlock -c 16384 -b 1024 -ub 1024 -np 1 --jinja --host 127.0.0.1 --port 18090 "$@" > $D/$lab.log 2>&1) & P=$!
    for i in $(seq 600); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $U/health)" = 200 ] && return 0; kill -0 $P 2>/dev/null || break; sleep 1; done; echo "   $lab: NOT READY"; grep -iE "error|fail|assert|unknown|invalid" $D/$lab.log | tail -8 | cut -c1-220; return 1; }
  down() { kill -INT $P 2>/dev/null; for i in $(seq 60); do kill -0 $P 2>/dev/null || break; sleep 1; done; kill -9 $P 2>/dev/null; wait $P 2>/dev/null; }
  DF="-md $DG --spec-type draft-dflash2 --spec-draft-n-max"
  for r in 1 2; do
    up p$r && timeout -s KILL 900 python3 $T speed $U "no drafts" x; down
    for c in "0 7 always-7" "1 7 switch-7" "2 7 switch+cut-7" "2 11 switch+cut-11"; do set -- $c; export LLAMA_SPEC_ADAPT=$1; up s$1$2 $DF $2 && timeout -s KILL 900 python3 $T speed $U "$3" x; down
      grep -h "drafts in the last request" $D/s$1$2.log | sed 's/^.*request: /      /' | cut -c1-230; done; done
  unset LLAMA_SPEC_ADAPT; export LLAMA_CACHE_DISK=$PC LLAMA_CACHE_DISK_MIB=20000 LLAMA_CACHE_DISK_PERSIST=1
  for l in ram ssd; do rm -rf $PC/*; rm -f $D/st.json; [ $l = ram ] && CR=4096 || CR=32
    for k in 1 2; do up c$l$k $DF 7 --cache-ram $CR && timeout -s KILL 900 python3 $T cache $U "$l, launch $k" $D/st.json; down; grep -hE "SSD tier opened|from SSD|failed to|does not match|pos_max=" $D/c$l$k.log | sed 's/^.*srv */      /' | cut -c1-200 | head -8; done; done
  unset LLAMA_CACHE_DISK LLAMA_CACHE_DISK_MIB LLAMA_CACHE_DISK_PERSIST; rm -rf $D $PC ;;
mgM)
  # Muse, prefill: the matrix products run at 12-13 of 24.55 TOPS with one float step per 256 (q172: 250 tok/s at 512, 218 at 4096, 189 at 16k). A tile pair's
  # weights (106 / 320 KB) do not fit L1 (64 KB): GGML_SDOT_PK_KC=N cuts the matrix along K, now also in the fused gate + up step; prefetch
  # variants; prompt batches of 2048. Two rounds, then the phases and the op profile of the default and of two cuts                          ~35 min
  MG=$HOME/models/muse-glimmer15/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; [ -s $MG ] || { echo "no $MG"; exit 0; }; export GGML_SDOT_NUMA_MOVE=1 GGML_SDOT_PK_G256=1
  for k in 8 32; do echo "== test-sdot, fused prompt step, KC=$k: $(GGML_SDOT_PK_KC=$k GGML_SDOT_PK_ORD=1 GGML_SDOT_Q4=1 SDOT_TEST_GLUPP=1 timeout -s KILL 300 $B/test-sdot 2>&1 | tail -n 1)"; done
  mb="$B/bin/llama-bench -m $MG -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto"
  pp() { local p=$1 u=$2 r=$3; shift 3; env "$@" timeout -s KILL 900 $mb -b $u -ub $u -p $p -n 0 -r $r -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  for r in 1 2; do for e in GGML_SDOT_PK_KC=0 GGML_SDOT_PK_KC=16 GGML_SDOT_PK_KC=32 GGML_SDOT_PK_KC=48 GGML_SDOT_PK_KC=64 GGML_SDOT_PK_KC=104 GGML_SDOT_PK_PF=0 GGML_SDOT_PK_PF=3 GGML_SDOT_PK_PF=5 "GGML_SDOT_PK_KC=32 GGML_SDOT_PK_PF=3"; do printf "   2048, batch 1024  %-42s " "$e"; pp 2048 1024 2 $e; done; done
  for u in 512 1024 2048; do printf "   4096, batch %-5s " $u; pp 4096 $u 2 GGML_SDOT_PK_KC=0; done
  for e in GGML_SDOT_PK_KC=0 GGML_SDOT_PK_KC=32 GGML_SDOT_PK_KC=64; do echo "== phases and ops, 2048 tokens, $e"
    env $e GGML_PK_PROF=1 timeout -s KILL 600 $mb -b 1024 -ub 1024 -p 2048 -n 0 -r 1 2>&1 | grep -iE "pk_prof|K= *[0-9]+|quant" | head -n 12 | cut -c1-170 | sed 's/^/   /'; done ;;
qwE)
  # Qwen4: does the prompt kernel with one float step per 256 weights (GGML_SDOT_PK_G256=1, Muse +15%, KLD 0.0019) apply to it, and is it safe as the default?
  # Prefill at 512 / 4096, perplexity 16 x 512 and KL divergence against the present kernel                                                    ~25 min
  export GGML_SDOT_NUMA_MOVE=1
  pp() { local p=$1; shift; env "$@" timeout -s KILL 900 $BENCH -p $p -n 0 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  for r in 1 2; do for p in 512 4096; do for e in GGML_SDOT_PK_G256=0 GGML_SDOT_PK_G256=1; do printf "   %-6s %-22s " $p $e; pp $p $e; done; done; done
  D=$HOME/qwe-$$; mkdir -p $D; cat docs/*.md docs/*/*.md README.md 2>/dev/null | head -c 120000 > $D/t.txt; P="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/t.txt -c 512 --chunks 16 -b 512 -ub 512"
  echo "== perplexity, GGML_SDOT_PK_G256=0: $(GGML_SDOT_PK_G256=0 timeout -s KILL 900 $P --kl-divergence-base $D/kl.bin 2>&1 | grep -E 'Final estimate' | cut -c1-120)"
  for e in GGML_SDOT_PK_G256=0 GGML_SDOT_PK_G256=1; do echo "== $e against that run"; env $e timeout -s KILL 900 $P --kl-divergence-base $D/kl.bin --kl-divergence 2>&1 | grep -E "Mean *KLD|Maximum KLD|Same top|PPL\(Q\)  |error" | cut -c1-120 | sed 's/^/   /'; done; rm -rf $D ;;
mgL)
  # Muse Glimmer 1.5 with its DFlash-2 drafter again, with the decode kernels of 12-27 (shared input rows, even split): no drafts, up to 7, up to 11
  # (q168: code 31.8 / 43.7 / 30.7, prose 31.8 / 32.9 / 30.8, edit 30.9 / 72.7 / 67.0 tok/s)                                              ~25 min
  MD=$HOME/models/muse-glimmer15; MG=$MD/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; DG=$MD/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; [ -s $MG ] && [ -s $DG ] || { echo "model missing"; exit 0; }
  D=$HOME/mgl-$$; mkdir -p $D; U=http://127.0.0.1:18090; export GGML_SDOT_NUMA_MOVE=1
  cat > $D/ask.py <<'PY'
import json, sys, urllib.request
url, out, lab = sys.argv[1:4]; ref = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else None
qs = { "code": "Write a complete C implementation of a red-black tree with insert, delete and in-order traversal, with comments.",
       "prose": "Explain to a new graduate student how a modern supercomputer is built, from the processor to the network and the file system.",
       "edit": "Rewrite this Python function with type hints and a docstring, keep everything else as it is, and print the whole result:\n" + open("a64fx/tools/server-bench.py").read()[:3500] }
res = {}; op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
for k, q in qs.items():
    b = { "messages": [{ "role": "user", "content": q }], "temperature": 0, "max_tokens": 400, "cache_prompt": False, "chat_template_kwargs": { "reasoning_effort": "low" } }
    r = json.load(op.open(urllib.request.Request(url + "/v1/chat/completions", json.dumps(b).encode(), { "Content-Type": "application/json" }), timeout=600))
    m = r["choices"][0]["message"]; t = r.get("timings", {}); txt = (m.get("reasoning_content") or "") + "\n--\n" + (m.get("content") or ""); res[k] = txt
    same = "" if ref is None else "; text as without drafts" if ref[k] == txt else "; text differs from char %d of %d" % (next((i for i, (a, c) in enumerate(zip(ref[k], txt)) if a != c), min(len(ref[k]), len(txt))), len(ref[k]))
    dn = t.get("draft_n", 0)
    print("   %-22s %-6s prompt %5d at %6.1f tok/s, %4d tokens at %6.2f tok/s%s%s" % (lab, k, t.get("prompt_n", 0), t.get("prompt_per_second", 0), t.get("predicted_n", 0), t.get("predicted_per_second", 0), "; drafts %d, accepted %.0f%%" % (dn, 100.0 * t.get("draft_n_accepted", 0) / dn) if dn else "", same), flush=True)
    if ref is None and k == "prose": print("   | " + txt[-300:].replace("\n", "\n   | "))
json.dump(res, open(out, "w"))
PY
  up() { local lab=$1; shift; (exec env GGML_SDOT_NUMA_MOVE=1 $B/bin/llama-server -m $MG -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mlock -c 16384 -b 1024 -ub 1024 -np 1 --jinja --host 127.0.0.1 --port 18090 "$@" > $D/$lab.log 2>&1) & P=$!
    for i in $(seq 600); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $U/health)" = 200 ] && return 0; kill -0 $P 2>/dev/null || break; sleep 1; done; echo "   $lab: NOT READY"; grep -iE "error|fail|assert|unknown|invalid" $D/$lab.log | tail -8 | cut -c1-220; return 1; }
  down() { kill -INT $P 2>/dev/null; for i in $(seq 60); do kill -0 $P 2>/dev/null || break; sleep 1; done; kill -9 $P 2>/dev/null; wait $P 2>/dev/null; }
  up plain && timeout -s KILL 900 python3 $D/ask.py $U $D/ref.json "no drafts" | grep -v "   |"; down
  for c in "0 7" "1 7" "0 11" "1 11"; do set -- $c; export LLAMA_SPEC_ADAPT=$1; up a$1n$2 -md $DG --spec-type draft-dflash2 --spec-draft-n-max $2 && timeout -s KILL 900 python3 $D/ask.py $U $D/x.json "up to $2, pause=$1" $D/ref.json; down; done
  rm -rf $D ;;
mgJ)
  # Muse Glimmer 1.5 30B, prefill on one node: its weights have one scale per 256 everywhere, so the prompt kernel can do its float step once per 256 instead of per 64
  # (GGML_SDOT_PK_G256=1; the 8-bit prompt activations then share a scale over 256 too): speed at 512 / 4096 / 16384 tokens, perplexity and KL divergence
  # against the present kernel, op profile (q162: 218 tok/s at 512, 196 at 4096)                                                              ~30 min
  MG=$HOME/models/muse-glimmer15/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; [ -s $MG ] || { echo "no $MG"; exit 0; }; export GGML_SDOT_NUMA_MOVE=1
  echo "== test-sdot: $(GGML_SDOT_PK_G256=1 SDOT_TEST_G256=1 timeout -s KILL 300 $B/test-sdot 2>&1 | tail -n 1)"
  R="-t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100"; mb="$B/bin/llama-bench -m $MG $R -fa 1 -lzm auto -b 1024 -ub 1024"
  pp() { local p=$1 r=$2; shift 2; env "$@" timeout -s KILL 900 $mb -p $p -n 0 -r $r -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  for r in 1 2; do for p in 512 4096; do for e in GGML_SDOT_PK_G256=0 GGML_SDOT_PK_G256=1; do printf "   %-6s %-22s " $p $e; pp $p 2 $e; done; done; done
  for e in GGML_SDOT_PK_G256=0 GGML_SDOT_PK_G256=1; do printf "   %-6s %-22s " 16384 $e; pp 16384 1 $e; done
  D=$HOME/mgj-$$; mkdir -p $D; cat docs/*.md docs/*/*.md README.md 2>/dev/null | head -c 120000 > $D/t.txt; P="$B/bin/llama-perplexity -m $MG $R -fa on -f $D/t.txt -c 512 --chunks 16 -b 512 -ub 512"
  for e in GGML_SDOT_PK_G256=0 GGML_SDOT_PK_G256=1; do echo "== perplexity, 16 x 512, $e: $(env $e timeout -s KILL 600 $P $([ $e = GGML_SDOT_PK_G256=0 ] && echo --kl-divergence-base $D/kl.bin) 2>&1 | grep -E "Final estimate" | cut -c1-120)"; done
  echo "== against the present kernel"; GGML_SDOT_PK_G256=1 timeout -s KILL 600 $P --kl-divergence-base $D/kl.bin --kl-divergence 2>&1 | grep -E "Mean *KLD|Maximum KLD|Same top|same|PPL|error" | cut -c1-120 | sed 's/^/   /'
  echo "== profile, 4096 tokens"; GGML_SDOT_PK_G256=1 GGML_OP_PROF=2 timeout -s KILL 600 $mb -p 4096 -n 0 -r 1 2>&1 | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{print b[n]}' | head -n 18 | cut -c1-130 | sed 's/^/   /'; rm -rf $D ;;
mgK)
  # Muse, decode: the run-ahead stream without bookkeeping per line (the first version, q171: 30.4 tok/s at every distance against 36.0; even cut alone, now
  # the default: 38.0). Two rounds, then the profile at two distances                                                                          ~30 min
  MG=$HOME/models/muse-glimmer15/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; [ -s $MG ] || { echo "no $MG"; exit 0; }; export GGML_SDOT_NUMA_MOVE=1
  mb="$B/bin/llama-bench -m $MG -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto -b 1024 -ub 1024"
  tg() { env "$@" timeout -s KILL 900 $mb -p 0 -n 64 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  for r in 1 2; do for d in 0 4 8 16 32 64 128 192 256 384; do printf "   GGML_RA=%-5s " $d; tg GGML_RA=$d; done; done
  for d in 0 64; do echo "== decode profile GGML_RA=$d"
    GGML_RA=$d GGML_OP_PROF=60 GGML_OP_PROF_SKIP=3 timeout -s KILL 600 $mb -p 0 -n 64 -r 1 2>&1 | awk '/=== GGML_OP_PROF \(/{b=""} {b=b"\n"$0} END{print b}' | head -n 16 | cut -c1-135 | sed 's/^/   /'; done ;;
qwD)
  # Qwen4 decode at depth 0, five rounds: the two switches that looked like +1% in q170, together and without GGML_NEXT_PF                   ~25 min
  tg() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 900 $BENCH -p 0 -n 64 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  for r in 1 2 3 4 5; do for e in "GGML_SDOT_PFX=0" "GGML_SDOT_PFX=2 GGML_MOE_PFD=32" "GGML_SDOT_PFX=2 GGML_MOE_PFD=32 GGML_HC_UPW=1"; do printf "   %-55s " "$e"; tg $e; done; done ;;
mgI)
  # Muse Glimmer 1.5 30B, one node: the run-ahead stream (GGML_RA=KB per thread): every thread knows the weights it reads in a token and requests them this far
  # ahead, across matrices, layers and tokens; distances 4 .. 384 KB (12 threads share 8 MB of L2). SKALL alone: the same matrix path without it. Two rounds,
  # then the profile at three distances (q170: 35.2-36.3 tok/s)                                                                             ~35 min
  MG=$HOME/models/muse-glimmer15/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; [ -s $MG ] || { echo "no $MG"; exit 0; }; export GGML_SDOT_NUMA_MOVE=1
  for e in GGML_RA=0 "GGML_SDOT_SKALL=1" GGML_RA=64; do echo "== test-sdot $e: $(env $e SDOT_TEST_WIDE=1 timeout -s KILL 200 $B/test-sdot 2>&1 | grep -c ' OK') OK; $(env $e SDOT_TEST_WIDE=1 timeout -s KILL 200 $B/test-sdot 2>&1 | tail -n 1)"; done
  mb="$B/bin/llama-bench -m $MG -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto -b 1024 -ub 1024"
  tg() { env "$@" timeout -s KILL 900 $mb -p 0 -n 64 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  for r in 1 2; do for e in GGML_RA=0 GGML_SDOT_SKALL=1 GGML_RA=4 GGML_RA=8 GGML_RA=16 GGML_RA=32 GGML_RA=64 GGML_RA=128 GGML_RA=192 GGML_RA=256 GGML_RA=384; do printf "   %-22s " "$e"; tg $e; done; done
  for e in GGML_SDOT_SKALL=1 GGML_RA=16 GGML_RA=128; do echo "== decode profile $e"
    env $e GGML_OP_PROF=60 GGML_OP_PROF_SKIP=3 timeout -s KILL 600 $mb -p 0 -n 64 -r 1 2>&1 | awk '/=== GGML_OP_PROF \(/{b=""} {b=b"\n"$0} END{print b}' | head -n 16 | cut -c1-135 | sed 's/^/   /'; done ;;
qwA)
  # Prefetch into the next tile / expert (GGML_SDOT_PFX), hc up tiles during the wait (GGML_HC_UPW), the next matrix at a node's end (GGML_NEXT_PF): kernel
  # tests at 48 threads, everything off and everything on; then the raw kernels from HBM                                               ~12 min
  for e in "GGML_SDOT_PFX=0" "GGML_SDOT_PFX=1 GGML_HC_UPW=1 GGML_NEXT_PF=32" "GGML_SDOT_PFX=2 GGML_HC_UPW=1 GGML_NEXT_PF=32"; do echo "== $e"
    for t in test-hcmix test-ffnhalf test-mixer; do env $e GGML_SDOT_Q4=1 timeout -s KILL 300 $B/$t > /tmp/qwa-$$ 2>&1; echo "   $t: exit $?, $(grep -c ' OK' /tmp/qwa-$$) OK, $(grep -c FAIL /tmp/qwa-$$) failed; $(tail -n 1 /tmp/qwa-$$ | cut -c1-120)"; grep FAIL /tmp/qwa-$$ | head -n 4; done
    env $e GGML_SDOT_Q4=1 SDOT_TEST_CMGQ_ONLY=1 timeout -s KILL 300 $B/test-sdot > /tmp/qwa-$$ 2>&1; echo "   test-sdot: exit $?, $(grep -c ' OK' /tmp/qwa-$$) OK, $(grep -c FAIL /tmp/qwa-$$) failed"; done; rm -f /tmp/qwa-$$ ;;
qwB)
  # Qwen4 decode, one node, 64 tokens at depth 0, three rounds: the prefetch switches one by one and together, then the engine's phases     ~35 min
  tg() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 900 $BENCH -p 0 -n 64 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  A="GGML_SDOT_PFX=2 GGML_MOE_PFD=32 GGML_HC_UPW=1 GGML_NEXT_PF=32"
  for r in 1 2 3; do for e in "GGML_SDOT_PFX=0" "GGML_SDOT_PFX=1" "GGML_SDOT_PFX=2" "GGML_SDOT_PFX=2 GGML_MOE_PFD=32" "GGML_HC_UPW=1" "GGML_NEXT_PF=32" "$A"; do printf "   %-75s " "$e"; tg $e; done; done
  for e in "GGML_SDOT_PFX=0" "$A"; do echo "== engine phases $e"
    env $e GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 1 2>&1 | grep -E "^ +(hc|[ABCM][0-9/]*|quant|routing)[: ]|per call \(thread 0|sum of" | cut -c1-110 | sed 's/^/   /'; done ;;
qwC)
  # Qwen4 decode at depth 8k and 32k, all prefetch switches off / on, two rounds                                                          ~30 min
  tg() { local d=$1; shift; env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 900 $BENCH -p 0 -n 64 -d $d -r 2 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  for r in 1 2; do for d in 8192 32768; do for e in "GGML_SDOT_PFX=0" "GGML_SDOT_PFX=2 GGML_MOE_PFD=32 GGML_HC_UPW=1 GGML_NEXT_PF=32"; do printf "   depth %-6s %-75s " $d "$e"; tg $d $e; done; done; done ;;
mgH)
  # Muse Glimmer 1.5 30B (dense), one node: shared input rows (now also in the fused gate + up step), prefetch into the next tile and the next matrix;
  # 64 tokens at depth 0, three rounds, then the decode profile old / new (q164: 32.7-33.2 tok/s)                                          ~30 min
  MG=$HOME/models/muse-glimmer15/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; [ -s $MG ] || { echo "no $MG"; exit 0; }; export GGML_SDOT_NUMA_MOVE=1
  mb="$B/bin/llama-bench -m $MG -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto -b 1024 -ub 1024"
  tg() { env "$@" timeout -s KILL 900 $mb -p 0 -n 64 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  for r in 1 2 3; do for e in "GGML_SDOT_CMGQ=0" "GGML_SDOT_CMGQ=1" "GGML_SDOT_PFX=1" "GGML_SDOT_PFX=2" "GGML_NEXT_PF=32" "GGML_SDOT_PFX=2 GGML_NEXT_PF=32"; do printf "   %-40s " "$e"; tg $e; done; done
  for e in "GGML_SDOT_CMGQ=0" "GGML_SDOT_PFX=2 GGML_NEXT_PF=32"; do echo "== decode profile $e"
    env $e GGML_OP_PROF=60 GGML_OP_PROF_SKIP=3 timeout -s KILL 600 $mb -p 0 -n 64 -r 1 2>&1 | awk '/=== GGML_OP_PROF \(/{b=""} {b=b"\n"$0} END{print b}' | head -n 40 | cut -c1-135 | sed 's/^/   /'; done ;;
dsFP)
  # mxfp4 experts: fused gate + up + SwiGLU, plain and clamped, 4 to 48 threads, beside the single matmuls                     ~5 min
  SDOT_TEST_FP4_ONLY=1 timeout -s KILL 900 $B/test-sdot > /tmp/dsfp-$$ 2>&1; echo "== test-sdot mxfp4: exit $?, $(grep -c ' OK' /tmp/dsfp-$$) lines OK, $(grep -c FAIL /tmp/dsfp-$$) failed, $(grep -c GLU /tmp/dsfp-$$) of them the fused step; $(tail -n 1 /tmp/dsfp-$$)"
  grep FAIL /tmp/dsfp-$$ | head -n 8; grep GLU /tmp/dsfp-$$ | tail -n 4; rm -f /tmp/dsfp-$$ ;;
mgG)
  # Small batches: 4-7 tokens on the prompt kernel and L2 weight prefetch up to 24 tokens (new defaults) against the old ones, Muse Glimmer 1.5 and
  # Qwen4 (shared kernels); then drafts that pause when they do not pay (LLAMA_SPEC_ADAPT), Muse with drafts of up to 7 and 11      ~25 min
  MD=$HOME/models/muse-glimmer15; MG=$MD/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; DG=$MD/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; [ -s $MG ] && [ -s $DG ] || { echo "model missing"; exit 0; }
  D=$HOME/mgg-$$; mkdir -p $D; U=http://127.0.0.1:18090; export GGML_SDOT_NUMA_MOVE=1
  bt() { local x=$1; printf '   %-8s %-42s' $2 "${3:-new defaults}"; for T in 3 4 5 8 12 512; do env $3 timeout -s KILL 200 $B/bin/llama-bench -m $x -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto -b 1024 -ub 1024 -p $T -n 0 -r 15 -o jsonl 2>/dev/null | python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    if l.startswith('{'): j = json.loads(l); print(' %3d: %6.1f ms' % (j['n_prompt'], st.median(j['samples_ns']) / 1e6), end='')"; done; echo; }
  O="GGML_SDOT_PK_MINT=8 GGML_SDOT_PK_PF=1"; for r in 1 2; do bt $M qwen4 ""; bt $M qwen4 "$O"; done; bt $MG muse ""; bt $MG muse "$O"
  cat > $D/ask.py <<'PY'
import json, sys, urllib.request
url, out, lab = sys.argv[1:4]; ref = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else None
qs = { "code": "Write a complete C implementation of a red-black tree with insert, delete and in-order traversal, with comments.",
       "prose": "Explain to a new graduate student how a modern supercomputer is built, from the processor to the network and the file system.",
       "edit": "Rewrite this Python function with type hints and a docstring, keep everything else as it is, and print the whole result:\n" + open("a64fx/tools/server-bench.py").read()[:3500] }
res = {}; op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
for k, q in qs.items():
    b = { "messages": [{ "role": "user", "content": q }], "temperature": 0, "max_tokens": 400, "cache_prompt": False, "chat_template_kwargs": { "reasoning_effort": "low" } }
    r = json.load(op.open(urllib.request.Request(url + "/v1/chat/completions", json.dumps(b).encode(), { "Content-Type": "application/json" }), timeout=600))
    m = r["choices"][0]["message"]; t = r.get("timings", {}); txt = (m.get("reasoning_content") or "") + "\n--\n" + (m.get("content") or ""); res[k] = txt
    same = "" if ref is None else "; text as without drafts" if ref[k] == txt else "; text differs from char %d of %d" % (next((i for i, (a, c) in enumerate(zip(ref[k], txt)) if a != c), min(len(ref[k]), len(txt))), len(ref[k]))
    dn = t.get("draft_n", 0)
    print("   %-22s %-6s prompt %5d at %6.1f tok/s, %4d tokens at %6.2f tok/s%s%s" % (lab, k, t.get("prompt_n", 0), t.get("prompt_per_second", 0), t.get("predicted_n", 0), t.get("predicted_per_second", 0), "; drafts %d, accepted %.0f%%" % (dn, 100.0 * t.get("draft_n_accepted", 0) / dn) if dn else "", same), flush=True)
    if ref is None and k == "prose": print("   | " + txt[-300:].replace("\n", "\n   | "))
json.dump(res, open(out, "w"))
PY
  up() { local lab=$1; shift; (exec env GGML_SDOT_NUMA_MOVE=1 $B/bin/llama-server -m $MG -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mlock -c 16384 -b 1024 -ub 1024 -np 1 --jinja --host 127.0.0.1 --port 18090 "$@" > $D/$lab.log 2>&1) & P=$!
    for i in $(seq 600); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $U/health)" = 200 ] && return 0; kill -0 $P 2>/dev/null || break; sleep 1; done; echo "   $lab: NOT READY"; grep -iE "error|fail|assert|unknown|invalid" $D/$lab.log | tail -8 | cut -c1-220; return 1; }
  down() { kill -INT $P 2>/dev/null; for i in $(seq 60); do kill -0 $P 2>/dev/null || break; sleep 1; done; kill -9 $P 2>/dev/null; wait $P 2>/dev/null; }
  up plain && timeout -s KILL 900 python3 $D/ask.py $U $D/ref.json "no drafts" | grep -v "   |"; down
  for c in "0 7" "1 7" "0 11" "1 11"; do set -- $c; export LLAMA_SPEC_ADAPT=$1; up a$1n$2 -md $DG --spec-type draft-dflash2 --spec-draft-n-max $2 && timeout -s KILL 900 python3 $D/ask.py $U $D/x.json "up to $2, pause=$1" $D/ref.json; down; done
  rm -rf $D ;;
mgF)
  # Muse Glimmer 1.5: passes of 2 .. 16 tokens (checking drafts) are slow (q166, ms: 1: 30, 2: 42, 4: 63, 5: 72, 8: 61, 12: 73, 16: 110; prefill rate
  # would be 39 for 8). Sweep of the dense kernel's switches at 4, 5, 8 and 16 tokens, 15 repetitions each                       ~20 min
  MG=$HOME/models/muse-glimmer15/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; [ -s $MG ] || { echo "no $MG"; exit 0; }; export GGML_SDOT_NUMA_MOVE=1
  bt() { printf '   %-44s' "${1:-default}"; for T in 2 4 5 8 16; do env $1 timeout -s KILL 200 $B/bin/llama-bench -m $MG -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -b 1024 -ub 1024 -p $T -n 0 -r 15 -o jsonl 2>/dev/null | python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    if l.startswith('{'): j = json.loads(l); print(' %2d: %6.1f ms' % (j['n_prompt'], st.median(j['samples_ns']) / 1e6), end='')"; done; echo; }
  bt ""; bt GGML_SDOT_PK_MINT=2; bt GGML_SDOT_PK_MINT=4; bt "GGML_SDOT_PK_PF=3"; bt "GGML_SDOT_PK_PF=5"; bt "GGML_SDOT_PK_PF=5 GGML_SDOT_PK_L2D=32"; bt "GGML_SDOT_PK_PF=5 GGML_SDOT_PK_L2D=64"; bt "GGML_SDOT_PK_PF=7"; bt "GGML_SDOT_PK_KC=128"; bt "GGML_SDOT_PK_TG=8"; bt "" ;;
mgE)
  # Muse Glimmer 1.5 + DFlash-2, the profile mgD cut off: last op table of a run with drafts of up to 7 (target T = 8, drafter T = 16), and the
  # target alone on small batches, ms per batch of 1 .. 32 tokens                                                               ~10 min
  MD=$HOME/models/muse-glimmer15; MG=$MD/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; DG=$MD/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf
  [ -s $MG ] && [ -s $DG ] && [ -x $B/bin/llama-server ] || { echo "model, drafter or llama-server missing"; exit 0; }
  D=$HOME/mge-$$; mkdir -p $D; U=http://127.0.0.1:18090
  for T in 1 2 3 4 5 8 9 12 16 24 32; do GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 300 $B/bin/llama-bench -m $MG -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -b 1024 -ub 1024 -p $T -n 0 -r 20 -o jsonl 2>/dev/null | python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    if l.startswith('{'): j = json.loads(l); print('   batch of %2d: median %.1f ms' % (j['n_prompt'], st.median(j['samples_ns']) / 1e6))"; done
  cat > $D/ask.py <<'PY'
import json, sys, urllib.request
url, out, lab = sys.argv[1:4]; ref = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else None
qs = { "code": "Write a complete C implementation of a red-black tree with insert, delete and in-order traversal, with comments.",
       "prose": "Explain to a new graduate student how a modern supercomputer is built, from the processor to the network and the file system.",
       "edit": "Rewrite this Python function with type hints and a docstring, keep everything else as it is, and print the whole result:\n" + open("a64fx/tools/server-bench.py").read()[:3500] }
res = {}; op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
for k, q in qs.items():
    b = { "messages": [{ "role": "user", "content": q }], "temperature": 0, "max_tokens": 400, "cache_prompt": False, "chat_template_kwargs": { "reasoning_effort": "low" } }
    r = json.load(op.open(urllib.request.Request(url + "/v1/chat/completions", json.dumps(b).encode(), { "Content-Type": "application/json" }), timeout=600))
    m = r["choices"][0]["message"]; t = r.get("timings", {}); txt = (m.get("reasoning_content") or "") + "\n--\n" + (m.get("content") or ""); res[k] = txt
    same = "" if ref is None else "; text as without drafts" if ref[k] == txt else "; text differs from char %d of %d" % (next((i for i, (a, c) in enumerate(zip(ref[k], txt)) if a != c), min(len(ref[k]), len(txt))), len(ref[k]))
    dn = t.get("draft_n", 0)
    print("   %-22s %-6s prompt %5d at %6.1f tok/s, %4d tokens at %6.2f tok/s%s%s" % (lab, k, t.get("prompt_n", 0), t.get("prompt_per_second", 0), t.get("predicted_n", 0), t.get("predicted_per_second", 0), "; drafts %d, accepted %.0f%%" % (dn, 100.0 * t.get("draft_n_accepted", 0) / dn) if dn else "", same), flush=True)
    if ref is None and k == "prose": print("   | " + txt[-300:].replace("\n", "\n   | "))
json.dump(res, open(out, "w"))
PY
  up() { local lab=$1; shift; (exec env GGML_SDOT_NUMA_MOVE=1 $B/bin/llama-server -m $MG -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mlock -c 16384 -b 1024 -ub 1024 -np 1 --jinja --host 127.0.0.1 --port 18090 "$@" > $D/$lab.log 2>&1) & P=$!
    for i in $(seq 600); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $U/health)" = 200 ] && return 0; kill -0 $P 2>/dev/null || break; sleep 1; done; echo "   $lab: NOT READY"; grep -iE "error|fail|assert|unknown|invalid" $D/$lab.log | tail -8 | cut -c1-220; return 1; }
  down() { kill -INT $P 2>/dev/null; for i in $(seq 60); do kill -0 $P 2>/dev/null || break; sleep 1; done; kill -9 $P 2>/dev/null; wait $P 2>/dev/null; }
  export GGML_OP_PROF=2; up p2 -md $DG --spec-type draft-dflash2 --spec-draft-n-max 7 && timeout -s KILL 900 python3 $D/ask.py $U $D/p2.json "drafts of up to 7" | grep -v "   |"; down; unset GGML_OP_PROF
  tac $D/p2.log | awk '{print} /=== GGML_OP_PROF/{exit}' | tac | cut -c1-150 | head -n 95 | sed 's/^/   /'
  rm -rf $D ;;
mgD)
  # Muse Glimmer 1.5 + DFlash-2: a round with 3 or 7 drafts takes about 82 ms against 32 for one token (q163), where checking 8 tokens should take
  # about 40: where the rest goes (time per draft pass, op profile of target and drafter together). Then: do batches of 8 give the logits of
  # single tokens (perplexity and KL divergence, 2 x 512 tokens)                                                                ~12 min
  MD=$HOME/models/muse-glimmer15; MG=$MD/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; DG=$MD/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf
  [ -s $MG ] && [ -s $DG ] && [ -x $B/bin/llama-server ] || { echo "model, drafter or llama-server missing"; exit 0; }
  D=$HOME/mgd-$$; mkdir -p $D; U=http://127.0.0.1:18090
  cat > $D/ask.py <<'PY'
import json, sys, urllib.request
url, out, lab = sys.argv[1:4]; ref = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else None
qs = { "code": "Write a complete C implementation of a red-black tree with insert, delete and in-order traversal, with comments.",
       "prose": "Explain to a new graduate student how a modern supercomputer is built, from the processor to the network and the file system.",
       "edit": "Rewrite this Python function with type hints and a docstring, keep everything else as it is, and print the whole result:\n" + open("a64fx/tools/server-bench.py").read()[:3500] }
res = {}; op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
for k, q in qs.items():
    b = { "messages": [{ "role": "user", "content": q }], "temperature": 0, "max_tokens": 400, "cache_prompt": False, "chat_template_kwargs": { "reasoning_effort": "low" } }
    r = json.load(op.open(urllib.request.Request(url + "/v1/chat/completions", json.dumps(b).encode(), { "Content-Type": "application/json" }), timeout=600))
    m = r["choices"][0]["message"]; t = r.get("timings", {}); txt = (m.get("reasoning_content") or "") + "\n--\n" + (m.get("content") or ""); res[k] = txt
    same = "" if ref is None else "; text as without drafts" if ref[k] == txt else "; text differs from char %d of %d" % (next((i for i, (a, c) in enumerate(zip(ref[k], txt)) if a != c), min(len(ref[k]), len(txt))), len(ref[k]))
    dn = t.get("draft_n", 0)
    print("   %-22s %-6s prompt %5d at %6.1f tok/s, %4d tokens at %6.2f tok/s%s%s" % (lab, k, t.get("prompt_n", 0), t.get("prompt_per_second", 0), t.get("predicted_n", 0), t.get("predicted_per_second", 0), "; drafts %d, accepted %.0f%%" % (dn, 100.0 * t.get("draft_n_accepted", 0) / dn) if dn else "", same), flush=True)
    if ref is None and k == "prose": print("   | " + txt[-300:].replace("\n", "\n   | "))
json.dump(res, open(out, "w"))
PY
  up() { local lab=$1; shift; (exec env GGML_SDOT_NUMA_MOVE=1 $B/bin/llama-server -m $MG -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mlock -c 16384 -b 1024 -ub 1024 -np 1 --jinja --host 127.0.0.1 --port 18090 "$@" > $D/$lab.log 2>&1) & P=$!
    for i in $(seq 600); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $U/health)" = 200 ] && return 0; kill -0 $P 2>/dev/null || break; sleep 1; done; echo "   $lab: NOT READY"; grep -iE "error|fail|assert|unknown|invalid" $D/$lab.log | tail -8 | cut -c1-220; return 1; }
  down() { kill -INT $P 2>/dev/null; for i in $(seq 60); do kill -0 $P 2>/dev/null || break; sleep 1; done; kill -9 $P 2>/dev/null; wait $P 2>/dev/null; }
  for pr in 0 2; do echo "== drafts of up to 7, GGML_OP_PROF=$pr"; [ $pr = 0 ] && unset GGML_OP_PROF || export GGML_OP_PROF=$pr
    up p$pr -md $DG --spec-type draft-dflash2 --spec-draft-n-max 7 && timeout -s KILL 900 python3 $D/ask.py $U $D/p$pr.json "drafts of up to 7" $([ $pr = 2 ] && echo $D/p0.json); down
    grep -hE "statistics|draft acceptance|eval time" $D/p$pr.log | sed 's/^[0-9.]* [IWE] //' | cut -c1-260 | tail -n 12 | sed 's/^/   /'; done; unset GGML_OP_PROF
  awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{for(k=1;k<=n;k++){c=split(b[k],L,"\n"); for(j=1;j<=c&&j<=70;j++) if(L[j]!="") print "   " substr(L[j],1,150)}}' $D/p2.log | head -n 150
  echo "== tokens one by one and in batches of 8"; cat docs/*.md README.md 2>/dev/null | head -c 20000 > $D/t.txt; export GGML_SDOT_NUMA_MOVE=1; R="-t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -c 512 --chunks 2 -f $D/t.txt"
  timeout -s KILL 600 $B/bin/llama-perplexity -m $MG $R -b 512 -ub 1 --kl-divergence-base $D/kl.bin 2>&1 | grep -E "Final estimate|error" | cut -c1-120 | sed 's/^/   ub 1: /'
  for u in 8 512; do timeout -s KILL 600 $B/bin/llama-perplexity -m $MG $R -b 512 -ub $u --kl-divergence-base $D/kl.bin --kl-divergence 2>&1 | grep -E "Mean *KLD|Maximum KLD|Same top|same|error" | cut -c1-120 | sed "s/^/   ub $u against ub 1: /"; done
  rm -rf $D ;;
mgB)
  # Muse Glimmer 1.5 30B with its DFlash-2 drafter on one node, through llama-server: greedy answers (code, prose) without drafts and with
  # drafts of at most 3 / 7 / 15 tokens; tok/s, share of drafts accepted, text against the run without drafts                   ~25 min
  MD=$HOME/models/muse-glimmer15; MG=$MD/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; DQ=$MD/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf; DG=$MD/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf
  [ -s $MG ] || { echo "no $MG (part mgA makes it)"; exit 0; }; [ -x $B/bin/llama-server ] || { echo "llama-server not built"; exit 0; }
  if [ ! -s $DG ]; then echo "== drafter q4_K -> Q4_G64"; $B/q4k-to-g64 $DQ $DG.part && mv $DG.part $DG || { echo "conversion failed"; rm -f $DG.part; exit 0; }; fi
  D=$HOME/mgb-$$; mkdir -p $D; U=http://127.0.0.1:18090
  cat > $D/ask.py <<'PY'
import json, sys, urllib.request
url, out, lab = sys.argv[1:4]; ref = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else None
qs = { "code": "Write a complete C implementation of a red-black tree with insert, delete and in-order traversal, with comments.",
       "prose": "Explain to a new graduate student how a modern supercomputer is built, from the processor to the network and the file system.",
       "edit": "Rewrite this Python function with type hints and a docstring, keep everything else as it is, and print the whole result:\n" + open("a64fx/tools/server-bench.py").read()[:3500] }
res = {}; op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
for k, q in qs.items():
    b = { "messages": [{ "role": "user", "content": q }], "temperature": 0, "max_tokens": 400, "cache_prompt": False, "chat_template_kwargs": { "reasoning_effort": "low" } }
    r = json.load(op.open(urllib.request.Request(url + "/v1/chat/completions", json.dumps(b).encode(), { "Content-Type": "application/json" }), timeout=600))
    m = r["choices"][0]["message"]; t = r.get("timings", {}); txt = (m.get("reasoning_content") or "") + "\n--\n" + (m.get("content") or ""); res[k] = txt
    same = "" if ref is None else "; text as without drafts" if ref[k] == txt else "; text differs from char %d of %d" % (next((i for i, (a, c) in enumerate(zip(ref[k], txt)) if a != c), min(len(ref[k]), len(txt))), len(ref[k]))
    dn = t.get("draft_n", 0)
    print("   %-22s %-6s prompt %5d at %6.1f tok/s, %4d tokens at %6.2f tok/s%s%s" % (lab, k, t.get("prompt_n", 0), t.get("prompt_per_second", 0), t.get("predicted_n", 0), t.get("predicted_per_second", 0), "; drafts %d, accepted %.0f%%" % (dn, 100.0 * t.get("draft_n_accepted", 0) / dn) if dn else "", same), flush=True)
    if ref is None and k == "prose": print("   | " + txt[-300:].replace("\n", "\n   | "))
json.dump(res, open(out, "w"))
PY
  up() { local lab=$1; shift; (exec env GGML_SDOT_NUMA_MOVE=1 $B/bin/llama-server -m $MG -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lm mlock -c 16384 -b 1024 -ub 1024 -np 1 --jinja --host 127.0.0.1 --port 18090 "$@" > $D/$lab.log 2>&1) & P=$!
    for i in $(seq 600); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $U/health)" = 200 ] && return 0; kill -0 $P 2>/dev/null || break; sleep 1; done; echo "   $lab: NOT READY"; grep -iE "error|fail|assert|unknown|invalid" $D/$lab.log | tail -8 | cut -c1-220; return 1; }
  down() { kill -INT $P 2>/dev/null; for i in $(seq 60); do kill -0 $P 2>/dev/null || break; sleep 1; done; kill -9 $P 2>/dev/null; wait $P 2>/dev/null; }
  up plain && timeout -s KILL 900 python3 $D/ask.py $U $D/ref.json "no drafts"; down; R=""; [ -s $D/ref.json ] && R=$D/ref.json
  for n in 3 7 15; do up d$n -md $DG --spec-type draft-dflash2 --spec-draft-n-max $n && timeout -s KILL 900 python3 $D/ask.py $U $D/d$n.json "drafts of up to $n" $R; down; done
  rm -rf $D ;;
mgA)
  # Muse Glimmer 1.5 30B (dense, 52 layers, Meta's INT4 weights as q4_K), first runs on one node: the weights as Q4_G64 with the 4-bit codes
  # copied (q4k-to-g64, once; statistics), perplexity of both files, prefill and decode of both, op profile, an answer            ~35 min
  MD=$HOME/models/muse-glimmer15; MQ=$MD/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf; MG=$MD/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf
  if [ ! -s $MG ]; then echo "== q4_K -> Q4_G64"; $B/q4k-to-g64 $MQ $MG.part && mv $MG.part $MG || { echo "conversion failed"; rm -f $MG.part; exit 0; }; else echo "== statistics"; $B/q4k-to-g64 $MQ; fi
  D=$HOME/mga-$$; mkdir -p $D; cat docs/*.md docs/*/*.md README.md 2>/dev/null | head -c 60000 > $D/t.txt; R="-t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100"; export GGML_SDOT_NUMA_MOVE=1
  echo "== an answer"; timeout -s KILL 400 $B/bin/llama-completion -m $MG $R -fa on -c 4096 -n 160 --temp 0 --jinja -p "Explain in three sentences why memory bandwidth limits token generation on CPUs." -st 2> $D/e | tail -c 1500 | sed 's/^/   | /'; grep -E "eval time|error|failed" $D/e | cut -c1-160
  for x in "$MG" "$MQ"; do echo "== perplexity, 8 x 512 tokens, $(basename $x)"; t0=$SECONDS; timeout -s KILL 900 $B/bin/llama-perplexity -m $x $R -fa on -f $D/t.txt -c 512 --chunks 8 2>&1 | grep -E "Final estimate|error" | cut -c1-120; echo "   $((SECONDS - t0)) s"; done
  bn() { local lab=$1 x=$2; shift 2; timeout -s KILL 900 $B/bin/llama-bench -m $x -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -b 1024 -ub 1024 "$@" -o jsonl 2> $D/e | python3 -c "
import sys, json
for l in sys.stdin:
    if l.startswith('{'):
        j = json.loads(l); print('   $lab: prompt %d, generated %d, depth %d: %.2f tok/s (+- %.2f)' % (j['n_prompt'], j['n_gen'], j['n_depth'], j['avg_ts'], j['stddev_ts']))" | grep . || { echo "   $lab: failed"; tail -4 $D/e | cut -c1-200; }; }
  echo "== speed"; bn Q4_G64 $MG -p 512,4096 -n 0 -r 2; bn Q4_G64 $MG -p 0 -n 64 -r 3; bn Q4_G64 $MG -p 0 -n 64 -d 4096 -r 2; bn Q4_K $MQ -p 512 -n 32 -r 2
  echo "== op profile, Q4_G64"; for a in "-p 2048 -n 0" "-p 0 -n 64"; do GGML_OP_PROF=2 timeout -s KILL 600 $B/bin/llama-bench -m $MG -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -b 1024 -ub 1024 $a -r 1 2>&1 | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c&&j<=32;j++) if(L[j]!="") print "   " substr(L[j],1,150)}'; done
  rm -rf $D ;;
dsZz23)
  # The single-node server with the SSD tier's new files (the last checkpoints go along, the device write in the background), as p035 on the
  # pipeline: chats of 64k and 8k tokens, the server ends, the files leave the page cache, a new launch goes on; without a cache ~20 min
  [ -x $B/bin/llama-server ] || { echo "llama-server not built"; exit 0; }
  D=$HOME/dszz23-$$; mkdir -p $D; CC=a64fx/tools/pipe-chat-cache.py; SD=$LLAMA_STAGE_DIR/pcache-dszz23; rm -rf $SD; mkdir -p $SD; U=http://127.0.0.1:18090
  cat docs/*.md docs/*/*.md README.md src/*.cpp ggml/src/ggml-cpu/*.cpp common/*.cpp 2>/dev/null | head -c 1600000 > $D/text
  up() { local lab=$1; shift; (exec env GGML_SDOT_NUMA_MOVE=1 "$@" $B/bin/llama-server -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lzm auto -lm mlock -c 98304 -b 1024 -ub 1024 -np 2 \
      --ctx-checkpoints 4 --cache-ram 1024 --jinja --host 127.0.0.1 --port 18090 > $D/$lab.log 2>&1) & P=$!
    for i in $(seq 600); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $U/health)" = 200 ] && return 0; kill -0 $P 2>/dev/null || break; sleep 1; done; echo "   $lab: NOT READY"; tail -n 12 $D/$lab.log | cut -c1-200; return 1; }
  down() { local T=$SECONDS; kill -INT $P; for i in $(seq 120); do kill -0 $P 2>/dev/null || break; sleep 1; done; kill -9 $P 2>/dev/null; wait $P 2>/dev/null; echo "   $1: ended after $((SECONDS - T)) s"
      grep -h -E "SSD|damaged|failed|abort" $D/$1.log | sed 's/^[0-9.]* [IWE] //' | cut -c1-190 | tail -n 8 | sed 's/^/      /'; }
  C="LLAMA_CACHE_DISK=$SD LLAMA_CACHE_DISK_MIB=65536"
  up first $C && timeout -s KILL 900 python3 $CC first $U $D/text $D/st.json 64000,8000 | sed 's/^/   /'; down first
  for f in $SD/*.bin; do dd if=$f of=/dev/null iflag=nocache count=0 2>/dev/null; done; du -sm $SD | sed 's/^/      MiB on SSD: /'
  up again $C && timeout -s KILL 900 python3 $CC go $U $D/st.json $D/a.json | sed 's/^/   again: /'; down again
  up nocache X=1 && timeout -s KILL 900 python3 $CC go $U $D/st.json $D/n.json | sed 's/^/   no cache: /'; down nocache
  python3 $CC compare $D/n.json $D/a.json | sed 's/^/   /'
  rm -rf $SD $D ;;
dsZz22)
  # Several sequences per decode batch (p033): the delta-net engine for NS sequences (LLAMA_MIXER_MS, default 16; 1 = one sequence only, as
  # before) and the indexer's visible key range split evenly (GGML_LI_VIS). (1) test-mixer / test-li at the model's shapes with timings;
  # (2) one node, 1 / 2 / 4 / 8 users decoding together (llama-batched-bench, 512-token prompts), old and new                    ~25 min
  GGML_SDOT_Q4=1 MIXER_BENCH=300 timeout -s KILL 600 $B/test-mixer 2>&1 | grep -E "NS=|MIXER_BENCH|ALL|FAIL" | cut -c1-150 | sed 's/^/   /'
  LI_BENCH_REPS=200 timeout -s KILL 600 $B/test-li 2>&1 | grep -E "FAIL|ALL|LI_BENCH in-place" | cut -c1-150 | sed 's/^/   /'
  for r in 1 2; do for e in "LLAMA_MIXER_MS=1 GGML_LI_VIS=0" "LLAMA_MIXER_MS=16 GGML_LI_VIS=1"; do echo "== batched decode, one node, $e"
    env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $B/bin/llama-batched-bench -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lzm auto -lm mlock -c 8192 -b 1024 -ub 1024 -npp 512 -ntg 128 -npl 1,2,4,8 2>&1 | grep -E "^\| *[0-9]" | awk -F'|' '{printf "   %2d users: decode %7.2f tok/s in all, %6.2f each; prompt %s tok/s\n", $4, $9, $9/$4, $7}'; done; done ;;
dsZz21)
  # GGML_MOE_XPF1: the x records into L1 before phase B: items of B by order, then tg64 d0 x4 off / on                              ~15 min
  for e in GGML_MOE_XPF1=0 GGML_MOE_XPF1=1; do echo "== items $e"
    env $e GGML_ITEM_PROF=1 GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 1 2>&1 | grep -E "^ITEM B: tile|^ +(A|B)[: ]|per call \(thread 0" | cut -c1-200 | sed 's/^/   /'; done
  tg() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 900 $BENCH -p 0 -n 64 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d0"; for r in 1 2 3 4; do for e in GGML_MOE_XPF1=0 GGML_MOE_XPF1=1; do printf "   %-18s " $e; tg $e; done; done ;;
dsZz20)
  # (1) FA decode work area: 1.3 GiB at 256k -> ~1 MB (dec_area): test-fa dense / sparse, then the work buffer log and the first decode
  # steps at depth 131072 (q143: 657.8 MiB). (2) items again (dsZz18's first row was lost: the index macro counted twice), also with
  # subnormals kept (GGML_FZ=0): the engine's kernel runs at ~55 cycles per line, alone at 31                                    ~20 min
  for e in FA_SPARSE=0 FA_SPARSE=64; do echo "== test-fa $e: $(env $e timeout -s KILL 400 $B/test-fa 1 2>&1 | grep -c ' OK') OK, $(env $e timeout -s KILL 400 $B/test-fa 1 2>&1 | tail -1)"; done
  echo "== depth 131072"; GGML_ALLOC_LOG=1 LLAMA_DECODE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 0 -n 128 -d 131072 -r 1 -o jsonl 2>/tmp/dszz20.$$ | python3 -c "import sys,json; [print('   %.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"
  grep -E "work buffer|DECODE_PROF one" /tmp/dszz20.$$ | tail -n 5 | sed 's/.*one-token decodes/decodes/; s/^/   /' | cut -c1-230; rm -f /tmp/dszz20.$$
  for e in GGML_X=0 GGML_FZ=0 GGML_ORACLE=27; do echo "== items ${e/GGML_X=0/defaults}"
    env $e GGML_ITEM_PROF=1 GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 1 2>&1 | grep -E "^ITEM B|^ +B[: ]|per call \(thread 0" | cut -c1-220 | sed 's/^/   /'; done ;;
dsZz19)
  # k-pool input lists kept across batches (LLAMA_KPOOL_CACHE=0: rebuilt per token, as before). Host profile and tg at depth 0 / 32768 /
  # 131072, each with the two settings                                                                                          ~25 min
  for d in 0 32768 131072; do for e in 0 1; do echo "== depth $d LLAMA_KPOOL_CACHE=$e"
    env LLAMA_KPOOL_CACHE=$e LLAMA_DECODE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 0 -n 128 -d $d -r 1 -o jsonl 2>/tmp/dszz19.$$ | python3 -c "import sys,json; [print('   %.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"
    grep "DECODE_PROF one" /tmp/dszz19.$$ | sed 's/.*one-token decodes/   decodes/' | cut -c1-230; done; done; rm -f /tmp/dszz19.$$ ;;
dsZz18)
  # dsZz17: the expert kernel is not the problem: 21 / 23 / 31 cycles per line from L1 / L2 / HBM at 48 threads, no prefetch policy better by
  # more than 6%; phase B takes ~60 (HBM) / ~51 (oracle, L2). Time per item inside the phases, by order: the first item (cold start), the
  # shared counters, short tiles? defaults / oracle 27 (weights in L2) / static split; then bench-tok1 with a pool past the TLB reach (HBM
  # 256 MB per CMG thread share is not possible for all: 4 threads x 1.5 GB)                                                  ~12 min
  for e in GGML_X=0 GGML_ORACLE=27 GGML_MOE_BSTEAL=0; do echo "== items ${e/GGML_X=0/defaults}"
    env $e GGML_ITEM_PROF=1 GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 1 2>&1 | grep -E "^ITEM|^ +(B|C|hc)[: ]|per call \(thread 0" | cut -c1-220 | sed 's/^/   /'; done
  echo "== tile pairs from a large pool"; BT1_HBM_ONLY=1 timeout -s KILL 600 $B/bench-tok1 48 400 2>&1 | grep -E "==|engine now|no software|next pair" | cut -c1-240 | sed 's/^/   /' ;;
dsZz17)
  # dsZz15 (folded oracle): with all engine weights in L2, FFN half 101 -> 90 us, mixer 79 -> 72 us, tg 98.2 -> 104.2 tok/s: a perfect
  # prefetch into L2 gains only ~6%. Phase B (gate/up of 8 experts, ~175 KB weights + 22 KB scales per thread = 770 lines) still takes
  # 20 of 23 us from L2 = ~50 cycles per line, against ~13 of instructions. Where do they go: L2 -> L1 latency, the start of each
  # 16 KB tile, or the instructions? bench-tok1: L1 / L2 / HBM x 14 prefetch policies, 1 and 48 threads, PMU of thread 0          ~6 min
  timeout -s KILL 900 $B/bench-tok1 48 48 2>&1 | sed 's/^/   /' ;;
dsZz16)
  # Fresh decode budget: the last one (dsXK, q051) predates the ROPE memo (q083), the PLE read work (q091..q134) and the indexer changes.
  # (1) op profile thread 0, GGML_BATCH=0, by op and node name; (2) timeline of one decode graph at depth 0 and 8192: useful / imbalance /
  # sync by op; (3) engine phases                                                                                            ~20 min
  for nm in 0 1; do echo "== op profile tg64 d0 GGML_BATCH=0 names=$nm"
    GGML_BATCH=0 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_NAMES=$nm GGML_OP_PROF_SKIP=2 timeout -s KILL 600 $BENCH -p 0 -n 64 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{print b[n]}' | head -n 42 | cut -c1-170; done
  D=/tmp/dszz16-$$; mkdir -p $D
  for d in 0 8192; do GGML_TL=40 GGML_TL_FILE=$D/tl.csv GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 0 -n 48 -d $d -r 1 > /dev/null 2>&1
    echo "== timeline of one decode graph, depth $d"; python3 a64fx/tools/tl-analyze.py tl $D/tl.csv 2>&1 | head -n 52 | sed 's/^/   /'; done; rm -rf $D
  echo "== engine phases tg128 d256"; GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 1 2>&1 | grep -E "^ +(hc|[ABCM][0-9/]*|quant|routing)[: ]|per call \(thread 0|sum of" | cut -c1-110 | sed 's/^/   /' ;;
dsZz15)
  # dsZz14 was no upper bound: sharing layer 0's weights leaves ~40 MB per layer, more than L2 (tg 97.2 -> 99.8 for all classes).
  # GGML_ORACLE=16 also folds the row tiles to 1/4: ~10-13 MB in all. 0 / 32 (lookup cost only) / 17 hc / 18 projections + shared
  # expert + router / 24 experts / 27 all; phase tables for 0 and 27; tg64 d0 x3                                               ~25 min
  for e in GGML_X=0 GGML_ORACLE=27; do echo "== engine phases tg128 d256 ${e/GGML_X=0/defaults}"
    env $e GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 1 2>&1 | grep -E "^ +(hc|[ABCM][0-9/]*|quant|routing)[: ]|per call \(thread 0|sum of" | cut -c1-110 | sed 's/^/   /'; done
  tg() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 900 $BENCH -p 0 -n 64 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d0"; for r in 1 2 3; do for o in 0 32 17 18 24 27; do printf "   GGML_ORACLE=%-3s " $o; tg GGML_ORACLE=$o; done; done ;;
dsZz14)
  # Is a prefetch stream that runs ahead of the compute through the whole token worth building? Upper bound: GGML_ORACLE lets every layer
  # read the first layer's weights, which then stay in L2 (garbage output, same instructions): 1 hc mix, 2 projections + shared expert +
  # router, 8 experts (8 of them), 11 all. (1) which tensors; (2) phase tables defaults / 1 / 11; (3) tg64 d0 x3 each           ~25 min
  echo "== aliases"; env GGML_ORACLE=11 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 16 -r 1 2>&1 | grep GGML_ORACLE | sort | uniq -c | sed 's/^/   /'
  for e in GGML_X=0 GGML_ORACLE=1 GGML_ORACLE=11; do echo "== engine phases tg128 d256 ${e/GGML_X=0/defaults}"
    env $e GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 1 2>&1 | grep -E "^ +(hc|[ABCM][0-9/]*|quant|routing)[: ]|per call \(thread 0|sum of" | cut -c1-110 | sed 's/^/   /'; done
  tg() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 900 $BENCH -p 0 -n 64 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d0"; for r in 1 2 3; do for o in 0 1 2 8 11; do printf "   GGML_ORACLE=%-3s " $o; tg GGML_ORACLE=$o; done; done ;;
dsZz13)
  # serve.sh as the demo uses it (demo.sh / demo.ps1): ready time, chat requests with the key, then llama-server killed: does it come
  # back on the same port with the same key? q150: never ready, log lost; now the log is shown (without the key)        ~10 min
  D=$HOME/dszz13-$$; mkdir -p $D; T=$SECONDS; KEY=nokey
  echo "   proxy variables: $(env | grep -i -c proxy); earlier server logs:"; ls -l --time-style=long-iso $HOME/srv-qwen4-*.log 2>/dev/null | tail -n 4 | awk '{print "     ", $5, $6, $7, $8}'
  SRV_INFO=$D/info SRV_LOG=$D/log SERVE_MIN=25 PORT=28081 bash a64fx/jobs/serve.sh & sp=$!
  while kill -0 $sp 2>/dev/null && ! grep -q READY $D/info 2>/dev/null && [ $((SECONDS - T)) -lt 1500 ]; do sleep 2; done
  echo "   after $((SECONDS - T)) s: ready $(grep -c READY $D/info)"
  AP=$(sed -n 's/^llama-server READY on [^ ]* (\([^)]*\)).*/\1/p' $D/info); KEY=$(sed -n 's/^API key: //p' $D/info); KEY=${KEY:-nokey}
  if [ -n "$AP" ]; then
    C="curl --noproxy * -s"; set -f
    req() { $C -m 120 http://$AP/v1/chat/completions -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' -d '{"model":"qwen4-35b-a3b","max_tokens":200,"messages":[{"role":"user","content":"Explain what an A64FX processor is."}]}' > $D/a
      python3 -c 'import sys,json; j=json.load(open(sys.argv[1])); t=j["timings"]; print("   answer: %d tokens, %.1f tok/s" % (t["predicted_n"], t["predicted_per_second"]))' $D/a 2>/dev/null || head -c 300 $D/a; }
    req; req; echo "   without the key: HTTP $($C -m 10 -o /dev/null -w '%{http_code}' http://$AP/v1/chat/completions -d '{}')"
    T=$SECONDS; pkill -9 -u $USER -f srvbin/llama-server; sleep 3
    for i in $(seq 1 600); do [ "$($C -m 3 -o /dev/null -w '%{http_code}' http://$AP/health)" = 200 ] && break; sleep 1; done
    echo "   killed: back after $((SECONDS - T)) s"; req; grep "restart" $D/info | sed 's/^/   /'; set +f
  fi
  echo "   == log of serve.sh"; sed "s/$KEY/<key>/g" $D/log | grep -v -i "api.key" | cut -c1-200 > $D/l; { head -n 40 $D/l; echo "   ..."; tail -n 60 $D/l; } | sed 's/^/   | /'
  kill $sp 2>/dev/null; pkill -u $USER -f srvbin/llama-server; sleep 5; rm -rf $D ;;
dsZJ)
  # Long-context prefill, second pass (GGML_FA_PSPARSE now default on above 16k; dsZF: depth 16k 569.7 vs 4.20 tok/s stock).
  # (1) KLD vs dense at 16k context with PSPARSE forced from 4k (MIN 4096), stdout and stderr kept; (2) pp1024 at depth 8k,
  # dense vs PSPARSE (MIN 0): where to set the threshold; (3) pp1024 at depth 32k / 64k (PSPARSE); (4) pp32768 -ub 1024 one
  # prompt; (5) op timeline of pp1024 @ d32768 (graph 34)                                                          ~40 min
  D=/tmp/dszj-$$; mkdir -p $D; cat docs/*.md docs/*/*.md src/*.cpp ggml/src/ggml-cpu/*.c 2>/dev/null | head -c 400000 > $D/long.txt
  P="$B/bin/llama-perplexity -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lzm auto -lm none -f $D/long.txt -c 16384 -b 1024 -ub 1024 --chunks 1"
  env GGML_SDOT_NUMA_MOVE=1 GGML_FA_PSPARSE=0 timeout -s KILL 1200 $P --kl-divergence-base $D/base.kld > $D/o0 2> $D/e0; grep -h -E "Final estimate" $D/o0 $D/e0 | tail -n 1 | sed 's/^/   dense   /'
  env GGML_SDOT_NUMA_MOVE=1 GGML_FA_PSPARSE=1 GGML_FA_PSPARSE_MIN=4096 timeout -s KILL 1200 $P --kl-divergence-base $D/base.kld --kl-divergence > $D/o1 2> $D/e1
  grep -h -E "KLD|Same top|PPL\(Q\)|RMS Δp" $D/o1 $D/e1 | head -12 | sed 's/^/   psparse /' | grep . || tail -n 4 $D/o1 $D/e1 | sed 's/^/   psparse err /'
  b1() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1500 $BENCH "$@" -o jsonl 2>$D/be | python3 -c "import sys,json; [print('%8.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "  failed"; tail -n 3 $D/be | sed 's/^/      /'; }; }
  for x in 0 1; do printf "   pp1024 @ d8192  PSPARSE=%s MIN 0  " $x; b1 "GGML_FA_PSPARSE=$x GGML_FA_PSPARSE_MIN=0 GGML_FA_PSPARSE_LOG=1" -p 1024 -n 0 -d 8192 -ub 1024 -r 1; grep "FA_PSPARSE" $D/be | tail -n 1 | sed 's/^/      /'; done
  for d in 32768 65536; do printf "   pp1024 @ d%-6s PSPARSE      " $d; b1 "GGML_FA_PSPARSE_LOG=1" -p 1024 -n 0 -d $d -ub 1024 -r 1; grep "FA_PSPARSE" $D/be | tail -n 1 | sed 's/^/      /'; done
  printf "   pp32768 -ub 1024 PSPARSE      "; b1 "X=1" -p 32768 -n 0 -ub 1024 -r 1
  echo "== op timeline, pp1024 @ d32768 (graph 34; thread 0)"
  rm -f $D/tl.csv; GGML_TL=34 GGML_TL_FILE=$D/tl.csv GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 1200 $BENCH -p 1024 -n 0 -d 32768 -ub 1024 -r 1 > /dev/null 2>&1
  [ -s $D/tl.csv ] && python3 - $D/tl.csv <<'PYEOF'
import sys, collections
rows = [l.rstrip('\n').split(',') for l in open(sys.argv[1]) if not l.startswith('#') and not l.startswith('ith')]
t0 = [r for r in rows if r[0] == '0']
span = max(float(r[11]) for r in rows) - min(float(r[9]) for r in rows)
agg = collections.OrderedDict()
for r in t0:
    a = agg.setdefault(r[2], [0, 0.0, 0.0]); a[0] += 1; a[1] += float(r[10]) - float(r[9]); a[2] += float(r[11]) - float(r[10])
print('   graph span %.1f ms, nodes (thread 0) %d' % (span / 1000, len(t0)))
for k, a in sorted(agg.items(), key=lambda kv: -(kv[1][1] + kv[1][2]))[:12]:
    print('   %-20s n=%4d comp %8.1f  wait %7.1f ms  (%4.1f%%)' % (k, a[0], a[1] / 1000, a[2] / 1000, 100 * (a[1] + a[2]) / span))
# the wait after SET_ROWS: which thread is late there (thread with the largest compute in those nodes)
sr = [r for r in rows if r[2] == 'SET_ROWS']
late = collections.Counter()
for r in sr: late[r[0]] += float(r[10]) - float(r[9])
print('   SET_ROWS compute by thread (top 4, ms):', ', '.join('t%s %.1f' % (k, v / 1000) for k, v in late.most_common(4)))
PYEOF
  rm -rf $D ;;
dsZK)
  # Multi-sequence decode (dsZI: llama-server --parallel 2 / 4 gave 11.5 / 12.1 generated tok/s aggregate vs 39.0 with one slot):
  # llama-batched-bench -npp 512 -ntg 64 -npl 1,2,4 (all sequences in one batch), then an op timeline of one 4-sequence decode
  # graph to find the op that falls back or scales badly                                                          ~15 min
  env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $B/bin/llama-batched-bench -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lzm auto -c 8192 -b 2048 -ub 1024 -npp 512 -ntg 64 -npl 1,2,4 2>&1 | grep -E "^\|" | sed 's/^/   /'
  D=/tmp/dszk-$$; mkdir -p $D
  GGML_TL=8 GGML_TL_FILE=$D/tl.csv GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $B/bin/llama-batched-bench -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lzm auto -c 8192 -b 2048 -ub 1024 -npp 512 -ntg 16 -npl 4 > /dev/null 2>&1
  [ -s $D/tl.csv ] && python3 - $D/tl.csv <<'PYEOF'
import sys, collections
rows = [l.rstrip('\n').split(',') for l in open(sys.argv[1]) if not l.startswith('#') and not l.startswith('ith')]
t0 = [r for r in rows if r[0] == '0']
span = max(float(r[11]) for r in rows) - min(float(r[9]) for r in rows)
agg = collections.OrderedDict()
for r in t0:
    a = agg.setdefault(r[2], [0, 0.0, 0.0, r[4:7]]); a[0] += 1; a[1] += float(r[10]) - float(r[9]); a[2] += float(r[11]) - float(r[10])
print('   graph 8 span %.2f ms, nodes (thread 0) %d, first node shape %s' % (span / 1000, len(t0), ','.join(t0[0][4:7]) if t0 else '-'))
for k, a in sorted(agg.items(), key=lambda kv: -(kv[1][1] + kv[1][2]))[:12]:
    print('   %-20s n=%4d comp %8.2f  wait %7.2f ms  (%4.1f%%)  shape %s' % (k, a[0], a[1] / 1000, a[2] / 1000, 100 * (a[1] + a[2]) / span, ','.join(a[3])))
PYEOF
  rm -rf $D ;;
dsZI)
  # Service readiness on one node: llama-server with continuous batching, --parallel 1 / 2 / 4 slots (8k context per slot),
  # 4 concurrent clients (different 1-2k-token prompts, 256 generated tokens each, temperature 0): aggregate generated tok/s,
  # per-request prompt / decode tok/s from the server timings, wall time for all 4                                ~20 min
  [ -x $B/bin/llama-server ] || { echo "llama-server not built"; exit 0; }
  D=/tmp/dszi-$$; mkdir -p $D
  for i in 0 1 2 3; do ls docs/*.md docs/*/*.md 2>/dev/null | sed -n "$((i*3+1)),$((i*3+3))p" | xargs cat 2>/dev/null | head -c $((4000 + i * 2000)) > $D/p$i.txt; done
  for np in 1 2 4; do port=$((18600 + np)); log=$D/srv-$np.log
    (unset LLAMA_ARG_LOAD_MODE; exec env GGML_SDOT_NUMA_MOVE=1 $B/bin/llama-server -m $M $PIN -c $((8192 * np)) -b 2048 -ub 1024 --parallel $np --cont-batching --host 127.0.0.1 --port $port) > $log 2>&1 &
    spid=$!
    for t in $(seq 1 300); do curl -s 127.0.0.1:$port/health 2>/dev/null | grep -q ok && break; sleep 1; done
    python3 - $port $D <<'PYEOF'
import sys, json, time, threading, urllib.request
port, d = sys.argv[1], sys.argv[2]
res = [None] * 4
def go(i):
    txt = open(f"{d}/p{i}.txt", errors="ignore").read()
    body = json.dumps({"prompt": "Summarize the following text in detail.\n\n" + txt + "\n\nSummary:", "n_predict": 256, "temperature": 0, "cache_prompt": False}).encode()
    t0 = time.time()
    r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/completion", body, {"Content-Type": "application/json"}), timeout=1800)
    j = json.loads(r.read()); res[i] = (time.time() - t0, j.get("timings", {}))
t0 = time.time(); th = [threading.Thread(target=go, args=(i,)) for i in range(4)]
[t.start() for t in th]; [t.join() for t in th]; wall = time.time() - t0
gen = sum(r[1].get("predicted_n", 0) for r in res if r); pro = sum(r[1].get("prompt_n", 0) for r in res if r)
print("   wall %.1f s, prompt tokens %d, generated %d: aggregate %.1f generated tok/s, %.1f total tok/s" % (wall, pro, gen, gen / wall, (gen + pro) / wall))
for i, r in enumerate(res):
    if r: print("     req %d: %.1f s, prompt %d @ %.1f tok/s, decode %d @ %.1f tok/s" % (i, r[0], r[1].get("prompt_n", 0), r[1].get("prompt_per_second", 0), r[1].get("predicted_n", 0), r[1].get("predicted_per_second", 0)))
PYEOF
    kill $spid 2>/dev/null; wait $spid 2>/dev/null; sleep 3
    echo "   (--parallel $np above)"; grep -i -E "error|failed" $log | head -3 | sed 's/^/   srv /'
  done; rm -rf $D ;;
dsZF)
  # Long-context prefill: GGML_FA_PSPARSE=1 (sparse prefill FA over the union of the top-k-selected keys of each 4-query block;
  # f16 rows gathered per tile, no whole-KV f32 copy, so it also lifts the 16k context limit of the dense kernel, above which
  # the stock kernel ran). (1) test-fa prefill with psparse at MIN 0, FA_SPARSE 0 / 1 / 2; (2) KLD of psparse vs dense on a
  # 16k-token chunk (llama-perplexity, base logits from dense); (3) pp1024 at depth 4k / 16k / 32k, dense vs psparse, with the
  # union-size log; (4) pp16384 and pp32768 (-ub 1024) dense vs psparse; (5) op timeline of the pp1024 @ d32768 graph (psparse)
  #                                                                                                              ~45 min
  for sp in 0 1 2; do printf "   test-fa prefill psparse FA_SPARSE=%s  " $sp; FA_SPARSE=$sp GGML_FA_PSPARSE=1 GGML_FA_PSPARSE_MIN=0 FA_ONLY_PREFILL=1 timeout -s KILL 300 $B/test-fa 2>&1 | tail -n 1; done
  D=/tmp/dszf-$$; mkdir -p $D; cat docs/*.md docs/*/*.md src/*.cpp ggml/src/ggml-cpu/*.c 2>/dev/null | head -c 400000 > $D/long.txt
  P="$B/bin/llama-perplexity -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lzm auto -lm none -f $D/long.txt -c 16384 -b 1024 -ub 1024 --chunks 1"
  env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 1200 $P --kl-divergence-base $D/base.kld > /dev/null 2> $D/e0; grep -E "Final estimate|PPL" $D/e0 | tail -n 1 | sed 's/^/   dense      /'
  env GGML_SDOT_NUMA_MOVE=1 GGML_FA_PSPARSE=1 timeout -s KILL 1200 $P --kl-divergence-base $D/base.kld --kl-divergence > /dev/null 2> $D/e1
  grep -E "KLD|Same top|PPL\(Q\)|RMS Δp" $D/e1 | head -10 | sed 's/^/   psparse    /' | grep . || tail -n 6 $D/e1 | sed 's/^/   psparse err /'
  b1() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 2400 $BENCH "$@" -o jsonl 2>$D/be | python3 -c "import sys,json; [print('%8.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "  failed"; tail -n 3 $D/be | sed 's/^/      /'; }; }
  for d in 4096 16384 32768; do for x in 0 1; do printf "   pp1024 @ d%-6s PSPARSE=%s  " $d $x; b1 "GGML_FA_PSPARSE=$x GGML_FA_PSPARSE_LOG=1" -p 1024 -n 0 -d $d -ub 1024 -r 1
    grep "FA_PSPARSE" $D/be | tail -n 1 | sed 's/^/      /'; done; done
  for n in 16384 32768; do for x in 0 1; do printf "   pp%-6s -ub 1024 PSPARSE=%s  " $n $x; b1 "GGML_FA_PSPARSE=$x" -p $n -n 0 -ub 1024 -r 1; done; done
  echo "== op timeline, pp1024 @ d32768, PSPARSE=1 (graph 34 = warmup + 32 depth ubatches + 1; thread 0)"
  rm -f $D/tl.csv; GGML_TL=34 GGML_TL_FILE=$D/tl.csv GGML_FA_PSPARSE=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 1200 $BENCH -p 1024 -n 0 -d 32768 -ub 1024 -r 1 > /dev/null 2>&1
  [ -s $D/tl.csv ] && python3 - $D/tl.csv <<'PYEOF'
import sys, collections
rows = [l.rstrip('\n').split(',') for l in open(sys.argv[1]) if not l.startswith('#') and not l.startswith('ith')]
t0 = [r for r in rows if r[0] == '0']
span = max(float(r[11]) for r in rows) - min(float(r[9]) for r in rows)
agg = collections.OrderedDict()
for r in t0:
    a = agg.setdefault(r[2], [0, 0.0, 0.0]); a[0] += 1; a[1] += float(r[10]) - float(r[9]); a[2] += float(r[11]) - float(r[10])
print('   graph span %.1f ms, nodes (thread 0) %d' % (span / 1000, len(t0)))
for k, a in sorted(agg.items(), key=lambda kv: -(kv[1][1] + kv[1][2]))[:16]:
    print('   %-20s n=%4d comp %8.1f  wait %7.1f ms  (%4.1f%%)' % (k, a[0], a[1] / 1000, a[2] / 1000, 100 * (a[1] + a[2]) / span))
PYEOF
  rm -rf $D ;;
dsZE)
  # Model metadata (PLE head vocab sizes / offsets / heads per n-gram, attention dims, trained context): decides whether a
  # token's PLE rows can share read units (re-layout) and pins the KV-per-token figure for the max-context estimate  ~1 min
  $B/gguf-keys "$M" ple | cut -c1-600 | sed 's/^/   /'
  $B/gguf-keys "$M" indexer | cut -c1-300 | sed 's/^/   /' ;;
dsZD)
  # Pipeline parallelism across 2 nodes (llama.cpp RPC backend, layer split): one ggml-rpc-server per node (node 1 too, on
  # localhost), the client on node 1 with --rpc n1,n2 -ngl 999 -sm layer (all layers on the two servers; inputs, PLE gather and
  # sampling stay in the client). Builds build-rpc (GGML_RPC=ON, same cache options as build-sdot) on node 1 first (~12 min).
  # (1) 1 node: pp4096 / pp16384 / pp65536 (-ub 1024), tg64 at d0 and d8192; (2) the same on 2 stages; (3) allocation-only
  # max context on 2 stages at -c 256k / 512k / 1M; transport (TCP or RDMA) from the server logs              ~45 min total
  N2=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n 2p); N1=$(hostname -s); [ -z "$N2" ] && { echo "dsZD needs 2 nodes"; exit 0; }
  RB=$PWD/build-rpc; t0=$(date +%s)
  OPTS=$(grep -E "^(GGML_[A-Z0-9_]+|LLAMA_[A-Z0-9_]+|CMAKE_BUILD_TYPE|CMAKE_C_FLAGS|CMAKE_CXX_FLAGS|CMAKE_C_COMPILER|CMAKE_CXX_COMPILER):[A-Z]+=" $B/CMakeCache.txt | grep -v "GGML_RPC" | sed 's/^\([^:]*\):[A-Z]*=\(.*\)$/-D\1="\2"/')
  ( eval cmake -S . -B $RB $OPTS -DGGML_RPC=ON > $HOME/build-rpc-$SLURM_JOB_ID.log 2>&1 && cmake --build $RB -j 48 --target llama-bench llama-completion ggml-rpc-server >> $HOME/build-rpc-$SLURM_JOB_ID.log 2>&1 ) \
    || { echo "== build-rpc FAILED"; grep -E "error|Error" $HOME/build-rpc-$SLURM_JOB_ID.log | head -8 | sed 's/^/   /'; exit 0; }
  echo "== build-rpc done in $(( $(date +%s) - t0 )) s; $(grep -i -E "RDMA|rpc" $HOME/build-rpc-$SLURM_JOB_ID.log | grep -i -E "found|enabled|transport|rdma" | head -3 | tr '\n' ' ')"
  b1() { env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 2400 $BENCH "$@" -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('   %-8s %8.2f tok/s' % (('pp%d' % d['n_prompt']) if d['n_prompt'] else ('tg%d@d%d' % (d['n_gen'], d.get('n_depth', 0))), d['avg_ts'])) for d in map(json.loads, [l for l in sys.stdin if l.startswith('{')])]" | grep . || echo "   failed"; }
  echo "== 1 node"; b1 -p 4096,16384,65536 -n 0 -ub 1024 -r 1; b1 -p 0 -n 64 -d 0 -r 2; b1 -p 0 -n 64 -d 8192 -r 1
  SL1=$HOME/rpc1-$SLURM_JOB_ID.log; SL2=$HOME/rpc2-$SLURM_JOB_ID.log
  env GGML_SDOT_NUMA_MOVE=1 $RB/bin/ggml-rpc-server -H 0.0.0.0 -p 50052 -t 48 -c > $SL1 2>&1 &
  srun -N1 -n1 -w $N2 --overlap --cpus-per-task=48 env GGML_SDOT_NUMA_MOVE=1 $RB/bin/ggml-rpc-server -H 0.0.0.0 -p 50052 -t 48 -c > $SL2 2>&1 &
  sleep 15; echo "== servers"; head -n 6 $SL1 | sed 's/^/   n1 /'; head -n 6 $SL2 | sed 's/^/   n2 /'
  RPC="--rpc $N1:50052,$N2:50052 -ngl 999 -sm layer -ts 1,1"
  b2() { env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 2400 $RB/bin/llama-bench -m $M -t 48 --poll 100 -fa 1 -lzm auto $RPC "$@" -o jsonl 2>$HOME/rpcb-$SLURM_JOB_ID.err | python3 -c "import sys,json; [print('   %-8s %8.2f tok/s' % (('pp%d' % d['n_prompt']) if d['n_prompt'] else ('tg%d@d%d' % (d['n_gen'], d.get('n_depth', 0))), d['avg_ts'])) for d in map(json.loads, [l for l in sys.stdin if l.startswith('{')])]" | grep . || { echo "   failed"; tail -n 5 $HOME/rpcb-$SLURM_JOB_ID.err | sed 's/^/   err /'; }; }
  echo "== 2 stages (first run includes the weight upload)"; b2 -p 512 -n 0 -r 1
  b2 -p 4096,16384,65536 -n 0 -ub 1024 -r 1; b2 -p 0 -n 64 -d 0 -r 2; b2 -p 0 -n 64 -d 8192 -r 1
  echo "== 2 stages, allocation only"
  for c in 262144 524288 1048576; do
    /usr/bin/time -v env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $RB/bin/llama-completion -m $M -t 48 -fa on -lzm auto $RPC -c $c -ub 1024 -p "Hello" -n 1 --temp 0 -no-cnv > /dev/null 2> $HOME/rpcc-$SLURM_JOB_ID.err; rc=$?
    printf "   -c %-8s rc %s  client peak RSS %s MB\n" $c $rc $(( $(grep "Maximum resident" $HOME/rpcc-$SLURM_JOB_ID.err | awk '{print $NF}') / 1024 ))
    grep -E "buffer size|n_ctx_train|failed|error" $HOME/rpcc-$SLURM_JOB_ID.err | sed 's/^[0-9.]* I //' | cut -c1-150 | sort -u | head -8 | sed 's/^/      /'; done
  echo "== server logs (transport, errors)"; grep -i -E "rdma|tcp|transport|error|fail" $SL1 | head -5 | sed 's/^/   n1 /'; grep -i -E "rdma|tcp|transport|error|fail" $SL2 | head -5 | sed 's/^/   n2 /'
  kill %1 2>/dev/null; kill %2 2>/dev/null; true ;;
dsZC)
  # Maximum context on one FX700 node (32 GB HBM, PLE table off-RAM on NVMe): (1) allocation only (-n 1, short prompt) at
  # -c 32k / 64k / 128k / 192k / 256k / 384k / 512k: KV, recurrent-state and compute buffer sizes, peak RSS, pass / OOM;
  # (2) one real fill at the largest size that allocated up to 256k: prompt of ~c-512 tokens, 16 generated tokens,
  # prompt eval and eval tok/s, peak RSS                                                            ~25 min (fill ~10-20 min)
  grep -E "MemTotal|MemAvailable" /proc/meminfo | sed 's/^/   /'; ls -l $M | awk '{print "   model file", $5}'
  D=/tmp/dszc-$$; mkdir -p $D; best=0
  for c in 32768 65536 131072 196608 262144 393216 524288; do
    /usr/bin/time -v env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $B/bin/llama-completion -m $M $PIN -lm none -c $c -ub 1024 -p "Hello" -n 1 --temp 0 -no-cnv > /dev/null 2> $D/e; rc=$?
    printf "== -c %-7s rc %s  peak RSS %s MB\n" $c $rc $(( $(grep "Maximum resident" $D/e | awk '{print $NF}') / 1024 ))
    grep -E "n_ctx_train|n_ctx *=|n_ctx_seq|buffer size|KV self|kv_cache|memory_recurrent|RS |cells|failed|error" $D/e | grep -v "^$" | sed 's/^[0-9.]* I //' | cut -c1-160 | sort -u | head -14 | sed 's/^/   /'
    [ $rc = 0 ] && [ $c -le 262144 ] && best=$c
  done
  if [ $best -gt 0 ]; then n=$(( best - 512 ))
    python3 - $n > $D/p.txt <<'PY'
import sys, glob
n = int(sys.argv[1]); txt = ""
for f in sorted(glob.glob("docs/**/*.md", recursive=True)) + sorted(glob.glob("src/*.cpp")) + sorted(glob.glob("ggml/src/ggml-cpu/*.c*")):
    txt += open(f, errors="ignore").read()
    if len(txt) > n * 4.5: break
print(txt[: int(n * 3.6)])   # ~3.6 chars per token for code + docs (assumption; the run prints the real count)
PY
    echo "== real fill at -c $best ($(wc -c < $D/p.txt) chars)"
    /usr/bin/time -v env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 3600 $B/bin/llama-completion -m $M $PIN -lm none -c $best -ub 1024 -f $D/p.txt -n 16 --temp 0 --top-k 1 -no-cnv > /dev/null 2> $D/e; rc=$?
    echo "   rc $rc  peak RSS $(( $(grep "Maximum resident" $D/e | awk '{print $NF}') / 1024 )) MB"
    grep -E "prompt eval time|  eval time|exceeds|too long|failed" $D/e | sed 's/[0-9.]* I common_perf_print: *//' | cut -c1-150 | sed 's/^/   /'
  fi
  rm -rf $D ;;
dsZA)
  # PLE server over RDMA (Fugaku design: one node per BoB holds the PLE table in memory, clients RDMA-read rows over TofuD).
  # Probe of what FX700 offers for an RDMA emulation: HCA, link layer, verbs headers and libs, perftest, MPI, 2-node srun ~5 min
  echo "== HCA"; ibv_devinfo 2>&1 | grep -E "hca_id|transport|fw_ver|vendor_part|state|active_mtu|link_layer|port:" | sed 's/^/   /'
  ibstat 2>/dev/null | grep -E "Rate|Link layer|State|Base lid" | sed 's/^/   /'
  ibv_devinfo -v 2>/dev/null | grep -E "max_qp_wr|max_cqe|max_mr_size|max_qp:|max_qp_rd_atom|odp" | head -12 | sed 's/^/   /'
  echo "== headers / libs"; ls -l /usr/include/infiniband/verbs.h /usr/lib64/libibverbs.so* /usr/lib64/libmlx5.so* 2>&1 | sed 's/^/   /'
  rpm -qa 2>/dev/null | grep -i -E "rdma-core|libibverbs|perftest|ucx|openmpi|mpich|fjmpi" | sed 's/^/   rpm /'
  echo "== tools"; for t in ib_read_lat ib_read_bw ib_send_lat mpicc mpirun mpiexec ucx_info fi_info; do printf "   %-12s %s\n" $t "$(command -v $t || echo -)"; done
  (module avail 2>&1 | head -40 | sed 's/^/   mod /') || true
  echo "== net"; ip -br addr 2>/dev/null | sed 's/^/   /'
  echo "== slurm"; sinfo -p fx700 -o "%P %a %D %T %N" 2>/dev/null | sed 's/^/   /'; srun --version 2>&1 | sed 's/^/   /'
  if command -v ib_read_lat >/dev/null; then echo "== loopback RDMA read latency (same HCA), 64 / 512 / 4096 B"
    for sz in 64 512 4096; do (timeout 60 ib_read_lat -s $sz -n 2000 >/dev/null 2>&1 &) ; sleep 1; timeout 60 ib_read_lat -s $sz -n 2000 localhost 2>&1 | grep -E "^ *[0-9]+ +[0-9]+" | sed "s/^/   /"; sleep 1; done
    echo "== loopback RDMA read bandwidth, 512 B, QD 128"; (timeout 60 ib_read_bw -s 512 -n 20000 -t 128 >/dev/null 2>&1 &); sleep 1; timeout 60 ib_read_bw -s 512 -n 20000 -t 128 localhost 2>&1 | grep -E "^ *[0-9]+ +[0-9]+" | sed 's/^/   /'
  fi ;;
dsYX)
  # (1) PLE layout metadata (head vocab sizes / offsets / heads per n-gram): can a token's 16 rows share read units?
  # (2) LLIO decode (emulated, GGML_IO_EMU): under a rate-limited remote SSD the 16 decode reads serialize (1800 IOPS: ~8.9 ms
  # per token). Re-test the early-issue variants rejected on local NVMe: LLAMA_PLE_INLINE (reads submitted at set_input),
  # + LLAMA_PLE_ASYNC (gather moved into the PLE layer, so reads overlap the layers before it), ASYNC alone.
  # Arms: GGML_IO_EMU 200,7300 and 200,1800 x {base, INLINE, INLINE+ASYNC, ASYNC}: tg64 d0 x2 + real-text 128-token eval  ~15 min
  python3 gguf-py/gguf/scripts/gguf_dump.py --no-tensors "$M" 2>/dev/null | grep -i -E "ple\.|n_gram|ngram" | cut -c1-400 | sed 's/^/   meta /'
  tg() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 1500 $BENCH -p 0 -n 64 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  D=/tmp/dsyx-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 14000 > $D/prompt.txt
  for e in 200,7300 200,1800; do for v in "X=0" "LLAMA_PLE_INLINE=1" "LLAMA_PLE_INLINE=1 LLAMA_PLE_ASYNC=1" "LLAMA_PLE_ASYNC=1"; do
    echo "======== GGML_IO_EMU=$e $v"
    for r in 1 2; do printf "   tg64 d0   "; tg GGML_IO_EMU=$e $v; done
    env GGML_SDOT_NUMA_MOVE=1 GGML_IO_EMU=$e $v timeout -s KILL 1200 $B/bin/llama-completion -m $M $PIN -lm none -c 8192 -ub 1024 -f $D/prompt.txt -n 128 --temp 0 --top-k 1 -no-cnv 2>&1 >/dev/null | grep -E "prompt eval time|  eval time" | tail -n 2 | sed "s/^/   text /" | sed 's/[0-9.]* I common_perf_print: *//' | cut -c1-150
  done; done; rm -rf $D ;;
dsYY)
  # LLIO prefill (emulated 200 us, 7300 IOPS = 4 nodes on a BoB's SIO): prefill is read-rate bound (~17-20 reads per token on
  # random tokens). Real text repeats n-grams, so the PLE row cache (GGML_ROWS_CACHE_MB) can cut reads: 0 / 256 / 1024 MB on the
  # 3.5k and 12k prompts, x2, with the hit/miss counters (last line)                                                 ~20 min
  D=/tmp/dsyy-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 14000 > $D/p1.txt; cat docs/*.md docs/*/*.md 2>/dev/null | head -c 48000 > $D/p2.txt
  for f in p1 p2; do c=8192; [ $f = p2 ] && c=16384
    echo "== $f, -c $c, 64 greedy tokens, GGML_IO_EMU=200,7300"
    for r in 1 2; do for x in 0 256 1024; do
      env GGML_SDOT_NUMA_MOVE=1 GGML_IO_EMU=200,7300 GGML_ROWS_CACHE_MB=$x GGML_ROWS_PREFETCH_DEBUG=1 timeout -s KILL 1500 $B/bin/llama-completion -m $M $PIN -lm none -c $c -ub 1024 -f $D/$f.txt -n 64 --temp 0 --top-k 1 -no-cnv > /dev/null 2> $D/err
      grep -E "prompt eval time|  eval time" $D/err | tail -n 2 | sed "s/^/   [MB=$x] /" | sed 's/[0-9.]* I common_perf_print: *//' | cut -c1-150
      grep "rows cache" $D/err | tail -n 1 | sed "s/^/   [MB=$x] /"; done; done; done
  rm -rf $D ;;
dsYU|dsYW)
  # SSD, Fugaku LLIO emulation (SSD-PLAN step 7). On Fugaku the PLE table sits in the LLIO node temporary area ($PJM_LOCALTMP):
  # the NVMe of the BoB's storage I/O (SIO) node, shared by 16 compute nodes, reached over TofuD, served by an SIO assistant
  # core; first-layer direct I/O moves 64 KiB units. GGML_IO_EMU="LAT_US,IOPS" makes every direct PLE read complete LAT_US after
  # a slot of a node-wide token bucket at IOPS (ggml.c). Assumptions: an SIO reads ~1.8-2.0 GB/s (R-CCS IOR, 16 MiB transfers),
  # so ~29k 64 KiB units/s if it is bandwidth bound; per node 29000 (this node alone on its SIO), 7300 (4 nodes), 1800 (all 16);
  # small-read latency is not published: 200 us (assumed) and 500 us (pessimistic).
  # dsYU: off / 200,29000 / 500,29000. dsYW: 200,7300 / 200,1800 / 500,1800.
  # Each arm: bench-dio calibration on the staged copy, tg64 d0 x2 (random tokens), pp4096 -ub 1024, real-text greedy eval
  # (3.5k prompt, 128 tokens) with the row-cache line                                                     ~30 min per part
  if [ "$PART" = dsYU ]; then ARMS="off 200,29000 500,29000"; else ARMS="200,7300 200,1800 500,1800"; fi
  F=$(ls "$LLAMA_STAGE_DIR"/llama-stage-*.bin 2>/dev/null | head -n 1)
  tg() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 1500 $BENCH -p 0 -n 64 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  pp() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 1500 $BENCH -p 4096 -n 0 -ub 1024 -r 2 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  D=/tmp/dsyu-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 14000 > $D/prompt.txt
  for a in $ARMS; do
    if [ $a = off ]; then E="GGML_IO_EMU="; else E="GGML_IO_EMU=$a"; fi
    echo "======== $E"
    [ -n "$F" ] && env $E timeout -s KILL 300 $B/bench-dio "$F" 1000 2>&1 | grep -v "^GGML_IO_EMU" | sed 's/^/   dio /'
    for r in 1 2; do printf "   tg64 d0   "; tg $E; done
    printf "   pp4096    "; pp $E
    env GGML_SDOT_NUMA_MOVE=1 $E GGML_ROWS_PREFETCH_DEBUG=1 timeout -s KILL 1200 $B/bin/llama-completion -m $M $PIN -lm none -c 8192 -ub 1024 -f $D/prompt.txt -n 128 --temp 0 --top-k 1 -no-cnv 2>&1 >/dev/null | grep -E "prompt eval time|  eval time|rows cache" | tail -n 3 | sed "s/^/   text /" | sed 's/[0-9.]* I common_perf_print: *//' | cut -c1-150
  done
  rm -rf $D ;;
dsYV)
  # SSD-PLAN step 5: PLE row-cache size on real text vs memory left for the context (GGML_ROWS_CACHE_MB 0 / 64 / 256 / 1024).
  # 3.5k prompt + 256 greedy tokens and a 12k prompt + 128 tokens, x2; hit line, eval tok/s, MemAvailable after load    ~35 min
  D=/tmp/dsyv-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 14000 > $D/p1.txt; cat docs/*.md docs/*/*.md 2>/dev/null | head -c 48000 > $D/p2.txt
  for f in p1 p2; do n=256; c=8192; [ $f = p2 ] && { n=128; c=16384; }
    echo "== $f ($(wc -c < $D/$f.txt) B), $n greedy tokens, -c $c"
    for r in 1 2; do for x in 0 64 256 1024; do
      env GGML_SDOT_NUMA_MOVE=1 GGML_ROWS_CACHE_MB=$x GGML_ROWS_PREFETCH_DEBUG=1 timeout -s KILL 900 $B/bin/llama-completion -m $M $PIN -lm none -c $c -ub 1024 -f $D/$f.txt -n $n --temp 0 --top-k 1 -no-cnv 2>&1 >/dev/null | grep -E "prompt eval time|  eval time|rows cache" | tail -n 3 | sed "s/^/   [MB=$x] /" | sed 's/[0-9.]* I common_perf_print: *//' | cut -c1-150; done; done; done
  grep MemAvailable /proc/meminfo | sed 's/^/   idle /'; rm -rf $D ;;
dsYT)
  # SSD, decode: bench-dio (dsYR) puts this NVMe (WDC SN720) at 134 us for one 4 KiB read and 470 us for 16 issued together:
  # the decode gather (389-442 us, 16 rows) is at the device floor, so the wait can only be hidden or avoided. LLAMA_PLE_SPEC=1:
  # at the end of a one-token decode, the argmax of the logits (the greedy pick) gets its 16 PLE rows read on the read-ahead
  # thread during the host gap; the next gather finds them in flight or landed (exact for greedy; another sampled token reads
  # as before). llama-bench feeds random tokens (always a miss), so real greedy generation is the measure.
  # (1) greedy md5 short + long 0 / 1; (2) llama-completion greedy eval tok/s, 256 tokens, short prompt and 3.5k prompt, x2,
  # 0 / 1; (3) tg64 d0 0 / 1 (worst case: every prediction misses)                                                     ~30 min
  D=/tmp/dsyt-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 14000 > $D/prompt.txt
  for x in 0 1; do
    env GGML_SDOT_NUMA_MOVE=1 LLAMA_PLE_SPEC=$x timeout -s KILL 300 $B/bin/llama-completion -m $M $PIN -lm none -p "The capital cities of Japan, France and Brazil are" -n 48 --temp 0 --top-k 1 -no-cnv 2>/dev/null | md5sum | sed "s/^/   greedy md5 short LLAMA_PLE_SPEC=$x  /"
    env GGML_SDOT_NUMA_MOVE=1 LLAMA_PLE_SPEC=$x timeout -s KILL 900 $B/bin/llama-completion -m $M $PIN -lm none -c 8192 -ub 1024 -f $D/prompt.txt -n 48 --temp 0 --top-k 1 -no-cnv 2>/dev/null | tail -c 400 | md5sum | sed "s/^/   greedy md5 long  LLAMA_PLE_SPEC=$x  /"; done
  echo "== greedy generation eval (256 tokens)"
  for r in 1 2; do for x in 0 1; do
    printf "   short prompt LLAMA_PLE_SPEC=%s  " $x; env GGML_SDOT_NUMA_MOVE=1 LLAMA_PLE_SPEC=$x timeout -s KILL 600 $B/bin/llama-completion -m $M $PIN -lm none -p "Write a detailed essay about the history of supercomputing in Japan." -n 256 --temp 0 --top-k 1 -no-cnv 2>&1 >/dev/null | grep -E "  eval time" | sed 's/.*eval time *=//' | cut -c1-90
    printf "   3.5k prompt  LLAMA_PLE_SPEC=%s  " $x; env GGML_SDOT_NUMA_MOVE=1 LLAMA_PLE_SPEC=$x timeout -s KILL 900 $B/bin/llama-completion -m $M $PIN -lm none -c 8192 -ub 1024 -f $D/prompt.txt -n 256 --temp 0 --top-k 1 -no-cnv 2>&1 >/dev/null | grep -E "  eval time" | sed 's/.*eval time *=//' | cut -c1-90; done; done
  rm -rf $D
  tg() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1500 $BENCH -p 0 -n 64 -r 3 "$@" -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d0 (random tokens: every prediction misses)"; for x in 0 1; do printf "   LLAMA_PLE_SPEC=%s   " $x; tg LLAMA_PLE_SPEC=$x; done ;;
dsYS)
  # SSD, prefill: GGML_ROWS_AHEAD=1: set-input of ubatch k stores ubatch k+1's PLE rows, the threads of ubatch k's gather submit
  # them with AIO after their own rows (no read-ahead thread), the reads land while ubatch k computes, ubatch k+1's gather takes
  # them. (1) greedy md5 long prompt 0 / 1; (2) pp2048 / pp4096 / pp8192 -ub 1024 x2, 0 / 1; (3) real text prompt eval (3.5k
  # tokens) x2, 0 / 1; (4) prefill PLE GET_ROWS profile line pp4096, 0 / 1                                            ~30 min
  D=/tmp/dsys-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 14000 > $D/prompt.txt
  for x in 0 1; do env GGML_SDOT_NUMA_MOVE=1 GGML_ROWS_AHEAD=$x timeout -s KILL 900 $B/bin/llama-completion -m $M $PIN -lm none -c 8192 -ub 1024 -f $D/prompt.txt -n 48 --temp 0 --top-k 1 -no-cnv 2>/dev/null | tail -c 400 | md5sum | sed "s/^/   greedy md5 long GGML_ROWS_AHEAD=$x  /"; done
  pp() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1500 $BENCH -n 0 -ub 1024 -r 2 "$@" -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('pp%d %.1f' % (json.loads(l)['n_prompt'], json.loads(l)['avg_ts']), end='  ') for l in sys.stdin if l.startswith('{')]"; echo; }
  echo "== pp (tok/s)"; for r in 1 2; do for x in 0 1; do printf "   GGML_ROWS_AHEAD=%s   " $x; pp GGML_ROWS_AHEAD=$x -p 2048,4096,8192; done; done
  echo "== real text prompt eval (3.5k tokens, -ub 1024)"
  for r in 1 2; do for x in 0 1; do
    env GGML_SDOT_NUMA_MOVE=1 GGML_ROWS_AHEAD=$x timeout -s KILL 900 $B/bin/llama-completion -m $M $PIN -lm none -c 8192 -ub 1024 -f $D/prompt.txt -n 8 --temp 0 --top-k 1 -no-cnv 2>&1 >/dev/null | grep -E "prompt eval time" | sed 's/.*prompt eval time/prompt eval/' | sed "s/^/   [AHEAD=$x] /" | cut -c1-140; done; done
  rm -rf $D
  for x in 0 1; do echo "== prefill PLE gather line pp4096 GGML_ROWS_AHEAD=$x"
    GGML_ROWS_AHEAD=$x GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 timeout -s KILL 900 $BENCH -p 4096 -n 0 -ub 1024 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j] ~ /GGML_OP_PROF \(thread|GET_ROWS\[q4_g64/) print L[j]}' | cut -c1-170; done ;;
dsYR)
  # SSD characterization (Fugaku prep): the floor of the PLE gather on this node's NVMe-staged table. bench-dio: random
  # O_DIRECT reads with Linux AIO, 512 / 4096 B, QD 1 / 4 / 16 / 64: batch latency (a decode token = 16 rows at once) and
  # sustained IOPS; plus the device and mount the staged copy sits on                                                ~6 min
  timeout -s KILL 300 $B/bin/llama-completion -m $M $PIN -lm none -p "Hi" -n 1 -no-cnv > /dev/null 2>&1
  python3 -c "
import sys; sys.path.insert(0, 'gguf-py')
from gguf import GGUFReader
r = GGUFReader(sys.argv[1])
for k, f in r.fields.items():
    if k.endswith('.ple.layers') or k.endswith('.block_count') or k.endswith('.ple.n_heads') or '.ple.' in k and 'layer' in k:
        print('   %s = %s' % (k, [int(f.parts[i][0]) for i in f.data][:8]))" $M 2>&1 | head -n 6
  F=$(find /tmp /local /scratch /worktmp -maxdepth 4 -name 'llama-stage-*.bin' 2>/dev/null | head -n 1)
  echo "   staged PLE copy: ${F:-none}"; [ -n "$F" ] && df -h "$F" | tail -n 1 | sed 's/^/   /'
  [ -n "$F" ] && lsblk -o NAME,MODEL,SIZE,ROTA,TYPE 2>/dev/null | sed 's/^/   /' | head -n 8
  [ -n "$F" ] && timeout -s KILL 300 $B/bench-dio "$F" 4000 | sed 's/^/   /' ;;
dsYQ)
  # SSD path (user: SSD optimization is key for Fugaku). LLAMA_PLE_INLINE=1: the decode PLE rows are submitted with Linux AIO
  # from the input-setting thread (no read-ahead thread preempting a compute core); the gather reaps them, and the persistent
  # row cache keeps them. With LLAMA_PLE_ASYNC=1 the gather sits in the PLE layer, so the reads overlap the layers before it.
  # Arms: defaults / INLINE / INLINE + ASYNC / ASYNC. (1) PLE layer index; (2) greedy md5 per arm; (3) tg64 d0 x2 per arm;
  # (4) PLE GET_ROWS profile line per arm                                                                              ~25 min
  env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 300 $B/bin/llama-completion -m $M $PIN -lm none -p "Hi" -n 1 -no-cnv 2>&1 >/dev/null | grep -m1 "PLE layer" | sed 's/^/   /'
  arms="GGML_X=0 LLAMA_PLE_INLINE=1 LLAMA_PLE_INLINE=1,LLAMA_PLE_ASYNC=1 LLAMA_PLE_ASYNC=1"
  for a in $arms; do e=${a//,/ }; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 300 $B/bin/llama-completion -m $M $PIN -lm none -p "The capital cities of Japan, France and Brazil are" -n 48 --temp 0 --top-k 1 -no-cnv 2>/dev/null | md5sum | sed "s/^/   greedy md5 $a  /"; done
  tg() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1500 $BENCH -p 0 -n 64 -r 3 "$@" -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d0"; for r in 1 2; do for a in $arms; do printf "   %-36s " $a; tg "${a//,/ }"; done; done
  for a in $arms; do echo "== PLE gather line $a"
    env ${a//,/ } GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 0 -n 64 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j] ~ /graph wall:|GET_ROWS\[q4_g64/) print L[j]}' | cut -c1-170; done ;;
dsYP)
  # PLE gather without putting the table in RAM (user: RAM is for the context). node_0 waits 445 us per token on NVMe reads.
  # The decode read-ahead (prefetch_now) reads the same rows in a worker thread while the gather now reads them itself (the
  # gather consults only the persistent cache since dsYK): double reads. Arms: defaults / GGML_ROWS_PREFETCH_DECODE=0 /
  # LLAMA_PLE_ASYNC=1 (gather moved into its layer, waits on the read-ahead). (1) greedy md5 per arm; (2) tg64 d0 x2 per arm;
  # (3) PLE GET_ROWS line per arm                                                                                       ~20 min
  arms="GGML_X=0 GGML_ROWS_PREFETCH_DECODE=0 LLAMA_PLE_ASYNC=1"
  for e in $arms; do env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 300 $B/bin/llama-completion -m $M $PIN -lm none -p "The capital cities of Japan, France and Brazil are" -n 48 --temp 0 --top-k 1 -no-cnv 2>/dev/null | md5sum | sed "s/^/   greedy md5 $e  /"; done
  tg() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1500 $BENCH -p 0 -n 64 -r 3 "$@" -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d0"; for r in 1 2; do for e in $arms; do printf "   %-30s " $e; tg $e; done; done
  for e in $arms; do echo "== PLE gather line $e"
    env $e GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 0 -n 64 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j] ~ /graph wall:|GET_ROWS\[q4_g64/) print L[j]}' | cut -c1-170; done ;;
dsYO)
  # dsYN decode budget (d0): graph p50 10.70 ms + host gap 0.75 ms. Largest single item outside the engines: the PLE gather
  # (node_0, GET_ROWS q4_g64 128x16) 445 us per token: direct reads from the NVMe-staged 10.7 GiB PLE table (llama-bench feeds a
  # random token each step, so the RAM row cache cannot hit there). Does the whole table fit in RAM? -lzm off loads it.
  # (1) memory before / during a -lzm off run (MemAvailable, RSS); (2) tg64 d0 x2 and pp512 / pp2048 (-ub 1024), -lzm auto /
  # off; (3) the PLE GET_ROWS profile line, auto / off                                                                  ~25 min
  BOFF="${BENCH/-lzm auto/-lzm off}"
  echo "   node memory: $(grep -E 'MemTotal|MemAvailable' /proc/meminfo | tr -s ' ' | tr '\n' ' ')"
  ( GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BOFF -p 0 -n 512 -r 1 > /dev/null 2>&1 & bp=$!; sleep 75
    echo "   during -lzm off run: $(grep -E 'MemAvailable|Cached:' /proc/meminfo | tr -s ' ' | tr '\n' ' ') RSS $(ps -o rss= -p $(pgrep -n llama-bench) 2>/dev/null) kB"; kill $bp 2>/dev/null; wait $bp 2>/dev/null )
  sleep 5
  tgx() { local b="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 1500 $b "$@" -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | tr '\n' ' ' ; echo; }
  echo "== tg64 d0"; for r in 1 2; do printf "   -lzm auto  "; tgx "$BENCH" -p 0 -n 64 -r 3; printf "   -lzm off   "; tgx "$BOFF" -p 0 -n 64 -r 3; done
  echo "== pp512 / pp2048 (-ub 1024)"; printf "   -lzm auto  "; tgx "$BENCH" -p 512,2048 -n 0 -ub 1024 -r 2; printf "   -lzm off   "; tgx "$BOFF" -p 512,2048 -n 0 -ub 1024 -r 2
  for b in "$BENCH" "$BOFF"; do echo "== PLE gather line ($(echo $b | grep -o '\-lzm [a-z]*'))"
    GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $b -p 0 -n 64 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j] ~ /graph wall:|GET_ROWS\[q4_g64/) print L[j]}' | cut -c1-170; done ;;
dsYN)
  # decode budget at d0 with today's defaults (target 100 tok/s = 10.0 ms per token incl. host): (1) op profile top 34
  # (GGML_BATCH=0) + opsum; (2) timeline summary of one decode graph; (3) host side per decode (LLAMA_DECODE_PROF=1)   ~12 min
  echo "== op profile tg64 d0 GGML_BATCH=0 (top 34)"
  out=/tmp/dsyn-$$.txt; GGML_BATCH=0 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 600 $BENCH -p 0 -n 64 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{print b[n]}' > $out
  head -n 38 $out | cut -c1-170; python3 a64fx/tools/opsum.py 830 < $out 2>/dev/null | head -n 6 | sed 's/^/   /'; rm -f $out
  D=/tmp/dsyn-$$; mkdir -p $D
  GGML_TL=40 GGML_TL_FILE=$D/tl.csv GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 48 -r 1 > /dev/null 2>&1
  echo "== timeline of one decode graph"; python3 a64fx/tools/tl-analyze.py tl $D/tl.csv 2>&1 | head -n 48 | sed 's/^/   /'; rm -rf $D
  echo "== host side per decode (LLAMA_DECODE_PROF=1)"
  LLAMA_DECODE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 64 -r 1 2>&1 >/dev/null | grep -A3 "LLAMA_DECODE_PROF" | cut -c1-220 ;;
dsYL)
  # evening status sweep, prefill (defaults incl. ROPE_MEMO, FA_KPF, ROWS_CACHE_MB=256): pp512, pp2048 / 4096 / 8192 -ub 1024 ~8 min
  for p in 512 2048 4096 8192; do printf "   pp%-5s " $p
    env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p $p -n 0 -ub 1024 -r 2 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; done ;;
dsYM)
  # evening status sweep, decode: tg64 at depth 0 / 2048 / 4096 / 8192 x2 (separate node from dsYL)                 ~12 min
  for d in 0 2048 4096 8192; do for r in 1 2; do printf "   tg64 d%-5s " $d
    env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 1500 $BENCH -p 0 -n 64 -d $d -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; done; done ;;
dsYK)
  # dsYI accepted GGML_ROPE_MEMO (d8192 87.11/87.18/86.72 vs 85.44/85.31/85.34). dsYJ row cache: md5 equal, real-text 22% hit
  # rate, eval noisy (83.6/89.4 vs 86.9/88.1), tg64 d0 slower (95.61/94.47 vs 96.75/96.95: the gather waited for the read-ahead
  # thread). Now the gather consults only the persistent cache. Also GGML_FA_KPF (default 1): prefetch the next sparse tile's
  # scattered K / V rows. (1) FA_BENCH clustered mask 8448 KPF 0 / 1; (2) model FA line d8192 KPF 0 / 1; (3) tg64 d8192 x2
  # KPF 0 / 1; (4) tg64 d0 x2 ROWS_CACHE 0 / 256; (5) real text 256 generated tokens x2, ROWS_CACHE 0 / 256        ~35 min
  for x in 0 1; do printf "   GGML_FA_KPF=%s  " $x; GGML_FA_KPF=$x FA_SPARSE=2 FA_BENCH_SHAPE=256,16,2,1,8448,48 FA_BENCH_REPS=400 FA_NO_CHECK=1 timeout -s KILL 300 $B/test-fa 2>&1 | grep FA_BENCH || echo failed; done
  for x in 0 1; do echo "== op profile tg64 d8192 GGML_FA_KPF=$x"
    GGML_FA_KPF=$x GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 0 -n 64 -d 8192 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j] ~ /graph wall:|Nq=1 /) print L[j]}' | cut -c1-170; done
  tg() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1500 $BENCH -p 0 -n 64 -r 3 "$@" -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d8192"; for r in 1 2; do for x in 0 1; do printf "   GGML_FA_KPF=%s   " $x; tg GGML_FA_KPF=$x -d 8192; done; done
  echo "== tg64 d0"; for r in 1 2; do for x in 0 256; do printf "   GGML_ROWS_CACHE_MB=%s   " $x; tg GGML_ROWS_CACHE_MB=$x; done; done
  D=/tmp/dsyk-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 14000 > $D/prompt.txt
  echo "== real text: ~3.5k-token prompt + 256 tokens"
  for r in 1 2; do for x in 0 256; do
    env GGML_SDOT_NUMA_MOVE=1 GGML_ROWS_CACHE_MB=$x GGML_ROWS_PREFETCH_DEBUG=1 timeout -s KILL 900 $B/bin/llama-completion -m $M $PIN -lm none -c 8192 -f $D/prompt.txt -n 256 --temp 0 --top-k 1 -no-cnv 2>&1 >/dev/null | grep -E "prompt eval time|^.*eval time|rows cache" | tail -n 3 | sed "s/^/   [MB=$x] /" | sed 's/[0-9.]* I common_perf_print: *//' | cut -c1-150; done; done
  rm -rf $D ;;
dsYJ)
  # persistent PLE row cache (GGML_ROWS_CACHE_MB, default 256; 0 off): rows of the NVMe-staged PLE table kept in RAM after their
  # first direct read (dsYE: decode node_0 GET_ROWS 355 us per token of read latency). (1) greedy md5 short + long prompt,
  # 0 / 256; (2) real text: llama-completion on a ~3.5k-token prompt, 128 generated tokens, prompt-eval and eval timings,
  # 0 / 256 x2 (each run starts with an empty cache); hit / miss counts; (3) tg64 d0 x2 0 / 256 (llama-bench repeats one token:
  # every row hits after the first step, so this is the upper bound)                                                  ~25 min
  D=/tmp/dsyj-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 14000 > $D/prompt.txt
  for x in 0 256; do
    env GGML_SDOT_NUMA_MOVE=1 GGML_ROWS_CACHE_MB=$x timeout -s KILL 300 $B/bin/llama-completion -m $M $PIN -lm none -p "The capital cities of Japan, France and Brazil are" -n 48 --temp 0 --top-k 1 -no-cnv 2>/dev/null | md5sum | sed "s/^/   greedy md5 short GGML_ROWS_CACHE_MB=$x  /"
    env GGML_SDOT_NUMA_MOVE=1 GGML_ROWS_CACHE_MB=$x timeout -s KILL 900 $B/bin/llama-completion -m $M $PIN -lm none -c 8192 -f $D/prompt.txt -n 48 --temp 0 --top-k 1 -no-cnv 2>/dev/null | tail -c 400 | md5sum | sed "s/^/   greedy md5 long  GGML_ROWS_CACHE_MB=$x  /"; done
  echo "== real text: ~3.5k-token prompt + 128 tokens (llama-completion timings)"
  for r in 1 2; do for x in 0 256; do
    env GGML_SDOT_NUMA_MOVE=1 GGML_ROWS_CACHE_MB=$x GGML_ROWS_PREFETCH_DEBUG=1 timeout -s KILL 900 $B/bin/llama-completion -m $M $PIN -lm none -c 8192 -f $D/prompt.txt -n 128 --temp 0 --top-k 1 -no-cnv 2>&1 >/dev/null | grep -E "prompt eval time|^.*eval time|rows cache" | tail -n 3 | sed "s/^/   [MB=$x] /" | cut -c1-170; done; done
  rm -rf $D
  tg() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1500 $BENCH -p 0 -n 64 -r 3 "$@" -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d0 (upper bound: one repeated token)"; for r in 1 2; do for x in 0 256; do printf "   GGML_ROWS_CACHE_MB=%s   " $x; tg GGML_ROWS_CACHE_MB=$x; done; done ;;
dsYI)
  # dsYH: GGML_ROPE_MEMO md5 equal (short + long), ROPE tg 7.8 -> 3.7 us and pp-tagged decode ropes 8.5 -> 3.5 us, tg d0
  # 96.81/97.12 vs 95.62/95.49, but d8192 83.97/68.11 vs 85.40/85.52 (68 = the usual outlier pattern). Recheck d8192 x3,
  # order 1 first                                                                                                       ~12 min
  tg() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1500 $BENCH -p 0 -n 64 -r 3 "$@" -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d8192"; for r in 1 2 3; do for x in 1 0; do printf "   GGML_ROPE_MEMO=%s   " $x; tg GGML_ROPE_MEMO=$x -d 8192; done; done ;;
dsYH)
  # dsYE (named decode timeline): graph span d0 10.44 ms, d8192 11.68 ms. Depth cost now FA (+0.66 ms), TOP_K (+0.17), TOP_K_MASK
  # (+0.07), indexer GET_ROWS 128x2112 (~0.1). Constant costs: PLE GET_ROWS node_0 355 us (NVMe direct reads), ROPE Qcur / Kcur /
  # indexer_q 107 / 98 / 63 us per token (30 calls): each thread rebuilds the sin / cos table per call. GGML_ROPE_MEMO (default 1):
  # thread-local memo of the last 4 tables for ne2 <= 4. (1) greedy md5 short + long prompt 0 / 1; (2) ROPE profile lines d0
  # 0 / 1; (3) tg64 d0 / d8192 x2 0 / 1                                                                               ~25 min
  D=/tmp/dsyh-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 14000 > $D/prompt.txt
  for x in 0 1; do
    env GGML_SDOT_NUMA_MOVE=1 GGML_ROPE_MEMO=$x timeout -s KILL 300 $B/bin/llama-completion -m $M $PIN -lm none -p "The capital cities of Japan, France and Brazil are" -n 48 --temp 0 --top-k 1 -no-cnv 2>/dev/null | md5sum | sed "s/^/   greedy md5 short GGML_ROPE_MEMO=$x  /"
    env GGML_SDOT_NUMA_MOVE=1 GGML_ROPE_MEMO=$x timeout -s KILL 900 $B/bin/llama-completion -m $M $PIN -lm none -c 8192 -f $D/prompt.txt -n 48 --temp 0 --top-k 1 -no-cnv 2>/dev/null | tail -c 400 | md5sum | sed "s/^/   greedy md5 long  GGML_ROPE_MEMO=$x  /"; done
  rm -rf $D
  for x in 0 1; do echo "== op profile tg64 d0 GGML_ROPE_MEMO=$x"
    GGML_ROPE_MEMO=$x GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 0 -n 64 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j] ~ /graph wall:|ROPE/) print L[j]}' | cut -c1-170; done
  tg() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1500 $BENCH -p 0 -n 64 -r 3 "$@" -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  for d in 0 8192; do echo "== tg64 d$d"; for r in 1 2; do for x in 0 1; do printf "   GGML_ROPE_MEMO=%s   " $x; tg GGML_ROPE_MEMO=$x -d $d; done; done; done ;;
dsYF)
  # status sweep, prefill (current defaults): pp512 and pp2048 / pp4096 / pp8192 at -ub 1024, -r 2               ~8 min
  for p in 512 2048 4096 8192; do printf "   pp%-5s " $p
    env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p $p -n 0 -ub 1024 -r 2 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; done ;;
dsYG)
  # status sweep, decode (current defaults): tg64 at depth 0 / 2048 / 4096 / 8192, x2 (separate node from dsYF)    ~12 min
  for d in 0 2048 4096 8192; do for r in 1 2; do printf "   tg64 d%-5s " $d
    env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 1500 $BENCH -p 0 -n 64 -d $d -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; done; done ;;
dsYE)
  # dsYD accepted GGML_TOPK_QUICK (TOP_K 43.3 -> 24.7 us at d8192, tg 85.23/86.15 vs 82.24/84.12, pp4096 831.0 vs 811.2, hash +
  # md5 equal). Name the remaining depth-dependent decode nodes: timeline of one decode graph (GGML_TL=60) at d0 and d8192,
  # thread 0, per node name for CPY / CONT / ROPE / GET_ROWS / SET_ROWS / TOP_K* / LIGHTNING / FLASH (compute us, t1 - t0) ~8 min
  for d in 0 8192; do echo "== decode graph timeline d$d (thread 0, us)"
    rm -f /tmp/tl-$$.csv; GGML_TL=60 GGML_TL_FILE=/tmp/tl-$$.csv GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 0 -n 64 -d $d -r 1 >/dev/null 2>&1
    python3 - /tmp/tl-$$.csv <<'PYEOF'
import sys, collections
rows = [l.rstrip('\n').split(',') for l in open(sys.argv[1]) if not l.startswith('#') and not l.startswith('ith')]
hdr = open(sys.argv[1]).readline().strip(); print('  ', hdr)
t0 = [r for r in rows if r[0] == '0']
span = max(float(r[11]) for r in rows) - min(float(r[9]) for r in rows)
print('   graph span %.0f us, nodes recorded by thread 0: %d' % (span, len(t0)))
agg = collections.OrderedDict()
for r in t0:
    op, name = r[2], r[3]
    if op not in ('CPY', 'CONT', 'ROPE', 'GET_ROWS', 'SET_ROWS', 'TOP_K', 'TOP_K_MASK', 'LIGHTNING_INDEXER', 'FLASH_ATTN_EXT', 'FILL'): continue
    base = name.split('-')[0] if name[-1:].isdigit() else name
    k = (op, base, r[4] + 'x' + r[5] + 'x' + r[6])
    a = agg.setdefault(k, [0, 0.0, 0.0]); a[0] += 1; a[1] += float(r[10]) - float(r[9]); a[2] += float(r[11]) - float(r[10])
for k, a in sorted(agg.items(), key=lambda kv: -kv[1][1])[:22]:
    print('   %-16s %-34s %-18s n=%3d comp %7.1f  wait %6.1f us' % (k[0], k[1][:34], k[2][:18], a[0], a[1], a[2]))
PYEOF
  done; rm -f /tmp/tl-$$.csv ;;
dsYD)
  # dsYC's breakdown was from prefill rows (per-thread counters): sample + threshold 21.4 us, gather 2.8, select 15.3 (804
  # candidates). GGML_TOPK_QUICK (default 1): 256-key sample, 1.25 k candidates, packed select; kept only with >= k candidates
  # and no boundary tie (unique set = identical), else the old path. Profile now decode rows only. (1) test-topk hash 0 / 1;
  # (2) topk prof (decode) + TOP_K profile line d8192, 0 / 1; (3) greedy md5 0 / 1; (4) tg64 d8192 x2 0 / 1; (5) pp4096 0 / 1
  # (the prefill TOP_K rows use the same path)                                                                         ~30 min
  for x in 0 1; do echo "   test-topk GGML_TOPK_QUICK=$x: $(GGML_TOPK_QUICK=$x timeout -s KILL 300 $B/test-topk 2>&1 | grep -E 'HASH|ALL OK|FAIL' | tr '\n' ' ')"; done
  for x in 0 1; do echo "== d8192 GGML_TOPK_QUICK=$x"
    GGML_TOPK_QUICK=$x GGML_TOPK_PROF=1 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 0 -n 64 -d 8192 -r 1 2>&1 >/dev/null | awk '/topk prof/{tp=$0} /=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{print tp; c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j] ~ /graph wall:|TOP_K\[f32,tg\]/) print L[j]}' | cut -c1-170; done
  D=/tmp/dsyd-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 14000 > $D/prompt.txt
  for x in 0 1; do
    env GGML_SDOT_NUMA_MOVE=1 GGML_TOPK_QUICK=$x timeout -s KILL 900 $B/bin/llama-completion -m $M $PIN -lm none -c 8192 -f $D/prompt.txt -n 48 --temp 0 --top-k 1 -no-cnv 2>/dev/null | tail -c 400 | md5sum | sed "s/^/   greedy md5 GGML_TOPK_QUICK=$x  /"; done
  rm -rf $D
  tg() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1500 $BENCH -p 0 -n 64 -r 3 "$@" -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d8192"; for r in 1 2; do for x in 0 1; do printf "   GGML_TOPK_QUICK=%s   " $x; tg GGML_TOPK_QUICK=$x -d 8192; done; done
  echo "== pp4096 -ub 1024"; for x in 0 1; do printf "   GGML_TOPK_QUICK=%s   " $x
    env GGML_SDOT_NUMA_MOVE=1 GGML_TOPK_QUICK=$x timeout -s KILL 900 $BENCH -p 4096 -n 0 -ub 1024 -r 2 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; done ;;
dsYC)
  # dsYB accepted GGML_TOPK_MASK_PSPLIT (22.4 -> 9.6 us per call, md5 equal, tg d8192 84.27/84.23 vs 83.30/83.57). Next: TOP_K
  # 41 us single-thread. Where does it go? GGML_TOPK_PROF=1 phase breakdown (sample + threshold, gather, select, candidates)
  # at d8192 and d4096                                                                                                  ~6 min
  for d in 8192 4096; do echo "== d$d"; GGML_TOPK_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 0 -n 64 -d $d -r 1 2>&1 >/dev/null | grep "topk prof" | tail -n 2 | cut -c1-170; done ;;
dsYB)
  # dsYA: TOPK_U64 confirmed (TOP_K 40.8 vs 44.0 us per call at d8192). Graph wall p50 d0 10.75 -> d8192 13.59 ms; identified
  # per token: FA +0.71, TOP_K +0.34, TOP_K_MASK +0.21, LI +0.08, ROPE ~+0.05 ms = 1.4 of 2.8 ms. (1) GGML_TOPK_MASK_PSPLIT
  # (default 1): fill by columns, barrier, picks split over threads (all 48 threads scanned all 2048 picks): greedy md5 0 / 1,
  # profile TOP_K_MASK d8192 0 / 1, tg64 d8192 x2 0 / 1; (2) find the other ~1.4 ms: per-op table at d8192 with pp-tagged
  # lines (decode ops can carry ,pp tags), filtered to calls >= 600                                                     ~25 min
  D=/tmp/dsyb-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 14000 > $D/prompt.txt
  for x in 0 1; do
    env GGML_SDOT_NUMA_MOVE=1 GGML_TOPK_MASK_PSPLIT=$x timeout -s KILL 900 $B/bin/llama-completion -m $M $PIN -lm none -c 8192 -f $D/prompt.txt -n 48 --temp 0 --top-k 1 -no-cnv 2>/dev/null | tail -c 400 | md5sum | sed "s/^/   greedy md5 GGML_TOPK_MASK_PSPLIT=$x  /"; done
  rm -rf $D
  for x in 0 1; do echo "== op profile tg64 d8192 GGML_TOPK_MASK_PSPLIT=$x"
    GGML_TOPK_MASK_PSPLIT=$x GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 0 -n 64 -d 8192 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++){ if(L[j] ~ /graph wall:/) print L[j]; split(L[j],F," "); nf=0; for(q in F) nf++; if(L[j] ~ /\[/ && F[nf-3]+0 >= 600) print L[j]}}' | head -n 40 | cut -c1-170; done
  tg() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1500 $BENCH -p 0 -n 64 -r 3 "$@" -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d8192"; for r in 1 2; do for x in 0 1; do printf "   GGML_TOPK_MASK_PSPLIT=%s   " $x; tg GGML_TOPK_MASK_PSPLIT=$x -d 8192; done; done ;;
dsYA)
  # dsY9: GGML_TOPK_U64 hashes / md5 equal, TOPK_BENCH -7% / -10%, tg d8192 83.08/83.21 vs 82.62/82.44, but the U64=1 op
  # profile run was disturbed (FA 1036 us, LI 47 us, max graph 3.0 s): rerun in the other order. Then rank what is left: the
  # per-op tg profile at d0 and d8192 (top 22 lines each, defaults)                                                      ~10 min
  for x in 1 0; do echo "== op profile tg64 d8192 GGML_TOPK_U64=$x"
    GGML_TOPK_U64=$x GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 0 -n 64 -d 8192 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if((L[j] ~ /graph wall:|LIGHTNING|TOP_K/ && L[j] !~ /,pp\]/) || L[j] ~ /Nq=1 /) print L[j]}' | cut -c1-170; done
  for d in 0 8192; do echo "== op profile tg64 d$d (defaults), top lines"
    GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 0 -n 64 -d $d -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); k=0; for(j=1;j<=c;j++){ if(L[j]=="" || (L[j] ~ /,pp\]/ && L[j] !~ /Nq=1 /)) continue; print L[j]; if(++k>=24) break}}' | cut -c1-170; done ;;
dsY9)
  # dsY8 accepted GGML_FA_SPARSE_BAL: model FA d8192 260.8 -> 90.0 us per call, tg d8192 82.72/82.97 vs 74.74/57.98, d4096
  # 85.71/85.91 vs 81.10/81.60, greedy md5 equal. Next at depth: TOP_K 43 us (single thread, k 2048 of ~3.3k candidates by an
  # indirect-compare nth_element). GGML_TOPK_U64=1 (default): nth_element on packed (value key, ~index) words, used only when
  # the k-th value has no boundary tie (unique set = identical result), else the old path. (1) test-topk output hash 0 / 1;
  # (2) model op profile d8192 TOP_K / TOP_K_MASK / LI lines + graph wall, 0 / 1; (3) TOPK_BENCH (1024 rows, prefill) 0 / 1;
  # (4) greedy md5 long prompt 0 / 1; (5) tg64 d8192 x2 0 / 1                                                           ~25 min
  for x in 0 1; do echo "   test-topk GGML_TOPK_U64=$x: $(GGML_TOPK_U64=$x timeout -s KILL 300 $B/test-topk 2>&1 | grep -E 'HASH|ALL OK|FAIL' | tr '\n' ' ')"; done
  for x in 0 1; do echo "== op profile tg64 d8192 GGML_TOPK_U64=$x"
    GGML_TOPK_U64=$x GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 0 -n 64 -d 8192 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if((L[j] ~ /graph wall:|LIGHTNING|TOP_K/ && L[j] !~ /,pp\]/) || L[j] ~ /Nq=1 /) print L[j]}' | cut -c1-170; done
  for x in 0 1; do echo "   TOPK_BENCH GGML_TOPK_U64=$x: $(GGML_TOPK_U64=$x TOPK_BENCH=20 timeout -s KILL 300 $B/test-topk 2>&1 | grep -iE 'bench|us' | tail -n 2 | tr '\n' ' ')"; done
  D=/tmp/dsy9-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 14000 > $D/prompt.txt
  for x in 0 1; do
    env GGML_SDOT_NUMA_MOVE=1 GGML_TOPK_U64=$x timeout -s KILL 900 $B/bin/llama-completion -m $M $PIN -lm none -c 8192 -f $D/prompt.txt -n 48 --temp 0 --top-k 1 -no-cnv 2>/dev/null | tail -c 400 | md5sum | sed "s/^/   greedy md5 GGML_TOPK_U64=$x  /"; done
  tg() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1500 $BENCH -p 0 -n 64 -r 3 "$@" -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d8192"; for r in 1 2; do for x in 0 1; do printf "   GGML_TOPK_U64=%s   " $x; tg GGML_TOPK_U64=$x -d 8192; done; done
  rm -rf $D ;;
dsY8)
  # dsY7: the model's top-k picks cluster: 2049 visible of 8448 keys, but the 24 key-range slices hold max / mean 3.0-3.7x
  # their share (1.98x at d4096), so the slowest unit sets FA time (model 221 us vs bench 74.5 at uniform sparsity).
  # GGML_FA_SPARSE_BAL (default 1): one global visible-key list (2 barriers), units take equal shares of it.
  # (1) test-fa decode cases, uniform and clustered sparse masks; (2) FA_BENCH Nkv 8448 clustered mask, BAL 0 / 1; (3) model
  # FA line + sparse log at d8192, BAL 0 / 1; (4) greedy md5 after the long prompt, BAL 0 / 1; (5) tg64 d4096 / d8192 x2,
  # BAL 0 / 1                                                                                                          ~30 min
  for sp in 1 2; do echo "== test-fa decode cases FA_SPARSE=$sp: $(FA_SPARSE=$sp FA_ONLY_SMALL=1 timeout -s KILL 600 $B/test-fa 2>&1 | grep -cE ' OK$') OK, fails: $(FA_SPARSE=$sp FA_ONLY_SMALL=1 timeout -s KILL 600 $B/test-fa 2>&1 | grep -cE 'FAIL')"; done
  for sp in 1 2; do for x in 0 1; do printf "   mask FA_SPARSE=%s  GGML_FA_SPARSE_BAL=%s  " $sp $x
    GGML_FA_SPARSE_BAL=$x FA_SPARSE=$sp FA_BENCH_SHAPE=256,16,2,1,8448,48 FA_BENCH_REPS=400 FA_NO_CHECK=1 timeout -s KILL 300 $B/test-fa 2>&1 | grep FA_BENCH || echo failed; done; done
  for x in 0 1; do echo "== op profile tg64 d8192 GGML_FA_SPARSE_BAL=$x"
    GGML_FA_SPARSE_BAL=$x GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 0 -n 64 -d 8192 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j] ~ /graph wall:|Nq=1 /) print L[j]}' | cut -c1-170; done
  D=/tmp/dsy8-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 14000 > $D/prompt.txt
  for x in 0 1; do
    env GGML_SDOT_NUMA_MOVE=1 GGML_FA_SPARSE_BAL=$x timeout -s KILL 900 $B/bin/llama-completion -m $M $PIN -lm none -c 8192 -f $D/prompt.txt -n 48 --temp 0 --top-k 1 -no-cnv 2>/dev/null | tail -c 400 | md5sum | sed "s/^/   greedy md5 GGML_FA_SPARSE_BAL=$x  /"; done
  tg() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1500 $BENCH -p 0 -n 64 -r 3 "$@" -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  for d in 4096 8192; do echo "== tg64 d$d"; for r in 1 2; do for x in 0 1; do printf "   GGML_FA_SPARSE_BAL=%s   " $x; tg GGML_FA_SPARSE_BAL=$x -d $d; done; done; done
  rm -rf $D ;;
dsY7)
  # dsY6: model FA at d8192 267.6 -> 221.3 us with SPARSE (bench: 172.5 -> 74.5); KV cache 160 MB sits on nodes 1 + 3 only and
  # LLAMA_KV_INTERLEAVE does not move it (same sampled placement). The sparse log printed nothing (2000-unit period > 630 calls).
  # Now every 100 units: visible share, mask rows per unit, row-0 visible keys, max / mean visible keys over the ns slices
  # (imbalance if the top-k picks cluster)                                                                               ~4 min
  GGML_FA_SPARSE_LOG=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 0 -n 64 -d 8192 -r 1 2>&1 >/dev/null | grep "fa sparse" | tail -n 4 | cut -c1-220
  GGML_FA_SPARSE_LOG=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 0 -n 64 -d 4096 -r 1 2>&1 >/dev/null | grep "fa sparse" | tail -n 2 | cut -c1-220 ;;
dsY6)
  # dsY5 accepted GGML_FA_SPARSE (test FA at Nkv 8448 172.5 -> 74.5 us, greedy md5 equal, tg d8192 74.36/74.38 vs 72.55/67.56)
  # but tg gained far less than the bench predicts. (1) model op profile d8192 SPARSE 0 / 1 (Nq=1 FA, LI, TOP_K, graph wall);
  # (2) visible share in the model (GGML_FA_SPARSE_LOG); (3) KV placement log via llama-completion (llama-bench hides logs)  ~15 min
  for x in 0 1; do echo "== op profile tg64 d8192 GGML_FA_SPARSE=$x"
    GGML_FA_SPARSE=$x GGML_FA_SPARSE_LOG=$x GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 0 -n 64 -d 8192 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} /fa sparse/{fs=$0} {b[n]=b[n]"\n"$0} END{print fs; c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j] ~ /graph wall:|Nq=1 |LIGHTNING|TOP_K/ && L[j] !~ /,pp\]/ || L[j] ~ /Nq=1 /) print L[j]}' | cut -c1-170; done
  D=/tmp/dsy6-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 14000 > $D/prompt.txt
  for x in 0 1; do echo "== KV placement, LLAMA_KV_INTERLEAVE=$x"
    LLAMA_KV_NUMA_LOG=1 LLAMA_KV_INTERLEAVE=$x GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $B/bin/llama-completion -m $M $PIN -c 8192 -f $D/prompt.txt -n 4 --temp 0 -no-cnv 2>&1 >/dev/null | grep -E "kv numa|mbind" | cut -c1-170; done
  rm -rf $D ;;
dsY5)
  # sparse decode FA: the indexer's TOP_K_MASK leaves k = 2048 visible keys, but FA read all Nkv rows (dsY3: 262 us per call at
  # d8192). GGML_FA_SPARSE (default 1, DEC2 path): each unit scans its mask rows and runs the 16-key tiles over the visible keys
  # only. (1) test-fa decode cases with 3/4 of the keys masked (FA_SPARSE=1); (2) FA_BENCH with that mask at Nkv 4352 / 8448,
  # GGML_FA_SPARSE 0 / 1; (3) greedy md5 of 48 tokens after a ~3.5k-token prompt (masking active), 0 / 1; (4) tg64 d4096 / d8192
  # x2, 0 / 1                                                                                                         ~30 min
  echo "== test-fa decode cases, sparse masks: $(FA_SPARSE=1 FA_ONLY_SMALL=1 timeout -s KILL 600 $B/test-fa 2>&1 | grep -cE ' OK$') OK, fails: $(FA_SPARSE=1 FA_ONLY_SMALL=1 timeout -s KILL 600 $B/test-fa 2>&1 | grep -cE 'FAIL')"
  for n in 4352 8448; do for x in 0 1; do printf "   GGML_FA_SPARSE=%s  " $x
    GGML_FA_SPARSE=$x FA_SPARSE=1 FA_BENCH_SHAPE=256,16,2,1,$n,48 FA_BENCH_REPS=400 FA_NO_CHECK=1 timeout -s KILL 300 $B/test-fa 2>&1 | grep FA_BENCH || echo "Nkv=$n failed"; done; done
  D=/tmp/dsy5-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 14000 > $D/prompt.txt
  C=$B/bin/llama-completion
  for x in 0 1 0 1; do
    env GGML_SDOT_NUMA_MOVE=1 GGML_FA_SPARSE=$x timeout -s KILL 900 $C -m $M $PIN -lm none -c 8192 -f $D/prompt.txt -n 48 --temp 0 --top-k 1 -no-cnv 2>/dev/null | tail -c 400 | md5sum | sed "s/^/   greedy md5 (last 400 bytes) GGML_FA_SPARSE=$x  /"; done
  tg() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1500 $BENCH -p 0 -n 64 -r 3 "$@" -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  for d in 4096 8192; do echo "== tg64 d$d"; for r in 1 2; do for x in 0 1; do printf "   GGML_FA_SPARSE=%s   " $x; tg GGML_FA_SPARSE=$x -d $d; done; done; done
  rm -rf $D ;;
dsY4)
  # dsY3: test-fa (malloc'd buffers) FA 110.4 -> 96.9 us at Nkv 4352, 189.8 -> 147.2 at 8448 under numactl --interleave=all,
  # but the model's FA at d8192 stays 261.8 vs 260.9 us (66 GB/s) with LLAMA_KV_INTERLEAVE 0 / 1, and tg differences are within
  # noise. Is the mbind applied, and where do the KV pages sit? LLAMA_KV_NUMA_LOG=1 prints sampled page placement of every
  # memory buffer after its clear. (1) placement, interleave 0 / 1; (2) the whole run under numactl --interleave=all for the
  # KV only is not possible, so: FA line at d8192 with numactl --preferred / --interleave=all for the process (weights
  # included: diagnostic only)                                                                                          ~12 min
  for x in 0 1; do echo "== LLAMA_KV_INTERLEAVE=$x placement"
    LLAMA_KV_NUMA_LOG=1 LLAMA_KV_INTERLEAVE=$x GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 4 -d 8192 -r 1 2>&1 >/dev/null | grep -E "kv numa|mbind" | sort | uniq -c | cut -c1-170; done
  for m in "" "numactl --interleave=all"; do echo "== FA line at d8192, process policy: ${m:-default}"
    GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $m $BENCH -p 0 -n 32 -d 8192 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j] ~ /graph wall:|Nq=1 /) print L[j]}' | cut -c1-170; done ;;
dsY3)
  # dsY2 accepted GGML_FA_DEC2 (default now): FA at Nkv 8448 = 17.3 MB in 171 us = 101 GB/s, at the one-node rate (bench-numa
  # ~93 GB/s): test-fa buffers are first-touched by one thread. Is decode FA now placement bound? (1) FA_BENCH at Nkv 4352 / 8448
  # plain vs numactl --interleave=all (if present); (2) model: FA / LI / TOP_K lines at d8192, LLAMA_KV_INTERLEAVE 0 / 1;
  # (3) tg64 d8192 x3 and d4096 x2, LLAMA_KV_INTERLEAVE 0 / 1 (dsY2: 72.02 vs 72.92, one pair)                         ~25 min
  command -v numactl >/dev/null && echo "numactl: $(numactl --hardware | head -n 1)" || echo "numactl: absent"
  for n in 4352 8448; do
    printf "   plain       "; FA_BENCH_SHAPE=256,16,2,1,$n,48 FA_BENCH_REPS=400 FA_NO_CHECK=1 timeout -s KILL 300 $B/test-fa 2>&1 | grep FA_BENCH || echo failed
    if command -v numactl >/dev/null; then printf "   interleave  "; FA_BENCH_SHAPE=256,16,2,1,$n,48 FA_BENCH_REPS=400 FA_NO_CHECK=1 timeout -s KILL 300 numactl --interleave=all $B/test-fa 2>&1 | grep FA_BENCH || echo failed; fi
  done
  for x in 0 1; do echo "== op profile tg64 d8192 LLAMA_KV_INTERLEAVE=$x"
    LLAMA_KV_INTERLEAVE=$x GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 0 -n 64 -d 8192 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j] ~ /graph wall:|Nq=1 |LIGHTNING|TOP_K/) print L[j]}' | cut -c1-170; done
  tg() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1500 $BENCH -p 0 -n 64 -r 3 "$@" -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d8192"; for r in 1 2 3; do for x in 0 1; do printf "   LLAMA_KV_INTERLEAVE=%s   " $x; tg LLAMA_KV_INTERLEAVE=$x -d 8192; done; done
  echo "== tg64 d4096"; for r in 1 2; do for x in 0 1; do printf "   LLAMA_KV_INTERLEAVE=%s   " $x; tg LLAMA_KV_INTERLEAVE=$x -d 4096; done; done ;;
dsY2)
  # dsY1: KV interleave changed nothing (FA 209.8 vs 209.6 us per call at d4096): decode FA is compute bound, ~1 us per key per
  # thread. GGML_FA_DEC2=1: register-blocked 16-key tiles (4x4 QK blocks + uzp tree instead of 8 FADDV per key, vector softmax,
  # P^T by scatter, 8x32 of O in registers, FMLA by lane). (1) test-fa decode cases, DEC2=1; (2) time per call N=1 at Nkv
  # 256/1024/4352/8448, 0 / 1; (3) tg64 d4096 / d8192 x2, 0 / 1; d8192 DEC2=1 with LLAMA_KV_INTERLEAVE 0 / 1 (bandwidth may
  # matter once compute is fixed); d0                                                                                    ~20 min
  echo "== test-fa decode cases, GGML_FA_DEC2=1: $(GGML_FA_DEC2=1 FA_ONLY_SMALL=1 timeout -s KILL 600 $B/test-fa 2>&1 | grep -cE ' OK$') OK, fails: $(GGML_FA_DEC2=1 FA_ONLY_SMALL=1 timeout -s KILL 600 $B/test-fa 2>&1 | grep -cE 'FAIL')"
  for n in 256 1024 4352 8448; do for x in 0 1; do printf "   DEC2=%s  " $x
    GGML_FA_DEC2=$x FA_BENCH_SHAPE=256,16,2,1,$n,48 FA_BENCH_REPS=400 FA_NO_CHECK=1 timeout -s KILL 300 $B/test-fa 2>&1 | grep FA_BENCH || echo "Nkv=$n failed"; done; done
  tg() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1500 $BENCH -p 0 -n 64 -r 3 "$@" -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  for d in 4096 8192; do echo "== tg64 d$d"; for r in 1 2; do for x in 0 1; do printf "   GGML_FA_DEC2=%s   " $x; tg GGML_FA_DEC2=$x -d $d; done; done; done
  echo "== tg64 d8192 DEC2=1, KV interleave"; for x in 0 1; do printf "   LLAMA_KV_INTERLEAVE=%s   " $x; tg "GGML_FA_DEC2=1 LLAMA_KV_INTERLEAVE=$x" -d 8192; done
  echo "== tg64 d0"; for x in 0 1; do printf "   GGML_FA_DEC2=%s   " $x; tg GGML_FA_DEC2=$x; done ;;
dsY1)
  # dsY0 depth budget (d4096 graph 12.5 ms vs ~10.2 at d0): FLASH_ATTN_EXT 2.0 ms (10 x 201 us; ~27 us at d0) is most of the
  # delta; then GET_ROWS +0.3, ROPE +0.3, TOP_K +0.2, TOP_K_MASK +0.2, LI +0.1. Hypothesis: the KV cache sits on one node
  # (cleared by one thread; rows written by thread 0's tiny SET_ROWS) and 48 threads read it at ~93 GB/s. LLAMA_KV_INTERLEAVE=1:
  # mbind(MPOL_INTERLEAVE) of the "kv cache" buffers before the clear. (1) FA / GET_ROWS / LI lines of the op profile at d4096,
  # 0 / 1; (2) tg64 at d4096 and d8192 x2, 0 / 1; (3) tg64 d0 0 / 1 (no regression)                                         ~30 min
  for x in 0 1; do echo "== op profile tg64 d4096 LLAMA_KV_INTERLEAVE=$x"
    LLAMA_KV_INTERLEAVE=$x GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 0 -n 64 -d 4096 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j] ~ /graph wall:|FLASH_ATTN|LIGHTNING|GET_ROWS\[f16|TOP_K/ && L[j] !~ /,pp\]/ || L[j] ~ /FLASH_ATTN/) print L[j]}' | cut -c1-170; done
  tg() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1500 $BENCH -p 0 -n 64 -r 3 "$@" -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  for d in 4096 8192; do echo "== tg64 d$d"; for r in 1 2; do for x in 0 1; do printf "   LLAMA_KV_INTERLEAVE=%s   " $x; tg LLAMA_KV_INTERLEAVE=$x -d $d; done; done; done
  echo "== tg64 d0"; for x in 0 1; do printf "   LLAMA_KV_INTERLEAVE=%s   " $x; tg LLAMA_KV_INTERLEAVE=$x; done ;;
dsY0)
  # dsXZ: GGML_TOPK_RADIX rejected (TOP_K 29.7 vs 27.2 us, KLD 0.002: ties differ). Depth budget: the decode graph p50 is 13.9 ms
  # at d4096 vs ~10.2 at d0, and LI + TOP_K + TOP_K_MASK explain ~0.6 ms of the 3.7. (1) full op profile (top 30) d0 and d4096;
  # (2) timeline (tl-analyze tl: by op, useful / imbalance / sync) of one decode graph at d4096                            ~15 min
  for d in 0 4096; do echo "== op profile tg64 d$d (top 30)"
    GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 0 -n 64 -d $d -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); k=0; for(j=1;j<=c;j++) if(L[j] ~ /GGML_OP_PROF \(|graph wall:|op\[type/ || (L[j] ~ /,tg\]/ && k++ < 30)) print L[j]}' | cut -c1-170; done
  D=/tmp/dsy0-$$; mkdir -p $D
  GGML_TL=40 GGML_TL_FILE=$D/tl.csv GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 0 -n 48 -d 4096 -r 1 > /dev/null 2>&1
  echo "== timeline of one decode graph at d4096"; python3 a64fx/tools/tl-analyze.py tl $D/tl.csv 2>&1 | head -n 40 | sed 's/^/   /'; rm -rf $D ;;
dsXZ)
  # dsXY accepted GGML_HC_RED_CMG (default on: reduce 5.8 -> 3.3 us, M1 22.0 -> 20.4, hashes equal, test-ffnhalf 0 FAIL).
  # Decode at depth: TOP_K took ~27 us per call (k = 2048 of 4096 pooled scores: the threshold path needs k <= n/4, so
  # nth_element on one thread). GGML_TOPK_RADIX=1: byte-wise radix select of the k-th key, then two emitting passes (same set,
  # ties in index order; test-topk OK on the emulator). (1) test-topk 0 / 1; (2) KLD -c 4096 -ub 1024 RADIX=1 vs 0 (the radix
  # path also serves prefill rows with Nkv < 8192); (3) TOP_K op-profile lines tg64 d4096 0 / 1; (4) tg64 at d4096 and d8192
  # x2 0 / 1; (5) pp4096 0 / 1                                                                                            ~35 min
  for r in 0 1; do printf "== test-topk GGML_TOPK_RADIX=$r: "; GGML_TOPK_RADIX=$r timeout -s KILL 300 $B/test-topk 2>&1 | grep -E "HASH|ALL OK|FAILED|FAIL " | tr '\n' ' '; echo; done
  D=/tmp/dsxz-$$; mkdir -p $D; cat README.md docs/*.md docs/*/*.md 2>/dev/null | head -c 600000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 4096 -b 4096 -ub 1024 --chunks 4"
  out=$(mktemp); env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 1500 $PP --kl-divergence-base $D/base.kld > $out 2>&1
  grep -E "Final estimate" $out | sed 's/.*Final/== base (RADIX 0, c 4096): Final/'; rm -f $out
  out=$(mktemp); env GGML_TOPK_RADIX=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 1500 $PP --kl-divergence-base $D/base.kld --kl-divergence > $out 2>&1
  echo "-- GGML_TOPK_RADIX=1"; grep -E "Mean +KLD|Maximum KLD|Same top p" $out | sed 's/  */ /g; s/^/     /'; grep -qE "Mean +KLD" $out || tail -n 6 $out | sed 's/^/     /'; rm -f $out; rm -rf $D
  for r in 0 1; do echo "== op profile tg64 d4096 GGML_TOPK_RADIX=$r (TOP_K / LI / TOP_K_MASK lines)"
    GGML_TOPK_RADIX=$r GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 0 -n 64 -d 4096 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j] ~ /graph wall:|TOP_K|LIGHTNING/) print L[j]}' | cut -c1-170; done
  tg() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1500 $BENCH -p 0 -n 64 -r 3 "$@" -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  for d in 4096 8192; do echo "== tg64 d$d"; for r in 1 2; do for x in 0 1; do printf "   GGML_TOPK_RADIX=%s   " $x; tg GGML_TOPK_RADIX=$x -d $d; done; done; done
  echo "== pp4096 -ub 1024"; for x in 0 1; do printf "   GGML_TOPK_RADIX=%s   " $x; env GGML_TOPK_RADIX=$x GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 4096 -b 4096 -ub 1024 -n 0 -r 2 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"; done ;;
dsXY)
  # dsXX: UP_LOCAL rejected (tg equal). Next: hc reduce + silu (~5.9 us per mix: every thread reduces all 17 down tiles from ~51
  # partial lines written by other CMGs). GGML_HC_RED_CMG=1: the CMG's threads split the tiles, reduce once into a CMG-shared lo
  # vector, CMG sync. (1) test-hcmix hash 0 / 1 (must match); test-ffnhalf 1 (FAIL count + summary); (2) hc lines + M1 + p50 0 / 1;
  # (3) tg64 d0 x2 0 / 1                                                                                                 ~15 min
  for e in GGML_X=0 GGML_HC_RED_CMG=1; do printf "== test-hcmix ${e/GGML_X=0/defaults}: "; env $e GGML_SDOT_Q4=1 timeout -s KILL 600 $B/test-hcmix 2>&1 | grep -E "HASH|FAIL|ALL OK" | tr '\n' ' '; echo; done
  out=$(GGML_HC_RED_CMG=1 GGML_SDOT_Q4=1 timeout -s KILL 600 $B/test-ffnhalf 2>&1); echo "== test-ffnhalf GGML_HC_RED_CMG=1: $(echo "$out" | grep -c FAIL) FAIL lines, $(echo "$out" | grep -c ' OK') OK lines; $(echo "$out" | grep -E 'ALL OK|SOME FAIL' | head -n 1)"
  echo "$out" | grep FAIL | head -n 3 | cut -c1-170 | sed 's/^/   /'
  for e in GGML_X=0 GGML_HC_RED_CMG=1; do echo "== engine phases tg128 d256 ${e/GGML_X=0/defaults}"
    env $e GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 1 2>&1 | grep -E "hc:|M1:|per call \(thread 0" | sed 's/^/   /'; done
  tg() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 900 $BENCH -p 0 -n 64 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d0"; for r in 1 2; do for e in GGML_X=0 GGML_HC_RED_CMG=1; do printf "   %-20s " "${e/GGML_X=0/defaults}"; tg $e; done; done ;;
dsXX)
  # dsXW: GGML_HC_UP_LOCAL up 11.1 -> 8.8 us, M1 22.6 -> 21.3, tg 95.2/95.3 vs 94.9/92.9, test-hcmix hashes equal, but test-ffnhalf
  # FAILED (T=2 batched vs per-token, rel_rms 0.68): the per-thread copy was keyed by the tensor address only; the test rebuilds
  # weights at the same addresses. Now checked against a source sample each call. (1) test-ffnhalf defaults / UP_LOCAL=1 (full
  # output lines); test-hcmix hash; (2) tg64 d0 x2 defaults / UP_LOCAL=1                                                   ~15 min
  for e in GGML_X=0 GGML_HC_UP_LOCAL=1; do echo "== test-ffnhalf ${e/GGML_X=0/defaults}"; env $e GGML_SDOT_Q4=1 timeout -s KILL 600 $B/test-ffnhalf 2>&1 | grep -E "FAIL|ALL OK|rel_rms" | head -n 8 | cut -c1-170 | sed 's/^/   /'; done
  printf "== test-hcmix GGML_HC_UP_LOCAL=1: "; GGML_HC_UP_LOCAL=1 GGML_SDOT_Q4=1 timeout -s KILL 600 $B/test-hcmix 2>&1 | grep -E "HASH|FAIL|ALL OK" | tr '\n' ' '; echo
  tg() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 900 $BENCH -p 0 -n 64 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d0"; for r in 1 2; do for e in GGML_X=0 GGML_HC_UP_LOCAL=1; do printf "   %-20s " "${e/GGML_X=0/defaults}"; tg $e; done; done ;;
dsXW)
  # dsXV accepted GGML_HC_XQ_CMG (now default: rms+prep 15.2 -> 9.8 us, M1 24.3 -> 21.2, tg 94.5/94.1 vs 91.7/92.7, hashes equal).
  # Next: hc up (~11 us): each thread's ~11 W_up tiles of 2 KB at stride TS (short cold streams). GGML_HC_UP_LOCAL=1: a private
  # contiguous copy of exactly those tiles per thread (same values). (1) test-hcmix hash 0 / 1, test-ffnhalf 1; (2) hc lines + M1 +
  # p50 for 0 / 1; (3) tg64 d0 x2 0 / 1                                                                                 ~15 min
  for e in GGML_X=0 GGML_HC_UP_LOCAL=1; do printf "== test-hcmix ${e/GGML_X=0/defaults}: "; env $e GGML_SDOT_Q4=1 timeout -s KILL 600 $B/test-hcmix 2>&1 | grep -E "HASH|FAIL|ALL OK" | tr '\n' ' '; echo; done
  printf "== test-ffnhalf GGML_HC_UP_LOCAL=1: "; GGML_HC_UP_LOCAL=1 GGML_SDOT_Q4=1 timeout -s KILL 600 $B/test-ffnhalf 2>&1 | grep -E "FAIL|ALL OK" | head -n 3 | tr '\n' ' '; echo
  for e in GGML_X=0 GGML_HC_UP_LOCAL=1; do echo "== engine phases tg128 d256 ${e/GGML_X=0/defaults}"
    env $e GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 1 2>&1 | grep -E "hc:|M1:|per call \(thread 0" | sed 's/^/   /'; done
  tg() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 900 $BENCH -p 0 -n 64 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d0"; for r in 1 2; do for e in GGML_X=0 GGML_HC_UP_LOCAL=1; do printf "   %-20s " "${e/GGML_X=0/defaults}"; tg $e; done; done ;;
dsXV)
  # dsXU: GGML_HC_GW_COPY rejected (hash equal; M1 24.3 -> 27.0, tg 91.1/90.8 vs 92.4/91.0). Thread 0's prep is xn 1.6 + quantize
  # 3.7 us, the mean thread's ~11: each of the 256 x blocks is quantized by ~17 threads (one per down/inject tile row).
  # GGML_HC_XQ_CMG=1: each CMG quantizes the 256 blocks once (shared records) + CMG sync. (1) test-hcmix hash 0 / 1 (must match);
  # test-ffnhalf XQ_CMG=1; (2) PREP_PROF=1 hc lines + M1 + p50, 0 / 1; (3) tg64 d0 x2 0 / 1                                ~15 min
  for e in GGML_X=0 GGML_HC_XQ_CMG=1; do printf "== test-hcmix ${e/GGML_X=0/defaults}: "; env $e GGML_SDOT_Q4=1 timeout -s KILL 600 $B/test-hcmix 2>&1 | grep -E "HASH|FAIL|ALL OK" | tr '\n' ' '; echo; done
  printf "== test-ffnhalf GGML_HC_XQ_CMG=1: "; GGML_HC_XQ_CMG=1 GGML_SDOT_Q4=1 timeout -s KILL 600 $B/test-ffnhalf 2>&1 | grep -E "FAIL|ALL OK" | head -n 3 | tr '\n' ' '; echo
  for e in GGML_X=0 GGML_HC_XQ_CMG=1; do echo "== engine phases tg128 d256 GGML_HC_PREP_PROF=1 ${e/GGML_X=0/}"
    env $e GGML_HC_PREP_PROF=1 GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 1 2>&1 | grep -E "hc:|M1:|per call \(thread 0" | sed 's/^/   /'; done
  tg() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 900 $BENCH -p 0 -n 64 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d0"; for r in 1 2; do for e in GGML_X=0 GGML_HC_XQ_CMG=1; do printf "   %-20s " "${e/GGML_X=0/defaults}"; tg $e; done; done ;;
dsXU)
  # dsXT: of hc down/inject's 15.4 us, prep (xn = x * inv * gw + records) is 10.3 and the weight kernel 5.1. x is hot (the rms pass
  # read it); gw (hc norm weight, f32 host tensor, 32 KB per layer) is cold every token. GGML_HC_GW_COPY=1: per-thread local copy of
  # its gw slice; GGML_HC_PREP_PROF=2: thread 0's xn vs quantize time. (1) test-hcmix hash defaults / GW_COPY=1 (must match);
  # (2) PREP_PROF=2 x GW_COPY 0/1 + hc / M1 / p50 lines; (3) tg64 d0 x2 defaults vs GW_COPY=1                             ~15 min
  for e in GGML_X=0 GGML_HC_GW_COPY=1; do printf "== test-hcmix ${e/GGML_X=0/defaults}: "; env $e GGML_SDOT_Q4=1 timeout -s KILL 600 $B/test-hcmix 2>&1 | grep -E "HASH|FAIL|ALL OK" | tr '\n' ' '; echo; done
  for e in GGML_X=0 GGML_HC_GW_COPY=1; do echo "== engine phases tg128 d256 GGML_HC_PREP_PROF=2 ${e/GGML_X=0/}"
    env $e GGML_HC_PREP_PROF=2 GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 1 2>&1 | grep -E "HC_PREP_PROF|hc:|M1:|per call \(thread 0" | sed 's/^/   /'; done
  tg() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 900 $BENCH -p 0 -n 64 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d0"; for r in 1 2; do for e in GGML_X=0 GGML_HC_GW_COPY=1; do printf "   %-20s " "${e/GGML_X=0/defaults}"; tg $e; done; done ;;
dsXT)
  # dsXS: GGML_HC_UPF cuts hc "up" 10.7 -> 6.2 us but issuing the requests costs 9 us (rms 3.7 -> 12.9): net 0; HC_NEXT_PF mixer M1
  # 24.5 -> 21.8, tg noise. Both stay off. Where do the hc mix's ~24 us go? (1) GGML_HC_PREP_PROF=1: prep (xn from x + records) moved
  # into the rms slot, so down/inject = the weight kernel alone; (2) test-hcmix T=1 timing in isolation (warm weights, one graph
  # launch included) for the decode shape                                                                                ~10 min
  for e in GGML_X=0 GGML_HC_PREP_PROF=1; do echo "== engine phases tg128 d256 ${e/GGML_X=0/defaults}"
    env $e GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 1 2>&1 | grep -E "hc:|M1:" | sed 's/^/   /'; done
  echo "== test-hcmix T=1 in isolation (48 threads)"; HCMIX_BENCH=4000 GGML_SDOT_Q4=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $B/test-hcmix 2>&1 | grep -E "HCMIX_BENCH|FAIL|ALL OK" | sed 's/^/   /' ;;
dsXS)
  # dsXR: BSTEAL 40/55/70/100 equivalent (p50 57.0-57.9 us; tg 93.2/93.0 at 40): default stays 40. Mixer half balanced across groups
  # (M3 28.2-28.9). Next: the hc mix, ~24 us in each of 80 engine nodes per token (~1.9 ms): 2.4 MB per mix at ~80-110 GB/s.
  # GGML_HC_UPF=1: prefetch this thread's down/inject range + up tiles at hc mix entry. (1) phase tables (hc lines + mixer M1 + p50)
  # defaults / UPF=1 / HC_NEXT_PF=1 / both; (2) tg64 d0 x2 defaults / UPF=1 / HC_NEXT_PF=1                               ~20 min
  for e in GGML_X=0 GGML_HC_UPF=1 GGML_HC_NEXT_PF=1 "GGML_HC_UPF=1 GGML_HC_NEXT_PF=1"; do echo "== engine phases tg128 d256 ${e/GGML_X=0/defaults}"
    env $e GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 1 2>&1 | grep -E "hc:|per call \(thread 0|M1:|M3/7: in_proj" | sed 's/^/   /'; done
  tg() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 900 $BENCH -p 0 -n 64 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d0"; for r in 1 2; do for e in GGML_X=0 GGML_HC_UPF=1 GGML_HC_NEXT_PF=1; do printf "   %-20s " "${e/GGML_X=0/defaults}"; tg $e; done; done ;;
dsXR)
  # dsXQ accepted GGML_MOE_BSTEAL=40 as default (p50 58.1 vs 61.5 us, tg 91.7/92.1 vs 90.0/91.6). (1) BSTEAL 40 / 55 / 70 / 100:
  # B lines + p50; (2) mixer half per-group table (GGML_MOE_PROF=2): is M3 in_proj/ssm_out (29 us) split as unevenly? (3) tg64 d0
  # x2 for 40 / 55 / 70                                                                                                   ~20 min
  for p in 40 55 70 100; do echo "== engine phases tg128 d256 GGML_MOE_BSTEAL=$p"
    GGML_MOE_BSTEAL=$p GGML_MOE_PROF=2 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 1 2>&1 | grep -E "B: routed|B: wait|per call \(thread 0|^mixer half|M[1-5]" | sed 's/^/   /' | { if [ $p = 40 ]; then cat; else grep -vE "M[1-5]|mixer"; fi; }; done
  tg() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 900 $BENCH -p 0 -n 64 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d0"; for r in 1 2; do for p in 40 55 70; do printf "   GGML_MOE_BSTEAL=%-4s " $p; tg GGML_MOE_BSTEAL=$p; done; done ;;
dsXQ)
  # dsXP: tiles 100% local, yet phase B per group 23.7 / 20.8 / 18.3 / 23.9 us (both runs), fast groups wait 11-14 us. New
  # GGML_MOE_BSTEAL=pct: the last pct% of each CMG's B items are a tail any CMG can take once its own work is done (same results).
  # (1) test-ffnhalf BSTEAL=25; (2) per-group phase B lines + per-call p50, BSTEAL 0 / 15 / 25 / 40; (3) tg64 d0 x2 0 / 25 / 40 ~20 min
  echo "== test-ffnhalf GGML_MOE_BSTEAL=25"; GGML_MOE_BSTEAL=25 GGML_SDOT_Q4=1 timeout -s KILL 600 $B/test-ffnhalf 2>&1 | grep -E "FAIL|ALL OK" | head -n 4 | sed 's/^/   /'
  for p in 0 15 25 40; do echo "== engine phases tg128 d256 GGML_MOE_BSTEAL=$p"
    GGML_MOE_BSTEAL=$p GGML_MOE_PROF=2 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 1 2>&1 | grep -E "B: routed|B: wait|C: down|per call \(thread 0" | sed 's/^/   /'; done
  tg() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 900 $BENCH -p 0 -n 64 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d0"; for r in 1 2; do for p in 0 25 40; do printf "   GGML_MOE_BSTEAL=%-4s " $p; tg GGML_MOE_BSTEAL=$p; done; done ;;
dsXP)
  # dsXO steady state: FFN half p50 61.7 us; phase B (routed gate/up, ~9.4 MB) mean 22.2 / min 17.5 / max 27.6, B wait_all 10.8;
  # group 3 (threads 36-47) is the slowest in B, B prefetch, C and hc up. ROUTER_PLACE stays on (off: p50 63.2, tg 92.1/91.4 vs
  # 92.2/92.0). (1) GGML_MOE_PROF=2 per-group phase means, two runs (is group 3 always slow?); (2) GGML_SDOT_NUMA_CHECK=1 tile
  # bytes by group and node; (3) numastat / free memory per node (is node 3 full, pages elsewhere?)                       ~10 min
  numactl -H 2>/dev/null | grep -E "free|size" | sed 's/^/   /'
  for r in 1 2; do echo "== engine phases per group, run $r (tg128 d256)"
    GGML_MOE_PROF=2 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 1 2>&1 | grep -E "groups:|per call \(thread 0" | head -n 18 | sed 's/^/   /'; done
  echo "== SDOT tile placement"; GGML_SDOT_NUMA_CHECK=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 8 -r 1 2>&1 | grep -E "SDOT_NUMA" | head -n 10 | sed 's/^/   /' ;;
dsXO)
  # dsXN: GGML_MOE_ROUTER_COPY / ROUTER_PLACE=0 cut the phase-A means (A2 13.8 -> 7.1 / 5.4 us) but not the per-call p50 (59.9 ->
  # 62.7 / 62.1) nor tg: the means were inflated by the first token's calls (p99 2.2 ms with the one-time router page moves; 88 us
  # with ROUTER_PLACE=0). GGML_MOE_PROF_SKIP (default 400 calls per thread) now drops warm-up calls. Steady-state engine tables
  # (FFN half + mixer half) for defaults / ROUTER_PLACE=0 / ROUTER_COPY=1; tg64 d0 x2 defaults vs ROUTER_PLACE=0           ~15 min
  for e in GGML_X=0 GGML_MOE_ROUTER_PLACE=0 GGML_MOE_ROUTER_COPY=1; do echo "== steady-state engine phases tg128 d256 ${e/GGML_X=0/defaults}"
    env $e GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 1 2>&1 | grep -E "^persistent|^  |^mixer half" | grep -v "calls over" | head -n 34 | sed 's/^/   /'; done
  tg() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 900 $BENCH -p 0 -n 64 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d0"; for r in 1 2; do for e in GGML_X=0 GGML_MOE_ROUTER_PLACE=0; do printf "   %-24s " "${e/GGML_X=0/defaults}"; tg $e; done; done ;;
dsXN)
  # dsXM: GGML_MOE_A_RW rejected (A2 mean 14.8 us at every weight; p50 60.8 -> 69.3; tg 91.6/91.9 -> 88.9-90.8): the router rows
  # do not speed up per thread with fewer rows. 2 MB in ~25 us = ~85 GB/s aggregate, the one-node rate in bench-numa (93.7 GB/s):
  # the f32 router pages likely sit on one node (move_pages unchecked; file-backed?). GGML_MOE_ROUTER_COPY=1: each thread's rows
  # copied once into its own first-touched memory (same values). (1) test-ffnhalf COPY 1; (2) phase A lines COPY 0 / 1 and
  # GGML_MOE_ROUTER_PLACE=0; (3) tg64 d0 x2 COPY 0 / 1                                                                    ~15 min
  echo "== test-ffnhalf GGML_MOE_ROUTER_COPY=1"; GGML_MOE_ROUTER_COPY=1 GGML_SDOT_Q4=1 timeout -s KILL 600 $B/test-ffnhalf 2>&1 | grep -E "FAIL|ALL OK" | head -n 4 | sed 's/^/   /'
  for e in GGML_X=0 GGML_MOE_ROUTER_COPY=1 GGML_MOE_ROUTER_PLACE=0; do echo "== engine phases tg96 d256 ${e/GGML_X=0/defaults}"
    env $e GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 2>&1 | grep -E "quant x|A2:|A: wait|A1:|routing|B: routed|B: wait|per call \(thread 0" | head -n 8 | sed 's/^/   /'; done
  tg() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 900 $BENCH -p 0 -n 64 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d0"; for r in 1 2; do for e in GGML_X=0 GGML_MOE_ROUTER_COPY=1; do printf "   %-24s " "${e/GGML_X=0/defaults}"; tg $e; done; done ;;
dsXM)
  # dsXL: FFN half phase A (router rows f32 + shared gate/up tiles, split by bytes) is the critical path: router threads ~25 us
  # (dot_f32 ~3-5 GB/s per thread), shared-tile threads ~2 us, A: wait_all mean 21.6. GGML_MOE_A_RW=w weights router bytes w x
  # in the split (same results: only who computes which row changes). (1) test-ffnhalf A_RW 1 / 4; (2) phase A lines and per-call
  # p50 for A_RW 1/2/3/4/6 (tg96 d256); (3) tg64 d0 x2 for A_RW 1/3/4/6                                                ~25 min
  for w in 1 4; do echo "== test-ffnhalf GGML_MOE_A_RW=$w"; GGML_MOE_A_RW=$w GGML_SDOT_Q4=1 timeout -s KILL 600 $B/test-ffnhalf 2>&1 | grep -E "FAIL|ALL OK|max|HASH" | head -n 6 | sed 's/^/   /'; done
  for w in 1 2 3 4 6; do echo "== engine phases tg96 d256 GGML_MOE_A_RW=$w"
    GGML_MOE_A_RW=$w GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 2>&1 | grep -E "quant x|A2:|A: wait|A1:|routing|B: routed|per call \(thread 0" | head -n 8 | sed 's/^/   /'; done
  tg() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 900 $BENCH -p 0 -n 64 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d0"; for r in 1 2; do for w in 1 3 4 6; do printf "   GGML_MOE_A_RW=%-6s " $w; tg GGML_MOE_A_RW=$w; done; done ;;
dsXL)
  # dsXK decode budget (one graph 10.2 ms): 80 engine nodes 6.39 ms (useful 6.03), LM head 0.69 (912 GB/s floor 0.62), dense
  # matvecs ~0.7, attention ~0.6, tiny chains ~0.5, sync 0.83. Per-token weight bytes ~1.4 GB (~1.5 ms at 900 GB/s): the engines
  # are latency/sync bound. GGML_BATCH now default 0. (1) engine phase table (FFN half + mixer half, GGML_MOE_PROF=1, full,
  # incl. per-call distribution); (2) the same with GGML_HC_NEXT_PF=1; (3) tg64 d0 x2 new defaults vs GGML_HC_NEXT_PF=1     ~15 min
  for e in GGML_X=0 GGML_HC_NEXT_PF=1; do echo "== engine phases tg96 d256 ${e/GGML_X=0/defaults}"
    env $e GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 2>&1 | grep -E "^persistent|^  |^mixer half|^M[0-9]" | head -n 60 | sed 's/^/   /'; done
  tg() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 900 $BENCH -p 0 -n 64 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d0"; for r in 1 2; do for e in GGML_X=0 GGML_HC_NEXT_PF=1; do printf "   %-20s " "${e/GGML_X=0/defaults}"; tg $e; done; done ;;
dsXK)
  # decode budget after dsXJ (the k_proj "penalty" was batch attribution: alone 7.6 us). (1) the full decode op profile (top 30,
  # GGML_BATCH=0 so every node has its own line) + opsum; (2) timeline summary of one decode graph (useful / imbalance / sync, by
  # op, thread 0 split); (3) LM head roofline: bench-numa at 398 / 540 MB (q6_K size vs the int8 tiles read now) vs the model's
  # 685-690 us; (4) tg64 d0 GGML_BATCH 1 / 0 x3 (dsXJ: 92.6/92.1 vs 93.6/93.4)                                         ~20 min
  echo "== op profile tg64 d0 GGML_BATCH=0 (top 30)"
  out=/tmp/dsxk-$$.txt; GGML_BATCH=0 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 600 $BENCH -p 0 -n 64 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' > $out
  head -n 34 $out | cut -c1-170; python3 a64fx/tools/opsum.py 830 < $out 2>/dev/null | head -n 6 | sed 's/^/   /'; rm -f $out
  D=/tmp/dsxk-$$; mkdir -p $D
  GGML_TL=40 GGML_TL_FILE=$D/tl.csv GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 48 -r 1 > /dev/null 2>&1
  echo "== timeline of one decode graph"; python3 a64fx/tools/tl-analyze.py tl $D/tl.csv 2>&1 | head -n 48 | sed 's/^/   /'; rm -rf $D
  echo "== bench-numa 398 / 540 MB (LM head stream)"; BENCH_NUMA_SIZES=398,540 timeout -s KILL 600 $B/bench-numa 2>&1 | sed 's/^/   /'
  tg() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 900 $BENCH -p 0 -n 64 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d0"; for r in 1 2 3; do for e in GGML_BATCH=1 GGML_BATCH=0; do printf "   %-14s " $e; tg $e; done; done ;;
dsXJ)
  # dsXI: every producer thread spends ~4 us in the post-engine k_proj stream-K, yet thread 0 waits 37 us for their heads.
  # Suspect: k_proj sits in a decode batch (GGML_BATCH: independent matmuls run without barriers) whose time the timeline and
  # the op profile charge to the batch's first node; thread 0 waits for threads still in an earlier member. (1) the batch plan
  # (GGML_FUSE_DEBUG=1) lines with indexer_k_raw; (2) op profile of decode with GGML_BATCH=0 (every matvec on its own) bf16 and
  # q4_g64 T=1 lines; (3) tg64 d0 GGML_BATCH 1 / 0                                                                        ~10 min
  echo "== batch plan (decode graph)"; GGML_FUSE_DEBUG=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 300 $BENCH -p 0 -n 4 -r 1 2>&1 >/dev/null | grep -E "batch plan|batch at" | head -n 14 | cut -c1-230 | sed 's/^/   /'
  for b in 1 0; do echo "== op profile tg64 d0 GGML_BATCH=$b (MUL_MAT T=1 lines)"
    GGML_BATCH=$b GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 600 $BENCH -p 0 -n 64 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j] ~ /graph wall:/ || (L[j] ~ /^MUL_MAT/ && L[j] ~ /tg\]/)) print L[j]}' | cut -c1-170; done
  tg() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 900 $BENCH -p 0 -n 64 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d0"; for e in GGML_BATCH=1 GGML_BATCH=0 GGML_BATCH=1 GGML_BATCH=0; do printf "   %-14s " $e; tg $e; done ;;
dsXI)
  # dsXH: thread 0 of the post-engine k_proj waits 37-42 us for partial sums while the mean thread total is ~9-12 us: a few
  # producer threads are slow. Per-thread quantize / total (8 slowest) of the stream-K T=1 path, defaults vs
  # GGML_HC_OUT_CLEAN=2 vs GGML_SDOT_XPF=1 (is the slow part reading the engine's freshly written output?)               ~8 min
  for e in GGML_X=0 GGML_HC_OUT_CLEAN=2 GGML_SDOT_XPF=1 GGML_HC_OUT_CLEAN=1; do echo "== GGML_PK_PROF=1 tg48 d0 ${e/GGML_X=0/defaults}"
    env $e GGML_PK_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 48 -r 1 2>&1 >/dev/null | grep -E -A1 "M=128 +stream-K|M=512 +stream-K" | sed 's/^/   /'; done ;;
dsXH)
  # dsXG: the ~40 us follows the position: whichever indexer matvec runs first after the attention hc_mix_engine node pays it
  # (q_proj first: 44-56 us, k_proj then fast). GGML_HC_NEXT_PF is off by default, so not that. (1) GGML_PK_PROF=1 stream-K
  # phase split (thread 0 quantize / head waits / kernel, mean thread total) per shape, QFIRST 0 / 1; (2) timeline: every node
  # right after a CUSTOM (engine) node, its op and span vs the same op elsewhere                                        ~12 min
  for qf in 0 1; do echo "== GGML_PK_PROF=1 tg48 d0 LLAMA_IDX_QFIRST=$qf (stream-K T=1 lines)"
    LLAMA_IDX_QFIRST=$qf GGML_PK_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 48 -r 1 2>&1 >/dev/null | grep -E "stream-K" | sed 's/^/   /'; done
  D=/tmp/dsxh-$$; mkdir -p $D
  GGML_TL=40 GGML_TL_FILE=$D/tl.csv GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 48 -r 1 > /dev/null 2>&1
  echo "== timeline: nodes right after a CUSTOM node vs the same op elsewhere (span us, mean)"
  python3 - $D/tl.csv <<'PY'
import csv, sys
from collections import defaultdict
rows = list(csv.DictReader(l for l in open(sys.argv[1]) if not l.startswith('#')))
nodes = defaultdict(list)
for r in rows: nodes[int(r['node'])].append(r)
order = sorted(nodes, key=lambda n: max(float(r['t2_us']) for r in nodes[n]))
end = {n: max(float(r['t2_us']) for r in nodes[n]) for n in order}
def key(n):
    r0 = nodes[n][0]; return r0['op'] + ('[' + r0['src0type'] + ' M=' + r0['ne0'] + ']' if r0['op'].startswith('MUL_MAT') else '')
after = defaultdict(list); other = defaultdict(list); prevname = defaultdict(set)
for i in range(1, len(order)):
    n, p = order[i], order[i - 1]
    sp = end[n] - end[p]
    if nodes[p][0]['op'] == 'CUSTOM': after[key(n)].append(sp); prevname[key(n)].add(nodes[p][0]['name'].rsplit('-', 1)[0])
    else: other[key(n)].append(sp)
print('   %-34s %6s %9s   %6s %9s   previous engine nodes' % ('op', 'n_aft', 'span_aft', 'n_oth', 'span_oth'))
for k in sorted(after, key=lambda k: -sum(after[k])):
    a = after[k]; o = other.get(k, [])
    print('   %-34s %6d %9.1f   %6d %9s   %s' % (k, len(a), sum(a) / len(a), len(o), ('%.1f' % (sum(o) / len(o))) if o else '-', ','.join(sorted(prevname[k]))[:60]))
PY
  rm -rf $D ;;
dsXG)
  # dsXF: XPF / HC_OUT_CLEAN do not touch it (k_proj 39-40 us in every arm): not remote dirty input lines. Does the cost follow
  # the position (first matvec after the attention hc mix engine)? LLAMA_IDX_QFIRST=1 runs the indexer q_proj first. Timeline
  # around the bf16 matvecs and the next node after hc_mix_engine, both orders; SDOT conversion count; tg64 d0 0 / 1      ~12 min
  D=/tmp/dsxg-$$; mkdir -p $D
  for qf in 0 1; do echo "== LLAMA_IDX_QFIRST=$qf"
    LLAMA_IDX_QFIRST=$qf GGML_SDOT_STATS=1 GGML_TL=40 GGML_TL_FILE=$D/tl$qf.csv GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 48 -r 1 > /dev/null 2>$D/err$qf
    grep -E "SDOT_STATS" $D/err$qf | sed 's/^/   /'
    python3 a64fx/tools/tl-analyze.py around $D/tl$qf.csv "MUL_MAT[bf16]" 2>&1 | grep -E "^-- |prev-1|arrival|== mean" | head -n 12 | sed 's/^/   /'
    echo "   -- the node after each hc_mix_engine:"; python3 - $D/tl$qf.csv <<'PY'
import csv, sys
from collections import defaultdict
rows = list(csv.DictReader(l for l in open(sys.argv[1]) if not l.startswith('#')))
nodes = defaultdict(list)
for r in rows: nodes[int(r['node'])].append(r)
order = sorted(nodes, key=lambda n: max(float(r['t2_us']) for r in nodes[n]))
end = {n: max(float(r['t2_us']) for r in nodes[n]) for n in order}
for i, n in enumerate(order[:-1]):
    if 'hc_mix_engine' in nodes[n][0]['name']:
        m = order[i + 1]; r0 = nodes[m][0]
        w = sorted(float(r['t1_us']) - float(r['t0_us']) for r in nodes[m])
        print('      %-14s %-30s %sx%s  span %.1f us  work med %.1f max %.1f' % (r0['op'] + ('[' + r0['src0type'] + ']' if r0['op'].startswith('MUL_MAT') else ''), r0['name'][:30], r0['ne0'], r0['ne1'], end[m] - end[n], w[len(w)//2], w[-1]))
PY
  done
  rm -rf $D
  tg() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 900 $BENCH -p 0 -n 64 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d0"; for e in GGML_X=0 LLAMA_IDX_QFIRST=1 GGML_X=0 LLAMA_IDX_QFIRST=1; do printf "   %-22s " "${e/GGML_X=0/defaults}"; tg $e; done ;;
dsXF)
  # dsXE: every thread spends ~40 us in the indexer k_proj (arrival skew < 4 us; tile path the same), the first reader of the
  # attention layer's hc mix output; q_proj reads it next at 7 us. Remote dirty lines (each CMG's 2 KB slice in its L2)? A/B:
  # GGML_SDOT_XPF=1 (matvec prefetches its whole input first), GGML_HC_OUT_CLEAN=1/2 (writer dc cvac / civac). tg64 d0, two
  # rounds; then op profiles (bf16 + CUSTOM lines) defaults / XPF / CLEAN=1                                              ~20 min
  tg() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 900 $BENCH -p 0 -n 64 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d0"
  for r in 1 2; do for e in GGML_X=0 GGML_SDOT_XPF=1 GGML_HC_OUT_CLEAN=1 GGML_HC_OUT_CLEAN=2 "GGML_SDOT_XPF=1 GGML_HC_OUT_CLEAN=1"; do printf "   %-40s " "${e/GGML_X=0/defaults}"; tg $e; done; done
  for e in GGML_X=0 GGML_SDOT_XPF=1 GGML_HC_OUT_CLEAN=1; do echo "== op profile tg64 d0 ${e/GGML_X=0/defaults} (bf16 / CUSTOM lines)"
    env $e GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 600 $BENCH -p 0 -n 64 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j] ~ /graph wall:/ || ((L[j] ~ /bf16|CUSTOM/) && L[j] ~ /tg\]/)) print L[j]}' | cut -c1-170; done ;;
dsXE)
  # dsXD: in isolation (bench-mm, cold, launch included) every small matvec costs 36-41 us; in the model q_proj (2 MB) takes 9 us
  # but k_proj (0.5 MB, same input, just before it) 40 us: context. (1) timeline of one decode graph (GGML_TL), the nodes around
  # the bf16 matvecs: previous nodes, thread arrival skew, work spread; (2) tg64 d0 with GGML_SDOT_SK_MIN=0 / 256 (k_proj on
  # the tile path) and its decode op profile bf16 lines                                                                    ~12 min
  D=/tmp/dsxe-$$; mkdir -p $D
  GGML_TL=40 GGML_TL_FILE=$D/tl.csv GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 48 -r 1 > /dev/null 2>$D/err; grep "GGML_TL" $D/err | head -n 1 | sed 's/^/   /'
  echo "== timeline around MUL_MAT[bf16]"; python3 a64fx/tools/tl-analyze.py around $D/tl.csv "MUL_MAT[bf16]" 2>&1 | head -n 40 | sed 's/^/   /'
  echo "== timeline around q4_g64 K=2048 M=512 matvecs (attn k/v) for comparison"; python3 a64fx/tools/tl-analyze.py around $D/tl.csv "MUL_MAT[q4_g64] " 2>&1 | tail -n 1 | sed 's/^/   /'
  rm -rf $D
  tg() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 900 $BENCH -p 0 -n 64 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d0"; for e in GGML_X=0 GGML_SDOT_SK_MIN=256 GGML_X=0 GGML_SDOT_SK_MIN=256; do printf "   %-22s " "${e/GGML_X=0/defaults}"; tg $e; done
  echo "== op profile tg64 d0 GGML_SDOT_SK_MIN=256 (bf16 lines)"
  env GGML_SDOT_SK_MIN=256 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 600 $BENCH -p 0 -n 64 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j] ~ /per decode graph|bf16/ && L[j] ~ /tg\]|graph/) print L[j]}' | cut -c1-170 ;;
dsXD)
  # decode: the indexer k_proj (bf16 K=2048 M=128, converted to SDOT q8 tiles, 0.5 MB) takes ~41 us per call in the model at
  # T=1 (13 GB/s; 10 per token, ~0.4 ms of ~11 ms) but 9.7 us at T=2, and q_proj (M=512, 2 MB) 8.9 us. Kernel or context?
  # (1) bench-mm (cold, isolated) GGML_SPLITK 1 / 0; (2) tg64 and the bf16 / small dense lines of the decode op profile with
  # GGML_SPLITK 1 / 0 and GGML_SDOT_SKPFD=16                                                                               ~15 min
  for k in 1 0; do echo "== bench-mm GGML_SPLITK=$k"; GGML_SPLITK=$k GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $B/bench-mm 48 400 2>&1 | head -n 16 | sed 's/^/   /'; done
  tg() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 900 $BENCH -p 0 -n 64 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 d0"; for e in GGML_X=0 GGML_SPLITK=0 GGML_SDOT_SKPFD=16 GGML_X=0; do printf "   %-20s " "${e/GGML_X=0/defaults}"; tg $e; done
  for e in GGML_X=0 GGML_SPLITK=0; do echo "== op profile tg64 d0 ${e/GGML_X=0/defaults} (dense matvec lines, top 10)"
    env $e GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 600 $BENCH -p 0 -n 64 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); k=0; for(j=1;j<=c;j++) if(L[j] ~ /GGML_OP_PROF \(|per decode graph|op\[type/ || (L[j] ~ /^MUL_MAT\[/ && L[j] ~ /,tg\]/ && k++ < 10)) print L[j]}' | cut -c1-170; done ;;
dsXB)
  # dsWX/dsWY: FLASH_ATTN_EXT at Nkv 2048 takes 9.4 ms per call with LLAMA_N_RS_SEQ=1 vs 14.7 ms without (Nkv 1024 equal): does
  # rollback change the lightning-indexer mask beyond the first 1024 keys? c=512 KLD (dsWY) cannot see it. KLD at -c 4096
  # -ub 1024 (4 chunks) vs no rollback: RS1 new, RS1 old; then FA/LI lines of the op profile pp4096 unset vs RS1           ~30 min
  D=/tmp/dsxb-$$; mkdir -p $D; cat README.md docs/*.md docs/*/*.md 2>/dev/null | head -c 600000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 4096 -b 4096 -ub 1024 --chunks 4"
  out=$(mktemp); env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 1500 $PP --kl-divergence-base $D/base.kld > $out 2>&1
  grep -E "Final estimate" $out | sed 's/.*Final/== base (no rollback, c 4096): Final/'; grep -qE "Final estimate" $out || tail -n 6 $out | sed 's/^/   /'; rm -f $out
  for e in "LLAMA_N_RS_SEQ=1" "LLAMA_N_RS_SEQ=1 LLAMA_DCONV_RP=0 GGML_GDN_COLS_RP=0"; do
    out=$(mktemp); env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 1500 $PP --kl-divergence-base $D/base.kld --kl-divergence > $out 2>&1
    echo "-- $e"; grep -E "Mean +KLD|Maximum KLD|Same top p" $out | sed 's/  */ /g; s/^/     /'; grep -qE "Mean +KLD" $out || tail -n 6 $out | sed 's/^/     /'; rm -f $out; done
  rm -rf $D
  for e in GGML_X=0 LLAMA_N_RS_SEQ=1; do echo "== op profile pp4096 -ub 1024 ${e/GGML_X=0/unset} (FA / LI / TOP_K lines)"
    env $e GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 4096 -b 4096 -ub 1024 -n 0 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j] ~ /GGML_OP_PROF \(|FLASH_ATTN|LIGHTNING|TOP_K/) print L[j]}' | cut -c1-170; done ;;
dsXC)
  # dsWY: pp2048 with LLAMA_N_RS_SEQ=1 is 748 vs ~877 tok/s, but its op profile is not slower (compute 5272 + wait 479 vs
  # 5506 + 1272 ms): the loss is outside the graph? LLAMA_DECODE_PROF=2 (every ubatch: memory apply, graph build, sched alloc,
  # set inputs, compute) for pp2048 -ub 1024 r=3, unset vs RS1, and the pp numbers again                                   ~10 min
  for e in GGML_X=0 LLAMA_N_RS_SEQ=1 GGML_X=0 LLAMA_N_RS_SEQ=1; do echo "== ${e/GGML_X=0/unset}"
    env $e LLAMA_DECODE_PROF=2 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 2048 -b 2048 -ub 1024 -n 0 -r 3 -o jsonl 2>/tmp/dsxc-$$.err | python3 -c "import sys,json; [print('   %.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"
    grep "LLAMA_DECODE_PROF" /tmp/dsxc-$$.err | cut -c1-240 | sed 's/^/   /'; done; rm -f /tmp/dsxc-$$.err ;;
dsWY)
  # dsWX: rollback (LLAMA_N_RS_SEQ=1, set by server MTP) cut pp2048 890 -> 565 tok/s: the fused DCONV was off under replay
  # (concat + transpose CONT + SSM_CONV: 2.1 s vs 0.12 s) and the GDN replay op ran the row form (1.39 s vs 0.51 s). New:
  # LLAMA_DCONV_RP (DCONV_CAUSAL with the window gathered from [window | pending]) and GGML_GDN_COLS_RP (column form after the
  # pending tokens). (1) test-gdn (replay cases T 16/33/200 added); (2) pp2048 unset / RS1 new / RS1 old / unset; (3) KLD
  # -ub 512 vs unset: RS1 old, RS1 new; (4) op profile RS1 new (top 12)                                                   ~25 min
  echo "== test-gdn"; timeout -s KILL 600 $B/test-gdn 2>&1 | grep -E "replay|FAIL|ALL" | grep -vE "^GDN .*keep.* OK$" | tail -n 14 | sed 's/^/   /'
  pp() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 900 $BENCH -p 2048 -b 2048 -ub 1024 -n 0 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  OLD="LLAMA_N_RS_SEQ=1 LLAMA_DCONV_RP=0 GGML_GDN_COLS_RP=0"
  echo "== pp2048 -ub 1024"
  printf "   %-34s " unset; pp GGML_X=0
  printf "   %-34s " "RS_SEQ=1 new"; pp LLAMA_N_RS_SEQ=1
  printf "   %-34s " "RS_SEQ=1 DCONV_RP=1 COLS_RP=0"; pp LLAMA_N_RS_SEQ=1 GGML_GDN_COLS_RP=0
  printf "   %-34s " "RS_SEQ=1 DCONV_RP=0 COLS_RP=1"; pp LLAMA_N_RS_SEQ=1 LLAMA_DCONV_RP=0
  printf "   %-34s " "RS_SEQ=1 old"; pp $OLD
  printf "   %-34s " unset; pp GGML_X=0
  D=/tmp/dswy-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 --chunks 8"
  out=$(mktemp); env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld > $out 2>&1
  grep -E "Final estimate" $out | sed 's/.*Final/== base (no rollback): Final/'; rm -f $out
  for e in "$OLD" "LLAMA_N_RS_SEQ=1"; do
    out=$(mktemp); env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence > $out 2>&1
    echo "-- $e"; grep -E "Mean +KLD|Maximum KLD|Same top p" $out | sed 's/  */ /g; s/^/     /'; grep -qE "Mean +KLD" $out || tail -n 6 $out | sed 's/^/     /'; rm -f $out; done
  rm -rf $D
  echo "== op profile pp2048 -ub 1024 LLAMA_N_RS_SEQ=1 new (top 12)"
  env LLAMA_N_RS_SEQ=1 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 600 $BENCH -p 2048 -b 2048 -ub 1024 -n 0 -r 2 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); k=0; for(j=1;j<=c;j++) if(L[j] ~ /GGML_OP_PROF \(|op\[type/ || (L[j] ~ /,pp\]/ && k++ < 12)) print L[j]}' | cut -c1-170 ;;
dsWZ)
  # server MTP d1 after the rollback prefill fix (dsWY): no-spec vs MTP d1 new vs MTP d1 old paths (prompt ~490 vs ~830 before),
  # server-bench requests 2/4/5/6 and greedy reply overlap vs no-spec                                                     ~20 min
  [ -x $B/bin/llama-server ] || { echo "llama-server not built"; exit 0; }
  [ -n "$SD" ] || { echo "no node-local stage dir"; exit 0; }
  mkdir -p "$SD/full"; echo "== staging"; ML=$(stage_full "$M"); MTL=$(stage_full "$MT"); [ -n "$ML" ] && [ -n "$MTL" ] || { echo "model or drafter missing"; exit 0; }
  D=/tmp/dswz-$$; mkdir -p $D; head -c 8000 README.md > $D/p.txt
  srv() { local nm=$1 ev="$2"; shift 2; local port=$((18000 + RANDOM % 2000)); local log=$D/$nm.log
    (unset LLAMA_ARG_LOAD_MODE; exec env $ev GGML_SDOT_NUMA_MOVE=1 $B/bin/llama-server -m $ML $PIN -c 8192 -b 2048 -ub 1024 -bs --parallel 1 --host 127.0.0.1 --port $port "$@") > $log 2>&1 &
    local pid=$!
    python3 -c "
import time, urllib.request, sys
for i in range(900):
    try:
        if urllib.request.urlopen('http://127.0.0.1:$port/health', timeout=2).status == 200: sys.exit(0)
    except Exception: pass
    time.sleep(1)
sys.exit(1)" || { echo "== $nm: server did not come up"; tail -n 8 $log | sed 's/^/   /'; kill $pid 2>/dev/null; wait $pid 2>/dev/null; return; }
    echo "== server $nm ($ev $*)"
    timeout -s KILL 1200 python3 a64fx/tools/server-bench.py http://127.0.0.1:$port $D/p.txt 128 $D/$nm.json | grep -E "^   (2|4|5|6) "
    grep -iE "draft acceptance" $log | tail -n 2 | cut -c1-170 | sed 's/^/   log: /'
    kill $pid 2>/dev/null; wait $pid 2>/dev/null; }
  srv nospec GGML_X=0
  srv mtp-d1-new GGML_X=0 -md $MTL --spec-type draft-mtp --spec-draft-n-max 1
  srv mtp-d1-old "LLAMA_DCONV_RP=0 GGML_GDN_COLS_RP=0" -md $MTL --spec-type draft-mtp --spec-draft-n-max 1
  srv mtp-d2-new GGML_X=0 -md $MTL --spec-type draft-mtp --spec-draft-n-max 2
  echo "== greedy replies vs no-spec (chars in common, requests 2/4)"
  python3 - $D <<'PY'
import json, sys, glob
d = sys.argv[1]; ref = json.load(open(d + "/nospec.json"))
for f in sorted(glob.glob(d + "/mtp-*.json")):
    r = json.load(open(f)); out = []
    for i in (1, 3):
        a, b = ref[i]["text"], r[i]["text"]; n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]: n += 1
        out.append("%d/%d" % (n, len(a)))
    print("   %s: %s" % (f.split("/")[-1], " ".join(out)))
PY
  rm -rf $D ;;
dsXA)
  # dense q4_g64 prefill matmuls (kern_p, mul_mat_pk): K=2048 M=512 T=1024 runs at ~4.8 TOPS vs ~10 for M=12288 (dsWS/dsWX
  # profiles: 295 calls, 0.12 s per pp2048). GGML_PK_PROF=1 splits each call into thread 0's activation quantize, the barrier
  # wait and the tile compute (mean thread / thread 0), per (K, M) shape. pp2048 -ub 1024 and pp512 -ub 512                ~8 min
  for a in "-p 2048 -b 2048 -ub 1024" "-p 512 -b 512 -ub 512"; do echo "== GGML_PK_PROF=1 $a"
    env GGML_PK_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH $a -n 0 -r 1 2>&1 >/dev/null | grep -A40 "GGML_PK_PROF" | grep -E "GGML_PK_PROF|K=" | sed 's/^/   /'; done ;;
dsWX)
  # dsWW: a Q4_G64 drafter changes nothing (server MTP d1 prompt 493 vs 488 tok/s with Q4_0; no-spec 828): the prompt loss is
  # not the drafter's format. MTP also turns on recurrent-state rollback in the target (n_rs_seq > 0, rs_replay: the GDN layers
  # keep the last ubatch's inputs). Does that slow the target's prefill? llama-bench with LLAMA_N_RS_SEQ unset / 1 / 3:
  # pp2048 -ub 1024 r=3 and the op profile of the 1 run (top 20 pp lines)                                                  ~12 min
  pp() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 900 $BENCH -p 2048 -b 2048 -ub 1024 -n 0 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== pp2048 -ub 1024"
  for e in GGML_X=0 LLAMA_N_RS_SEQ=1 LLAMA_N_RS_SEQ=3 GGML_X=0; do printf "   %-18s " "${e/GGML_X=0/unset}"; pp $e; done
  for e in GGML_X=0 LLAMA_N_RS_SEQ=1; do echo "== op profile pp2048 -ub 1024 ${e/GGML_X=0/unset} (top 20)"
    env $e GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 600 $BENCH -p 2048 -b 2048 -ub 1024 -n 0 -r 2 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); k=0; for(j=1;j<=c;j++) if(L[j] ~ /GGML_OP_PROF \(|op\[type/ || (L[j] ~ /,pp\]/ && k++ < 20)) print L[j]}' | cut -c1-170; done ;;
dsWW)
  # dsWV: the model-shape test-mixer rp failure is old (identical with GGML_HC_MIX_NT 1 and 0; nth=1 only, one 4-token ubatch;
  # nth 12 / 48 pass). MTP costs prompt speed (server 2225-token prompt ~490 vs ~830 tok/s): the drafter's catch-up runs its MTP
  # block (attention + MoE) over every prompt token, and the drafter file is Q4_0 (no Q4_G64 SDOT prefill path?). (1) list the
  # drafters; make a Q4_G64 drafter (from a Q8_0/BF16 drafter if present, else requantize the Q4_0); (2) llama-server MTP d1
  # with the Q4_0 vs the Q4_G64 drafter: prompt and decode (server-bench requests 2/4/5), acceptance                      ~20 min
  ls -la $D/ 2>/dev/null | sed 's/^/   /'
  SRCD=$(ls $D/*mtp*Qwen4-35B-A3B*{BF16,F16,Q8_0,bf16,f16,q8_0}*.gguf 2>/dev/null | head -n1); RQ=""
  [ -n "$SRCD" ] || { SRCD=$MT; RQ=--allow-requantize; }
  MTG=$D/ggml-mtp-Qwen4-35B-A3B-Q4_G64.gguf
  if [ ! -s "$MTG" ]; then echo "== quantize $(basename $SRCD) -> Q4_G64 $RQ"; timeout -s KILL 900 $B/bin/llama-quantize $RQ "$SRCD" "$MTG" Q4_G64 48 2>&1 | tail -n 3 | sed 's/^/   /'; fi
  [ -s "$MTG" ] || { echo "no Q4_G64 drafter"; exit 0; }
  [ -x $B/bin/llama-server ] || { echo "llama-server not built"; exit 0; }
  [ -n "$SD" ] || { echo "no node-local stage dir"; exit 0; }
  mkdir -p "$SD/full"; echo "== staging"; ML=$(stage_full "$M"); M1=$(stage_full "$MT"); M2=$(stage_full "$MTG")
  DD=/tmp/dsww-$$; mkdir -p $DD; head -c 8000 README.md > $DD/p.txt
  srv() { local nm=$1; shift; local port=$((18000 + RANDOM % 2000)); local log=$DD/$nm.log
    (unset LLAMA_ARG_LOAD_MODE; exec env GGML_SDOT_NUMA_MOVE=1 $B/bin/llama-server -m $ML $PIN -c 8192 -b 2048 -ub 1024 -bs --parallel 1 --host 127.0.0.1 --port $port "$@") > $log 2>&1 &
    local pid=$!
    python3 -c "
import time, urllib.request, sys
for i in range(900):
    try:
        if urllib.request.urlopen('http://127.0.0.1:$port/health', timeout=2).status == 200: sys.exit(0)
    except Exception: pass
    time.sleep(1)
sys.exit(1)" || { echo "== $nm: server did not come up"; tail -n 8 $log | sed 's/^/   /'; kill $pid 2>/dev/null; wait $pid 2>/dev/null; return; }
    echo "== server $nm"
    timeout -s KILL 1200 python3 a64fx/tools/server-bench.py http://127.0.0.1:$port $DD/p.txt 128 $DD/$nm.json | grep -E "^   (2|4|5) "
    grep -iE "draft acceptance" $log | tail -n 2 | cut -c1-170 | sed 's/^/   log: /'
    kill $pid 2>/dev/null; wait $pid 2>/dev/null; }
  srv nospec
  srv mtp-d1-q4_0 -md $M1 --spec-type draft-mtp --spec-draft-n-max 1
  srv mtp-d1-q4_g64 -md $M2 --spec-type draft-mtp --spec-draft-n-max 1
  rm -rf $DD ;;
dsWV)
  # dsWT: test-mixer rp FAILED at the model shape on A64FX (worst 4.38e-04, nth=1) with GGML_HC_MIX_NT=1; the emulator passes
  # (1.6e-07, identical NT 1 / 0). Is it the NT change or older? test-mixer rp at the model shape NT 1 / 0, all ubatch lines;
  # the same with GGML_FFN_HALF_BATCH=0 and with MIXER_RP_SHAPE nth 1 / 12 / 48                                             ~8 min
  for nt in 1 0; do echo "== test-mixer rp, model shape, GGML_HC_MIX_NT=$nt"
    GGML_HC_MIX_NT=$nt GGML_SDOT_Q4=1 MIXER_RP=1 timeout -s KILL 900 $B/test-mixer 2>&1 | grep -E "ubatch|worst|FAIL|ALL OK" | head -40 | sed 's/^/   /'; done
  for nth in 1 12 48; do printf "== MIXER_RP_SHAPE 2048,16,32,%s NT=1 / NT=0: " $nth
    for nt in 1 0; do GGML_HC_MIX_NT=$nt GGML_SDOT_Q4=1 MIXER_RP=1 MIXER_RP_SHAPE=2048,16,32,$nth timeout -s KILL 600 $B/test-mixer 2>&1 | grep -oE "worst [0-9.e+-]+ (OK|FAIL)" | tr '\n' ' '; done; echo; done ;;
dsWT)
  # dsWS: 80 fused nodes x 131 us = 10.5 of 18.4 ms per MTP verify graph (T=2): ffn_half / mixer_rp / the attention hc node ran
  # hc_mix_core once per token, each with its own syncs. GGML_HC_MIX_NT=1 (default): one hc_mix_core_nt pass for the 2..4 tokens
  # (kern_kt reads the down/inject and up weights once, one sync); per token the same arithmetic (emulator: test-ffnhalf worst
  # errors identical on/off, bit-exact cases stay bit-exact). (1) test-ffnhalf / test-hcmix T=2..4 / test-mixer rp; (2)
  # speculative-simple MTP d1/d2/d3 (-bs, CODE prompt) NT 1 / 0 with LLAMA_SPEC_PROF; greedy text NT 1 vs 0; (3) tg128   ~20 min
  printf "== test-ffnhalf: "; GGML_SDOT_Q4=1 timeout -s KILL 900 $B/test-ffnhalf 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; echo
  printf "== test-hcmix T=2,3,4: "; GGML_SDOT_Q4=1 HCMIX_T=2,3,4 timeout -s KILL 900 $B/test-hcmix 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; echo
  printf "== test-mixer rp: "; GGML_SDOT_Q4=1 MIXER_RP=1 timeout -s KILL 900 $B/test-mixer 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; echo
  [ -n "$SD" ] || { echo "no node-local stage dir"; exit 0; }
  mkdir -p "$SD/full"; echo "== staging"; ML=$(stage_full "$M"); MTL=$(stage_full "$MT"); [ -n "$ML" ] && [ -n "$MTL" ] || { echo "missing"; exit 0; }
  D=/tmp/dswt-$$; mkdir -p $D
  for d in 1 2 3; do for nt in 1 0 1; do out=$D/o-$d-$nt.txt
    (unset LLAMA_ARG_LOAD_MODE; env GGML_HC_MIX_NT=$nt LLAMA_SPEC_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $S -m $ML $PIN -p "$(printf "$CODE")" -n 160 --temp 0 --top-k 1 -c 2048 -md $MTL --spec-type draft-mtp --spec-draft-n-max $d -bs > $out 2>&1)
    printf "   MTP d%s NT=%s  %s\n" $d $nt "$(grep -oE "speed: +[0-9.]+ t/s" $out | head -1)  $(grep -oE "target decode [0-9]+ us" $out | head -1)"
  done
    a=$(sed -n '/^```python/,$p' $D/o-$d-1.txt | head -c 600); b=$(sed -n '/^```python/,$p' $D/o-$d-0.txt | head -c 600)
    [ "$a" = "$b" ] && echo "   d$d: greedy text NT 1 == NT 0" || echo "   d$d: greedy text DIFFERS NT 1 vs 0"
  done
  rm -rf $D
  echo "== tg128 (NT does not apply to 1-token steps)"
  for nt in 1 0; do printf "   NT=%s  " $nt; env GGML_HC_MIX_NT=$nt GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -r 2 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"; done ;;
dsWS)
  # dsWR: the server makes no per-step target checkpoint (MTP arms print none; seq_rm type 2 / n_rs_seq 0 is the no-spec
  # server). Both programs pay a 2-token verify of ~16.6 ms vs ~11 ms per token (1.5x; weight-streaming decode should be
  # ~1.1x). Op profile of llama-speculative-simple MTP d1 (-bs, CODE prompt): verify graphs (T=2) vs draft and plain decode
  # graphs (T=1), per op, top 30                                                                                          ~10 min
  [ -n "$SD" ] || { echo "no node-local stage dir"; exit 0; }
  mkdir -p "$SD/full"; echo "== staging"; ML=$(stage_full "$M"); MTL=$(stage_full "$MT"); [ -n "$ML" ] && [ -n "$MTL" ] || { echo "missing"; exit 0; }
  out=$(mktemp)
  (unset LLAMA_ARG_LOAD_MODE; env GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 LLAMA_SPEC_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $S -m $ML $PIN -p "$(printf "$CODE")" -n 160 --temp 0 --top-k 1 -c 2048 -md $MTL --spec-type draft-mtp --spec-draft-n-max 1 -bs > $out 2>&1)
  grep -E "LLAMA_SPEC_PROF|decoded" $out | sed 's/^/   /'
  awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); k=0; for(j=1;j<=c;j++) if(L[j] ~ /GGML_OP_PROF \(|per decode graph|op\[type/ || ((L[j] ~ /,(pp|tg)\]/ || L[j] ~ /^[A-Z_]+\[/) && k++ < 30)) print L[j]}' $out | cut -c1-170
  rm -f $out ;;
dsWU)
  # llama-server: no-spec and MTP d1 / d2 with GGML_HC_MIX_NT=1 (default) vs 0 (dsWT's change), server-bench requests     ~20 min
  [ -x $B/bin/llama-server ] || { echo "llama-server not built"; exit 0; }
  [ -n "$SD" ] || { echo "no node-local stage dir"; exit 0; }
  mkdir -p "$SD/full"; echo "== staging"; ML=$(stage_full "$M"); MTL=$(stage_full "$MT"); [ -n "$ML" ] && [ -n "$MTL" ] || { echo "model or drafter missing"; exit 0; }
  D=/tmp/dswu-$$; mkdir -p $D; head -c 8000 README.md > $D/p.txt
  srv() { local nm=$1 nt=$2; shift 2; local port=$((18000 + RANDOM % 2000)); local log=$D/$nm.log
    (unset LLAMA_ARG_LOAD_MODE; exec env GGML_HC_MIX_NT=$nt GGML_SDOT_NUMA_MOVE=1 $B/bin/llama-server -m $ML $PIN -c 8192 -b 2048 -ub 1024 -bs --parallel 1 --host 127.0.0.1 --port $port "$@") > $log 2>&1 &
    local pid=$!
    python3 -c "
import time, urllib.request, sys
for i in range(900):
    try:
        if urllib.request.urlopen('http://127.0.0.1:$port/health', timeout=2).status == 200: sys.exit(0)
    except Exception: pass
    time.sleep(1)
sys.exit(1)" || { echo "== $nm: server did not come up"; tail -n 8 $log | sed 's/^/   /'; kill $pid 2>/dev/null; wait $pid 2>/dev/null; return; }
    echo "== server $nm (GGML_HC_MIX_NT=$nt $*)"
    timeout -s KILL 1200 python3 a64fx/tools/server-bench.py http://127.0.0.1:$port $D/p.txt 128 $D/$nm.json | grep -E "^   (2|4|5|6) "
    grep -iE "draft acceptance|LLAMA_SPEC_CKPT_PROF" $log | tail -n 4 | cut -c1-170 | sed 's/^/   log: /'
    kill $pid 2>/dev/null; wait $pid 2>/dev/null; }
  srv nospec 1
  for n in 1 2; do for nt in 1 0; do srv mtp-d$n-nt$nt $nt -md $MTL --spec-type draft-mtp --spec-draft-n-max $n; done; done
  echo "== greedy replies vs no-spec (chars in common, request 2/4)"
  python3 - $D <<'PY'
import json, sys, glob
d = sys.argv[1]; ref = json.load(open(d + "/nospec.json"))
for f in sorted(glob.glob(d + "/mtp-*.json")):
    r = json.load(open(f)); out = []
    for i in (1, 3):
        a, b = ref[i]["text"], r[i]["text"]; n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]: n += 1
        out.append("%d/%d" % (n, len(a)))
    print("   %s: %s" % (f.split("/")[-1], " ".join(out)))
PY
  rm -rf $D ;;
dsWR)
  # dsUO re-run (q035): llama-speculative-simple with -bs is at parity (MTP d1 91.6, d2 92.5 vs tg128 91.3; acceptance 0.87 d1),
  # the server is not (dsWO: d1 81.9 vs 94.6 no-spec, same acceptance). The server saves a target checkpoint before each verify
  # when the context's seq_rm type is FULL (or RS with the draft longer than n_rs_seq); speculative-simple does not. Same arms as
  # dsWO (no-spec, MTP d1/d2) with LLAMA_SPEC_CKPT_PROF=1: seq_rm type, checkpoints per step, us and MiB each           ~15 min
  [ -x $B/bin/llama-server ] || { echo "llama-server not built"; exit 0; }
  [ -n "$SD" ] || { echo "no node-local stage dir"; exit 0; }
  mkdir -p "$SD/full"; echo "== staging"; ML=$(stage_full "$M"); MTL=$(stage_full "$MT"); [ -n "$ML" ] && [ -n "$MTL" ] || { echo "model or drafter missing"; exit 0; }
  D=/tmp/dswr-$$; mkdir -p $D; head -c 8000 README.md > $D/p.txt
  srv() { local nm=$1; shift; local port=$((18000 + RANDOM % 2000)); local log=$D/$nm.log
    (unset LLAMA_ARG_LOAD_MODE; exec env LLAMA_SPEC_CKPT_PROF=1 GGML_SDOT_NUMA_MOVE=1 $B/bin/llama-server -m $ML $PIN -c 8192 -b 2048 -ub 1024 -bs --parallel 1 --host 127.0.0.1 --port $port "$@") > $log 2>&1 &
    local pid=$!
    python3 -c "
import time, urllib.request, sys
for i in range(900):
    try:
        if urllib.request.urlopen('http://127.0.0.1:$port/health', timeout=2).status == 200: sys.exit(0)
    except Exception: pass
    time.sleep(1)
sys.exit(1)" || { echo "== $nm: server did not come up"; tail -n 8 $log | sed 's/^/   /'; kill $pid 2>/dev/null; wait $pid 2>/dev/null; return; }
    echo "== server $nm ($*)"
    timeout -s KILL 1200 python3 a64fx/tools/server-bench.py http://127.0.0.1:$port $D/p.txt 128 $D/$nm.json | grep -E "^   (2|4|5|6) "
    grep -iE "draft acceptance|LLAMA_SPEC_CKPT_PROF" $log | tail -n 4 | cut -c1-170 | sed 's/^/   log: /'
    kill $pid 2>/dev/null; wait $pid 2>/dev/null; }
  srv nospec
  for n in 1 2; do srv mtp-d$n -md $MTL --spec-type draft-mtp --spec-draft-n-max $n; done
  echo "== greedy replies vs no-spec (chars in common, request 2/4)"
  python3 - $D <<'PY'
import json, sys, glob
d = sys.argv[1]; ref = json.load(open(d + "/nospec.json"))
for f in sorted(glob.glob(d + "/mtp-*.json")):
    r = json.load(open(f)); out = []
    for i in (1, 3):
        a, b = ref[i]["text"], r[i]["text"]; n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]: n += 1
        out.append("%d/%d" % (n, len(a)))
    print("   %s: %s" % (f.split("/")[-1], " ".join(out)))
PY
  rm -rf $D ;;
dsWO)
  # dsWM accepted (decode tg64: d2048 73.9 -> 83.7, d4096 63.3 -> 77.0, d8192 54.7 -> 66.6; greedy text identical). Decode
  # acceleration, step 2: MTP speculative decoding in llama-server with backend sampling (-ub 1024 -bs), draft depth 0 (off) /
  # 1 / 2 / 3; server-bench requests (greedy decode after a short prompt and after ~2.2k tokens)                          ~20 min
  [ -x $B/bin/llama-server ] || { echo "llama-server not built"; exit 0; }
  [ -n "$SD" ] || { echo "no node-local stage dir"; exit 0; }
  mkdir -p "$SD/full"; echo "== staging"; ML=$(stage_full "$M"); MTL=$(stage_full "$MT"); [ -n "$ML" ] && [ -n "$MTL" ] || { echo "model or drafter missing"; exit 0; }
  D=/tmp/dswo-$$; mkdir -p $D; head -c 8000 README.md > $D/p.txt
  srv() { local nm=$1; shift; local port=$((18000 + RANDOM % 2000)); local log=$D/$nm.log
    (unset LLAMA_ARG_LOAD_MODE; exec env GGML_SDOT_NUMA_MOVE=1 $B/bin/llama-server -m $ML $PIN -c 8192 -b 2048 -ub 1024 -bs --parallel 1 --host 127.0.0.1 --port $port "$@") > $log 2>&1 &
    local pid=$!
    python3 -c "
import time, urllib.request, sys
for i in range(900):
    try:
        if urllib.request.urlopen('http://127.0.0.1:$port/health', timeout=2).status == 200: sys.exit(0)
    except Exception: pass
    time.sleep(1)
sys.exit(1)" || { echo "== $nm: server did not come up"; tail -n 8 $log | sed 's/^/   /'; kill $pid 2>/dev/null; wait $pid 2>/dev/null; return; }
    echo "== server $nm ($*)"
    timeout -s KILL 1200 python3 a64fx/tools/server-bench.py http://127.0.0.1:$port $D/p.txt 128 $D/$nm.json | grep -E "^   (2|4|5|6) "
    grep -iE "draft acceptance|accept" $log | tail -n 2 | cut -c1-170 | sed 's/^/   log: /'
    kill $pid 2>/dev/null; wait $pid 2>/dev/null; }
  srv nospec
  for n in 1 2 3; do srv mtp-d$n -md $MTL --spec-type draft-mtp --spec-draft-n-max $n; done
  echo "== greedy replies vs no-spec (chars in common, request 2/4)"
  python3 - $D <<'PY'
import json, sys, glob
d = sys.argv[1]; ref = json.load(open(d + "/nospec.json"))
for f in sorted(glob.glob(d + "/mtp-*.json")):
    r = json.load(open(f)); out = []
    for i in (1, 3):
        a, b = ref[i]["text"], r[i]["text"]; n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]: n += 1
        out.append("%d/%d" % (n, len(a)))
    print("   %s: %s" % (f.split("/")[-1], " ".join(out)))
PY
  rm -rf $D ;;
dsWM)
  # dsWK: prefill warmup no gain (first long prompt 763 vs 779; default off again). dsWL: decode 93.5 tok/s at depth 0 -> ~60 at
  # 4096; the growth (16.6 vs 11.0 ms per token) is single-threaded decode ops: LIGHTNING_INDEXER 153 us x10 (one thread per
  # token row), TOP_K 128 us x10 (partial_sort of 4096), FILL 24 us x21, TOP_K_MASK 39 us x10 (one thread per row). Now: LI
  # keys split over threads (GGML_LI_KSPLIT), TOP_K nth_element (GGML_TOPK_NTH; order unimportant, the mask ignores it),
  # FILL and TOP_K_MASK column split (GGML_FILL_COLS, GGML_TOPK_MASK_COLS). All default on. (1) test-li, test-topk; (2) tg64 at
  # depth 0 / 2048 / 4096 / 8192: new vs all off; (3) greedy 48 tokens after a ~4k prompt, new vs off (same text expected);
  # (4) pp2048 / pp512 regression new vs off                                                                             ~25 min
  printf "== test-li: "; timeout -s KILL 600 $B/test-li 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; echo
  printf "== test-topk: "; timeout -s KILL 600 $B/test-topk 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; echo
  tg() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 900 $BENCH -p 0 -n 64 -d $dd -r 2 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  for dd in 0 2048 4096 8192; do echo "== tg64 at depth $dd"
    printf "   new  "; tg GGML_X=0; printf "   off  "; tg GGML_LI_KSPLIT=0 GGML_TOPK_NTH=0 GGML_FILL_COLS=0 GGML_TOPK_MASK_COLS=0; printf "   new  "; tg GGML_X=0; done
  D=/tmp/dswm-$$; mkdir -p $D; head -c 16000 README.md > $D/p.txt
  for e in GGML_X=0 "GGML_LI_KSPLIT=0 GGML_TOPK_NTH=0 GGML_FILL_COLS=0 GGML_TOPK_MASK_COLS=0"; do env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $B/bin/llama-completion -m $M $PIN -lm none -f $D/p.txt -n 48 --temp 0 --top-k 1 -no-cnv -c 8192 2>/dev/null | tail -c 400 > $D/o-$(echo $e | cut -c1-6).txt; done
  if cmp -s $D/o-GGML_X.txt $D/o-GGML_L.txt; then echo "== greedy 48 tokens after ~4k prompt: identical new vs off"; else echo "== greedy text DIFFERS new vs off:"; head -c 300 $D/o-GGML_X.txt | sed 's/^/   new: /'; echo; head -c 300 $D/o-GGML_L.txt | sed 's/^/   off: /'; echo; fi
  rm -rf $D
  pp() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 900 $BENCH $PA -n 0 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  for PA in "-p 2048 -b 2048 -ub 1024 -r 3" "-p 512 -b 512 -ub 512 -r 3"; do echo "== pp $PA"; printf "   new  "; pp GGML_X=0; printf "   off  "; pp GGML_LI_KSPLIT=0 GGML_TOPK_NTH=0 GGML_FILL_COLS=0 GGML_TOPK_MASK_COLS=0; done ;;
dsWN)
  # each decode change alone at depth 4096 (tg64, r=2), then the decode op profile at depth 4096 with all of them   ~15 min
  tg() { env GGML_SDOT_NUMA_MOVE=1 "$@" timeout -s KILL 900 $BENCH -p 0 -n 64 -d 4096 -r 2 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || echo failed; }
  echo "== tg64 at depth 4096"
  printf "   %-34s " "all off"; tg GGML_LI_KSPLIT=0 GGML_TOPK_NTH=0 GGML_FILL_COLS=0 GGML_TOPK_MASK_COLS=0
  printf "   %-34s " "LI keys split only"; tg GGML_TOPK_NTH=0 GGML_FILL_COLS=0 GGML_TOPK_MASK_COLS=0
  printf "   %-34s " "TOP_K nth_element only"; tg GGML_LI_KSPLIT=0 GGML_FILL_COLS=0 GGML_TOPK_MASK_COLS=0
  printf "   %-34s " "FILL + TOP_K_MASK columns only"; tg GGML_LI_KSPLIT=0 GGML_TOPK_NTH=0
  printf "   %-34s " "all on (defaults)"; tg GGML_X=0
  echo "== op profile tg64 at depth 4096, defaults (decode lines, top 16)"
  env GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 0 -n 64 -d 4096 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); k=0; for(j=1;j<=c;j++) if(L[j] ~ /GGML_OP_PROF \(|per decode graph wall|op\[type/ || (L[j] ~ /,tg\]/ && k++ < 16)) print L[j]}' | cut -c1-170 ;;
dsWK)
  # dsWJ (bench vs server, same node): decode gap closed with -bs (server 95.2 short / 74.2 after 2.2k vs bench tg128 93.7 at
  # depth 0 / 75.3 at 2048; without -bs ~3.5% lower); prefill -ub 1024 831 vs -ub 512 806 (bench pp2048 884: the 2225-token
  # prompt ends in a 177-token ubatch); cold first long prompt 556 (-ub 512) / 771 (-ub 1024) vs 806 / 831 steady; prompt
  # cache reuse 2221 of 2225 tokens in 57 ms. Now LLAMA_WARMUP_PP (default 1): a full-ubatch prefill warmup at start.
  # Servers -ub 1024 -bs with LLAMA_WARMUP_PP=1 / 0: ready time, warmup log line, the 8 requests                        ~10 min
  [ -x $B/bin/llama-server ] || { echo "llama-server not built"; exit 0; }
  [ -n "$SD" ] || { echo "no node-local stage dir"; exit 0; }
  mkdir -p "$SD/full"; echo "== staging"; ML=$(stage_full "$M"); [ -n "$ML" ] || { echo "target missing"; exit 0; }
  D=/tmp/dswk-$$; mkdir -p $D; head -c 8000 README.md > $D/p.txt
  srv() { local nm=$1 wp=$2; shift 2; local port=$((18000 + RANDOM % 2000)); local log=$D/$nm.log
    (unset LLAMA_ARG_LOAD_MODE; exec env LLAMA_WARMUP_PP=$wp GGML_SDOT_NUMA_MOVE=1 $B/bin/llama-server -m $ML $PIN -c 8192 -b 2048 --parallel 1 --host 127.0.0.1 --port $port "$@") > $log 2>&1 &
    local pid=$!; local t0=$(date +%s)
    python3 -c "
import time, urllib.request, sys
for i in range(900):
    try:
        if urllib.request.urlopen('http://127.0.0.1:$port/health', timeout=2).status == 200: sys.exit(0)
    except Exception: pass
    time.sleep(1)
sys.exit(1)" || { echo "== $nm: server did not come up"; tail -n 8 $log | sed 's/^/   /'; kill $pid 2>/dev/null; wait $pid 2>/dev/null; return; }
    echo "== server $nm (LLAMA_WARMUP_PP=$wp $*), ready after $(( $(date +%s) - t0 )) s"
    grep -E "prefill warmup" $log | cut -c1-160 | sed 's/^/   log: /'
    timeout -s KILL 1200 python3 a64fx/tools/server-bench.py http://127.0.0.1:$port $D/p.txt 128 $D/$nm.json
    kill $pid 2>/dev/null; wait $pid 2>/dev/null; }
  srv warm-pp 1 -ub 1024 -bs
  srv warm-2tok 0 -ub 1024 -bs
  rm -rf $D ;;
dsWL)
  # Decode acceleration, step 1: where decode time goes as the context grows (dsWJ: tg128 93.7 tok/s at depth 0, 75.3 at 2048,
  # -20%). (1) tg64 at depth 0 / 1024 / 2048 / 4096 / 8192; (2) op profile of decode at depth 0 and 4096 (tg lines)    ~15 min
  echo "== tg64 vs depth"
  for dd in 0 1024 2048 4096 8192; do env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 0 -n 64 -d $dd -r 2 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('   depth %-5s  %.2f tok/s' % ('$dd', json.loads(l)['avg_ts'])) for l in sys.stdin if l.startswith('{')]"; done
  for dd in 0 4096; do echo "== op profile tg64 at depth $dd (thread 0, decode lines, top 22)"
    env GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 0 -n 64 -d $dd -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); k=0; for(j=1;j<=c;j++) if(L[j] ~ /GGML_OP_PROF \(|per decode|op\[type/ || (L[j] ~ /,tg\]/ && k++ < 22)) print L[j]}' | cut -c1-170; done ;;
dsWJ)
  # Pragmatics: llama-bench vs llama-server, single stream (the Snapdragon line saw server decode 38.7 vs bench 44-45 t/s and a
  # cold first prompt because the server warmup never runs the prefill path; here the server decoded 79 vs bench 93). Same node,
  # same build. (1) llama-bench pp2048 -ub 1024, tg128 at depth 0 and 2048; (2) llama-server, 8 requests each (first request,
  # short prompt greedy / default sampler, ~2k prompt fresh twice, cached, cached + suffix, default sampler), arms: -ub 512
  # (server default) / -ub 1024 / -ub 1024 + backend sampling (-bs)                                                       ~20 min
  [ -x $B/bin/llama-server ] || { echo "llama-server not built"; exit 0; }
  [ -n "$SD" ] || { echo "no node-local stage dir"; exit 0; }
  mkdir -p "$SD/full"; echo "== staging"; ML=$(stage_full "$M"); [ -n "$ML" ] || { echo "target missing"; exit 0; }
  D=/tmp/dswj-$$; mkdir -p $D; head -c 8000 README.md > $D/p.txt
  echo "== llama-bench (same build)"
  env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 2048 -b 2048 -ub 1024 -n 0 -r 2 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('   pp2048 -ub 1024        %.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"
  for dd in 0 2048; do env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 0 -n 128 -d $dd -r 2 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('   tg128 at depth %-6s  %.2f tok/s' % ('$dd', json.loads(l)['avg_ts'])) for l in sys.stdin if l.startswith('{')]"; done
  srv() { local nm=$1; shift; local port=$((18000 + RANDOM % 2000)); local log=$D/$nm.log
    (unset LLAMA_ARG_LOAD_MODE; exec env GGML_SDOT_NUMA_MOVE=1 $B/bin/llama-server -m $ML $PIN -c 8192 -b 2048 --parallel 1 --host 127.0.0.1 --port $port "$@") > $log 2>&1 &
    local pid=$!; local t0=$(date +%s)
    python3 -c "
import time, urllib.request, sys
for i in range(900):
    try:
        if urllib.request.urlopen('http://127.0.0.1:$port/health', timeout=2).status == 200: sys.exit(0)
    except Exception: pass
    time.sleep(1)
sys.exit(1)" || { echo "== $nm: server did not come up"; tail -n 8 $log | sed 's/^/   /'; kill $pid 2>/dev/null; wait $pid 2>/dev/null; return; }
    echo "== server $nm ($*), ready after $(( $(date +%s) - t0 )) s"
    timeout -s KILL 1200 python3 a64fx/tools/server-bench.py http://127.0.0.1:$port $D/p.txt 128 $D/$nm.json
    grep -E "n_threads|n_ubatch|warming|sampl" $log | head -4 | cut -c1-160 | sed 's/^/   log: /'
    kill $pid 2>/dev/null; wait $pid 2>/dev/null; }
  srv ub512 -ub 512
  srv ub1024 -ub 1024
  srv ub1024-bs -ub 1024 -bs
  rm -rf $D ;;
dsWF)
  # dsWD (DCONV_TB, KLD 0, +0.4..1%) and dsWE (RMS_SHORT, bit-identical, +1.4% pp2048, +2.7% pp8192) accepted. Batch q029 runs
  # dsWF..dsWI in parallel. dsWF: threshold top-k (GGML_CPU_TOPK_FAST=1, from exp-smalln b0315b3bb, off by default here): a
  # sampled threshold, one branch-free gather pass, nth_element on the survivors; same selected set (test-topk hash equal on the
  # emulator), order differs, so KLD. TOP_K was 0.41 s of pp8192 (2.75 ms per call at Nkv 8192).                     ~30 min
  for m in 1 0; do printf "== test-topk GGML_CPU_TOPK_FAST=%s: " $m; GGML_CPU_TOPK_FAST=$m TOPK_BENCH=10 timeout -s KILL 600 $B/test-topk 2>&1 | grep -E "BENCH|HASH|ALL OK|FAIL" | sed 's/BENCH //' | tr '\n' ' '; echo; done
  pp() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1500 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dswf-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dswf-$$.err | sed 's/^/      /'; }; }
  for a in "-p 8192 -b 8192 -ub 1024 -r 2" "-p 4096 -b 4096 -ub 1024 -r 2" "-p 2048 -b 2048 -ub 1024 -r 3" "-p 512 -b 512 -ub 512 -r 3"; do echo "== pp $a"
    for e in 1 0 1; do printf "   GGML_CPU_TOPK_FAST=%s  " $e; pp GGML_CPU_TOPK_FAST=$e $a; done; done
  rm -f /tmp/dswf-$$.err
  for m in 1 0; do echo "== op profile pp8192 -ub 1024 GGML_CPU_TOPK_FAST=$m (TOP_K lines)"
  GGML_CPU_TOPK_FAST=$m GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 8192 -b 8192 -ub 1024 -n 0 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j] ~ /TOP_K|GGML_OP_PROF \(/) print L[j]}' | cut -c1-170; done
  D=/tmp/dswf-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 --chunks 8"
  out=$(mktemp); env GGML_CPU_TOPK_FAST=0 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld > $out 2>&1
  grep -E "Final estimate" $out | sed 's/.*Final/== base (GGML_CPU_TOPK_FAST=0): Final/'; rm -f $out
  out=$(mktemp); env GGML_CPU_TOPK_FAST=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence > $out 2>&1
  echo "-- GGML_CPU_TOPK_FAST=1"; grep -E "Mean +KLD|Maximum KLD|Same top p" $out | sed 's/  */ /g; s/^/     /'; grep -qE "Mean +KLD" $out || tail -n 6 $out | sed 's/^/     /'; rm -f $out
  rm -rf $D
  ;;
dsWG)
  # hc mix prefill node, up+gate+mean phase (813 of 1561 us per call): GGML_HC_PP_SIGB=1 computes the hc gate tiles' sigmoids in
  # one 4-wide pass over the L1 scratch before the mix (they sat inside the FMA chain, ~25 dependent ops each). Bit-identical
  # (test-hcmix hash equal for 0 / 1 on the emulator). (1) test-hcmix T=64,1024 hash + bench; (2) node phases 1 / 0;
  # (3) pp 1 / 0 / 1                                                                                                     ~25 min
  for m in 1 0; do echo "== test-hcmix GGML_HC_PP_SIGB=$m"; GGML_HC_PP_SIGB=$m HCMIX_T=64,1024 HCMIX_BENCH=20 GGML_SDOT_Q4=1 timeout -s KILL 900 $B/test-hcmix 2>&1 | grep -E "HASH|HCMIX|FAIL|ALL OK|ASSERT" | sed 's/^/   /'; done
  for m in 1 0; do echo "== hc node phases GGML_HC_PP_SIGB=$m (pp2048 -ub 1024)"
    env GGML_HC_PP_PROF=1 GGML_HC_PP_SIGB=$m GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 2048 -b 2048 -ub 1024 -n 0 -r 1 2>&1 >/dev/null | grep -A4 "GGML_HC_PP_PROF" | sed 's/^/   /'; done
  pp() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1500 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dswg-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dswg-$$.err | sed 's/^/      /'; }; }
  for a in "-p 8192 -b 8192 -ub 1024 -r 2" "-p 4096 -b 4096 -ub 1024 -r 2" "-p 2048 -b 2048 -ub 1024 -r 3" "-p 512 -b 512 -ub 512 -r 3"; do echo "== pp $a"
    for e in 1 0 1; do printf "   GGML_HC_PP_SIGB=%s  " $e; pp GGML_HC_PP_SIGB=$e $a; done; done
  rm -f /tmp/dswg-$$.err
  ;;
dsWH)
  # PLE gather (GET_ROWS of the 10.7 GiB staged table, 76.8 ms per 1024-token ubatch, ~215k direct 4 KiB reads/s): read 512 B
  # granules (GGML_GETROWS_DIO_BLK=512) where the NVMe's logical block allows it; a refused read falls back to a 4 KiB pread.
  # (1) the stage device's block sizes; (2) pp BLK 512 / 4096 / 512; (3) GET_ROWS op lines                             ~25 min
  dev=$(df --output=source /tmp/satoshi.matsuoka/llama-stage 2>/dev/null | tail -1); echo "== stage device $dev"
  for q in /sys/block/*/queue; do b=$(basename $(dirname $q)); echo "   $b: logical $(cat $q/logical_block_size) physical $(cat $q/physical_block_size) rotational $(cat $q/rotational) nr_requests $(cat $q/nr_requests) scheduler $(cat $q/scheduler 2>/dev/null)"; done 2>/dev/null | grep -vE "loop|ram" | head
  pp() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1500 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dswh-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dswh-$$.err | sed 's/^/      /'; }; }
  for a in "-p 8192 -b 8192 -ub 1024 -r 2" "-p 4096 -b 4096 -ub 1024 -r 2" "-p 2048 -b 2048 -ub 1024 -r 3" "-p 512 -b 512 -ub 512 -r 3"; do echo "== pp $a"
    for e in 512 4096 512; do printf "   GGML_GETROWS_DIO_BLK=%-5s " $e; pp GGML_GETROWS_DIO_BLK=$e $a; done; done
  rm -f /tmp/dswh-$$.err
  for m in 512 4096; do echo "== op profile pp2048 -ub 1024 GGML_GETROWS_DIO_BLK=$m (GET_ROWS lines)"
  GGML_GETROWS_DIO_BLK=$m GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 600 $BENCH -p 2048 -b 2048 -ub 1024 -n 0 -r 2 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j] ~ /GET_ROWS|GGML_OP_PROF \(/) print L[j]}' | cut -c1-170; done ;;
dsWI)
  # diagnosis: dense q4_g64 K=2048 M=512 T=1024 runs at 4.85 TOPS (0.37 s of pp8192, 885 calls) against ~10 for M=12288. Is it
  # the split (16 tile pairs over 4 CMG groups), the token group size, or the per-call activation quantization? Op lines for
  # defaults / GGML_SDOT_G1=0 / GGML_SDOT_PK_TG=8 / GGML_SDOT_PK=0, then pp2048 for each                                ~20 min
  for e in GGML_X=0 GGML_SDOT_G1=0 GGML_SDOT_PK_TG=8 GGML_SDOT_PK=0; do echo "== op profile pp2048 -ub 1024 ${e/GGML_X=0/defaults} (dense MUL_MAT lines)"
    env $e GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 600 $BENCH -p 2048 -b 2048 -ub 1024 -n 0 -r 2 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j] ~ /MUL_MAT\[q4_g64|GGML_OP_PROF \(/) print L[j]}' | cut -c1-170; done
  pp() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1500 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dswi-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dswi-$$.err | sed 's/^/      /'; }; }
  echo "== pp2048 -ub 1024 r=3"
  for e in GGML_X=0 GGML_SDOT_G1=0 GGML_SDOT_PK_TG=8 GGML_X=0; do printf "   %-20s " "${e/GGML_X=0/defaults}"; pp $e -p 2048 -b 2048 -ub 1024 -r 3; done
  rm -f /tmp/dswi-$$.err ;;
dsWE)
  # RMS_NORM on short rows (head norms 128 x 32 x 1024 and 128 x 16 x 1024: 0.33 s of pp8192 at 76 / 191 GB/s): GGML_RMS_SHORT=1
  # gives each thread a contiguous row range, reads the row into L1 once and keeps vec_dot's summation order (bit-identical:
  # test-rmsnorm hash equal for 1 / 0 on the emulator). (1) test-rmsnorm hash + bench 1 / 0; (2) pp8192 / pp4096 / pp2048
  # -ub 1024, pp512: 1 / 0 / 1; (3) RMS_NORM op lines                                                                     ~20 min
  for m in 1 0; do printf "== test-rmsnorm GGML_RMS_SHORT=%s: " $m; GGML_RMS_SHORT=$m RMSNORM_BENCH=50 timeout -s KILL 600 $B/test-rmsnorm 2>&1 | grep -E "BENCH|HASH|ALL OK|FAIL" | sed 's/BENCH //' | tr '\n' ' '; echo; done
  pp() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1500 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dswe-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dswe-$$.err | sed 's/^/      /'; }; }
  for a in "-p 8192 -b 8192 -ub 1024 -r 2" "-p 4096 -b 4096 -ub 1024 -r 2" "-p 2048 -b 2048 -ub 1024 -r 3" "-p 512 -b 512 -ub 512 -r 3"; do echo "== pp $a"
    for e in 1 0 1; do printf "   GGML_RMS_SHORT=%s  " $e; pp GGML_RMS_SHORT=$e $a; done; done
  rm -f /tmp/dswe-$$.err
  for m in 1 0; do echo "== op profile pp2048 -ub 1024 GGML_RMS_SHORT=$m (RMS_NORM lines)"
  GGML_RMS_SHORT=$m GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 600 $BENCH -p 2048 -b 2048 -ub 1024 -n 0 -r 2 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j] ~ /RMS_NORM|GGML_OP_PROF \(/) print L[j]}' | cut -c1-170; done ;;
dsWD)
  # dsWB: -ub 1024 stays best (pp8192 718.0 / 714.0 / 710.8 at 1024 / 2048 / 4096; pp4096 810.9 / 784.1 / 802.9). dsWC:
  # GGML_F32GEMM=2 slower everywhere (pp8192 -1.0%, pp512 -2.3%; 1.42 vs 1.52 TFLOPS at T=1024): rejected, default stays 1.
  # Now DCONV (delta-net conv, 8192 ch x 1024 tok, 31 calls per graph, 0.44 s of pp8192, IPC 0.43): GGML_DCONV_TB=1 slides a
  # 64-channel block over the thread's tokens (x line loaded once, dst line written once) instead of 7 loads + 4 stores per step
  # at the same L1 set. (1) test-dconv + bench T=512/1024 TB=1/0; (2) pp8192 / pp2048 -ub 1024, pp512: TB 1 / 0 / 1;
  # (3) DCONV op line; (4) KLD TB=1 vs 0 (same summation order: expect 0)                                               ~22 min
  printf "== test-dconv: "; timeout -s KILL 600 $B/test-dconv 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; echo
  for T in 512 1024; do for m in 1 0; do echo "== bench T=$T GGML_DCONV_TB=$m"; GGML_DCONV_TB=$m DCONV_BENCH_T=$T timeout -s KILL 600 $B/test-dconv bench 2>&1 | grep -E "nth=48 .*DCONV silu, rows strided" | sed 's/^/   /'; done; done
  pp() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1500 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dswd-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dswd-$$.err | sed 's/^/      /'; }; }
  for a in "-p 8192 -b 8192 -ub 1024 -r 2" "-p 4096 -b 4096 -ub 1024 -r 2" "-p 2048 -b 2048 -ub 1024 -r 3" "-p 512 -b 512 -ub 512 -r 3"; do echo "== pp $a"
    for e in 1 0 1; do printf "   GGML_DCONV_TB=%s  " $e; pp GGML_DCONV_TB=$e $a; done; done
  rm -f /tmp/dswd-$$.err
  for m in 1 0; do echo "== op profile pp2048 -ub 1024 GGML_DCONV_TB=$m (DCONV line)"
  GGML_DCONV_TB=$m GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 600 $BENCH -p 2048 -b 2048 -ub 1024 -n 0 -r 2 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j] ~ /DCONV|GGML_OP_PROF \(/) print L[j]}' | cut -c1-170; done
  D=/tmp/dswd-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 --chunks 8"
  out=$(mktemp); env GGML_DCONV_TB=0 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld > $out 2>&1
  grep -E "Final estimate" $out | sed 's/.*Final/== base (DCONV_TB=0): Final/'; rm -f $out
  out=$(mktemp); env GGML_DCONV_TB=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence > $out 2>&1
  echo "-- DCONV_TB=1"; grep -E "Mean +KLD|Maximum KLD|Same top p" $out | sed 's/  */ /g; s/^/     /'; grep -qE "Mean +KLD" $out || tail -n 6 $out | sed 's/^/     /'; rm -f $out
  rm -rf $D ;;
dsWC)
  # GGML_F32GEMM=2: f32 x f32 prefill GEMM (MoE router K=2048 M=256; dsWA: 1.68 TFLOPS, 0.35 s of pp8192) in outer-product form:
  # weights transposed once into [K][M] (cached per tensor, validated by shape + sampled values), 32 rows x 8 tokens per tile,
  # ~10 bytes moved per FMLA vs ~27 for the 4x6 dot tiles. Emulator: test-f32gemm OK (rel 8e-7 vs 2e-7: sums in k order).
  # Not bit-identical (router logits can flip an expert): KLD. (1) test-f32gemm + bench modes 1 / 2; (2) pp8192 / pp2048 -ub 1024,
  # pp512: mode 1 / 2 / 1; (3) KLD mode 2 vs 1                                                                         ~25 min
  for m in 1 2; do printf "== test-f32gemm GGML_F32GEMM=%s: " $m; GGML_F32GEMM=$m F32GEMM_BENCH=20 timeout -s KILL 600 $B/test-f32gemm 2>&1 | grep -E "BENCH|ALL OK|FAIL" | tr '\n' ' '; echo; done
  pp() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1500 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dswc-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dswc-$$.err | sed 's/^/      /'; }; }
  for a in "-p 8192 -b 8192 -ub 1024 -r 2" "-p 2048 -b 2048 -ub 1024 -r 3" "-p 512 -b 512 -ub 512 -r 3"; do echo "== pp $a"
    for e in 1 2 1; do printf "   GGML_F32GEMM=%s  " $e; pp GGML_F32GEMM=$e $a; done; done
  rm -f /tmp/dswc-$$.err
  echo "== op profile pp2048 -ub 1024 GGML_F32GEMM=2 (f32 MUL_MAT lines)"
  GGML_F32GEMM=2 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 600 $BENCH -p 2048 -b 2048 -ub 1024 -n 0 -r 2 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j] ~ /MUL_MAT\[f32|GGML_OP_PROF \(/) print L[j]}' | cut -c1-170
  D=/tmp/dswc-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 --chunks 8"
  out=$(mktemp); env GGML_F32GEMM=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld > $out 2>&1
  grep -E "Final estimate" $out | sed 's/.*Final/== base (F32GEMM=1): Final/'; rm -f $out
  out=$(mktemp); env GGML_F32GEMM=2 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence > $out 2>&1
  echo "-- F32GEMM=2"; grep -E "Mean +KLD|Maximum KLD|Same top p" $out | sed 's/  */ /g; s/^/     /'; grep -qE "Mean +KLD" $out || tail -n 6 $out | sed 's/^/     /'; rm -f $out
  rm -rf $D ;;
dsWB)
  # dsWA (pp8192 -ub 1024, thread 0, 20.0 s): FA 4.0 s (20%), MoE gate/up 2.33 + down 1.37 (18.5%, 11% of gate/up is barrier
  # wait), dense M=12288 2.25, hc node 1.95 (up+gate+mean 52% of it), GDN 1.43, PLE gather 1.11 (I/O), DCONV 0.44, TOP_K 0.41,
  # indexer 0.35 + 0.13 wait, f32 router K=2048 M=256 0.35 (1.7 TOPS). No single op above 12%. Ubatch size changes several of them
  # at once (tokens per expert, per-graph PLE gather and overheads, FA units): pp4096 / pp8192 at -ub 1024 / 2048 / 4096 (-b = p),
  # and pp2048 at -ub 1024 / 2048. Env only (no code change)                                                          ~25 min
  pp() { env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 1500 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dswb-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dswb-$$.err | sed 's/^/      /'; }; }
  for p in 8192 4096 2048; do echo "== pp$p"
    for ub in 1024 2048 4096 1024; do [ $ub -gt $p ] && continue; [ $p = 2048 ] && [ $ub = 4096 ] && continue
      printf "   -ub %-5s " $ub; pp -p $p -b $p -ub $ub -r 2; done; done
  rm -f /tmp/dswb-$$.err ;;
dsWA)
  # Restart of the perf loop after the accuracy study (production stays Q4_G64). Current defaults: pp512 901.7, pp2048 870.7,
  # pp4096 809.0, pp8192 718.0 (FA-T + groups + adaptive NU, LI-T). Fresh map for the next targets: (1) op profile pp8192 and
  # pp2048 -ub 1024 (top 24 ops); (2) per-op PMU (GGML_PMU=1) pp2048 -ub 1024; (3) hc node phase split (GGML_HC_PP_PROF) ~20 min
  T=a64fx/tools/tl-analyze.py; D=/tmp/dswa-$$; mkdir -p $D
  for a in "-p 8192 -b 8192 -ub 1024" "-p 2048 -b 2048 -ub 1024"; do echo "== op profile $a (last cumulative block)"
    GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 1200 $BENCH $a -n 0 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++){ if(L[j]=="") continue; if(j<=28 || L[j] ~ /TOTAL/) print L[j]}}' | cut -c1-190; done
  echo "== PMU per op, pp2048 -ub 1024"
  GGML_PMU=1 GGML_PMU_SKIP=2 GGML_PMU_FILE=$D/p.csv timeout -s KILL 600 $BENCH -p 2048 -b 2048 -ub 1024 -n 0 -r 1 > /dev/null 2>&1
  [ -s $D/p.csv ] && python3 $T pmu $D/p.csv 48 2>&1 | head -n 22 | cut -c1-200
  echo "== hc node phases (GGML_HC_PP_PROF) pp2048 -ub 1024"
  GGML_HC_PP_PROF=1 timeout -s KILL 600 $BENCH -p 2048 -b 2048 -ub 1024 -n 0 -r 1 2>&1 >/dev/null | grep -A12 "GGML_HC_PP_PROF" | head -n 14 | cut -c1-200
  rm -rf $D ;;
qfns)
  # q022 KLD vs Q8_0 (8 x 512): Q4_G64 0.368, Q4_K_M 0.386, Q4_0 0.514, IQ4_NL 0.663. IQ4_NL worse than Q4_0 is unusual: check
  # that ggml-cpu's IQ4_NL (and the other) quantize / dot kernels are correct on A64FX: tests/test-quantize-fns (quantize,
  # dequantize and vec_dot errors per type against the reference implementations), verbose                         ~5 min
  if [ ! -x $B/bin/test-quantize-fns ]; then cmake -B $B -DLLAMA_BUILD_TESTS=ON > /dev/null 2>&1; cmake --build $B -j 48 --target test-quantize-fns > /tmp/qf-$$.log 2>&1 || { echo "build failed"; tail -n 8 /tmp/qf-$$.log; }; rm -f /tmp/qf-$$.log; fi
  [ -x $B/bin/test-quantize-fns ] || { echo "no test-quantize-fns"; exit 0; }
  timeout -s KILL 600 $B/bin/test-quantize-fns -v 2>&1 | grep -iE "iq4_nl|q4_0|q4_g64|q4_k|q8_0|failed|FAILED|passed" | head -n 40 ;;
accQ8|accIQ4|accQ4K)
  # Accuracy study (user, 2026-12-19: keep the weights at proven 4-bit accuracy, e.g. IQ4_NL; no Q4_0). The production file is
  # Q4_G64 (fork-local, per-64 fp16 scale + min, 4.5 bpw), so far only checked by perplexity against Q4_0. Reference: Q8_0 from
  # the same BF16 GGUF (BF16 does not fit in 32 GB). accQ8: quantize Q8_0, write the reference logits (8 x 512 tokens) to
  # ~/models/kld/; accIQ4 / accQ4K: quantize IQ4_NL (4.5 bpw, same size as Q4_G64) and Q4_K_M. Separate nodes, run together.
  # Then klG64 / klIQ4 / klQ4K / klQ40 measure KLD of each against the reference.   accQ8 (reference, mmap) ~40-60 min, accIQ4 / accQ4K ~10 min
  BF=$HOME/models/Qwen4-35B-A3B-BF16.gguf; KD=$HOME/models/kld; mkdir -p $KD
  [ -s "$BF" ] || { echo "missing $BF"; exit 0; }
  case $PART in accQ8) T=Q8_0;; accIQ4) T=IQ4_NL;; accQ4K) T=Q4_K_M;; esac
  OUT=$HOME/models/Qwen4-35B-A3B-$T.gguf
  echo "== disk: $(df -h $HOME/models | tail -n 1)"
  if [ ! -s "$OUT" ]; then
    echo "== quantize BF16 -> $T (48 threads)"; t0=$(date +%s)
    timeout -s KILL 5400 $B/bin/llama-quantize "$BF" "$OUT.tmp" $T 48 > /tmp/acc-$$.log 2>&1 && mv "$OUT.tmp" "$OUT" || { echo "QUANTIZE FAILED"; tail -n 20 /tmp/acc-$$.log; rm -f "$OUT.tmp"; exit 0; }
    grep -E "model size|quant size" /tmp/acc-$$.log; echo "quantize took $(( $(date +%s) - t0 )) s"; rm -f /tmp/acc-$$.log
  fi
  ls -la "$OUT" | awk '{printf "== %s: %.2f GB\n", $9, $5/1e9}'
  if [ $PART = accQ8 ]; then
    [ -s $KD/ppl.txt ] || cat README.md docs/*.md 2>/dev/null | head -c 400000 > $KD/ppl.txt
    # q015 / q017 / q019 were OOM-killed: Q8_0 is 60 GB (body ~38 GB > 32 GB HBM); the SDOT path converted dense Q8_0 into int8
    # tiles, and -lm none read the whole file into memory. Now: mmap (-lm mmap), no repack (-nr), SDOT conversions off, PLE rows on
    # demand; the weights stay file-backed pages, re-read per chunk. If Q8_0 still fails, the reference falls back to Q6_K.
    free -g | sed -n '1,2p' | sed 's/^/   /'
    rm -f $KD/ref-8x512.kld $KD/ref.txt
    for R in Q8_0 Q6_K; do
      RF=$HOME/models/Qwen4-35B-A3B-$R.gguf
      if [ ! -s "$RF" ]; then echo "== quantize BF16 -> $R"; timeout -s KILL 3600 $B/bin/llama-quantize "$BF" "$RF.tmp" $R 48 > /dev/null 2>&1 && mv "$RF.tmp" "$RF" || { rm -f "$RF.tmp"; continue; }; fi
      t0=$(date +%s); out=$(mktemp)
      GGML_SDOT_Q8=0 GGML_SDOT_Q6=0 GGML_SDOT_BF16=0 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 7000 $B/bin/llama-perplexity -m $RF $PIN -nr -lzm on -lm mmap -f $KD/ppl.txt -c 512 -b 512 --chunks 8 --kl-divergence-base $KD/ref.kld.tmp > $out 2>&1 \
        && mv $KD/ref.kld.tmp $KD/ref-8x512.kld
      grep -E "Final estimate" $out | sed "s/^/== $R reference: /"; echo "== $R reference took $(( $(date +%s) - t0 )) s"
      if [ -s $KD/ref-8x512.kld ]; then echo "$R" > $KD/ref.txt; rm -f $out; break; fi
      echo "== $R reference FAILED:"; tail -n 6 $out | sed 's/^/   /'; rm -f $out $KD/ref.kld.tmp
    done
    echo "== reference: $(cat $KD/ref.txt 2>/dev/null || echo none), $(ls -la $KD/ref-8x512.kld 2>/dev/null | awk '{print $5/1e9 " GB"}')"
  fi ;;
klG64|klIQ4|klQ4K|klQ40)
  # KLD of each 4-bit file against the Q8_0 reference logits of accQ8 (same 8 x 512 tokens). Q4_G64 on the SDOT path
  # (production); IQ4_NL / Q4_K_M / Q4_0 on the generic ggml-cpu path. Mean / median / 99% / max KLD, same top token, PPL  ~15-30 min
  KD=$HOME/models/kld; [ -s $KD/ref-8x512.kld ] || { [ -s $KD/q8-8x512.kld ] && ln -sf q8-8x512.kld $KD/ref-8x512.kld && echo Q8_0 > $KD/ref.txt; }
  [ -s $KD/ref-8x512.kld ] || { echo "missing reference $KD/ref-8x512.kld (run accQ8 first)"; exit 0; }
  echo "== reference: $(cat $KD/ref.txt)"
  case $PART in klG64) F=$HOME/models/Qwen4-35B-A3B-Q4_G64.gguf;; klIQ4) F=$HOME/models/Qwen4-35B-A3B-IQ4_NL.gguf;;
    klQ4K) F=$HOME/models/Qwen4-35B-A3B-Q4_K_M.gguf;; klQ40) F=$HOME/models/Qwen4-35B-A3B-Q4_0-fromBF16.gguf; [ -s "$F" ] || F=$Q40;; esac
  [ -s "$F" ] || { echo "missing $F"; exit 0; }
  ls -la "$F" | awk '{printf "== %s: %.2f GB\n", $9, $5/1e9}'
  t0=$(date +%s); out=$(mktemp)
  X=""; [ $PART = klG64 ] || X="-nr"; export GGML_SDOT_Q6=0   # Q4_K_M's Q6_K tensors: no int8-tile copy (memory)   # generic-path files: no repacked copy (memory headroom; their speed does not matter here)
  GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 5400 $B/bin/llama-perplexity -m $F $PIN $X -lm none -f $KD/ppl.txt -c 512 -b 512 --chunks 8 --kl-divergence-base $KD/ref-8x512.kld --kl-divergence > $out 2>&1
  grep -E "Final estimate|Mean +PPL|Mean +KLD|Median +KLD|99\.0% +KLD|Maximum KLD|Same top p|RMS Δp" $out | sed 's/  */ /g; s/^/   /'
  grep -qE "Mean +KLD" $out || tail -n 8 $out; echo "== took $(( $(date +%s) - t0 )) s"; rm -f $out ;;
dsVZ)
  # dsVY (FA microbench, causal last 1024 of Nkv): 3.4 / 9.3 / 28.5 / 62.0 ms at Nkv 1k / 2k / 4k / 8k (48 threads); at 8k
  # 226.8 / 114.2 / 62.0 ms on 12 / 24 / 48 threads (near-linear: not contention); IPC 1.3-1.5, backend stalls ~60%; per
  # 64-key tile and unit ~1000 L1D and ~450 L2D refills (~115 KB of the tile's 164 KB of f32 K + V from HBM), TLB walks low.
  # So each unit streams its K / V from memory with little reuse. GGML_SDOT_FA_NU=2 / 4: a thread runs NU consecutive query
  # blocks of one head together, tile by tile, so a K / V tile is read from memory once for NU units (the other reads hit
  # L1 / L2). Same operations per unit: bit-identical (emulator: test-fa identical for NU 1 and 4).
  # (1) FA microbench Nkv 2k / 8k: NU 1 / 2 / 4 (+ PMU=1 at 8k); (2) pp8192 / pp4096 / pp2048 -ub 1024, pp512: NU 1 / 2 / 4 / 1 ~30 min
  T=a64fx/tools/tl-analyze.py; D=/tmp/dsvz-$$; mkdir -p $D
  for sh in "256,16,2,1024,2048,48" "256,16,2,1024,8192,48"; do for nu in 1 2 4; do
    printf "== FA %s NU=%s: " "$sh" $nu; GGML_SDOT_FA_NU=$nu FA_NO_CHECK=1 FA_BENCH_SHAPE=$sh FA_BENCH_REPS=5 timeout -s KILL 300 $B/test-fa 2>&1 | grep FA_BENCH | sed 's/.*: //'
  done; done
  for nu in 1 4; do echo "== PMU FA Nkv 8192 NU=$nu"; GGML_SDOT_FA_NU=$nu GGML_PMU=1 GGML_PMU_FILE=$D/p.csv FA_NO_CHECK=1 FA_BENCH_SHAPE=256,16,2,1024,8192,48 FA_BENCH_REPS=3 timeout -s KILL 300 $B/test-fa > /dev/null 2>&1
    [ -s $D/p.csv ] && python3 $T pmu $D/p.csv 48 2>&1 | grep -E "^   op|FLASH_ATTN_EXT\[f32\] " | head -n 2 | cut -c1-200; rm -f $D/p.csv; done
  pp() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1200 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dsvz-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dsvz-$$.err | sed 's/^/      /'; }; }
  for a in "-p 8192 -b 8192 -ub 1024 -r 2" "-p 4096 -b 4096 -ub 1024 -r 2" "-p 2048 -b 2048 -ub 1024 -r 3" "-p 512 -b 512 -ub 512 -r 3"; do echo "== pp $a"
    for e in 1 2 4 1; do printf "   GGML_SDOT_FA_NU=%s  " $e; pp GGML_SDOT_FA_NU=$e $a; done; done
  rm -f /tmp/dsvz-$$.err; rm -rf $D ;;
dsVY)
  # dsVX: LI-T lightning indexer accepted (default on): op 16x faster, pp8192 685.3 vs 660.7 (+3.7%), pp4096 796.0 vs 779.1,
  # pp2048 868.5 vs 859.9, pp512 900.9 vs 893.6, KLD 0. FA_T_DC=64 rejected (no gain). (One base pp8192 run read 458.3: outlier.)
  # FA is still 24% at pp8192, ~75k cycles per 64-key tile at Nkv <= 2k and ~99k at 8k against ~40k estimated. FA microbench
  # (test-fa FA_BENCH_SHAPE, causal last-1024-of-Nkv, no reference check): time and per-op counters (GGML_PMU=1: IPC, stalls,
  # L1D / L2D refills; =3: TLB walks) at Nkv 1024 / 2048 / 4096 / 8192, 48 threads; Nkv 8192 also at 12 threads (one CMG) and
  # 24 threads: does per-thread efficiency drop with more threads (shared L2 / HBM / ring) or with Nkv alone?          ~10 min
  T=a64fx/tools/tl-analyze.py; D=/tmp/dsvy-$$; mkdir -p $D
  for sh in "256,16,2,1024,1024,48" "256,16,2,1024,2048,48" "256,16,2,1024,4096,48" "256,16,2,1024,8192,48" "256,16,2,1024,8192,24" "256,16,2,1024,8192,12"; do
    echo "######## FA $sh"
    FA_NO_CHECK=1 FA_BENCH_SHAPE=$sh FA_BENCH_REPS=5 timeout -s KILL 300 $B/test-fa 2>&1 | grep FA_BENCH
    for P in 1 3; do GGML_PMU=$P GGML_PMU_FILE=$D/p$P.csv FA_NO_CHECK=1 FA_BENCH_SHAPE=$sh FA_BENCH_REPS=3 timeout -s KILL 300 $B/test-fa > /dev/null 2>&1
      [ -s $D/p$P.csv ] && python3 $T pmu $D/p$P.csv ${sh##*,} 2>&1 | grep -E "^   op|FLASH" | head -n 3 | cut -c1-200; rm -f $D/p$P.csv; done; done
  rm -rf $D ;;
dsVX)
  # dsVW: FA-T CMG superblocks no gain (pp8192 660.6 vs 662.0, per-call FA times identical): FA at long context is not HBM-
  # bound; rejected (GGML_SDOT_FA_SB now default 0). Two independent
  # switches, A/B'd separately:
  # (A) GGML_SDOT_FA_T_DC=64: QK over 64-row slices of the head dimension (Q^T read 8 KB at a time, partial sums in ST);
  #     bit-identical (emulator). (B) GGML_LI_T=1: LI-T lightning indexer, heads as vector lanes, one horizontal sum per
  #     (token, key) instead of n_head dot-product calls; 1.33 s of 23.3 s at pp8192. test-li vs double reference OK
  #     (rel 1e-7), not bit-identical: KLD. (1) test-li (stock, LI_T) with LI_BENCH; (2) pp2048 / pp4096 / pp8192 -ub 1024,
  #     pp512: base / DC=64 / LI_T=1 / both / base; (3) op profile pp8192 with both (FA + LIGHTNING lines);
  #     (4) KLD LI_T=1 vs stock                                                                                       ~45 min
  for v in 0 1; do printf "== test-li GGML_LI_T=%s: " $v; GGML_LI_T=$v LI_BENCH_REPS=20 timeout -s KILL 900 $B/test-li 2>&1 | grep -E "LI_BENCH|ALL OK|FAIL" | tr '\n' ' '; echo; done
  pp() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1200 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dsvx-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dsvx-$$.err | sed 's/^/      /'; }; }
  for a in "-p 8192 -b 8192 -ub 1024 -r 2" "-p 4096 -b 4096 -ub 1024 -r 2" "-p 2048 -b 2048 -ub 1024 -r 3" "-p 512 -b 512 -ub 512 -r 3"; do echo "== pp $a"
    for e in "GGML_LI_T=0" "GGML_SDOT_FA_T_DC=64" "GGML_LI_T=1" "GGML_LI_T=1 GGML_SDOT_FA_T_DC=64" "GGML_LI_T=0"; do printf "   %-36s " "$e"; pp "$e" $a; done; done
  rm -f /tmp/dsvx-$$.err
  echo "== op profile pp8192 -ub 1024, GGML_LI_T=1 GGML_SDOT_FA_T_DC=64"
  GGML_LI_T=1 GGML_SDOT_FA_T_DC=64 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 1200 $BENCH -p 8192 -b 8192 -ub 1024 -n 0 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j] ~ /FLASH_ATTN|LIGHTNING|TOP_K|GGML_OP_PROF \(|TOTAL/) print L[j]}' | cut -c1-170
  D=/tmp/dsvx-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 --chunks 8"
  out=$(mktemp); env GGML_LI_T=0 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld > $out 2>&1
  grep -E "Final estimate" $out | sed 's/.*Final/== base (stock indexer): Final/'; rm -f $out
  out=$(mktemp); env GGML_LI_T=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence > $out 2>&1
  echo "-- LI_T=1"; grep -E "Mean +KLD|Maximum KLD|Same top p" $out | sed 's/  */ /g; s/^/     /'; grep -qE "Mean +KLD" $out || tail -n 6 $out | sed 's/^/     /'; rm -f $out
  rm -rf $D ;;
dsVW)
  # dsVV: FA-T 12-wide blocks no gain (pp2048 857 vs 859, pp4096 776 vs 780, pp8192 652.7 vs 654.5): rejected, 8 stays.
  # pp8192 -ub 1024 profile (thread 0, 23.3 s): FA ~5.5 s (~24%) at only 2.1 TFLOPS for Nkv 5-8k (3.5 at 2k), MoE gate/up 2.3 s,
  # dense M=12288 2.3 s, hc CUSTOM 1.9 s, GDN 1.4 s, LIGHTNING_INDEXER 1.3 s + TOP_K 0.4 s, PLE GET_ROWS 1.1 s. At 8k one head's
  # f32 K + V is 21 MB and each 32-row unit streams it from HBM on its own. GGML_SDOT_FA_SB=1 (default): a CMG's 12 threads take
  # 12 consecutive query blocks of the same head together, so each KV tile is loaded into that CMG's L2 once for 12 units.
  # Same arithmetic (emulator: test-fa identical). (1) test-fa; (2) pp2048 / pp4096 / pp8192 -ub 1024 and pp512: SB 1 / 0 / 1;
  # (3) FA op profile pp8192 SB 1 vs 0                                                                                ~35 min
  printf "== test-fa (defaults): "; timeout -s KILL 900 $B/test-fa 2>&1 | tail -n 1
  pp() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1200 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dsvw-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dsvw-$$.err | sed 's/^/      /'; }; }
  for a in "-p 2048 -b 2048 -ub 1024 -r 3" "-p 4096 -b 4096 -ub 1024 -r 2" "-p 8192 -b 8192 -ub 1024 -r 2" "-p 512 -b 512 -ub 512 -r 3"; do echo "== pp $a"
    for e in 1 0 1; do printf "   GGML_SDOT_FA_SB=%s  " $e; pp GGML_SDOT_FA_SB=$e $a; done; done
  rm -f /tmp/dsvw-$$.err
  for e in 1 0; do echo "== FA op profile pp8192 -ub 1024, GGML_SDOT_FA_SB=$e"
    GGML_SDOT_FA_SB=$e GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 1200 $BENCH -p 8192 -b 8192 -ub 1024 -n 0 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j] ~ /FLASH_ATTN|GGML_OP_PROF \(/) print L[j]}' | cut -c1-170; done ;;
dsVV)
  # dsVU: FA per-KV-head thread groups: FA 11.8 -> 9.7 ms per layer at Nkv 2048 (2.9 -> 3.5 TFLOPS), pp2048 860.1 vs 854.0,
  # pp4096 780.7 vs 774.0, pp512 898: accepted (default). Production focus is long prompts (agent / coding first requests,
  # 4k-16k): pp8192 joins the standard set. GGML_SDOT_FA_T_BLK=12: FA-T QK / PV blocks of 12 rows / columns (24 accumulators;
  # 8 = 16 accumulators leaves the 9-cycle FMLA latency exposed). Same arithmetic order (emulator: test-fa output identical).
  # (1) test-fa BLK 12; (2) pp2048 / pp4096 / pp8192 -ub 1024: BLK 12 / 8 / 12; (3) op profile pp8192 -ub 1024 (defaults,
  # top 22 ops): where long-prompt time goes                                                                          ~30 min
  printf "== test-fa FA_T_BLK=12: "; GGML_SDOT_FA_T_BLK=12 timeout -s KILL 900 $B/test-fa 2>&1 | tail -n 1
  pp() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 1200 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dsvv-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dsvv-$$.err | sed 's/^/      /'; }; }
  for a in "-p 2048 -b 2048 -ub 1024 -r 3" "-p 4096 -b 4096 -ub 1024 -r 2" "-p 8192 -b 8192 -ub 1024 -r 2"; do echo "== pp $a"
    for e in 12 8 12; do printf "   GGML_SDOT_FA_T_BLK=%s  " $e; pp GGML_SDOT_FA_T_BLK=$e $a; done; done
  rm -f /tmp/dsvv-$$.err
  echo "== op profile pp8192 -ub 1024 (defaults, last cumulative block)"
  GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 1200 $BENCH -p 8192 -b 8192 -ub 1024 -n 0 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++){ if(L[j]=="") continue; if(j<=26 || L[j] ~ /TOTAL/) print L[j]}}' | cut -c1-190 ;;
dsVU)
  # dsVT: FA-T (rows as lanes) FA 21.9 -> 11.4 ms per layer at Nkv 2048 (1.6 -> 3.0 TFLOPS; 5.0 at Nkv 1024), pp2048 852.9 vs
  # 807.5 (+5.6%), pp4096 775.0 vs 699.9 (+10.7%), pp512 ~ +0.6%, KLD 0.039 (this model's rounding-noise floor is 0.047-0.051):
  # accepted, default on. Nkv 2048 runs at 60% of the Nkv 1024 rate: both KV heads' f32 K + V (10.5 MB) exceed a CMG's 8 MB L2.
  # GGML_SDOT_FA_GRP=1 (default): thread group g (nth / Hkv threads = 2 CMGs) converts and processes only KV head g. Same
  # arithmetic per unit (emulator: identical test-fa errors). (1) test-fa; (2) pp2048 -ub 1024, pp4096 -ub 1024, pp512: GRP 1 /
  # 0 / 1; (3) FA op profile pp2048 GRP 1 vs 0                                                                         ~20 min
  printf "== test-fa (defaults): "; timeout -s KILL 900 $B/test-fa 2>&1 | tail -n 1
  pp() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 900 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dsvu-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dsvu-$$.err | sed 's/^/      /'; }; }
  for a in "-p 2048 -b 2048 -ub 1024 -r 3" "-p 4096 -b 4096 -ub 1024 -r 2" "-p 512 -b 512 -ub 512 -r 3"; do echo "== pp $a"
    for e in 1 0 1; do printf "   GGML_SDOT_FA_GRP=%s  " $e; pp GGML_SDOT_FA_GRP=$e $a; done; done
  rm -f /tmp/dsvu-$$.err
  for e in 1 0; do echo "== FA op profile pp2048 -ub 1024, GGML_SDOT_FA_GRP=$e"
    GGML_SDOT_FA_GRP=$e GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 600 $BENCH -p 2048 -b 2048 -ub 1024 -n 0 -r 2 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j] ~ /FLASH_ATTN|GGML_OP_PROF \(/) print L[j]}' | cut -c1-170; done ;;
dsVT)
  # dsVS (per-op PMU, pp2048 -ub 1024): FA IPC 1.05, 70% backend stalls, ~1800 L1D refills per 64-row KV tile and thread: the
  # row kernel's working set per tile (Q 32 KB, O 32 KB, K^T tile 64 KB, V tile 64 KB, S / mask 16 KB) cycles through the 64 KB
  # L1. (Other ops: MoE gate/up IPC 1.67, dense 1.94, hc CUSTOM 1.35, GDN 1.31, DCONV 0.43.) GGML_SDOT_FA_T=1: FA-T, the unit's
  # 32 rows as vector lanes: Q^T and O^T stay in L1, K / V rows broadcast-loaded and streamed once per tile, the online softmax
  # vectorized across rows, mask only built for tiles that have non-zero entries. Emulator: test-fa all OK, errors as the row
  # kernel's (not bit-identical: per-row sums in another order). (1) test-fa FA_T=1; (2) pp2048 -ub 1024, pp512, pp4096 -ub 1024:
  # FA_T 1 / 0 / 1; (3) FA op profile pp2048 FA_T 1 vs 0; (4) KLD FA_T=1 against FA_T=0                                  ~25 min
  printf "== test-fa FA_T=1: "; GGML_SDOT_FA_T=1 timeout -s KILL 900 $B/test-fa 2>&1 | tail -n 1
  pp() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 900 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dsvt-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dsvt-$$.err | sed 's/^/      /'; }; }
  for a in "-p 2048 -b 2048 -ub 1024 -r 3" "-p 512 -b 512 -ub 512 -r 3" "-p 4096 -b 4096 -ub 1024 -r 2"; do echo "== pp $a"
    for e in 1 0 1; do printf "   GGML_SDOT_FA_T=%s  " $e; pp GGML_SDOT_FA_T=$e $a; done; done
  rm -f /tmp/dsvt-$$.err
  for e in 1 0; do echo "== FA op profile pp2048 -ub 1024, GGML_SDOT_FA_T=$e"
    GGML_SDOT_FA_T=$e GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 600 $BENCH -p 2048 -b 2048 -ub 1024 -n 0 -r 2 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j] ~ /FLASH_ATTN|GGML_OP_PROF \(/) print L[j]}' | cut -c1-170; done
  D=/tmp/dsvt-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 --chunks 8"
  out=$(mktemp); env GGML_SDOT_FA_T=0 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld > $out 2>&1
  grep -E "Final estimate" $out | sed 's/.*Final/== base (FA row kernel): Final/'; rm -f $out
  out=$(mktemp); env GGML_SDOT_FA_T=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence > $out 2>&1
  echo "-- FA_T=1"; grep -E "Final estimate|Mean +KLD|Maximum KLD|Same top p" $out | sed 's/  */ /g; s/^/     /'; grep -qE "Mean +KLD" $out || tail -n 6 $out | sed 's/^/     /'; rm -f $out
  rm -rf $D ;;
dsVS)
  # dsVR: FA row-stride padding: FA 22.0 vs 23.2 ms per layer (-5%), pp512 879 vs 866 (+1.5%), pp4096 698.7 vs 688.6 (+1.5%),
  # pp2048 805 vs 802, KLD 0: kept (default). FA is still ~1.5 TFLOPS: my cycle model of its gemms (QK 8x2 blocks
  # latency-bound, PV 4x4) gives ~5 ms per layer, measured 22 ms. Before rewriting it: hardware counters per op for one
  # prefill run (GGML_PMU=1: IPC, backend/frontend stalls, L1D / L2D refills; =3: TLB walks), pp2048 -ub 1024    ~10 min
  D=/tmp/dsvs-$$; mkdir -p $D
  for P in 1 3; do echo "######## GGML_PMU=$P pp2048 -ub 1024 (skip 2 graphs)"
    GGML_PMU=$P GGML_PMU_SKIP=2 GGML_PMU_FILE=$D/pmu$P.csv timeout -s KILL 600 $BENCH -p 2048 -b 2048 -ub 1024 -n 0 -r 1 2>&1 | grep -E "GGML_PMU" | head -n 3
    [ -s $D/pmu$P.csv ] && python3 a64fx/tools/tl-analyze.py pmu $D/pmu$P.csv 48 2>&1 | head -n 4
    [ -s $D/pmu$P.csv ] && python3 a64fx/tools/tl-analyze.py pmu $D/pmu$P.csv 48 2>&1 | grep -E "FLASH|MUL_MAT|CUSTOM|GATED|GET_ROWS|DCONV|LIGHTNING|HC_POST|^   op" | head -n 24 | cut -c1-230; done
  rm -rf $D ;;
dsVR)
  # dsVP: ASM 8 (zero by load) balances the FP pipes (FLA 78 -> 72%) but pp2048 797.6 vs 801.2, pp512 879.4 vs 881.1; ASM 9 worse
  # (791.8 / 853.0): both rejected, ASM 6 stays. dsVQ timeline (pp2048 -ub 1024, 2nd ubatch, 1.37 s): 94% useful, no real
  # SET_ROWS wait (an OP_PROF artifact); FA 232 ms (17%: 23 ms per layer, ~1.1 TFLOPS = ~18% of f32 peak). Cause found in fa.cpp:
  # the f32 K^T copy has rows Npad floats apart (8 KB at Npad 2048), and the QK gemm reads 256 of them per 32-column block: in
  # A64FX's L1D (64 sets of 256 B lines, 4-way) they all map to 2 sets -> conflict misses on every B load. V rows (1 KB) map to
  # 16 sets. GGML_SDOT_FA_PAD=1 (default now): both strides padded to an odd number of lines. Same arithmetic: bit-identical.
  # (1) test-fa; (2) pp2048 -ub 1024, pp512, pp4096 -ub 1024: PAD 1 / 0 / 1; (3) FA op profile pp2048 PAD 1 vs 0;
  # (4) KLD PAD 1 against PAD 0                                                                                         ~25 min
  printf "== test-fa: "; timeout -s KILL 900 $B/test-fa 2>&1 | tail -n 1
  pp() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 900 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dsvr-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dsvr-$$.err | sed 's/^/      /'; }; }
  for a in "-p 2048 -b 2048 -ub 1024 -r 3" "-p 512 -b 512 -ub 512 -r 3" "-p 4096 -b 4096 -ub 1024 -r 2"; do echo "== pp $a"
    for e in 1 0 1; do printf "   GGML_SDOT_FA_PAD=%s  " $e; pp GGML_SDOT_FA_PAD=$e $a; done; done
  rm -f /tmp/dsvr-$$.err
  for e in 1 0; do echo "== FA op profile pp2048 -ub 1024, GGML_SDOT_FA_PAD=$e"
    GGML_SDOT_FA_PAD=$e GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 600 $BENCH -p 2048 -b 2048 -ub 1024 -n 0 -r 2 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j] ~ /FLASH_ATTN|GGML_OP_PROF \(/) print L[j]}' | cut -c1-170; done
  D=/tmp/dsvr-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 --chunks 8"
  out=$(mktemp); env GGML_SDOT_FA_PAD=0 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld > $out 2>&1
  grep -E "Final estimate" $out | sed 's/.*Final/== base (FA unpadded): Final/'; rm -f $out
  out=$(mktemp); env GGML_SDOT_FA_PAD=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence > $out 2>&1
  echo "-- FA_PAD=1"; grep -E "Mean +KLD|Maximum KLD|Same top p" $out | sed 's/  */ /g; s/^/     /'; grep -qE "Mean +KLD" $out || tail -n 6 $out | sed 's/^/     /'; rm -f $out
  rm -rf $D ;;
dsVQ)
  # dsVO (pp2048 -ub 1024 op profile, thread 0, 9.59 s): MUL_MAT_ID gate/up 1099 ms, dense 1048, CUSTOM (hc) 958, FA 1119
  # (1.5-2.4 TOPS), GDN 676, MoE down 654, PLE GET_ROWS 510 (direct I/O), and SET_ROWS with 1.3 ms of work but 497 ms of
  # barrier wait (absent at pp512). Noise: pp2048 802.8 / 801.1 (sd <= 1), pp512 873.4 / 880.7. Where does the SET_ROWS wait
  # come from, and how much of each op is imbalance vs useful work? (1) GGML_TL timeline of pp2048 -ub 1024, graphs 2 and 4
  # (the second ubatch sees nkv 2048); (2) GGML_HC_PP_PROF phase split                                                  ~8 min
  T=a64fx/tools/tl-analyze.py; D=/tmp/dsvq-$$; mkdir -p $D
  for K in 2 4; do echo "######## timeline pp2048 -ub 1024, graph $K"
    GGML_TL=$K GGML_TL_FILE=$D/tl$K.csv timeout -s KILL 600 $BENCH -p 2048 -b 2048 -ub 1024 -n 0 -r 1 > /dev/null 2>&1
    [ -s $D/tl$K.csv ] || { echo "   no timeline file"; continue; }
    python3 $T tl $D/tl$K.csv 2>&1 | sed -n '1,5p;/^== by op/,/^== node span/p' | head -n 34
    python3 $T tl $D/tl$K.csv 2>&1 | sed -n '/^== work per thread/,/^== work per CMG/p;/^== top 20 nodes/,$p' | head -n 26; done
  echo "######## GGML_HC_PP_PROF pp2048 -ub 1024"
  GGML_HC_PP_PROF=1 timeout -s KILL 600 $BENCH -p 2048 -b 2048 -ub 1024 -n 0 -r 1 2>&1 >/dev/null | grep -A5 "GGML_HC_PP_PROF" | tail -n 6
  rm -rf $D ;;
dsVP)
  # Survey (LLVM A64FX scheduling model; syoyo's A64FX int8 SDOT notes, 90% of peak): DUP/MOV immediate runs on FLA only,
  # MOVPRFX is a separate FL op (not fused). ASM 6 spends 24 MOV #0 (FLA) + 32 MOVPRFX per 64-block: ~10% of its FL ops, and
  # dsVN shows FLA 79% vs FLB 71% busy. ASM 8 = 6 with accumulators zeroed by loads from a zero vector; ASM 9 = 8 + lo nibble by
  # AND with a 0x0f mask register (no MOVPRFX), one x register, d / ds reloaded per unit. Bit-identical (emulator).
  # (1) bench-kern + PMU 2x12: ASM 6 / 8 / 9; (2) test-sdot K12 + GLUPP ASM 8 / 9; (3) pp2048 -ub 1024 and pp512 r=3:
  # ASM 6 / 8 / 9 / 6; (4) KLD ASM 8, 9 against SCVTF kern_p                                                         ~20 min
  echo "== bench-kern + PMU, q4_g64 packed, data in L1"
  for r in "51 52" "56 58"; do set -- $r; BK_PMU=1 BK_FROM=$1 BK_TO=$2 BK_G64=1 timeout -s KILL 600 $B/bench-kern 48 64 100000 2>&1 | awk '/pre-unpacked/{exit} {print}' | grep -E "ASM|pmu" | sed 's/^/   /'; done
  printf "== test-sdot K12 + GLUPP, ASM 8 / 9: "; for a in 8 9; do for m in SDOT_TEST_K12 SDOT_TEST_GLUPP; do env GGML_SDOT_PK_ASM=$a GGML_SDOT_Q4=1 $m=1 timeout -s KILL 900 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; done; done; echo
  pp() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 600 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dsvp-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dsvp-$$.err | sed 's/^/      /'; }; }
  for a in "-p 2048 -b 2048 -ub 1024" "-p 512 -b 512 -ub 512"; do echo "== pp $a (r=3)"
    for e in 6 8 9 6; do printf "   GGML_SDOT_PK_ASM=%s  " $e; pp GGML_SDOT_PK_ASM=$e $a -r 3; done; done
  rm -f /tmp/dsvp-$$.err
  D=/tmp/dsvp-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 --chunks 8"
  out=$(mktemp); env GGML_SDOT_PK_ASM=0 GGML_SDOT_PK_FSUB=0 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld > $out 2>&1
  grep -E "Final estimate" $out | sed 's/.*Final/== base (kern_p, SCVTF): Final/'; rm -f $out
  for a in 8 9; do out=$(mktemp); env GGML_SDOT_PK_ASM=$a GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence > $out 2>&1
    echo "-- ASM=$a"; grep -E "Mean +KLD|Maximum KLD|Same top p" $out | sed 's/  */ /g; s/^/     /'; grep -qE "Mean +KLD" $out || tail -n 6 $out | sed 's/^/     /'; rm -f $out; done
  rm -rf $D ;;
dsVO)
  # dsVN: ASM 7 (ilv epilogue, 2x8 / 2x10) no gain: FLA/FLB busy and FL_COMP_WAIT unchanged (15%), pp2048 785 (TG 10) vs
  # 803 (ASM 6 TG 12), pp512 856 vs 881; TG 12 stays best. The kernel deep dive is at diminishing returns (ASM 3 +4.5%,
  # ASM 6 +2%, ASM 7 -2%). Before the next target: where prefill time goes now at the defaults (ASM 6), and how noisy pp2048
  # is (dsVN measured ASM 6 TG 12 at 803.1 and 747.3 in one job). (1) op profile pp512 and pp2048 -ub 1024;
  # (2) pp2048 -ub 1024 r=5, twice; pp512 r=5, twice                                                                  ~15 min
  timeout -s KILL 300 $BENCH -p 64 -n 0 -r 1 > /dev/null 2>&1
  for a in "-p 512 -b 512 -ub 512" "-p 2048 -b 2048 -ub 1024"; do echo "== op profile $a (last cumulative block)"
    GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 600 $BENCH $a -n 0 -r 3 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++){ if(L[j]=="") continue; if(j<=45 || L[j] ~ /roofline|category|TOTAL/) print L[j]}}' | cut -c1-200; done
  echo "== HC_PP phase profile pp2048 -ub 1024"; GGML_HC_PP_PROF=1 timeout -s KILL 600 $BENCH -p 2048 -b 2048 -ub 1024 -n 0 -r 1 2>&1 >/dev/null | grep -iE "hc_pp|hc pp|phase" | tail -n 6 | cut -c1-200
  pp() { env GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH "$@" -n 0 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.1f tok/s (sd %.1f)' % (json.loads(l)['avg_ts'], json.loads(l)['stddev_ts'])) for l in sys.stdin if l.startswith('{')]"; }
  for i in 1 2; do printf "== pp2048 -ub 1024 r=5 #%d  " $i; pp -p 2048 -b 2048 -ub 1024 -r 5; printf "== pp512 r=5 #%d          " $i; pp -p 512 -b 512 -ub 512 -r 5; done ;;
dsVN)
  # dsVM: ASM 6 (chain2 + weight L1 pf + SCVTF first) pp2048 800.6 / pp512 878.3 vs ASM 3 787.8 / 857.9, KLD 0: default 6.
  # PMU (ASM 6, 2x12): FLA 77% / FLB 70%, FL_COMP_WAIT 16%: per 64-block ~385 cycles for 384 SDOTs (ideal 192 + ~80 other FP
  # ops). The 24 epilogue chains sit alone between blocks; the in-order ROB cannot reach the next block's SDOTs past them.
  # ASM 7 = ilv: block b's float step inside block b+1's first SDOT group, token by token (read + zero the accumulators right
  # before that token's first SDOT), dd = dw * d computed during groups 1.., next block's raw weights loaded in the last group.
  # Needs 2 x TK <= 10 registers -> GGML_SDOT_PK_TG=8 / 10. Bit-identical (emulator; a deliberate bug fails the test).
  # (1) bench-kern + PMU: ASM 6 2x12, chain2pf 2x8 / ilv 2x8, chain2pf 2x10 / ilv 2x10; (2) test-sdot K12 + GLUPP ASM 7 at
  # TG 8 / 10; (3) pp2048 -ub 1024 and pp512 r=3: ASM 6 TG 12 / ASM 7 TG 10 / ASM 7 TG 8 / ASM 6 TG 10 / ASM 6 TG 8 / ASM 6
  # TG 12; (4) KLD ASM 7 TG 10, TG 8 against SCVTF kern_p                                                                ~25 min
  echo "== bench-kern + PMU, q4_g64 packed, data in L1"
  BK_PMU=1 BK_FROM=51 BK_TO=56 BK_G64=1 timeout -s KILL 900 $B/bench-kern 48 64 100000 2>&1 | awk '/pre-unpacked/{exit} {print}' | grep -E "ASM|pmu" | sed 's/^/   /'
  printf "== test-sdot K12 + GLUPP, ASM 7 TG 8 / 10: "; for g in 8 10; do for m in SDOT_TEST_K12 SDOT_TEST_GLUPP; do env GGML_SDOT_PK_ASM=7 GGML_SDOT_PK_TG=$g GGML_SDOT_Q4=1 $m=1 timeout -s KILL 900 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; done; done; echo
  pp() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 600 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dsvn-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dsvn-$$.err | sed 's/^/      /'; }; }
  for a in "-p 2048 -b 2048 -ub 1024" "-p 512 -b 512 -ub 512"; do echo "== pp $a (r=3)"
    for e in "GGML_SDOT_PK_ASM=6 GGML_SDOT_PK_TG=12" "GGML_SDOT_PK_ASM=7 GGML_SDOT_PK_TG=10" "GGML_SDOT_PK_ASM=7 GGML_SDOT_PK_TG=8" \
             "GGML_SDOT_PK_ASM=6 GGML_SDOT_PK_TG=10" "GGML_SDOT_PK_ASM=6 GGML_SDOT_PK_TG=8" "GGML_SDOT_PK_ASM=6 GGML_SDOT_PK_TG=12"; do
      printf "   %-40s " "$e"; pp "$e" $a -r 3; done; done
  rm -f /tmp/dsvn-$$.err
  D=/tmp/dsvn-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 --chunks 8"
  out=$(mktemp); env GGML_SDOT_PK_ASM=0 GGML_SDOT_PK_FSUB=0 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld > $out 2>&1
  grep -E "Final estimate" $out | sed 's/.*Final/== base (kern_p, SCVTF): Final/'; rm -f $out
  for g in 10 8; do out=$(mktemp); env GGML_SDOT_PK_ASM=7 GGML_SDOT_PK_TG=$g GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence > $out 2>&1
    echo "-- ASM=7 TG=$g"; grep -E "Mean +KLD|Maximum KLD|Same top p" $out | sed 's/  */ /g; s/^/     /'; grep -qE "Mean +KLD" $out || tail -n 6 $out | sed 's/^/     /'; rm -f $out; done
  rm -rf $D ;;
dsVM)
  # dsVL: pipelined unpack (ASM 3) pp2048 784.5 vs 756, pp512 856.9 vs 818.5, 12.45k vs 13.98k cycles, KLD 0: now the default.
  # Left: FL_COMP_WAIT 17% (epilogue chains), LD_COMP_WAIT 11% with L1-miss load waits 9% (2 tiles x 64 blocks x 256 B of
  # weights + 48 KB of records do not fit 64 KB of L1). ASM 5 = 3 + L1 prefetch of the next 64-block's weights; ASM 6 = 5 +
  # all 24 SCVTFs ahead of the epilogue chains. Bit-identical (emulator). (1) bench-kern + PMU 2x12: kern_p / ASM 3 / 5 / 6;
  # (2) test-sdot K12 + GLUPP with ASM 5, 6; (3) pp2048 -ub 1024 and pp512 r=3: ASM 0 / 3 / 5 / 6 / 3; (4) KLD ASM 3 (default),
  # 5, 6 against SCVTF kern_p                                                                                             ~20 min
  echo "== bench-kern + PMU, q4_g64 packed, data in L1"
  for r in "19 20" "46 47" "50 52"; do set -- $r; BK_PMU=1 BK_FROM=$1 BK_TO=$2 BK_G64=1 timeout -s KILL 600 $B/bench-kern 48 64 100000 2>&1 | awk '/pre-unpacked/{exit} {print}' | grep -E "PK 2x12|ASM|pmu" | sed 's/^/   /'; done
  printf "== test-sdot K12 + GLUPP, ASM 5 / 6: "; for a in 5 6; do for m in SDOT_TEST_K12 SDOT_TEST_GLUPP; do env GGML_SDOT_PK_ASM=$a GGML_SDOT_Q4=1 $m=1 timeout -s KILL 900 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; done; done; echo
  pp() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 600 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dsvm-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dsvm-$$.err | sed 's/^/      /'; }; }
  for a in "-p 2048 -b 2048 -ub 1024" "-p 512 -b 512 -ub 512"; do echo "== pp $a (r=3)"
    for e in 0 3 5 6 3; do printf "   GGML_SDOT_PK_ASM=%s  " $e; pp GGML_SDOT_PK_ASM=$e $a -r 3; done; done
  rm -f /tmp/dsvm-$$.err
  D=/tmp/dsvm-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 --chunks 8"
  out=$(mktemp); env GGML_SDOT_PK_ASM=0 GGML_SDOT_PK_FSUB=0 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld > $out 2>&1
  grep -E "Final estimate" $out | sed 's/.*Final/== base (kern_p, SCVTF): Final/'; rm -f $out
  for a in 3 5 6; do out=$(mktemp); env GGML_SDOT_PK_ASM=$a GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence > $out 2>&1
    echo "-- ASM=$a"; grep -E "Mean +KLD|Maximum KLD|Same top p" $out | sed 's/  */ /g; s/^/     /'; grep -qE "Mean +KLD" $out || tail -n 6 $out | sed 's/^/     /'; rm -f $out; done
  rm -rf $D ;;
dsVL)
  # dsVK (one core): pure SDOT needs >= 20 independent accumulators (4 acc 2.25 cycles/SDOT = 9-cycle latency; 24 acc 0.50);
  # the ld1rw per 2 SDOTs costs 7% (0.535); adding the 4-bit unpack costs ~30% at 24 accumulators (0.688, FL_COMP_WAIT 21%):
  # SDOTs wait for the AND/LSR result. kern_p (and the dsVJ asm) load the raw weights and unpack them right before each group,
  # 8 times per 64-block. GGML_SDOT_PK_ASM=3 / 4 (chain / staged epilogue): unpack pipelined: raw(j+1) loaded at the start of
  # lo(j), hi(j) = raw(j) >> 4 at the start of lo(j), lo(j+1) = raw(j+1) & 15 inside hi(j): every unpack 12+ cycles ahead of
  # its first SDOT. Bit-identical (emulator tests identical). (1) bench-kern + PMU: kern_p, ASM 1, ASM 3 / 4 2x12 and 2x10;
  # (2) test-sdot K12 + GLUPP ASM 3 / 4; (3) pp2048 -ub 1024 and pp512 r=3: ASM 0 / 1 / 3 / 4 / 0; (4) KLD ASM 3, 4 vs kern_p ~20 min
  echo "== bench-kern + PMU, q4_g64 packed, data in L1"
  for r in "19 20" "42 43" "46 50"; do set -- $r; BK_PMU=1 BK_FROM=$1 BK_TO=$2 BK_G64=1 timeout -s KILL 600 $B/bench-kern 48 64 100000 2>&1 | awk '/pre-unpacked/{exit} {print}' | grep -E "PK 2x12|ASM|pmu" | sed 's/^/   /'; done
  printf "== test-sdot K12 + GLUPP, ASM 3 / 4: "; for a in 3 4; do for m in SDOT_TEST_K12 SDOT_TEST_GLUPP; do env GGML_SDOT_PK_ASM=$a GGML_SDOT_Q4=1 $m=1 timeout -s KILL 900 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; done; done; echo
  pp() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 600 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dsvl-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dsvl-$$.err | sed 's/^/      /'; }; }
  for a in "-p 2048 -b 2048 -ub 1024" "-p 512 -b 512 -ub 512"; do echo "== pp $a (r=3)"
    for e in 0 1 3 4 0; do printf "   GGML_SDOT_PK_ASM=%s  " $e; pp GGML_SDOT_PK_ASM=$e $a -r 3; done; done
  rm -f /tmp/dsvl-$$.err
  D=/tmp/dsvl-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 --chunks 8"
  out=$(mktemp); env GGML_SDOT_PK_FSUB=0 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld > $out 2>&1
  grep -E "Final estimate" $out | sed 's/.*Final/== base (kern_p, SCVTF): Final/'; rm -f $out
  for a in 3 4; do out=$(mktemp); env GGML_SDOT_PK_ASM=$a GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence > $out 2>&1
    echo "-- ASM=$a"; grep -E "Mean +KLD|Maximum KLD|Same top p" $out | sed 's/  */ /g; s/^/     /'; grep -qE "Mean +KLD" $out || tail -n 6 $out | sed 's/^/     /'; rm -f $out; done
  rm -rf $D ;;
dsVK)
  # dsVJ: hand-scheduled asm with kern_p's order: 13.7k vs 14.0k cycles per call, FL_COMP_WAIT unchanged at 24%; pp2048 765.5 vs
  # 758, pp512 832 vs 820 (+1-1.5%), KLD 0. Clean registers are not it. Next question: how many independent accumulators the
  # A64FX needs to issue SDOT on both FP pipes every cycle (2x12 gives 24, one SDOT on each per group = 12 cycles apart): pure
  # SDOT loops with 4..26 accumulators, then with the kernel's ld1rw per 2 SDOTs, then with its 4-bit unpack too        ~2 min
  BK_TP=1 timeout -s KILL 300 $B/bench-kern 2>&1 | sed 's/^/   /' ;;
dsVJ)
  # Hand-scheduled inline asm for kern_p's q4_g64 2-tile loop (a64fx/tools/gen-kern-pa.py -> sdot/kern-pa.inc): every register
  # placed by hand (24 accumulators, weights, raw, broadcasts; no pointer reloads, no spills), same operations on the same
  # values as kern_p's SCVTF float step: bit-identical (emulator tests print identical output). GGML_SDOT_PK_ASM=1: epilogue
  # as kern_p (one chain per tile x token); =2: products dw*d computed into L1 before the block's SDOTs, epilogue in batches
  # of 3 units by stage. (1) bench-kern with A64FX PMU: kern_p 2x12 vs ASM 2x12 / 2x10 chain / staged; (2) test-sdot K12 + GLUPP
  # with ASM 1 and 2; (3) pp2048 -ub 1024 and pp512 r=3: ASM 0 / 1 / 2 / 0; (4) KLD ASM 1 and 2 against SCVTF kern_p (must
  # be exactly 0)                                                                                                         ~18 min
  echo "== bench-kern + PMU, q4_g64 packed, data in L1"
  for r in "19 20" "42 46"; do set -- $r; BK_PMU=1 BK_FROM=$1 BK_TO=$2 BK_G64=1 timeout -s KILL 600 $B/bench-kern 48 64 100000 2>&1 | grep -E "PK 2x12|ASM|pmu" | grep -v "PK_U8" | head -n 12 | sed 's/^/   /'; done
  printf "== test-sdot K12 + GLUPP, ASM 1 / 2: "; for a in 1 2; do for m in SDOT_TEST_K12 SDOT_TEST_GLUPP; do env GGML_SDOT_PK_ASM=$a GGML_SDOT_Q4=1 $m=1 timeout -s KILL 900 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; done; done; echo
  pp() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 600 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dsvj-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dsvj-$$.err | sed 's/^/      /'; }; }
  for a in "-p 2048 -b 2048 -ub 1024" "-p 512 -b 512 -ub 512"; do echo "== pp $a (r=3)"
    for e in 0 1 2 0; do printf "   GGML_SDOT_PK_ASM=%s  " $e; pp GGML_SDOT_PK_ASM=$e $a -r 3; done; done
  rm -f /tmp/dsvj-$$.err
  D=/tmp/dsvj-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 --chunks 8"
  out=$(mktemp); env GGML_SDOT_PK_FSUB=0 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld > $out 2>&1
  grep -E "Final estimate" $out | sed 's/.*Final/== base (kern_p, SCVTF): Final/'; rm -f $out
  for a in 1 2; do out=$(mktemp); env GGML_SDOT_PK_ASM=$a GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence > $out 2>&1
    echo "-- ASM=$a"; grep -E "Mean +KLD|Maximum KLD|Same top p" $out | sed 's/  */ /g; s/^/     /'; grep -qE "Mean +KLD" $out || tail -n 6 $out | sed 's/^/     /'; rm -f $out; done
  rm -rf $D ;;
dsVI)
  # dsVH: the real float step batched by stage (FSUB=3) is slower (2x12 40% of peak, pp2048 680 vs 758), bit-identical (KLD 0),
  # while the same batching without the res load ran at 93%, and the res load-add-store alone (no FP op) at 35% packed / 69%
  # pre-unpacked. Guessing has run out: A64FX cycle accounting (perf raw events: commit-blocked-by-load / -by-FP / -by-integer,
  # 0- and 1-instruction-commit cycles, FLA / FLB pipe busy, L1-miss load waits, store queue full) on one core for every
  # kern_p variant, packed and pre-unpacked                                                                                ~5 min
  printf "== perf_event_paranoid: "; cat /proc/sys/kernel/perf_event_paranoid
  BK_PMU=1 BK_FROM=19 BK_G64=1 timeout -s KILL 900 $B/bench-kern 48 64 100000 2>&1 | grep -E "==|PK 2x|pmu|BK_PMU" | sed 's/^/   /' ;;
dsVH)
  # dsVG (2x12 q4_g64, L1): the float step's FP ops alone 38% of peak in clang's per-unit chains, 95% batched by stage; the res
  # round trip alone 35%. So: the float step by stage over all 24 units (all FSUBs; all res + sf * (dw*d), the products dw*d
  # computed into L1 before the block's SDOTs while registers are free; all + mw*ds; all stores): GGML_SDOT_PK_FSUB=3, the same
  # operations on the same values as now, bit-identical (emulator tests print identical output). (1) bench-kern incl. 2x12 /
  # 2x8 staged; (2) test-sdot K12 + GLUPP with FSUB=3; (3) pp2048 -ub 1024 and pp512 r=3 mirrored FSUB 1/3/3/1; (4) KLD FSUB=3
  # against SCVTF (must be exactly 0); (5) timeline, FSUB=3                                                               ~16 min
  echo "== bench-kern, q4_g64 2x12 variants, data in L1"; BK_FROM=19 BK_G64=1 timeout -s KILL 600 $B/bench-kern 48 64 200000 2>&1 | grep -E "==|PK 2x" | sed 's/^/   /'
  printf "== test-sdot K12 + GLUPP, FSUB=3: "; for m in SDOT_TEST_K12 SDOT_TEST_GLUPP; do env GGML_SDOT_PK_FSUB=3 GGML_SDOT_Q4=1 $m=1 timeout -s KILL 900 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; done; echo
  pp() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 600 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dsvh-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dsvh-$$.err | sed 's/^/      /'; }; }
  for a in "-p 2048 -b 2048 -ub 1024" "-p 512 -b 512 -ub 512"; do echo "== pp $a (r=3)"
    for e in 1 3 3 1; do printf "   GGML_SDOT_PK_FSUB=%s  " $e; pp GGML_SDOT_PK_FSUB=$e $a -r 3; done; done
  rm -f /tmp/dsvh-$$.err
  D=/tmp/dsvh-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 --chunks 8"
  out=$(mktemp); env GGML_SDOT_PK_FSUB=0 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld > $out 2>&1
  grep -E "Final estimate" $out | sed 's/.*Final/== base (FSUB=0): Final/'; rm -f $out
  out=$(mktemp); env GGML_SDOT_PK_FSUB=3 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence > $out 2>&1
  echo "-- FSUB=3 (staged)"; grep -E "Mean +PPL\(Q\)/PPL|Mean +KLD|Maximum KLD|Same top p" $out | sed 's/  */ /g; s/^/     /'; grep -qE "Mean +KLD" $out || tail -n 6 $out | sed 's/^/     /'; rm -f $out
  rm -rf $D
  echo "== timeline, one 1024-token prefill graph, FSUB=3"
  T=a64fx/tools/tl-analyze.py; D=/tmp/dsvhtl-$$; mkdir -p $D
  GGML_SDOT_PK_FSUB=3 GGML_TL=2 GGML_TL_FILE=$D/tl.csv GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 1024 -b 1024 -ub 1024 -n 0 -r 1 > /dev/null 2>&1
  [ -s $D/tl.csv ] && python3 $T tl $D/tl.csv | sed -n '1,4p;/^== by op/,/^== node span/p' | head -n 14 | sed 's/^/   /' || echo "   no timeline written"
  rm -rf $D ;;
dsVG)
  # dsVF: pipelining the float step into the next block's SDOT groups is far slower (20% of peak; pp2048 472 vs 757), results
  # bit-identical (KLD 0): with chains in the SDOT stream, every stalled FSUB -> FMLA -> FMLA chain holds the SDOTs behind it.
  # clang emits each (tile, token) as one back-to-back chain (FSUB, FMAD, FMLA on one register, store), 3 x 9-cycle FP latency.
  # Bench-only split of the cost, 2x12 q4_g64 on L1 data: the FP ops without the res load / the res load-add-store without FP ops
  # / the FP ops batched by stage (all FSUBs, then all FMULs, ...: 24 independent ops between dependent ones); 2x8 with no float
  # step and as now (16 accumulators leave ~11 registers for a staged float step)                                          ~3 min
  BK_FROM=19 BK_G64=1 timeout -s KILL 600 $B/bench-kern 48 64 200000 2>&1 | grep -E "==|PK 2x" | sed 's/^/   /' ;;
dsVF)
  # dsVE: no SCVTF (FSUB) is bit-identical (KLD 0) but the same 48% on one thread (48 threads 10.36 -> 10.97 TOPS; pp2048 ~+1%,
  # pp512 =): the conversion is not the cost. Now default (GGML_SDOT_PK_FSUB=1). With "no float step" at 85-90% and every
  # cheaper float step at 46-48%, the cost is the chains (load res, FSUB, FMLA, FMLA, store) queued behind the SDOTs that feed
  # them at each block's end. GGML_SDOT_PK_FSUB=2: the float step of block b runs during block b+1, 1-2 (tile, token) units
  # after each of its 16 SDOT groups (int sums and fp32 weight scales parked in L1), same ops in the same order: bit-identical.
  # (1) bench-kern 2x12 / 2x11 pipelined; (2) test-sdot K12 + GLUPP with FSUB=2; (3) pp2048 -ub 1024 and pp512 r=3 mirrored
  # FSUB 1/2/2/1; (4) KLD FSUB=2 against SCVTF (must be exactly 0); (5) timeline, FSUB=2                                 ~16 min
  echo "== bench-kern, q4_g64 2x12 variants, data in L1"; BK_FROM=19 BK_G64=1 timeout -s KILL 600 $B/bench-kern 48 64 200000 2>&1 | grep -E "==|PK 2x12" | sed 's/^/   /'
  printf "== test-sdot K12 + GLUPP, FSUB=2: "; for m in SDOT_TEST_K12 SDOT_TEST_GLUPP; do env GGML_SDOT_PK_FSUB=2 GGML_SDOT_Q4=1 $m=1 timeout -s KILL 900 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; done; echo
  pp() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 600 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dsvf-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dsvf-$$.err | sed 's/^/      /'; }; }
  for a in "-p 2048 -b 2048 -ub 1024" "-p 512 -b 512 -ub 512"; do echo "== pp $a (r=3)"
    for e in 1 2 2 1; do printf "   GGML_SDOT_PK_FSUB=%s  " $e; pp GGML_SDOT_PK_FSUB=$e $a -r 3; done; done
  rm -f /tmp/dsvf-$$.err
  D=/tmp/dsvf-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 --chunks 8"
  out=$(mktemp); env GGML_SDOT_PK_FSUB=0 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld > $out 2>&1
  grep -E "Final estimate" $out | sed 's/.*Final/== base (FSUB=0): Final/'; rm -f $out
  out=$(mktemp); env GGML_SDOT_PK_FSUB=2 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence > $out 2>&1
  echo "-- FSUB=2 (pipelined)"; grep -E "Mean +PPL\(Q\)/PPL|Mean +KLD|Maximum KLD|Same top p" $out | sed 's/  */ /g; s/^/     /'; grep -qE "Mean +KLD" $out || tail -n 6 $out | sed 's/^/     /'; rm -f $out
  rm -rf $D
  echo "== timeline, one 1024-token prefill graph, FSUB=2"
  T=a64fx/tools/tl-analyze.py; D=/tmp/dsvftl-$$; mkdir -p $D
  GGML_SDOT_PK_FSUB=2 GGML_TL=2 GGML_TL_FILE=$D/tl.csv GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 1024 -b 1024 -ub 1024 -n 0 -r 1 > /dev/null 2>&1
  [ -s $D/tl.csv ] && python3 $T tl $D/tl.csv | sed -n '1,4p;/^== by op/,/^== node span/p' | head -n 14 | sed 's/^/   /' || echo "   no timeline written"
  rm -rf $D ;;
dsVE)
  # dsVD: deferring the float step is slower (bench 27% of peak, pp2048 569 vs 753), results bit-identical (KLD 0.000000). Its
  # flush is ~21 cycles per (tile, token, block) with nothing to overlap: SCVTF is the slow op (cutting FMUL/FMLA gained nothing,
  # dropping SCVTF too gave 85-87%). GGML_SDOT_PK_FSUB=1: no SCVTF; accumulators start at 0x4B400000 so the int32 sum sits in
  # the mantissa of 1.5 * 2^23 and one FSUB gives float(s) exactly (bit-identical). (1) bench-kern 2x12 incl. "FSUB";
  # (2) test-sdot K12 + GLUPP with FSUB=1; (3) pp2048 -ub 1024 and pp512 r=3 mirrored FSUB 0/1/1/0; (4) KLD FSUB=1 against 0
  # (must be exactly 0); (5) timeline, FSUB=1                                                                            ~16 min
  echo "== bench-kern, q4_g64 2x12 variants, data in L1"; BK_FROM=19 BK_G64=1 timeout -s KILL 600 $B/bench-kern 48 64 200000 2>&1 | grep -E "==|PK 2x12" | sed 's/^/   /'
  printf "== test-sdot K12 + GLUPP, FSUB=1: "; for m in SDOT_TEST_K12 SDOT_TEST_GLUPP; do env GGML_SDOT_PK_FSUB=1 GGML_SDOT_Q4=1 $m=1 timeout -s KILL 900 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; done; echo
  pp() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 600 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dsve-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dsve-$$.err | sed 's/^/      /'; }; }
  for a in "-p 2048 -b 2048 -ub 1024" "-p 512 -b 512 -ub 512"; do echo "== pp $a (r=3)"
    for e in 0 1 1 0; do printf "   GGML_SDOT_PK_FSUB=%s  " $e; pp GGML_SDOT_PK_FSUB=$e $a -r 3; done; done
  rm -f /tmp/dsve-$$.err
  D=/tmp/dsve-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 --chunks 8"
  out=$(mktemp); env GGML_SDOT_PK_FSUB=0 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld > $out 2>&1
  grep -E "Final estimate" $out | sed 's/.*Final/== base (FSUB=0): Final/'; rm -f $out
  out=$(mktemp); env GGML_SDOT_PK_FSUB=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence > $out 2>&1
  echo "-- FSUB=1"; grep -E "Mean +PPL\(Q\)/PPL|Mean +KLD|Maximum KLD|Same top p" $out | sed 's/  */ /g; s/^/     /'; grep -qE "Mean +KLD" $out || tail -n 6 $out | sed 's/^/     /'; rm -f $out
  rm -rf $D
  echo "== timeline, one 1024-token prefill graph, FSUB=1"
  T=a64fx/tools/tl-analyze.py; D=/tmp/dsvetl-$$; mkdir -p $D
  GGML_SDOT_PK_FSUB=1 GGML_TL=2 GGML_TL_FILE=$D/tl.csv GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 1024 -b 1024 -ub 1024 -n 0 -r 1 > /dev/null 2>&1
  [ -s $D/tl.csv ] && python3 $T tl $D/tl.csv | sed -n '1,4p;/^== by op/,/^== node span/p' | head -n 14 | sed 's/^/   /' || echo "   no timeline written"
  rm -rf $D ;;
dsVD)
  # dsVB (2x12 q4_g64 on L1 data): float step as is 48% of peak, shared activation scale 46%, also no min 48%, NO float step 87%.
  # Cutting FP ops does nothing; the cost is where the float step sits (each tile x token chain right behind the SDOTs that feed
  # it). GGML_SDOT_PK_DEFER=1: the int32 sums of each 64-block go to a 24 KB L1 buffer and every 16 blocks a separate pass does
  # the float step with the results in registers, same operations in the same order (bit-identical; emulator tests print the
  # same errors to the digit). (1) bench-kern 2x12 incl. "deferred"; (2) test-sdot K12 + GLUPP with DEFER=1; (3) pp2048 -ub 1024
  # and pp512 r=3 mirrored DEFER 0/1/1/0; (4) KLD DEFER=1 against DEFER=0 (must be exactly 0); (5) timeline, DEFER=1        ~16 min
  echo "== bench-kern, q4_g64 2x12 variants, data in L1"; BK_FROM=19 BK_G64=1 timeout -s KILL 600 $B/bench-kern 48 64 200000 2>&1 | grep -E "==|PK 2x12" | sed 's/^/   /'
  printf "== test-sdot K12 + GLUPP, DEFER=1: "; for m in SDOT_TEST_K12 SDOT_TEST_GLUPP; do env GGML_SDOT_PK_DEFER=1 GGML_SDOT_Q4=1 $m=1 timeout -s KILL 900 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; done; echo
  pp() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 600 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dsvd-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dsvd-$$.err | sed 's/^/      /'; }; }
  for a in "-p 2048 -b 2048 -ub 1024" "-p 512 -b 512 -ub 512"; do echo "== pp $a (r=3)"
    for e in 0 1 1 0; do printf "   GGML_SDOT_PK_DEFER=%s  " $e; pp GGML_SDOT_PK_DEFER=$e $a -r 3; done; done
  rm -f /tmp/dsvd-$$.err
  D=/tmp/dsvd-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 --chunks 8"
  out=$(mktemp); env GGML_SDOT_PK_DEFER=0 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld > $out 2>&1
  grep -E "Final estimate" $out | sed 's/.*Final/== base (DEFER=0): Final/'; rm -f $out
  out=$(mktemp); env GGML_SDOT_PK_DEFER=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence > $out 2>&1
  echo "-- DEFER=1"; grep -E "Mean +PPL\(Q\)/PPL|Mean +KLD|Maximum KLD|Same top p" $out | sed 's/  */ /g; s/^/     /'; grep -qE "Mean +KLD" $out || tail -n 6 $out | sed 's/^/     /'; rm -f $out
  rm -rf $D
  echo "== timeline, one 1024-token prefill graph, DEFER=1"
  T=a64fx/tools/tl-analyze.py; D=/tmp/dsvdtl-$$; mkdir -p $D
  GGML_SDOT_PK_DEFER=1 GGML_TL=2 GGML_TL_FILE=$D/tl.csv GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 1024 -b 1024 -ub 1024 -n 0 -r 1 > /dev/null 2>&1
  [ -s $D/tl.csv ] && python3 $T tl $D/tl.csv | sed -n '1,4p;/^== by op/,/^== node span/p' | head -n 14 | sed 's/^/   /' || echo "   no timeline written"
  rm -rf $D ;;
dsVB)
  # Price of the per-64-block float step in kern_p (dsVA: SDOT + loads 60% of peak, kern_p 2x12 48%). 2x12 q4_g64 on L1 data, packed
  # and pre-unpacked, with the step as it is / one activation scale per block shared by the 12 tokens (fmul per tile, not per tile
  # and token) / that without the min term / no float step at all. Bench only: the shared scale would change the activation
  # quantization (KLD to check), the min term is part of q4_g64                                                            ~3 min
  BK_FROM=19 BK_G64=1 timeout -s KILL 600 $B/bench-kern 48 64 200000 2>&1 | grep -E "==|PK 2x12|peak" | sed 's/^/   /' ;;
dsVC)
  # Prompt reuse in llama-server (context checkpoints of the recurrent state, --ctx-checkpoints, default 8): a 4-turn chat with
  # a ~1.8k-token system prompt, greedy, reasoning on and not sent back (the template re-renders the history, so each turn's
  # prompt leaves the slot's tokens at the previous assistant turn). Per turn: prompt tokens computed vs reused, prefill ms,
  # decode tok/s. Arms: checkpoints off / on / on + n-gram then MTP d3. Replies compared with the checkpoints-off run (greedy:
  # equal up to the model's rounding sensitivity)                                                                          ~9 min
  [ -x $B/bin/llama-server ] || { echo "llama-server not built; build log:"; grep -E "error|Error|No rule|reconfigure|built" $(ls -t $HOME/sdot-build-server*.log 2>/dev/null | head -n 1) 2>/dev/null | head -12 | sed 's/^/   /'; exit 0; }
  [ -n "$SD" ] || { echo "no node-local stage dir"; exit 0; }
  mkdir -p "$SD/full"; echo "== staging"; ML=$(stage_full "$M"); MTL=$(stage_full "$MT"); [ -n "$ML" ] || { echo "target missing"; exit 0; }
  D=/tmp/dsvc-$$; mkdir -p $D; head -c 7000 README.md > $D/sys.txt
  srv() { local nm=$1; shift; local port=$((18000 + RANDOM % 2000)); local log=$D/$nm.log
    (unset LLAMA_ARG_LOAD_MODE; exec env GGML_SDOT_NUMA_MOVE=1 $B/bin/llama-server -m $ML $PIN -c 8192 -b 2048 -ub 1024 --parallel 1 --host 127.0.0.1 --port $port -bs "$@") > $log 2>&1 &
    local pid=$!
    python3 -c "
import time, urllib.request, sys
for i in range(600):
    try:
        if urllib.request.urlopen('http://127.0.0.1:$port/health', timeout=2).status == 200: sys.exit(0)
    except Exception: pass
    time.sleep(1)
sys.exit(1)" || { echo "== $nm: server did not come up"; tail -n 8 $log | sed 's/^/   /'; kill $pid 2>/dev/null; wait $pid 2>/dev/null; return; }
    echo "== $nm"
    timeout -s KILL 900 python3 a64fx/tools/server-turns.py http://127.0.0.1:$port $D/sys.txt 128 $D/$nm.json
    printf "   checkpoints created %s, restored %s, full re-processing %s\n" "$(grep -c 'created context checkpoint' $log)" "$(grep -ci 'restored context checkpoint' $log)" "$(grep -ci 'full prompt re-processing' $log)"
    kill $pid 2>/dev/null; wait $pid 2>/dev/null; }
  srv ckpt-off --ctx-checkpoints 0
  srv ckpt-on
  srv ckpt-on-spec -md $MTL --spec-type ngram-simple,draft-mtp --spec-draft-n-max 3 --spec-ngram-simple-size-n 6 --spec-ngram-simple-size-m 3
  echo "== replies against the checkpoints-off run"
  ls $D/*.json >/dev/null 2>&1 && python3 a64fx/tools/server-turns.py --compare $D/ckpt-off.json $D/ckpt-on.json $D/ckpt-on-spec.json 2>&1 | sed 's/^/ /'
  rm -rf $D ;;
dsVA)
  # dsUZ: x prefetch for the hc gate epilogue: pp2048 758.9 vs 754.2 (XPF=0); up phase 1006 -> 914 us (epilogue ~466 -> ~375 us,
  # still ~2x its op count). MoE: gate/up large chunks + down chunks of 2 beat dsUY's 2/2 (758.9 vs 750.0). Now: prefetch 2 groups
  # ahead (GGML_HC_PP_XPF=2) and the next tile pair's x pieces to L1 (GGML_HC_PP_XPF1=1). (1) pp2048 -ub 1024 r=3 mirrored:
  # XPF 1 (default) / 2 / 2 + L1; (2) node phases for XPF 2 and 2 + L1; (3) kernel issue mix on L1 data (bench-kern, q4_g64,
  # packed and pre-unpacked: SDOT + loads ceiling vs full kern_p) for the next kernel surgery                               ~11 min
  pp() { local e="$1"; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 600 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dsva-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dsva-$$.err | sed 's/^/      /'; }; }
  echo "== pp2048 -ub 1024 (r=3)"
  for e in "GGML_HC_PP_XPF=1" "GGML_HC_PP_XPF=2" "GGML_HC_PP_XPF=2 GGML_HC_PP_XPF1=1" "GGML_HC_PP_XPF=2 GGML_HC_PP_XPF1=1" "GGML_HC_PP_XPF=2" "GGML_HC_PP_XPF=1"; do
    printf "   %-36s " "$e"; pp "$e" -p 2048 -b 2048 -ub 1024 -r 3; done
  rm -f /tmp/dsva-$$.err
  for e in "GGML_HC_PP_XPF=2" "GGML_HC_PP_XPF=2 GGML_HC_PP_XPF1=1"; do echo "== node phases, $e (pp2048 -ub 1024, r=1)"
    env GGML_HC_PP_PROF=1 $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 2048 -b 2048 -ub 1024 -n 0 -r 1 2>&1 >/dev/null | grep -A4 "GGML_HC_PP_PROF" | grep -E "up\+gate|calls" | sed 's/^/   /'; done
  echo "== kernel issue mix, q4_g64, data in L1 (bench-kern 48 64 200000, BK_G64)"
  BK_G64=1 timeout -s KILL 600 $B/bench-kern 48 64 200000 2>&1 | grep -E "==|kern_g \(real\)|SDOT \+ loads only|\+ unpack|epilogue|TK12 NACC2|PK 2x12|PK 2x8|PK 1x12|peak" | sed 's/^/   /' ;;
dsUZ)
  # dsUY: MoE work counter is a wash overall (pp2048: defaults 747.0/746.6, DYN=0 746.7/746.9, DYN=1 743.7/744.4, CH=0 747.8);
  # timeline: chunks of 2 fixed down's imbalance (7.1 -> 2.3 ms) but hurt gate/up (25.9 -> 30.7). Now gate/up keeps dsUW's large
  # chunks (GGML_MOE_PP_CH_GU=0), down chunks of 2. hc node: without the gate epilogue the up phase drops 1005 -> 538 us, so the
  # epilogue is 466 us at ~0.4 IPC: its x reads (512 B pieces 8 KB apart) miss to HBM. Now x slices of the next token group are
  # prefetched to L2 (GGML_HC_PP_XPF, default 1). (1) test-sdot GLUPP; (2) pp2048 -ub 1024 r=3 mirrored: defaults / XPF=0 /
  # CH_GU=2 (= dsUY defaults); pp512 -ub 512 defaults; (3) node phases defaults vs XPF=0; (4) timeline                      ~12 min
  printf "== test-sdot GLUPP: "; GGML_SDOT_Q4=1 SDOT_TEST_GLUPP=1 timeout -s KILL 900 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; echo
  pp() { local e=$1; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 600 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dsuz-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dsuz-$$.err | sed 's/^/      /'; }; }
  echo "== pp2048 -ub 1024 (r=3)"
  for e in GGML_X=0 GGML_HC_PP_XPF=0 GGML_MOE_PP_CH_GU=2 GGML_X=0 GGML_HC_PP_XPF=0 GGML_MOE_PP_CH_GU=2; do printf "   %-20s " "${e/GGML_X=0/defaults}"; pp $e -p 2048 -b 2048 -ub 1024 -r 3; done
  printf "== pp512 -ub 512 (r=3), defaults  "; pp GGML_X=0 -p 512 -b 512 -ub 512 -r 3
  rm -f /tmp/dsuz-$$.err
  for e in GGML_X=0 GGML_HC_PP_XPF=0; do echo "== node phases, ${e/GGML_X=0/defaults} (pp2048 -ub 1024, r=1)"
    env GGML_HC_PP_PROF=1 $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 2048 -b 2048 -ub 1024 -n 0 -r 1 2>&1 >/dev/null | grep -A4 "GGML_HC_PP_PROF" | sed 's/^/   /'; done
  echo "== timeline, one 1024-token prefill graph"
  T=a64fx/tools/tl-analyze.py; D=/tmp/dsuztl-$$; mkdir -p $D
  GGML_TL=2 GGML_TL_FILE=$D/tl.csv GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 1024 -b 1024 -ub 1024 -n 0 -r 1 > /dev/null 2>&1
  [ -s $D/tl.csv ] && python3 $T tl $D/tl.csv | sed -n '1,4p;/^== by op/,/^== node span/p' | head -n 14 | sed 's/^/   /' || echo "   no timeline written"
  rm -rf $D ;;
dsUY)
  # dsUW/dsUX: the node's KLD (0.0499) sits between the two 1-ulp floors (0.0474 / 0.0514): accepted. GGML_HC_PP_REC slower
  # (default off again); GGML_ROWS_PREFETCH -9% (reader 27k IOPS against the gather's ~215k, and it slows the compute threads):
  # stays off. MoE work counter: +0.5% overall, but down's imbalance rose 7.1 -> 15.9 ms (chunks of ~14 items, long tail). Now
  # chunks of 2 items (GGML_MOE_PP_CH), per pass (GGML_MOE_PP_DYN bit 1 gate/up, bit 2 down). (1) test-sdot GLUPP; (2) pp2048
  # -ub 1024 r=3: defaults (3, CH 2) / DYN=0 / DYN=1 (gate/up only) / CH=0 (dsUW chunks), mirrored; (3) node phases with and
  # without the gate epilogue (GGML_HC_PP_NOGATE=1, timing only); (4) timeline of a 1024-token graph                       ~13 min
  printf "== test-sdot GLUPP: "; GGML_SDOT_Q4=1 SDOT_TEST_GLUPP=1 timeout -s KILL 900 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; echo
  pp() { local e=$1; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 600 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dsuy-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dsuy-$$.err | sed 's/^/      /'; }; }
  echo "== pp2048 -ub 1024 (r=3)"
  for e in GGML_X=0 GGML_MOE_PP_DYN=0 GGML_MOE_PP_DYN=1 GGML_MOE_PP_CH=0 GGML_MOE_PP_DYN=1 GGML_MOE_PP_DYN=0 GGML_X=0; do printf "   %-20s " "${e/GGML_X=0/defaults}"; pp $e -p 2048 -b 2048 -ub 1024 -r 3; done
  rm -f /tmp/dsuy-$$.err
  for e in GGML_X=0 GGML_HC_PP_NOGATE=1; do echo "== node phases, ${e/GGML_X=0/defaults} (pp2048 -ub 1024, r=1)"
    env GGML_HC_PP_PROF=1 $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 2048 -b 2048 -ub 1024 -n 0 -r 1 2>&1 >/dev/null | grep -A4 "GGML_HC_PP_PROF" | sed 's/^/   /'; done
  echo "== timeline, one 1024-token prefill graph"
  T=a64fx/tools/tl-analyze.py; D=/tmp/dsuytl-$$; mkdir -p $D
  GGML_TL=2 GGML_TL_FILE=$D/tl.csv GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 1024 -b 1024 -ub 1024 -n 0 -r 1 > /dev/null 2>&1
  [ -s $D/tl.csv ] && python3 $T tl $D/tl.csv | sed -n '1,4p;/^== by op/,/^== node span/p' | head -n 14 | sed 's/^/   /' || echo "   no timeline written"
  rm -rf $D ;;
dsUW)
  # Prefill round 3. dsUV: K-chunking the hc node's down GEMM gives nothing (KC 0 747.9 / 64 747.6 / 32 743.3; down already ~9.4 TOPS);
  # its phases per 1024-token call: rms+records 330 us, down 439-467, silu 20, up+gate 1002. Timeline of a 1024-token graph
  # (1262 ms): 92.3% useful, 6.8% imbalance (MoE gate/up 25.9 of 193.5 ms, GDN 12.1, MoE down 7.1), 0.9% sync. Now:
  # (a) MoE prefill items from a per-CMG work counter (GGML_MOE_PP_DYN, default 1) instead of the static cost-model split;
  # (b) hc node records split by (token group, block chunk) (GGML_HC_PP_REC, default 1): token ranges had up to 4 threads writing
  # each 256 B record line; GGML_HC_PP_KC default back to 0. (1) test-hcmix T = 64 / 1024; test-sdot GLUPP (MoE + dense prefill
  # gate/up, 4/12/48 threads); (2) pp2048 -ub 1024 r=3: defaults / MOE_PP_DYN=0 / HC_PP_REC=0, twice; (3) node phases;
  # (4) timeline of one 1024-token graph                                                                                    ~14 min
  echo "== test-hcmix"; HCMIX_T=64,1024 HCMIX_BENCH=20 GGML_SDOT_Q4=1 timeout -s KILL 900 $B/test-hcmix 2>&1 | grep -E "hc mix|HCMIX|FAIL|ALL OK|ASSERT" | sed 's/^/   /'
  printf "== test-sdot GLUPP: "; GGML_SDOT_Q4=1 SDOT_TEST_GLUPP=1 timeout -s KILL 900 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; echo
  pp() { local e=$1; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 600 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dsuw-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dsuw-$$.err | sed 's/^/      /'; }; }
  echo "== pp2048 -ub 1024 (r=3)"
  for e in GGML_X=0 GGML_MOE_PP_DYN=0 GGML_HC_PP_REC=0 GGML_X=0 GGML_MOE_PP_DYN=0 GGML_HC_PP_REC=0; do printf "   %-20s " "${e/GGML_X=0/defaults}"; pp $e -p 2048 -b 2048 -ub 1024 -r 3; done
  rm -f /tmp/dsuw-$$.err
  for e in GGML_X=0 GGML_HC_PP_REC=0; do echo "== node phases, ${e/GGML_X=0/defaults} (pp2048 -ub 1024, r=1)"
    env GGML_HC_PP_PROF=1 $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 2048 -b 2048 -ub 1024 -n 0 -r 1 2>&1 >/dev/null | grep -A4 "GGML_HC_PP_PROF" | sed 's/^/   /'; done
  echo "== timeline, one 1024-token prefill graph"
  T=a64fx/tools/tl-analyze.py; D=/tmp/dsuwtl-$$; mkdir -p $D
  GGML_TL=2 GGML_TL_FILE=$D/tl.csv GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 1024 -b 1024 -ub 1024 -n 0 -r 1 > /dev/null 2>&1
  [ -s $D/tl.csv ] && python3 $T tl $D/tl.csv | sed -n '1,4p;/^== by op/,/^== node span/p' | head -n 24 | sed 's/^/   /' || echo "   no timeline written"
  rm -rf $D ;;
dsUX)
  # (1) PLE rows of the next ubatch read into ggml's row cache while this one computes (GGML_ROWS_PREFETCH=1; off since dsL,
  # where it cost 7% on pp4096 with a 64-deep queue; the reader now keeps 512 reads in flight). dsUT op table: the PLE gather is
  # 76 ms per 1024-token ubatch (6%). pp4096 -ub 1024 (3 of 4 ubatches can be prefetched) r=2 mirrored 0/1/1/0, then one run with
  # the reader's timing. (2) KLD floor for batched prefill: the graph hc mix scaled by 1 + 1.2e-7 (LLAMA_HC_PP_NOISE, ~1 ulp, the
  # size of the node-vs-graph difference), against the node                                                                  ~9 min
  pp() { local e=$1; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 600 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dsux-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dsux-$$.err | sed 's/^/      /'; }; }
  echo "== pp4096 -ub 1024 (r=2)"
  for e in 0 1 1 0; do printf "   GGML_ROWS_PREFETCH=%s  " $e; pp GGML_ROWS_PREFETCH=$e -p 4096 -b 4096 -ub 1024 -r 2; done
  rm -f /tmp/dsux-$$.err
  echo "== reader timing (GGML_ROWS_PREFETCH=1, pp4096 -ub 1024, r=1)"
  env GGML_ROWS_PREFETCH=1 GGML_ROWS_PREFETCH_DEBUG=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 4096 -b 4096 -ub 1024 -n 0 -r 1 2>&1 >/dev/null | grep "rows prefetch" | head -n 8 | sed 's/^/   /'
  D=/tmp/dsux-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 --chunks 8"
  kl() { echo "-- $1"; shift; out=$(mktemp); env "$@" GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence > $out 2>&1
    grep -E "Mean +PPL\(Q\)/PPL|Mean +KLD|Maximum KLD|Same top p" $out | sed 's/  */ /g; s/^/     /'
    grep -qE "Mean +KLD" $out || { echo "     (no result; last lines:)"; tail -n 6 $out | sed 's/^/     /'; }; rm -f $out; }
  out=$(mktemp); env LLAMA_HC_MIX_PP=0 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld > $out 2>&1
  grep -E "Final estimate" $out | sed 's/.*Final/== base (batched prefill, graph hc mix): Final/'; grep -q "Final estimate" $out || tail -n 6 $out; rm -f $out
  kl "floor: graph hc mix x (1 + 1.2e-7)" LLAMA_HC_MIX_PP=0 LLAMA_HC_PP_NOISE=1.2e-7
  kl "floor: graph hc mix x (1 - 1.2e-7)" LLAMA_HC_MIX_PP=0 LLAMA_HC_PP_NOISE=-1.2e-7
  kl "hc mix node" LLAMA_HC_MIX_PP=1
  rm -rf $D ;;
dsUV)
  # dsUT: the prefill hc mix node gave pp512 783 -> 811 (+3.6%), pp2048 -ub 1024 733 -> 747 (+1.9%), but its CUSTOM row is 2.04 ms per
  # 1024-token call, ~4.3 TOPS against ~9 for the dense passes. Its KLD 0.050 had no real floor (GGML_SPLITK does not touch prefill:
  # 0.000000). Now: the down/inject GEMM in K chunks (GGML_HC_PP_KC, default 64 blocks: a token group's records stay in L1, as in
  # the K = 2048 dense passes) and per-phase busy times (GGML_HC_PP_PROF). (1) test-hcmix at T = 3 / 64 / 1024 (fixed test pool) +
  # time per call; (2) pp2048 -ub 1024 mirrored KC 0 / 64 / 32 / 64 / 0; (3) node phase table at KC 64 and 0; (4) KLD of batched
  # perplexity: base without the node, floor = dense passes in K chunks of 32 (GGML_SDOT_PK_KC=32: only the float summation order
  # changes), node; (5) timeline of one 1024-token prefill graph: imbalance and sync by op (the 223 ms of barrier wait per graph
  # in dsUT's op table: SET_ROWS 77 ms, GDN 49 ms, GET_ROWS f16 19 ms, ...)                                                ~16 min
  echo "== test-hcmix, prefill ubatches"; HCMIX_T=3,64,1024 HCMIX_BENCH=20 GGML_SDOT_Q4=1 timeout -s KILL 900 $B/test-hcmix 2>&1 | grep -E "hc mix|HCMIX|FAIL|ALL OK|ASSERT" | sed 's/^/   /'
  pp() { local e=$1; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 600 $BENCH "$@" -n 0 -o jsonl 2>/tmp/dsuv-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dsuv-$$.err | sed 's/^/      /'; }; }
  echo "== pp2048 -ub 1024 (r=3)"
  for kc in 0 64 32 64 0; do printf "   GGML_HC_PP_KC=%-3s " $kc; pp GGML_HC_PP_KC=$kc -p 2048 -b 2048 -ub 1024 -r 3; done
  for kc in 64 0; do echo "== node phases, GGML_HC_PP_KC=$kc (pp2048 -ub 1024, r=1)"
    env GGML_HC_PP_PROF=1 GGML_HC_PP_KC=$kc GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 2048 -b 2048 -ub 1024 -n 0 -r 1 2>&1 >/dev/null | grep -A4 "GGML_HC_PP_PROF" | sed 's/^/   /'; done
  rm -f /tmp/dsuv-$$.err
  D=/tmp/dsuv-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 --chunks 8"
  kl() { echo "-- $1"; shift; out=$(mktemp); env "$@" GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence > $out 2>&1
    grep -E "Mean +PPL\(Q\)/PPL|Mean +KLD|Maximum KLD|Same top p" $out | sed 's/  */ /g; s/^/     /'
    grep -qE "Mean +KLD" $out || { echo "     (no result; last lines:)"; tail -n 6 $out | sed 's/^/     /'; }; rm -f $out; }
  out=$(mktemp); env LLAMA_HC_MIX_PP=0 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld > $out 2>&1
  grep -E "Final estimate" $out | sed 's/.*Final/== base (batched prefill, graph hc mix): Final/'; grep -q "Final estimate" $out || tail -n 6 $out; rm -f $out
  kl "floor: dense passes in K chunks of 32 (GGML_SDOT_PK_KC=32)" LLAMA_HC_MIX_PP=0 GGML_SDOT_PK_KC=32
  kl "hc mix node, KC 64" LLAMA_HC_MIX_PP=1
  rm -rf $D
  echo "== timeline, one 1024-token prefill graph (graph 2 = the measured run after the warmup)"
  T=a64fx/tools/tl-analyze.py; D=/tmp/dsuvtl-$$; mkdir -p $D
  GGML_TL=2 GGML_TL_FILE=$D/tl.csv GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 1024 -b 1024 -ub 1024 -n 0 -r 1 > /dev/null 2>&1
  [ -s $D/tl.csv ] && python3 $T tl $D/tl.csv | sed -n '1,4p;/^== by op/,/^== node span/p' | head -n 36 | sed 's/^/   /' || echo "   no timeline written"
  rm -rf $D ;;
dsUT)
  # Prefill surgery 1: the hc mix of a prefill ubatch as one node (LLAMA_HC_MIX_PP / GGML_SDOT_HC_MIX_PP, default on). dsUS pp512
  # op table: RMS_NORM 2048x4 12 ms, hc down_inject 24 ms (+10 wait), hc up 35 ms (4.35 TOPS, 16 MB gate written per call),
  # DSV4_HC_PRE 12 ms per 512-token pass, ~80 mixes. Now rms + records, down/inject (kern_p), silu records, up (kern_p) with the
  # sigmoid gate and stream mean in its epilogue: the gate never leaves L1. (1) test-hcmix at T = 3 / 64 / 512 / 1024 (node vs the
  # graph it replaces, 1 / 12 / 48 threads) + time per call at 48 threads; (2) pp512 (-ub 512) and pp2048 (-ub 1024) mirrored
  # LLAMA_HC_MIX_PP 0/1/1/0; (3) KLD of plain batched perplexity: base without the node, noise floor (GGML_SPLITK=0), node on;
  # (4) pp2048 -ub 1024 op table with the node                                                                               ~18 min
  echo "== test-hcmix, prefill ubatches"; HCMIX_T=3,64,512,1024 HCMIX_BENCH=20 GGML_SDOT_Q4=1 timeout -s KILL 900 $B/test-hcmix 2>&1 | sed 's/^/   /'
  pp() { local e=$1; shift; env GGML_SDOT_NUMA_MOVE=1 $e timeout -s KILL 600 $BENCH "$@" -n 0 -r 3 -o jsonl 2>/tmp/dsut-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dsut-$$.err | sed 's/^/      /'; }; }
  for a in "-p 512 -b 512 -ub 512" "-p 2048 -b 2048 -ub 1024"; do echo "== pp $a"
    for e in 0 1 1 0; do printf "   LLAMA_HC_MIX_PP=%s  " $e; pp LLAMA_HC_MIX_PP=$e $a; done; done
  rm -f /tmp/dsut-$$.err
  D=/tmp/dsut-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 --chunks 8"
  kl() { echo "-- $1"; shift; out=$(mktemp); env "$@" GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence > $out 2>&1
    grep -E "Mean +PPL\(Q\)/PPL|Mean +KLD|Maximum KLD|Same top p" $out | sed 's/  */ /g; s/^/     /'
    grep -qE "Mean +KLD" $out || { echo "     (no result; last lines:)"; tail -n 6 $out | sed 's/^/     /'; }; rm -f $out; }
  out=$(mktemp); env LLAMA_HC_MIX_PP=0 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld > $out 2>&1
  grep -E "Final estimate" $out | sed 's/.*Final/== base (batched prefill, graph hc mix): Final/'; grep -q "Final estimate" $out || tail -n 6 $out; rm -f $out
  kl "noise floor: GGML_SPLITK=0" LLAMA_HC_MIX_PP=0 GGML_SPLITK=0
  kl "hc mix node (prefill)" LLAMA_HC_MIX_PP=1
  rm -rf $D
  echo "== pp2048 -ub 1024 op table (last prompt), node on"
  GGML_OP_PROF_NAMES=1 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=4 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 2048 -b 2048 -ub 1024 -n 0 -r 3 2>&1 >/dev/null | \
    awk '/=== GGML_OP_PROF \(/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' | grep -vE "^SDOT|^$" | head -n 36 | cut -c1-150 | sed 's/^/   /' ;;
dsUS)
  # Surgery round 1 (data + two candidates). Decode: GGML_HC_NEXT_PF=1, each engine node ends by requesting into L2 the next engine
  # node's hc mix weights (dsUP: hc mixes 41 us of a 127 us FFN half and 24 of a 109 us mixer half, streaming 2.4 MB at ~2 GB/s per
  # thread). Prefill: wider kern_p register blocks (3x8, 4x6, 3x6, 4x4 tiles x tokens: one x broadcast feeds 3-4 SDOTs instead of
  # 2; 2x12 runs at ~51%) in the kernel bench only. (1) bench-kern kern_p variants (q4_g64); (2) tg128 mirrored HC_NEXT_PF 0/1;
  # (3) decode phase tables with HC_NEXT_PF=1; (4) decode op table; (5) pp512 op table at -ub 512 and 1024                    ~16 min
  echo "== kern_p register blocks, q4_g64, L1 data, 48 threads"
  BK_FROM=19 BK_G64=1 timeout -s KILL 600 $B/bench-kern 48 64 200000 2>&1 | grep -E "^==|PK " | sed 's/  */ /g; s/^/   /'
  echo "== tg128 @ d256 (mirrored)"
  for e in GGML_HC_NEXT_PF=0 GGML_HC_NEXT_PF=1 GGML_HC_NEXT_PF=1 GGML_HC_NEXT_PF=0; do printf "   %-20s" "$e"
    env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"; done
  echo "== decode phase tables (GGML_MOE_PROF=1, d256, 96 tokens), GGML_HC_NEXT_PF=1"
  GGML_HC_NEXT_PF=1 GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 2>&1 | grep -E "^persistent|^  |^mixer half" | grep -vE "^  per call|calls over" | head -n 40 | sed 's/^/   /'
  echo "== decode op table (graphs 9-72, weight names)"
  GGML_OP_PROF_NAMES=1 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 2>&1 >/dev/null | \
    awk '/=== GGML_OP_PROF \(/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' | grep -vE "^SDOT|^$" | head -n 28 | cut -c1-150 | sed 's/^/   /'
  for ub in 512 1024; do echo "== pp512 op table, -ub $ub (per prompt, last 4 prompts)"
    GGML_OP_PROF_NAMES=1 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=4 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 512 -n 0 -ub $ub -r 5 2>&1 >/dev/null | \
      awk '/=== GGML_OP_PROF \(/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' | grep -vE "^SDOT|^$" | head -n 36 | cut -c1-150 | sed 's/^/   /'; done ;;
dsUR)
  # dsUQ: the n-gram drafter never drafted (0 of 0): common_ngram_simple_draft required a draft at least as long as the lookup
  # n-gram (3 < 6), fixed. Meanwhile MTP d3 on the edit prompt: 105.2 tok/s (141/154 accepted) vs tg128 92.5. Again, with the fix:
  # n-gram alone (lookup 6 / 4 / 3 tokens, draft 3), n-gram in front of MTP d3, MTP d1 / d3, code and edit prompts, -bs, 192 tokens ~16 min
  printf "== node check (kern_g on L1 data, 48 x 200k calls; ~40%% normal): "; BK_TO=1 timeout -s KILL 120 $B/bench-kern 48 64 200000 2>&1 | grep -m1 "kern_g (real)" | sed 's/  */ /g'
  printf "== tg128 @ d256: "; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"
  [ -n "$SD" ] || { echo "no node-local stage dir"; exit 0; }
  mkdir -p "$SD/full"; echo "== staging"; ML=$(stage_full "$M"); MTL=$(stage_full "$MT"); [ -n "$ML" ] || { echo "target missing"; exit 0; }
  D=/tmp/dsuq-$$; mkdir -p $D; printf "$CODE" > $D/code.txt
  cat > $D/edit.txt <<'PROMPT'
Rewrite the following Python module: add full type hints and a one-line docstring to every function, and keep everything else exactly as it is. Output the complete module.

```python
import heapq
import math


def dijkstra(graph, source):
    dist = {node: math.inf for node in graph}
    dist[source] = 0
    prev = {node: None for node in graph}
    queue = [(0, source)]
    while queue:
        d, u = heapq.heappop(queue)
        if d > dist[u]:
            continue
        for v, w in graph[u].items():
            alt = d + w
            if alt < dist[v]:
                dist[v] = alt
                prev[v] = u
                heapq.heappush(queue, (alt, v))
    return dist, prev


def shortest_path(prev, target):
    path = []
    node = target
    while node is not None:
        path.append(node)
        node = prev[node]
    path.reverse()
    return path


def total_weight(graph, path):
    weight = 0
    for a, b in zip(path, path[1:]):
        weight += graph[a][b]
    return weight


def reachable(graph, source):
    seen = {source}
    stack = [source]
    while stack:
        u = stack.pop()
        for v in graph[u]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return seen
```

```python
PROMPT
  run() { local pf=$1 nm=$2; shift 2; out=$(mktemp)
    (unset LLAMA_ARG_LOAD_MODE; env $ENV1 LLAMA_SPEC_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $S -m $ML $PIN -f $pf -n 192 --temp 0 --top-k 1 -c 4096 -bs "$@" > $out 2>&1)
    printf "   %-34s %s | drafted %s accepted %s\n" "$nm" "$(grep -E 'decoded' $out | sed 's/.*speed: *//')" "$(grep -E 'n_drafted' $out | sed 's/.*= *//')" "$(grep -E 'n_accept +=' $out | sed 's/.*= *//')"
    grep -E "LLAMA_SPEC_PROF" $out | sed 's/.*LLAMA_SPEC_PROF/        /'; grep -qE "decoded" $out || tail -n 4 $out | sed 's/^/      /'; rm -f $out; }
  NG="--spec-ngram-simple-size-n 6 --spec-ngram-simple-size-m 3"
  for pr in code edit; do echo "== $pr prompt"
    ENV1=GGML_X=0;           run $D/$pr.txt "MTP d1"                    -md $MTL --spec-type draft-mtp --spec-draft-n-max 1
    ENV1=GGML_X=0;           run $D/$pr.txt "MTP d3"                    -md $MTL --spec-type draft-mtp --spec-draft-n-max 3
    ENV1=LLAMA_N_RS_SEQ=3;   run $D/$pr.txt "n-gram (6 -> 3) alone"     --spec-type ngram-simple $NG
    ENV1=GGML_X=0;           run $D/$pr.txt "n-gram (6 -> 3), then MTP d3" -md $MTL --spec-type ngram-simple,draft-mtp --spec-draft-n-max 3 $NG
    ENV1=GGML_X=0;           run $D/$pr.txt "n-gram (4 -> 3), then MTP d3" -md $MTL --spec-type ngram-simple,draft-mtp --spec-draft-n-max 3 --spec-ngram-simple-size-n 4 --spec-ngram-simple-size-m 3
    ENV1=LLAMA_N_RS_SEQ=3;   run $D/$pr.txt "n-gram (4 -> 3) alone"     --spec-type ngram-simple --spec-ngram-simple-size-n 4 --spec-ngram-simple-size-m 3
    ENV1=LLAMA_N_RS_SEQ=3;   run $D/$pr.txt "n-gram (3 -> 3) alone"     --spec-type ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 3
  done
  rm -rf $D ;;
dsUQ)
  # (1) prefill batch size: pp2048 at -ub 512 / 1024 / 2048 (-b 2048), each separately (larger batches put more tokens on each expert:
  # ~16 per expert at 512, ~64 at 2048). (2) drafts copied from the context (ngram-simple: a match of the last n tokens earlier in
  # the context proposes what followed it; no draft compute), alone (rollback room from LLAMA_N_RS_SEQ=3) and in front of MTP d3
  # (the n-gram draft is used when it finds one, MTP otherwise), on the code prompt and on an edit prompt that repeats its input;
  # MTP d1 / d3 alone for reference. All with -bs, 192 tokens                                                               ~18 min
  printf "== node check (kern_g on L1 data, 48 x 200k calls; ~40%% normal): "; BK_TO=1 timeout -s KILL 120 $B/bench-kern 48 64 200000 2>&1 | grep -m1 "kern_g (real)" | sed 's/  */ /g'
  echo "== prefill pp2048 by ubatch size (r=2)"
  for ub in 512 1024 2048 1024 512; do printf "   -ub %-5s" $ub
    GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 2048 -n 0 -b 2048 -ub $ub -r 2 -o jsonl 2>/tmp/dsuq-$$.err | python3 -c "import sys,json; [print('%.1f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" | grep . || { echo "failed:"; tail -n 3 /tmp/dsuq-$$.err | sed 's/^/      /'; }; done
  rm -f /tmp/dsuq-$$.err
  printf "== tg128 @ d256: "; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"
  [ -n "$SD" ] || { echo "no node-local stage dir"; exit 0; }
  mkdir -p "$SD/full"; echo "== staging"; ML=$(stage_full "$M"); MTL=$(stage_full "$MT"); [ -n "$ML" ] || { echo "target missing"; exit 0; }
  D=/tmp/dsuq-$$; mkdir -p $D; printf "$CODE" > $D/code.txt
  cat > $D/edit.txt <<'PROMPT'
Rewrite the following Python module: add full type hints and a one-line docstring to every function, and keep everything else exactly as it is. Output the complete module.

```python
import heapq
import math


def dijkstra(graph, source):
    dist = {node: math.inf for node in graph}
    dist[source] = 0
    prev = {node: None for node in graph}
    queue = [(0, source)]
    while queue:
        d, u = heapq.heappop(queue)
        if d > dist[u]:
            continue
        for v, w in graph[u].items():
            alt = d + w
            if alt < dist[v]:
                dist[v] = alt
                prev[v] = u
                heapq.heappush(queue, (alt, v))
    return dist, prev


def shortest_path(prev, target):
    path = []
    node = target
    while node is not None:
        path.append(node)
        node = prev[node]
    path.reverse()
    return path


def total_weight(graph, path):
    weight = 0
    for a, b in zip(path, path[1:]):
        weight += graph[a][b]
    return weight


def reachable(graph, source):
    seen = {source}
    stack = [source]
    while stack:
        u = stack.pop()
        for v in graph[u]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return seen
```

```python
PROMPT
  run() { local pf=$1 nm=$2; shift 2; out=$(mktemp)
    (unset LLAMA_ARG_LOAD_MODE; env $ENV1 LLAMA_SPEC_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $S -m $ML $PIN -f $pf -n 192 --temp 0 --top-k 1 -c 4096 -bs "$@" > $out 2>&1)
    printf "   %-34s %s | drafted %s accepted %s\n" "$nm" "$(grep -E 'decoded' $out | sed 's/.*speed: *//')" "$(grep -E 'n_drafted' $out | sed 's/.*= *//')" "$(grep -E 'n_accept +=' $out | sed 's/.*= *//')"
    grep -E "LLAMA_SPEC_PROF" $out | sed 's/.*LLAMA_SPEC_PROF/        /'; grep -qE "decoded" $out || tail -n 4 $out | sed 's/^/      /'; rm -f $out; }
  NG="--spec-ngram-simple-size-n 6 --spec-ngram-simple-size-m 3"
  for pr in code edit; do echo "== $pr prompt"
    ENV1=GGML_X=0;           run $D/$pr.txt "MTP d1"                    -md $MTL --spec-type draft-mtp --spec-draft-n-max 1
    ENV1=GGML_X=0;           run $D/$pr.txt "MTP d3"                    -md $MTL --spec-type draft-mtp --spec-draft-n-max 3
    ENV1=LLAMA_N_RS_SEQ=3;   run $D/$pr.txt "n-gram (6 -> 3) alone"     --spec-type ngram-simple $NG
    ENV1=GGML_X=0;           run $D/$pr.txt "n-gram (6 -> 3), then MTP d3" -md $MTL --spec-type ngram-simple,draft-mtp --spec-draft-n-max 3 $NG
    ENV1=GGML_X=0;           run $D/$pr.txt "n-gram (4 -> 3), then MTP d3" -md $MTL --spec-type ngram-simple,draft-mtp --spec-draft-n-max 3 --spec-ngram-simple-size-n 4 --spec-ngram-simple-size-m 3
  done
  rm -rf $D ;;
dsUP)
  # Both directions. (a) Draft head: LLAMA_MTP_VOCAB=n, the draft's output head over the first n vocab rows (dsUO: the q4_0 head is
  # 0.39 ms of a ~1.4 ms draft token); the MTP head's tensor types and why the engines refuse it. (b) Plain decode MoE: phase tables
  # (GGML_MOE_PROF) and GGML_MOE_ROUTER_Q8=1 (router as an int8 SDOT matrix, 0.53 instead of 2 MB per layer, phase A at tile speed):
  # tg128 mirrored and its KLD in 1-token decode calls (LLAMA_PPL_STEP=1). (1) tests; (2) phase tables; (3) tg128; (4) KLD;
  # (5) MTP with -bs: vocab 0 / 65536 / 32768 / 16384 at d1 and d2, then the best with the int8 router; (6) MTP head types and
  # engine messages                                                                                                         ~24 min
  printf "== node check (kern_g on L1 data, 48 x 200k calls; ~40%% normal): "; BK_TO=1 timeout -s KILL 120 $B/bench-kern 48 64 200000 2>&1 | grep -m1 "kern_g (real)" | sed 's/  */ /g'
  printf "== test-sdot row-prefix view: "; GGML_SDOT_Q4=1 SDOT_TEST_VIEW=1 timeout -s KILL 300 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; echo
  printf "== test-ffnhalf, int8 router: "; GGML_MOE_ROUTER_Q8=1 GGML_SDOT_Q4=1 timeout -s KILL 900 $B/test-ffnhalf 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; echo
  for e in GGML_MOE_ROUTER_Q8=0 GGML_MOE_ROUTER_Q8=1; do echo "== decode phase tables (GGML_MOE_PROF=1, d256, 96 tokens), $e"
    env $e GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 2>&1 | grep -E "^persistent|^  |^mixer half" | grep -vE "^  per call|calls over" | head -n 40 | sed 's/^/   /'; done
  echo "== tg128 @ d256 (mirrored)"
  for e in GGML_MOE_ROUTER_Q8=0 GGML_MOE_ROUTER_Q8=1 GGML_MOE_ROUTER_Q8=1 GGML_MOE_ROUTER_Q8=0; do printf "   %-22s" "$e"
    env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"; done
  D=/tmp/dsup-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 --chunks 4"
  kl() { echo "-- $1"; shift; out=$(mktemp); env "$@" GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence > $out 2>&1
    grep -E "Mean +PPL\(Q\)/PPL|Mean +KLD|Maximum KLD|Same top p" $out | sed 's/  */ /g; s/^/     /'
    grep -qE "Mean +KLD" $out || { echo "     (no result; last lines:)"; tail -n 6 $out | sed 's/^/     /'; }; rm -f $out; }
  out=$(mktemp); LLAMA_PPL_STEP=1 GGML_MOE_ROUTER_Q8=0 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld > $out 2>&1
  grep -E "Final estimate" $out | sed 's/.*Final/== KLD, 1-token decode calls; base (f32 router): Final/'; grep -q "Final estimate" $out || tail -n 6 $out; rm -f $out
  kl "noise floor: GGML_SPLITK=0" LLAMA_PPL_STEP=1 GGML_SPLITK=0
  kl "int8 router" LLAMA_PPL_STEP=1 GGML_MOE_ROUTER_Q8=1
  rm -rf $D
  [ -n "$SD" ] || { echo "no node-local stage dir"; exit 0; }
  mkdir -p "$SD/full"; echo "== staging"; ML=$(stage_full "$M"); MTL=$(stage_full "$MT"); [ -n "$ML" ] || { echo "target missing"; exit 0; }
  mtp() { local out=$1 d=$2; shift 2
    (unset LLAMA_ARG_LOAD_MODE; env "$@" LLAMA_SPEC_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $S -m $ML $PIN -p "$(printf "$CODE")" -n 128 --temp 0 --top-k 1 -c 2048 -md $MTL --spec-type draft-mtp --spec-draft-n-max $d -bs > $out 2>&1); }
  for arm in "LLAMA_MTP_VOCAB=0" "LLAMA_MTP_VOCAB=65536" "LLAMA_MTP_VOCAB=32768" "LLAMA_MTP_VOCAB=16384" "LLAMA_MTP_VOCAB=0" "LLAMA_MTP_VOCAB=32768 GGML_MOE_ROUTER_Q8=1"; do echo "== -bs $arm"
    for d in 1 2; do out=$(mktemp); mtp $out $d $arm
      printf "   MTP d%d  %s | drafted %s accepted %s\n" $d "$(grep -E 'decoded' $out | sed 's/.*speed: *//')" "$(grep -E 'n_drafted' $out | sed 's/.*= *//')" "$(grep -E 'n_accept +=' $out | sed 's/.*= *//')"
      grep -E "LLAMA_SPEC_PROF" $out | sed 's/.*LLAMA_SPEC_PROF/     /'; grep -qE "decoded" $out || tail -n 4 $out | sed 's/^/     /'; rm -f $out; done; done
  echo "== MTP head tensors (draft GGUF)"
  python3 -c "
import sys; sys.path.insert(0, 'gguf-py'); import gguf
r = gguf.GGUFReader(sys.argv[1])
for t in r.tensors: print('   %-40s %-8s %s' % (t.name, t.tensor_type.name, list(t.shape)))" $MT 2>&1 | head -n 40
  echo "== engine messages in an MTP d1 run (draft context included)"; out=$(mktemp); mtp $out 1 LLAMA_MOE_ENGINE_DEBUG=1
  grep -E "separate nodes|not supported|engine|half" $out | sed 's/layer [0-9]*/layer N/' | sort | uniq -c | sort -rn | head -n 16 | cut -c1-220 | sed 's/^/   /'; rm -f $out ;;
dsUO)
  # MTP step 4, host side. dsUN: batched FFN half accepted (KLD 0.0466 vs floor 0.0412; MTP d1 89.8, d2 88.7, d3 87.0 vs tg128 92.5),
  # but a d2 step is 20.5 ms of verify graph + 8.4 ms between graphs, of which the two draft graphs take ~2.9. Suspects: CPU
  # sampling (248k-entry candidate array per sampled position, ~5 per step) and the PLE row reads (GET_ROWS 1.03 ms per verify,
  # ~0.8 ms per plain decode token: the gather waits for its direct reads at the top of the graph). (1) LLAMA_SPEC_PROF host phases;
  # (2) arms: defaults / -bs (backend sampling: greedy in the graph) / LLAMA_PLE_ASYNC=1 (PLE gather moved into its layer, reads
  # overlap the layers before it) / both, MTP d1/d2/d3; (3) tg128 with LLAMA_PLE_ASYNC=0/1 mirrored                          ~16 min
  printf "== node check (kern_g on L1 data, 48 x 200k calls; ~40%% normal): "; BK_TO=1 timeout -s KILL 120 $B/bench-kern 48 64 200000 2>&1 | grep -m1 "kern_g (real)" | sed 's/  */ /g'
  echo "== tg128 @ d256 (mirrored)"
  for e in LLAMA_PLE_ASYNC=0 LLAMA_PLE_ASYNC=1 LLAMA_PLE_ASYNC=1 LLAMA_PLE_ASYNC=0; do printf "   %-20s" "$e"
    env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"; done
  [ -n "$SD" ] || { echo "no node-local stage dir"; exit 0; }
  mkdir -p "$SD/full"; echo "== staging"; ML=$(stage_full "$M"); MTL=$(stage_full "$MT"); [ -n "$ML" ] || { echo "target missing"; exit 0; }
  mtp() { local out=$1 d=$2 x=$3; shift 3
    (unset LLAMA_ARG_LOAD_MODE; env "$@" LLAMA_SPEC_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $S -m $ML $PIN -p "$(printf "$CODE")" -n 128 --temp 0 --top-k 1 -c 2048 -md $MTL --spec-type draft-mtp --spec-draft-n-max $d $x > $out 2>&1); }
  for arm in "defaults|" "-bs|-bs" "PLE_ASYNC|" "-bs + PLE_ASYNC|-bs" "defaults|"; do nm=${arm%%|*}; x=${arm#*|}; e=GGML_X=0
    case "$nm" in *PLE_ASYNC*) e=LLAMA_PLE_ASYNC=1;; esac
    echo "== $nm"
    for d in 1 2 3; do out=$(mktemp); mtp $out $d "$x" $e
      printf "   MTP d%d  %s | drafted %s accepted %s\n" $d "$(grep -E 'decoded' $out | sed 's/.*speed: *//')" "$(grep -E 'n_drafted' $out | sed 's/.*= *//')" "$(grep -E 'n_accept +=' $out | sed 's/.*= *//')"
      grep -E "LLAMA_SPEC_PROF" $out | sed 's/.*LLAMA_SPEC_PROF/     /'; grep -qE "decoded" $out || tail -n 4 $out | sed 's/^/     /'; rm -f $out; done; done ;;
dsUN)
  # MTP step 2: the FFN half of a verify pass in one pass (GGML_FFN_HALF_BATCH, default on): router rows and shared-expert tiles read
  # once for all tokens, each expert of the tokens' union read once for its tokens. dsUM: the replay node's KLD sits at the noise
  # floor (k=3: 0.0445 vs 0.0438; k=4: 0.0557 vs 0.0513; PPL ratio 0.98-0.99), accepted. (1) node check; test-ffnhalf (model
  # shapes: batched vs the one-token node per token); (2) KLD in decode calls of 3 tokens with rollback (replay node on): base
  # GGML_FFN_HALF_BATCH=0, then batched, and the noise floor (GGML_SPLITK=0); (3) tg128, then MTP d1/d2/d3: batch on / off / on;
  # (4) MTP d2 host / graph breakdown and op table                                                                          ~20 min
  printf "== node check (kern_g on L1 data, 48 x 200k calls; ~40%% normal): "; BK_TO=1 timeout -s KILL 120 $B/bench-kern 48 64 200000 2>&1 | grep -m1 "kern_g (real)" | sed 's/  */ /g'
  echo "== test-ffnhalf"; GGML_SDOT_Q4=1 timeout -s KILL 900 $B/test-ffnhalf 2>&1 | grep -E "ffn half|FAIL|ALL OK" | sed 's/^/   /'
  D=/tmp/dsun-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 --chunks 4"
  RB="LLAMA_PPL_STEP=3 LLAMA_PPL_ROLLBACK=1 LLAMA_N_RS_SEQ=2"
  kl() { echo "-- $1"; shift; out=$(mktemp); env "$@" GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence > $out 2>&1
    grep -E "Mean +PPL\(Q\)/PPL|Mean +KLD|Maximum KLD|Same top p" $out | sed 's/  */ /g; s/^/     /'
    grep -qE "Mean +KLD" $out || { echo "     (no result; last lines:)"; tail -n 6 $out | sed 's/^/     /'; }; rm -f $out; }
  out=$(mktemp); env $RB GGML_FFN_HALF_BATCH=0 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld > $out 2>&1
  grep -E "Final estimate" $out | sed 's/.*Final/== base (calls of 3 tokens with rollback, FFN half per token): Final/'; grep -q "Final estimate" $out || tail -n 6 $out; rm -f $out
  kl "noise floor: GGML_SPLITK=0" $RB GGML_FFN_HALF_BATCH=0 GGML_SPLITK=0
  kl "FFN half batched" $RB GGML_FFN_HALF_BATCH=1
  rm -rf $D
  printf "== tg128 @ d256: "; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"
  [ -n "$SD" ] || { echo "no node-local stage dir"; exit 0; }
  mkdir -p "$SD/full"; echo "== staging"; ML=$(stage_full "$M"); MTL=$(stage_full "$MT"); [ -n "$ML" ] || { echo "target missing"; exit 0; }
  mtp() { local out=$1 d=$2; shift 2
    (unset LLAMA_ARG_LOAD_MODE; env "$@" GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $S -m $ML $PIN -p "$(printf "$CODE")" -n 128 --temp 0 --top-k 1 -c 2048 -md $MTL --spec-type draft-mtp --spec-draft-n-max $d > $out 2>&1); }
  for arm in "GGML_FFN_HALF_BATCH=1" "GGML_FFN_HALF_BATCH=0" "GGML_FFN_HALF_BATCH=1"; do echo "== $arm"
    for d in 1 2 3; do out=$(mktemp); mtp $out $d $arm
      printf "   MTP d%d  %s | drafted %s accepted %s\n" $d "$(grep -E 'decoded' $out | sed 's/.*speed: *//')" "$(grep -E 'n_drafted' $out | sed 's/.*= *//')" "$(grep -E 'n_accept +=' $out | sed 's/.*= *//')"; rm -f $out; done; done
  echo "== MTP d2: host / graph breakdown"; out=$(mktemp); mtp $out 2 GGML_CPU_PLAN_PROF=1 LLAMA_DECODE_PROF=1
  grep -E "decoded|GGML_CPU_PLAN_PROF|LLAMA_DECODE_PROF" $out | cut -c1-230 | sed 's/^/   /'; rm -f $out
  echo "== MTP d2, op table of the run (graphs 5-200, weight names)"; out=$(mktemp); mtp $out 2 GGML_OP_PROF_NAMES=1 GGML_OP_PROF=200 GGML_OP_PROF_SKIP=4
  awk '/=== GGML_OP_PROF \(/{f=1} f' $out | grep -vE "^SDOT|^$" | head -n 30 | cut -c1-150 | sed 's/^/   /'; rm -f $out ;;
dsUM)
  # Is the replay mixer node accurate? dsUL: perplexity with -ub 3 cannot roll back (split_equal needs n_ubatch > n_rs_seq + 1), and
  # the shadow check differs by 1e-4..7e-3 per layer from the separate nodes, which at 3 tokens are a different graph (hc mix as
  # graph nodes, other kernels), so neither settles it. Now llama-perplexity KLD with LLAMA_PPL_STEP=k: every chunk in decode calls
  # of k tokens, as verify passes; LLAMA_PPL_ROLLBACK=1 removes 0..k-1 tokens of each call and decodes them again (rejected drafts).
  # Base: the same steps of k (also in the base pass) without rollback room. Arms: noise floor (GGML_SPLITK=0), rollback by replay through the separate nodes (RP=0)
  # and through the replay node (RP=1), k = 3 (d2) and 4 (d3); then MTP d2 RP on / off: where the generated texts first differ ~16 min
  printf "== node check (kern_g on L1 data, 48 x 200k calls; ~40%% normal): "; BK_TO=1 timeout -s KILL 120 $B/bench-kern 48 64 200000 2>&1 | grep -m1 "kern_g (real)" | sed 's/  */ /g'
  D=/tmp/dsum-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 --chunks 4"
  kl() { echo "-- $1"; shift; out=$(mktemp); env "$@" GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence > $out 2>&1
    grep -E "Mean +PPL\(Q\)/PPL|Mean +KLD|Maximum KLD|99.9%  KLD|Same top p|LLAMA_PPL_STEP" $out | sed 's/  */ /g; s/^/     /'
    grep -qE "Mean +KLD" $out || { echo "     (no result; last lines:)"; tail -n 6 $out | sed 's/^/     /'; }; rm -f $out; }
  for k in 3 4; do r=$((k - 1))
    echo "== decode calls of $k tokens (verify passes of MTP d$r)"
    out=$(mktemp); LLAMA_PPL_STEP=$k GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld > $out 2>&1
    grep -E "Final estimate" $out | sed 's/.*Final/   base (no rollback room): Final/'; grep -q "Final estimate" $out || tail -n 6 $out | sed 's/^/   /'; rm -f $out
    kl "noise floor: no rollback room, GGML_SPLITK=0" LLAMA_PPL_STEP=$k GGML_SPLITK=0
    kl "rollback by replay, separate nodes (RP=0)" LLAMA_PPL_STEP=$k LLAMA_PPL_ROLLBACK=1 LLAMA_N_RS_SEQ=$r GGML_SDOT_MIXER_RP=0
    kl "rollback by replay, replay node (RP=1)" LLAMA_PPL_STEP=$k LLAMA_PPL_ROLLBACK=1 LLAMA_N_RS_SEQ=$r GGML_SDOT_MIXER_RP=1
  done
  printf "== engines in an RP=1 run: "; LLAMA_PPL_STEP=3 LLAMA_PPL_ROLLBACK=1 LLAMA_N_RS_SEQ=2 LLAMA_MOE_ENGINE_DEBUG=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 ${PP/--chunks 4/--chunks 1} --kl-divergence-base $D/base.kld --kl-divergence 2>&1 | grep -E "build_mixer_half" | sed 's/: layer [0-9]*:/:/' | sort | uniq -c | sort -rn | head -n 4 | cut -c1-200 | tr '\n' ';'; echo
  rm -rf $D
  [ -n "$SD" ] || { echo "no node-local stage dir"; exit 0; }
  mkdir -p "$SD/full"; echo "== staging"; ML=$(stage_full "$M"); MTL=$(stage_full "$MT"); [ -n "$ML" ] || { echo "target missing"; exit 0; }
  mtp() { local out=$1 d=$2; shift 2
    (unset LLAMA_ARG_LOAD_MODE; env "$@" GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $S -m $ML $PIN -p "$(printf "$CODE")" -n 128 --temp 0 --top-k 1 -c 2048 -md $MTL --spec-type draft-mtp --spec-draft-n-max $d > $out 2>/dev/null); }
  echo "== MTP d2 (generated text on stdout): replay node on / off, where the texts first differ"
  on=$(mktemp); off=$(mktemp); mtp $on 2 GGML_SDOT_MIXER_RP=1; mtp $off 2 GGML_SDOT_MIXER_RP=0
  python3 - $on $off <<'PY'
import sys
def txt(p):
    t = open(p, errors='replace').read(); k = t.rfind('```python\n')
    return t[k + 10:] if k >= 0 else t
a, b = txt(sys.argv[1]), txt(sys.argv[2])
n = min(len(a), len(b)); i = next((k for k in range(n) if a[k] != b[k]), n)
print('   %s (RP=1 %d chars, RP=0 %d chars)' % ('identical' if a == b else 'first difference at char %d' % i, len(a), len(b)))
if a != b:
    for nm, t in (('RP=1', a), ('RP=0', b)): print('   %s: %r' % (nm, t[max(0, i - 80):i + 80]))
PY
  rm -f $on $off ;;
dsUL)
  # Is the replay mixer node accurate? dsUK: MTP faster (d2 88 vs 78.6 tok/s) but the greedy run's accept counts changed (d2 79/104
  # vs 81/98), and the shadow check never ran (the node refused copied states). This model flips greedy tokens on 1e-7 noise
  # (dsTE: int8 rounding boundaries), so accept counts alone cannot tell. (1) test-mixer replay sequences, every ubatch;
  # (2) KLD on text, ubatches of 3 tokens: base without rollback; with LLAMA_N_RS_SEQ=3 every ubatch replays the previous one as a
  # verify pass does: replay node off (separate nodes) / on; noise floor: no rollback with GGML_SPLITK=0 (summation order only);
  # (3) LLAMA_MIXER_HALF=2 shadow check in MTP d2/d3 (node on copies vs separate nodes, per layer); (4) MTP d2 RP on / off:
  # accept counts and where the generated texts first differ                                                                ~20 min
  printf "== node check (kern_g on L1 data, 48 x 200k calls; ~40%% normal): "; BK_TO=1 timeout -s KILL 120 $B/bench-kern 48 64 200000 2>&1 | grep -m1 "kern_g (real)" | sed 's/  */ /g'
  echo "== test-mixer replay node (every ubatch; single int8 rounding flips show as isolated 1e-4..2e-3)"
  GGML_SDOT_Q4=1 MIXER_RP=1 timeout -s KILL 600 $B/test-mixer 2>&1 | grep -E "ubatch|^mixer_rp|FAIL|ALL OK|supports_op" | sed 's/^/   /'
  D=/tmp/dsul-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 -ub 3 --chunks 4"
  GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld 2>&1 | grep -E "Final estimate" | sed 's/.*Final/== base (-ub 3, no rollback): Final/'
  kl() { echo "-- $1"; shift; env "$@" GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence 2>&1 | grep -E "Mean +PPL\(Q\)/PPL|Mean +KLD|Maximum KLD|Same top p" | sed 's/  */ /g; s/^/     /'; }
  kl "noise floor: no rollback, GGML_SPLITK=0" GGML_SPLITK=0
  kl "replay every ubatch, separate nodes (RP=0)" LLAMA_N_RS_SEQ=3 GGML_SDOT_MIXER_RP=0
  kl "replay every ubatch, replay node (RP=1)" LLAMA_N_RS_SEQ=3 GGML_SDOT_MIXER_RP=1
  printf "   engines in the RP=1 run: "; LLAMA_N_RS_SEQ=3 LLAMA_MOE_ENGINE_DEBUG=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 ${PP/--chunks 4/--chunks 1} 2>&1 | grep -E "build_mixer_half" | sort | uniq -c | sort -rn | head -n 4 | tr '\n' ';'; echo
  rm -rf $D
  [ -n "$SD" ] || { echo "no node-local stage dir"; exit 0; }
  mkdir -p "$SD/full"; echo "== staging"; ML=$(stage_full "$M"); MTL=$(stage_full "$MT"); [ -n "$ML" ] || { echo "target missing"; exit 0; }
  mtp() { local out=$1 d=$2; shift 2
    (unset LLAMA_ARG_LOAD_MODE; env "$@" GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $S -m $ML $PIN -p "$(printf "$CODE")" -n 128 --temp 0 --top-k 1 -c 2048 -md $MTL --spec-type draft-mtp --spec-draft-n-max $d > $out 2>&1); }
  res() { printf "%s | drafted %s accepted %s\n" "$(grep -E 'decoded' $1 | sed 's/.*speed: *//')" "$(grep -E 'n_drafted' $1 | sed 's/.*= *//')" "$(grep -E 'n_accept +=' $1 | sed 's/.*= *//')"; }
  echo "== LLAMA_MIXER_HALF=2 (replay node on copies vs the separate nodes)"
  for d in 2 3; do out=$(mktemp); mtp $out $d LLAMA_MIXER_HALF=2; printf "   d$d: "; res $out
    grep -E "mixer check: worst" $out | cut -c1-600 | sed 's/^/   /'; grep -E "mixer check: layer" $out | sort -k10 -g | tail -n 4 | sed 's/^/   /'; rm -f $out; done
  echo "== MTP d2: replay node on / off, accept counts and the first difference in the generated text"
  on=$(mktemp); off=$(mktemp); mtp $on 2 GGML_SDOT_MIXER_RP=1; mtp $off 2 GGML_SDOT_MIXER_RP=0
  printf "   RP=1: "; res $on; printf "   RP=0: "; res $off
  python3 - $on $off <<'PY'
import sys, re
def txt(p):
    t = open(p, errors='replace').read()
    m = re.search(r'```python\n', t); t = t[m.end():] if m else t
    return t.split('\n\nencoded')[0].split('decoded ')[0]
a, b = txt(sys.argv[1]), txt(sys.argv[2])
i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
print('   texts identical over %d chars' % i if a[:len(b)] == b[:len(a)] else '   first difference at char %d of %d/%d' % (i, len(a), len(b)))
for n, t in (('RP=1', a), ('RP=0', b)): print('   %s: ...%r' % (n, t[max(0, i - 60):i + 60]))
PY
  rm -f $on $off ;;
dsUK)
  # MTP step 1: the delta-net mixer half of a verify pass as one node (GGML_SDOT_MIXER_RP, default on): 1..4 tokens, rollback by
  # replay (the kept pending tokens replayed, state after the replay committed, new tokens' inputs stored pending) as the separate
  # nodes do; each weight tile read once for all tokens. dsUI: a verify pass took ~4500 nodes, 25.2 ms for 2 tokens (decode 10.7).
  # (1) node check; test-mixer replay sequences (vs the one-token node, model shapes); (2) LLAMA_MIXER_HALF=2: the replay node on
  # copies next to the separate nodes, per-layer worst difference; (3) engines taken; (4) tg128, then MTP d1/d2/d3 on code:
  # RP on / off / on (same greedy tokens: the accept counts must match); (5) MTP d2 op table and host / graph breakdown  ~20 min
  printf "== node check (kern_g on L1 data, 48 x 200k calls; ~40%% normal): "; BK_TO=1 timeout -s KILL 120 $B/bench-kern 48 64 200000 2>&1 | grep -m1 "kern_g (real)" | sed 's/  */ /g'
  echo "== test-mixer replay node"; GGML_SDOT_Q4=1 MIXER_RP=1 timeout -s KILL 600 $B/test-mixer 2>&1 | grep -E "^mixer_rp|FAIL|ALL OK|supports_op" | sed 's/^/   /'
  [ -n "$SD" ] || { echo "no node-local stage dir"; exit 0; }
  mkdir -p "$SD/full"; echo "== staging"; ML=$(stage_full "$M"); MTL=$(stage_full "$MT"); [ -n "$ML" ] || { echo "target missing"; exit 0; }
  mtp() { local out=$1 d=$2; shift 2
    if [ $d = 0 ]; then a="--spec-type none"; else a="-md $MTL --spec-type draft-mtp --spec-draft-n-max $d"; fi
    (unset LLAMA_ARG_LOAD_MODE; env "$@" GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $S -m $ML $PIN -p "$(printf "$CODE")" -n 128 --temp 0 --top-k 1 -c 2048 $a > $out 2>&1); }
  echo "== LLAMA_MIXER_HALF=2 (replay node on copies vs the separate nodes), MTP d2 and d3"
  for d in 2 3; do out=$(mktemp); mtp $out $d LLAMA_MIXER_HALF=2
    printf "   d$d: %s | accept %s\n" "$(grep -E 'decoded' $out | sed 's/.*speed: *//')" "$(grep -E 'accept +=' $out | grep -v n_accept | sed 's/.*= *//')"
    grep -E "mixer check: worst" $out | cut -c1-400 | sed 's/^/   /'; grep -E "mixer check: layer" $out | sort -k7 -g | tail -n 3 | sed 's/^/   /'; rm -f $out; done
  echo "== engines taken in an MTP d2 run"; out=$(mktemp); mtp $out 2 LLAMA_MOE_ENGINE_DEBUG=1
  grep -E "separate nodes|engine|half" $out | sort | uniq -c | sort -rn | head -n 12 | sed 's/^/   /'; rm -f $out
  # plain decode: llama-bench tg128 at d256 (llama-speculative-simple prints no result line without a drafter, dsUJ)
  printf "== plain decode tg128 @ d256: "; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"
  for arm in "GGML_SDOT_MIXER_RP=1" "GGML_SDOT_MIXER_RP=0" "GGML_SDOT_MIXER_RP=1"; do echo "== $arm"
    for d in 1 2 3; do out=$(mktemp); mtp $out $d $arm
      printf "   MTP d%d  %s | drafted %s accepted %s (%s)\n" $d "$(grep -E 'decoded' $out | sed 's/.*speed: *//')" "$(grep -E 'n_drafted' $out | sed 's/.*= *//')" \
             "$(grep -E 'n_accept +=' $out | sed 's/.*= *//')" "$(grep -E 'accept +=' $out | grep -v n_accept | sed 's/.*= *//')"; rm -f $out; done; done
  echo "== MTP d2: host / graph breakdown"; out=$(mktemp); mtp $out 2 GGML_CPU_PLAN_PROF=1 LLAMA_DECODE_PROF=1
  grep -E "decoded|accept  |GGML_CPU_PLAN_PROF|LLAMA_DECODE_PROF" $out | cut -c1-230 | sed 's/^/   /'; rm -f $out
  echo "== MTP d2, op table of the run (graphs 5-200, weight names)"; out=$(mktemp); mtp $out 2 GGML_OP_PROF_NAMES=1 GGML_OP_PROF=200 GGML_OP_PROF_SKIP=4
  awk '/=== GGML_OP_PROF \(/{f=1} f' $out | grep -vE "^SDOT|^$" | head -n 40 | cut -c1-150 | sed 's/^/   /'; rm -f $out ;;
dsUJ)
  # MTP step 0 (dsUI: MTP d1 67.0 tok/s at 88% accepted, d3 69.0 at 75%, plain ~93; verify graph ~4500 nodes, 27 ms at k=3):
  # (a) GGML_SDOT_Q8=1: the MTP head's q8_0 weights (attn_q / attn_output / hc down_inject) on SDOT int8 tiles, exact (were
  # CPU_REPACK at 0.11-0.14 TOPS, ~2.3 ms per d2 step); (b) GGML_TOPK_SPLIT=1: vocabulary TOP_K split over the threads (was one
  # thread, 233 us, 4 per step). (1) node check; tests (q8_0 dense, top-k); (2) MTP d1/d2/d3 on code: defaults / Q8=0 /
  # TOPK_SPLIT=0 / defaults, plain decode in between; (3) op table of an MTP d2 run                                         ~22 min
  printf "== node check (kern_g on L1 data, 48 x 200k calls; ~40%% normal): "; BK_TO=1 timeout -s KILL 120 $B/bench-kern 48 64 200000 2>&1 | grep -m1 "kern_g (real)" | sed 's/  */ /g'
  printf "== test-sdot q8_0: "; GGML_SDOT_Q4=1 SDOT_TEST_Q8=1 timeout -s KILL 300 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; echo
  printf "== test-sdot top-k: "; SDOT_TEST_TOPK=1 timeout -s KILL 300 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; echo
  [ -n "$SD" ] || { echo "no node-local stage dir"; exit 0; }
  mkdir -p "$SD/full"; echo "== staging"; ML=$(stage_full "$M"); MTL=$(stage_full "$MT"); [ -n "$ML" ] || { echo "target missing"; exit 0; }
  run() { local tag="$1"; shift; out=$(mktemp)
    (unset LLAMA_ARG_LOAD_MODE; env "$@" GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $S -m $ML $PIN -p "$(printf "$CODE")" -n 128 --temp 0 --top-k 1 -c 2048 $SPEC > $out 2>&1)
    printf "   %-34s %s | %s\n" "$tag" "$(grep -E 'decoded' $out | sed 's/.*speed: *//')" "$(grep -E 'accept  ' $out | sed 's/.*accept *= *//')"; rm -f $out; }
  for arm in "GGML_SDOT_Q8=1" "GGML_SDOT_Q8=0" "GGML_TOPK_SPLIT=0" "GGML_SDOT_Q8=1"; do echo "== $arm"
    SPEC="--spec-type none"; run "plain decode" $arm
    for d in 1 2 3; do SPEC="-md $MTL --spec-type draft-mtp --spec-draft-n-max $d"; run "MTP d$d" $arm; done; done
  echo "== MTP d2, op table of the run (graphs 5-200, weight names)"; out=$(mktemp)
  (unset LLAMA_ARG_LOAD_MODE; GGML_OP_PROF_NAMES=1 GGML_OP_PROF=200 GGML_OP_PROF_SKIP=4 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $S -m $ML $PIN -p "$(printf "$CODE")" -n 128 --temp 0 --top-k 1 -c 2048 -md $MTL --spec-type draft-mtp --spec-draft-n-max 2 > $out 2>&1)
  awk '/=== GGML_OP_PROF \(/{f=1} f' $out | grep -vE "^SDOT|^$" | head -n 40 | cut -c1-150 | sed 's/^/   /'; rm -f $out ;;
dsUI)
  # MTP diagnosis with today's decode (93.6 tok/s). GPUs: a k-token verify pass costs ~1 decode step; here dsTL measured a 2-token
  # pass at 20-23 ms vs 10.7. (1) node check; (2) k-token pass ms at d256, k=1..4; (3) plain decode and MTP d1/d2/d3 on code with
  # the host / graph breakdown (LLAMA_DECODE_PROF, GGML_CPU_PLAN_PROF); (4) which engines MTP passes take (LLAMA_MOE_ENGINE_DEBUG);
  # (5) op table of an MTP d2 run (graphs 5-200, weight names)                                                              ~16 min
  printf "== node check (kern_g on L1 data, 48 x 200k calls; ~40%% normal): "; BK_TO=1 timeout -s KILL 120 $B/bench-kern 48 64 200000 2>&1 | grep -m1 "kern_g (real)" | sed 's/  */ /g'
  [ -n "$SD" ] || { echo "no node-local stage dir"; exit 0; }
  mkdir -p "$SD/full"; echo "== staging"; ML=$(stage_full "$M"); MTL=$(stage_full "$MT"); [ -n "$ML" ] || { echo "target missing"; exit 0; }
  BL="${BENCH0/-m $M/-m $ML}"
  printf "== k-token pass at d256: "
  (unset LLAMA_ARG_LOAD_MODE; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BL -p 1,2,3,4 -n 0 -d 256 -r 10 -o jsonl 2>/dev/null) | python3 -c "
import sys, json
r = [json.loads(l) for l in sys.stdin if l.startswith('{')]
print('  '.join('k=%d %.2f ms' % (d['n_prompt'], 1000.0 * d['n_prompt'] / d['avg_ts']) for d in r))"
  for d in 0 1 2 3; do out=$(mktemp)
    if [ $d = 0 ]; then a="--spec-type none"; else a="-md $MTL --spec-type draft-mtp --spec-draft-n-max $d"; fi
    (unset LLAMA_ARG_LOAD_MODE; GGML_SDOT_NUMA_MOVE=1 GGML_CPU_PLAN_PROF=1 LLAMA_DECODE_PROF=1 timeout -s KILL 600 $S -m $ML $PIN -p "$(printf "$CODE")" -n 128 --temp 0 --top-k 1 -c 2048 $a > $out 2>&1)
    echo "-- MTP draft $d (0 = no drafter)"; grep -E "decoded|accept  |GGML_CPU_PLAN_PROF|LLAMA_DECODE_PROF" $out | cut -c1-230 | sed 's/^/   /'; rm -f $out; done
  echo "== engines taken in an MTP d2 run (first messages)"; out=$(mktemp)
  (unset LLAMA_ARG_LOAD_MODE; LLAMA_MOE_ENGINE_DEBUG=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $S -m $ML $PIN -p "$(printf "$CODE")" -n 32 --temp 0 --top-k 1 -c 2048 -md $MTL --spec-type draft-mtp --spec-draft-n-max 2 > $out 2>&1)
  grep -E "separate nodes|engine|half" $out | sort | uniq -c | sort -rn | head -n 12 | sed 's/^/   /'; rm -f $out
  echo "== MTP d2, op table of the run (graphs 5-200, weight names)"; out=$(mktemp)
  (unset LLAMA_ARG_LOAD_MODE; GGML_OP_PROF_NAMES=1 GGML_OP_PROF=200 GGML_OP_PROF_SKIP=4 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $S -m $ML $PIN -p "$(printf "$CODE")" -n 128 --temp 0 --top-k 1 -c 2048 -md $MTL --spec-type draft-mtp --spec-draft-n-max 2 > $out 2>&1)
  awk '/=== GGML_OP_PROF \(/{f=1} f' $out | grep -vE "^SDOT|^$" | head -n 45 | cut -c1-150 | sed 's/^/   /'; rm -f $out ;;
dsUG)
  # small prefill items, A/B on one node. New defaults: (a) GGML_ARGSORT_TOPK=1: an ARGSORT read only through a first-k view (MoE
  # top-8 of 256) is a partial sort, same k entries (dsTV: 186 us per call); (b) GGML_FUSE_GLU_PP_DENSE=1: prefill dense gate + up
  # + SwiGLU (shared expert) as one kern_p node; (c) GGML_LI_SKIP_MASKED=1: the lightning indexer skips causally masked pairs
  # (exact) with rows round-robin over threads. (1) node check; test-sdot top-k and fused GLU (dense + MoE); (2) pp512 r=3
  # mirrored: defaults / TOPK=0 / GLU_PP_DENSE=0 / LI_SKIP=0 / LI_SKIP=0 / GLU_PP_DENSE=0 / TOPK=0 / defaults; (3) tg128;
  # (4) KLD of the new defaults vs all three off (-ub 512, 8 chunks)                                                          ~24 min
  printf "== node check (kern_g on L1 data, 48 x 200k calls; ~40%% normal): "; BK_TO=1 timeout -s KILL 120 $B/bench-kern 48 64 200000 2>&1 | grep -m1 "kern_g (real)" | sed 's/  */ /g'
  printf "== test-sdot top-k: "; SDOT_TEST_TOPK=1 timeout -s KILL 300 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; echo
  printf "== test-sdot fused GLU (MoE + dense): "; GGML_SDOT_Q4=1 SDOT_TEST_GLUPP=1 timeout -s KILL 900 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; echo
  echo "== pp512 tok/s by arm (-ub 512, r=3, mirrored)"
  for e in "GGML_ARGSORT_TOPK=1" "GGML_ARGSORT_TOPK=0" "GGML_FUSE_GLU_PP_DENSE=0" "GGML_LI_SKIP_MASKED=0" "GGML_LI_SKIP_MASKED=0" "GGML_FUSE_GLU_PP_DENSE=0" "GGML_ARGSORT_TOPK=0" "GGML_ARGSORT_TOPK=1"; do printf "   %-26s" "$e"
    env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 512 -n 0 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('pp512 %.1f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"; done
  printf "== tg128 @ d256: "; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"
  D=$(mktemp -d); cat README.md docs/*.md 2>/dev/null | head -c 200000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 -ub 512 --chunks 8"
  GGML_ARGSORT_TOPK=0 GGML_FUSE_GLU_PP_DENSE=0 GGML_LI_SKIP_MASKED=0 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld 2>&1 | grep -E "Final estimate" | sed 's/.*Final/== base (all three off): Final/'
  echo "-- new defaults"; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence 2>&1 | grep -E "Mean +KLD|Same top p" | sed 's/  */ /g; s/^/     /'; rm -rf $D ;;
dsUH)
  # small prefill items: pp512 op table with the new defaults (ARGSORT, shared-expert GLU, LIGHTNING_INDEXER rows)           ~9 min
  printf "== node check (kern_g on L1 data, 48 x 200k calls; ~40%% normal): "; BK_TO=1 timeout -s KILL 120 $B/bench-kern 48 64 200000 2>&1 | grep -m1 "kern_g (real)" | sed 's/  */ /g'
  echo "== pp512 op table, defaults (per 4 prompts)"
  GGML_OP_PROF_NAMES=1 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=4 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 512 -n 0 -r 5 2>&1 >/dev/null | \
    awk '/=== GGML_OP_PROF \(/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' | grep -vE "^SDOT|^$" | head -n 45 | cut -c1-150 | sed 's/^/   /' ;;
dsUC|dsUD|dsUE|dsUF)
  # GGML_SDOT_PK_U8 on four nodes at once (same part, four names): does the dsTY/dsTZ/dsUA collapse follow the node? The copy
  # has a memory guard (MemAvailable after it > 2 GB; the first run's 8 GB skipped every tensor: ~6 GB free with the model
  # resident) and is mlock'ed; a skipped tensor is now remembered (re-deciding per call cost -5%). (1) node check, memory; (2) pp512 r=3 per arm with
  # swap-out / major-fault deltas: U8=0 / U8=1 / U8=1 / U8=0 / U8=1; (3) U8=1 pp512 + tg128 in one process (copy resident
  # during decode) with the build summary; memory after                                                                     ~16 min
  printf "== node check (kern_g on L1 data, 48 x 200k calls; ~40%% normal): "; BK_TO=1 timeout -s KILL 120 $B/bench-kern 48 64 200000 2>&1 | grep -m1 "kern_g (real)" | sed 's/  */ /g'
  vm() { awk '/^(pswpout|pswpin|pgmajfault) /{printf "%s=%s ", $1, $2}' /proc/vmstat; }
  mem() { free -m | awk '/^Mem:/{printf "used %s MB, available %s MB", $3, $7} /^Swap:/{printf ", swap used %s of %s MB", $3, $2}'; }
  echo "== memory before: $(mem); ulimit -l $(ulimit -l)"
  echo "== pp512 tok/s by arm (-ub 512, r=3) with vmstat deltas"
  for e in "GGML_SDOT_PK_U8=0" "GGML_SDOT_PK_U8=1" "GGML_SDOT_PK_U8=1" "GGML_SDOT_PK_U8=0" "GGML_SDOT_PK_U8=1"; do printf "   %-20s" "$e"
    a=$(vm); r=$(env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 512 -n 0 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('pp512 %.1f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"); b=$(vm)
    echo "$r   before: $a  after: $b"; done
  echo "== U8=1, pp512 then tg128 in one process (copy resident during decode)"
  U8S=$(mktemp)
  GGML_SDOT_PK_U8=1 GGML_SDOT_PK_U8_SUMMARY=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 512 -n 128 -r 3 -o jsonl 2>$U8S | \
    python3 -c "import sys,json; [print('   %s %.2f tok/s' % ('pp512' if json.loads(l)['n_prompt'] else 'tg128', json.loads(l)['avg_ts'])) for l in sys.stdin if l.startswith('{')]"
  grep -m1 "pk_u8:" $U8S | sed 's/^/   /'; rm -f $U8S
  echo "== memory after: $(mem)" ;;
dsUB)
  # round 6 follow-up, defaults back to round 5 (PK_U8 off, GDN chunk off). dsTY/dsTZ swung between ~535 and ~710 with tg128 at
  # 79.6 and a 2.2-8.3 s pass in dsUA: memory reclaim from the 1.7 GB pre-unpacked copy? (1) node check, memory and swap before;
  # (2) pp512 r=3 per arm with the swap-out / major-fault counters of each arm: defaults / PK_U8=1 / PK_U8=1 / defaults;
  # (3) tg128 @ d256; memory after                                                                                          ~12 min
  printf "== node check (kern_g on L1 data, 48 x 200k calls; ~40%% normal): "; BK_TO=1 timeout -s KILL 120 $B/bench-kern 48 64 200000 2>&1 | grep -m1 "kern_g (real)" | sed 's/  */ /g'
  vm() { awk '/^(pswpout|pswpin|pgmajfault) /{printf "%s=%s ", $1, $2}' /proc/vmstat; }
  echo "== memory before: $(free -m | awk '/^Mem:/{printf "used %s MB, available %s MB", $3, $7} /^Swap:/{printf ", swap used %s of %s MB", $3, $2}')"
  echo "== pp512 tok/s by arm (-ub 512, r=3) with vmstat deltas"
  for e in "GGML_SDOT_PK_U8=0" "GGML_SDOT_PK_U8=1" "GGML_SDOT_PK_U8=1" "GGML_SDOT_PK_U8=0"; do printf "   %-20s" "$e"
    a=$(vm); r=$(env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 512 -n 0 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('pp512 %.1f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"); b=$(vm)
    echo "$r   before: $a  after: $b"; done
  printf "== tg128 @ d256: "; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"
  echo "== memory after: $(free -m | awk '/^Mem:/{printf "used %s MB, available %s MB", $3, $7} /^Swap:/{printf ", swap used %s of %s MB", $3, $2}')" ;;
dsTX)
  # round 6 correctness + kernels: (a) GGML_SDOT_PK_U8 (default 1): dense prefill weights pre-unpacked to bytes; (b) GGML_GDN_CHUNK
  # (default 64): chunked delta rule (phase 1 per head x 64-token chunk, phase 2 per 16-row block). (1) node check; (2) test-sdot
  # PK (U8 on), fused GLU; test-gdn (chunked T=64..700 included); (3) kernel bench, q4_g64 packed vs pre-unpacked (L1);
  # (4) GDN bench: chunked vs GGML_GDN_CHUNK=0 (pair kernel)                                                                ~12 min
  printf "== node check (kern_g on L1 data, 48 x 200k calls; fx04 ~40%%, fx03 ~36%%): "; BK_TO=1 timeout -s KILL 120 $B/bench-kern 48 64 200000 2>&1 | grep -m1 "kern_g (real)" | sed 's/  */ /g'
  printf "== test-sdot PK (U8): "; GGML_SDOT_Q4=1 SDOT_TEST_PK=1 timeout -s KILL 900 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; echo
  printf "== test-sdot fused GLU: "; GGML_SDOT_Q4=1 SDOT_TEST_GLUPP=1 timeout -s KILL 900 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; echo
  printf "== test-gdn: "; timeout -s KILL 900 $B/test-gdn 2>&1 | grep -E "FAIL|ALL OK" | head -n 6 | tr '\n' ' '; echo
  echo "== kernel bench (L1, K=2048), q4_g64 packed vs pre-unpacked"
  BK_FROM=19 BK_G64=1 timeout -s KILL 600 $B/bench-kern 48 64 200000 2>&1 | grep -E "==|PK " | sed 's/^/   /'
  for e in "GGML_GDN_CHUNK=64" "GGML_GDN_CHUNK=0"; do echo "== GDN bench, $e"
    env $e GDN_BENCH=1 timeout -s KILL 300 $B/test-gdn 2>&1 | grep "GDN bench" | sed 's/^/   /'; done ;;
dsTY)
  # round 6 end to end: pp512 r=3 mirrored: defaults / PK_U8=0 / GDN_CHUNK=0 / GDN_CHUNK=0 / PK_U8=0 / defaults; pp2048 -ub 2048;
  # tg128 @ d256 (decode unchanged); KLD of the chunked delta rule vs the pair kernel (-ub 512, 8 chunks)                 ~22 min
  printf "== node check (kern_g on L1 data, 48 x 200k calls; fx04 ~40%%, fx03 ~36%%): "; BK_TO=1 timeout -s KILL 120 $B/bench-kern 48 64 200000 2>&1 | grep -m1 "kern_g (real)" | sed 's/  */ /g'
  echo "== pp512 tok/s by arm (-ub 512, r=3, mirrored)"
  for e in "GGML_SDOT_PK_U8=1" "GGML_SDOT_PK_U8=0" "GGML_GDN_CHUNK=0" "GGML_GDN_CHUNK=0" "GGML_SDOT_PK_U8=0" "GGML_SDOT_PK_U8=1"; do printf "   %-22s" "$e"
    env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 512 -n 0 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('pp512 %.1f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"; done
  printf "   %-22s" "pp2048 -ub 2048"; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 2048 -n 0 -ub 2048 -b 2048 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('pp2048 %.1f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"
  printf "== tg128 @ d256: "; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"
  D=/tmp/dsty-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 200000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 -ub 512 --chunks 8"
  GGML_GDN_CHUNK=0 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld 2>&1 | grep -E "Final estimate" | sed 's/.*Final/== base (GDN_CHUNK=0): Final/'
  echo "-- chunked delta rule"; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence 2>&1 | grep -E "Final estimate|Mean +KLD|Same top p" | sed 's/  */ /g; s/^/     /'; rm -rf $D ;;
dsTZ)
  # round 6: PLE read-ahead and page placement. LLAMA_PLE_ASYNC=1: prefill PLE rows read by the background reader from set_input
  # on (512 in flight), the gather node in layer 1 instead of first; GGML_CPU_BUF_INTERLEAVE=0: compute buffer pages by first
  # touch instead of interleaved. pp512 r=3 mirrored: defaults / PLE_ASYNC=1 / INTERLEAVE=0 / INTERLEAVE=0 / PLE_ASYNC=1 /
  # defaults; then one PLE_ASYNC=1 run with the reader's timing (GGML_ROWS_PREFETCH_DEBUG)                               ~17 min
  printf "== node check (kern_g on L1 data, 48 x 200k calls; fx04 ~40%%, fx03 ~36%%): "; BK_TO=1 timeout -s KILL 120 $B/bench-kern 48 64 200000 2>&1 | grep -m1 "kern_g (real)" | sed 's/  */ /g'
  echo "== pp512 tok/s by arm (-ub 512, r=3, mirrored)"
  for e in "LLAMA_PLE_ASYNC=0" "LLAMA_PLE_ASYNC=1" "GGML_CPU_BUF_INTERLEAVE=0" "GGML_CPU_BUF_INTERLEAVE=0" "LLAMA_PLE_ASYNC=1" "LLAMA_PLE_ASYNC=0"; do printf "   %-26s" "$e"
    env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 512 -n 0 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('pp512 %.1f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"; done
  echo "== PLE reader timing (LLAMA_PLE_ASYNC=1, pp512 r=2)"
  LLAMA_PLE_ASYNC=1 GGML_ROWS_PREFETCH_DEBUG=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 512 -n 0 -r 2 2>&1 >/dev/null | grep -E "rows prefetch" | head -n 6 | sed 's/^/   /' ;;
dsUA)
  # round 6 profiles with the new defaults: (1) node check; (2) GDN_STAT (chunked); (3) pp512 op table                     ~9 min
  printf "== node check (kern_g on L1 data, 48 x 200k calls; fx04 ~40%%, fx03 ~36%%): "; BK_TO=1 timeout -s KILL 120 $B/bench-kern 48 64 200000 2>&1 | grep -m1 "kern_g (real)" | sed 's/  */ /g'
  echo "== pp512 GDN stats"
  GGML_GDN_STAT=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 512 -n 0 -r 3 2>&1 >/dev/null | awk '/GGML_GDN_STAT/{f=1} f' | grep -v GDN_NUMA | head -n 8 | sed 's/^/   /'
  echo "== pp512 op table, defaults (per 4 prompts)"
  GGML_OP_PROF_NAMES=1 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=4 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 512 -n 0 -r 5 2>&1 >/dev/null | \
    awk '/=== GGML_OP_PROF \(/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' | grep -vE "^SDOT|^$" | head -n 45 | cut -c1-150 | sed 's/^/   /' ;;
dsTW)
  # delta rule diagnosis. dsTV: busy 1597 us per call (store prefetch: -4% only), ~1150 cycles per token per row block against a
  # ~260-cycle FP bound, so not the output-store miss. (1) node check; (2) test-gdn with GGML_GDN_BC=1 (scalar-broadcast FMAs
  # instead of ld1rq + indexed FMLA); (3) test-gdn bench (cache-resident: 1 thread x 2 heads; 1 CMG x 8 heads; model shape 48 x
  # 32 heads) for: default (pair), PAIR=0, BC=1, NOOUT=1 (no output stores), PFW=0; (4) pp512 r=3 mirrored: default / BC=1  ~11 min
  printf "== node check (kern_g on L1 data; fx04 40%%, fx03 36%%): "; timeout -s KILL 120 $B/bench-kern 48 64 20000 2>&1 | grep -m1 "kern_g (real)" | sed 's/  */ /g'
  printf "== test-gdn GGML_GDN_BC=1: "; GGML_GDN_BC=1 timeout -s KILL 600 $B/test-gdn 2>&1 | grep -E "FAIL|ALL OK" | head -n 4 | tr '\n' ' '; echo
  for e in "GGML_GDN_PAIR=1" "GGML_GDN_PAIR=0" "GGML_GDN_BC=1" "GGML_GDN_NOOUT=1" "GGML_GDN_PFW=0"; do echo "== GDN bench, $e"
    env $e GDN_BENCH=1 timeout -s KILL 300 $B/test-gdn 2>&1 | grep "GDN bench" | sed 's/^/   /'; done
  echo "== pp512 tok/s by arm (-ub 512, r=3, mirrored)"
  for e in "GGML_GDN_BC=0" "GGML_GDN_BC=1" "GGML_GDN_BC=1" "GGML_GDN_BC=0"; do printf "   %-22s" "$e"
    env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 512 -n 0 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('pp512 %.1f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"; done ;;
dsTU)
  # prefill round 4, A/B on one node. New defaults (prefetch only, results unchanged): (a) GGML_GDN_PFW=8: the delta rule's output
  # line 8 tokens ahead is prefetched for store (each token writes a fresh line 16 KB from the last; dsTT ~1200 cycles per token
  # per row block vs a ~260-cycle compute bound); (b) GGML_SDOT_PK_OPF=1: kern_p prefetches for store the output lines of the next
  # tile block (hc_*_up K=256 at 4.0 TOPS vs 8.9 for K=2048). (1) node check; (2) test-gdn, test-sdot PK; (3) pp512 r=3
  # mirrored: defaults / OPF=0 / PFW=0 / PFW=0 / OPF=0 / defaults; (4) tg128 @ d256                                        ~15 min
  printf "== node check (kern_g on L1 data; fx04 40%%, fx03 36%%): "; timeout -s KILL 120 $B/bench-kern 48 64 20000 2>&1 | grep -m1 "kern_g (real)" | sed 's/  */ /g'
  printf "== test-gdn: "; timeout -s KILL 600 $B/test-gdn 2>&1 | grep -E "FAIL|ALL OK" | head -n 4 | tr '\n' ' '; echo
  printf "== test-sdot PK: "; GGML_SDOT_Q4=1 SDOT_TEST_PK=1 timeout -s KILL 600 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; echo
  echo "== pp512 tok/s by arm (-ub 512, r=3, mirrored)"
  for e in "GGML_SDOT_PK_OPF=1" "GGML_SDOT_PK_OPF=0" "GGML_GDN_PFW=0" "GGML_GDN_PFW=0" "GGML_SDOT_PK_OPF=0" "GGML_SDOT_PK_OPF=1"; do printf "   %-22s" "$e"
    env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 512 -n 0 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('pp512 %.1f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"; done
  printf "== tg128 @ d256: "; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" ;;
dsTV)
  # prefill round 4, profiles with the new defaults: (1) node check; (2) GGML_GDN_STAT busy per thread; (3) pp512 op table  ~8 min
  printf "== node check (kern_g on L1 data; fx04 40%%, fx03 36%%): "; timeout -s KILL 120 $B/bench-kern 48 64 20000 2>&1 | grep -m1 "kern_g (real)" | sed 's/  */ /g'
  echo "== pp512 GDN stats"
  GGML_GDN_STAT=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 512 -n 0 -r 3 2>&1 >/dev/null | awk '/GGML_GDN_STAT/{f=1} f' | grep -v GDN_NUMA | head -n 8 | sed 's/^/   /'
  echo "== pp512 op table, defaults (per 4 prompts)"
  GGML_OP_PROF_NAMES=1 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=4 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 512 -n 0 -r 5 2>&1 >/dev/null | \
    awk '/=== GGML_OP_PROF \(/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' | grep -vE "^SDOT|^$" | head -n 40 | cut -c1-150 | sed 's/^/   /' ;;
dsTS)
  # prefill round 3, A/B on one node. New defaults: (a) GGML_FUSE_GLU_PP=1: MoE gate + up + SwiGLU in one node (route and
  # quantize once, both expert matmuls per item, SwiGLU epilogue; the matcher now takes the builder's up / gate / glu order);
  # (b) GGML_GDN_PAIR=1: delta rule column form on two row blocks of a head at once (dsTQ: 5 vs 6 items per thread, max/mean 1.20,
  # ~16 GFLOPS per core); (c) GGML_SDOT_MOE_QORD=1 (dsTQ: quantize 156 vs 174 us). (1) node check; (2) test-sdot fused prefill
  # GLU vs stock, test-gdn; (3) pp512 r=3 mirrored: defaults / GLU_PP=0 / GDN_PAIR=0 / GDN_PAIR=0 / GLU_PP=0 / defaults;
  # (4) pp2048 -ub 2048; (5) tg128 @ d256 (decode must be unchanged)                                                        ~17 min
  printf "== node check (kern_g on L1 data; ~43%% = normal 2.0 GHz node (dsTO)): "; timeout -s KILL 120 $B/bench-kern 48 64 20000 2>&1 | grep -m1 "kern_g (real)" | sed 's/  */ /g'
  printf "== test-sdot fused prefill GLU: "; GGML_SDOT_Q4=1 SDOT_TEST_GLUPP=1 timeout -s KILL 900 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; echo
  printf "== test-gdn: "; timeout -s KILL 600 $B/test-gdn 2>&1 | grep -E "FAIL|ALL OK" | head -n 4 | tr '\n' ' '; echo
  echo "== pp512 tok/s by arm (-ub 512, r=3, mirrored)"
  for e in "GGML_FUSE_GLU_PP=1" "GGML_FUSE_GLU_PP=0" "GGML_GDN_PAIR=0" "GGML_GDN_PAIR=0" "GGML_FUSE_GLU_PP=0" "GGML_FUSE_GLU_PP=1"; do printf "   %-22s" "$e"
    env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 512 -n 0 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('pp512 %.1f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"; done
  printf "   %-22s" "pp2048 -ub 2048"; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 2048 -n 0 -ub 2048 -b 2048 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('pp2048 %.1f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"
  printf "== tg128 @ d256: "; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" ;;
dsTT)
  # prefill round 3, profiles with the new defaults: (1) node check; (2) pp512 with GGML_SDOT_MOE_STAT (the gate/up kind is now
  # the fused node: both matmuls per item) and GGML_GDN_STAT (busy per thread with pairs); (3) pp512 op table, all rows      ~10 min
  printf "== node check (kern_g on L1 data; ~43%% = normal 2.0 GHz node (dsTO)): "; timeout -s KILL 120 $B/bench-kern 48 64 20000 2>&1 | grep -m1 "kern_g (real)" | sed 's/  */ /g'
  echo "== pp512 stats (GGML_SDOT_MOE_STAT=1 GGML_GDN_STAT=1)"
  GGML_SDOT_MOE_STAT=1 GGML_GDN_STAT=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 512 -n 0 -r 3 2>&1 >/dev/null | \
    awk '/GGML_SDOT_MOE_STAT|GGML_GDN_STAT/{f=1} f' | grep -v GDN_NUMA | head -n 50 | sed 's/^/   /'
  echo "== pp512 op table, defaults (per 4 prompts, all rows)"
  GGML_OP_PROF_NAMES=1 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=4 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 512 -n 0 -r 5 2>&1 >/dev/null | \
    awk '/=== GGML_OP_PROF \(/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' | grep -vE "^SDOT|^$" | head -n 70 | cut -c1-150 | sed 's/^/   /' ;;
dsTQ)
  # prefill diagnostics, round 2 (dsTP: MoE quantize 143 us per call, matmul 1074 us; GDN 71 ms per pass with 27% wait).
  # (1) pp512 with GGML_SDOT_MOE_STAT (now split into gate/up calls with a shared activation row and down calls with one row per
  # slot; matmul time per expert-size bin with per-core GB/s and GOPS; weight passes = token groups kern_p really runs) and
  # GGML_GDN_STAT (delta-rule busy time per thread in prefill: static imbalance or something else); (2) the same with
  # GGML_SDOT_MOE_QORD=1 (gate/up quantize: whole row first, then one copy stream per slot); (3) pp512 op table, all rows  ~10 min
  st() { env "$@" GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 512 -n 0 -r 3 2>&1 >/dev/null | \
    awk '/GGML_SDOT_MOE_STAT|GGML_GDN_STAT/{f=1} f' | head -n 60 | sed 's/^/   /'; }
  echo "== pp512 stats, defaults (GGML_SDOT_MOE_STAT=1 GGML_GDN_STAT=1)"; st GGML_SDOT_MOE_STAT=1 GGML_GDN_STAT=1
  echo "== pp512 MoE stats, GGML_SDOT_MOE_QORD=1"; st GGML_SDOT_MOE_STAT=1 GGML_SDOT_MOE_QORD=1
  echo "== pp512 op table, defaults (per 4 prompts, all rows)"
  GGML_OP_PROF_NAMES=1 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=4 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 512 -n 0 -r 5 2>&1 >/dev/null | \
    awk '/=== GGML_OP_PROF \(/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' | grep -vE "^SDOT|^$" | head -n 70 | cut -c1-150 | sed 's/^/   /' ;;
dsTR)
  # A/B of this round's knobs on one node: (1) test-sdot PK suite with GGML_SDOT_MOE_QORD=1 (must stay bit-identical);
  # (2) pp512 r=3 mirrored: defaults / QORD=1 / GGML_GDN_NUMA=0 (is the state placement still worth anything in prefill) /
  # QORD=1 / defaults                                                                                                       ~13 min
  printf "== test-sdot PK, GGML_SDOT_MOE_QORD=1: "; GGML_SDOT_MOE_QORD=1 GGML_SDOT_Q4=1 SDOT_TEST_PK=1 timeout -s KILL 600 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; echo
  echo "== pp512 tok/s by arm (-ub 512, r=3, mirrored)"
  for e in "GGML_SDOT_PK=1" "GGML_SDOT_MOE_QORD=1" "GGML_GDN_NUMA=0" "GGML_SDOT_MOE_QORD=1" "GGML_SDOT_PK=1"; do printf "   %-22s" "$e"
    env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 512 -n 0 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('pp512 %.1f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"; done ;;
dsTP)
  # prefill diagnostics for the next round: (1) which layers carry the PLE (its gather can overlap the layers before the first);
  # (2) the MoE prefill phases (route / quantize / waits / matmul, GGML_SDOT_MOE_STAT): MUL_MAT_ID runs 5.9 TOPS against 8.9 for
  # the dense projections with the same kernel; (3) tg128 @ d256, to confirm decode is unchanged by the prefill work     ~7 min
  echo "== PLE layers / tensors"; python3 a64fx/tools/gguf-kv.py $M --tensors 'ple_key|per_layer' 'ple' 2>&1 | head -n 24 | sed 's/^/   /'
  echo "== MoE prefill phases, pp512 (GGML_SDOT_MOE_STAT=1)"
  GGML_SDOT_MOE_STAT=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 512 -n 0 -r 3 2>&1 >/dev/null | grep -A14 "GGML_SDOT_MOE_STAT" | head -n 30 | sed 's/^/   /'
  printf "== tg128 @ d256: "; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f tok/s' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]" ;;
dsTO)
  # prefill GEMM v2, round 2. dsTM/dsTN: PK on pp512 717 vs 628 (-ub 512), pp2048 619 vs 531 (-ub 2048), KLD 0; kernel bench
  # 2x12 q4_g64 51% of peak. Changes: (a) the bench's kern_m / kern_c read token t%8, so their TK12 "54-59%" did 2/3 of the work
  # (clang merged the aliased chains): now 12 distinct tokens; (b) kern_p 1 x TK in kern_m order (1x12 was 37%: consecutive
  # nibble groups hit the same accumulator), GGML_SDOT_PK_RT=1; (c) MoE expert weights L2-prefetched 16 blocks ahead (MPF=4,
  # new default; MUL_MAT_ID streamed ~100 GB/s); (d) token-group-outer loop for K <= 1024 (hc_*_up K=256 at 3.6 TOPS).
  # (1) test-sdot PK in both tile modes; (2) kernel bench; (3) pp512 by arm (-ub 512, r=3): default / RT=1 / MPF=0 / ORD=1 /
  # default; (4) pp2048 -ub 2048 default; (5) pp512 op table, default                                                   ~18 min
  for e in "GGML_SDOT_PK_RT=2" "GGML_SDOT_PK_RT=1 GGML_SDOT_PK_ORD=2"; do printf "== test-sdot PK (%s): " "$e"
    env $e GGML_SDOT_Q4=1 SDOT_TEST_PK=1 timeout -s KILL 600 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK" | tr '\n' ' '; echo; done
  echo "== kernel bench (L1 data, K=2048; % of 0.4608 TOPS/core = 1.8 GHz peak; FX700 runs ~2.0 GHz)"
  timeout -s KILL 600 $B/bench-kern 48 64 200000 2>&1 | grep -E "==|kern_g \(real\)|SDOT \+ loads only|TK12 NACC2|TK8 NACC3|PK " | sed 's/^/   /'
  echo "== pp512 tok/s by arm (-ub 512, r=3)"
  for e in "GGML_SDOT_PK=1" "GGML_SDOT_PK_RT=1" "GGML_SDOT_PK_MPF=0" "GGML_SDOT_PK_ORD=1" "GGML_SDOT_PK=1"; do printf "   %-22s" "$e"
    env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 512 -n 0 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('pp512 %.1f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"; done
  printf "   %-22s" "pp2048 -ub 2048"; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 2048 -n 0 -ub 2048 -b 2048 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('pp2048 %.1f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"
  echo "== pp512 op table, defaults (per 4 prompts)"
  GGML_OP_PROF_NAMES=1 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=4 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 512 -n 0 -r 5 2>&1 >/dev/null | \
    awk '/=== GGML_OP_PROF \(/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' | grep -vE "^SDOT|^$" | head -n 30 | cut -c1-150 | sed 's/^/   /' ;;
dsTN)
  # prefill GEMM v2: (1) pp512 op tables with weight names, PK on vs off (MUL_MAT / MUL_MAT_ID per weight); (2) knobs, pp512 r=3
  # each: groups of <= 8 (2x8 is spill-free; 12 default), K chunks of 16 blocks (weights stay in L1 across token groups), MoE record
  # prefetch on, dense record + weight prefetch, MoE path off (dense only)                                              ~17 min
  for pk in 1 0; do echo "== pp512 op table, GGML_SDOT_PK=$pk (per 4 prompts)"
    GGML_SDOT_PK=$pk GGML_OP_PROF_NAMES=1 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=4 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 512 -n 0 -r 5 2>&1 >/dev/null | \
      awk '/=== GGML_OP_PROF \(/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' | grep -vE "^SDOT|^$" | head -n 40 | cut -c1-150 | sed 's/^/   /'; done
  echo "== pp512 tok/s by knob (-ub 512, r=3)"
  for e in "GGML_SDOT_PK=1" "GGML_SDOT_PK_TG=8" "GGML_SDOT_PK_KC=16" "GGML_SDOT_PK_MPF=1" "GGML_SDOT_PK_PF=3" "GGML_SDOT_PK_MOE=0" "GGML_SDOT_PK=1"; do printf "   %-22s" "$e"
    env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 512 -n 0 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('pp512 %.1f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"; done ;;
dsTL)
  # MTP path, step 1: the FFN half node takes 1-4 tokens (its one-token engine once per token inside the node; bit-exact with the
  # one-token node in test-ffnhalf), so verify passes and the MTP head's catch-up use it instead of hc mix + MUL_MAT_ID + combine
  # nodes; the MTP head's own FFN half too. (1) test-ffnhalf; (2) k-token pass ms at d256, LLAMA_FFN_HALF_T=4 (new) vs 1 (old);
  # (3) KLD at -ub 4 against the separate nodes (expect 0); (4) MTP d1/d2/d3 on code, new vs old; (5) op table of an MTP d1 run
  # with weight names (dsSE: 2 draft-head graphs per pass at ~3.2 ms each, 2-token verify 23 ms)                            ~20 min
  echo "== test-ffnhalf"; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $B/test-ffnhalf 2>&1 | grep -E "ffn half|FAIL|ALL OK" | sed 's/^/   /'
  [ -n "$SD" ] || { echo "no node-local stage dir"; exit 0; }
  mkdir -p "$SD/full"; echo "== staging"; ML=$(stage_full "$M"); MTL=$(stage_full "$MT"); [ -n "$ML" ] || { echo "target missing"; exit 0; }
  BL="${BENCH0/-m $M/-m $ML}"
  for t in 4 1; do printf "   k-token pass at d256, LLAMA_FFN_HALF_T=%s: " $t
    (unset LLAMA_ARG_LOAD_MODE; LLAMA_FFN_HALF_T=$t GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BL -p 1,2,3,4 -n 0 -d 256 -r 10 -o jsonl 2>/dev/null) | python3 -c "
import sys, json
r = [json.loads(l) for l in sys.stdin if l.startswith('{')]
print('  '.join('k=%d %.2f ms' % (d['n_prompt'], 1000.0 * d['n_prompt'] / d['avg_ts']) for d in r))"; done
  D=/tmp/dstl-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 200000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 -ub 4 --chunks 2"
  LLAMA_FFN_HALF=0 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld 2>&1 | grep -E "Final estimate" | sed 's/.*Final/== base (FFN half off, -ub 4): Final/'
  echo "-- FFN half on (4-token node)"; timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence 2>&1 | grep -E "Mean +KLD|Same top p" | sed 's/  */ /g; s/^/     /'; rm -rf $D
  for t in 4 1; do for d in 1 2 3; do out=/tmp/dstl-$$.txt
    (unset LLAMA_ARG_LOAD_MODE; LLAMA_FFN_HALF_T=$t GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $S -m $ML $PIN -p "$(printf "$CODE")" -n 128 --temp 0 --top-k 1 -c 2048 -md $MTL --spec-type draft-mtp --spec-draft-n-max $d > $out 2>&1)
    echo "-- MTP d$d, LLAMA_FFN_HALF_T=$t: $(grep -E 'decoded' $out | sed 's/.*decoded/decoded/') | $(grep -E 'accept  ' $out | sed 's/.*accept/accept/')"; rm -f $out; done; done
  echo "== MTP d1, op table of the run (graphs 5-200, weight names)"
  out=/tmp/dstl-$$.txt
  (unset LLAMA_ARG_LOAD_MODE; GGML_OP_PROF_NAMES=1 GGML_OP_PROF=200 GGML_OP_PROF_SKIP=4 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $S -m $ML $PIN -p "$(printf "$CODE")" -n 128 --temp 0 --top-k 1 -c 2048 -md $MTL --spec-type draft-mtp --spec-draft-n-max 1 > $out 2>&1)
  awk '/=== GGML_OP_PROF \(/{f=1} f' $out | grep -vE "^SDOT|^$" | head -n 40 | cut -c1-150 | sed 's/^/   /'; rm -f $out ;;
dsTK)
  # (1) dsTJ: L1 prefetch 8-48 lines ahead did nothing for the router dots / delta rule (L1 miss queue). Now L2 streaming prefetch
  # (pldl2strm / pstl2keep, as the SDOT kernels use): GGML_DOT_PFD 32 lines, GGML_GDN_PFD 16 row pairs vs both 0: tg128 mirrored,
  # phase tables; (3) prefill pp512 / pp2048 at -ub 512 / 2048 and the pp512 op table                                         ~16 min
  echo "== tg128 @ d256 tok/s (mirrored)"
  for e in "GGML_DOT_PFD=32 GGML_GDN_PFD=16" "GGML_DOT_PFD=0 GGML_GDN_PFD=0" "GGML_DOT_PFD=0 GGML_GDN_PFD=0" "GGML_DOT_PFD=32 GGML_GDN_PFD=16"; do
    printf "   %-34s" "$e"; env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"
  done
  echo "== engine phase tables, new defaults (GGML_MOE_PROF=1, d256, 96 tokens)"
  GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 2>&1 | grep -E "^persistent|A2:|A: wait|^mixer half|M5:" | sed 's/^/   /' 
  # (3) prefill: pp512 / pp2048 at -ub 512 and -ub 2048 (the dsPG baseline was pp512 ~610 tok/s), then the op table of pp512
  echo "== prefill tok/s"
  for ub in 512 2048; do printf "   -ub %-5s" $ub; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BENCH -p 512,2048 -n 0 -ub $ub -b 2048 -r 3 -o jsonl 2>/dev/null | python3 -c "
import sys, json
print('  '.join('pp%d %.1f' % (d['n_prompt'], d['avg_ts']) for d in (json.loads(l) for l in sys.stdin if l.startswith('{'))))"; done
  echo "== pp512 op table (per 4 prompts)"
  GGML_OP_PROF_NAMES=1 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=4 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 512 -n 0 -r 5 2>&1 >/dev/null | \
    awk '/=== GGML_OP_PROF \(/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' | grep -vE "^SDOT|^$" | head -n 34 | cut -c1-150 | sed 's/^/   /' ;;

dsTJ)
  # dsTH: bulk L2 requests at node entry (router rows) / conv step (state rows) changed nothing (92.5-93.5 all four ways): too many
  # outstanding requests at once, most dropped. Now paced: router dots prefetch GGML_DOT_PFD lines ahead (default 24, was 8), the delta
  # rule GGML_GDN_PFD row pairs ahead (default 8, was none). tg128 @ d256 mirrored: new / old (8, 0) / far (48, 16); phase tables  ~12 min
  echo "== tg128 @ d256 tok/s (mirrored)"
  for e in "GGML_DOT_PFD=24 GGML_GDN_PFD=8" "GGML_DOT_PFD=8 GGML_GDN_PFD=0" "GGML_DOT_PFD=48 GGML_GDN_PFD=16" \
           "GGML_DOT_PFD=48 GGML_GDN_PFD=16" "GGML_DOT_PFD=8 GGML_GDN_PFD=0" "GGML_DOT_PFD=24 GGML_GDN_PFD=8"; do
    printf "   %-34s" "$e"; env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"
  done
  echo "== engine phase tables, new defaults (GGML_MOE_PROF=1, d256, 96 tokens)"
  GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 2>&1 | grep -E "^persistent|^  |^mixer half" | grep -vE "^  per call|calls over" | sed 's/^/   /' ;;
dsTI)
  # MTP / DFlash2 revisited after the stall fix and the token engine (plain decode now 10.8 ms per token). The engine nodes are
  # decode-only (one token, no state replay), so a 2-4 token verify pass still runs the separate nodes: (1) k-token pass at depth 256,
  # k = 1..4; (2) end to end on the staged model: plain, MTP d1/d2/d3, DFlash2 Q8_0 n4, code and prose; greedy, 128 tokens  ~22 min
  [ -n "$SD" ] || { echo "no node-local stage dir"; exit 0; }
  mkdir -p "$SD/full"; echo "== staging"; ML=$(stage_full "$M"); MTL=$(stage_full "$MT"); DQ8=$(stage_full "$D/unsloth-dflash-Qwen4-35B-A3B-Q8_0.gguf"); [ -n "$ML" ] || { echo "target missing"; exit 0; }
  BL="${BENCH0/-m $M/-m $ML}"
  echo "== k-token pass at depth 256, ms"
  (unset LLAMA_ARG_LOAD_MODE; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BL -p 1,2,3,4 -n 0 -d 256 -r 10 -o jsonl 2>/dev/null) | python3 -c "
import sys, json
r = [json.loads(l) for l in sys.stdin if l.startswith('{')]
print('   ' + '  '.join('k=%d %.2f ms' % (d['n_prompt'], 1000.0 * d['n_prompt'] / d['avg_ts']) for d in r))"
  sp() { local label=$1 pr=$2; shift 2; local out=/tmp/dsti-$$.txt
    (unset LLAMA_ARG_LOAD_MODE; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $S -m $ML $PIN -p "$(printf "$pr")" -n 128 --temp 0 --top-k 1 -c 2048 "$@" > $out 2>&1)
    echo "-- $label exit=$? $(grep -E 'decoded' $out | sed 's/.*decoded/decoded/') | $(grep -E 'accept  ' $out | sed 's/.*accept/accept/')"; rm -f $out; }
  for pr in CODE PROSE; do P_="${!pr}"; lc=$(echo $pr | tr A-Z a-z)
    sp "$lc: MTP d1" "$P_" -md $MTL --spec-type draft-mtp --spec-draft-n-max 1
    sp "$lc: MTP d2" "$P_" -md $MTL --spec-type draft-mtp --spec-draft-n-max 2
    sp "$lc: MTP d3" "$P_" -md $MTL --spec-type draft-mtp --spec-draft-n-max 3
    [ -n "$DQ8" ] && sp "$lc: DFlash2 Q8_0 n4" "$P_" -md $DQ8 --spec-type draft-dflash2 --spec-draft-n-max 4
  done
  echo "== plain decode reference (staged)"
  (unset LLAMA_ARG_LOAD_MODE; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BL -p 0 -n 128 -r 3 2>/dev/null | grep -E "tg128" | sed 's/^/   /') ;;
dsTH)
  # per-thread streams that ran at ~5 GB/s now requested into L2 ahead of use: the MoE router rows at node entry (GGML_MOE_RPF) and
  # the mixer's recurrent-state rows during its conv step (GGML_MIXER_SPF); both default on. dsTG: A2 14.3 us (max 26.4) + 21.8 us
  # wait, delta rule 18 us (max 26.5) + 21.4 us wait. tg128 @ d256: both / router only / state only / neither, mirrored; then the
  # engines' phase tables with both on                                                                                     ~14 min
  echo "== tg128 @ d256 tok/s (mirrored)"
  for e in "GGML_MOE_RPF=1 GGML_MIXER_SPF=1" "GGML_MOE_RPF=1 GGML_MIXER_SPF=0" "GGML_MOE_RPF=0 GGML_MIXER_SPF=1" "GGML_MOE_RPF=0 GGML_MIXER_SPF=0" \
           "GGML_MOE_RPF=0 GGML_MIXER_SPF=0" "GGML_MOE_RPF=0 GGML_MIXER_SPF=1" "GGML_MOE_RPF=1 GGML_MIXER_SPF=0" "GGML_MOE_RPF=1 GGML_MIXER_SPF=1"; do
    printf "   %-34s" "$e"; env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"
  done
  echo "== engine phase tables (GGML_MOE_PROF=1, d256, 96 tokens)"
  GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 2>&1 | grep -E "^persistent|^  |^mixer half" | grep -vE "^  per call|calls over" | sed 's/^/   /' ;;
dsTG)
  # (1) mixer half: its in_proj tiles requested into L2 at node entry (they stream in during the latency-bound hc mix) and its ssm_out
  # tiles at the conv step (GGML_MIXER_PF, default 1): tg128 @ d256 mirrored on/off, then both engines' phase tables;
  # (2) Fugaku projection input: hardware counters per node in decode (GGML_PMU=1: cycles, instructions, backend / frontend stalls),
  # effective clock and the share of work cycles that scale with the core clock; (3) indexer.k_proj (bf16 K=2048 M=128, 42 us for
  # 0.5 MB): default vs GGML_SPLITK=0                                                                                        ~14 min
  echo "== tg128 @ d256 tok/s (mirrored)"
  for e in GGML_MIXER_PF=1 GGML_MIXER_PF=0 GGML_MIXER_PF=0 GGML_MIXER_PF=1; do
    printf "   %-24s" "$e"; env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 5 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"
  done
  echo "== engine phase tables (GGML_MOE_PROF=1, d256, 96 tokens)"
  GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 2>&1 | grep -E "^persistent|^  |^mixer half" | grep -vE "^  per call|calls over" | sed 's/^/   /'
  echo "== hardware counters, decode (GGML_PMU=1, graphs after the first 8)"
  pf=/tmp/dstg-pmu-$$.csv
  GGML_PMU=1 GGML_PMU_SKIP=8 GGML_PMU_FILE=$pf GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 64 -d 256 -r 1 2>&1 | grep -E "GGML_PMU" | sed 's/^/   /'
  [ -s $pf ] && python3 a64fx/tools/pmusum.py $pf | sed 's/^/   /'; rm -f $pf
  for e in "GGML_SPLITK=1" "GGML_SPLITK=0"; do echo "== indexer projections, $e"
    env $e GGML_OP_PROF_NAMES=1 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 2>&1 >/dev/null | \
      awk '/=== GGML_OP_PROF \(/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' | grep -E "per decode graph wall|indexer|attn_output" | cut -c1-150 | sed 's/^/   /'
  done ;;
dsTE)
  # dsTD: the shadow check (node beside the separate nodes, same inputs and states each call) agrees to 2-4e-7 on most calls, with
  # rare calls at 1e-4..1.8e-3 on random layers: an activation that lands on an int8 rounding boundary flips by one step when its
  # input differs by 1e-7 (summation order). Graph reuse plays no part. Is KLD 0.044 then the model's own sensitivity to such
  # rounding noise? Noise floor at -ub 1 against the same base (mixer off): equally valid runs that only change summation order
  # (GGML_SPLITK=0: decode matvecs without stream-K; 12 threads), next to the mixer half node                              ~10 min
  D=/tmp/dste-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 -ub 1 --chunks 3"
  LLAMA_MIXER_HALF=0 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld 2>&1 | grep -E "Final estimate" | sed 's/.*Final/== base (mixer half off, 48 threads): Final/'
  kl() { echo "-- $1"; shift; env "$@" --kl-divergence-base $D/base.kld --kl-divergence 2>&1 | grep -E "Mean +PPL\(Q\)/PPL|Mean +KLD|Same top p" | sed 's/  */ /g; s/^/     /'; }
  kl "mixer off, GGML_SPLITK=0" LLAMA_MIXER_HALF=0 GGML_SPLITK=0 timeout -s KILL 900 $PP
  kl "mixer off, 12 threads" LLAMA_MIXER_HALF=0 timeout -s KILL 900 ${PP/-t 48/-t 12}
  kl "mixer on" LLAMA_MIXER_HALF=1 timeout -s KILL 900 $PP
  rm -rf $D ;;
dsTF)
  # mixer half node, round 2 (dsTC in the model: conv+silu+l2 13.5 us (max 19) + 7.8 us wait, delta rule 19 us + 22.6 us wait,
  # norm+quant 15 us): conv + SiLU vectorized over 16 channels (SVE exp, state/weights deinterleaved by svld3/svld4) and split evenly
  # over threads; q/k L2 folded into the delta rule; two state rows per step; gated norm vectorized. (1) test-mixer + phase table;
  # (2) the model's phase table (GGML_MOE_PROF=1); (3) op-profiled decode budget; (4) tg128 @ d256 mirrored on/off        ~14 min
  echo "== test-mixer"; MIXER_BENCH=2000 GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $B/test-mixer 2>&1 | grep -vE "^  token" | sed 's/^/   /'
  echo "== engine phase tables in the model (GGML_MOE_PROF=1, d256, 96 tokens)"
  GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 2>&1 | grep -A11 "mixer half node" | sed 's/^/   /'
  out=/tmp/dstf-$$.txt
  GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 2>&1 >/dev/null | \
    awk '/=== GGML_OP_PROF \(/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' > $out
  echo "== per-token budget"; python3 a64fx/tools/opsum.py 830 < $out | head -n 9; grep -E "CUSTOM" $out | cut -c1-150 | sed 's/^/   /'; rm -f $out
  echo "== tg128 @ d256 tok/s (mirrored)"
  for e in LLAMA_MIXER_HALF=1 LLAMA_MIXER_HALF=0 LLAMA_MIXER_HALF=0 LLAMA_MIXER_HALF=1; do
    printf "   %-24s" "$e"; env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 5 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"
  done ;;
dsTD)
  # dsTC: the mixer half node took decode to 86.7-87.2 tok/s (75.8-76.2 off, graph p50 11.45 vs 13.11 ms) and matches the separate
  # nodes' ops in test-mixer (2.5e-7, also vs a graph of the model's own ops), but the model's KLD at -ub 1 was 0.044 (same top p
  # 94.4%), not ~0. (1) LLAMA_MIXER_HALF=2: the node runs on copies of the states beside the separate nodes, and a check node
  # compares the block outputs per layer and token: math/race in the node (large at some calls) vs state plumbing (all ~1e-7);
  # (2) KLD bisect at -ub 1: node on with graph reuse disabled, and node on at 12 threads                                    ~10 min
  D=/tmp/dstd-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  echo "== shadow check (LLAMA_MIXER_HALF=2, -ub 1, one chunk)"
  LLAMA_MIXER_HALF=2 timeout -s KILL 900 $B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 -ub 1 --chunks 1 2>&1 | \
    grep -E "mixer check|Final estimate" | head -80 | cut -c1-400 | sed 's/^/   /'
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 -ub 1 --chunks 3"
  LLAMA_MIXER_HALF=0 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld 2>&1 | grep -E "Final estimate" | sed 's/.*Final/== base (mixer half off): Final/'
  for e in "LLAMA_MIXER_HALF=1" "LLAMA_MIXER_HALF=1 LLAMA_GRAPH_REUSE_DISABLE=1" "LLAMA_MIXER_HALF=0 LLAMA_GRAPH_REUSE_DISABLE=1"; do
    echo "-- $e"; env $e timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence 2>&1 | \
      grep -E "Mean +KLD|Same top p" | sed 's/  */ /g; s/^/     /'
  done
  echo "-- LLAMA_MIXER_HALF=1, 12 threads"; timeout -s KILL 900 ${PP/-t 48/-t 12} --kl-divergence-base $D/base.kld --kl-divergence 2>&1 | grep -E "Mean +KLD|Same top p" | sed 's/  */ /g; s/^/     /'
  rm -rf $D ;;
dsTC)
  # token engine, stage 3b: the mixer half of each delta-net layer (30 of 40) as one node: hc mix -> in_proj + beta/alpha -> conv +
  # SiLU + q/k L2 (conv state updated in place) -> gated delta rule (state updated in place) -> gated norm -> ssm_out -> hc combine.
  # Was ~16 nodes per layer; now 4 global + 3 CMG syncs. (1) test-mixer: node vs reference (graph matmuls + scalar double) over 3
  # tokens at 1/12/48 threads, and its phase profile; (2) model KLD at -ub 1, mixer half on vs off (expect ~0); (3) op-profiled
  # decode at d256, on vs off, mirrored: per-token budget, graph wall percentiles, CUSTOM rows; (4) the mixer's phase table in the
  # model; (5) tg128 @ d256 mirrored                                                                                    ~25 min
  echo "== test-mixer"; MIXER_BENCH=2000 GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $B/test-mixer 2>&1 | grep -vE "^  token" | sed 's/^/   /'
  D=/tmp/dstc-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 -ub 1 --chunks 3"
  LLAMA_MIXER_HALF=0 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld 2>&1 | grep -E "Final estimate" | sed 's/.*Final/== base (mixer half off, -ub 1): Final/'
  echo "-- mixer half on"; LLAMA_MOE_ENGINE_DEBUG=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence 2>&1 | \
    grep -E "build_mixer_half|Mean +PPL\(Q\)/PPL|Mean +KLD|Same top p" | sed 's/  */ /g; s/^/     /'; rm -rf $D
  prof() { echo "== op-profiled decode: $1"; shift; out=/tmp/dstc-$$.txt
    env "$@" GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 2>&1 >/dev/null | \
      awk '/=== GGML_OP_PROF \(/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' > $out
    python3 a64fx/tools/opsum.py 830 < $out | head -n 4; grep -E "CUSTOM" $out | cut -c1-150 | sed 's/^/   /'; rm -f $out; }
  prof "mixer half on" LLAMA_MIXER_HALF=1; prof "mixer half off" LLAMA_MIXER_HALF=0; prof "mixer half off" LLAMA_MIXER_HALF=0; prof "mixer half on" LLAMA_MIXER_HALF=1
  echo "== engine phase tables in the model (GGML_MOE_PROF=1, d256, 96 tokens)"
  GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 2>&1 | grep -A11 "mixer half node" | sed 's/^/   /'
  echo "== tg128 @ d256 tok/s (mirrored)"
  for e in LLAMA_MIXER_HALF=1 LLAMA_MIXER_HALF=0 LLAMA_MIXER_HALF=0 LLAMA_MIXER_HALF=1; do
    printf "   %-24s" "$e"; env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 5 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"
  done ;;
dsTB)
  # new baseline with the stalls gone (pinned weights, dsTA: p50 13.24-13.32 ms, max <= 13.63 ms): full op table with weight names,
  # the per-token budget, and the model's delta-net / attention shapes, to size the mixer-half engine node                    ~6 min
  $B/bin/llama-completion -m $M -t 48 -n 1 -p hi -lm none 2>&1 | grep -E "print_info: (n_embd|n_layer|n_head|n_head_kv|n_embd_head|ssm_|n_expert|n_ff|hc|ple|n_ctx_train|causal|full_attn|rope)" | head -40 | sed 's/^/   /'
  out=/tmp/dstb-$$.txt
  GGML_OP_PROF_NAMES=1 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 2>&1 >/dev/null | \
    awk '/=== GGML_OP_PROF \(/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' > $out
  echo "== per-token budget"; python3 a64fx/tools/opsum.py 830 < $out
  echo "== op table (per 64 tokens)"; grep -vE "^SDOT|^$" $out | head -90 | cut -c1-150 | sed 's/^/   /'; rm -f $out ;;
dsTA)
  # dsSZ: the pin removed the stalls (3/3 pinned runs p90 = p50 + 0.2 ms; unpinned 2/3 stalled, p90 24-46 ms, 6-12 slow graphs with
  # swap-ins), but two pinned runs had p50 14.1 ms instead of 13.3: their load had swapped tiles out (pswpin ~2400-2900 at the final
  # mlock), and mlock brought them back on the main thread's node instead of their CMG's. Now each weight tile is mlocked as soon as it
  # is converted and NUMA-placed during the load; the final pass still locks the rest. Six decode runs alternating pin on/off  ~13 min
  sw() { awk '/^(pswpin|pswpout|pgmajfault) /{printf "%s %s\n", $1, $2}' /proc/vmstat; }
  for r in 1 2 3; do for m in 1 0; do out=/tmp/dsta-$$.txt; sw > /tmp/dsta-v0-$$
    LLAMA_PIN_WEIGHTS=$m GGML_OP_PROF_RU=1 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 > /dev/null 2> $out
    sw > /tmp/dsta-v1-$$
    echo "== run $r: LLAMA_PIN_WEIGHTS=$m   process counters: $(join /tmp/dsta-v0-$$ /tmp/dsta-v1-$$ | awk '{printf "%s +%d  ", $1, $3 - $2}')"
    grep -E "private anonymous memory:" $out | sed 's/^.*: private/   private/'
    awk '/=== GGML_OP_PROF \(/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' $out > $out.p
    python3 a64fx/tools/opsum.py 830 < $out.p | head -n 2
    grep -A48 "GGML_OP_PROF_RU" $out | grep -E "^  (fast|slow)" | cut -c1-200
    rm -f $out $out.p /tmp/dsta-v0-$$ /tmp/dsta-v1-$$
  done; done ;;dsSZ)
  # dsSY: the pin covered only 0.35 GiB (the weight tiles are in CPU_SDOT_Q4 buffers, not "host" buffers). Unpinned run 2 had 5 slow
  # graphs, each with swap-ins (pswpout +1325 pages over the run): the stalls are swap-ins from the swap partition. Now every private
  # anonymous mapping is mlocked after the load (weights, KV, compute buffers). Six decode runs alternating pin on/off  ~13 min
  sw() { awk '/^(pswpin|pswpout|pgmajfault) /{printf "%s %s\n", $1, $2}' /proc/vmstat; }
  for r in 1 2 3; do for m in 1 0; do out=/tmp/dssz-$$.txt; sw > /tmp/dssz-v0-$$
    LLAMA_PIN_WEIGHTS=$m GGML_OP_PROF_RU=1 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 > /dev/null 2> $out
    sw > /tmp/dssz-v1-$$
    echo "== run $r: LLAMA_PIN_WEIGHTS=$m   process counters: $(join /tmp/dssz-v0-$$ /tmp/dssz-v1-$$ | awk '{printf "%s +%d  ", $1, $3 - $2}')"
    grep -E "private anonymous memory:" $out | sed 's/^.*: private/   private/'
    awk '/=== GGML_OP_PROF \(/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' $out > $out.p
    python3 a64fx/tools/opsum.py 830 < $out.p | head -n 2
    grep -A48 "GGML_OP_PROF_RU" $out | grep -E "^  (fast|slow)" | cut -c1-200
    rm -f $out $out.p /tmp/dssz-v0-$$ /tmp/dssz-v1-$$
  done; done ;;
dsSY)
  # dsSX: no reclaim during decode (kswapd scan 0, memory pressure 0); the slow graphs (2-4 of 55, 25-52 ms) each have major faults,
  # one per thread on CMG-0 threads 2-10 together, in the routed-expert phases: cold expert pages pushed out during the load (node 0
  # is the fullest) and faulted back from disk on first use. Now the load faults every anonymous page of the model's buffers back in
  # and mlocks it (LLAMA_PIN_WEIGHTS, default 1); it prints how much was not resident. Swap config, mlock limit, swap-in per run.
  # Four op-profiled decode runs alternating pin on/off                                                                        ~9 min
  echo "== swap:"; cat /proc/swaps | sed 's/^/   /'; echo "== ulimit -l: $(ulimit -l)"
  sw() { awk '/^(pswpin|pswpout|pgmajfault) /{printf "%s %s\n", $1, $2}' /proc/vmstat; }
  for r in 1 2; do for m in 1 0; do out=/tmp/dssy-$$.txt; sw > /tmp/dssy-v0-$$
    LLAMA_PIN_WEIGHTS=$m GGML_OP_PROF_RU=1 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 > /dev/null 2> $out
    sw > /tmp/dssy-v1-$$
    echo "== run $r: LLAMA_PIN_WEIGHTS=$m   process counters: $(join /tmp/dssy-v0-$$ /tmp/dssy-v1-$$ | awk '{printf "%s +%d  ", $1, $3 - $2}')"
    grep -E "model host buffers:" $out | sed 's/^.*: model host/   model host/'
    awk '/=== GGML_OP_PROF \(/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' $out > $out.p
    python3 a64fx/tools/opsum.py 830 < $out.p | head -n 2
    grep -A48 "GGML_OP_PROF_RU" $out | grep -E "^  " | head -8 | cut -c1-200
    rm -f $out $out.p /tmp/dssy-v0-$$ /tmp/dssy-v1-$$
  done; done ;;
dsSX)
  # dsSW: dropping the files' cache after the load changed nothing (stalls with it on and off: 3 of 6 runs, p90 30-84 ms), and the
  # counters span the whole process, load included. Now measured per decode graph (GGML_OP_PROF_RU=1): each thread's involuntary
  # context switches (preempted) and major/minor faults, and per graph the kswapd scanning, memory-pressure stall time and the CPU
  # ticks / last CPU of kswapd0-3. Tells "kswapd runs on a compute core" from "a thread faults on a reclaimed page" from neither.
  # Per-node free memory before and after. Four op-profiled decode runs                                                   ~9 min
  nodefree() { for f in /sys/devices/system/node/node*/meminfo; do awk '/MemFree|FilePages/{printf "%s %s=%.1fG ", $1, $3, $4/1048576}' $f; echo; done | sed 's/^/     /'; }
  for r in 1 2 3 4; do out=/tmp/dssx-$$.txt
    echo "== run $r, free before:"; nodefree
    GGML_OP_PROF_RU=1 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 > /dev/null 2> $out
    grep -E "dropped the model files" $out | sed 's/^.*: dropped/   dropped/'
    awk '/=== GGML_OP_PROF \(/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' $out > $out.p
    python3 a64fx/tools/opsum.py 830 < $out.p | head -n 2
    grep -A48 "GGML_OP_PROF_RU" $out | grep -E "^=== GGML_OP_PROF_RU|^  " | cut -c1-260
    echo "   free after:"; nodefree; rm -f $out $out.p
  done ;;
dsSW)
  # stalls = kswapd (dsSV: all three stalled runs had the most kswapd scanning, 139-187 K pages vs 85-91 K in the clean ones; a
  # CMG-0 thread slow in B/C each time). The model load reads ~30 GB through the page cache on a 32 GB node, and kswapd keeps
  # reclaiming into decode. Now: after the load the model files' clean pages are dropped and the load waits (up to 5 s) until
  # kswapd stops scanning (LLAMA_DROP_FILE_CACHE, default 1). Six op-profiled decode runs alternating on/off: the load's own
  # report, kernel counters around the run, token distribution                                                          ~13 min
  vm() { awk '/^(pgscan_kswapd|pgsteal_kswapd|pgscan_direct|pgmajfault) /{printf "%s %s\n", $1, $2}' /proc/vmstat; }
  for r in 1 2 3; do for m in 1 0; do out=/tmp/dssw-$$.txt; vm > /tmp/dssw-v0-$$
    LLAMA_DROP_FILE_CACHE=$m GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 > /dev/null 2> $out
    vm > /tmp/dssw-v1-$$
    echo "== run $r: LLAMA_DROP_FILE_CACHE=$m   counters: $(join /tmp/dssw-v0-$$ /tmp/dssw-v1-$$ | awk '$3 != $2 {printf "%s +%d  ", $1, $3 - $2}')"
    grep -E "dropped the model files" $out | sed 's/^.*: dropped/   dropped/'
    awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' $out | python3 a64fx/tools/opsum.py 830 | head -n 2
    rm -f $out /tmp/dssw-v0-$$ /tmp/dssw-v1-$$
  done; done ;;
dsSV)
  # (1) router rows (A2 ~11 us, unchanged by prefetching the row): x, which they dot against, was just written by all 48 threads,
  # so its lines sit modified in other CMGs' caches. Now each CMG copies x into a CMG-local buffer during its x quantization
  # (GGML_MOE_XF_CMG, default 1). (2) stalls: the row read-ahead is not it (dsSU: a stalled run with it off). Pattern so far:
  # a CMG-0 thread slow in phases B/C, random per run. Suspect kswapd (node 0's runs on CMG 0's cores) reclaiming the page cache
  # that each run's model load fills. Per run: kswapd counters and per-node free memory before it; runs 5-6 first drop this
  # job's own cached files (posix_fadvise DONTNEED on the model and staged copies). Six op-profiled decode runs        ~14 min
  vm() { awk '/^(pgscan_kswapd|pgsteal_kswapd|pageoutrun|kswapd_low_wmark_hit_quickly|kswapd_high_wmark_hit_quickly|pgscan_direct|compact_stall) /{printf "%s %s\n", $1, $2}' /proc/vmstat; }
  nodefree() { for f in /sys/devices/system/node/node*/meminfo; do awk '/MemFree:|FilePages:/{printf " n%s.%s%dM", $2, $3, $4/1024}' $f; done; }
  evict() { python3 -c "
import os, sys
for p in sys.argv[1:]:
    for root, _, files in (os.walk(p) if os.path.isdir(p) else [(os.path.dirname(p), [], [os.path.basename(p)])]):
        for f in files:
            try:
                fd = os.open(os.path.join(root, f), os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
            except OSError: pass" "$M" "$SD"; }
  for r in 1 2 3 4 5 6; do
    case $r in 1|3) x=1;; 2|4) x=0;; *) x=1;; esac
    [ $r -ge 5 ] && evict
    out=/tmp/dssv-$$.txt; vm > /tmp/dssv-v0-$$; fr="$(nodefree)"
    GGML_MOE_XF_CMG=$x GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 > /dev/null 2> $out
    vm > /tmp/dssv-v1-$$
    echo "== run $r: GGML_MOE_XF_CMG=$x$([ $r -ge 5 ] && echo ', page cache of model + staged files dropped first')"
    echo "   free before:$fr"; echo "   kernel counters changed: $(join /tmp/dssv-v0-$$ /tmp/dssv-v1-$$ | awk '$3 != $2 {printf "%s +%d  ", $1, $3 - $2}')"
    awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' $out | python3 a64fx/tools/opsum.py 830 | head -n 2
    awk '/persistent per-phase/{f=1} f' $out | grep -E "A[12]?: |B: wait|C: down|sum of" | sed 's/^/   /'; rm -f $out /tmp/dssv-v0-$$ /tmp/dssv-v1-$$
  done ;;
dsSU)
  # (1) stalls: dsST had them on fx02 too (3 of 4 runs; slow threads 5/10 in group 0, in the FFN half's B/C phases), so not fx01.
  # Suspect: the decode PLE row read-ahead worker (GGML_ROWS_PREFETCH_DECODE, default on), an unpinned 49th thread doing direct I/O
  # every token next to 48 pinned spinning threads (the same co-scheduling that cost 10 ms slices before the OpenMP team).
  # (2) router rows: dot_f32 now prefetches the row 2 KB ahead (phase A2 was ~4 GB/s per thread, the logit burst changed nothing).
  # Six op-profiled decode runs alternating read-ahead on/off: token distribution, GET_ROWS (PLE) cost, phase table   ~13 min
  for r in 1 2 3; do for m in 1 0; do out=/tmp/dssu-$$.txt
    GGML_ROWS_PREFETCH_DECODE=$m GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 > /dev/null 2> $out
    echo "== run $r, GGML_ROWS_PREFETCH_DECODE=$m"
    awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' $out > $out.p
    python3 a64fx/tools/opsum.py 830 < $out.p | head -n 2; grep -E "GET_ROWS\[q4_g64" $out.p | cut -c1-150 | sed 's/^/   /'
    awk '/persistent per-phase/{f=1} f' $out | grep -E "A[12]?: |B: wait|C: down|sum of" | sed 's/^/   /'; rm -f $out $out.p
  done; done ;;
dsST)
  # phase A of the FFN half (dsSS: prefetching its data under the hc mix moved it only 13.4 -> 11.8 us, wait unchanged ~19 us, so
  # it is not read latency). Now timed in two parts (A1 shared gate/up pairs, A2 router rows) and the router's logits stored per
  # thread in one burst after its rows (GGML_MOE_LOGIT_LOCAL, default 1): 8 threads' logits share each 256 B line, and a store
  # per row moved that line between CMGs per row. Prefetch now off by default. Four op-profiled decode runs, logit burst
  # on/off/off/on. Submit with fx01 excluded: its threads 7/9 stalled in dsSQ and dsSS (6 clean runs on fx03 in dsSR)  ~9 min
  for m in 1 0 0 1; do out=/tmp/dsst-$$.txt
    GGML_MOE_LOGIT_LOCAL=$m GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 > /dev/null 2> $out
    echo "== GGML_MOE_LOGIT_LOCAL=$m"
    awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' $out | python3 a64fx/tools/opsum.py 830 | head -n 4
    awk '/persistent per-phase/{f=1} f' $out | grep -E "phase |A[12]?: |routing|B: |C: |sum of" | sed 's/^/   /'; rm -f $out; done ;;
dsSS)
  # FFN half phase A in the model (dsSR: router + shared gate/up 13.4-14.3 us mean, slowest thread 19-23 us, then 18-20 us of
  # wait; 3 + 3 us in test-ffnhalf where the one router stays hot in L2). Now each thread prefetches its phase-A rows and tiles to
  # L2 at the node's start, under the hc mix (GGML_MOE_APF, default 1). Four op-profiled decode runs, prefetch on/off/off/on:
  # per-token budget, token distribution, engine phase table (calls include the first-use router placement: per-call tail
  # is from those 40 calls)                                                                                             ~9 min
  for m in 1 0 0 1; do out=/tmp/dsss-$$.txt
    GGML_MOE_APF=$m GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 > /dev/null 2> $out
    echo "== GGML_MOE_APF=$m"
    awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' $out | python3 a64fx/tools/opsum.py 830 | head -n 4
    awk '/persistent per-phase/{f=1} f' $out | grep -E "phase |A: |routing|B: |C: |sum of" | sed 's/^/   /'; rm -f $out; done ;;
dsSR)
  # stalled tokens are back with MPOL_LOCAL on (dsSQ: per run at random, p90 30-47 ms, max 72-118 ms; p50 13.4 ms always), and the
  # time lands inside the FFN half node (CUSTOM pp 128-182 us/call vs 53). Not configuration: the same setting is clean in one run
  # and stalled in the next. Six identical op-profiled decode runs, each with: kernel counters around it (NUMA hinting faults /
  # migrations, major faults, direct reclaim and compaction stalls, THP), the per-token wall distribution, and the engine's own
  # phase table for the run (GGML_MOE_PROF=1: which phase and which thread stall, and the per-call tail)                ~12 min
  vm() { awk '/^(numa_hint_faults|numa_pages_migrated|pgmajfault|allocstall_normal|allocstall_movable|compact_stall|pgscan_direct|thp_fault_alloc|thp_collapse_alloc|pgmigrate_success) /{printf "%s %s\n", $1, $2}' /proc/vmstat; }
  for r in 1 2 3 4 5 6; do out=/tmp/dssr-$$.txt; vm > /tmp/dssr-v0-$$
    GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 > /dev/null 2> $out
    vm > /tmp/dssr-v1-$$
    echo "== run $r   counters changed: $(join /tmp/dssr-v0-$$ /tmp/dssr-v1-$$ | awk '$3 != $2 {printf "%s +%d  ", $1, $3 - $2}')"
    awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' $out | python3 a64fx/tools/opsum.py 830 | head -n 2
    awk '/persistent per-phase/{f=1} f' $out | sed 's/^/   /'
    rm -f $out /tmp/dssr-v0-$$ /tmp/dssr-v1-$$; done ;;
dsSQ)
  # prefetch distances in the model, now that runs are stall-free (dsSP: MPOL_LOCAL on, zero NUMA hinting faults, max token 13.7 ms
  # vs 18-26 ms off). Defaults now: MoE engine 16, hc mix 16 (was 8), one-token stream-K matvecs 32. Op-profiled decode at d256,
  # two runs each: defaults / hc mix 8 / stream-K 16; per-token budget and the engine + matmul rows                     ~11 min
  for r in 1 2; do for c in def hc8 sk16; do out=/tmp/dssq-$$.txt
    case $c in def) e="GGML_HC_PFD=16";; hc8) e="GGML_HC_PFD=8";; sk16) e="GGML_SDOT_SKPFD=16";; esac
    GGML_OP_PROF_NAMES=1 env $e GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 2>&1 >/dev/null | \
      awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' > $out
    echo "== run $r: $e"; python3 a64fx/tools/opsum.py 830 < $out | head -n 2
    grep -E "CUSTOM|attn_qkv_gate|ssm_out|output.weight" $out | cut -c1-150 | sed 's/^/   /'; rm -f $out
  done; done ;;
dsSP)
  # decode stalls (dsSO: tokens p50 13.1 ms but p90 48.9 ms, max 72.7 ms in one run; max 22.1 ms in the other). Suspect: automatic
  # NUMA balancing (numa_balancing=1): its hinting faults stall one thread while 47 spin at the next sync. Fix: the process gets an
  # explicit MPOL_LOCAL memory policy before its threads exist (GGML_MPOL_LOCAL, default 1), which NUMA balancing skips. Six
  # op-profiled decode runs at d256, alternating on/off, each with the node's numa_hint_faults / numa_pages_migrated deltas and
  # the per-token wall distribution. Engine prefetch distance now 16 (dsSO: FFN half p50 39.4 vs 50.3 us at 8)          ~12 min
  vm() { awk '/^numa_hint_faults |^numa_pages_migrated /{printf "%s=%s ", $1, $2}' /proc/vmstat; }
  for r in 1 2 3; do for m in 1 0; do out=/tmp/dssp-$$.txt; v0=$(vm)
    GGML_MPOL_LOCAL=$m GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 2>&1 >/dev/null | \
      awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' > $out
    echo "== run $r, GGML_MPOL_LOCAL=$m   vmstat before: $v0  after: $(vm)"; python3 a64fx/tools/opsum.py 830 < $out | head -n 4; rm -f $out
  done; done ;;
dsSO)
  # (1) dense decode matvecs in isolation, weights cold (bench-mm): in_proj, out_proj, indexer bf16 (k_proj M=128 at 42 us / 12 GB/s
  # in the model), lm_head; vs bench-numa floors (14 MB 20 us, 4 MB 8.8 us, 1 MB 4.9 us). (2) FFN half phases with the engine's
  # prefetch distance 8 / 16 / 32 (GGML_MOE_PFD; B gate/up at 15-18 us vs ~11 us of reads). (3) two op-profiled decode runs with
  # the per-graph wall distribution (dsSN took 16.2 ms/token vs 13.4 in dsSM on the same node and build path)         ~14 min
  echo "== bench-mm"; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $B/bench-mm 48 400 2>&1 | sed 's/^/   /'
  for p in 8 16 32; do echo "== FFN half phases, new input every call, GGML_MOE_PFD=$p"
    GGML_MOE_PFD=$p FFNHALF_ROTATE=1 FFNHALF_BENCH=2000 GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $B/test-ffnhalf 2>&1 | \
      grep -E "FFNHALF_BENCH|B: |C: down|sum of means|per call" | sed 's/^/   /'; done
  for r in 1 2; do echo "== op-profiled decode at d256, run $r"; out=/tmp/dsso-$$.txt
    GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 2>&1 >/dev/null | \
      awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' > $out
    python3 a64fx/tools/opsum.py 830 < $out | head -n 3; grep -E "graph wall:" $out | sed 's/^/   /'; rm -f $out; done ;;
dsSN)
  # which weights the slow dense matmuls are (dsSH: bf16 K=2048 M=128 at 41 us for 0.5 MB; in_proj K=2048 M=12288 at 40 us and
  # out_proj K=4096 M=2048 at 22 us vs 20 / 9 us for the same bytes in bench-numa; FA decode 42 us at Nkv=512). Op-profiled decode
  # at d256 with GGML_OP_PROF_NAMES=1 (weight name, buffer type, src1 contiguity) and the per-token budget (dynamic phase B now off)  ~5 min
  out=/tmp/dssn-$$.txt
  GGML_OP_PROF_NAMES=1 GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 2>&1 >/dev/null | \
    awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' > $out
  echo "== per-token budget"; python3 a64fx/tools/opsum.py 830 < $out
  echo "== matmuls and attention (per 64 tokens)"; grep -E "===|op\[|MUL_MAT|FLASH|INDEXER|TOP_K" $out | cut -c1-170 | sed 's/^/   /'; rm -f $out ;;
dsSM)
  # FFN half node, round 2 (dsSL phases, weights from HBM: 73 us of phases). (a) hc reduce reads ~3 contributors per tile, not a scan
  # from thread 0 (was 8.2 us), partial slots one line per thread; (b) x quantized once per CMG (was every thread, 3-4 us);
  # (c) phase B items handed out per CMG (static split: 10.9-24.7 us per thread, 9.7 us mean wait); (d) router rows moved to the
  # HBM of the CMG reading them on first use (host F32, first-touched by the loader: 2 MB/layer read mostly remotely).
  # (1) phase profiles, new input every call: all on / BDYN=0 / XQ_CMG=0; (2) model KLD at -ub 1, FFN half on vs off (expect 0);
  # (3) op-profiled decode at d256, all on vs (b,c,d) off, mirrored: wall per token                                   ~20 min
  for e in "GGML_MOE_BDYN=1" "GGML_MOE_BDYN=0" "GGML_MOE_XQ_CMG=0"; do echo "== phases, new input every call: $e"
    env $e FFNHALF_ROTATE=1 FFNHALF_BENCH=2000 GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $B/test-ffnhalf 2>&1 | \
      grep -vE "nth=1:|nth=12:|merged|ALL OK|calls over" | sed 's/^/   /'; done
  D=/tmp/dssm-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 -ub 1 --chunks 3"
  LLAMA_FFN_HALF=0 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld 2>&1 | grep -E "Final estimate" | sed 's/.*Final/== base (FFN half off, -ub 1): Final/'
  echo "-- FFN half on"; timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence 2>&1 | \
    grep -E "Mean +PPL\(Q\)/PPL|Mean +KLD|Same top p" | sed 's/  */ /g; s/^/     /'; rm -rf $D
  OLD="GGML_MOE_BDYN=0 GGML_MOE_XQ_CMG=0 GGML_MOE_ROUTER_PLACE=0"
  for c in new old old new; do
    if [ $c = new ]; then e="LLAMA_FFN_HALF=1"; else e="$OLD"; fi
    echo "== op-profiled decode at d256: $c ($e)"; out=/tmp/dssm-$$.txt
    env $e GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 2>&1 >/dev/null | \
      awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' > $out
    python3 a64fx/tools/opsum.py 830 < $out | head -n 3; grep -E "CUSTOM" $out | cut -c1-150 | sed 's/^/   /'; rm -f $out
  done ;;
dsSL)
  # where the FFN half node's 97 us go (dsSK: 3.9 ms/token over 40 layers, about 17 MB of weights per call, i.e. ~180 GB/s; a
  # 14 MB read costs 20 us in bench-numa). Phase profile (GGML_MOE_PROF=1) of the node at the model's shapes, 48 threads:
  # hc mix rms / down matmul / wait / reduce / up, then the MoE phases. Same input every call (weights hot in L2) and a new
  # input every call (weights from HBM, as in the model)                                                                 ~6 min
  for r in 0 1; do echo "== FFNHALF_ROTATE=$r"
    FFNHALF_ROTATE=$r FFNHALF_BENCH=2000 GGML_MOE_PROF=1 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $B/test-ffnhalf 2>&1 | \
      grep -vE "nth=1:|nth=12:|merged" | sed 's/^/   /'; done ;;
dsSK)
  # dsSJ contradiction: tg128 with the FFN half node on ran at 68-70 tok/s (14.3 ms/token), but the op-profiled run of the same build
  # took 25.0 ms/token with the node at ~300 us/call (98 us in test-ffnhalf). Is it the profiler with this node, or slow runs?
  # (1) tg128 @ d256, 5 reps each, mean and stddev, mirrored on/off; (2) op-profiled runs with the node on and off, budget lines only;
  # (3) the node under the profiler with GGML_HBAR_YIELD=0 (no sched_yield in the engine's spins)                         ~12 min
  tgs() { printf "   %-28s" "$1"; shift; env "$@" GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 5 -o jsonl 2>/dev/null | \
    python3 -c "import sys,json; [print('%.2f +/- %.2f tok/s' % (d['avg_ts'], d['stddev_ts'])) for d in (json.loads(l) for l in sys.stdin if l.startswith('{'))]"; }
  echo "== tg128 @ d256"
  tgs "FFN half on" LLAMA_FFN_HALF=1; tgs "FFN half off" LLAMA_FFN_HALF=0; tgs "FFN half off" LLAMA_FFN_HALF=0; tgs "FFN half on" LLAMA_FFN_HALF=1
  prof() { echo "== op-profiled: $1"; shift; out=/tmp/dssk-$$.txt
    env "$@" GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 2>&1 >/dev/null | \
      awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' > $out
    python3 a64fx/tools/opsum.py 830 < $out | head -n 4; grep -E "CUSTOM" $out | cut -c1-150 | sed 's/^/   /'; rm -f $out; }
  prof "FFN half on" LLAMA_FFN_HALF=1; prof "FFN half off" LLAMA_FFN_HALF=0; prof "FFN half on, GGML_HBAR_YIELD=0" LLAMA_FFN_HALF=1 GGML_HBAR_YIELD=0 ;;
dsSJ)
  # rerun of dsSI after the fix: the FFN half node now takes separate expert gate/up (the model's layout; dsSI never built the node:
  # no debug line, CUSTOM calls unchanged) and the test builds its weights once (dsSI: killed at 600 s with its output buffered).
  # token engine, stage 3a: the FFN half of every layer as one node (hc mix -> MoE + gated shared expert -> hc combine; was three
  # nodes and their barriers) and the hc up weights placed in the HBM of the CMG that reads them (was 3/4 remote).
  # (1) test-ffnhalf: correctness at 1/12/48 threads, one node vs three nodes per call; (2) model KLD at -ub 1, FFN half on vs off;
  # (3) tg128 at depth 256 mirrored: new / FFN half off / placement off; (4) the decode budget per token (new)            ~22 min
  echo "== test-ffnhalf"; FFNHALF_BENCH=2000 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $B/test-ffnhalf 2>&1 | sed 's/^/   /'
  D=/tmp/dssj-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 -ub 1 --chunks 3"
  LLAMA_FFN_HALF=0 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld 2>&1 | grep -E "Final estimate" | sed 's/.*Final/== base (FFN half off, -ub 1): Final/'
  echo "-- FFN half on"; LLAMA_MOE_ENGINE_DEBUG=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence 2>&1 | \
    grep -E "build_ffn_half|Mean +PPL\(Q\)/PPL|Mean +KLD|Same top p" | sed 's/  */ /g; s/^/     /'; rm -rf $D
  echo "== tg128 @ d256 tok/s (mirrored)"
  for c in new ffnoff placeoff placeoff ffnoff new; do
    case $c in new) e="LLAMA_FFN_HALF=1";; ffnoff) e="LLAMA_FFN_HALF=0";; placeoff) e="GGML_SDOT_HCUP_PLACE=0";; esac
    printf "   %-24s" "$e"; env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 5 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"
  done
  out=/tmp/dssj-$$.txt
  GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 2>&1 >/dev/null | \
    awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' > $out
  echo "== per-token budget (new)"; python3 a64fx/tools/opsum.py 830 < $out
  echo "== op table, top rows (per 64 tokens)"; head -n 16 $out | cut -c1-150 | sed 's/^/   /'; rm -f $out ;;
dsSI)
  # token engine, stage 3a: the FFN half of every layer as one node (hc mix -> MoE + gated shared expert -> hc combine; was three
  # nodes and their barriers) and the hc up weights placed in the HBM of the CMG that reads them (was 3/4 remote).
  # (1) test-ffnhalf: correctness at 1/12/48 threads, one node vs three nodes per call; (2) model KLD at -ub 1, FFN half on vs off;
  # (3) tg128 at depth 256 mirrored: new / FFN half off / placement off; (4) the decode budget per token (new)            ~22 min
  echo "== test-ffnhalf"; FFNHALF_BENCH=2000 GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $B/test-ffnhalf 2>&1 | sed 's/^/   /'
  D=/tmp/dssi-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  PP="$B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 -b 512 -ub 1 --chunks 3"
  LLAMA_FFN_HALF=0 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld 2>&1 | grep -E "Final estimate" | sed 's/.*Final/== base (FFN half off, -ub 1): Final/'
  echo "-- FFN half on"; LLAMA_MOE_ENGINE_DEBUG=1 timeout -s KILL 900 $PP --kl-divergence-base $D/base.kld --kl-divergence 2>&1 | \
    grep -E "build_ffn_half|Mean +PPL\(Q\)/PPL|Mean +KLD|Same top p" | sed 's/  */ /g; s/^/     /'; rm -rf $D
  echo "== tg128 @ d256 tok/s (mirrored)"
  for c in new ffnoff placeoff placeoff ffnoff new; do
    case $c in new) e="LLAMA_FFN_HALF=1";; ffnoff) e="LLAMA_FFN_HALF=0";; placeoff) e="GGML_SDOT_HCUP_PLACE=0";; esac
    printf "   %-24s" "$e"; env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.2f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"
  done
  out=/tmp/dssi-$$.txt
  GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 2>&1 >/dev/null | \
    awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' > $out
  echo "== per-token budget (new)"; python3 a64fx/tools/opsum.py 830 < $out
  echo "== op table, top rows (per 64 tokens)"; head -n 16 $out | cut -c1-150 | sed 's/^/   /'; rm -f $out ;;
dsSH)
  # decode budget for the token engine (stage 3): where one decode token goes now, by category, against the bytes it reads.
  # (1) tg op profile at depth 256 summarized per token (compute / barrier wait / residual outside any op, bytes vs bandwidth),
  # (2) the full op table, (3) per-call bandwidth of 1..64 MB reads on 48 threads (bench-numa), (4) page size / THP     ~10 min
  echo "== system: page size $(getconf PAGESIZE) B, THP $(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null), hugepages $(grep -E 'HugePages_Total|Hugepagesize' /proc/meminfo | tr -s ' ' | tr '\n' ' ')"
  echo "== tg128 at depth 256, no profiler"
  GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 0 -n 128 -d 256 -r 3 2>/dev/null | grep -E "tg128" | sed 's/^/   /'
  out=/tmp/dssh-$$.txt
  GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 600 $BENCH -p 0 -n 96 -d 256 -r 1 2>&1 >/dev/null | \
    awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' > $out
  echo "== per-token budget"; python3 a64fx/tools/opsum.py 830 < $out
  echo "== op table (per 64 tokens)"; head -n 70 $out | cut -c1-150 | sed 's/^/   /'; rm -f $out
  echo "== per-call bandwidth (bench-numa: 48 threads, CMG g reads quarter g, barrier per call)"; timeout -s KILL 600 $B/bench-numa 2>&1 | sed 's/^/   /' ;;
dsSG)
  # MTP verify pass (dsSF: llama-bench 3-token pass 33.8 ms + 5.4 ms host vs 14 ms for one token). Fixes: (a) DCONV with fewer
  # tokens than threads splits channels (was 3 of 48 threads: 152 us per call, 4.5 ms per pass); (b) dense matmuls of 2..4 tokens
  # by stream-K (each thread quantizes its own block range, reads its weight segment once for all tokens; was 42-292 GB/s).
  # (1) correctness, (2) k-token pass ms at depth 256, new (default) vs GGML_SDOT_SKT=1 (old matmul path) mirrored,
  # (3) op profile of the 3-token pass, (4) MTP d2 / d3 end to end on the staged model                               ~18 min
  echo "== test-sdot SKT mode"; SDOT_TEST_SKT=1 GGML_SDOT_Q4=1 timeout -s KILL 300 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK" | sed 's/^/   /'
  echo "== test-dconv"; timeout -s KILL 300 $B/test-dconv 2>&1 | grep -E "FAIL|ALL OK" | sed 's/^/   /'
  [ -n "$SD" ] || { echo "no node-local stage dir"; exit 0; }
  mkdir -p "$SD/full"; echo "== staging"; ML=$(stage_full "$M"); MTL=$(stage_full "$MT"); [ -n "$ML" ] || { echo "target missing"; exit 0; }
  BL="${BENCH0/-m $M/-m $ML}"
  kpass() {   # label env...: ms per k-token pass at depth 256 for k = 1..4
    printf "   %-22s" "$1"; shift
    (unset LLAMA_ARG_LOAD_MODE; env "$@" GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BL -p 1,2,3,4 -n 0 -d 256 -r 10 -o jsonl 2>/dev/null) | python3 -c "
import sys, json
r = [json.loads(l) for l in sys.stdin if l.startswith('{')]
print('  '.join('k=%d %.2f ms' % (d['n_prompt'], 1000.0 * d['n_prompt'] / d['avg_ts']) for d in r))"; }
  echo "== k-token pass at depth 256, ms (mirrored)"
  kpass "new" GGML_SDOT_SKT=4; kpass "old matmul (SKT=1)" GGML_SDOT_SKT=1; kpass "old matmul (SKT=1)" GGML_SDOT_SKT=1; kpass "new" GGML_SDOT_SKT=4
  echo "== 3-token pass op profile (new)"
  (unset LLAMA_ARG_LOAD_MODE; GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=20 GGML_OP_PROF_SKIP=10 timeout -s KILL 600 $BL -p 3 -n 0 -d 256 -r 30 2>&1 | \
    awk '/=== GGML_OP_PROF/{f=1} f' | head -n 24 | cut -c1-150 | sed 's/^/   /')
  for d in 2 3; do for pr in CODE PROSE; do out=/tmp/dssg-$$.txt
    (unset LLAMA_ARG_LOAD_MODE; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $S -m $ML $PIN -p "$(printf "${!pr}")" -n 128 --temp 0 --top-k 1 -c 2048 -md $MTL --spec-type draft-mtp --spec-draft-n-max $d > $out 2>&1)
    echo "-- MTP d$d $pr exit=$? $(grep -E 'decoded' $out | sed 's/.*decoded/decoded/') | $(grep -E 'accept  ' $out | sed 's/.*accept/accept/')"; rm -f $out; done; done
  echo "== plain decode reference (staged)"
  (unset LLAMA_ARG_LOAD_MODE; GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 900 $BL -p 0 -n 128 -r 3 2>/dev/null | grep -E "tg128" | sed 's/^/   /') ;;
dsPH)
  # prefill track: kern_12 with K chunks. dsPG: unchunked kern_12 lost (pp512 579 vs 610 tok/s): at K=2048 one 12-token pass
  # streams 48 KB of records past the 18 KB weight tile, which then falls out of the 64 KB L1. Chunks of KC 32-blocks keep
  # tile chunk + records in L1. (1) correctness, (2) pp512 mirrored over K12 off / KC 32 / KC 16 / whole K, (3) op profiles
  # K12 off vs KC 32 (dense matmul TOPS)                                                                              ~20 min
  echo "== test-sdot K12 mode"; SDOT_TEST_K12=1 GGML_SDOT_Q4=1 timeout -s KILL 300 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK" | sed 's/^/   /'
  echo "== pp512 tok/s (mirrored order)"
  for c in off 32 16 0 0 16 32 off; do
    if [ $c = off ]; then e="GGML_SDOT_K12=0"; else e="GGML_SDOT_K12=1 GGML_SDOT_K12_KC=$c"; fi
    printf "   %-32s " "$e"; env $e GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 512 -n 0 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.1f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"
  done
  for e in GGML_SDOT_K12=0 "GGML_SDOT_K12=1 GGML_SDOT_K12_KC=32"; do
    echo "== pp512 op profile, $e (graphs 2-3, matmuls)"
    env $e GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=3 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 512 -n 0 -r 2 2>&1 | awk '/=== GGML_OP_PROF/{f=1} f' | grep -E "===|op\[|MUL_MAT" | head -n 16 | cut -c1-150 | sed 's/^/   /'
  done ;;
dsSF)
  # MTP step breakdown (dsSD, whole GGUF staged: plain decode 72.1 tok/s, MTP d2 51-52 tok/s at 76% acceptance). Where one step
  # goes: verify pass (3 tokens) vs draft head vs host. (1) MTP d2 on code with the op profiler (per op shape, token count in
  # the label separates verify / draft graphs), plan / graph counts and decode host profile; (2) the same op profile for a
  # plain 3-token pass in llama-bench (-p 3 -d 256), the verify floor                                                ~10 min
  [ -n "$SD" ] || { echo "no node-local stage dir"; exit 0; }
  mkdir -p "$SD/full"; echo "== staging"; ML=$(stage_full "$M"); MTL=$(stage_full "$MT"); [ -n "$ML" ] || { echo "target missing"; exit 0; }
  out=/tmp/dssf-$$.txt
  (unset LLAMA_ARG_LOAD_MODE; GGML_SDOT_NUMA_MOVE=1 GGML_CPU_PLAN_PROF=1 LLAMA_DECODE_PROF=1 GGML_OP_PROF=400 GGML_OP_PROF_SKIP=10 timeout -s KILL 600 \
    $S -m $ML $PIN -p "$(printf "$CODE")" -n 128 --temp 0 --top-k 1 -c 2048 -md $MTL --spec-type draft-mtp --spec-draft-n-max 2 > $out 2>&1)
  echo "-- MTP d2 code exit=$?"
  grep -E "decoded|n_drafted|n_accept|sampling time|GGML_CPU_PLAN_PROF|LLAMA_DECODE_PROF|graphs (built|reused)" $out | cut -c1-200 | head -n 20 | sed 's/^/   /'
  awk '/=== GGML_OP_PROF/{f=1} f' $out | head -n 40 | cut -c1-150 | sed 's/^/   /'; rm -f $out
  echo "== llama-bench 3-token pass at depth 256, op profile"
  (unset LLAMA_ARG_LOAD_MODE; GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=20 GGML_OP_PROF_SKIP=10 timeout -s KILL 600 ${BENCH0/-m $M/-m $ML} -p 3 -n 0 -d 256 -r 30 2>&1 | \
    awk '/=== GGML_OP_PROF/{f=1} f || /pp3/' | head -n 30 | cut -c1-150 | sed 's/^/   /') ;;
dsPG)
  # prefill track: the 12-token kernel (kern_12: 24 SDOT chains, float results in L1; dsPF 57% vs 43% of peak for kern_g<8>) in
  # production for the 8-token-group passes. (1) correctness on real SVE-512, (2) pp512 mirrored A/B GGML_SDOT_K12=1/0, (3) pp512
  # op profile with it on                                                                                             ~12 min
  echo "== test-sdot K12 mode (q4_0 + q4_g64, dense / ragged / MoE)"; SDOT_TEST_K12=1 GGML_SDOT_Q4=1 timeout -s KILL 300 $B/test-sdot 2>&1 | tail -3 | sed 's/^/   /'
  echo "== pp512 A/B (mirrored: on off off on), tok/s"
  for k in 1 0 0 1; do
    printf "   K12=%s " $k; GGML_SDOT_K12=$k GGML_SDOT_NUMA_MOVE=1 timeout -s KILL 600 $BENCH -p 512 -n 0 -r 3 -o jsonl 2>/dev/null | python3 -c "import sys,json; [print('%.1f' % json.loads(l)['avg_ts']) for l in sys.stdin if l.startswith('{')]"
  done
  echo "== pp512 op profile, K12 on (graphs 2-3)"
  GGML_SDOT_NUMA_MOVE=1 GGML_OP_PROF=3 GGML_OP_PROF_SKIP=1 timeout -s KILL 900 $BENCH -p 512 -n 0 -r 2 2>&1 | awk '/=== GGML_OP_PROF/{f=1} f' | head -n 30 | cut -c1-150 | sed 's/^/   /' ;;
dsPF)
  # prefill track: the full kernel work (unpack + per-block float epilogue) with 24 accumulator chains, float results in L1
  # (TK12 NACC2, TK8 NACC3) vs kern_g (TK8 NACC2: 42-43%)                                                             ~3 min
  timeout -s KILL 600 $B/bench-kern 48 64 200000 2>&1 | grep -E "==|kern_g|SDOT \+ loads only|TK12|TK8 NACC3|peak" | sed 's/^/   /' ;;
dsS)
  # after the fixes: the delta-net conv timed alone (token-split streaming) and the persistent MoE sublayer (hierarchical
  # barrier) vs the graph, 48 and 24 threads                                                                          ~7 min
  echo "== conv alone"; $B/test-dconv bench 2>&1 | grep BENCH
  echo "== MoE sublayer, 48 threads"; timeout -s KILL 900 $B/bench-moe-persist 8 400 48 2>&1 | grep -vE "^batch|affinity"
  echo "== MoE sublayer, 24 threads"; timeout -s KILL 900 $B/bench-moe-persist 8 400 24 2>&1 | grep -E "graph|persistent" ;;
dsR)
  # static decode engine, stage 1: one MoE FFN sublayer at decode, ggml graph vs the persistent pass (8 layers of weights rotate
  # so every call reads from memory), 48 and 24 threads                                                               ~5 min
  echo "== 48 threads"; timeout -s KILL 900 $B/bench-moe-persist 8 400 48 2>&1 | grep -vE "^batch|affinity"
  echo "== 24 threads"; timeout -s KILL 900 $B/bench-moe-persist 8 400 24 2>&1 | grep -E "graph|persistent" ;;
dsQ)
  # the delta-net conv timed alone at model shape on a 48 / 12 / 1-thread pool, next to the old ops and a bare SILU      ~2 min
  $B/test-dconv bench 2>&1 | grep BENCH ;;
dsP)
  # direct conv: delta-net (60 calls) and dilated PLE (2 calls) timed apart, PLE history gathered once; pp512/pp4096 mirrored  ~12 min
  OFF="LLAMA_DCONV=0 GGML_F32GEMM=0 GGML_SDOT_G1=0"
  medu() { python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    l = l.strip()
    if not l.startswith('{'): continue
    d = json.loads(l); s = d.get('samples_ts') or []
    if s: print('    pp%-5d median %8.2f  min %8.2f  max %8.2f tok/s' % (d['n_prompt'], st.median(s), min(s), max(s)))"; }
  prof() { env "$@" GGML_OP_PROF=2 GGML_OP_PROF_SKIP=2 timeout -s KILL 600 $BENCH -p 512 -n 0 -r 4 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' | grep -E "per decode|DCONV|IM2COL|f16 K=4|SSM_CONV|CONCAT\[f32 ne=5" | cut -c1-170; }
  echo "-- test-dconv: $($B/test-dconv 2>&1 | grep -E 'FAIL|ALL OK' | tail -n 1)"
  echo "-- PLE conv shape: $(timeout -s KILL 300 $BENCH -p 8 -n 0 -r 1 2>&1 | grep -iE 'ple_(ngram|conv)' | tr -s ' ' | tr '\n' ' ')"
  echo "== pp512 op profile, all on (DCONV: 60 delta-net + 2 PLE calls)"; prof
  echo "== pp512 op profile, PLE on the old path (DCONV: the 60 delta-net calls alone)"; prof LLAMA_DCONV_PLE=0
  echo "== pp512 / pp4096 (ubatch 512), 3 reps, mirrored"
  for x in on off off on; do echo "-- $x"; if [ $x = on ]; then E=""; else E="$OFF"; fi
    env $E timeout -s KILL 900 $BENCH -p 512,4096 -n 0 -r 3 -o jsonl 2>/dev/null | medu; done ;;
dsO)
  # direct conv with 4 x 2 register blocks: test, KL divergence vs all off, pp512 / pp4096 on vs off mirrored, per-call time   ~15 min
  D=/tmp/dso-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  OFF="LLAMA_DCONV=0 GGML_F32GEMM=0 GGML_SDOT_G1=0"
  medu() { python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    l = l.strip()
    if not l.startswith('{'): continue
    d = json.loads(l); s = d.get('samples_ts') or []
    if s: print('    pp%-5d median %8.2f  min %8.2f  max %8.2f tok/s' % (d['n_prompt'], st.median(s), min(s), max(s)))"; }
  echo "-- test-dconv: $($B/test-dconv 2>&1 | grep -E 'FAIL|ALL OK' | tail -n 1)"
  env $OFF timeout -s KILL 900 $B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 --chunks 8 --kl-divergence-base $D/base.kld > /dev/null 2>&1
  echo "== KL divergence (8 x 512), all on vs all off (dsM: 0.0462; rounding-only reference 0.0442)"
  timeout -s KILL 900 $B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 --chunks 8 --kl-divergence-base $D/base.kld --kl-divergence 2>&1 | grep -E "Mean +PPL\(Q\)/PPL|Mean +KLD|Same top p" | sed 's/  */ /g; s/^/     /'
  rm -f $D/base.kld
  echo "== pp512 / pp4096 (ubatch 512), 3 reps, mirrored"
  for x in on off off on; do echo "-- $x"; if [ $x = on ]; then E=""; else E="$OFF"; fi
    env $E timeout -s KILL 900 $BENCH -p 512,4096 -n 0 -r 3 -o jsonl 2>/dev/null | medu; done
  echo "== pp512 op profile, all on: DCONV per call (dsO: 915 us, dsN: 946 us, dsL: 751 us; the ops it replaced ~1830 us)"
  GGML_OP_PROF=2 GGML_OP_PROF_SKIP=2 timeout -s KILL 600 $BENCH -p 512 -n 0 -r 4 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' | grep -E "per decode|^op|DCONV" | cut -c1-170
  rm -rf $D ;;
dsM)
  # prefill changes after the conv-store ordering fix: KL divergence of each change alone and of all together against all
  # off, next to a rounding-only change (libm sigmoid, 0.044 in dsI); 4 x 2048 perplexity at ubatch 512          ~15 min
  D=/tmp/dsm-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  OFF="LLAMA_DCONV=0 GGML_F32GEMM=0 GGML_SDOT_G1=0"
  echo "-- test-dconv: $($B/test-dconv 2>&1 | grep -E 'FAIL|ALL OK' | tail -n 1)"
  env $OFF timeout -s KILL 900 $B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 --chunks 8 --kl-divergence-base $D/base.kld 2>&1 | grep -E "Final estimate" | sed 's/.*Final/== base, all off: Final/'
  kl() { local nm=$1; shift; echo "-- $nm"; env "$@" timeout -s KILL 900 $B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 --chunks 8 --kl-divergence-base $D/base.kld --kl-divergence 2>&1 | grep -E "Mean +PPL\(Q\)/PPL|Mean +KLD|Same top p" | sed 's/  */ /g; s/^/     /'; }
  kl "rounding only: libm sigmoid"   $OFF GGML_UNARY_FLAT=0
  kl "direct conv only"              GGML_F32GEMM=0 GGML_SDOT_G1=0
  kl "f32 GEMM only"                 LLAMA_DCONV=0 GGML_SDOT_G1=0
  kl "one thread group only"         LLAMA_DCONV=0 GGML_F32GEMM=0
  kl "all on (defaults)"             GGML_ROWS_PREFETCH=0
  rm -f $D/base.kld
  echo "== perplexity 4 x 2048 tokens at ubatch 512 (the conv history crosses three ubatch boundaries per chunk)"
  for x in on off; do printf -- "-- %-4s " $x; if [ $x = on ]; then E="GGML_ROWS_PREFETCH=0"; else E="$OFF"; fi
    env $E timeout -s KILL 900 $B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 2048 -b 2048 -ub 512 --chunks 4 2>&1 | grep -E "Final estimate" | sed 's/.*Final/Final/'; done
  rm -rf $D ;;
dsN)
  # prefill changes after the fix, speed: pp512 / pp4096 all on vs off, mirrored; DCONV per call with the SVE loop     ~8 min
  OFF="LLAMA_DCONV=0 GGML_F32GEMM=0 GGML_SDOT_G1=0"
  medu() { python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    l = l.strip()
    if not l.startswith('{'): continue
    d = json.loads(l); s = d.get('samples_ts') or []
    if s: print('    pp%-5d median %8.2f  min %8.2f  max %8.2f tok/s' % (d['n_prompt'], st.median(s), min(s), max(s)))"; }
  timeout -s KILL 900 $BENCH -p 8 -n 0 -r 1 > /dev/null 2>&1   # stage the table first
  echo "== pp512 / pp4096 (ubatch 512), 3 reps, mirrored"
  for x in on off off on; do echo "-- $x"; if [ $x = on ]; then E="GGML_SDOT_G1=1"; else E="$OFF"; fi
    env $E timeout -s KILL 900 $BENCH -p 512,4096 -n 0 -r 3 -o jsonl 2>/dev/null | medu; done
  echo "== pp512 op profile, all on: DCONV and the ops it replaced"
  GGML_OP_PROF=2 GGML_OP_PROF_SKIP=2 timeout -s KILL 600 $BENCH -p 512 -n 0 -r 4 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' | grep -E "GGML_OP_PROF|per decode|^op|DCONV|SSM_CONV|CONCAT|IM2COL|f32 K=2048|K=8192 M=260|SILU" | cut -c1-170 ;;
dsK)
  # prefill changes, correctness: tests, KL divergence of all of them together, chunked prefill (conv history handed across
  # ubatches by the direct conv), the row read-ahead landing, and the staged table on this node                   ~15 min
  D=/tmp/dsk-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  OFF="LLAMA_DCONV=0 GGML_F32GEMM=0 GGML_SDOT_G1=0 GGML_ROWS_PREFETCH=0"
  echo "== tests"
  echo "-- test-dconv:   $($B/test-dconv 2>&1 | grep -E 'FAIL|ALL OK' | tail -n 1)"
  echo "-- test-f32gemm: $($B/test-f32gemm 2>&1 | grep -E 'FAIL|ALL OK' | tail -n 1)"
  echo "-- test-sdot G1: $(SDOT_TEST_G1_ONLY=1 $B/test-sdot 2>&1 | grep -E 'FAIL|ALL OK' | tail -n 1)"
  echo "-- test-aio (direct-I/O GET_ROWS, then with the rows read ahead):"; $B/test-aio /tmp 2>&1 | grep -E "prefetched|FAIL|ALL OK" | sed 's/^/   /'
  echo "== staged table on this node (first load stages it; older copies are removed if the disk is full)"
  timeout -s KILL 900 $BENCH -p 8 -n 0 -r 1 2>&1 | grep -E "LLAMA_STAGE" | sed 's/LLAMA_STAGE/   staging note/' | cut -c1-160
  echo "== KL divergence (8 x 512) of all prefill changes against all of them off"
  env $OFF timeout -s KILL 900 $B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 --chunks 8 --kl-divergence-base $D/base.kld 2>&1 | grep -E "Final estimate" | sed 's/.*Final/-- off: Final/'
  timeout -s KILL 900 $B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 --chunks 8 --kl-divergence-base $D/base.kld --kl-divergence 2>&1 | grep -E "Mean +PPL\(Q\)/PPL|Mean +KLD|99\.0% +KLD|Same top p" | sed 's/  */ /g; s/^/   on: /'
  rm -f $D/base.kld
  echo "== perplexity 4 x 2048 tokens at ubatch 512 (four ubatches per chunk: the conv history crosses three ubatch boundaries)"
  for x in on off; do printf -- "-- %-4s " $x; if [ $x = on ]; then E=""; else E="$OFF"; fi
    env $E timeout -s KILL 900 $B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 2048 -b 2048 -ub 512 --chunks 4 2>&1 | grep -E "Final estimate" | sed 's/.*Final/Final/'; done
  echo "== the next ubatch's table rows read ahead (pp4096 at ubatch 512: 7 requests of ~8k rows)"
  GGML_ROWS_PREFETCH_DEBUG=1 timeout -s KILL 600 $BENCH -p 4096 -n 0 -r 1 2>&1 | grep "rows prefetch" | head -n 8 | sed 's/^/   /'
  rm -rf $D ;;
dsL)
  # prefill changes, speed: all on vs all off (mirrored), each one off alone, op profile of a pp512 with all on      ~15 min
  OFF="LLAMA_DCONV=0 GGML_F32GEMM=0 GGML_SDOT_G1=0 GGML_ROWS_PREFETCH=0"
  medu() { python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    l = l.strip()
    if not l.startswith('{'): continue
    d = json.loads(l); s = d.get('samples_ts') or []
    if s: print('    pp%-5d median %8.2f  min %8.2f  max %8.2f tok/s' % (d['n_prompt'], st.median(s), min(s), max(s)))"; }
  timeout -s KILL 900 $BENCH -p 8 -n 0 -r 1 > /dev/null 2>&1   # stage the table first
  echo "== pp512 / pp4096 (ubatch 512), 3 reps, mirrored"
  for x in on off off on; do echo "-- $x"; if [ $x = on ]; then E=""; else E="$OFF"; fi
    env $E timeout -s KILL 900 $BENCH -p 512,4096 -n 0 -r 3 -o jsonl 2>/dev/null | medu; done
  echo "== pp4096 with one change off at a time, 2 reps"
  for v in LLAMA_DCONV GGML_F32GEMM GGML_SDOT_G1 GGML_ROWS_PREFETCH; do echo "-- $v=0"; env $v=0 timeout -s KILL 600 $BENCH -p 4096 -n 0 -r 2 -o jsonl 2>/dev/null | medu; done
  echo "-- all on"; timeout -s KILL 600 $BENCH -p 4096 -n 0 -r 2 -o jsonl 2>/dev/null | medu
  echo "== pp512 op profile, all on (first 2 graphs dropped)"
  GGML_OP_PROF=2 GGML_OP_PROF_SKIP=2 timeout -s KILL 600 $BENCH -p 512 -n 0 -r 4 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' | grep -v ",tg\]" | head -n 30 | cut -c1-170 ;;
dsJ)
  # (1) smaller ubatches (bigger ones lost in dsH); (2) every op of a 512-token prefill, to split the 19% "elementwise/norm/other";
  # (3) are the A/A checksum differences thread-related? same decode twice at 1 thread and twice with GGML_HBAR=0      ~20 min
  D=/tmp/dsj-$$; mkdir -p $D; T=a64fx/tools/tl-analyze.py
  medu() { python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    l = l.strip()
    if not l.startswith('{'): continue
    d = json.loads(l); s = d.get('samples_ts') or []
    if s: print('    pp%-5d ubatch %-5d median %8.2f  min %8.2f  max %8.2f tok/s' % (d['n_prompt'], d['n_ubatch'], st.median(s), min(s), max(s)))"; }
  echo "== pp4096 at ubatch 256 / 384 / 512 / 768 (batch 4096), 2 reps each"
  timeout -s KILL 900 $BENCH -p 4096 -n 0 -b 4096 -ub 256,384,512,768 -r 2 -o jsonl 2>/dev/null | medu
  echo "== pp512 at ubatch 512: every op (first 2 graphs dropped), sorted by time"
  GGML_OP_PROF=2 GGML_OP_PROF_SKIP=2 timeout -s KILL 600 $BENCH -p 512 -n 0 -r 4 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j]!="") print L[j]}' | grep -v ",tg\]" | head -n 70 | cut -c1-170
  P="The following is a detailed technical comparison of three supercomputers. The first machine is"
  cr1() { local tag=$1; GGML_CHK=12 GGML_CHK_FILE=$D/c$tag.csv timeout -s KILL 900 $B/bin/llama-completion -m $M $PIN -t 1 -lm none -p "$P" -n 24 --temp 0 --top-k 1 -no-cnv > $D/o$tag.txt 2>/dev/null; }
  cr1 s1; cr1 s2
  echo "== decode graph 12 at 1 thread, twice; outputs identical: $(cmp -s $D/os1.txt $D/os2.txt && echo yes || echo NO)"
  python3 $T chk $D/cs1.csv $D/cs2.csv 0 | sed -n '3,9p;$p'
  for r in h1 h2; do GGML_HBAR=0 GGML_CHK=12 GGML_CHK_FILE=$D/c$r.csv timeout -s KILL 900 $B/bin/llama-completion -m $M $PIN -lm none -p "$P" -n 24 --temp 0 --top-k 1 -no-cnv > $D/o$r.txt 2>/dev/null; done
  echo "== decode graph 12 at 48 threads with GGML_HBAR=0 (flat barrier), twice; outputs identical: $(cmp -s $D/oh1.txt $D/oh2.txt && echo yes || echo NO)"
  python3 $T chk $D/ch1.csv $D/ch2.csv 0 | sed -n '3,9p;$p'
  rm -rf $D ;;
dsH)
  # prefill ubatch sweep: tokens per expert grow with the ubatch (512 tokens x 8 used / 256 experts = 16 on average), so each
  # weight tile loaded from memory serves more tokens and fewer expert tiles run part-empty                             ~20 min
  D=/tmp/dsh-$$; mkdir -p $D; T=a64fx/tools/tl-analyze.py; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  medu() { python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    l = l.strip()
    if not l.startswith('{'): continue
    d = json.loads(l); s = d.get('samples_ts') or []
    if s: print('    pp%-5d ubatch %-5d batch %-5d median %8.2f  min %8.2f  max %8.2f tok/s' % (d['n_prompt'], d['n_ubatch'], d['n_batch'], st.median(s), min(s), max(s)))"; }
  echo "== pp4096 at ubatch 512 / 1024 / 2048 / 4096 (batch 4096), 2 reps each"
  timeout -s KILL 900 $BENCH -p 4096 -n 0 -b 4096 -ub 512,1024,2048,4096 -r 2 -o jsonl 2>$D/b1.err | medu; grep -m3 -iE "error|failed|abort" $D/b1.err
  echo "== pp512 / pp2048 at ubatch = prompt, 2 reps (pp512 is the earlier reference)"
  timeout -s KILL 600 $BENCH -p 512,2048 -n 0 -b 2048 -ub 2048 -r 2 -o jsonl 2>/dev/null | medu
  echo "== pp8192 at ubatch 8192 (one rep; tests the memory limit)"
  timeout -s KILL 600 $BENCH -p 8192 -n 0 -b 8192 -ub 8192 -r 1 -o jsonl 2>$D/b3.err | medu; grep -m3 -iE "error|failed|abort|alloc" $D/b3.err
  echo "== perplexity 4 x 2048 tokens: ubatch 512 vs 2048 (same text and chunks; should agree within rounding, ~1%)"
  for ub in 512 2048; do printf -- "-- ubatch %-5d " $ub; timeout -s KILL 900 $B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 2048 -b 2048 -ub $ub --chunks 4 2>&1 | grep -E "Final estimate" | sed 's/.*Final/Final/'; done
  for ub in 512 2048; do
    echo "== op profile by category, pp4096 at ubatch $ub (thread 0, all graphs)"
    GGML_OP_PROF=2 timeout -s KILL 600 $BENCH -p 4096 -n 0 -b 4096 -ub $ub -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++){ if(L[j]=="") continue; if(j<=14 || L[j] ~ /roofline|category|^MUL_MAT dense|^MUL_MAT_ID|^FLASH|^GATED|^GET_ROWS|^elementwise|^TOTAL/) print L[j]}}' | cut -c1-200
  done
  rm -rf $D ;;
dsI)
  # (1) is the SSM_CONV checksum change in dsG run-to-run nondeterminism? same settings twice (A/A), then twice with the custom
  #     CPU machinery off (tiny nodes, batching, fusions, CONCAT tiling);
  # (2) the KL divergence values that dsG's output cut off                                                            ~20 min
  D=/tmp/dsi-$$; mkdir -p $D; T=a64fx/tools/tl-analyze.py; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  P="The following is a detailed technical comparison of three supercomputers. The first machine is"
  cr() { local tag=$1; shift; env "$@" GGML_CHK=12 GGML_CHK_FILE=$D/c$tag.csv timeout -s KILL 600 $B/bin/llama-completion -m $M $PIN -lm none -p "$P" -n 24 --temp 0 --top-k 1 -no-cnv > $D/o$tag.txt 2>/dev/null; }
  OFF="GGML_TINY=0 GGML_BATCH=0 GGML_CPU_DISABLE_FUSION=1 GGML_CONCAT_PF=0 GGML_FUSE_XSILU=0"
  cr a1; cr a2; cr b1 $OFF; cr b2 $OFF
  echo "== decode graph 12, same settings twice (A/A), tolerance 0; outputs identical: $(cmp -s $D/oa1.txt $D/oa2.txt && echo yes || echo NO)"
  python3 $T chk $D/ca1.csv $D/ca2.csv 0 | sed -n '3,9p;$p'
  echo "== the same with tiny nodes, batching, CPU fusions, CONCAT tiling/prefetch and the hc mix fusion off; outputs identical: $(cmp -s $D/ob1.txt $D/ob2.txt && echo yes || echo NO)"
  python3 $T chk $D/cb1.csv $D/cb2.csv 0 | sed -n '3,9p;$p'
  kl() { local nm=$1; shift; echo "-- $nm"; env "$@" timeout -s KILL 1500 $B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 --chunks 8 --kl-divergence-base $D/base.kld --kl-divergence 2>&1 | grep -E "Mean +PPL\(Q\)/PPL|Mean +KLD|Maximum KLD|99\.0% +KLD|RMS Δp|Same top p" | sed 's/  */ /g; s/^/     /'; }
  echo "== KL divergence (8 x 512) against the unfused combine with the SVE sigmoid"
  LLAMA_HC_POST_X=0 timeout -s KILL 900 $B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 --chunks 8 --kl-divergence-base $D/base.kld > /dev/null 2>&1
  kl "rounding only: libm sigmoid"            LLAMA_HC_POST_X=0 GGML_UNARY_FLAT=0
  kl "rounding only: generic Q4_G64 kernels"  LLAMA_HC_POST_X=0 GGML_SDOT_G64=0
  kl "fused combine"                          LLAMA_HC_POST_X=1
  kl "fused combine, libm sigmoid"            LLAMA_HC_POST_X=1 GGML_UNARY_FLAT=0
  rm -rf $D ;;
dsG)
  # decode hc mix: SCALE -> SILU -> hc_gate MUL_MAT as one node (GGML_FUSE_XSILU), inject logits scaled inside the fused combine;
  # correctness (bit-identical decode), KL divergence of the fused combine against rounding-only changes, speed      ~25 min
  D=/tmp/dsg-$$; mkdir -p $D; T=a64fx/tools/tl-analyze.py; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  echo "== test-sdot: fused vs unfused hc mix, model shapes, 12 / 24 / 48 threads"; SDOT_TEST_XSILU_ONLY=1 SDOT_TEST_BIG=1 $B/test-sdot 2>&1 | grep -E "FAIL|ALL OK"
  echo "== test-hcpost (logit scale 1/hc)"; $B/test-hcpost 2>&1 | grep -E "FAIL|ALL OK"
  P="The following is a detailed technical comparison of three supercomputers. The first machine is"
  for f in 1 0; do GGML_FUSE_DEBUG=1 GGML_FUSE_XSILU=$f GGML_CHK=12 GGML_CHK_FILE=$D/c$f.csv timeout -s KILL 600 $B/bin/llama-completion -m $M $PIN -lm none -p "$P" -n 48 --temp 0 --top-k 1 -no-cnv > $D/o$f.txt 2>$D/e$f.txt; done
  echo "== decode correctness, GGML_FUSE_XSILU=1 vs 0: $(grep -c 'xsilu fused' $D/e1.txt) fusion lines (first 2 printed), $(grep -c 'xsilu fused' $D/e0.txt) with it off"
  grep -m1 "xsilu fused" $D/e1.txt
  echo "-- 48-token greedy outputs identical: $(cmp -s $D/o1.txt $D/o0.txt && echo yes || echo NO)"
  echo "-- value checksums of decode graph 12 (tolerance 0)"; python3 $T chk $D/c1.csv $D/c0.csv 0 | sed -n '1,3p;$p'
  kl() { local nm=$1; shift; printf -- "-- %-44s " "$nm"; env "$@" timeout -s KILL 1500 $B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 --chunks 8 --kl-divergence-base $D/base.kld --kl-divergence 2>&1 | grep -E "Mean +PPL\(Q\)|Mean +KLD|Same top" | sed 's/  */ /g' | tr '\n' '|'; echo; }
  echo "== KL divergence (8 x 512) against the unfused combine with the SVE sigmoid"
  LLAMA_HC_POST_X=0 timeout -s KILL 900 $B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 --chunks 8 --kl-divergence-base $D/base.kld 2>&1 | grep -E "Final estimate" | sed 's/.*Final/-- base: Final/'; ls -l $D/base.kld | awk '{printf "   base logits %.1f GB\n", $5/1e9}'
  kl "rounding only: libm sigmoid"            LLAMA_HC_POST_X=0 GGML_UNARY_FLAT=0
  kl "rounding only: generic Q4_G64 kernels"  LLAMA_HC_POST_X=0 GGML_SDOT_G64=0
  kl "fused combine"                          LLAMA_HC_POST_X=1
  kl "fused combine, libm sigmoid"            LLAMA_HC_POST_X=1 GGML_UNARY_FLAT=0
  rm -f $D/base.kld
  bb() { timeout -s KILL 700 $B/bin/llama-bench -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto --repack 1 -lm none "$@"; }
  med() { python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    l = l.strip()
    if not l.startswith('{'): continue
    d = json.loads(l); s = d.get('samples_ts') or []
    t = 'pp%d' % d['n_prompt'] if d.get('n_prompt') else 'tg%d' % d.get('n_gen', 0)
    if s: print('    %s median %.2f  min %.2f  max %.2f' % (t, st.median(s), min(s), max(s)))"; }
  echo "== pp512 / tg128 medians, mirrored"
  for f in 1 0 0 1; do echo "-- GGML_FUSE_XSILU=$f"; GGML_FUSE_XSILU=$f bb -p 512 -n 128 -r 3 -o jsonl 2>/dev/null | med; done
  echo "######## decode timeline, graph 200 of a 256-token run (hc mix fused)"
  GGML_TL=200 GGML_TL_FILE=$D/tl.csv bb -p 0 -n 256 -r 1 > /dev/null 2>&1
  python3 $T tl $D/tl.csv 2>&1 | sed -n '1,4p;/^== thread 0 time/,/^== tiny chains/p' | head -n 30
  python3 $T tl $D/tl.csv 2>&1 | sed -n '/^== tiny chains/,$p' | head -n 12
  rm -rf $D ;;
dsE)
  # is the +0.5% perplexity of the fused hc combine a bug or this model's sensitivity to rounding? 32 x 512 each, ~3.5 min per run
  D=/tmp/dse-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  pp() { local m=$1; shift; printf -- "-- %-58s " "$*"; env "$@" timeout -s KILL 1200 $B/bin/llama-perplexity -m $m $PIN -lm none -f $D/ppl.txt -c 512 --chunks 32 2>&1 | grep -E "Final estimate" | sed 's/.*Final/Final/'; }
  echo "== $(basename $M): libm sigmoid instead of the SVE one (GGML_UNARY_FLAT=0)"
  for x in 0 1; do pp $M LLAMA_HC_POST_X=$x GGML_UNARY_FLAT=0; done
  echo "== $(basename $M): CPU fusions, batching, tiny nodes and f32 gemv off"
  for x in 0 1; do pp $M LLAMA_HC_POST_X=$x GGML_CPU_DISABLE_FUSION=1 GGML_BATCH=0 GGML_TINY=0 GGML_F32GEMV=0; done
  echo "== $(basename $Q40): same switch on the Q4_0 model"
  for x in 0 1; do pp $Q40 LLAMA_HC_POST_X=$x; done
  rm -rf $D ;;
dsF)
  # the same comparison with the generic (non-SDOT) Q4_G64 kernels: 8 x 512, SDOT ~1 min per run, generic ~8 min per run
  D=/tmp/dsf-$$; mkdir -p $D; cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  pp() { local m=$1; shift; printf -- "-- %-40s " "$*"; t0=$(date +%s); env "$@" timeout -s KILL 1500 $B/bin/llama-perplexity -m $m $PIN -lm none -f $D/ppl.txt -c 512 --chunks 8 2>&1 | grep -E "Final estimate" | sed 's/.*Final/Final/' | tr -d '\n'; echo "  ($(( $(date +%s) - t0 )) s)"; }
  echo "== $(basename $M), 8 x 512: SDOT kernels"
  for x in 0 1; do pp $M LLAMA_HC_POST_X=$x; done
  echo "== $(basename $M), 8 x 512: generic kernels (GGML_SDOT_G64=0)"
  for x in 0 1; do pp $M LLAMA_HC_POST_X=$x GGML_SDOT_G64=0; done
  rm -rf $D ;;
dsD)
  T=a64fx/tools/tl-analyze.py; D=/tmp/dsd-$$; mkdir -p $D
  cat README.md docs/*.md 2>/dev/null | head -c 400000 > $D/ppl.txt
  for x in 1 0; do
    for K in 1 2; do GGML_CHK=$K GGML_CHK_FILE=$D/pp$x-g$K.csv LLAMA_HC_POST_X=$x timeout -s KILL 900 $B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 --chunks 1 > /dev/null 2>&1; done
    head -c 0 /dev/null
  done
  for K in 1 2; do echo "######## prefill check, graph $K: rows $(wc -l < $D/pp1-g$K.csv) / $(wc -l < $D/pp0-g$K.csv), first ne1 $(awk -F, 'NR==2{print $5}' $D/pp1-g$K.csv)"; python3 $T chk $D/pp1-g$K.csv $D/pp0-g$K.csv 1e-4; done
  P="The following is a detailed technical comparison of three supercomputers. The first machine is"
  for x in 1 0; do GGML_CHK=8 GGML_CHK_FILE=$D/tg$x.csv LLAMA_HC_POST_X=$x timeout -s KILL 600 $B/bin/llama-completion -m $M $PIN -lm none -p "$P" -n 12 --temp 0 --top-k 1 -no-cnv > $D/out$x.txt 2>/dev/null; done
  echo "######## decode check, graph 8"; python3 $T chk $D/tg1.csv $D/tg0.csv 1e-4
  echo "-- greedy outputs identical: $(cmp -s $D/out1.txt $D/out0.txt && echo yes || echo NO)"; tail -c 160 $D/out1.txt | tr '\n' ' '; echo; tail -c 160 $D/out0.txt | tr '\n' ' '; echo
  echo "== perplexity (32 x 512)"
  for x in 1 0; do printf -- "-- LLAMA_HC_POST_X=%s  " $x; LLAMA_HC_POST_X=$x timeout -s KILL 1200 $B/bin/llama-perplexity -m $M $PIN -lm none -f $D/ppl.txt -c 512 --chunks 32 2>&1 | grep -E "Final estimate"; done
  bb() { timeout -s KILL 700 $B/bin/llama-bench -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto --repack 1 -lm none "$@"; }
  echo "== pp512 / tg128 medians, mirrored"
  for x in 1 0 0 1; do echo "-- LLAMA_HC_POST_X=$x"; LLAMA_HC_POST_X=$x bb -p 512 -n 128 -r 3 -o jsonl 2>/dev/null | python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    l = l.strip()
    if not l.startswith('{'): continue
    d = json.loads(l); s = d.get('samples_ts') or []
    t = 'pp%d' % d['n_prompt'] if d.get('n_prompt') else 'tg%d' % d.get('n_gen', 0)
    if s: print('    %s median %.2f  min %.2f  max %.2f' % (t, st.median(s), min(s), max(s)))"; done
  rm -rf $D ;;
dsC)
  bb() { timeout -s KILL 700 $B/bin/llama-bench -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto --repack 1 -lm none "$@"; }
  med() { python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    l = l.strip()
    if not l.startswith('{'): continue
    d = json.loads(l); s = d.get('samples_ts') or []
    t = 'pp%d' % d['n_prompt'] if d.get('n_prompt') else 'tg%d' % d.get('n_gen', 0)
    if s: print('    %s median %.2f  min %.2f  max %.2f' % (t, st.median(s), min(s), max(s)))"; }
  echo "== model $(basename $M); warm-up (discarded)"; bb -p 512 -n 64 -r 1 > /dev/null 2>&1
  bb -p 0 -n 4 -r 1 2>&1 | grep -i "hc post\|HC post" | head -3
  echo "== pp512 / tg128 medians, mirrored"
  for x in 1 0 0 1; do echo "-- LLAMA_HC_POST_X=$x"; LLAMA_HC_POST_X=$x bb -p 512 -n 128 -r 3 -o jsonl 2>/dev/null | med; done
  echo "== perplexity (32 x 512), fused hc combine on / off"
  cat README.md docs/*.md 2>/dev/null | head -c 400000 > /tmp/ppl-$$.txt
  for x in 1 0; do printf -- "-- LLAMA_HC_POST_X=%s  " $x; LLAMA_HC_POST_X=$x timeout -s KILL 1200 $B/bin/llama-perplexity -m $M $PIN -lm none -f /tmp/ppl-$$.txt -c 512 --chunks 32 2>&1 | grep -E "Final estimate"; done
  rm -f /tmp/ppl-$$.txt
  D=/tmp/dsc-$$; mkdir -p $D
  echo "######## decode timeline, graph 200 of a 256-token run (fused hc combine on)"
  GGML_TL=200 GGML_TL_FILE=$D/tl.csv bb -p 0 -n 256 -r 1 > /dev/null 2>&1
  python3 a64fx/tools/tl-analyze.py tl $D/tl.csv 2>&1 | sed -n '1,4p;/^== by op/,/^== node span/p;/^== node span/,/^== sync per/p;/^== thread 0 time/,/^== tiny chains/p' | head -n 60
  python3 a64fx/tools/tl-analyze.py seq $D/tl.csv 5 2>&1 | head -n 3
  rm -rf $D ;;
dsB)
  D=/tmp/dsb-$$; mkdir -p $D; T=a64fx/tools/tl-analyze.py
  bb() { timeout -s KILL 600 $B/bin/llama-bench -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto --repack 1 -lm none "$@"; }
  echo "== model $(basename $M); warm-up (discarded)"; bb -p 512 -n 64 -r 1 > /dev/null 2>&1
  for K in 200 240; do
    echo "######## timeline, decode graph $K of a 256-token run"
    GGML_TL=$K GGML_TL_FILE=$D/tl$K.csv bb -p 0 -n 256 -r 1 > /dev/null 2>$D/err$K; grep "GGML_TL" $D/err$K | head -1
    python3 $T tl $D/tl$K.csv 2>&1 | sed -n '1,4p;/^== by op/,/^== node span/p;/^== node span/,/^== sync per/p;/^== thread 0 time/,/^== tiny chains/p' | head -n 70
  done
  echo "######## layer sequences (graph 200)"; python3 $T seq $D/tl200.csv 5,7
  rm -rf $D ;;
dsA)
  bb() { timeout -s KILL 600 $B/bin/llama-bench -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto --repack 1 -lm none "$@"; }
  echo "== model $(basename $M); warm-up (discarded)"; bb -p 512 -n 64 -r 1 > /dev/null 2>&1
  D=/tmp/dsa-$$; mkdir -p $D
  echo "######## timeline, decode graph 24 of a tg64 run"
  GGML_TL=24 GGML_TL_FILE=$D/tl.csv bb -p 0 -n 64 -r 1 > /dev/null 2>$D/tl.err; grep "GGML_TL" $D/tl.err | head -2
  python3 a64fx/tools/tl-analyze.py tl $D/tl.csv 2>&1 | head -n 120
  echo "######## tg128 medians, one knob at a time"
  for cfg in "GGML_X=0" "GGML_HBAR=0" "GGML_HBAR=2" "GGML_TINY=0" "GGML_BATCH=0" "GGML_WPF=1" "GGML_FUSE_ROUTE=0" "GGML_X=0"; do
    printf -- "-- %-20s" "$cfg"; env $cfg timeout -s KILL 600 $B/bin/llama-bench -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto --repack 1 -lm none -p 0 -n 128 -r 3 -o jsonl 2>/dev/null | python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    l = l.strip()
    if not l.startswith('{'): continue
    d = json.loads(l); s = d.get('samples_ts') or []
    if s: print('tg128 median %.2f  min %.2f  max %.2f' % (st.median(s), min(s), max(s)))"
  done
  rm -rf $D ;;
g64D)
  G=$HOME/models/Qwen4-35B-A3B-Q4_G64.gguf; Q=$HOME/models/Qwen4-35B-A3B-Q4_0-fromBF16.gguf
  bb() { local mm=$1; shift; timeout -s KILL 700 $B/bin/llama-bench -m $mm -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto --repack 1 -lm none "$@"; }
  echo "== warm-up (discarded): pp512 + tg64 once per model"
  for MM in "$Q" "$G"; do bb $MM -p 512 -n 64 -r 1 > /dev/null 2>&1; done
  echo "== tg128 medians, mirrored"
  for MM in "$Q" "$G" "$G" "$Q"; do
    echo "-- $(basename $MM)"; bb $MM -p 0 -n 128 -r 5 -o jsonl 2>/dev/null | python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    l = l.strip()
    if not l.startswith('{'): continue
    d = json.loads(l); s = d.get('samples_ts') or []
    if s: print('    tg%d median %.2f  min %.2f  max %.2f' % (d.get('n_gen', 0), st.median(s), min(s), max(s)))"
  done
  for MM in "$Q" "$G"; do
    echo "== profile tg64 $(basename $MM) (last cumulative block)"
    GGML_FUSE_DEBUG=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 bb $MM -p 0 -n 64 -r 2 2>&1 >/dev/null | awk '/glu fused/ && !seen[$0]++ {print} /=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++){ if(L[j]=="") continue; if(j<=30 || L[j] ~ /roofline|category|TOTAL/) print L[j]}}' | cut -c1-170
  done ;;
g64R)
  G=$HOME/models/Qwen4-35B-A3B-Q4_G64.gguf; Q=$HOME/models/Qwen4-35B-A3B-Q4_0-fromBF16.gguf
  SH="T512 bcast|down    K512 M2048 T512|dense K2048 M12288 T512|dense K2048 M8192 T512|dense K2048 M512 T512|dense K8192 M260 T512|T1"
  for z in 0 1.2; do
    for cfg in "GGML_X=0" "GGML_SDOT_KM_MAXT=1024 GGML_SDOT_KM_GATHER=1"; do
      echo "== zipf $z  $cfg"; env OMP_WAIT_POLICY=passive BG_ZIPF=$z BG_ONLY="$SH" $cfg timeout -s KILL 300 $B/bench-g64 48 15 2>&1 | grep -E "^(moe|dense) "
    done
  done
  echo "== in-model pp512 / tg128 medians, mirrored"
  for MM in "$Q" "$G" "$G" "$Q"; do
    echo "-- $(basename $MM)"; timeout -s KILL 700 $B/bin/llama-bench -m $MM -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto --repack 1 -lm none -p 512 -n 128 -r 3 -o jsonl 2>/dev/null | python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    l = l.strip()
    if not l.startswith('{'): continue
    d = json.loads(l); s = d.get('samples_ts') or []
    t = 'pp%d' % d['n_prompt'] if d.get('n_prompt') else 'tg%d' % d.get('n_gen', 0)
    if s: print('    %s median %.2f  min %.2f  max %.2f' % (t, st.median(s), min(s), max(s)))"
  done ;;
g64S)
  for z in 0 1.2; do for ty in 0 1; do
    echo "== zipf $z  type $([ $ty = 0 ] && echo q4_0 || echo q4_g64)"
    OMP_WAIT_POLICY=passive GGML_SDOT_MOE_STAT=1 BG_TYPE=$ty BG_ZIPF=$z BG_ONLY="T512 bcast" timeout -s KILL 200 $B/bench-g64 48 20 2>&1 | grep -E "routing|MOE_STAT|^   |^moe" | sed -E 's/(q4_(0|g64)) +0\.0 \/ +0\.0/\1 (not run)/'
  done; done ;;
g64L)
  SH="T512 bcast|down    K512 M2048 T512|dense K2048 M12288 T512|dense K2048 M8192 T512|dense K2048 M512 T512|dense K8192 M260 T512"
  for z in 0 1.2; do
    for cfg in "GGML_X=0" "GGML_SDOT_KM_MAXT=1024 GGML_SDOT_KM_GATHER=1" "GGML_SDOT_KM_MAXT=1024 GGML_SDOT_KM_GATHER=1 GGML_SDOT_L1KB=16" "GGML_SDOT_KM_MAXT=1024 GGML_SDOT_KM_GATHER=1 GGML_SDOT_L1KB=48"; do
      echo "== zipf $z  $cfg"; env OMP_WAIT_POLICY=passive BG_ZIPF=$z BG_ONLY="$SH" $cfg timeout -s KILL 300 $B/bench-g64 48 15 2>&1 | grep -E "^(moe|dense) "
    done
  done ;;
g64Z)
  G=$HOME/models/Qwen4-35B-A3B-Q4_G64.gguf; Q=$HOME/models/Qwen4-35B-A3B-Q4_0-fromBF16.gguf
  for z in 0 0.8 1.2; do
    echo "== bench-g64, 48 threads, routing zipf $z"
    OMP_WAIT_POLICY=passive BG_ZIPF=$z BG_ONLY="T512 bcast|down    K512 M2048 T512" timeout -s KILL 400 $B/bench-g64 48 15 2>&1 | grep -v "^nth" | grep -E "routing|moe "
  done
  D=/tmp/tlz-$$; mkdir -p $D; T=a64fx/tools/tl-analyze.py
  for MM in "$Q" "$G"; do
    echo "######## timeline pp512 $(basename $MM)"
    timeout -s KILL 300 $B/bin/llama-bench -m $MM -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto --repack 1 -lm none -p 64 -n 0 -r 1 > /dev/null 2>&1
    GGML_TL=2 GGML_TL_FILE=$D/tl.csv timeout -s KILL 400 $B/bin/llama-bench -m $MM -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto --repack 1 -lm none -p 512 -n 0 -r 1 > /dev/null 2>&1
    python3 $T tl $D/tl.csv | sed -n '1,4p;/^== by op/,/^== node span/p' | head -n 18
  done
  rm -rf $D ;;
g64F)
  G=$HOME/models/Qwen4-35B-A3B-Q4_G64.gguf; Q=$HOME/models/Qwen4-35B-A3B-Q4_0-fromBF16.gguf
  bb() { local mm=$1; shift; timeout -s KILL 700 $B/bin/llama-bench -m $mm -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto --repack 1 -lm none "$@"; }
  med() { python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    l = l.strip()
    if not l.startswith('{'): continue
    d = json.loads(l); s = d.get('samples_ts') or []
    t = 'pp%d' % d['n_prompt'] if d.get('n_prompt') else 'tg%d' % d.get('n_gen', 0)
    if s: print('    %s median %.2f  min %.2f  max %.2f' % (t, st.median(s), min(s), max(s)))"; }
  echo "== isolated: bench-g64 normal vs tiny weights (fp16 subnormal scales), FZ=1 vs FZ=2, 48 threads"
  for cfg in "GGML_FZ=1" "GGML_FZ=1 BG_WSCALE=0.00003" "GGML_FZ=2 BG_WSCALE=0.00003"; do
    echo "-- $cfg"; env OMP_WAIT_POLICY=passive $cfg BG_ONLY="moe gate/up K2048 M512 T512 bcast" timeout -s KILL 300 $B/bench-g64 48 15 2>&1 | grep -v "^nth" | grep -v "^  \["
  done
  echo "== in-model medians, mirrored"
  for x in "$G GGML_FZ=1" "$G GGML_FZ=2" "$Q GGML_FZ=1" "$Q GGML_FZ=2" "$G GGML_FZ=2" "$G GGML_FZ=1"; do
    set -- $x; echo "-- $(basename $1)  $2"; env $2 bb $1 -p 512 -n 128 -r 3 -o jsonl 2>/dev/null | med
  done
  echo "== profile pp512 Q4_G64, GGML_FZ=2 (last cumulative block, MUL_MAT rows)"
  GGML_FZ=2 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 bb $G -p 512 -n 0 -r 3 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++){ if(L[j]=="") continue; if(j<=4 || L[j] ~ /MUL_MAT/) print L[j]}}' | cut -c1-170 ;;
g64K)
  # passive OpenMP wait: 47 actively spinning OpenMP threads must not compete with the next shape's setup threads
  export OMP_WAIT_POLICY=passive
  echo "== smoke: one decode shape, 48 threads (expect a result within ~1 min)"
  BG_ONLY="K8192 M260 T1" timeout -s KILL 240 $B/bench-g64 48 10 2>&1 | grep -v "^nth"
  echo "== 48 threads  defaults (with progress stamps)"; timeout -s KILL 360 $B/bench-g64 48 20 2>&1 | grep -v "^nth"
  for cfg in "GGML_SDOT_KM_GATHER=1" "GGML_SDOT_MOE_BAL=0"; do
    echo "== 48 threads  $cfg"; env $cfg timeout -s KILL 360 $B/bench-g64 48 20 2>&1 | grep -v "^nth" | grep -v "^  \[" 
  done
  echo "== 48 threads, decode-only knobs"
  for cfg in "GGML_SPLITK=0" "GGML_SDOT_MOEPF=0"; do echo "-- $cfg"; env $cfg BG_ONLY=T1 timeout -s KILL 180 $B/bench-g64 48 20 2>&1 | grep -v "^nth" | grep -v "^  \["; done
  echo "== 12 threads (cores 0-11, one CMG)"; taskset -c 0-11 timeout -s KILL 360 $B/bench-g64 12 10 2>&1 | grep -v "^nth" | grep -v "^  \["
  echo "== 1 thread, decode shapes"; BG_ONLY=T1 timeout -s KILL 240 $B/bench-g64 1 10 2>&1 | grep -v "^nth" | grep -v "^  \[" ;;
g64C)
  G=$HOME/models/Qwen4-35B-A3B-Q4_G64.gguf; Q=$HOME/models/Qwen4-35B-A3B-Q4_0-fromBF16.gguf
  for f in "$G" "$Q"; do [ -s "$f" ] || { echo "missing $f"; exit 1; }; done
  bb() { local mm=$1; shift; timeout -s KILL 900 $B/bin/llama-bench -m $mm -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto --repack 1 -lm none "$@"; }
  echo "== tensors on the int8 path (bf16 / q6_K) and SDOT conversions per file"
  for MM in "$Q40" "$Q" "$G"; do
    echo "-- $(basename $MM)"; GGML_SDOT_STATS=1 bb $MM -p 64 -n 0 -r 1 2>&1 >/dev/null | grep -E "SDOT_STATS (q8 tensor|converted)" | sed 's/SDOT_STATS q8 tensor /    int8: /' | sort | uniq -c | sort -rn | head -n 25
  done
  echo "== pp512 / tg128 medians, mirrored"
  for MM in "$Q40" "$Q" "$G" "$G" "$Q" "$Q40"; do
    echo "-- $(basename $MM)"; bb $MM -p 512 -n 128 -r 3 -o jsonl 2>/dev/null | python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    l = l.strip()
    if not l.startswith('{'): continue
    d = json.loads(l); s = d.get('samples_ts') or []
    t = 'pp%d' % d['n_prompt'] if d.get('n_prompt') else 'tg%d' % d.get('n_gen', 0)
    if s: print('    %s median %.2f  min %.2f  max %.2f' % (t, st.median(s), min(s), max(s)))"
  done
  for MM in "$Q" "$G"; do
    echo "== profile pp512 $(basename $MM) (last cumulative block)"
    GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 bb $MM -p 512 -n 0 -r 3 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++){ if(L[j]=="") continue; if(j<=34 || L[j] ~ /roofline|category|TOTAL/) print L[j]}}' | cut -c1-170
    echo "== profile tg64 $(basename $MM) (last cumulative block)"
    GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 bb $MM -p 0 -n 64 -r 2 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++){ if(L[j]=="") continue; if(j<=28 || L[j] ~ /roofline|category|TOTAL/) print L[j]}}' | cut -c1-170
  done ;;
g64B)
  G=$HOME/models/Qwen4-35B-A3B-Q4_G64.gguf
  [ -s "$G" ] || { echo "missing $G: run part qg64 first"; exit 1; }
  BG="$B/bin/llama-bench -m $G -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto --repack 1 -lm none"
  timeout -s KILL 300 $BENCH -p 64 -n 0 -r 1 > /dev/null 2>&1; timeout -s KILL 300 $BG -p 64 -n 0 -r 1 > /dev/null 2>&1
  C=$B/bin/llama-completion
  P="The following is a detailed technical comparison of three supercomputers, covering their processors, memory systems, interconnects, cooling, power consumption, programming models and the scientific applications they were designed for. The first machine is"
  echo "== greedy, Q4_G64 on the SDOT path"
  GGML_SDOT_STATS=1 timeout -s KILL 600 $C -m $G $PIN -lm none -p "$P" -n 48 --temp 0 --top-k 1 -no-cnv 2>/tmp/g64s-$$.log | tail -c 300 | tr '\n' ' '; echo
  grep -E "SDOT_STATS (converted|mul_mat)" /tmp/g64s-$$.log; rm -f /tmp/g64s-$$.log
  echo "== pp512 / tg128 medians, mirrored"
  for MM in "$Q40" "$G" "$G" "$Q40"; do
    echo "-- $(basename $MM)"; timeout -s KILL 600 $B/bin/llama-bench -m $MM -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto --repack 1 -lm none -p 512 -n 128 -r 3 -o jsonl 2>/dev/null | python3 -c "
import sys, json, statistics as st
for l in sys.stdin:
    l = l.strip()
    if not l.startswith('{'): continue
    d = json.loads(l); s = d.get('samples_ts') or []
    t = 'pp%d' % d['n_prompt'] if d.get('n_prompt') else 'tg%d' % d.get('n_gen', 0)
    if s: print('    %s median %.2f  min %.2f  max %.2f' % (t, st.median(s), min(s), max(s)))"
  done
  echo "== perplexity, Q4_G64 on the SDOT path"
  cat README.md docs/*.md 2>/dev/null | head -c 400000 > /tmp/ppl-$$.txt
  t0=$(date +%s); timeout -s KILL 1800 $B/bin/llama-perplexity -m $G $PIN -lm none -f /tmp/ppl-$$.txt -c 512 --chunks 32 2>&1 | grep -E "Final estimate"; echo "perplexity took $(( $(date +%s) - t0 )) s"
  rm -f /tmp/ppl-$$.txt ;;
ppX)
  timeout -s KILL 300 $BENCH -p 64 -n 0 -r 1 > /dev/null 2>&1
  C=$B/bin/llama-completion
  P="The following is a detailed technical comparison of three supercomputers, covering their processors, memory systems, interconnects, cooling, power consumption, programming models and the scientific applications they were designed for. The first machine is"
  OFF="GGML_EXP_UNROLL=0 GGML_CONCAT_PF=0 GGML_TINY_ROWS=0"
  for cfg in "GGML_X=0" "$OFF"; do
    env $cfg timeout -s KILL 300 $C -m $M $PIN -lm none -p "$P" -n 32 --temp 0 --top-k 1 -no-cnv 2>/dev/null | md5sum | sed "s/^/greedy md5 $cfg  /"
  done
  for cfg in "GGML_X=0" "$OFF" "GGML_EXP_UNROLL=0" "GGML_CONCAT_PF=0" "GGML_TINY_ROWS=0" "$OFF" "GGML_X=0"; do
    echo "-- $cfg"; env $cfg timeout -s KILL 400 $BENCH -p 512 -n 0 -r 3 2>&1 | grep -E " pp512 " | sed 's/ *| */|/g' | awk -F'|' '{print "   ", $(NF-2), $(NF-1)}'
  done ;;
tgX)
  echo "== node info"; grep -E "^(MemAvailable|Cached)" /proc/meminfo | tr '\n' ' '; echo
  timeout -s KILL 300 $BENCH -p 64 -n 64 -r 1 > /dev/null 2>&1
  runy() { local label=$1 envs=$2; echo "-- $label  $envs"; env $envs python3 -c "import resource,subprocess,sys; subprocess.call(sys.argv[1:]); u=resource.getrusage(resource.RUSAGE_CHILDREN); print('majflt=%d' % u.ru_majflt)" timeout -s KILL 330 $BENCH -p 0 -n 128 -r 3 2>&1 | grep -E "tg128|majflt"; }
  OFF="GGML_EXP_UNROLL=0 GGML_CONCAT_PF=0 GGML_TINY_ROWS=0"
  runy default "GGML_X=0"; runy arm "$OFF"; runy arm "$OFF"; runy default "GGML_X=0" ;;
tinyP)
  clang -O2 -mcpu=a64fx -msve-vector-bits=512 -pthread a64fx/bench/bench-tiny.c -o /tmp/bench-tiny-$$ -lm || { echo "bench-tiny BUILD FAILED"; exit 1; }
  echo "== bench-tiny producer table (48 threads)"; BT_PROD_ONLY=1 timeout -s KILL 600 /tmp/bench-tiny-$$ 48; rm -f /tmp/bench-tiny-$$ ;;
deep)
  # deep profile: per-thread timeline of one decode graph and one 512-token prefill graph (GGML_TL), hardware counters per node
  # (GGML_PMU: cycles, instructions, backend/frontend stalls, L1D/L2D refills), host-side decode phases               expected ~10 min
  echo "== perf_event_paranoid $(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null)  kernel $(uname -r)"
  timeout -s KILL 300 $BENCH -p 64 -n 64 -r 1 > /dev/null 2>&1
  T=a64fx/tools/tl-analyze.py; D=/tmp/deep-$$; mkdir -p $D
  GGML_TL=60 GGML_TL_FILE=$D/tl-dec.csv timeout -s KILL 300 $BENCH -p 0 -n 128 -r 1 2>&1 | grep -E "GGML_TL|tg128" | sed 's/ *| */|/g' | cut -c1-160
  echo "######## DECODE TIMELINE"; python3 $T tl $D/tl-dec.csv
  GGML_TL=2 GGML_TL_FILE=$D/tl-pp.csv timeout -s KILL 300 $BENCH -p 512 -n 0 -r 1 2>&1 | grep -E "GGML_TL|pp512" | sed 's/ *| */|/g' | cut -c1-160
  echo "######## PREFILL TIMELINE (512 tokens)"; python3 $T tl $D/tl-pp.csv
  GGML_PMU=1 GGML_PMU_SKIP=10 GGML_PMU_FILE=$D/pmu-dec.csv timeout -s KILL 400 $BENCH -p 0 -n 64 -r 1 2>&1 | grep -E "GGML_PMU" | head -n 8
  echo "######## DECODE COUNTERS"; [ -s $D/pmu-dec.csv ] && python3 $T pmu $D/pmu-dec.csv 48
  GGML_PMU=1 GGML_PMU_SKIP=1 GGML_PMU_FILE=$D/pmu-pp.csv timeout -s KILL 400 $BENCH -p 512 -n 0 -r 2 2>&1 | grep -E "GGML_PMU" | head -n 8
  echo "######## PREFILL COUNTERS"; [ -s $D/pmu-pp.csv ] && python3 $T pmu $D/pmu-pp.csv 48
  echo "######## HOST PHASES (one-token decode)"; LLAMA_DECODE_PROF=1 timeout -s KILL 300 $BENCH -p 0 -n 64 -r 1 2>&1 | grep LLAMA_DECODE_PROF | tail -n 1 | fold -w 200
  mkdir -p $HOME/deep-prof && cp $D/*.csv $HOME/deep-prof/ && echo "== raw CSVs copied to $HOME/deep-prof/"; rm -rf $D ;;
gdnC)
  # GDN column form for prefill (GGML_GDN_COLS, default 1; 0 = row form): greedy output, perplexity A/B, mirrored pp512,
  # GDN profile lines, and tg128 (decode takes the row form either way)                                            expected ~16 min
  timeout -s KILL 300 $BENCH -p 64 -n 0 -r 1 > /dev/null 2>&1
  C=$B/bin/llama-completion
  P="The following is a detailed technical comparison of three supercomputers, covering their processors, memory systems, interconnects, cooling, power consumption, programming models and the scientific applications they were designed for. The first machine is"
  for cfg in "GGML_X=0" "GGML_GDN_COLS=0"; do
    env $cfg timeout -s KILL 300 $C -m $M $PIN -lm none -p "$P" -n 32 --temp 0 --top-k 1 -no-cnv 2>/dev/null | md5sum | sed "s/^/greedy md5 $cfg  /"
  done
  cat README.md docs/*.md 2>/dev/null | head -c 200000 > /tmp/ppl-$$.txt
  for cfg in "GGML_X=0" "GGML_GDN_COLS=0"; do
    env $cfg timeout -s KILL 400 $B/bin/llama-perplexity -m $M $PIN -lm none -f /tmp/ppl-$$.txt -c 512 --chunks 8 2>&1 | grep -E "Final estimate" | sed "s/^/ppl $cfg  /"
  done
  rm -f /tmp/ppl-$$.txt
  for cfg in "GGML_X=0" "GGML_GDN_COLS=0" "GGML_GDN_COLS=0" "GGML_X=0"; do
    echo "-- $cfg"; env $cfg timeout -s KILL 500 $BENCH -p 512 -n 64 -r 3 2>&1 | grep -E " (pp512|tg64) " | sed 's/ *| */|/g' | awk -F'|' '{print "   ", $(NF-2), $(NF-1)}'
  done
  for cfg in "GGML_X=0" "GGML_GDN_COLS=0"; do
    echo "== profile pp512 $cfg"
    env $cfg GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 400 $BENCH -p 512 -n 0 -r 3 2>&1 >/dev/null | grep -E "GGML_OP_PROF|per decode graph|^GATED"
  done ;;
dayA)
  # today's defaults (direct-I/O PLE rows, GDN state placement, CPU buffer interleave, MoE cost split, parallel SUM_ROWS) against
  # all of them off, same node, mirrored, tg128 and pp512; greedy identity                                           expected ~16 min
  timeout -s KILL 300 $BENCH -p 64 -n 64 -r 1 > /dev/null 2>&1
  OFF="GGML_GETROWS_DIO=0 GGML_GDN_NUMA=0 GGML_CPU_BUF_INTERLEAVE=0 GGML_SDOT_MOE_BAL=0"
  C=$B/bin/llama-completion
  P="The following is a detailed technical comparison of three supercomputers, covering their processors, memory systems, interconnects, cooling, power consumption, programming models and the scientific applications they were designed for. The first machine is"
  for cfg in "GGML_X=0" "$OFF"; do
    env $cfg timeout -s KILL 300 $C -m $M $PIN -lm none -p "$P" -n 32 --temp 0 --top-k 1 -no-cnv 2>/dev/null | md5sum | sed "s/^/greedy md5 ${cfg:0:20}  /"
  done
  for cfg in "GGML_X=0" "$OFF" "$OFF" "GGML_X=0"; do
    echo "-- $cfg"; env $cfg timeout -s KILL 500 $BENCH -p 512 -n 128 -r 3 2>&1 | grep -E " (pp512|tg128) " | sed 's/ *| */|/g' | awk -F'|' '{print "   ", $(NF-2), $(NF-1)}'
  done
  echo "== profile pp512 defaults"
  GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 400 $BENCH -p 512 -n 0 -r 3 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++){ if(L[j]=="") continue; if(j<=30) print L[j]}}' ;;
ilvP)
  # CPU buffers (compute buffer, caches, non-repacked weights) interleaved over the 4 nodes (GGML_CPU_BUF_INTERLEAVE=1):
  # SDOT tiles must stay CMG-local, greedy identity, mirrored pp512, profile                                       expected ~13 min
  timeout -s KILL 300 $BENCH -p 64 -n 0 -r 1 > /dev/null 2>&1
  echo "== SDOT tile placement with interleave on"; GGML_CPU_BUF_INTERLEAVE=1 GGML_SDOT_NUMA_CHECK=1 timeout -s KILL 300 $BENCH -p 0 -n 8 -r 1 2>&1 | grep "local fraction"
  C=$B/bin/llama-completion
  P="The following is a detailed technical comparison of three supercomputers, covering their processors, memory systems, interconnects, cooling, power consumption, programming models and the scientific applications they were designed for. The first machine is"
  for cfg in "GGML_X=0" "GGML_CPU_BUF_INTERLEAVE=1"; do
    env $cfg timeout -s KILL 300 $C -m $M $PIN -lm none -p "$P" -n 32 --temp 0 --top-k 1 -no-cnv 2>/dev/null | md5sum | sed "s/^/greedy md5 $cfg  /"
  done
  for cfg in "GGML_X=0" "GGML_CPU_BUF_INTERLEAVE=1" "GGML_CPU_BUF_INTERLEAVE=1" "GGML_X=0"; do
    echo "-- $cfg"; env $cfg timeout -s KILL 400 $BENCH -p 512 -n 0 -r 3 2>&1 | grep -E " pp512 " | sed 's/ *| */|/g' | awk -F'|' '{print "   ", $(NF-2), $(NF-1)}'
  done
  echo "== profile pp512 GGML_CPU_BUF_INTERLEAVE=1"
  GGML_CPU_BUF_INTERLEAVE=1 GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 400 $BENCH -p 512 -n 0 -r 3 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++){ if(L[j]=="") continue; if(j<=28) print L[j]}}' ;;
ppN)
  # prefill: MoE split by cost (GGML_SDOT_MOE_BAL, default 1) and blocked SSM_CONV (GGML_SSM_CONV_REF=1 = old loop):
  # greedy output identity, mirrored pp512, profiles                                                              expected ~14 min
  timeout -s KILL 300 $BENCH -p 64 -n 0 -r 1 > /dev/null 2>&1
  C=$B/bin/llama-completion
  P="The following is a detailed technical comparison of three supercomputers, covering their processors, memory systems, interconnects, cooling, power consumption, programming models and the scientific applications they were designed for. The first machine is"
  for cfg in "GGML_X=0" "GGML_SSM_CONV_REF=1" "GGML_SDOT_MOE_BAL=0"; do
    env $cfg timeout -s KILL 300 $C -m $M $PIN -lm none -p "$P" -n 32 --temp 0 --top-k 1 -no-cnv 2>/dev/null | md5sum | sed "s/^/greedy md5 $cfg  /"
  done
  for cfg in "GGML_X=0" "GGML_SDOT_MOE_BAL=0" "GGML_SSM_CONV_REF=1" "GGML_SSM_CONV_REF=1" "GGML_SDOT_MOE_BAL=0" "GGML_X=0"; do
    echo "-- $cfg"; env $cfg timeout -s KILL 400 $BENCH -p 512 -n 0 -r 3 2>&1 | grep -E " pp512 " | sed 's/ *| */|/g' | awk -F'|' '{print "   ", $(NF-2), $(NF-1)}'
  done
  for cfg in "GGML_X=0" "GGML_SDOT_MOE_BAL=0 GGML_SSM_CONV_REF=1"; do
    echo "== profile pp512 $cfg"
    env $cfg GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 400 $BENCH -p 512 -n 0 -r 3 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++){ if(L[j]=="") continue; if(j<=28) print L[j]}}'
  done ;;
dioP)
  # PLE rows by direct I/O from the NVMe copy (GGML_GETROWS_DIO=1) vs page faults: identical output, prefill and profile   expected ~12 min
  timeout -s KILL 300 $BENCH -p 64 -n 64 -r 1 > /dev/null 2>&1
  C=$B/bin/llama-completion
  for cfg in "GGML_X=0" "GGML_GETROWS_DIO=1"; do
    env $cfg timeout -s KILL 300 $C -m $M $PIN -lm none -p "The capital cities of Japan, France and Brazil are" -n 48 --temp 0 --top-k 1 -no-cnv 2>/dev/null | md5sum | sed "s/^/greedy md5 $cfg  /"
  done
  for cfg in "GGML_X=0" "GGML_GETROWS_DIO=1" "GGML_X=0" "GGML_GETROWS_DIO=1"; do
    echo "-- $cfg"; env $cfg timeout -s KILL 400 $BENCH -p 512 -n 0 -r 3 2>&1 | grep -E " pp512 " | sed 's/ *| */|/g' | awk -F'|' '{print "   ", $(NF-2), $(NF-1)}'
  done
  for cfg in "GGML_X=0" "GGML_GETROWS_DIO=1"; do
    echo "== profile pp512 $cfg (GET_ROWS lines)"
    env $cfg GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 400 $BENCH -p 512 -n 0 -r 3 2>&1 >/dev/null | grep -E "GGML_OP_PROF|per decode graph|^GET_ROWS" | head -n 6
    echo "== profile tg $cfg (GET_ROWS lines)"
    env $cfg GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 400 $BENCH -p 0 -n 128 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++) if(L[j] ~ /GGML_OP_PROF|per decode graph|^GET_ROWS/) print L[j]}'
  done ;;
ubP)
  # why is pp512 faster with ubatch 256 (347) than 512 (288)? op profile of pp512 at -ub 256 and -ub 512             expected ~8 min
  timeout -s KILL 300 $BENCH -p 64 -n 0 -r 1 > /dev/null 2>&1
  for ub in 256 512; do
    echo "== profile pp512 -ub $ub"
    GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 400 $BENCH -p 512 -n 0 -ub $ub -r 3 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++){ if(L[j]=="") continue; if(j<=26) print L[j]}}'
  done ;;
gdnP)
  # GDN recurrent state placement: where the state pages are, then decode op profile with and without moving them            expected ~8 min
  timeout -s KILL 300 $BENCH -p 64 -n 64 -r 1 > /dev/null 2>&1
  echo "== state page placement (GGML_GDN_NUMA=2, count only)"; GGML_GDN_NUMA=2 timeout -s KILL 300 $BENCH -p 0 -n 16 -r 1 2>&1 | grep GDN_NUMA
  for cfg in "GGML_X=0" "GGML_GDN_NUMA=1"; do
    echo "== profile $cfg"
    env $cfg GGML_OP_PROF=64 GGML_OP_PROF_SKIP=8 timeout -s KILL 400 $BENCH -p 0 -n 128 -r 1 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++){ if(L[j]=="") continue; if(L[j] ~ /GGML_OP_PROF|per decode graph|^GATED|^MUL_MAT|^CPY|^GET_ROWS|^FLASH/) print L[j]}}' | head -n 16
  done ;;
specL)
  # MTP collapsed to 11-16 tok/s at ba9108e (46.9 at 2159c8b). Suspect: LLAMA_ARG_LOAD_MODE=none (exported since ba9108e) also applies
  # to llama-speculative-simple (target + drafter fully loaded) -> memory pressure / swap. A/B on one node with swap and fault counters.   expected ~10 min
  timeout -s KILL 300 $BENCH -p 64 -n 64 -r 1 > /dev/null 2>&1
  echo "-- plain decode reference"; timeout -s KILL 200 $BENCH -p 0 -n 128 -r 2 2>&1 | grep tg128 | sed 's/|  *//g' | awk '{print "tg128", $(NF-3), $(NF-2), $(NF-1)}'
  vm() { awk '/^(pswpin|pswpout|pgmajfault) /{printf "%s=%s ", $1, $2}' /proc/vmstat; awk '/^(MemAvailable|SwapFree):/{printf "%s=%dMiB ", $1, $2/1024}' /proc/meminfo; echo; }
  for lm in unset none unset none; do
    echo "== LLAMA_ARG_LOAD_MODE=$lm"; vm
    if [ $lm = unset ]; then (unset LLAMA_ARG_LOAD_MODE; spec "code d3" "$CODE" --spec-draft-n-max 3); else LLAMA_ARG_LOAD_MODE=none spec "code d3" "$CODE" --spec-draft-n-max 3; fi
    vm
  done
  echo "== d4 and prose d2, load mode unset"; (unset LLAMA_ARG_LOAD_MODE; spec "code d4" "$CODE" --spec-draft-n-max 4; spec "prose d2" "$PROSE" --spec-draft-n-max 2) ;;
pfK)
  # prefill kernel microbenchmark (a64fx/bench/sdot_q4.c): correctness, then per-core and per-node TOPS of the new RTxTK kernels      expected ~5 min
  # kern ids: 8 = current 1x8 prefill kernel, 88 = g-outer 1x8, 308 = 3 tiles x 8 tokens, 212 = 2x12, 116 = 1x16, 208 = 2x8, 406 = 4x6
  CB=/tmp/sdq-$$; clang -O3 -mcpu=a64fx -msve-vector-bits=512 -pthread a64fx/bench/sdot_q4.c -o $CB -lm || { echo "pfK BUILD FAILED"; exit 1; }
  $CB --check | grep -E "FAIL|kern=(308|212|116|208|406)"
  H="M,K,T,threads,copies,kern,barrier,us_min,us_med,GBps,TOPS"
  echo "== one core, weights in L2 (M=192 K=2048 T=480): kernel rate against 0.5115 TOPS per core"; echo $H
  for k in 8 88 308 212 116 208 406; do $CB 192 2048 480 1 1 10 $k flat | tail -n 1; done
  echo "== one core, expert-like (M=1024 K=2048, T=48 and T=96 tokens per expert)"; echo $H
  for T in 48 96; do for k in 8 308 212 116 208; do $CB 1024 2048 $T 1 1 10 $k flat | tail -n 1; done; done
  echo "== node, 48 threads (M=12288 K=2048 T=480)"; echo $H
  for k in 8 88 308 212 116 208 406; do $CB 12288 2048 480 48 2 10 $k flat | tail -n 1; done
  echo "== node, K-chunk PF_KC (32-blocks per L1 chunk; 0 = whole K) for 308 and 212"; echo "KC,$H"
  for kc in 4 8 16 32 0; do for k in 308 212; do echo "$kc,$(PF_KC=$kc $CB 12288 2048 480 48 2 10 $k flat | tail -n 1)"; done; done
  echo "== node, 4096x2048 T=480 and 12 threads on one CMG"; echo $H
  for k in 8 308 212; do $CB 4096 2048 480 48 2 10 $k flat | tail -n 1; $CB 3072 2048 480 12 2 10 $k flat | tail -n 1; done
  rm -f $CB ;;
pfP)
  # where prefill time goes now (op profile of pp512 at HEAD), and prefill throughput against ubatch size          expected ~9 min
  timeout -s KILL 300 $BENCH -p 64 -n 0 -r 1 > /dev/null 2>&1
  echo "== profile pp512 (last cumulative block)"
  GGML_OP_PROF=2 GGML_OP_PROF_SKIP=1 timeout -s KILL 400 $BENCH -p 512 -n 0 -r 3 2>&1 >/dev/null | awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++){ if(L[j]=="") continue; if(j<=45 || L[j] ~ /roofline|category|TOTAL/) print L[j]}}'
  echo "== pp2048 against ubatch (tokens per expert ~ ub/32); MemAvailable before: $(awk '/MemAvailable/{print int($2/1048576)" GiB"}' /proc/meminfo)"
  timeout -s KILL 900 $BENCH -p 2048 -n 0 -b 2048 -ub 512,1024,2048 -r 2 2>&1 | grep -E "pp2048|error|failed|alloc" | sed 's/|  *//g' | cut -c1-160
  echo "== pp512 against ubatch 128/256/512"
  timeout -s KILL 600 $BENCH -p 512 -n 0 -ub 128,256,512 -r 2 2>&1 | grep -E "pp512|error|failed" | sed 's/|  *//g' | cut -c1-160 ;;
*) echo "PART must be one of test hwb hwb2 yield next defA sweep trace2 bar pairA pairB dpair dprof armA armB armC armD specN specO" ;;
esac
echo "== done"
