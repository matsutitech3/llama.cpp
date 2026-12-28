# Qwen4-35B-A3B service on Fugaku: recipe (draft, 2026-12-22)

Measured on FX700 (A64FX 48 cores, 32 GB HBM, InfiniBand HDR100); Fugaku numbers are projections where marked.

## Layout per BoB (16 nodes)

- 1 node: PLE table server. `ple-server MODEL O0 LEN PORT` loads the 10.73 GiB per-layer-embedding range into its HBM
  (4.2-5.1 s from Lustre on FX700), registers it once, then serves one-sided RDMA reads; no CPU per request.
  FX700 verbs version now; on Fugaku a uTofu backend with the same entry points (ggml-rows-remote.c) is needed.
- 15 nodes: llama-server, `GGML_ROWS_REMOTE=<server>:<port>`; no PLE copy in RAM or on disk on these nodes, so their memory
  stays for weights (~20 GB) and context (~24 KiB per token).

Why not LLIO: emulated per-node read rates of the SIO NVMe (1.8k-29k 4-KiB reads/s at 4-16 nodes per SIO) cut prefill to
106-705 tok/s and decode to 54-96 tok/s; row caching and early issue cannot fix a rate limit (dsYU/dsYW/dsYX/dsYY). RDMA reads
from DRAM: 6 us per row (QD1), 1.16 M reads/s per thread; prefill and decode equal to or above node-local NVMe (dsZB).

## Per node

- `a64fx/jobs/serve.sh` (sbatch): 4 slots (`--parallel 4`), 64k context shared (16k per slot), continuous batching,
  48 threads, FA on, lazy PLE. With 4 concurrent requests (1k-3k token prompts, 256 generated): 51.2 generated / 473.9 total
  tok/s per node (1 slot: 45.8 / 426.9); per-request decode 16-28 tok/s while prompts run, 85-88 alone (dsZR).
- Long contexts: sparse prefill attention above 16k (PSPARSE): 570 / 395 / 327 tok/s for a 1k batch at depth 16k / 32k / 64k;
  a 32k-token prompt at 584 tok/s (dsZJ). Single-node maximum context ~384k tokens (allocation; real fill pending, dsZC).

## Measured per-node figures (FX700, one user)

| | tok/s |
|---|---|
| decode, depth 0 | 98-99 |
| decode, depth 8k | 88-89 |
| prefill 4k | 843-854 |
| prefill 8k | 727-772 (RDMA PLE: 772) |
| prefill, 1k at depth 32k | 395 |
| prefill, 120k-token prompt (server, dsZT) | 422 |
| prefill, 337k-token real prompt, one shot (dsZV) | 279 (20.1 min; peak RSS 28.8 GB at -c 409600) |
| decode at depth 120k (dsZT) / 337k (dsZV) | 62.4 / 20.1 (KV cache not locked) |
| decode, KV cache locked (dsZb/dsZc): depth 4k / 32k / 131k / 262k | 89 / 86 / 68 / 54 (11.2 / 11.6 / 14.7 / 18.4 ms per token) |
| prompt-cache restore from SSD, 17k tokens (dsZT) | 0.58 s (vs ~30 s re-prefill) |

## Open items

- uTofu backend for the PLE server (one-sided get), and LLIO-hosted model load times.
- Lock the KV cache too (-lm mlock now sets GGML_MLOCK_BUFFERS=64): unlocked, decode at 131k-262k fell to 138-197 ms per token
  (KV pages evicted, re-faulted on the scattered top-k reads). Capacity with everything locked on 32 GB (q114): 262k runs (29.4 GB peak);
  344k (real fill, dsZe) and 393k (dsZd) are OOM-killed within a minute of locking the KV cache; 327k (dsZf) thrashes (5.2M major
  faults, code pages evicted). Weights 18.83 GB + KV ~24 KiB/token + compute buffers (~2-3 GB at -ub 1024 and n_kv > 300k).
  Raising it: q8_0 K/V (~14 KiB/token, needs the FA kernels to read q8_0) or a smaller -ub at depth.
- Run-to-run bimodality (prefill ~500 vs ~800 tok/s) was swap-out of the anonymous weights (dsZS); fixed by -lm mlock (default).
  On Fugaku: memlock must be unlimited for the job (check ulimit -l in the job script) or mlock fails.
- Two-node pipeline (RPC) crashes on the model's GGML_OP_CUSTOM nodes; not needed for the 1-node-per-4-users layout.
- Fugaku projection: 2.0-2.2 GHz vs FX700 1.8-2.0 GHz, same HBM; compute-bound phases scale with clock (assumption).

## Serving default after q117 (2026-12-22)
| config | 15k cold prefill | 120k prompt | decode at 120k | RSS |
|---|---|---|---|---|
| weights locked only, -c 262144 (dsZT) | 604 tok/s | 531 tok/s | 15.8 tok/s | 26.3 GB |
| weights + KV + compute locked, -c 196608 (dsZk) | 674 tok/s | 588 tok/s | 66.4 tok/s | 27.7 GB |
| weights + KV + compute locked, -c 262144 (q116) | OOM-killed on the first request (28.7 GB idle) | | | |
serve.sh now defaults to -c 196608 with GGML_MLOCK_BUFFERS=64. SSD prompt-cache restore 17k tokens: 0.45-0.64 s.
LI-TB indexer (q116): pp4096 at d131k 327 -> 391 tok/s, at d32k 504 -> 529 tok/s, KLD 0.
- q119 dsZn: everything locked at -c 229376 also fits (RSS 28.0-28.1 GB): 120k prompt 580.6 tok/s, decode at 120k 62.0 tok/s,
  short-context decode 61-81 tok/s (vs 75-87 at 196608). Default stays 196608 (headroom); CTX=229376 is the measured maximum.

## Muse Glimmer 1.5 on several nodes with its drafter (2026-12-28)

`PIPE_DSPARK=dflash-Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf`; drafts in flight (nodes - 1) and block length (7) are the defaults. The last node also drafts, so it gets fewer of the 52 layers:

| Nodes | PIPE_CUTS | all code tok/s | edit | prose | 32k prompt |
|---|---|---|---|---|---|
| 2 | 28 | 46 | 54 | 39 | not measured (26: 113 s) |
| 3 | 18,36 | 51 | 69 | 42 | 84 s |
| 4 | 14,28,42 | 58 | 80 | 47 | 70 s |
| 4, only long prompts and short answers | 13,26,39 | 52 | 73 | 42 | 65 s |
| 4, chat with short new parts | 15,30,44 | 61 | 81 | 50 | 72 s |

## Prompts on one node, answers on another (2026-12-28)

Two ordinary servers (Qwen4 on one node each) and `a64fx/tools/pd-router.py` on the prefill node as the one address for clients. New parts under `PD_MIN` (1024) tokens go straight to the decode server.

    export PD_KEY=... PD_SEND=$B/state-send                    # the key of both servers and of the clients
    llama-server ... -np 2 --kv-unified --slot-save-path $L/   # on both nodes; key in LLAMA_API_KEY
    state-send recv 18095 $L PREFILL_NODE                      # on the decode node
    pd-router.py 0.0.0.0:18092 http://PREFILL_NODE:18091 http://DECODE_NODE:18091 DECODE_NODE 18095 $L   # on the prefill node

`$L` on the nodes' own disk. State: 0.25 GB at 2k, 1.0 GB at 32k, 1.9 GB at 64k tokens.

### Several nodes for the prompts

The prefill side can be a pipeline (Qwen4 and Muse): its nodes also get `PD_SEND=$B/state-send PD_TO=DECODE_NODE:18095` and the same `--slot-save-path`; `state-send recv` lists all of them; the router runs on the
pipeline's first node and is started as before. First token on 4 + 1 nodes against one: Qwen4 5.5 / 14 s at 8k, 17 / 58 at 32k, 33 / 117 at 64k; Muse 14 / 37 at 8k, 62 / 207 at 32k.

## Which layout for many users (Qwen4, windows of 256k, 2026-12-28)

| Eight nodes | answers in all, 8 / 32 / 64 users | follow-up waits, 32 / 64 users | full 256k prompt | memory left on the fullest node |
|---|---|---|---|---|
| 4 read, 4 single nodes answer (`D_URL` list, piC) | 144 / 180 / 166 tok/s | 2.3 / 1.8 s | 152 s | 0.0 GB: not safe yet |
| 4 read, 4 answer as one pipeline (pdY) | 108 / 145 / 139 | 1.2 / 1.2 s | 149 s | 7 GB |
| 8 single nodes, 2 answers each (pdK, p081) | 109 / 144 / 141 | 15 / 95 s | 802 s | 0.1 GB |
| 6 read, 2 answer as one (pdW) | 95 / 117 / 116 | 25 / 74 s | 111 s | 0.6 GB |

The cuts of the reading side have to include those of the answering side.

## Answering nodes with windows of 256k: memory (2026-12-29)
One node that answers with a 262144-token window (-ub 64, 2 - 3 answers at once, context cache on SSD) starts with less than 1 GB available. Settings that keep it out of trouble, no speed lost (s021):

| Setting | start -> after 8 users, GB available |
|---|---|
| row cache 256 MB (the default of the CPU backend) | 0.89 -> 0.24 |
| GGML_ROWS_CACHE_MB=64 | 0.52 -> 0.22 |
| **GGML_ROWS_CACHE_MB=16** (used now) | 0.70 -> 0.51 |
| 64 and `-c 249088` | 0.93 -> 0.62 |

Always MALLOC_ARENA_MAX=2. Last resort for production: `-c 249088` (5% less window, 0.31 GB more; 24.4 kB per token).
