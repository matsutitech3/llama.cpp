# Production configurations on A64FX (FX700, 32 GB a node), with and without L40S for the prompts

State of 2027-01-02. Target: 30 - 50 tokens a second for each user, windows of about 250k tokens (249088). `a64fx/serve/submit.sh NAME [HOURS]` starts one; without a name it lists them.
The settings are in `profiles.sh`. The measurements were made with the loop's test jobs at these or nearly these settings; the launcher itself ran every configuration but mistral-4-gpu and deepseek-14 from start to stop on 12-31 (p110, a023). Nothing here has run for days yet.

Speeds: tok/s for each user. "Full" = every user behind ~230 - 240k tokens. A dash: not measured.

## Without a GPU
| name | nodes | users, window | short context, 1 / 2 / 4 users | behind 240k, 1 user | reading a prompt, tok/s |
|---|---|---|---|---|---|
| qwen4-1-solo | 1 | 1 x 249k | 91 | 61 | 564 (8k), 413 (120k - 240k) |
| qwen4-1-solo-hq | 1 | 1 x 221k, the most accurate file | 82 | 53 (behind 212k) | 528 (8k), 390 (120k - 212k) |
| qwen4-1 | 1 | 4 share 164k | 82 / 54 / 35 | - | 671 (2k), 687 (32k), 648 (120k) |
| qwen4-4-solo | 4 | 2 x 249k | 116 / 81, MTP (97 - 99 behind 8k - 33k) | - (110 at 32k) | 1,600 (250k) |
| qwen4-4 | 4 | 4 x 249k, or 8 share them | 116 with MTP / 84 / 66, 8 users 44 | 4 users with 256k each: 53 | 1,600 (250k) |
| muse-1 | 1 | 1 x 249k | 49 code, 30 - 33 behind 8k - 33k | **17** | 32 (131k - 240k) |
| muse-2 | 2 | 2 x 249k | 44 / 33 | 31 | 61 |
| muse-4 | 4 | 4 x 249k | 63 / 46 / 30 | 44 | 95 |
| inkling-1 | 1 | 1 x 131k | 43 | 32 at 64k, **19** at 240k (bench) | 100 |
| inkling-4 | 4 | 2 x 249k | 51 / 38 / 29 | 33 | 159 |
| mistral-3, mistral-4 | 3, 4 | 2, 4 x 249k | 42 - 49 / 33 / 32 (a024; 38 at 2 without drafts) | 38 code, 47 prose | 770 - 990 |
| flashnext-4 | 4 | 249k shared by up to 4 (two full windows without drafts) | 70 code, 56 prose with MTP / 44 / 38 (49 / 44 / 36 without) | 60 behind 120k, 54 behind 240k (41 behind 120k without) | 690 - 750 |
| flashnext-8 | 8 | 498k shared by up to 16 | 87 code, 56 prose with DFlash-2 / 45 / 43 / 29 at 1 / 2 / 4 / 8 users | 61 behind 120k, 59 behind 248k | 990 - 1,370 |
| flashnext-8-many | 8 | 996k shared by up to 32 | 57 with MTP / 39 / 38 / 28 at 1 / 2 / 4 / 8 users, 20 at 16, 13 at 32 | 45 behind 248k (31 without) | 740 - 1,440 |
| agnes-1 (no profile yet) | 1 | 1 x 164k | 70 | 59 behind 120k | - |
| deepseek-14 | 14 | 131k shared by up to 8 | 57 / 47 / 27, 8 users 21 (drafts for up to 4 users) | 55 behind 120k | 813 (120k) - 1,008 |

## Nodes that read and nodes that write (test parts of the loop, no launcher profiles yet; 2027-01-01 and 02)
One group of nodes reads every prompt as a pipeline and hands the finished state to the nodes that write; a router (`a64fx/tools/pd-router.py`) stands in front. Loading a state: 2.3 s behind 120k tokens, 4.7 s behind 240k.
| model | readers + writers | reading a prompt at 2k / 32k / 120k / 240k | writing, one user, at the same depths |
|---|---|---|---|
| Flash-Next | 8 + 4 (every layer split over 4 nodes) | 1,280 / 2,896 / 2,964 / 2,667 | 61 / 60 / 52 / 44; with MTP and a 131k window 68 code, 65 prose |
| Qwen4 | 4 + single nodes | 1,807 / 2,735 / 2,725 / 2,449 | 79 at 32k, 70 at 120k; first token behind 120k after 38 s |
| Mistral | 8 readers, `GGML_SDOT_X8=1` | 1,884 / 2,376 / 2,403 / 2,264 | writers not measured |

`GGML_SDOT_X8=3` (experts as bytes) reads faster from 8k on, but needs about 6.5 GB more a node and writes a third slower: for nodes that only read.
The router's cost-based choice (`PD_AUTO=1`) gained 7 - 12 % on total speed with Flash-Next and nothing certain with Qwen4: optional.

### Every user at 30 tok/s or more: a limit on the answers at once (p167, 2027-01-02)
`submit.sh qwen4-4-8` and `submit.sh flashnext-4-8` (12 nodes each, `split.sh`). The router lets a writing server have only as many answers at once as stay fast enough; the others wait with a sign of life, and beyond `PROD_MAX` (64) requests get status 429. Chats with prompts of a few thousand tokens:

| model, writers | limit | users | answers at 30 tok/s or more | median / slowest | first token, median / 95 % |
|---|---|---|---|---|---|
| Qwen4, 8 x 1 node | 4 a node | 16 | 100 % | 79 / 47 | 3.6 / 14 s |
| | | 24 | 99 % | 61 / 29.8 | 2.5 / 23 s |
| | | 32 | 100 % | 62 / 39 | 2.1 / 27 s |
| Flash-Next, 2 x 4 nodes | 3 a group | 8 | 78 % | 37 / 21 | 4 / 17 s |
| | | 16 | 91 % | 33 / 13 | 14 / 43 s |
| | | 24 | 83 % | 33 / 26 | 24 / 115 s |
| | 4 a group | 16 | 43 % | 29 / 9 | 9 / 53 s |

Measured with windows of 164k (Qwen4) and 131k (Flash-Next) and no conversation beyond 42k tokens.

With windows of 249k on every writing server and idle conversations on the SSD (the launcher, p169 and p170):

| 12 nodes | load | answers at 30 tok/s or more | median / slowest | first token, median / 95 % |
|---|---|---|---|---|
| qwen4-4-8 | 32 chat users | 99 % | 63 / 28 | 2.2 / 27 s |
| | 8 users, each behind 226k - 234k tokens, writing at the same time | 100 % | 66 / 64 | reading 8 such prompts: median 430 s, the last after 725 s; next turn 4 - 44 s |
| | 12 users, conversations of 110k on average | 100 % | 75 / 66 | 2.1 / 321 s |
| flashnext-4-8 | 12 chat users | 80 % | 33 / 24 | 6.9 / 58 s |
| | 16 chat users | 73 % | 34 / 11 | 8.8 / 78 s |
| | 2 users, each behind 226k - 234k tokens | 100 % | 49 / 47 | 407 s for the slower one; next turn 3.8 s |
| | 4 users, conversations of 110k on average | 100 % | 54 / 53 | 163 / 360 s |

Only 0.4 - 1.2 GB (Qwen4) and 0.1 - 0.7 GB (Flash-Next) were left on most writing nodes: too little for production. The profiles now have windows of 237,568 tokens, and Flash-Next 4 places a group instead of 8 (not measured yet).

### Writers in two halves (flashnext-2x4, s059 and p168): for long windows, not for more users
Eight nodes as two stages of four that work on different users at once. A node holds 1/8 of the weights, so the 8 nodes have one window of 996k with 4.4 - 6.3 GB left on a node. Reading is exact: 200 of 200 places the same, KL divergence 0.0000.

| answers at once | two halves (8 nodes) | two groups of 4 (8 nodes) |
|---|---|---|
| 1 | 54 - 64 | 64 - 67 |
| 2 | 51 - 58 | 64 - 67 |
| 4 | 36 - 41 | 49 |
| 8 | 25 | 33 |

In tok/s for each (the groups: one group measured, the answers shared evenly). Under the chats of p167 only 4 - 26 % of the answers reach 30 tok/s, against 78 - 91 % with two groups. Behind about 90k tokens: 4 users all at 40 or more, 8 users 91 % at 30 or more.

## Many short conversations on one pipeline: flashnext-8-many, 32 users
130 - 167 tok/s in all with prompts of 2,000 and answers of 400 tokens on average (p155 - p164; the same setting varies by about 15 % between runs), 6 - 7 tok/s for each user: far below the target. Up to about 4 users a pipeline of 8 nodes stay inside it.
No setting tried so far changes the total: prompts mixed or in batches of their own, more prompts in flight, pieces of 192 or 256 tokens, experts as bytes, table rows read early. Every prompt has batches of its own (`PIPE_ALONE=1`): the first token is then exactly that of the prompt read alone.

## With L40S for the prompts (one Crescent Island is taken as two L40S)
| name | nodes + cards | users at 30 tok/s or more | full windows | first token |
|---|---|---|---|---|
| qwen4-gpu | 4 x 1 + 1 | 8 all, 16 98 %, 32 and 64 96 % of the answers (very mixed load, two answers a node, a022) | one a node | median 1.6 / 5 / 15 / 58 s for 8 / 16 / 32 / 64 users |
| muse-4-gpu | 4 + 1 | 2 all, 4 86 - 100 %, 8 67 - 85 % | 4 at 47 | full window ~2 min |
| inkling-4-gpu | 4 + 1 | 2 all, 4 36 % | 2 at 28 - 30 | full window ~90 s and more |
| mistral-4-gpu | 4 + 2 | only one user measured: ~60 | cards tested to 131k | 131k in 47 s |
| DeepSeek | 14 + 8 | none yet: the cards read no faster than the 14 nodes | | |

One card is busy 8 - 20 % of the time in the mixed tests, so it can serve several groups; the router drives one group (muse, inkling) or a list of single nodes (qwen4) today.

## Accuracy of the Qwen4 files (against Q8_0; a025 - a030, s051, s052)
| File | same next token (2 x 4096) | KL divergence | size | used by |
|---|---|---|---|---|
| Q4_G64-HQ8: hyper-connections, attention and embeddings in Q8_0 | 91.1 % | 0.062 | 33.2 GB | qwen4-1, qwen4-1-solo-hq, qwen4-4, qwen4-4-solo |
| Q4_G64-HC8: only the hyper-connections in Q8_0 | 87.4 % | - | 32.1 GB | qwen4-1-solo |
| Q4_G64 | 80.7 % | 0.282 | 32.0 GB | qwen4-gpu (the card's file is not converted yet) |

What it costs, tok/s for each user on code (Q4_G64 -> HQ8): one node 93 -> 82, 57 -> 54, 37 -> 35 at 1, 2, 4 users, reading 715 -> 622; four nodes 124 -> 111, 81 -> 73, 61 -> 57, 40 -> 40 at 1, 2, 4, 8 users (MTP for the only one), reading 1,640 -> 1,520.
One node: 163,840 tokens of context instead of 196,608. The old file: PROD_MODEL=~/models/Qwen4-35B-A3B-Q4_G64.gguf PROD_CTX=196608. The fused nodes take 8-bit weights since b0933b7a3; without them the file is slower.

## Accuracy of the kernels and of batches with several users
| what | same best token | KL divergence |
|---|---|---|
| Mistral, reading kernels for dense matrices as bytes (`GGML_SDOT_X8=1`) against the older ones | 99 % of 200 | 0.003 (0.002 between two piece sizes of the same kernels) |
| Flash-Next on 8 nodes, 16 answers at once against the same alone | 60 of 60 | 0.0006 |
| Qwen4 on one node, 4 at once against alone | 44 of 47 | 0.018 |

Builds between 2027-01-02 00:42 and commit 1439e249b mixed the rows of different users in pipelines: do not use them for more than one user.

## Which one
- Qwen4 is the default model: every window and user count has a setting inside the target. One user: one node. Up to 4 long conversations: `qwen4-4`. Many users with mixed lengths: `qwen4-gpu`, `PROD_NODES=N`, two answers a node.
- MTP is loaded in every Qwen4 pipeline setting and drafts for the only user (116 code, 100 prose, against 85); with more users it stays quiet and costs nothing (p112). Drafts for 2 or 3 users at once lose. DFlash-2 is slower than MTP there (105 against 123 for one user).
- Muse and Inkling need four nodes for long windows, and a card for the prompts: 100k new tokens take 11 - 57 minutes without one.
- Muse and Inkling: `249088`, not 262144: the last resort of a slightly smaller window, for memory.

## Open
1. The launcher with mistral-4-gpu and deepseek-14 (p111). 2. Qwen3.8-Flash-Next with every layer split over 4 or 8 nodes (flashnext-tp4, flashnext-tp8; p125). One answer of muse-4-gpu ran at 12 tok/s in place of 62 (a023): cause unknown. 3. The router with several four-node groups behind one card. 4. `qwen4-4` behind a card.
5. Mistral: 38 / 22 / 13 tok/s for each of 1 / 4 / 8 users on 4 nodes without drafts (s058); 249k on its cards. 6. DeepSeek: window, users, drafts for every user (p111), cards that work at the same time. 7. A run of a day or more; single pauses of 13 - 17 s seen twice under load (p164, s058). 8. LLIO in place of the NVMe on Fugaku.
