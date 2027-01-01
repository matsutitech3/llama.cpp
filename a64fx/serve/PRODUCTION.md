# Production configurations on A64FX (FX700, 32 GB a node), with and without L40S for the prompts

(The launcher and profiles are on the branch a64fx-pipe, folder a64fx/serve.)

State of 2026-12-31. Target: 30 - 50 tokens a second for each user, windows of about 250k tokens (249088). `a64fx/serve/submit.sh NAME [HOURS]` starts one; without a name it lists them.
The settings are in `profiles.sh`. The measurements were made with the loop's test jobs at these or nearly these settings; the launcher itself ran every configuration but mistral-4-gpu and deepseek-14 from start to stop on 12-31 (p110, a023). Nothing here has run for days yet.

Speeds: tok/s for each user. "Full" = every user behind ~230 - 240k tokens. A dash: not measured.

## Without a GPU
| name | nodes | users, window | short context, 1 / 2 / 4 users | behind 240k, 1 user | reading a prompt, tok/s |
|---|---|---|---|---|---|
| qwen4-1-solo | 1 | 1 x 249k | 91 | 61 | 564 (8k), 413 (120k - 240k) |
| qwen4-1-solo-hq | 1 | 1 x 221k, the most accurate file | 82 | 53 (behind 212k) | 528 (8k), 390 (120k - 212k) |
| qwen4-1 | 1 | 4 share 164k | 82 / 54 / 35 | - | 588 (120k) |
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
| deepseek-14 | 14 | 131k shared by up to 8 | 57 / 47 / 27, 8 users 21 (drafts for up to 4 users) | 55 behind 120k | 813 (120k) - 1,008 |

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

## Which one
- Qwen4 is the default model: every window and user count has a setting inside the target. One user: one node. Up to 4 long conversations: `qwen4-4`. Many users with mixed lengths: `qwen4-gpu`, `PROD_NODES=N`, two answers a node.
- MTP is loaded in every Qwen4 pipeline setting and drafts for the only user (116 code, 100 prose, against 85); with more users it stays quiet and costs nothing (p112). Drafts for 2 or 3 users at once lose. DFlash-2 is slower than MTP there (105 against 123 for one user).
- Muse and Inkling need four nodes for long windows, and a card for the prompts: 100k new tokens take 11 - 57 minutes without one.
- Muse and Inkling: `249088`, not 262144: the last resort of a slightly smaller window, for memory.

## Open
1. The launcher with mistral-4-gpu and deepseek-14 (p111). 2. Qwen3.8-Flash-Next with every layer split over 4 or 8 nodes (flashnext-tp4, flashnext-tp8; p125). One answer of muse-4-gpu ran at 12 tok/s in place of 62 (a023): cause unknown. 3. The router with several four-node groups behind one card. 4. `qwen4-4` behind a card.
5. Mistral with several users, and 249k on its cards. 6. DeepSeek: window, users, drafts for every user (p111), cards that work at the same time. 7. A run of a day or more. 8. LLIO in place of the NVMe on Fugaku.
