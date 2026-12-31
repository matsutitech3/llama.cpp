# Production configurations on A64FX (FX700, 32 GB a node), with and without L40S for the prompts

(The launcher and profiles are on the branch a64fx-pipe, folder a64fx/serve.)

State of 2026-12-31. Target: 30 - 50 tokens a second for each user, windows of about 250k tokens (249088). `a64fx/serve/submit.sh NAME [HOURS]` starts one; without a name it lists them.
The settings are in `profiles.sh`. The measurements were made with the loop's test jobs at these or nearly these settings; **the launcher itself is first run by p110 / a023**, and nothing here has run for days yet.

Speeds: tok/s for each user. "Full" = every user behind ~230 - 240k tokens. A dash: not measured.

## Without a GPU
| name | nodes | users, window | short context, 1 / 2 / 4 users | behind 240k, 1 user | reading a prompt, tok/s |
|---|---|---|---|---|---|
| qwen4-1-solo | 1 | 1 x 249k | 95 | 62 | 431 (131k - 240k) |
| qwen4-1 | 1 | 4 share 196k | 95 / 63 / 42 | - | 588 (120k) |
| qwen4-4-solo | 4 | 2 x 249k | 124 / 74 - 78, MTP | - (110 at 32k) | 1,600 (250k) |
| qwen4-4 | 4 | 4 x 249k, or 8 share them | 86 / 83 / 65, 8 users 40 | 4 users with 256k each: 53 | 1,600 (250k) |
| muse-1 | 1 | 1 x 249k | 37 | **17** | 32 (131k - 240k) |
| muse-2 | 2 | 2 x 249k | 44 (8k) | 31 | 61 |
| muse-4 | 4 | 4 x 249k | 64 / 46 / 31 | 44 | 95 |
| inkling-1 | 1 | 1 x 131k | 45 | 32 at 64k, **19** at 240k (bench) | 100 |
| inkling-4 | 4 | 2 x 249k | 54 / 42 / 32 | 33 | 159 |
| mistral-3, mistral-4 | 3, 4 | 2, 4 x 249k | 61 | 38 code, 47 prose | 770 - 990 |
| deepseek-14 | 14 | not settled | 53 (DSpark), 14 users 12 each | - | 990 (32k) |

## With L40S for the prompts (one Crescent Island is taken as two L40S)
| name | nodes + cards | users at 30 tok/s or more | full windows | first token |
|---|---|---|---|---|
| qwen4-gpu | 4 x 1 + 1 | 8 all, 16 91 %, 32 76 % of the answers (very mixed load) | one a node; two: a022 | 1.5 - 4 s up to 16 users |
| muse-4-gpu | 4 + 1 | 2 all, 4 86 - 100 %, 8 67 - 85 % | 4 at 47 | full window ~2 min |
| inkling-4-gpu | 4 + 1 | 2 all, 4 36 % | 2 at 28 - 30 | full window ~90 s and more |
| mistral-4-gpu | 4 + 2 | only one user measured: ~60 | cards tested to 131k | 131k in 47 s |
| DeepSeek | 14 + 8 | none yet: the cards read no faster than the 14 nodes | | |

One card is busy 8 - 20 % of the time in the mixed tests, so it can serve several groups; the router drives one group (muse, inkling) or a list of single nodes (qwen4) today.

## Which one
- Qwen4 is the default model: every window and user count has a setting inside the target. One user: one node. Up to 4 long conversations: `qwen4-4`. Many users with mixed lengths: `qwen4-gpu`, `PROD_NODES=N`, two answers a node.
- MTP is on only in the settings for one or two users. With more it slows Qwen4's pipeline (p107, p108). DFlash-2 is slower than MTP there (105 against 123 for one user).
- Muse and Inkling need four nodes for long windows, and a card for the prompts: 100k new tokens take 11 - 57 minutes without one.
- Muse and Inkling: `249088`, not 262144: the last resort of a slightly smaller window, for memory.

## Open
1. p110 / a023: the launcher from start to stop for every configuration. 2. Users of `qwen4-4-solo` with MTP kept loaded (p109). 3. The router with several four-node groups behind one card. 4. `qwen4-4` behind a card.
5. Mistral with several users, and 249k on its cards. 6. DeepSeek: window, users, drafts for every user (p111), cards that work at the same time. 7. A run of a day or more. 8. LLIO in place of the NVMe on Fugaku.
