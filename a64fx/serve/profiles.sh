# Production settings, one name per configuration (PRODUCTION.md says when to use which and what was measured). Sourced by node.sh and gpu.sh:  profile NAME
# NODES A64FX nodes, CARDS L40S (0: none), MODE one|pipe|tp|each (each: NODES servers of their own behind one card), CTX tokens of context in all, USERS conversations at once on a server
G=$HOME/models
profiles() { echo "qwen4-1 qwen4-1-solo qwen4-1-solo-hq qwen4-4 qwen4-4-solo qwen4-gpu muse-1 muse-2 muse-4 muse-4-gpu inkling-1 inkling-4 inkling-4-gpu mistral-3 mistral-4 mistral-4-gpu deepseek-14 flashnext-4 flashnext-8 flashnext-8-many flashnext-tp4 flashnext-tp8 flashnext-2x4"; }
profile() {
  CARDS=0; CUTS=; CUT=; DRAFT=; ARGS=; XENV=; KW='{}'; GMODEL=; GARGS=; GENV=; RENV=; CKPT=4; CRAM=1; KV=--kv-unified; STAGE=; LOAD=mlock
  case $1 in
    qwen4-*)    MODEL=${PROD_MODEL:-$G/Qwen4-35B-A3B-Q4_G64.gguf}; KW='{ "enable_thinking": false }'; UB=256; GMODEL=$G/Qwen4-35B-A3B-Q4_G64-in-Q4_1.gguf; STAGE=all ;;
    muse-*)     MODEL=$G/muse-glimmer15/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; KW='{ "reasoning_effort": "low" }'; UB=1024; GMODEL=${MODEL%.gguf}-in-Q4_1.gguf; DF=$G/muse-glimmer15/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf ;;
    inkling-*)  MODEL=$G/inkling2-mini/Inkling-2-Mini-NVFP4.gguf; KW='{ "reasoning_effort": "low" }'; UB=512; GMODEL=$MODEL ;;
    mistral-*)  MODEL=$G/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf; KW='{ "reasoning_effort": "low" }'; UB=1024; GMODEL=$MODEL; DF=$G/nemochonk/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf ;;
    flashnext-*) MODEL=${PROD_MODEL:-$G/qwen38-fn/Qwen3.8-Flash-Next-NVFP4-00001-of-00002.gguf}; KW='{ "enable_thinking": false }'; UB=512; DF=${PROD_DRAFTER:-$G/qwen38-fn/mtp-Qwen3.8-Flash-Next-Q8_0.gguf}; STAGE=0 ;;   # stage 0 reads the n-gram table from its SSD
    deepseek-*) MODEL=$(ls $G/deepseek41/*-00001-of-00008.gguf 2>/dev/null | head -n 1); UB=256; DF=$G/deepseek41/dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf; STAGE=0,4; LOAD=mmap ;;   # stages 0 and 4 hold the n-gram tables
  esac
  H8=${PROD_MODEL:-$G/Qwen4-35B-A3B-Q4_G64-HQ8.gguf}   # Qwen4 with hyper-connections, attention and embeddings in 8 bits: the same next token as Q8_0 at 91 % of the places instead of 81 % (a029, a030)
  case $1 in
    qwen4-1)       NODES=1; MODE=one;  CTX=${PROD_CTX:-163840}; USERS=4; UB=1024; CRAM=1024; MODEL=$H8 ;;   # up to 4 users who share 164k (196608 with the 1.2 GB smaller Q4_G64 file)
    qwen4-1-solo)  NODES=1; MODE=one;  CTX=${PROD_CTX:-249088}; USERS=1; CKPT=1; MODEL=${PROD_MODEL:-$G/Qwen4-35B-A3B-Q4_G64-HC8.gguf} ;;                        # one user with a full window; only the hyper-connections in 8 bits (87 %): 0.8 GB are left, HQ8 takes 1 GB more (a031)
    qwen4-1-solo-hq) NODES=1; MODE=one; CTX=${PROD_CTX:-221184}; USERS=1; CKPT=1; MODEL=$H8 ;;   # the same with the most accurate file (91 %) and a window 11 % smaller; 0.6 GB are left, read up to 212 k (s053)
    qwen4-4)       NODES=4; MODE=pipe; MODEL=$H8; CTX=996352; USERS=8; UB=1024; CUTS=10,21,32; DRAFT=$G/drafters/ggml-mtp-Qwen4-35B-A3B-Q4_G64.gguf; XENV="GGML_SDOT_X8=1 PIPE_SPEC_W=1" ;;   # 4 full windows, or up to 8 users who share them; MTP for the only user, no cost for more (p112)
    qwen4-4-solo)  NODES=4; MODE=pipe; MODEL=$H8; CTX=498176; USERS=2; UB=1024; CUTS=10,21,32; DRAFT=$G/drafters/ggml-mtp-Qwen4-35B-A3B-Q4_G64.gguf; XENV="GGML_SDOT_X8=1 PIPE_SPEC_W=1" ;;
    qwen4-gpu)     NODES=${PROD_NODES:-4}; MODE=each; CARDS=1; CTX=249088; USERS=2; UB=64; CKPT=1; XENV="GGML_ROWS_CACHE_MB=16 LLAMA_SLOT_CACHE=1"
                   GENV="LLAMA_SLOT_CACHE=1"; GARGS="-c 524288 -np 4 --kv-unified"; RENV="PD_TPS=31 PD_PASS=6.2,4.6,0.025 PD_LONG=0 PD_KB=30" ;;
    muse-1)        NODES=1; MODE=one;  CTX=249088; USERS=1; ARGS="-md $DF --spec-type draft-dflash2 --spec-draft-n-max 11" ;;
    muse-2)        NODES=2; MODE=tp;   CTX=498176; USERS=2 ;;
    muse-4)        NODES=4; MODE=tp;   CTX=996352; USERS=4 ;;
    muse-4-gpu)    NODES=4; MODE=tp;   CARDS=1; CTX=996352; USERS=4; XENV="LLAMA_SLOT_CACHE=1"; GENV="LLAMA_STATE_TP=4 LLAMA_SLOT_CACHE=1"; GARGS="-c 996352 -np 4 --kv-unified"
                   RENV="PD_TPS=34 PD_PASS=10,5.5,0.033 PD_READ=0.0018,0.000036,1,0.02,2200" ;;
    inkling-1)     NODES=1; MODE=one;  CTX=131072; USERS=1 ;;
    inkling-4)     NODES=4; MODE=tp;   CTX=498176; USERS=2 ;;
    inkling-4-gpu) NODES=4; MODE=tp;   CARDS=1; CTX=498176; USERS=2; XENV="LLAMA_SLOT_CACHE=1"; GENV="LLAMA_STATE_TP=4 LLAMA_SLOT_CACHE=1"; GARGS="-c 498176 -np 2 --no-kv-unified"
                   RENV="PD_TPS=31 PD_PASS=13,6.2,0.045 PD_READ=0.003,0.00004,1,0.02,2000 PD_POOL_P=498176" ;;
    mistral-3)     NODES=3; MODE=pipe; CTX=498176; USERS=2; CUTS=16,32; DRAFT=$DF ;;
    mistral-4)     NODES=4; MODE=pipe; CTX=996352; USERS=4; CUTS=11,22,33; DRAFT=$DF ;;
    mistral-4-gpu) NODES=4; MODE=pipe; CARDS=2; CTX=498176; USERS=2; CUTS=11,22,33; DRAFT=$DF; GENV="LLAMA_STATE_CUTS=11,22,33"; GARGS="-c 131072 -np 2 --kv-unified" ;;   # the cards' window: 131072 tested
    deepseek-14)   NODES=14; MODE=pipe; CTX=${PROD_CTX:-131072}; USERS=${PROD_USERS:-8}; XENV="PIPE_SPEC_USERS=4"; CUTS=3,6,9,12,15,18,21,24,27,30,33,36,39; DRAFT=$DF ;;   # p111: 249088 does not start, 131072 in all for 8 users; drafts for up to 4 users pay, not for 8
    flashnext-8)   NODES=8; MODE=pipe; CTX=${PROD_CTX:-498176}; USERS=${PROD_USERS:-16}; CUTS=${PROD_CUTS:-7,13,20,27,34,41,46}; DRAFT=${PROD_DRAFTER:-$(ls $G/qwen38-fn/*DFlash2*.gguf 2>/dev/null | head -n 1)}; DRAFT=${DRAFT:-$DF}
                   XENV="$XENV GGML_SDOT_X8=1 PIPE_SPEC_W=3 PIPE_SPEC_B=7 PIPE_DSPARK_KEEP=2" ;;   # DFlash-2 for the only user: 87 tok/s on code, 56 on prose, 59 behind 248k; 45 / 43 / 29 at 2 / 4 / 8 users (p124)
    flashnext-8-many) NODES=8; MODE=pipe; CTX=${PROD_CTX:-996352}; USERS=${PROD_USERS:-32}; CUTS=${PROD_CUTS:-6,12,18,24,30,37,43}; DRAFT=$DF; XENV="$XENV GGML_SDOT_X8=1 PIPE_SPEC_W=1 PIPE_ALONE=1" ;;   # four full windows: 39 / 38 / 38 / 28 / 20 / 13 tok/s at 1 / 2 / 4 / 8 / 16 / 32 users, 57 for one with MTP (p121, p123, before the one-node expert step)
    flashnext-4)   NODES=4; MODE=pipe; CTX=${PROD_CTX:-249088}; USERS=${PROD_USERS:-4}; CUTS=${PROD_CUTS:-13,26,40}; DRAFT=$DF; XENV="$XENV PIPE_SPEC_W=1" ;;   # Qwen3.8-Flash-Next, 4-bit; MTP for a single user: 54 - 66 tok/s behind 2k .. 240k; DFlash-2 is faster on short code only (80), 32 - 46 behind a context (p124). Without them two full windows fit: PROD_NODRAFT=1 PROD_CTX=498176 PROD_CUTS=12,25,37
    flashnext-tp4|flashnext-tp8) NODES=${1#flashnext-tp}; MODE=tp; CUT=load; STAGE=all; CTX=${PROD_CTX:-249088}; USERS=${PROD_USERS:-4}   # every layer split over the nodes, for speed with few users (p125: first test)
                   [ -n "${PROD_NODRAFT:-}" ] || ARGS="-md $DF --spec-type ${PROD_SPEC:-draft-mtp} --spec-draft-n-max ${PROD_NMAX:-3}" ;;
    flashnext-2x4) NODES=8; MODE=pipe; STAGE=0,1,2,3; CTX=${PROD_CTX:-996352}; USERS=${PROD_USERS:-8}; CUTS=${PROD_CUTS:-24}; XENV="$XENV PIPE_TP=4 PIPE_ALONE=1" ;;   # two stages of 4 nodes that share every layer and work on different users at once; a node holds 1/8 of the weights
    *) echo "unknown configuration '$1'; there are: $(profiles)" >&2; return 1 ;;
  esac
  UB=${PROD_UB:-$UB}
  if [ $MODE = pipe ]; then NODES=${PROD_NODES:-$NODES}; CUTS=${PROD_CUTS:-$CUTS}; CTX=${PROD_CTX:-$CTX}; USERS=${PROD_USERS:-$USERS}; fi
  RENV="PD_MAX=${PROD_MAX:-64} $RENV"; XENV="$XENV ${PROD_XENV:-}"; [ -n "${PROD_NODRAFT:-}" ] && DRAFT=
  [ -s "$MODEL" ] || { echo "model file missing: ${MODEL:-?}" >&2; return 1; }
}

# Reading nodes + writing servers + router (split.sh). RP, RN, RE, RX: the readers' profile, nodes, settings, environment; WP, WN, WG, WE, WX: the same of the writing servers, WG of WN nodes each; RT: the router's.
# PD_RUN: answers at once on a server. PD_PASS=A,B,C: a pass takes A + B x answers + C x thousands of tokens of their contexts, ms; an answer starts only if all there stay at PD_TPS
splits() { echo "qwen4-4-8 flashnext-4-8"; }
split() {
  RX="GGML_SDOT_X8=1"; WX="LLAMA_SLOT_CACHE=1 GGML_ROWS_CACHE_MB=16"; SKW='{ "enable_thinking": false }'
  case $1 in
    qwen4-4-8)     RP=qwen4-4; RN=4; RE="PROD_CTX=747264 PROD_USERS=8"; WP=qwen4-1; WN=1; WG=8   # 32 users, every answer at 30 tok/s or more with at most 4 a node (p167); every user may fill 232k: with 249k only 0.4 GB were left on a node (p169)
                   WE="PROD_MODEL=${SPLIT_MODEL:-$G/Qwen4-35B-A3B-Q4_G64-HC8.gguf} PROD_CTX=${SPLIT_CTX:-237568} PROD_UB=256 PROD_CKPT=1 PROD_CRAM=1"; RT="PD_RUN=4 PD_TPS=30 PD_PASS=7,5.4,0.031 PD_KB=30 PD_SPEED=2700,680,11.8,5,0.3,0.01,0.4" ;;
    flashnext-4-8) RP=flashnext-8; RN=4; RE="PROD_UB=512 PROD_CUTS=12,24,36 PROD_CTX=498176 PROD_USERS=8"; RX="$RX LLAMA_STATE_TP=4"; WP=flashnext-tp4; WN=4; WG=2   # at most 3 a group: 73 - 91 % of the answers at 30 or more (p167, p170). PD_STALL: writers read only the shortest turns themselves, every second of reading stops the other answers
                   WE="PROD_CTX=${SPLIT_CTX:-237568} PROD_USERS=4 PROD_UB=256 PROD_CKPT=1 PROD_CRAM=1"; RT="PD_STALL=0.2 PD_RUN=3 PD_TPS=30 PD_PASS=11.2,5.8,0.032 PD_KB=30 PD_SPEED=1400,380,17,6,1.3,0.06,1.2" ;;
    *) return 1 ;;
  esac
}
