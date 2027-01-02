#pragma once

// Pipeline front end of llama-server (a64fx/autoloop/PIPELINE-PLAN.md, item 4). The same llama-server command line runs on every
// node; the environment makes it a pipeline:
//   PIPE_HOSTS=h0,h1,...  one host per stage    PIPE_CUTS=10,20,31  first layer of stages 1, 2, ...
//   PIPE_STAGE (default SLURM_PROCID)           PIPE_PORT (default 29400)
//   PIPE_STATE_MIB (default 4096): memory for checkpoints and prompt cache states per stage behind the first, oldest dropped
//   PIPE_DSPARK=FILE: a DSpark block drafter on the last stage; while one user is alone, its drafts fill the idle stages (pipe-dspark.h).
//   PIPE_SPEC_W (5) drafts behind the newest token, PIPE_DSPARK_PMIN: cut a block below this confidence
//   LLAMA_CACHE_DISK=DIR, LLAMA_CACHE_DISK_MIB: cached prompts go to DIR on every stage's own node and survive a relaunch with the
//   same cuts on the same nodes; a part that is missing or damaged on one stage means that the prompt is read again
// Tensor parallelism instead: TP_HOSTS=h0,h1,.. and -m FILE-tp0ofE.gguf; every node runs all layers on its share of the weights, node 0's batches, memory operations and states
// are repeated on the others (llama_pipe_link.mirror), drafts (--spec-type, -md) run on node 0 alone. The caches work as in the pipeline
// Stage 0 serves HTTP and samples; the other stages run worker() and follow its batches, memory operations and states
#include <cstdint>
#include <string>
#include <vector>

struct common_params;
struct llama_context;

namespace server_stages {
    bool enabled();                                   // PIPE_HOSTS names more than one stage
    int  in_flight();                                 // batches on the ring at once (PIPE_GROUPS, default the number of stages); 1: wait for each
    bool is_worker();                                 // enabled, and not stage 0
    void configure(common_params & params);           // this stage's layers; turns off what a pipeline cannot do. No-op if not enabled
    bool attach(llama_context * ctx);                 // stage 0: connect the ring, check that all stages agree, take over ctx's decode
    // the other stages write their part of a sequence to FILE.part<stage> on their own disks and, with PD_SEND=<state-send> and PD_TO=host:port, send it there (llama_state_seq_load_file
    // of a server with all layers puts the parts together). key: llama_pipe_state_id of the tokens
    bool export_state(const std::string & file, int seq, uint64_t key);
    // the same without waiting: the stages write their parts when they come to it, behind the batches in flight, and the next prompt can follow at once. -> a number, 0: failed
    int64_t export_begin(const std::string & file, int seq, uint64_t key);
    int  export_result(int64_t id);   // -1: not yet, 0: failed, 1: done (asked once). It arrives with the other answers
    bool export_wait();               // for the oldest one; false: there is none
    // the way back: every stage loads the parts of its layers from FILE, FILE.part1 .. on its own disk; the sender's cuts have to include this pipeline's. PD_TO of the sender lists all nodes
    bool import_state(const std::string & file, int seq);
    void import_begin(const std::string & file, int seq);   // the other nodes start to load; import_end: have they all
    bool import_end(int seq);
    std::string tag();                                // the split, for the fingerprint of cache files; "" if not enabled
    void with_checkpoints(const std::vector<uint64_t> & ids);   // stage 0: the next cached prompt takes these checkpoints along
    void drop_state(uint64_t id);                     // stage 0: the cached prompt with this id is gone
    std::vector<uint64_t> sync_states(const std::vector<uint64_t> & ids);   // stage 0: which of these every stage has; the others are dropped
    int  worker(common_params & params);              // stages 1..: load, connect, follow until stage 0 ends
}
