#pragma once

// Pipeline front end of llama-server (a64fx/autoloop/PIPELINE-PLAN.md, item 4). The same llama-server command line runs on every
// node; the environment makes it a pipeline:
//   PIPE_HOSTS=h0,h1,...  one host per stage    PIPE_CUTS=10,20,31  first layer of stages 1, 2, ...
//   PIPE_STAGE (default SLURM_PROCID)           PIPE_PORT (default 29400)
//   PIPE_STATE_MIB (default 4096): memory for checkpoints and prompt cache states per stage behind the first, oldest dropped
// Stage 0 serves HTTP and samples; the other stages run worker() and follow its batches, memory operations and states
struct common_params;
struct llama_context;

namespace server_stages {
    bool enabled();                                   // PIPE_HOSTS names more than one stage
    int  in_flight();                                 // batches on the ring at once (PIPE_GROUPS, default the number of stages); 1: wait for each
    bool is_worker();                                 // enabled, and not stage 0
    void configure(common_params & params);           // this stage's layers; turns off what a pipeline cannot do. No-op if not enabled
    bool attach(llama_context * ctx);                 // stage 0: connect the ring, check that all stages agree, take over ctx's decode
    int  worker(common_params & params);              // stages 1..: load, connect, follow until stage 0 ends
}
