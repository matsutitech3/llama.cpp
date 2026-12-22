# Maintainer tools

These are the tools the authors used to develop and validate the build. They are published for reproducibility, not as an end-user feature.
Several defaults point at the authors' folders (`C:\llama-dev`, `C:\llama`) and at a private KLD corpus; pass `-Bin`, `-Model` and friends to use your own paths, or edit the `param` block.

| script | what it does |
|---|---|
| `dev-loop.ps1` | runs a queue of benchmark jobs one at a time, unattended, with pause/stop flag files (`OFF`, `STOP`, `STOPNOW`), results in `state.jsonl` |
| `install-loop-task.ps1` | starts the loop at logon as a scheduled task |
| `srv-bench.ps1` | starts a server with a preset (`prod`, `np1`, `c32k`, `nosamp`, `prio`, `bs`, `poll`) and measures prefill and decode through the HTTP API |
| `srv-cache.ps1` | prompt-cache test against a running server (3 chat patterns, about 5 minutes) |
| `soak.ps1` | 160 unique 2K-token prompts over 4 slots with the prompt cache on; samples memory per request; must finish with the server alive (about 20 minutes) |
| `tgd.ps1` | decode speed at a given depth (`llama-bench tg`) |
| `profub.ps1` | OpenCL kernel timing of a prefill (needs the profiling build, `-DGGML_OPENCL_PROFILING=ON`) |
| `prompts/corpus-public.txt` | a public text corpus (the repo's own docs) for the soak and cache tests. KLD numbers on this corpus are not comparable with the numbers in RESULTS.md, which used a private corpus. |

Rules the authors followed: benchmarks run one at a time, never in parallel; A/B pairs are interleaved; a change needs KLD <= base x 1.15 + 5e-4 and +1.5% end to end.
