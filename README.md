# hpbfs

Distributed breadth-first search with a dense 2-bit hub index, MPI + OpenMP. Written from the published literature only:
no Graph500 implementation source was used. See the header of hpbfs_mpi.cpp. The edge generator is our own, so scores
compare the two modes with each other and are not Graph500 submissions.
