# Provenance

- Written from scratch on 2027-01-03 from the published literature: Buluc & Madduri 2011; Beamer, Asanovic & Patterson 2012 and
  the 2D pull formulation of 2013 (arXiv:1705.04590 is the later chapter); Farhan et al. 2019 (arXiv:1812.02363).
- Exposure to disclose: on 2027-01-02, before the clean-room decision, the public RIKEN-RCCS/Graph500-BFS repository was cloned. What was
  displayed: its README, the file list with line counts, the names and values of the #defines in parameters.h, and about 14 single lines of
  bfs.hpp matched by a search for "top_down_send|alltoall|allgather". No function body was read. The clone was deleted before this code was written.
- Own parts: 2-bit shared-base hub planes, packed parent numbers, staged prefetch scan, exactness argument, generator, validator.
