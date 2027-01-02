// hpbfs_mpi: clean-room distributed BFS in the style of Graph500, MPI + OpenMP, C++17.
//   mpicxx -O3 -fopenmp hpbfs_mpi.cpp -o hpbfs
//   mpirun -n P ./hpbfs SCALE L ROOTS R C GAMMA_BASE GAMMA_HUB [SEED] [VALIDATE]
// Two searches share ALL communication code and the same graph, so their difference is the algorithm:
//   base : level-synchronous direction-switching BFS, 1D push, 2D pull with rotating unfinished sets
//   hub  : broadcast of one index row, local 2-bit min-plus scan, then the same search bounded by UB(v)
// Sources used: the published papers of Buluc & Madduri 2011, Beamer et al. 2012/2013 (pull, 2D pull), Farhan et al.
// 2019 (landmark bound + bounded search). No Graph500 implementation source was used to write it.
// The edge generator is our own Kronecker sampler (A,B,C,D = .57,.19,.19,.05, edge factor 16), NOT the official
// Graph500 generator, so scores are for comparison between the two modes and are not submittable.
#include <mpi.h>
#include <omp.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>
using std::vector; using std::min; using std::max;
typedef uint8_t u8; typedef uint32_t u32; typedef uint64_t u64; typedef int64_t i64;
static const u32 NIL = ~0u;
static int P, me, R, C, myr, myc; static MPI_Comm W = MPI_COMM_WORLD, rowc, colc;
static double now() { return MPI_Wtime(); }
static void die(const char *m) { fprintf(stderr, "rank %d: %s\n", me, m); MPI_Abort(W, 1); }
static inline u64 mix(u64 &x) { u64 z = (x += 0x9E3779B97F4A7C15ULL); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31); }
static u64 gsum(u64 x) { u64 y; MPI_Allreduce(&x, &y, 1, MPI_UINT64_T, MPI_SUM, W); return y; }
static u64 gmax(u64 x) { u64 y; MPI_Allreduce(&x, &y, 1, MPI_UINT64_T, MPI_MAX, W); return y; }
template <class T> static MPI_Datatype mt() { return sizeof(T) == 8 ? MPI_UINT64_T : sizeof(T) == 4 ? MPI_UINT32_T : MPI_UINT8_T; }
template <class T> static void a2a(const vector<T> &s, const vector<int> &sc, vector<T> &r, vector<int> &rc, MPI_Comm c) {
  int n; MPI_Comm_size(c, &n); rc.resize(n); MPI_Alltoall(sc.data(), 1, MPI_INT, rc.data(), 1, MPI_INT, c);
  vector<int> sd(n), rd(n); i64 a = 0, b = 0; for (int i = 0; i < n; i++) { sd[i] = a; rd[i] = b; a += sc[i]; b += rc[i]; if (a > INT32_MAX || b > INT32_MAX) die("message too large"); }
  r.resize(b); MPI_Alltoallv(s.data(), sc.data(), sd.data(), mt<T>(), r.data(), rc.data(), rd.data(), mt<T>(), c); }

// ------------------------------------------------------------------ graph
struct Graph {
  int S; u64 n; int b; u32 mask;          // vertex id = owner << b | local rank; local ranks sorted by degree
  u32 nl, nnl, nb; u64 NNL;               // non-isolated, non-leaf (degree>=2), bitmap length per rank, global non-leaf count
  vector<u64> o0; vector<u32> a0; vector<u32> selfl;  // all input tuples, duplicates kept: used only for validation and leaves
  vector<u64> o1; vector<u32> a1;         // owner-held adjacency, no duplicates, no leaf targets, high degree first
  vector<u64> o2; vector<u32> a2;         // 2D block by destination row: row = c(v)*nb+lr(v), col = r(u)*nb+lr(u)
  vector<u64> has2;                       // rows of the block that are not empty
  vector<u32> lrank, deg; u64 mult;       // original local slot -> local rank
  int owner(u32 v) const { return v >> b; } u32 lr(u32 v) const { return v & mask; } u32 id(u32 l) const { return (u32)me << b | l; }
  u32 d1(u32 v) const { return o1[v + 1] - o1[v]; }
  u64 scramble(u64 x) const { u64 m = n - 1; for (int i = 0; i < 3; i++) { x = (x * mult + 0x9E3779B9u) & m; x ^= x >> (S / 2 + 1); } return x; }
  void build(int S_, u64 seed) {
    S = S_; n = 1ull << S; mult = 0x5851F42D4C957F2DULL | 1; u64 m = 16 * n, e0 = m / P * me + min<u64>(m % P, me), e1 = m / P * (me + 1) + min<u64>(m % P, me + 1), ne = e1 - e0;
    vector<u64> ed(ne); // u<<32|v, scrambled original ids
    #pragma omp parallel for schedule(static)
    for (u64 i = 0; i < ne; i++) { u64 e = e0 + i, x = seed * 1000003ULL + e * 7919ULL; x = mix(x) ^ e; u64 p = 0, q = 0;
      for (int k = 0; k < S; k++) { double r = (mix(x) >> 11) * 0x1.0p-53; p = p << 1 | (r >= .76); q = q << 1 | ((r >= .57 && r < .76) || r >= .95); }
      ed[i] = scramble(p) << 32 | scramble(q); }
    u64 slots = (n + P - 1) / P; selfl.assign(slots, 0);
    vector<int> sc(P, 0), rc; for (u64 x : ed) { u32 p = x >> 32, q = (u32)x; if (p == q) { sc[p % P]++; } else { sc[p % P]++; sc[q % P]++; } }
    vector<u64> sb; { vector<i64> d(P + 1, 0); for (int i = 0; i < P; i++) d[i + 1] = d[i] + sc[i]; sb.resize(d[P]);
      for (u64 x : ed) { u32 p = x >> 32, q = (u32)x; sb[d[p % P]++] = x; if (p != q) sb[d[q % P]++] = (u64)q << 32 | p; } }
    vector<u64>().swap(ed); vector<u64> rb; a2a(sb, sc, rb, rc, W); vector<u64>().swap(sb);
    vector<u64> o(slots + 1, 0); for (u64 x : rb) { u32 p = x >> 32, q = (u32)x; if (p == q) selfl[p / P]++; else o[p / P + 1]++; }
    for (u64 i = 0; i < slots; i++) o[i + 1] += o[i];
    vector<u32> a(o[slots]); { vector<u64> w(o.begin(), o.end() - 1); for (u64 x : rb) { u32 p = x >> 32, q = (u32)x; if (p != q) a[w[p / P]++] = q; } } vector<u64>().swap(rb);
    vector<u32> dd(slots);
    #pragma omp parallel for schedule(dynamic, 1024)
    for (u64 i = 0; i < slots; i++) { std::sort(a.begin() + o[i], a.begin() + o[i + 1]); u32 k = 0; for (u64 j = o[i]; j < o[i + 1]; j++) k += j == o[i] || a[j] != a[j - 1]; dd[i] = k; }
    vector<u32> ord(slots); std::iota(ord.begin(), ord.end(), 0u); std::stable_sort(ord.begin(), ord.end(), [&](u32 x, u32 y) { return dd[x] > dd[y]; });
    nl = nnl = 0; for (u32 x : ord) { nl += dd[x] > 0; nnl += dd[x] > 1; }
    u64 mx = gmax(nl); b = 1; while ((1ull << b) < mx) b++; if (((u64)P << b) > (1ull << 32)) die("ids exceed 32 bits"); mask = (u32)((1ull << b) - 1);
    nb = (gmax(nnl) + 511) / 512 * 512; if (!nb) nb = 512; NNL = gsum(nnl);
    lrank.assign(slots, NIL); deg.resize(nl); for (u32 i = 0; i < nl; i++) { lrank[ord[i]] = i; deg[i] = dd[ord[i]]; }
    // neighbours -> new ids by request and reply
    vector<u32> q(a.size()), ans, back; { vector<i64> d(P + 1, 0); std::fill(sc.begin(), sc.end(), 0); for (u32 x : a) sc[x % P]++; for (int i = 0; i < P; i++) d[i + 1] = d[i] + sc[i]; vector<i64> w = d; for (u32 x : a) q[w[x % P]++] = x / P; }
    a2a(q, sc, ans, rc, W);
    #pragma omp parallel for
    for (u64 i = 0; i < ans.size(); i++) ans[i] = id(lrank[ans[i]]);
    { vector<int> t; a2a(ans, rc, back, t, W); } vector<u32>().swap(ans); vector<u32>().swap(q);
    { vector<i64> w(P + 1, 0); for (int i = 0; i < P; i++) w[i + 1] = w[i] + sc[i]; for (u32 &x : a) x = back[w[x % P]++]; } vector<u32>().swap(back);
    { vector<u32> s2(nl); for (u32 i = 0; i < nl; i++) s2[i] = selfl[ord[i]]; selfl.swap(s2); }
    o0.assign(nl + 1, 0); for (u32 i = 0; i < nl; i++) o0[i + 1] = o0[i] + (o[ord[i] + 1] - o[ord[i]]); a0.resize(o0[nl]);
    #pragma omp parallel for schedule(dynamic, 1024)
    for (u32 i = 0; i < nl; i++) { std::copy(a.begin() + o[ord[i]], a.begin() + o[ord[i] + 1], a0.begin() + o0[i]); std::sort(a0.begin() + o0[i], a0.begin() + o0[i + 1], [&](u32 x, u32 y) { u32 p = lr(x), q = lr(y); return p != q ? p < q : x < y; }); }
    vector<u32>().swap(a); vector<u32> allnnl(P); MPI_Allgather(&nnl, 1, MPI_UINT32_T, allnnl.data(), 1, MPI_UINT32_T, W);
    o1.assign(nnl + 1, 0); auto keep = [&](u64 j, u64 s) { return (j == s || a0[j] != a0[j - 1]) && lr(a0[j]) < allnnl[owner(a0[j])]; };
    #pragma omp parallel for schedule(dynamic, 1024)
    for (u32 i = 0; i < nnl; i++) { u64 k = 0; for (u64 j = o0[i]; j < o0[i + 1]; j++) k += keep(j, o0[i]); o1[i + 1] = k; }
    for (u32 i = 0; i < nnl; i++) o1[i + 1] += o1[i]; a1.resize(o1[nnl]);
    #pragma omp parallel for schedule(dynamic, 1024)
    for (u32 i = 0; i < nnl; i++) { u64 k = o1[i]; for (u64 j = o0[i]; j < o0[i + 1]; j++) if (keep(j, o0[i])) a1[k++] = a0[j]; }
    // 2D block, built inside the grid row
    vector<int> c2(C, 0), rc2; for (u32 x : a1) c2[owner(x) % C]++; vector<u64> s2(a1.size()), r2; { vector<i64> w(C + 1, 0); for (int i = 0; i < C; i++) w[i + 1] = w[i] + c2[i];
      for (u32 v = 0; v < nnl; v++) for (u64 j = o1[v]; j < o1[v + 1]; j++) { u32 x = a1[j]; s2[w[owner(x) % C]++] = ((u64)myc * nb + v) << 32 | ((u64)(owner(x) / C) * nb + lr(x)); } }
    a2a(s2, c2, r2, rc2, rowc); vector<u64>().swap(s2); u64 rows = (u64)C * nb; o2.assign(rows + 1, 0); for (u64 x : r2) o2[(x >> 32) + 1]++; for (u64 i = 0; i < rows; i++) o2[i + 1] += o2[i];
    a2.resize(r2.size()); { vector<u64> w(o2.begin(), o2.end() - 1); for (u64 x : r2) a2[w[x >> 32]++] = (u32)x; } has2.assign(rows / 64, 0); for (u64 i = 0; i < rows; i++) if (o2[i + 1] > o2[i]) has2[i >> 6] |= 1ull << (i & 63); }
};

// ------------------------------------------------------------------ hub index (kernel 1)
struct Index {
  const Graph &g; u32 L, Wd; vector<u32> hubid; vector<u32> hubof; // hubof[local] = hub number or NIL, only for local ranks < nhl
  vector<u8> base; vector<u64> pl; vector<u64> po, pk; vector<u8> w; vector<u8> giantleaf; double t_build; u64 spread = 0;
  Index(const Graph &g, u32 L) : g(g), L(L), Wd(L / 64) { double t0 = now();
    u32 k = min<u32>(L, g.nnl); vector<u64> top(L, 0), all((u64)L * P); for (u32 i = 0; i < k; i++) top[i] = (u64)g.deg[i] << 32 | (u32)~g.id(i);
    MPI_Allgather(top.data(), L, MPI_UINT64_T, all.data(), L, MPI_UINT64_T, W); std::sort(all.begin(), all.end(), std::greater<u64>()); hubid.resize(L); hubof.assign(g.nnl, NIL);
    for (u32 i = 0; i < L; i++) { if (!(all[i] >> 32)) die("fewer vertices than hubs"); hubid[i] = ~(u32)all[i]; if (g.owner(hubid[i]) == me) hubof[g.lr(hubid[i])] = i; }
    u32 n = g.nnl; w.resize(n); po.assign(n + 1, 0); for (u32 v = 0; v < n; v++) { u32 d = g.d1(v); w[v] = d < 2 ? 0 : 32 - __builtin_clz(d - 1); po[v + 1] = po[v] + (u64)w[v] * Wd; }
    pk.assign(po[n], 0); pl.assign((u64)n * Wd * 3, 0); vector<u64> F((u64)P * g.nb), f(g.nb), seen(n); int over = 0;
    for (u32 B = 0; B < Wd; B++) { std::fill(seen.begin(), seen.end(), 0); std::fill(f.begin(), f.end(), 0);
      for (u32 h = B * 64; h < B * 64 + 64; h++) if (g.owner(hubid[h]) == me) { u32 v = g.lr(hubid[h]); f[v] |= 1ull << (h & 63); seen[v] |= 1ull << (h & 63); }
      for (int lev = 1;; lev++) { MPI_Allgather(f.data(), g.nb, MPI_UINT64_T, F.data(), g.nb, MPI_UINT64_T, W); u64 nw = 0;
        #pragma omp parallel for schedule(dynamic, 256) reduction(+ : nw)
        for (u32 v = 0; v < n; v++) { u64 need = ~seen[v], got = 0; u64 s = g.o1[v], e = g.o1[v + 1], *q = pk.data() + po[v] + (u64)B * w[v]; u32 wv = w[v];
          if (need) for (u64 j = s; j < e; j++) { u32 u = g.a1[j]; u64 x = F[(u64)g.owner(u) * g.nb + g.lr(u)] & need; if (!x) continue; got |= x; need &= ~x;
              if (wv) { u64 ix = j - s; for (u64 y = x; y; y &= y - 1) { u32 bit = __builtin_ctzll(y) * wv; q[bit >> 6] |= ix << (bit & 63); if ((bit & 63) + wv > 64) q[(bit >> 6) + 1] |= ix >> (64 - (bit & 63)); } }
              if (!need) break; }
          f[v] = got; seen[v] |= got; if (got) { nw++; u64 *t = &pl[(u64)v * Wd * 3]; if (lev & 1) t[B] |= got; if (lev & 2) t[Wd + B] |= got; if (lev & 4) t[2 * Wd + B] |= got; } }
        if (!gsum(nw)) break; if (lev >= 7) over = 1; }
      if (B == 0) { base.assign(n, 255); for (u32 v = 0; v < n; v++) if (seen[v] & 1) base[v] = 0; } }
    if (gmax(over)) die("hub distance above 7: widen the temporary code");
    // rebase to min distance and squeeze three planes into two, blocks of 8 words: 8 of code 0, then 8 of code 1
    u64 sp = 0; vector<u64> tmp(Wd * 3); u32 blk = (Wd + 7) / 8; stride = blk * 16; vector<u64> np((u64)n * stride, 0);
    #pragma omp parallel for schedule(static) reduction(max : sp)
    for (u32 v = 0; v < n; v++) { if (base[v] == 255) continue; const u64 *t = &pl[(u64)v * Wd * 3]; u32 lo = 8, hi = 0;
      for (u32 d = 0; d < 8; d++) { u64 any = 0; for (u32 k = 0; k < Wd; k++) any |= (d & 1 ? t[k] : ~t[k]) & (d & 2 ? t[Wd + k] : ~t[Wd + k]) & (d & 4 ? t[2 * Wd + k] : ~t[2 * Wd + k]); if (any) { lo = min(lo, d); hi = d; } }
      base[v] = lo; sp = max<u64>(sp, hi - lo); u64 *q = &np[(u64)v * stride];
      for (u32 c = 0; c < 2; c++) { u32 d = lo + c; if (d > 7) continue; for (u32 k = 0; k < Wd; k++) q[k / 8 * 16 + c * 8 + k % 8] = (d & 1 ? t[k] : ~t[k]) & (d & 2 ? t[Wd + k] : ~t[Wd + k]) & (d & 4 ? t[2 * Wd + k] : ~t[2 * Wd + k]); } }
    pl.swap(np); spread = gmax(sp); if (spread > 2) die("2-bit code is not lossless for this graph");
    // leaves: does the only neighbour lie in the giant component?
    vector<u8> gb(g.nb, 0), G8((u64)P * g.nb); for (u32 v = 0; v < n; v++) gb[v] = base[v] != 255; MPI_Allgather(gb.data(), g.nb, MPI_UINT8_T, G8.data(), g.nb, MPI_UINT8_T, W);
    giantleaf.assign(g.nl - n, 0); for (u32 v = n; v < g.nl; v++) { u32 u = g.a0[g.o0[v]]; giantleaf[v - n] = g.lr(u) < g.nb && G8[(u64)g.owner(u) * g.nb + g.lr(u)]; }
    t_build = now() - t0; }
  u32 stride;
  u32 parent(u32 v, u32 h) const { u32 x = 0, wv = w[v]; if (wv) { const u64 *q = pk.data() + po[v] + (u64)(h >> 6) * wv; u32 bit = (h & 63) * wv; u64 y = q[bit >> 6] >> (bit & 63); if ((bit & 63) + wv > 64) y |= q[(bit >> 6) + 1] << (64 - (bit & 63)); x = y & ((1ull << wv) - 1); } return g.a1[g.o1[v] + x]; }
  u32 code(const u64 *q, u32 h) const { u32 k = h >> 6; return q[k / 8 * 16 + k % 8] >> (h & 63) & 1 ? 0 : q[k / 8 * 16 + 8 + k % 8] >> (h & 63) & 1 ? 1 : 2; }
  u64 bytes() const { return pl.size() * 8 + pk.size() * 8 + base.size(); }
};

// ------------------------------------------------------------------ search
enum { T_BCAST, T_SCAN, T_PUSH_LOCAL, T_PUSH_NET, T_EXPAND, T_PULL_LOCAL, T_ROTATE, T_FOLD, T_TODO, T_SYNC, NT };
static const char *TN[NT] = {"row_bcast", "index_scan", "push_local", "push_net", "expand_net", "pull_local", "rotate_net", "fold_net", "unfinished_set", "sync"};
struct Search {
  const Graph &g; const Index &X; vector<u32> par; vector<u8> dist; double T[NT]; u64 Bx[NT]; u64 levels, pulls, found, edges; double gamma;
  vector<u32> fr, nx; vector<u64> todo, tod2, fb, FB; vector<vector<u64>> tl; int nt;
  Search(const Graph &g, const Index &X) : g(g), X(X), par(g.nl), dist(g.nl), todo(g.nb / 64), tod2(g.nb / 64), fb(g.nb / 64), FB((u64)R * g.nb / 64) { nt = omp_get_max_threads(); tl.resize(nt); }
  double lap(int k, double t) { double x = now(); T[k] += x - t; return x; }
  void scan(u32 t) { // index row of t -> UB and parent for every local non-leaf vertex
    double t0 = now(); u32 st = X.stride; vector<u64> S(st + 1); if (g.owner(t) == me) { u32 l = g.lr(t); std::copy(&X.pl[(u64)l * st], &X.pl[(u64)l * st] + st, S.begin()); S[st] = X.base[l]; }
    MPI_Bcast(S.data(), st + 1, MPI_UINT64_T, g.owner(t), W); Bx[T_BCAST] += (st + 1) * 8; t0 = lap(T_BCAST, t0); u32 bs = S[st], blk = st / 16; vector<u64> S2(st / 2, 0); u32 L = X.L;
    for (u32 k = 0; k < X.Wd; k++) S2[k] = ~(S[k / 8 * 16 + k % 8] | S[k / 8 * 16 + 8 + k % 8]); const u64 *s = S.data();
    // rows are handled in groups of GR: stream the planes and pick a hub, then resolve the packed parent
    // number, then the parent id, with prefetches between the stages so that misses overlap
    const u32 GR = 128; const u64 *pk = X.pk.data(); const u32 *a1 = g.a1.data(); i64 ngr = (g.nnl + GR - 1) / GR;
    #pragma omp parallel for schedule(static)
    for (i64 gr = 0; gr < ngr; gr++) { u32 v0 = gr * GR, v1 = min<u32>(g.nnl, v0 + GR), hb[GR]; u64 ad[GR];
     for (u32 v = v0; v < v1; v++) { u32 z = v - v0; hb[z] = NIL; par[v] = NIL; dist[v] = 255; if (X.base[v] == 255) continue; const u64 *q = &X.pl[(u64)v * st];
      if (X.hubof[v] != NIL) { u32 h0 = X.hubof[v], self = bs + X.code(s, h0), best = 255, bh = 0; for (u32 h = 0; h < L; h++) if (h != h0) { u32 y = bs + X.base[v] + X.code(s, h) + X.code(q, h); if (y < best) { best = y; bh = h; if (y == self) break; } }
        dist[v] = self; if (best == self) par[v] = X.parent(v, bh); continue; }
      u32 c = 9, hub = 0;
      for (u32 k = 0; k < blk && c; k++) { const u64 *__restrict A = q + 16 * k, *__restrict a = s + 16 * k, *__restrict c2 = &S2[8 * k]; u64 x0 = 0, x1 = 0, x2 = 0;
        for (u32 i = 0; i < 8; i++) { u64 A0 = A[i], B0 = A[8 + i], a0 = a[i], b0 = a[8 + i], D = ~(A0 | B0); x0 |= A0 & a0; x1 |= (A0 & b0) | (B0 & a0); x2 |= (B0 & b0) | (A0 & c2[i]) | (D & a0); }
        u32 nc = x0 ? 0 : x1 ? 1 : x2 ? 2 : 9; if (nc == 9 && c > 3) { u64 x3 = 0; for (u32 i = 0; i < 8; i++) { u64 A0 = A[i], B0 = A[8 + i]; x3 |= (B0 & c2[i]) | (~(A0 | B0) & a[8 + i]); } nc = x3 ? 3 : 4; }
        if (nc < c) { c = nc; for (u32 i = 0; i < 8; i++) { u64 A0 = A[i], B0 = A[8 + i], a0 = a[i], b0 = a[8 + i], D = ~(A0 | B0);
            u64 y = c == 0 ? A0 & a0 : c == 1 ? (A0 & b0) | (B0 & a0) : c == 2 ? (B0 & b0) | (A0 & c2[i]) | (D & a0) : c == 3 ? (B0 & c2[i]) | (D & b0) : D & c2[i]; if (y) { hub = (8 * k + i) * 64 + __builtin_ctzll(y); break; } } } }
      dist[v] = X.base[v] + bs + c; hb[z] = hub; u32 wv = X.w[v]; ad[z] = X.po[v] + (u64)(hub >> 6) * wv + ((hub & 63) * wv >> 6); if (wv) __builtin_prefetch(pk + ad[z]); }
     for (u32 v = v0; v < v1; v++) { u32 z = v - v0; if (hb[z] == NIL) continue; u32 wv = X.w[v]; u64 x = 0; if (wv) { u32 bit = (hb[z] & 63) * wv & 63; x = pk[ad[z]] >> bit; if (bit + wv > 64) x |= pk[ad[z] + 1] << (64 - bit); x &= (1ull << wv) - 1; } ad[z] = g.o1[v] + x; __builtin_prefetch(a1 + ad[z]); }
     for (u32 v = v0; v < v1; v++) if (hb[v - v0] != NIL) par[v] = a1[ad[v - v0]]; }
    lap(T_SCAN, t0); }
  // one search; hub=false is the conventional algorithm. s is a global id
  void run(u32 s, bool hub, double gam) {
    memset(T, 0, sizeof T); memset(Bx, 0, sizeof Bx); levels = pulls = found = edges = 0; gamma = gam; u32 n = g.nnl; u32 msg[3] = {s, 1, 0}; double t0 = now();
    if (g.owner(s) == me) { u32 l = g.lr(s); msg[0] = l >= n ? g.a0[g.o0[l]] : s; msg[1] = l < n ? X.base[l] != 255 : X.giantleaf[l - n]; msg[2] = l >= n; }
    MPI_Bcast(msg, 3, MPI_UINT32_T, g.owner(s), W); u32 t = msg[0]; bool giant = msg[1]; lap(T_BCAST, t0);
    if (giant && hub) scan(t); else { t0 = now();
      #pragma omp parallel for schedule(static)
      for (u32 v = 0; v < n; v++) { par[v] = NIL; dist[v] = 255; } lap(T_TODO, t0); hub = false; }
    fr.clear(); bool startish = false; if (g.owner(t) == me) { u32 l = g.lr(t); if (l < n) { dist[l] = 0; par[l] = t; startish = hub && X.hubof[l] != NIL; if (!startish) fr.push_back(l); } }
    bool pull = false; u64 sumdeg = 0;
    for (u32 lev = 0;; lev++) { t0 = now(); u64 loc[2] = {fr.size(), 0}, glo[2];
      #pragma omp parallel for reduction(+ : sumdeg)
      for (u64 i = 0; i < fr.size(); i++) sumdeg += g.d1(fr[i]);
      loc[1] = sumdeg; sumdeg = 0; MPI_Allreduce(loc, glo, 2, MPI_UINT64_T, MPI_SUM, W); t0 = lap(T_SYNC, t0); if (!glo[0]) break; levels++; found += glo[0]; edges += glo[1]; pull = glo[1] > gamma * g.NNL; nx.clear();
      if (!pull) push(lev, hub); else { pulls++; pullstep(lev, hub, glo[0]); } fr.swap(nx); }
    t0 = now();
    if (giant) {
      #pragma omp parallel for schedule(static)
      for (u32 v = n; v < g.nl; v++) par[v] = X.giantleaf[v - n] ? g.a0[g.o0[v]] : NIL;
    } else { // tiny component: leaves ask whether their neighbour was reached
      vector<u8> r(g.nb, 0), A((u64)P * g.nb); for (u32 v = 0; v < n; v++) r[v] = par[v] != NIL; MPI_Allgather(r.data(), g.nb, MPI_UINT8_T, A.data(), g.nb, MPI_UINT8_T, W);
      for (u32 v = n; v < g.nl; v++) { u32 u = g.a0[g.o0[v]]; par[v] = (u == t || (g.lr(u) < g.nb && A[(u64)g.owner(u) * g.nb + g.lr(u)])) ? u : NIL; } }
    if (g.owner(t) == me && msg[2]) par[g.lr(t)] = s; if (g.owner(s) == me) par[g.lr(s)] = s; lap(T_TODO, t0); }
  bool claim(u32 v, u32 p, u32 lev, bool hub) { // thread safe
    if (hub && X.hubof[v] != NIL) { if (dist[v] == lev + 1 && par[v] == NIL) par[v] = p; return false; }
    u8 d = __atomic_load_n(&dist[v], __ATOMIC_RELAXED); while (d > lev + 1) if (__atomic_compare_exchange_n(&dist[v], &d, (u8)(lev + 1), false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) { par[v] = p; return true; } return false; }
  void push(u32 lev, bool hub) { double t0 = now(); vector<vector<int>> cnt(nt, vector<int>(P + 1, 0)); vector<int> sc(P, 0), rc; vector<u64> sb, rb; vector<vector<i64>> off(nt, vector<i64>(P)); u64 m = fr.size();
    #pragma omp parallel
    { int k = omp_get_thread_num(); auto &c = cnt[k];
      #pragma omp for schedule(static, 16)
      for (u64 i = 0; i < m; i++) for (u64 j = g.o1[fr[i]]; j < g.o1[fr[i] + 1]; j++) c[g.owner(g.a1[j])]++;
      #pragma omp single
      { i64 a = 0; for (int p = 0; p < P; p++) { for (int q = 0; q < nt; q++) { off[q][p] = a; a += cnt[q][p]; sc[p] += cnt[q][p]; } } sb.resize(a); }
      auto &w = off[k];
      #pragma omp for schedule(static, 16)
      for (u64 i = 0; i < m; i++) for (u64 j = g.o1[fr[i]]; j < g.o1[fr[i] + 1]; j++) { u32 x = g.a1[j]; sb[w[g.owner(x)]++] = (u64)g.lr(x) << 32 | g.id(fr[i]); } }
    t0 = lap(T_PUSH_LOCAL, t0); a2a(sb, sc, rb, rc, W); Bx[T_PUSH_NET] += (sb.size() - sc[me]) * 8; t0 = lap(T_PUSH_NET, t0); merge(rb, 0, lev, hub); lap(T_PUSH_LOCAL, t0); }
  void merge(const vector<u64> &rb, int, u32 lev, bool hub) {
    #pragma omp parallel
    { vector<u64> &l = tl[omp_get_thread_num()]; l.clear();
      #pragma omp for schedule(static) nowait
      for (u64 i = 0; i < rb.size(); i++) if (claim(rb[i] >> 32, (u32)rb[i], lev, hub)) l.push_back(rb[i] >> 32); }
    for (auto &l : tl) nx.insert(nx.end(), l.begin(), l.end()); }
  void pullstep(u32 lev, bool hub, u64 nf) { double t0 = now(); u32 nw = g.nb / 64, n = g.nnl;
    // unfinished set: vertices that a parent at depth lev could still improve, plus hubs that lack a parent
    #pragma omp parallel for schedule(static)
    for (u32 k = 0; k < nw; k++) { u64 x = 0; u32 a = k * 64, e = min(n, a + 64); for (u32 v = a; v < e; v++) x |= (u64)(dist[v] > lev + 1) << (v - a); if (hub) for (u32 v = a; v < e; v++) if (X.hubof[v] != NIL) { x &= ~(1ull << (v - a)); if (dist[v] == lev + 1 && par[v] == NIL) x |= 1ull << (v - a); } todo[k] = x; }
    t0 = lap(T_TODO, t0);
    // expand the frontier along the grid column, as a bitmap or as a list, whichever is smaller for the whole machine
    if (nf * 32 < (u64)P * g.nb) { vector<int> c(R), d(R); int k = fr.size(); MPI_Allgather(&k, 1, MPI_INT, c.data(), 1, MPI_INT, colc); int a = 0; for (int i = 0; i < R; i++) { d[i] = a; a += c[i]; } vector<u32> all(a); MPI_Allgatherv(fr.data(), k, MPI_UINT32_T, all.data(), c.data(), d.data(), MPI_UINT32_T, colc);
      std::fill(FB.begin(), FB.end(), 0); for (int i = 0; i < R; i++) for (int j = d[i]; j < d[i] + c[i]; j++) { u64 q = (u64)i * g.nb + all[j]; FB[q >> 6] |= 1ull << (q & 63); } Bx[T_EXPAND] += (u64)(a - k) * 4; }
    else { std::fill(fb.begin(), fb.end(), 0); for (u32 v : fr) fb[v >> 6] |= 1ull << (v & 63); MPI_Allgather(fb.data(), nw, MPI_UINT64_T, FB.data(), nw, MPI_UINT64_T, colc); Bx[T_EXPAND] += (u64)(R - 1) * nw * 8; }
    t0 = lap(T_EXPAND, t0); vector<vector<u64>> out(C);
    for (int st = 0; st < C; st++) { int q = (myc + st) % C; const u64 *hs = &g.has2[(u64)q * nw]; u64 base = (u64)q * g.nb;
      #pragma omp parallel
      { auto &l = tl[omp_get_thread_num()]; l.clear();
        #pragma omp for schedule(dynamic, 64) nowait
        for (u32 k = 0; k < nw; k++) { u64 x = todo[k] & hs[k], done = 0; while (x) { u32 i = __builtin_ctzll(x); x &= x - 1; u64 row = base + k * 64 + i; for (u64 j = g.o2[row]; j < g.o2[row + 1]; j++) { u32 u = g.a2[j]; if (FB[u >> 6] >> (u & 63) & 1) { done |= 1ull << i; u32 r = u / g.nb; l.push_back((u64)(k * 64 + i) << 32 | (u32)(r * C + myc) << g.b | (u - r * g.nb)); break; } } } todo[k] &= ~done; } }
      for (auto &l : tl) out[q].insert(out[q].end(), l.begin(), l.end()); t0 = lap(T_PULL_LOCAL, t0);
      if (st + 1 < C) { MPI_Sendrecv(todo.data(), nw, MPI_UINT64_T, (myc + C - 1) % C, 7, tod2.data(), nw, MPI_UINT64_T, (myc + 1) % C, 7, rowc, MPI_STATUS_IGNORE); todo.swap(tod2); Bx[T_ROTATE] += (u64)nw * 8; t0 = lap(T_ROTATE, t0); } }
    vector<int> sc(C), rc; vector<u64> sb, rb; for (int q = 0; q < C; q++) { sc[q] = out[q].size(); sb.insert(sb.end(), out[q].begin(), out[q].end()); } a2a(sb, sc, rb, rc, rowc); Bx[T_FOLD] += (sb.size() - sc[myc]) * 8; t0 = lap(T_FOLD, t0); merge(rb, 0, lev, hub); lap(T_PULL_LOCAL, t0); }
};

// ------------------------------------------------------------------ validation: depths come from the parent array alone, edges from the raw input
static bool validate(const Graph &g, const vector<u32> &par, u32 s, u64 &medges, u64 &reached) {
  u64 N = 1ull << g.b; vector<u8> d(N, 255), D((u64)P * N); u64 bad = 0; if (g.owner(s) == me) { d[g.lr(s)] = 0; bad += par[g.lr(s)] != s; }
  for (int it = 0;; it++) { MPI_Allgather(d.data(), N, MPI_UINT8_T, D.data(), N, MPI_UINT8_T, W); u64 ch = 0;
    #pragma omp parallel for reduction(+ : ch)
    for (u32 v = 0; v < g.nl; v++) if (d[v] == 255 && par[v] != NIL) { u8 x = D[par[v]]; if (x != 255) { d[v] = x + 1; ch++; } }
    if (!gsum(ch)) break; if (it > 60) { bad++; break; } }
  u64 e2 = 0, sl = 0, rch = 0;
  #pragma omp parallel for schedule(dynamic, 1024) reduction(+ : bad, e2, sl, rch)
  for (u32 v = 0; v < g.nl; v++) { bool in = d[v] != 255; bad += in != (par[v] != NIL); bool ok = !in || g.id(v) == s; for (u64 j = g.o0[v]; j < g.o0[v + 1]; j++) { u32 u = g.a0[j]; u8 x = D[u]; if ((x != 255) != in) bad++; else if (in && abs((int)x - (int)d[v]) > 1) bad++; ok |= u == par[v]; } bad += !ok; if (in) { e2 += g.o0[v + 1] - g.o0[v]; sl += g.selfl[v]; rch++; } }
  u64 x[4] = {bad, e2, sl, rch}, y[4]; MPI_Allreduce(x, y, 4, MPI_UINT64_T, MPI_SUM, W); medges = y[1] / 2 + y[2]; reached = y[3]; return y[0] == 0; }

int main(int c, char **v) {
  int pv; MPI_Init_thread(&c, &v, MPI_THREAD_FUNNELED, &pv); MPI_Comm_size(W, &P); MPI_Comm_rank(W, &me);
  if (c < 8) { if (!me) puts("usage: hpbfs SCALE L ROOTS R C GAMMA_BASE[,..] GAMMA_HUB[,..] [SEED] [VALIDATE]"); MPI_Finalize(); return 2; }
  int S = atoi(v[1]); u32 L = atoi(v[2]); int NR = atoi(v[3]); R = atoi(v[4]); C = atoi(v[5]); vector<double> gl[2]; for (int k = 0; k < 2; k++) for (char *t = strtok(v[6 + k], ","); t; t = strtok(nullptr, ",")) gl[k].push_back(atof(t)); double gb = gl[0][0], gh = gl[1][0]; u64 seed = c > 8 ? atoll(v[8]) : 1; int val = c > 9 ? atoi(v[9]) : 1;
  if (R * C != P) die("R*C must equal the number of ranks"); if (L % 64) die("L must be a multiple of 64"); myr = me / C; myc = me % C; MPI_Comm_split(W, myr, myc, &rowc); MPI_Comm_split(W, myc, myr, &colc);
  double t0 = now(); Graph g; g.build(S, seed); MPI_Barrier(W); double tg = now() - t0; if (!me) { fprintf(stderr, "graph built %.1f s\n", tg); } Index X(g, L); MPI_Barrier(W);
  u64 ib = gmax(X.bytes()), gbt = gmax(g.a1.size() * 4 + g.o1.size() * 8 + g.a2.size() * 4 + g.o2.size() * 8);
  if (!me) { fprintf(stderr, "index built %.1f s, %.2f GB/rank\n", X.t_build, ib / 1e9); }
  vector<u32> roots; vector<u64> used; u64 x = seed + 77; while ((int)roots.size() < NR) { u64 s = mix(x) % g.n; if (std::find(used.begin(), used.end(), s) != used.end()) continue; used.push_back(s); u32 r = NIL; if ((int)(s % P) == me) { u32 l = g.lrank[s / P]; if (l != NIL) r = g.id(l); } MPI_Bcast(&r, 1, MPI_UINT32_T, s % P, W); if (r != NIL) roots.push_back(r); }
  Search q(g, X); q.run(roots[0], true, gh); q.run(roots[0], false, gb); // warm-up, not counted
  u64 NI = gsum(g.nl);
  vector<u64> ms;
  for (int mode = 0; mode < 2; mode++) for (double gam : gl[mode]) { double inv = 0, tt = 0, tmn = 1e9, tmx = 0; double Ts[NT] = {0}; double Bs[NT] = {0}; double lv = 0, pu = 0, fo = 0, ed = 0; int fail = 0; size_t ri = 0; bool first = ms.size() < roots.size();
    for (u32 s : roots) { MPI_Barrier(W); double a = now(); q.run(s, mode, gam); double dt = now() - a, mxt; MPI_Allreduce(&dt, &mxt, 1, MPI_DOUBLE, MPI_MAX, W);
      double tm[NT]; MPI_Allreduce(q.T, tm, NT, MPI_DOUBLE, MPI_SUM, W); u64 by[NT]; MPI_Allreduce(q.Bx, by, NT, MPI_UINT64_T, MPI_SUM, W); for (int i = 0; i < NT; i++) { Ts[i] += tm[i] / P; Bs[i] += (double)by[i] / P; }
      u64 m = 0, rc = 0;
      if (val || first) { if (!validate(g, q.par, s, m, rc)) { fail++; if (!me) fprintf(stderr, "VALIDATION FAILED mode %d root %u\n", mode, s); } }
      if (first) ms.push_back(m); else if (!val) m = ms[ri]; else if (m != ms[ri]) fail++; ri++;
      inv += mxt / m; tt += mxt; tmn = min(tmn, mxt); tmx = max(tmx, mxt); lv += q.levels; pu += q.pulls; fo += q.found; ed += q.edges; }
    if (!me) { printf("{\"mode\":\"%s\",\"scale\":%d,\"ranks\":%d,\"grid\":\"%dx%d\",\"threads\":%d,\"hubs\":%u,\"roots\":%d,\"validated\":%d,\"fail\":%d,\"gamma\":%g,\"GTEPS\":%.3f,\"ms_mean\":%.3f,\"ms_min\":%.3f,\"ms_max\":%.3f,\"levels\":%.2f,\"pulls\":%.2f,\"searched_vertices\":%.4g,\"nonleaf\":%llu,\"nonisolated\":%llu,\"frontier_edges\":%.4g,",
        mode ? "hub" : "base", S, P, R, C, omp_get_max_threads(), L, NR, (val || first) ? NR : 0, fail, gam, NR / inv / 1e9, tt / NR * 1e3, tmn * 1e3, tmx * 1e3, lv / NR, pu / NR, fo / NR, (unsigned long long)g.NNL, (unsigned long long)NI, ed / NR);
      printf("\"graph_s\":%.1f,\"index_s\":%.1f,\"index_GB_rank\":%.3f,\"graph_GB_rank\":%.3f,\"ms\":{", tg, X.t_build, ib / 1e9, gbt / 1e9); for (int i = 0; i < NT; i++) printf("%s\"%s\":%.4f", i ? "," : "", TN[i], Ts[i] / NR * 1e3); printf("},\"KB_per_rank\":{"); int f = 1; for (int i = 0; i < NT; i++) if (Bs[i] > 0) { printf("%s\"%s\":%.2f", f ? "" : ",", TN[i], Bs[i] / NR / 1e3); f = 0; } printf("}}\n"); fflush(stdout); } }
  MPI_Finalize(); return 0; }
