#define _CRT_SECURE_NO_DEPRECATE // Disables "unsafe" warnings on Windows
#define _USE_MATH_DEFINES // For M_PI on MSVC

#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "traits.h"
#include "ggml-cpu-impl.h"
#include "sdot/fa.h"
#include "sdot/sdot.h"
#include "sdot/gemv.h"
#include "sdot/gdn.h"
#include "ggml-impl.h"
#include "quants.h"
#include "ggml-threading.h"
#include "unary-ops.h"
#include "binary-ops.h"
#include "vec.h"
#include "ops.h"
#include "ggml.h"
#include "common.h"
#include "tiled/tiled.h"

#if defined(_MSC_VER) || defined(__MINGW32__)
#include <malloc.h> // using malloc.h with MSC/MINGW
#elif !defined(__FreeBSD__) && !defined(__NetBSD__) && !defined(__OpenBSD__)
#include <alloca.h>
#endif

#include <assert.h>
#include <errno.h>
#include <time.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <float.h>
#include <limits.h>
#include <stdarg.h>
#include <signal.h>
#if defined(__gnu_linux__)
#include <syscall.h>
#endif

#ifdef GGML_USE_OPENMP
#include <omp.h>
#endif

#if defined(__ARM_FEATURE_SVE) || defined(__ARM_FEATURE_MATMUL_INT8)
#undef GGML_USE_LLAMAFILE
#endif

#ifdef GGML_USE_LLAMAFILE
#include "llamafile/sgemm.h"
#endif

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
#    include "spacemit/ime.h"
#endif

// Note: once we move threading into a separate C++ file
// will use std::hardware_destructive_interference_size instead of hardcoding it here
// and we'll use C++ attribute syntax.
#ifdef GGML_CPU_CACHE_LINE
#define GGML_CACHE_LINE  GGML_CPU_CACHE_LINE
#else
#define GGML_CACHE_LINE  64
#endif

#if defined(__clang__) || defined(__GNUC__)
#define GGML_CACHE_ALIGN __attribute__((aligned(GGML_CACHE_LINE)))
#endif

#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define GGML_TSAN_ENABLED 1
#endif
#else  // __has_feature
#if defined(__SANITIZE_THREAD__)
#define GGML_TSAN_ENABLED 1
#endif
#endif // __has_feature

#define UNUSED GGML_UNUSED
#define SWAP(x, y, T) do { T SWAP = x; (x) = y; (y) = SWAP; } while (0)

// precomputed f32 table for f16 (256 KB) (simd-mappings.h)
float ggml_table_f32_f16[1 << 16];

// precomputed f32 table for e8m0 half (1 KB) (simd-mappings.h)
float ggml_table_f32_e8m0_half[1 << 8];

// precomputed f32 table for ue4m3 (1 KB) (simd-mappings.h)
float ggml_table_f32_ue4m3[1 << 8];

// Signed FP8 needs its own table: UE4M3 ignores the sign, halves values for NVFP4, and maps NaN to zero.
float ggml_table_f32_f8_e4m3[1 << 8];

#if defined(__ARM_ARCH)
struct ggml_arm_arch_features_type {
    int sve_cnt;
} ggml_arm_arch_features = { 0 };
#endif

#if defined(__riscv)
struct ggml_riscv_arch_features_type {
    int rvv_vlen;
} ggml_riscv_arch_features = { 0 };
#endif

#if defined(_WIN32)

#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
    #define NOMINMAX
#endif
#include <windows.h>

#if defined(_MSC_VER) && !defined(__clang__)
#define GGML_CACHE_ALIGN __declspec(align(GGML_CACHE_LINE))

typedef volatile LONG atomic_int;
typedef atomic_int atomic_bool;
typedef atomic_int atomic_flag;

#define ATOMIC_FLAG_INIT 0

typedef enum {
    memory_order_relaxed,
    memory_order_consume,
    memory_order_acquire,
    memory_order_release,
    memory_order_acq_rel,
    memory_order_seq_cst
} memory_order;

static void atomic_store(atomic_int * ptr, LONG val) {
    InterlockedExchange(ptr, val);
}
static void atomic_store_explicit(atomic_int * ptr, LONG val, memory_order mo) {
    // TODO: add support for explicit memory order
    InterlockedExchange(ptr, val);
}
static LONG atomic_load(atomic_int * ptr) {
    return InterlockedCompareExchange(ptr, 0, 0);
}
static LONG atomic_load_explicit(atomic_int * ptr, memory_order mo) {
    // TODO: add support for explicit memory order
    return InterlockedCompareExchange(ptr, 0, 0);
}
static LONG atomic_fetch_add(atomic_int * ptr, LONG inc) {
    return InterlockedExchangeAdd(ptr, inc);
}
static LONG atomic_fetch_add_explicit(atomic_int * ptr, LONG inc, memory_order mo) {
    // TODO: add support for explicit memory order
    return InterlockedExchangeAdd(ptr, inc);
}
static atomic_bool atomic_flag_test_and_set(atomic_flag * ptr) {
    return InterlockedExchange(ptr, 1);
}
static void atomic_flag_clear(atomic_flag * ptr) {
    InterlockedExchange(ptr, 0);
}
static void atomic_thread_fence(memory_order mo) {
    MemoryBarrier();
}
#else // clang
#include <stdatomic.h>
#endif

typedef HANDLE pthread_t;

typedef DWORD thread_ret_t;
static int pthread_create(pthread_t * out, void * unused, thread_ret_t(*func)(void *), void * arg) {
    (void) unused;
    HANDLE handle = CreateThread(NULL, 0, (LPTHREAD_START_ROUTINE) func, arg, 0, NULL);
    if (handle == NULL)
    {
        return EAGAIN;
    }

    *out = handle;
    return 0;
}

static int pthread_join(pthread_t thread, void * unused) {
    (void) unused;
    int ret = (int) WaitForSingleObject(thread, INFINITE);
    CloseHandle(thread);
    return ret;
}

static int sched_yield (void) {
    Sleep (0);
    return 0;
}
#else

#include <pthread.h>
#include <stdatomic.h>
#include <sched.h>
#if defined(__FreeBSD__)
#include <pthread_np.h>
#endif

typedef void * thread_ret_t;

#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>

#endif

typedef pthread_t ggml_thread_t;

#define GGML_THREADPOOL_N_THREADS_MASK (0xffffU)
#define GGML_THREADPOOL_N_THREADS_BITS (16)

#if defined(__APPLE__)
#include <unistd.h>
#include <mach/mach.h>
#include <TargetConditionals.h>
#endif

static const struct ggml_type_traits_cpu type_traits_cpu[GGML_TYPE_COUNT] = {
    [GGML_TYPE_F32] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_fp32,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_F16] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_fp16,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_f16_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q1_0] = {
        .from_float               = quantize_row_q1_0,
        .vec_dot                  = ggml_vec_dot_q1_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q2_0] = {
        .from_float               = quantize_row_q2_0,
        .vec_dot                  = ggml_vec_dot_q2_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q4_0] = {
        .from_float               = quantize_row_q4_0,
        .vec_dot                  = ggml_vec_dot_q4_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q4_1] = {
        .from_float               = quantize_row_q4_1,
        .vec_dot                  = ggml_vec_dot_q4_1_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q4_G64] = {
        .from_float               = quantize_row_q4_g64,
        .vec_dot                  = ggml_vec_dot_q4_g64_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q5_0] = {
        .from_float               = quantize_row_q5_0,
        .vec_dot                  = ggml_vec_dot_q5_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q5_1] = {
        .from_float               = quantize_row_q5_1,
        .vec_dot                  = ggml_vec_dot_q5_1_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q8_0] = {
        .from_float               = quantize_row_q8_0,
        .vec_dot                  = ggml_vec_dot_q8_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q8_1] = {
        .from_float               = quantize_row_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
        .nrows                    = 1,
    },
    [GGML_TYPE_MXFP4] = {
        .from_float               = quantize_row_mxfp4,
        .vec_dot                  = ggml_vec_dot_mxfp4_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_NVFP4] = {
        .from_float               = quantize_row_nvfp4,
        .vec_dot                  = ggml_vec_dot_nvfp4_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_F8_E4M3] = {
        .from_float               = quantize_row_f8_e4m3,
        .vec_dot                  = ggml_vec_dot_f8_e4m3_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q2_K] = {
        .from_float               = quantize_row_q2_K,
        .vec_dot                  = ggml_vec_dot_q2_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q3_K] = {
        .from_float               = quantize_row_q3_K,
        .vec_dot                  = ggml_vec_dot_q3_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q4_K] = {
        .from_float               = quantize_row_q4_K,
        .vec_dot                  = ggml_vec_dot_q4_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q5_K] = {
        .from_float               = quantize_row_q5_K,
        .vec_dot                  = ggml_vec_dot_q5_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q6_K] = {
        .from_float               = quantize_row_q6_K,
        .vec_dot                  = ggml_vec_dot_q6_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_IQ2_XXS] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq2_xxs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ2_XS] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq2_xs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ3_XXS] = {
        // NOTE: from_float for iq3 and iq2_s was removed because these quants require initialization in ggml_quantize_init
        //.from_float               = quantize_row_iq3_xxs,
        .vec_dot                  = ggml_vec_dot_iq3_xxs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ3_S] = {
        //.from_float               = quantize_row_iq3_s,
        .vec_dot                  = ggml_vec_dot_iq3_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ2_S] = {
        //.from_float               = quantize_row_iq2_s,
        .vec_dot                  = ggml_vec_dot_iq2_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ1_S] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq1_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ1_M] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq1_m_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ4_NL] = {
        .from_float               = quantize_row_iq4_nl,
        .vec_dot                  = ggml_vec_dot_iq4_nl_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ4_XS] = {
        .from_float               = quantize_row_iq4_xs,
        .vec_dot                  = ggml_vec_dot_iq4_xs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q8_K] = {
        .from_float               = quantize_row_q8_K,
    },
    [GGML_TYPE_BF16] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_bf16,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_bf16,
        .vec_dot_type             = GGML_TYPE_BF16,
        .nrows                    = 1,
    },
    [GGML_TYPE_TQ1_0] = {
        .from_float               = quantize_row_tq1_0,
        .vec_dot                  = ggml_vec_dot_tq1_0_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_TQ2_0] = {
        .from_float               = quantize_row_tq2_0,
        .vec_dot                  = ggml_vec_dot_tq2_0_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_PTQ1_0] = {
        .from_float               = quantize_row_ptq1_0,
        .vec_dot                  = ggml_vec_dot_ptq1_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_I32] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_i32,
    },
};

const struct ggml_type_traits_cpu * ggml_get_type_traits_cpu(enum ggml_type type) {
    return &type_traits_cpu[type];
}

//
// Threading defs
//

typedef pthread_t          ggml_thread_t;

#if defined(_WIN32)

typedef CONDITION_VARIABLE ggml_cond_t;
typedef SRWLOCK            ggml_mutex_t;

#define ggml_mutex_init(m)   InitializeSRWLock(m)
#define ggml_mutex_destroy(m)
#define ggml_mutex_lock(m)   AcquireSRWLockExclusive(m)
#define ggml_mutex_unlock(m) ReleaseSRWLockExclusive(m)
#define ggml_mutex_lock_shared(m)   AcquireSRWLockShared(m)
#define ggml_mutex_unlock_shared(m) ReleaseSRWLockShared(m)

#define ggml_cond_init(c)    InitializeConditionVariable(c)
#define ggml_cond_destroy(c)
#define ggml_cond_wait(c, m) SleepConditionVariableSRW(c, m, INFINITE, CONDITION_VARIABLE_LOCKMODE_SHARED)
#define ggml_cond_broadcast(c) WakeAllConditionVariable(c)

#define ggml_thread_create pthread_create
#define ggml_thread_join   pthread_join

#else

typedef pthread_cond_t     ggml_cond_t;
typedef pthread_mutex_t    ggml_mutex_t;

#define ggml_mutex_init(m)          pthread_mutex_init(m, NULL)
#define ggml_mutex_destroy(m)       pthread_mutex_destroy(m)
#define ggml_mutex_lock(m)          pthread_mutex_lock(m)
#define ggml_mutex_unlock(m)        pthread_mutex_unlock(m)
#define ggml_mutex_lock_shared(m)   pthread_mutex_lock(m)
#define ggml_mutex_unlock_shared(m) pthread_mutex_unlock(m)

#define ggml_lock_init(x)    UNUSED(x)
#define ggml_lock_destroy(x) UNUSED(x)
#if defined(__x86_64__) || (defined(_MSC_VER) && defined(_M_AMD64) && !defined(_M_ARM64EC))
#define ggml_lock_lock(x)    _mm_pause()
#else
#define ggml_lock_lock(x)    UNUSED(x)
#endif
#define ggml_lock_unlock(x)  UNUSED(x)

#define GGML_LOCK_INITIALIZER 0
#define ggml_cond_init(c)      pthread_cond_init(c, NULL)
#define ggml_cond_destroy(c)   pthread_cond_destroy(c)
#define ggml_cond_wait(c, m)   pthread_cond_wait(c, m)
#define ggml_cond_broadcast(c) pthread_cond_broadcast(c)

#define ggml_thread_create pthread_create
#define ggml_thread_join   pthread_join

#endif

// Threadpool def
struct ggml_hbar {
    struct { _Alignas(256) atomic_int c; } grp[4];
    struct { _Alignas(256) atomic_int c; } top;
    struct { _Alignas(256) atomic_int c; } gen;
    // flag tree barrier (GGML_HBAR=2, default): no read-modify-write, one flag per thread / CMG on its own line
    struct { _Alignas(256) atomic_ullong v; } arrive[GGML_MAX_N_THREADS];
    struct { _Alignas(256) atomic_ullong v; } go_grp[4];
    struct { _Alignas(256) atomic_ullong v; } go_top;
};

struct ggml_threadpool {
    ggml_mutex_t mutex;       // mutex for cond.var
    ggml_cond_t  cond;        // cond.var for waiting for new work

    struct ggml_cgraph * cgraph;
    struct ggml_cplan  * cplan;

    // synchronization primitives
    atomic_int n_graph;       // updated when there is work to be done (i.e each graph) holds graph and active thread counts.
    atomic_int GGML_CACHE_ALIGN n_barrier;
    atomic_int GGML_CACHE_ALIGN n_barrier_passed;
    // CMG-hierarchical barrier (GGML_HBAR=1): per-group arrival counters, one top counter, one generation word, all on own 256 B lines
    struct ggml_hbar * hb;    // own 256 B-aligned allocation, never shares a line with the pool's hot read-mostly fields
    atomic_int GGML_CACHE_ALIGN current_chunk; // currently processing chunk during Mat_Mul, shared between all the threads.

    // these are atomic as an annotation for thread-sanitizer
    atomic_bool stop;         // Used for stopping the threadpool altogether
    atomic_bool pause;        // Used for pausing the threadpool or individual threads
    atomic_int  abort;        // Used for aborting processing of a graph

    struct ggml_compute_state * workers;   // per thread state
    int          n_threads;   // Number of threads in the pool
    int32_t      prio;        // Scheduling priority
    uint32_t     poll;        // Polling level (0 - no polling)

    enum ggml_status ec;
};

// Per-thread state
struct ggml_compute_state {
#ifndef GGML_USE_OPENMP
    ggml_thread_t thrd;
    int  last_graph;
    bool pending;
#endif
    bool cpumask[GGML_MAX_N_THREADS];
    struct ggml_threadpool * threadpool;
    int ith;
};

// Helpers for polling loops
#if defined(__aarch64__) && ( defined(__clang__) || defined(__GNUC__) )
static inline void ggml_thread_cpu_relax(void) {
    __asm__ volatile("yield" ::: "memory");
}
#elif defined(__x86_64__)
static inline void ggml_thread_cpu_relax(void) {
    _mm_pause();
}
#elif defined(__riscv)
static inline void ggml_thread_cpu_relax(void) {
    #ifdef __riscv_zihintpause
        __asm__ __volatile__ ("pause");
    #else
        /* Encoding of the pause instruction */
        __asm__ __volatile__ (".4byte 0x100000F");
    #endif
}
#else
static inline void ggml_thread_cpu_relax(void) {;}
#endif

//
// NUMA support
//

#define GGML_NUMA_MAX_NODES 8
#define GGML_NUMA_MAX_CPUS 512

struct ggml_numa_node {
    uint32_t cpus[GGML_NUMA_MAX_CPUS]; // hardware threads on this node
    uint32_t n_cpus;
};

struct ggml_numa_nodes {
    enum ggml_numa_strategy numa_strategy;
    struct ggml_numa_node nodes[GGML_NUMA_MAX_NODES];
    uint32_t n_nodes;
    uint32_t total_cpus; // hardware threads on system
    uint32_t current_node; // node on which main process is execting
#if defined(__gnu_linux__)
    cpu_set_t cpuset; // cpuset from numactl
#else
    uint32_t cpuset; // no NUMA support outside of Linux at this time. Use a portable datatype
#endif
};

//
// ggml state
//

struct ggml_state {
    struct ggml_numa_nodes numa;
};

static struct ggml_state g_state = {0};

static __thread int ggml_tls_ith = 0;
static int g_ra_on = -1;   // run-ahead stream of the one-token graphs (GGML_RA)
static __thread int ggml_tls_solo = 0;   // thread 0 runs a tiny node alone: ggml_barrier is a no-op

// 0: stock barrier (default), 1: CMG counters (atomic RMW), 2: flag tree (opt-in: measured slower than stock on the cluster until proven otherwise)
static int ggml_hbar_enabled(void) {
    static int v = -1;
#ifdef GGML_USE_CPU_SDOT
    // measured on FX700: per-CMG counters + sched_yield every 4096 spins = 40.7 tok/s vs 30.9 with libgomp's barrier
    if (v < 0) { const char * e = getenv("GGML_HBAR"); v = e ? atoi(e) : 1; }
#else
    if (v < 0) { const char * e = getenv("GGML_HBAR"); v = e ? atoi(e) : 0; }
#endif
    return v;
}

// GGML_HBAR_YIELD=N: call sched_yield() every N spins in the custom barriers so a kernel thread woken on this core can run (0 = never)
static int ggml_spin_yield_n(void) {
    static int v = -1;
#ifdef GGML_USE_CPU_SDOT
    if (v < 0) { const char * e = getenv("GGML_HBAR_YIELD"); v = e ? atoi(e) : 4096; }
#else
    if (v < 0) { const char * e = getenv("GGML_HBAR_YIELD"); v = e ? atoi(e) : 0; }
#endif
    return v;
}
static inline void ggml_spin(unsigned * n) {
    ggml_thread_cpu_relax();
    const int y = ggml_spin_yield_n();
    if (y > 0 && ++*n >= (unsigned) y) { *n = 0; sched_yield(); }
}
#define GGML_SPIN_WAIT(cond) do { unsigned sp_ = 0; while (cond) ggml_spin(&sp_); } while (0)

static void ggml_barrier_tree(struct ggml_threadpool * tp, int n_threads) {
    struct ggml_hbar * hb = tp->hb;
    const int ith = ggml_tls_ith, gsize = n_threads / 4;
    const int g = ith / gsize < 3 ? ith / gsize : 3;
    const int lead = g * gsize, end = g == 3 ? n_threads : lead + gsize;
    const unsigned long long target = atomic_load_explicit(&hb->go_top.v, memory_order_acquire) + 1;
    if (ith != lead) {
        atomic_store_explicit(&hb->arrive[ith].v, target, memory_order_release);
        GGML_SPIN_WAIT(atomic_load_explicit(&hb->go_grp[g].v, memory_order_acquire) != target);
        return;
    }
    for (int m = lead + 1; m < end; m++) {
        GGML_SPIN_WAIT(atomic_load_explicit(&hb->arrive[m].v, memory_order_acquire) != target);
    }
    if (g == 0) {
        for (int l = gsize; l < n_threads; l += gsize) {
            if (l / gsize > 3) break;
            GGML_SPIN_WAIT(atomic_load_explicit(&hb->arrive[l].v, memory_order_acquire) != target);
        }
        atomic_store_explicit(&hb->go_top.v, target, memory_order_release);
    } else {
        atomic_store_explicit(&hb->arrive[ith].v, target, memory_order_release);
        GGML_SPIN_WAIT(atomic_load_explicit(&hb->go_top.v, memory_order_acquire) != target);
    }
    atomic_store_explicit(&hb->go_grp[g].v, target, memory_order_release);
}

void ggml_barrier(struct ggml_threadpool * tp) {
    if (ggml_tls_solo) {
        return;
    }
    int n_threads = atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK;
    if (n_threads == 1) {
        return;
    }
    if (n_threads >= 8 && (n_threads % 4) == 0 && tp->hb && ggml_hbar_enabled() == 2) {
        ggml_barrier_tree(tp, n_threads);
        return;
    }
    if (n_threads >= 8 && (n_threads % 4) == 0 && tp->hb && ggml_hbar_enabled() == 1) {
        const int gsize = n_threads / 4;
        const int g = ggml_tls_ith / gsize < 3 ? ggml_tls_ith / gsize : 3;
        const int gen = atomic_load_explicit(&tp->hb->gen.c, memory_order_acquire);
        if (atomic_fetch_add_explicit(&tp->hb->grp[g].c, 1, memory_order_acq_rel) == gsize - 1) {
            atomic_store_explicit(&tp->hb->grp[g].c, 0, memory_order_relaxed);
            if (atomic_fetch_add_explicit(&tp->hb->top.c, 1, memory_order_acq_rel) == 3) {
                atomic_store_explicit(&tp->hb->top.c, 0, memory_order_relaxed);
                atomic_store_explicit(&tp->hb->gen.c, gen + 1, memory_order_release);
                return;
            }
        }
#ifdef GGML_USE_CPU_SDOT
#endif
        GGML_SPIN_WAIT(atomic_load_explicit(&tp->hb->gen.c, memory_order_acquire) == gen);
        return;
    }

#ifdef GGML_USE_OPENMP
    #pragma omp barrier
#else
    int n_passed = atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed);

    // enter barrier (full seq-cst fence)
    int n_barrier = atomic_fetch_add_explicit(&tp->n_barrier, 1, memory_order_seq_cst);

    if (n_barrier == (n_threads - 1)) {
        // last thread
        atomic_store_explicit(&tp->n_barrier, 0, memory_order_relaxed);

        // exit barrier (full seq-cst fence)
        atomic_fetch_add_explicit(&tp->n_barrier_passed, 1, memory_order_seq_cst);
        return;
    }

    // wait for other threads
    while (atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed) == n_passed) {
        ggml_thread_cpu_relax();
    }

    // exit barrier (full seq-cst fence)
    // TSAN doesn't support standalone fence yet, we use a dummy read-modify-write instead
    #ifdef GGML_TSAN_ENABLED
    atomic_fetch_add_explicit(&tp->n_barrier_passed, 0, memory_order_seq_cst);
    #else
    atomic_thread_fence(memory_order_seq_cst);
    #endif
#endif
}

void ggml_threadpool_chunk_set(struct ggml_threadpool * tp, int value) {
    atomic_store_explicit(&tp->current_chunk, value, memory_order_relaxed);
}

int ggml_threadpool_chunk_add(struct ggml_threadpool * tp, int value) {
    return atomic_fetch_add_explicit(&tp->current_chunk, value, memory_order_relaxed);
}

#if defined(__gnu_linux__)
static cpu_set_t ggml_get_numa_affinity(void) {
    cpu_set_t cpuset;
    pthread_t thread;
    thread = pthread_self();
    CPU_ZERO(&cpuset);
    pthread_getaffinity_np(thread, sizeof(cpu_set_t), &cpuset);
    return cpuset;
}
#else
static uint32_t ggml_get_numa_affinity(void) {
    return 0; // no NUMA support
}
#endif

void ggml_numa_init(enum ggml_numa_strategy numa_flag) {
    if (g_state.numa.n_nodes > 0) {
        fprintf(stderr, "ggml_numa_init: NUMA already initialized\n");

        return;
    }

#if defined(__gnu_linux__)
    struct stat st;
    char path[256];
    int rv;

    // set numa scheme
    g_state.numa.numa_strategy = numa_flag;

    GGML_PRINT_DEBUG("numa strategy %u\n",g_state.numa.numa_strategy);

    g_state.numa.cpuset = ggml_get_numa_affinity();

    // enumerate nodes
    while (g_state.numa.n_nodes < GGML_NUMA_MAX_NODES) {
        rv = snprintf(path, sizeof(path), "/sys/devices/system/node/node%u", g_state.numa.n_nodes);
        GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
        if (stat(path, &st) != 0) { break; }
        ++g_state.numa.n_nodes;
    }

    // enumerate CPUs
    while (g_state.numa.total_cpus < GGML_NUMA_MAX_CPUS) {
        rv = snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u", g_state.numa.total_cpus);
        GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
        if (stat(path, &st) != 0) { break; }
        ++g_state.numa.total_cpus;
    }

    GGML_PRINT_DEBUG("found %u numa nodes, %u CPUs\n", g_state.numa.n_nodes, g_state.numa.total_cpus);

    // figure out which node we're on
    uint current_cpu;
    int getcpu_ret = 0;
#if __GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ > 33) || defined(__COSMOPOLITAN__)
    getcpu_ret = getcpu(&current_cpu, &g_state.numa.current_node);
#else
    // old glibc doesn't have a wrapper for this call. Fall back on direct syscall
#   if !defined(SYS_getcpu) && defined(SYS_get_cpu)
#       define SYS_getcpu SYS_get_cpu // some older glibc versions use this name
#   endif
    getcpu_ret = syscall(SYS_getcpu, &current_cpu, &g_state.numa.current_node);
#endif

    if (g_state.numa.n_nodes < 1 || g_state.numa.total_cpus < 1 || getcpu_ret != 0) {
        g_state.numa.n_nodes = 0;
        return;
    }

    GGML_PRINT_DEBUG("found our process on numa node %u, CPU %u\n", g_state.numa.current_node, current_cpu);

    for (uint32_t n = 0; n < g_state.numa.n_nodes; ++n) {
        struct ggml_numa_node * node = &g_state.numa.nodes[n];
        GGML_PRINT_DEBUG("CPUs on node %u:", n);
        node->n_cpus = 0;
        for (uint32_t c = 0; c < g_state.numa.total_cpus; ++c) {
            rv = snprintf(path, sizeof(path), "/sys/devices/system/node/node%u/cpu%u", n, c);
            GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
            if (stat(path, &st) == 0) {
                node->cpus[node->n_cpus++] = c;
                GGML_PRINT_DEBUG(" %u", c);
            }
        }
        GGML_PRINT_DEBUG("\n");
    }

    if (ggml_is_numa()) {
        FILE *fptr = fopen("/proc/sys/kernel/numa_balancing", "r");
        if (fptr != NULL) {
            char buf[42];
            if (fgets(buf, sizeof(buf), fptr) && strncmp(buf, "0\n", sizeof(buf)) != 0) {
                GGML_LOG_WARN("/proc/sys/kernel/numa_balancing is enabled, this has been observed to impair performance\n");
            }
            fclose(fptr);
        }
    }
#else
    UNUSED(numa_flag);
    // TODO
#endif
}

bool ggml_is_numa(void) {
    return g_state.numa.n_nodes > 1;
}

#if defined(__ARM_ARCH)
#if defined(__aarch64__) && defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
static void ggml_init_arm_arch_features(void) {
    ggml_arm_arch_features.sve_cnt = svcntb();
}
#else
static void ggml_init_arm_arch_features(void) {}
#endif
#endif // __ARM_ARCH

#if defined(__riscv) && defined(__riscv_v)
#include <riscv_vector.h>
static void ggml_init_riscv_arch_features(void) {
    ggml_riscv_arch_features.rvv_vlen = __riscv_vlenb();
}
#else
static void ggml_init_riscv_arch_features(void) {}
#endif

struct ggml_tensor * ggml_new_i32(struct ggml_context * ctx, int32_t value) {
    GGML_ASSERT(!ggml_get_no_alloc(ctx));

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);

    ggml_set_i32(result, value);

    return result;
}

struct ggml_tensor * ggml_new_f32(struct ggml_context * ctx, float value) {
    GGML_ASSERT(!ggml_get_no_alloc(ctx));

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);

    ggml_set_f32(result, value);

    return result;
}

struct ggml_tensor * ggml_set_i32 (struct ggml_tensor * tensor, int32_t value) {
    const int n     = ggml_nrows(tensor);
    const int nc    = tensor->ne[0];
    const size_t n1 = tensor->nb[1];

    char * const data = tensor->data;

    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                assert(tensor->nb[0] == sizeof(int8_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i8(nc, (int8_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I16:
            {
                assert(tensor->nb[0] == sizeof(int16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i16(nc, (int16_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I32:
            {
                assert(tensor->nb[0] == sizeof(int32_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i32(nc, (int32_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_F16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f16(nc, (ggml_fp16_t *)(data + i*n1), GGML_CPU_FP32_TO_FP16(value));
                }
            } break;
        case GGML_TYPE_BF16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_bf16(nc, (ggml_bf16_t *)(data + i*n1), GGML_FP32_TO_BF16(value));
                }
            } break;
        case GGML_TYPE_F32:
            {
                assert(tensor->nb[0] == sizeof(float));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f32(nc, (float *)(data + i*n1), value);
                }
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    return tensor;
}

struct ggml_tensor * ggml_set_f32(struct ggml_tensor * tensor, float value) {
    const int n     = ggml_nrows(tensor);
    const int nc    = tensor->ne[0];
    const size_t n1 = tensor->nb[1];

    char * const data = tensor->data;

    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                assert(tensor->nb[0] == sizeof(int8_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i8(nc, (int8_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I16:
            {
                assert(tensor->nb[0] == sizeof(int16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i16(nc, (int16_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I32:
            {
                assert(tensor->nb[0] == sizeof(int32_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i32(nc, (int32_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_F16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f16(nc, (ggml_fp16_t *)(data + i*n1), GGML_CPU_FP32_TO_FP16(value));
                }
            } break;
        case GGML_TYPE_BF16:
            {
                assert(tensor->nb[0] == sizeof(ggml_bf16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_bf16(nc, (ggml_bf16_t *)(data + i*n1), GGML_FP32_TO_BF16(value));
                }
            } break;
        case GGML_TYPE_F32:
            {
                assert(tensor->nb[0] == sizeof(float));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f32(nc, (float *)(data + i*n1), value);
                }
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    return tensor;
}

int32_t ggml_get_i32_1d(const struct ggml_tensor * tensor, int i) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        return ggml_get_i32_nd(tensor, id[0], id[1], id[2], id[3]);
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int8_t));
                return ((int8_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int16_t));
                return ((int16_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int32_t));
                return ((int32_t *)(tensor->data))[i];
            }
        case GGML_TYPE_F16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_fp16_t));
                return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_BF16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_bf16_t));
                return GGML_BF16_TO_FP32(((ggml_bf16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_F32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(float));
                return ((float *)(tensor->data))[i];
            }
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

void ggml_set_i32_1d(const struct ggml_tensor * tensor, int i, int32_t value) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        ggml_set_i32_nd(tensor, id[0], id[1], id[2], id[3], value);
        return;
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int8_t));
                ((int8_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int16_t));
                ((int16_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int32_t));
                ((int32_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_F16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_fp16_t));
                ((ggml_fp16_t *)(tensor->data))[i] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_bf16_t));
                ((ggml_bf16_t *)(tensor->data))[i] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(float));
                ((float *)(tensor->data))[i] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

int32_t ggml_get_i32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            return ((int8_t *) data)[0];
        case GGML_TYPE_I16:
            return ((int16_t *) data)[0];
        case GGML_TYPE_I32:
            return ((int32_t *) data)[0];
        case GGML_TYPE_F16:
            return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *) data)[0]);
        case GGML_TYPE_BF16:
            return GGML_BF16_TO_FP32(((ggml_bf16_t *) data)[0]);
        case GGML_TYPE_F32:
            return ((float *) data)[0];
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_set_i32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3, int32_t value) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(data))[0] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(data))[0] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(data))[0] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

float ggml_get_f32_1d(const struct ggml_tensor * tensor, int i) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        return ggml_get_f32_nd(tensor, id[0], id[1], id[2], id[3]);
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                return ((int8_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I16:
            {
                return ((int16_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I32:
            {
                return ((int32_t *)(tensor->data))[i];
            }
        case GGML_TYPE_F16:
            {
                return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_BF16:
            {
                return GGML_BF16_TO_FP32(((ggml_bf16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_F32:
            {
                return ((float *)(tensor->data))[i];
            }
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

void ggml_set_f32_1d(const struct ggml_tensor * tensor, int i, float value) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        ggml_set_f32_nd(tensor, id[0], id[1], id[2], id[3], value);
        return;
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(tensor->data))[i] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(tensor->data))[i] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(tensor->data))[i] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

float ggml_get_f32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            return ((int8_t *) data)[0];
        case GGML_TYPE_I16:
            return ((int16_t *) data)[0];
        case GGML_TYPE_I32:
            return ((int32_t *) data)[0];
        case GGML_TYPE_F16:
            return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *) data)[0]);
        case GGML_TYPE_BF16:
            return GGML_BF16_TO_FP32(((ggml_bf16_t *) data)[0]);
        case GGML_TYPE_F32:
            return ((float *) data)[0];
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_set_f32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3, float value) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(data))[0] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(data))[0] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(data))[0] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

////////////////////////////////////////////////////////////////////////////////

static inline void ggml_deinterleave_f32(
        float * GGML_RESTRICT dst0,
        float * GGML_RESTRICT dst1,
        const float * GGML_RESTRICT src,
        int64_t n,
        size_t bs,
        int nrc) {
    GGML_ASSERT(nrc >= 1 && nrc <= 2);

    if (nrc == 1) {
        memcpy(dst0, src, n * sizeof(float));
        return;
    }

    for (int64_t i = 0; i < n; ++i) {
        dst0[i     ] = src[2*i + 0     ];
        dst1[i     ] = src[2*i + 1     ];
        dst0[bs + i] = src[2*i + 0 + 16];
        dst1[bs + i] = src[2*i + 1 + 16];
    }
}

// ggml_compute_forward_mul_mat

static void ggml_compute_forward_mul_mat_one_chunk(
    const struct ggml_compute_params * params,
    struct ggml_tensor * dst,
    const enum ggml_type type,
    const int64_t num_rows_per_vec_dot,
    const int64_t ir0_start,
    const int64_t ir0_end,
    const int64_t ir1_start,
    const int64_t ir1_end) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const bool src1_cont = ggml_is_contiguous(src1);

    ggml_vec_dot_t const vec_dot      = type_traits_cpu[type].vec_dot;
    enum ggml_type const vec_dot_type = type_traits_cpu[type].vec_dot_type;
    // stores a BF16 result; an F32 result is stored by ggml_deinterleave_f32
    ggml_from_float_t const from_float_dst = type_traits_cpu[dst->type].from_float;
    GGML_ASSERT(dst->type == GGML_TYPE_F32 || num_rows_per_vec_dot == 1);

    // broadcast factors
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    //printf("ir0_start = %6lld, ir0_end = %6lld, ir1_start = %6lld, ir1_end = %6lld\n", ir0_start, ir0_end, ir1_start, ir1_end);

    // threads with no work simply yield (not sure if it helps)
    if (ir0_start >= ir0_end || ir1_start >= ir1_end) {
        return;
    }

    const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
    const size_t row_size = ggml_row_size(vec_dot_type, ne10);

    assert(ne12 % ne02 == 0);
    assert(ne13 % ne03 == 0);

    // block-tiling attempt
    const int64_t blck_0 = 16;
    const int64_t blck_1 = 16;

    const size_t src1_col_stride = src1_cont || src1->type != vec_dot_type ? row_size : nb11;

    // attempt to reduce false-sharing (does not seem to make a difference)
    // 16 * 2, accounting for mmla kernels
    float tmp[32];

    const int64_t nr0_split = (ir0_end - ir0_start) / num_rows_per_vec_dot; // rows per stream
    const int64_t ir0_end_split = ir0_start + nr0_split;
    const int64_t blck_0_split = blck_0 / num_rows_per_vec_dot;

    for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += blck_1) {
        for (int64_t iir0 = ir0_start; iir0 < ir0_end_split; iir0 += blck_0_split) {
            for (int64_t ir1 = iir1; ir1 < iir1 + blck_1 && ir1 < ir1_end; ir1 += num_rows_per_vec_dot) {
                const int64_t i13 = (ir1 / (ne12 * ne1));
                const int64_t i12 = (ir1 - i13 * ne12 * ne1) / ne1;
                const int64_t i11 = (ir1 - i13 * ne12 * ne1 - i12 * ne1);

                // broadcast src0 into src1
                const int64_t i03 = i13 / r3;
                const int64_t i02 = i12 / r2;

                const int64_t i1 = i11;
                const int64_t i2 = i12;
                const int64_t i3 = i13;

                const char * src0_row = (const char*)src0->data + (0 + i02 * nb02 + i03 * nb03);

                // desc: when src1 is not a contiguous memory block we have to calculate the offset using the strides
                //       if it is, then we have either copied the data to params->wdata and made it contiguous or we are using
                //       the original src1 data pointer, so we should index using the indices directly
                // TODO: this is a bit of a hack, we should probably have a better way to handle this
                const char * src1_col = (const char*)wdata +
                    (src1_cont || src1->type != vec_dot_type
                        ? (i11 + i12 * ne11 + i13 * ne12 * ne11) * row_size
                        : (i11 * nb11 + i12 * nb12 + i13 * nb13));
                char * dst_col = (char *) dst->data + (i1 * nb1 + i2 * nb2 + i3 * nb3);

                //for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ++ir0) {
                //    vec_dot(ne00, &dst_col[ir0], src0_row + ir0*nb01, src1_col);
                //}

                for (int64_t ir0 = iir0; ir0 < iir0 + blck_0_split && ir0 < ir0_end_split; ++ir0) {
                    vec_dot(ne00, &tmp[(ir0 - iir0) * num_rows_per_vec_dot], (num_rows_per_vec_dot > 1 ? 16 : 0), src0_row + ir0 * nb01, (num_rows_per_vec_dot > 1 ? nb01 * nr0_split : 0), src1_col, (num_rows_per_vec_dot > 1 ? src1_col_stride : 0), num_rows_per_vec_dot);
                }

                const int64_t n = MIN(iir0 + blck_0_split, ir0_end_split) - iir0;
                if (dst->type == GGML_TYPE_F32) {
                    float * dst0 = (float *) dst_col + iir0;
                    ggml_deinterleave_f32(dst0, dst0 + nr0_split, tmp, n, nb1 / nb0, num_rows_per_vec_dot);
                } else {
                    from_float_dst(tmp, dst_col + iir0 * nb0, n);
                }
            }
        }
    }
}

// converts n BF16 values (whole blocks of vec_dot_type) to vec_dot_type: widened directly to F32, otherwise via F32 in chunks
static void ggml_cpu_bf16_to_vec_dot_type(const ggml_bf16_t * x, void * y, int64_t n, enum ggml_type vec_dot_type) {
    if (vec_dot_type == GGML_TYPE_F32) {
        ggml_cpu_bf16_to_fp32(x, (float *) y, n);
        return;
    }

    ggml_from_float_t const from_float = type_traits_cpu[vec_dot_type].from_float;
    const int64_t bs = ggml_blck_size(vec_dot_type);

    float tmp[1024];
    const int64_t chunk = (1024/bs)*bs;
    for (int64_t i = 0; i < n; i += chunk) {
        const int64_t nc = MIN(chunk, n - i);
        ggml_cpu_bf16_to_fp32(x + i, tmp, nc);
        from_float(tmp, (char *) y + (i/bs)*ggml_type_size(vec_dot_type), nc);
    }
}

// apply the scale of a (src[2]) carried by ggml_mul_mat_ext, broadcast over dst
static void ggml_compute_forward_mul_mat_scale(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    const struct ggml_tensor * scale = dst->src[2];
    if (!scale) {
        return;
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const size_t  nb1 = dst->nb[1], nb2 = dst->nb[2], nb3 = dst->nb[3];

    ggml_barrier(params->threadpool);

    const char * sd = (const char *) scale->data;
    const int64_t sne0 = scale->ne[0], sne1 = scale->ne[1], sne2 = scale->ne[2], sne3 = scale->ne[3];
    const int64_t nr = ne1 * ne2 * ne3;
    for (int64_t ir = ith; ir < nr; ir += nth) {
        const int64_t i1 = ir % ne1;
        const int64_t i2 = (ir / ne1) % ne2;
        const int64_t i3 = ir / (ne1 * ne2);
        const size_t so = (i1 % sne1)*scale->nb[1] + (i2 % sne2)*scale->nb[2] + (i3 % sne3)*scale->nb[3];
        if (dst->type == GGML_TYPE_BF16) {
            ggml_bf16_t * dp = (ggml_bf16_t *) ((char *) dst->data + i1*nb1 + i2*nb2 + i3*nb3);
            for (int64_t i0 = 0; i0 < ne0; i0++) {
                dp[i0] = GGML_FP32_TO_BF16(GGML_BF16_TO_FP32(dp[i0]) * *(const float *) (sd + (i0 % sne0)*scale->nb[0] + so));
            }
            continue;
        }
        float * dp = (float *) ((char *) dst->data + i1*nb1 + i2*nb2 + i3*nb3);
        for (int64_t i0 = 0; i0 < ne0; i0++) {
            dp[i0] *= *(const float *) (sd + (i0 % sne0)*scale->nb[0] + so);
        }
    }
}

void ggml_compute_forward_mul_mat(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    // the FWHT writes F32 only, a BF16 dst takes the general path
    const int32_t hint = ggml_get_op_params_i32(dst, 1);
    if (hint == GGML_HINT_SRC0_IS_HADAMARD && !params->use_ref && dst->type == GGML_TYPE_F32) {
        ggml_compute_forward_fwht(params, dst);
        return;
    }

    if (!params->use_ref && ggml_small_mul_mat_eligible(dst)) {
        ggml_small_mul_mat_compute(params, dst);
        ggml_compute_forward_mul_mat_scale(params, dst);
        return;
    }
    if (!params->use_ref && ggml_f32_gemv_eligible(dst)) {
        ggml_f32_gemv_compute(params, dst);
        return;
    }
    if (!params->use_ref && ggml_f32_gemm_eligible(dst)) {
        ggml_f32_gemm_compute(params, dst);
        return;
    }

    // If tiled is supported, it will execute the full op here and we return
    if (ggml_compute_forward_mul_mat_tiled(params, dst)) {
        ggml_compute_forward_mul_mat_scale(params, dst);
        return;
    }

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    enum ggml_type    const vec_dot_type     = type_traits_cpu[src0->type].vec_dot_type;
    ggml_from_float_t const from_float       = type_traits_cpu[vec_dot_type].from_float;
    int64_t           const vec_dot_num_rows = type_traits_cpu[src0->type].nrows;

    // TODO: a more efficient F16 x F16 path can be used here if ggml_prec_get_src(dst, 1) allows converting src1 to F16
    //       the code needs to be refactored to enable this (src1 is currently converted based on vec_dot_type alone)

    GGML_ASSERT(ne0 == ne01);
    GGML_ASSERT(ne1 == ne11);
    GGML_ASSERT(ne2 == ne12);
    GGML_ASSERT(ne3 == ne13);

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(src0->type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16);
    GGML_ASSERT(nb0 == ggml_type_size(dst->type));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    // nb01 >= nb00 - src0 is not transposed
    //   compute by src0 rows

    // TODO: extract to "extra_op"
#if GGML_USE_LLAMAFILE
    // broadcast factors
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    const bool src1_cont = ggml_is_contiguous(src1);

    if (!params->use_ref && src1_cont) {
        for (int64_t i13 = 0; i13 < ne13; i13++)
            for (int64_t i12 = 0; i12 < ne12; i12++)
                if (!llamafile_sgemm(params,
                                     ne01, ne11, ne00/ggml_blck_size(src0->type),
                                     (const char *)src0->data + i12/r2*nb02 + i13/r3*nb03,
                                     nb01/ggml_type_size(src0->type),
                                     (const char *)src1->data + i12*nb12 + i13*nb13,
                                     nb11/ggml_type_size(src1->type),
                                     (char *)dst->data + i12*nb2 + i13*nb3,
                                     nb1/ggml_type_size(dst->type),
                                     src0->type,
                                     src1->type,
                                     dst->type))
                    goto UseGgmlGemm1;
        ggml_compute_forward_mul_mat_scale(params, dst);
        return;
    }
UseGgmlGemm1:;
#endif

    if (src1->type != vec_dot_type) {
        char * wdata = params->wdata;

        const size_t nbw0 = ggml_type_size(vec_dot_type);
        const size_t nbw1 = ggml_row_size(vec_dot_type, ne10);
        const size_t nbw2 = nbw1*ne11;
        const size_t nbw3 = nbw2*ne12;

        assert(params->wsize >= ne13*nbw3);
        // src1 is either packed from F32 or BF16 into vec_dot_type, or widened from F16 or BF16 into the F32 work buffer
        GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16 ||
                    (src1->type == GGML_TYPE_F16 && vec_dot_type == GGML_TYPE_F32));

    #if 0
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = ith; i11 < ne11; i11 += nth) {
                    from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11),
                               (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1),
                                ne10);
                }
            }
        }
    #else
        const int64_t bs = ggml_blck_size(vec_dot_type);

        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    int64_t ne10_block_start = (ith * ne10/bs) / nth;
                    int64_t ne10_block_end   = ((ith + 1) * ne10/bs) / nth;
                    const void * src1_row  = (const char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11 + ne10_block_start*bs*nb10;
                    void       * wdata_row =                    wdata  + i13*nbw3 + i12*nbw2 + i11*nbw1 + ne10_block_start*nbw0;

                    const int64_t ne10_block_size = (ne10_block_end - ne10_block_start) * bs;

                    if (src1->type == GGML_TYPE_F16) {
                        ggml_cpu_fp16_to_fp32((const ggml_fp16_t *) src1_row, (float *) wdata_row, ne10_block_size);
                    } else if (src1->type == GGML_TYPE_BF16) {
                        ggml_cpu_bf16_to_vec_dot_type((const ggml_bf16_t *) src1_row, wdata_row, ne10_block_size, vec_dot_type);
                    } else {
                        from_float((const float *) src1_row, wdata_row, ne10_block_size);
                    }
                }
            }
        }
    #endif
    }

    if (ith == 0) {
        // Every thread starts at ith, so the first unprocessed chunk is nth.  This save a bit of coordination right at the start.
        atomic_store_explicit(&params->threadpool->current_chunk, nth, memory_order_relaxed);
    }

    ggml_barrier(params->threadpool);

#if GGML_USE_LLAMAFILE
    if (!params->use_ref && src1->type != vec_dot_type) {
        const void* wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
        const size_t row_size = ggml_row_size(vec_dot_type, ne10);

        for (int64_t i13 = 0; i13 < ne13; i13++)
            for (int64_t i12 = 0; i12 < ne12; i12++)
                if (!llamafile_sgemm(params,
                                     ne01, ne11, ne00/ggml_blck_size(src0->type),
                                     (const char *)src0->data + i12/r2*nb02 + i13/r3*nb03,
                                     nb01/ggml_type_size(src0->type),
                                     (const char *)wdata + (i12*ne11 + i13*ne12*ne11)*row_size,
                                     row_size/ggml_type_size(vec_dot_type),
                                     (char *)dst->data + i12*nb2 + i13*nb3,
                                     nb1/ggml_type_size(dst->type),
                                     src0->type,
                                     vec_dot_type,
                                     dst->type))
                    goto UseGgmlGemm2;
        ggml_compute_forward_mul_mat_scale(params, dst);
        return;
    }
UseGgmlGemm2:;
#endif

    // This is the size of the first dimension of the result, so we can iterate that way. (see the ASSERT above, these are the same numbers)
    const int64_t nr0 = ne0;

    // This is the size of the rest of the dimensions of the result
    const int64_t nr1 = ne1 * ne2 * ne3;

    // Now select a reasonable chunk size.
    int chunk_size = 16;

    // We need to step up the size if it's small
    if (nr0 == 1 || nr1 == 1) {
#if defined(__s390x__)
        chunk_size = 1024;
#else
        chunk_size = 64;
#endif
    }

    // distribute the work across the inner or outer loop based on which one is larger
    // The number of chunks in the 0/1 dim.
    // CEIL(nr0/chunk_size)
    int64_t nchunk0 = (nr0 + chunk_size - 1) / chunk_size;
    int64_t nchunk1 = (nr1 + chunk_size - 1) / chunk_size;

    // If the chunking is poor for the number of threads on this setup, scrap the whole plan.  Re-chunk it by thread.
    //   Also, chunking by thread was measured to have perform better on NUMA systems.  See https://github.com/ggml-org/llama.cpp/pull/6915
    //   In theory, chunking should be just as useful on NUMA and non NUMA systems, but testing disagreed with that.
    if (nchunk0 * nchunk1 < nth * 4 || ggml_is_numa()) {
        // distribute the thread work across the inner or outer loop based on which one is larger
        nchunk0 = nr0 > nr1 ? nth : 1; // parallelize by src0 rows
        nchunk1 = nr0 > nr1 ? 1 : nth; // parallelize by src1 rows
    }

    // The number of elements in each chunk
    const int64_t dr0 = GGML_PAD((nr0 + nchunk0 - 1) / nchunk0, vec_dot_num_rows);
    const int64_t dr1 = GGML_PAD((nr1 + nchunk1 - 1) / nchunk1, vec_dot_num_rows);

    // The first chunk comes from our thread_id, the rest will get auto-assigned.
    int current_chunk = ith;

    while (current_chunk < nchunk0 * nchunk1) {
        const int64_t ith0 = current_chunk % nchunk0;
        const int64_t ith1 = current_chunk / nchunk0;

        const int64_t ir0_start = dr0 * ith0;
        const int64_t ir0_end = MIN(ir0_start + dr0, nr0);

        const int64_t ir1_start = dr1 * ith1;
        const int64_t ir1_end = MIN(ir1_start + dr1, nr1);

        // dot kernels can handle 1 row and col at a time, but mmla kernels can process 2 rows and cols
        int64_t num_rows_per_vec_dot = vec_dot_num_rows;

        // these checks are needed to avoid crossing dim1 boundaries
        // can be optimized, but the logic would become more complicated, so keeping it like this for simplicity
        if ((nr0 % 2 != 0) || (ne11 % 2 != 0) || ((ir0_end - ir0_start) % 2 != 0) || ((ir1_end - ir1_start) % 2 != 0)) {
            num_rows_per_vec_dot = 1;
        }
        // the 2-row (mmla) store de-interleaves F32 values, a BF16 dst is stored one row at a time
        if (dst->type != GGML_TYPE_F32) {
            num_rows_per_vec_dot = 1;
        }
        ggml_compute_forward_mul_mat_one_chunk(params, dst, src0->type, num_rows_per_vec_dot, ir0_start, ir0_end, ir1_start, ir1_end);

        if (nth >= nchunk0 * nchunk1) {
            break;
        }

        current_chunk = atomic_fetch_add_explicit(&params->threadpool->current_chunk, 1, memory_order_relaxed);
    }

    ggml_compute_forward_mul_mat_scale(params, dst);
}

// ggml_compute_forward_mul_mat_id

#define MMID_MATRIX_ROW(row_id, i1) matrix_rows[(row_id)*ids->ne[0]*ids->ne[1] + (i1)]

struct mmid_row_mapping {
    int32_t i1;
    int32_t i2;
};

static void ggml_compute_forward_mul_mat_id_one_chunk(
    struct ggml_tensor * dst,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * ids,
    const int64_t cur_a,
    const int64_t ir0_start,
    const int64_t ir0_end,
    const int64_t ir1_start,
    const int64_t ir1_end,
    const char * src0_cur,
    const struct mmid_row_mapping * matrix_rows,
    const size_t row_size,
    const bool src1_cont,
    const void * wdata) {

    GGML_TENSOR_BINARY_OP_LOCALS

    const enum ggml_type type = src0->type;

    ggml_vec_dot_t const vec_dot      = type_traits_cpu[type].vec_dot;
    enum ggml_type const vec_dot_type = type_traits_cpu[type].vec_dot_type;
    // stores the result: F32 is copied, BF16 is rounded
    ggml_from_float_t const from_float_dst = type_traits_cpu[dst->type].from_float;

    const int64_t blck_0 = 16;
    const int64_t blck_1 = 16;

    float tmp[16];

    for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += blck_1) {
        for (int64_t iir0 = ir0_start; iir0 < ir0_end; iir0 += blck_0) {
            for (int64_t ir1 = iir1; ir1 < iir1 + blck_1 && ir1 < ir1_end; ++ir1) {
                const int64_t _i12 = ir1; // logical row index for this expert

                struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, _i12);
                const int id       = row_mapping.i1; // selected expert index

                const int64_t  i11 = id % ne11;
                const int64_t  i12 = row_mapping.i2; // row index in src1

                const int64_t  i1 = id;  // selected expert index
                const int64_t  i2 = i12; // row

                // desc: when src1 is not a contiguous memory block we have to calculate the offset using the strides
                //       if it is, then we have either copied the data to params->wdata and made it contiguous or we are using
                //       the original src1 data pointer, so we should index using the indices directly
                // TODO: this is a bit of a hack, we should probably have a better way to handle this
                const char * src1_col = (const char *) wdata +
                    (src1_cont || src1->type != vec_dot_type
                    ? (i11      + i12*ne11)*row_size
                    : (i11*nb11 + i12*nb12));

                char * dst_col = (char *) dst->data + (i1*nb1 + i2*nb2);

                for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ++ir0) {
                    vec_dot(ne00, &tmp[ir0 - iir0], 0, src0_cur + ir0*nb01, 0, src1_col, 0, 1);
                }

                from_float_dst(tmp, dst_col + iir0*nb0, MIN(iir0 + blck_0, ir0_end) - iir0);
            }
        }
    }
}

static void * incr_ptr_aligned(void ** p, size_t size, size_t align) {

    void * ptr = *p;
    ptr = (void *) GGML_PAD((uintptr_t) ptr, align);
    *p = (void *) ((char *) ptr + size);
    return ptr;
}

// apply the scale of as (src[3]) carried by ggml_mul_mat_id_ext: per-tensor [1],
// per-expert [n_expert] or per-channel-per-expert [n_out, n_expert], indexed via ids
static void ggml_compute_forward_mul_mat_id_scale(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    const struct ggml_tensor * scale = dst->src[3];
    if (!scale) {
        return;
    }

    const struct ggml_tensor * ids = dst->src[2];

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2];
    const int64_t ne02 = dst->src[0]->ne[2];
    const size_t  nb1 = dst->nb[1], nb2 = dst->nb[2];

    ggml_barrier(params->threadpool);

    const char * sd = (const char *) scale->data;
    const bool per_ch_exp = scale->ne[0] == ne0 && scale->ne[1] == ne02;
    const bool per_expert = ggml_nelements(scale) == ne02;
    const int64_t nr = ne1 * ne2;
    for (int64_t ir = ith; ir < nr; ir += nth) {
        const int64_t i1 = ir % ne1;
        const int64_t i2 = ir / ne1;
        const int32_t expert = *(const int32_t *) ((const char *) ids->data + i1*ids->nb[0] + i2*ids->nb[1]);
        if (expert < 0) {
            continue;
        }
        if (dst->type == GGML_TYPE_BF16) {
            ggml_bf16_t * dp = (ggml_bf16_t *) ((char *) dst->data + i1*nb1 + i2*nb2);
            for (int64_t i0 = 0; i0 < ne0; i0++) {
                const float s = *(const float *) (sd + (per_ch_exp ? expert*scale->nb[1] + i0*scale->nb[0] : per_expert ? expert*scale->nb[0] : 0));
                dp[i0] = GGML_FP32_TO_BF16(GGML_BF16_TO_FP32(dp[i0]) * s);
            }
            continue;
        }
        float * dp = (float *) ((char *) dst->data + i1*nb1 + i2*nb2);
        if (per_ch_exp) {
            const char * sp = sd + expert*scale->nb[1];
            for (int64_t i0 = 0; i0 < ne0; i0++) {
                dp[i0] *= *(const float *) (sp + i0*scale->nb[0]);
            }
        } else {
            const float s = *(const float *) (sd + (per_expert ? expert*scale->nb[0] : 0));
            for (int64_t i0 = 0; i0 < ne0; i0++) {
                dp[i0] *= s;
            }
        }
    }
}


// decode fast path: one token, F32 activations. Each thread quantizes its own copy, so no barrier is needed
static bool ggml_mmid_decode_fast(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    static int en = -1;
    if (en < 0) { const char * e = getenv("GGML_MMID_FAST"); en = !(e && e[0] == '0'); }
    if (!en || params->use_ref) { return false; }

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * ids  = dst->src[2];

    if (dst->src[3] != NULL || ids->type != GGML_TYPE_I32 || ids->ne[1] != 1 || ids->ne[2] != 1) { return false; }
    if (src1->type != GGML_TYPE_F32 || src1->ne[2] != 1 || src1->ne[3] != 1 || src0->ne[3] != 1) { return false; }

    const enum ggml_type type = src0->type;
    const enum ggml_type vdt  = type_traits_cpu[type].vec_dot_type;
    ggml_from_float_t const from_float = type_traits_cpu[vdt].from_float;
    ggml_vec_dot_t    const vec_dot    = type_traits_cpu[type].vec_dot;
    if (vdt == GGML_TYPE_F32 || !from_float || !vec_dot) { return false; }
    if (src0->nb[0] != ggml_type_size(type) || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) { return false; }

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne11 = src1->ne[1];
    if (src1->ne[0] != ne00 || ne11 > 32) { return false; }

    const size_t row_size = ggml_row_size(vdt, ne00);
    if ((size_t) ne11 * row_size > 32768) { return false; }

    char buf[32768] __attribute__((aligned(64)));
    uint32_t done = 0;

    const int     ith   = params->ith;
    const int     nth   = params->nth;
    const int64_t n_ids = ids->ne[0];
    const int64_t blck  = 16;
    const int64_t nbr   = (ne01 + blck - 1) / blck;
    const int64_t nblk  = n_ids * nbr;
    const int64_t b0    = nblk * ith / nth;
    const int64_t b1    = nblk * (ith + 1) / nth;

    for (int64_t b = b0; b < b1; ++b) {
        const int64_t id = b / nbr;
        const int64_t r0 = (b % nbr) * blck;
        const int64_t r1 = MIN(r0 + blck, ne01);
        const int32_t ex = *(const int32_t *) ((const char *) ids->data + id * ids->nb[0]);
        float * dst_col = (float *) ((char *) dst->data + id * dst->nb[1]);

        if (ex < 0) {
            memset(dst_col + r0, 0, (r1 - r0) * sizeof(float));
            continue;
        }

        const int64_t i11 = id % ne11;
        if (!(done & (1u << i11))) {
            from_float((const float *) ((const char *) src1->data + i11 * src1->nb[1]), buf + i11 * row_size, ne00);
            done |= 1u << i11;
        }

        const char * src0_cur = (const char *) src0->data + ex * src0->nb[2];
        float tmp[16];
        for (int64_t r = r0; r < r1; ++r) {
            vec_dot(ne00, &tmp[r - r0], 0, src0_cur + r * src0->nb[1], 0, buf + i11 * row_size, 0, 1);
        }
        memcpy(dst_col + r0, tmp, (r1 - r0) * sizeof(float));
    }
    return true;
}

static void ggml_compute_forward_mul_mat_id(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * ids = dst->src[2];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const enum ggml_type type = src0->type;

    const bool src1_cont = ggml_is_contiguous(src1);

    enum ggml_type    const vec_dot_type = type_traits_cpu[type].vec_dot_type;
    ggml_from_float_t const from_float   = type_traits_cpu[vec_dot_type].from_float;

    // TODO: a more efficient F16 x F16 path can be used here if ggml_prec_get_src(dst, 1) allows converting src1 to F16
    //       the code needs to be refactored to enable this (src1 is currently converted based on vec_dot_type alone)

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16);
    GGML_ASSERT(nb0 == ggml_type_size(dst->type));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    if (ggml_mmid_decode_fast(params, dst)) {
        return;
    }

    // row groups
    const int n_ids = ids->ne[0]; // n_expert_used
    const int n_as  = ne02;       // n_expert

    void * wdata_cur = params->wdata;

    if (src1->type != vec_dot_type) {
        incr_ptr_aligned(&wdata_cur, ggml_row_size(vec_dot_type, ggml_nelements(src1)), sizeof(int64_t));
    }

    int64_t * matrix_row_counts = // [n_as]
        incr_ptr_aligned(&wdata_cur, n_as*sizeof(int64_t), sizeof(int64_t));

    struct mmid_row_mapping * matrix_rows = // [n_as][ids->ne[0]*ids->ne[1]]
        incr_ptr_aligned(&wdata_cur, n_as*ids->ne[0]*ids->ne[1]*sizeof(struct mmid_row_mapping), sizeof(int64_t));

    char (*atomic_current_chunk)[CACHE_LINE_SIZE] = // [n_as]
        incr_ptr_aligned(&wdata_cur, CACHE_LINE_SIZE * n_as, CACHE_LINE_SIZE);

    // Tiled matmul (see tiled.h); per-thread work buffers, 0 bytes when disabled. The
    // reservation is unconditional, the per expert eligibility is decided at dispatch time
    char * tiled_scratch = incr_ptr_aligned(&wdata_cur, ggml_tiled_wdata_size(nth, dst), 64);

    GGML_ASSERT(params->wsize >= (size_t)((char *) wdata_cur - (char *) params->wdata));

    if (src1->type != vec_dot_type) {
        char * wdata = params->wdata;

        const size_t nbw0 = ggml_type_size(vec_dot_type);
        const size_t nbw1 = ggml_row_size(vec_dot_type, ne10);
        const size_t nbw2 = nbw1*ne11;
        const size_t nbw3 = nbw2*ne12;

        assert(params->wsize >= ne13*nbw3);
        GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);

#if 0
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = ith; i12 < ne12; i12 += nth) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11),
                               (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1),
                               ne10);
                }
            }
        }
#else
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    size_t bs = ggml_blck_size(vec_dot_type);
                    int64_t ne10_block_start = (ith * ne10/bs) / nth;
                    int64_t ne10_block_end   = ((ith + 1) * ne10/bs) / nth;
                    const void * src1_row  = (const char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11 + ne10_block_start*bs*nb10;
                    void       * wdata_row =                    wdata  + i13*nbw3 + i12*nbw2 + i11*nbw1 + ne10_block_start*nbw0;
                    if (src1->type == GGML_TYPE_BF16) {
                        ggml_cpu_bf16_to_vec_dot_type((const ggml_bf16_t *) src1_row, wdata_row, (ne10_block_end - ne10_block_start) * bs, vec_dot_type);
                    } else {
                        from_float((const float *) src1_row, wdata_row, (ne10_block_end - ne10_block_start) * bs);
                    }
                }
            }
        }
#endif
    }

    if (ith == 0) {
        // initialize matrix_row_counts
        memset(matrix_row_counts, 0, n_as*sizeof(int64_t));

        // group rows by src0 matrix
        for (int64_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
            for (int id = 0; id < n_ids; ++id) {
                const int32_t i02 = *(const int32_t *) ((const char *) ids->data + iid1*ids->nb[1] + id*ids->nb[0]);

                GGML_ASSERT(i02 == -1 || (i02 >= 0 && i02 < n_as));

                if (i02 == -1) {
                    memset((char *) dst->data + id*nb1 + iid1*nb2, 0, ne0*nb0);
                    continue;
                }

                MMID_MATRIX_ROW(i02, matrix_row_counts[i02]) = (struct mmid_row_mapping) {id, iid1};
                matrix_row_counts[i02] += 1;
            }
        }
    }

    // reset current_chunk
    for (int cur_a = ith; cur_a < n_as; cur_a += nth) {
        atomic_int * current_chunk_ctr = (atomic_int *)(atomic_current_chunk + cur_a);
        *current_chunk_ctr = nth;
    }

    ggml_barrier(params->threadpool);

    for (int cur_a = 0; cur_a < n_as; ++cur_a) {
        const int64_t cne1 = matrix_row_counts[cur_a];

        if (cne1 == 0) {
            continue;
        }

        // tiled takes over if profitable for this expert (see tiled.h)
        if (ggml_compute_forward_mul_mat_id_tiled(params, dst, cur_a, cne1, (const int32_t *) &MMID_MATRIX_ROW(cur_a, 0), tiled_scratch)) {
            continue;
        }

        const char * src0_cur = (const char *) src0->data + cur_a * nb02;
        const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
        const size_t row_size = ggml_row_size(vec_dot_type, ne10);

        const int64_t nr0 = ne01;
        const int64_t nr1 = cne1;

        int chunk_size = 16;
        if (nr0 == 1 || nr1 == 1) {
            chunk_size = 64;
        }

        // disable for NUMA
        const bool disable_chunking = ggml_is_numa();

        int64_t nchunk0 = (nr0 + chunk_size - 1) / chunk_size;
        int64_t nchunk1 = (nr1 + chunk_size - 1) / chunk_size;

        if (nchunk0 * nchunk1 < nth * 4 || disable_chunking) {
            nchunk0 = nr0 > nr1 ? nth : 1;
            nchunk1 = nr0 > nr1 ? 1 : nth;
        }

        const int64_t dr0 = (nr0 + nchunk0 - 1) / nchunk0;
        const int64_t dr1 = (nr1 + nchunk1 - 1) / nchunk1;

        int current_chunk = ith;

        atomic_int * current_chunk_ctr = (atomic_int *)(atomic_current_chunk + cur_a);

        while (current_chunk < nchunk0 * nchunk1) {
            const int64_t ith0 = current_chunk % nchunk0;
            const int64_t ith1 = current_chunk / nchunk0;

            const int64_t ir0_start = dr0 * ith0;
            const int64_t ir0_end = MIN(ir0_start + dr0, nr0);

            const int64_t ir1_start = dr1 * ith1;
            const int64_t ir1_end = MIN(ir1_start + dr1, nr1);

            ggml_compute_forward_mul_mat_id_one_chunk(
                dst, src0, src1, ids, cur_a,
                ir0_start, ir0_end, ir1_start, ir1_end,
                src0_cur, matrix_rows, row_size, src1_cont, wdata
            );

            if (nth >= nchunk0 * nchunk1) {
                break;
            }

            current_chunk = atomic_fetch_add_explicit(current_chunk_ctr, 1, memory_order_relaxed);
        }
    }

    ggml_compute_forward_mul_mat_id_scale(params, dst);
}

/////////////////////////////////

static void ggml_compute_forward(struct ggml_compute_params * params, struct ggml_tensor * tensor) {
    GGML_ASSERT(params);

    if (tensor->op == GGML_OP_NONE || ggml_is_empty(tensor)) {
        return;
    }

    // extra_buffer op?
    if (ggml_cpu_extra_compute_forward(params, tensor)) {
        if (tensor->op == GGML_OP_MUL_MAT) {
            ggml_compute_forward_mul_mat_scale(params, tensor);
        } else if (tensor->op == GGML_OP_MUL_MAT_ID) {
            ggml_compute_forward_mul_mat_id_scale(params, tensor);
        }
        return;
    }

    switch (tensor->op) {
        case GGML_OP_DUP:
            {
                ggml_compute_forward_dup(params, tensor);
            } break;
        case GGML_OP_ADD:
            {
                ggml_compute_forward_add(params, tensor);
            } break;
        case GGML_OP_ADD_ID:
            {
                ggml_compute_forward_add_id(params, tensor);
            } break;
        case GGML_OP_ACC:
            {
                ggml_compute_forward_acc(params, tensor);
            } break;
        case GGML_OP_SUB:
            {
                ggml_compute_forward_sub(params, tensor);
            } break;
        case GGML_OP_MUL:
            {
                ggml_compute_forward_mul(params, tensor);
            } break;
        case GGML_OP_DIV:
            {
                ggml_compute_forward_div(params, tensor);
            } break;
        case GGML_OP_SQR:
            {
                ggml_compute_forward_sqr(params, tensor);
            } break;
        case GGML_OP_SQRT:
            {
                ggml_compute_forward_sqrt(params, tensor);
            } break;
        case GGML_OP_LOG:
            {
                ggml_compute_forward_log(params, tensor);
            } break;
        case GGML_OP_SIN:
            {
                ggml_compute_forward_sin(params, tensor);
            } break;
        case GGML_OP_COS:
            {
                ggml_compute_forward_cos(params, tensor);
            } break;
        case GGML_OP_SUM:
            {
                ggml_compute_forward_sum(params, tensor);
            } break;
        case GGML_OP_SUM_ROWS:
            {
                ggml_compute_forward_sum_rows(params, tensor);
            } break;
        case GGML_OP_CUMSUM:
            {
                ggml_compute_forward_cumsum(params, tensor);
            } break;
        case GGML_OP_MEAN:
            {
                ggml_compute_forward_mean(params, tensor);
            } break;
        case GGML_OP_ARGMAX:
            {
                ggml_compute_forward_argmax(params, tensor);
            } break;
        case GGML_OP_COUNT_EQUAL:
            {
                ggml_compute_forward_count_equal(params, tensor);
            } break;
        case GGML_OP_REPEAT:
            {
                ggml_compute_forward_repeat(params, tensor);
            } break;
        case GGML_OP_REPEAT_BACK:
            {
                ggml_compute_forward_repeat_back(params, tensor);
            } break;
        case GGML_OP_CONCAT:
            {
                ggml_compute_forward_concat(params, tensor);
            } break;
        case GGML_OP_SILU_BACK:
            {
                ggml_compute_forward_silu_back(params, tensor);
            } break;
        case GGML_OP_SIGMOID_BACK:
            {
                ggml_compute_forward_sigmoid_back(params, tensor);
            } break;
        case GGML_OP_NORM:
            {
                ggml_compute_forward_norm(params, tensor);
            } break;
        case GGML_OP_RMS_NORM:
            {
                ggml_compute_forward_rms_norm(params, tensor);
            } break;
        case GGML_OP_RMS_NORM_BACK:
            {
                ggml_compute_forward_rms_norm_back(params, tensor);
            } break;
        case GGML_OP_GROUP_NORM:
            {
                ggml_compute_forward_group_norm(params, tensor);
            } break;
        case GGML_OP_L2_NORM:
            {
                ggml_compute_forward_l2_norm(params, tensor);
            } break;
        case GGML_OP_MUL_MAT:
            {
                ggml_compute_forward_mul_mat(params, tensor);
            } break;
        case GGML_OP_MUL_MAT_ID:
            {
                ggml_compute_forward_mul_mat_id(params, tensor);
            } break;
        case GGML_OP_OUT_PROD:
            {
                ggml_compute_forward_out_prod(params, tensor);
            } break;
        case GGML_OP_SCALE:
            {
                ggml_compute_forward_scale(params, tensor);
            } break;
        case GGML_OP_SET:
            {
                ggml_compute_forward_set(params, tensor);
            } break;
        case GGML_OP_CPY:
            {
                ggml_compute_forward_cpy(params, tensor);
            } break;
        case GGML_OP_CONT:
            {
                ggml_compute_forward_cont(params, tensor);
            } break;
        case GGML_OP_GET_ROWS:
            {
                ggml_compute_forward_get_rows(params, tensor);
            } break;
        case GGML_OP_GET_ROWS_BACK:
            {
                ggml_compute_forward_get_rows_back(params, tensor);
            } break;
        case GGML_OP_SET_ROWS:
            {
                ggml_compute_forward_set_rows(params, tensor);
            } break;
        case GGML_OP_DIAG:
            {
                ggml_compute_forward_diag(params, tensor);
            } break;
        case GGML_OP_SOFT_MAX:
            {
                ggml_compute_forward_soft_max(params, tensor);
            } break;
        case GGML_OP_SOFT_MAX_BACK:
            {
                ggml_compute_forward_soft_max_ext_back(params, tensor);
            } break;
        case GGML_OP_ROPE:
            {
                ggml_compute_forward_rope(params, tensor);
            } break;
        case GGML_OP_ROPE_BACK:
            {
                ggml_compute_forward_rope_back(params, tensor);
            } break;
        case GGML_OP_CLAMP:
            {
                ggml_compute_forward_clamp(params, tensor);
            } break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_compute_forward_conv_transpose_1d(params, tensor);
            } break;
        case GGML_OP_IM2COL:
            {
                ggml_compute_forward_im2col(params, tensor);
            } break;
        case GGML_OP_IM2COL_BACK:
            {
                ggml_compute_forward_im2col_back_f32(params, tensor);
            } break;
        case GGML_OP_IM2COL_3D:
            {
                ggml_compute_forward_im2col_3d(params, tensor);
            } break;
        case GGML_OP_COL2IM_1D:
            {
                ggml_compute_forward_col2im_1d(params, tensor);
            } break;
        case GGML_OP_CONV_2D:
            {
                ggml_compute_forward_conv_2d(params, tensor);
            } break;
        case GGML_OP_CONV_3D:
            {
                ggml_compute_forward_conv_3d(params, tensor);
            } break;
        case GGML_OP_CONV_2D_DW:
            {
                ggml_compute_forward_conv_2d_dw(params, tensor);
            } break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            {
                ggml_compute_forward_conv_transpose_2d(params, tensor);
            } break;
        case GGML_OP_POOL_1D:
            {
                ggml_compute_forward_pool_1d(params, tensor);
            } break;
        case GGML_OP_POOL_2D:
            {
                ggml_compute_forward_pool_2d(params, tensor);
            } break;
        case GGML_OP_POOL_2D_BACK:
            {
                ggml_compute_forward_pool_2d_back(params, tensor);
            } break;
        case GGML_OP_UPSCALE:
            {
                ggml_compute_forward_upscale(params, tensor);
            } break;
        case GGML_OP_PAD:
            {
                ggml_compute_forward_pad(params, tensor);
            } break;
        case GGML_OP_PAD_REFLECT_1D:
            {
                ggml_compute_forward_pad_reflect_1d(params, tensor);
            } break;
        case GGML_OP_ROLL:
            {
                ggml_compute_forward_roll(params, tensor);
            } break;
        case GGML_OP_ARANGE:
            {
                ggml_compute_forward_arange(params, tensor);
            } break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            {
                ggml_compute_forward_timestep_embedding(params, tensor);
            } break;
        case GGML_OP_ARGSORT:
            {
                ggml_compute_forward_argsort(params, tensor);
            } break;
        case GGML_OP_TOP_K:
            {
                ggml_compute_forward_top_k(params, tensor);
            } break;
        case GGML_OP_LEAKY_RELU:
            {
                ggml_compute_forward_leaky_relu(params, tensor);
            } break;
        case GGML_OP_TRI:
            {
                ggml_compute_forward_tri(params, tensor);
            } break;
        case GGML_OP_FILL:
            {
                ggml_compute_forward_fill(params, tensor);
            } break;
        case GGML_OP_SLEEP:
            {
                ggml_compute_forward_sleep(params, tensor);
            } break;
        case GGML_OP_FLASH_ATTN_EXT:
            {
                ggml_compute_forward_flash_attn_ext(params, tensor);
            } break;
        case GGML_OP_FLASH_ATTN_BACK:
            {
                int32_t t = ggml_get_op_params_i32(tensor, 0);
                GGML_ASSERT(t == 0 || t == 1);
                bool masked = t != 0;
                ggml_compute_forward_flash_attn_back(params, masked, tensor);
            } break;
        case GGML_OP_SSM_CONV:
            {
                ggml_compute_forward_ssm_conv(params, tensor);
            } break;
        case GGML_OP_SSM_SCAN:
            {
                ggml_compute_forward_ssm_scan(params, tensor);
            } break;
        case GGML_OP_WIN_PART:
            {
                ggml_compute_forward_win_part(params, tensor);
            } break;
        case GGML_OP_WIN_UNPART:
            {
                ggml_compute_forward_win_unpart(params, tensor);
            } break;
        case GGML_OP_UNARY:
            {
                ggml_compute_forward_unary(params, tensor);
            } break;
        case GGML_OP_GLU:
            {
                ggml_compute_forward_glu(params, tensor);
            } break;
        case GGML_OP_GET_REL_POS:
            {
                ggml_compute_forward_get_rel_pos(params, tensor);
            } break;
        case GGML_OP_ADD_REL_POS:
            {
                ggml_compute_forward_add_rel_pos(params, tensor);
            } break;
        case GGML_OP_RWKV_WKV6:
            {
                ggml_compute_forward_rwkv_wkv6(params, tensor);
            } break;
        case GGML_OP_GATED_LINEAR_ATTN:
            {
                ggml_compute_forward_gla(params, tensor);
            } break;
        case GGML_OP_RWKV_WKV7:
            {
                ggml_compute_forward_rwkv_wkv7(params, tensor);
            } break;
        case GGML_OP_SOLVE_TRI:
            {
                ggml_compute_forward_solve_tri(params, tensor);
            } break;
        case GGML_OP_GATED_DELTA_NET:
            {
                ggml_compute_forward_gated_delta_net(params, tensor);
            } break;
        case GGML_OP_LIGHTNING_INDEXER:
            {
                ggml_compute_forward_lightning_indexer(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_COMB:
            {
                ggml_compute_forward_dsv4_hc_comb(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_PRE:
            {
                ggml_compute_forward_dsv4_hc_pre(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_POST:
            {
                ggml_compute_forward_dsv4_hc_post(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_POST_X:
            {
                ggml_compute_forward_dsv4_hc_post_x(params, tensor);
            } break;
        case GGML_OP_DCONV_CAUSAL:
            {
                ggml_compute_forward_dconv_causal(params, tensor);
            } break;
        case GGML_OP_TOP_K_MASK:
            {
                ggml_compute_forward_top_k_mask(params, tensor);
            } break;
        case GGML_OP_MAP_CUSTOM1:
            {
                ggml_compute_forward_map_custom1(params, tensor);
            }
            break;
        case GGML_OP_MAP_CUSTOM2:
            {
                ggml_compute_forward_map_custom2(params, tensor);
            }
            break;
        case GGML_OP_MAP_CUSTOM3:
            {
                ggml_compute_forward_map_custom3(params, tensor);
            }
            break;
        case GGML_OP_CUSTOM:
            {
                ggml_compute_forward_custom(params, tensor);
            }
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            {
                ggml_compute_forward_cross_entropy_loss(params, tensor);
            }
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            {
                ggml_compute_forward_cross_entropy_loss_back(params, tensor);
            }
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            {
                ggml_compute_forward_opt_step_adamw(params, tensor);
            }
            break;
        case GGML_OP_OPT_STEP_SGD:
            {
                ggml_compute_forward_opt_step_sgd(params, tensor);
            }
            break;
        case GGML_OP_NONE:
            {
                // nop
            } break;
        case GGML_OP_RESHAPE:
            {
                // nop
            } break;
        case GGML_OP_PERMUTE:
            {
                // nop
            } break;
        case GGML_OP_VIEW:
            {
                // nop
            } break;
        case GGML_OP_TRANSPOSE:
            {
                // nop
            } break;
        case GGML_OP_COUNT:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// Android's libc implementation "bionic" does not support setting affinity
#if defined(__gnu_linux__)
static void set_numa_thread_affinity(int thread_n) {
    if (!ggml_is_numa()) {
        return;
    }

    int node_num;
    int rv;
    size_t setsize = CPU_ALLOC_SIZE(g_state.numa.total_cpus);

    switch(g_state.numa.numa_strategy) {
        case GGML_NUMA_STRATEGY_DISTRIBUTE:
            // run thread on node_num thread_n / (threads per node)
            node_num = thread_n % g_state.numa.n_nodes;
            break;
        case GGML_NUMA_STRATEGY_ISOLATE:
            // run thread on current_node
            node_num = g_state.numa.current_node;
            break;
        case GGML_NUMA_STRATEGY_NUMACTL:
            // use the cpuset that numactl gave us
            rv = pthread_setaffinity_np(pthread_self(), setsize, &g_state.numa.cpuset);
            if (rv) {
                fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n",strerror(rv));
            }
            return;
        default:
            return;
    }

    struct ggml_numa_node * node = &g_state.numa.nodes[node_num];

    cpu_set_t * cpus = CPU_ALLOC(g_state.numa.total_cpus);
    CPU_ZERO_S(setsize, cpus);
    for (size_t i = 0; i < node->n_cpus; ++i) {
        CPU_SET_S(node->cpus[i], setsize, cpus);
    }

    rv = pthread_setaffinity_np(pthread_self(), setsize, cpus);
    if (rv) {
            fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n", strerror(rv));
    }

    CPU_FREE(cpus);
}

static void clear_numa_thread_affinity(void) {
    if (!ggml_is_numa()) {
        return;
    }

    size_t setsize = CPU_ALLOC_SIZE(g_state.numa.total_cpus);

    cpu_set_t * cpus = CPU_ALLOC(g_state.numa.total_cpus);
    CPU_ZERO_S(setsize, cpus);
    for (unsigned i = 0; i < g_state.numa.total_cpus; ++i) {
        CPU_SET_S(i, setsize, cpus);
    }

    int rv = pthread_setaffinity_np(pthread_self(), setsize, cpus);
    if (rv) {
        fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n", strerror(rv));
    }

    CPU_FREE(cpus);
}
#else
// TODO: Windows etc.
// (the linux implementation may also work on BSD, someone should test)
static void set_numa_thread_affinity(int thread_n) { UNUSED(thread_n);  }
static void clear_numa_thread_affinity(void) {}
#endif

static int ggml_get_n_tasks(struct ggml_tensor * node, int n_threads) {
    int n_tasks = 0;

    if (ggml_is_empty(node)) {
        // no need to multi-thread a no-op
        n_tasks = 1;
        return n_tasks;
    }

    switch (node->op) {
        case GGML_OP_CPY:
        case GGML_OP_DUP:
        case GGML_OP_CONT:
        case GGML_OP_ADD:
        case GGML_OP_ADD_ID:
        case GGML_OP_ACC:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
        case GGML_OP_FILL:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_SUB:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_SUM_ROWS:
            {
                n_tasks = n_threads;   // rows are split over the threads (ops.cpp)
            } break;
        case GGML_OP_SUM:
        case GGML_OP_MEAN:
        case GGML_OP_ARGMAX:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_COUNT_EQUAL:
        case GGML_OP_SOLVE_TRI:
        case GGML_OP_GATED_DELTA_NET:
        case GGML_OP_DSV4_HC_COMB:
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
        case GGML_OP_DSV4_HC_POST_X:
        case GGML_OP_DCONV_CAUSAL:
        case GGML_OP_TOP_K_MASK:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_REPEAT:
            {
                // f32: dst rows split over the threads (ops.cpp); a 2048x4x512 prefill REPEAT took 0.7 ms on one thread
                n_tasks = node->type == GGML_TYPE_F32 ? n_threads : 1;
            } break;
        case GGML_OP_REPEAT_BACK:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_SLEEP:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(node)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    {
                        n_tasks = 1;
                    } break;

                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_XIELU:
                    {
                        n_tasks = n_threads;
                    } break;
                default:
                    GGML_ABORT("fatal error");
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(node)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    {
                        n_tasks = n_threads;
                    } break;
                default:
                    GGML_ABORT("fatal error");
            }
            break;
        case GGML_OP_SILU_BACK:
        case GGML_OP_SIGMOID_BACK:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_RMS_NORM_BACK:
        case GGML_OP_L2_NORM:
        case GGML_OP_GROUP_NORM:
        case GGML_OP_CONCAT:
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_OUT_PROD:
        case GGML_OP_SET_ROWS:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_GET_ROWS:
            {
                // waking the other threads costs more than a small lookup, e.g. when this is the only CPU node of an offloaded model
                n_tasks = ggml_nelements(node) >= 262144 ? n_threads : 1;
            } break;
        case GGML_OP_SCALE:
        case GGML_OP_SET:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_GET_ROWS_BACK:
        case GGML_OP_DIAG:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_SOFT_MAX_BACK:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
        case GGML_OP_ADD_REL_POS:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_CLAMP:
            {
                n_tasks = 1; //TODO
            } break;
        case GGML_OP_SOFT_MAX:
            {
                n_tasks = MIN(n_threads, ggml_nrows(node->src[0]));
            } break;
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_BACK:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
        case GGML_OP_CONV_3D:
        case GGML_OP_CONV_2D_DW:
        case GGML_OP_COL2IM_1D:
        case GGML_OP_CONV_TRANSPOSE_1D:
        case GGML_OP_CONV_TRANSPOSE_2D:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
        case GGML_OP_POOL_2D_BACK:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ROLL:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_FLASH_ATTN_BACK:
        case GGML_OP_SSM_CONV:
        case GGML_OP_SSM_SCAN:
        case GGML_OP_LIGHTNING_INDEXER:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            {
                const int64_t n_heads = node->src[1]->ne[1];
                n_tasks = MIN(n_threads, n_heads);
            } break;
        case GGML_OP_WIN_PART:
        case GGML_OP_WIN_UNPART:
        case GGML_OP_GET_REL_POS:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_MAP_CUSTOM1:
            {
                struct ggml_map_custom1_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_MAP_CUSTOM2:
            {
                struct ggml_map_custom2_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_MAP_CUSTOM3:
            {
                struct ggml_map_custom3_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_CUSTOM:
            {
                struct ggml_custom_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_NONE:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_COUNT:
            {
                GGML_ABORT("fatal error");
            }
        default:
            {
                fprintf(stderr, "%s: op not implemented: ", __func__);
                if (node->op < GGML_OP_COUNT) {
                    fprintf(stderr, "%s\n", ggml_op_name(node->op));
                } else {
                    fprintf(stderr, "%d\n", node->op);
                }
                GGML_ABORT("fatal error");
            }
    }

    assert(n_tasks > 0);

    return n_tasks;
}

static thread_ret_t ggml_graph_compute_secondary_thread(void* data);

#if defined(_WIN32)
#include "windows.h"

// TODO: support > 64 CPUs
static bool ggml_thread_apply_affinity(bool * mask) {
    HANDLE    h = GetCurrentThread();
    uint64_t  bitmask = 0ULL;

    assert(GGML_MAX_N_THREADS >= 64);

    for (int32_t i = 0; i < 8; i++) {
        int32_t idx = i * 8;
        uint8_t val = 0;
        val |= mask[idx + 0] << 0;
        val |= mask[idx + 1] << 1;
        val |= mask[idx + 2] << 2;
        val |= mask[idx + 3] << 3;
        val |= mask[idx + 4] << 4;
        val |= mask[idx + 5] << 5;
        val |= mask[idx + 6] << 6;
        val |= mask[idx + 7] << 7;
        bitmask |= (uint64_t)val << idx;
    }

    for (int32_t i = 64; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) {
            fprintf(stderr, "warn: setting thread-affinity for > 64 CPUs isn't supported on windows!\n");
            break;
        }
    }

    DWORD_PTR m = (DWORD_PTR)bitmask;

    m = SetThreadAffinityMask(h, m);

    return m != 0;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    // Note that on Windows the Process Priority Class must be updated in order to set Thread priority.
    // This is up to the applications.
    DWORD p = THREAD_PRIORITY_NORMAL;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      p = THREAD_PRIORITY_BELOW_NORMAL;  break;
        case GGML_SCHED_PRIO_NORMAL:   p = THREAD_PRIORITY_NORMAL;        break;
        case GGML_SCHED_PRIO_MEDIUM:   p = THREAD_PRIORITY_ABOVE_NORMAL;  break;
        case GGML_SCHED_PRIO_HIGH:     p = THREAD_PRIORITY_HIGHEST;       break;
        case GGML_SCHED_PRIO_REALTIME: p = THREAD_PRIORITY_TIME_CRITICAL; break;
    }

    if (prio != GGML_SCHED_PRIO_LOW) {
        // Tell Windows that this thread should not be throttled (needs its own CPU core).
        // Newer Windows 11 versions aggressively park (offline) CPU cores and often place
        // all our threads onto the first 4 cores which results in terrible performance with
        // n_threads > 4
        #if _WIN32_WINNT >= 0x0602
        THREAD_POWER_THROTTLING_STATE t;
        ZeroMemory(&t, sizeof(t));
        t.Version     = THREAD_POWER_THROTTLING_CURRENT_VERSION;
        t.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
        t.StateMask   = 0;

        if (!SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &t, sizeof(t))) {
            GGML_LOG_DEBUG("failed to disable thread power throttling %d : (%d)\n", prio, (int) GetLastError());
            return false;
        }
        #endif
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    if (!SetThreadPriority(GetCurrentThread(), p)) {
        fprintf(stderr, "warn: failed to set thread priority %d : (%d)\n", prio, (int) GetLastError());
        return false;
    }

    return true;
}

#elif defined(__APPLE__)
#include <sys/types.h>
#include <sys/resource.h>

static bool ggml_thread_apply_affinity(const bool * mask) {
    // Not supported on Apple platforms
    UNUSED(mask);
    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    struct sched_param p;
    int32_t policy = SCHED_OTHER;
    switch (prio) {
        // TODO: there seems to be no way to set lower prio on Apple platforms
        case GGML_SCHED_PRIO_LOW:      policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_NORMAL:   policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_MEDIUM:   policy = SCHED_FIFO;  p.sched_priority = 40; break;
        case GGML_SCHED_PRIO_HIGH:     policy = SCHED_FIFO;  p.sched_priority = 80; break;
        case GGML_SCHED_PRIO_REALTIME: policy = SCHED_FIFO;  p.sched_priority = 90; break;
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    int32_t err = pthread_setschedparam(pthread_self(), policy, &p);
    if (err != 0) {
        fprintf(stderr, "warn: failed to set thread priority %d : %s (%d)\n", prio, strerror(err), err);
        return false;
    }

    return true;
}

#elif defined(__linux__)
// TODO: this may not work on BSD, to be verified

static bool ggml_thread_apply_affinity(const bool * mask) {
    cpu_set_t cpuset;
    int err;

    CPU_ZERO(&cpuset);

    for (uint32_t i = 0; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) {
            GGML_PRINT_DEBUG("Thread %lx: adding %d to cpuset\n", pthread_self(), i);
            CPU_SET(i, &cpuset);
        }
    }

#ifdef __ANDROID__
    err = sched_setaffinity(0, sizeof(cpuset), &cpuset);
    if (err < 0) {
        err = errno;
    }
#else
    err = pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
#endif
    if (err != 0) {
        fprintf(stderr, "warn: failed to set affinity mask 0x%llx : %s (%d)\n", (unsigned long long)mask, strerror(err), err);
        return false;
    }

    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    struct sched_param p;
    int32_t policy = SCHED_OTHER;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      policy = SCHED_BATCH; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_NORMAL:   policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_MEDIUM:   policy = SCHED_FIFO;  p.sched_priority = 40; break;
        case GGML_SCHED_PRIO_HIGH:     policy = SCHED_FIFO;  p.sched_priority = 80; break;
        case GGML_SCHED_PRIO_REALTIME: policy = SCHED_FIFO;  p.sched_priority = 90; break;
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    int32_t err = pthread_setschedparam(pthread_self(), policy, &p);
    if (err != 0) {
        fprintf(stderr, "warn: failed to set thread priority %d : %s (%d)\n", prio, strerror(err), err);
        return false;
    }

    return true;
}

#else // unsupported platforms

static bool ggml_thread_apply_affinity(const bool * mask) {
    UNUSED(mask);
    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    UNUSED(prio);
    return true;
}

#endif

static bool ggml_thread_cpumask_is_valid(const bool * mask) {
    for (int i = 0; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) { return true; }
    }
    return false;
}

static void ggml_thread_cpumask_next(const bool * global_mask, bool * local_mask, bool strict, int32_t* iter) {
    if (!strict) {
        memcpy(local_mask, global_mask, GGML_MAX_N_THREADS);
        return;
    } else {
        memset(local_mask, 0, GGML_MAX_N_THREADS);
        int32_t base_idx = *iter;
        for (int32_t i = 0; i < GGML_MAX_N_THREADS; i++) {
            int32_t idx = base_idx + i;
            if (idx >= GGML_MAX_N_THREADS) {
                // Just a cheaper modulo
                idx -= GGML_MAX_N_THREADS;
            }
            if (global_mask[idx]) {
                local_mask[idx] = 1;
                *iter = idx + 1;
                return;
            }
        }
    }
}

void ggml_threadpool_free(struct ggml_threadpool* threadpool) {
    if (!threadpool) return;

    const int n_threads = threadpool->n_threads;

#ifndef GGML_USE_OPENMP
    struct ggml_compute_state* workers = threadpool->workers;

    ggml_mutex_lock(&threadpool->mutex);

    threadpool->stop = true;
    threadpool->pause = false;

    ggml_cond_broadcast(&threadpool->cond);
    ggml_mutex_unlock(&threadpool->mutex);

    for (int j = 1; j < n_threads; j++) {
        int32_t rc = ggml_thread_join(workers[j].thrd, NULL);
        GGML_ASSERT(rc == GGML_EXIT_SUCCESS || rc == GGML_EXIT_ABORTED);
        UNUSED(rc);
    }

    ggml_mutex_destroy(&threadpool->mutex);
    ggml_cond_destroy(&threadpool->cond);
#endif // GGML_USE_OPENMP

    const size_t workers_size = sizeof(struct ggml_compute_state) * n_threads;
    free(threadpool->hb);
    ggml_aligned_free(threadpool->workers, workers_size);   // free() on Linux, also for ggml_pool_malloc blocks
    ggml_aligned_free(threadpool, sizeof(struct ggml_threadpool));
}

#ifndef GGML_USE_OPENMP
// pause/resume must be called under mutex
static void ggml_threadpool_pause_locked(struct ggml_threadpool * threadpool) {
    GGML_PRINT_DEBUG("Pausing threadpool\n");
    threadpool->pause = true;
    ggml_cond_broadcast(&threadpool->cond);
}

static void ggml_threadpool_resume_locked(struct ggml_threadpool * threadpool) {
    GGML_PRINT_DEBUG("Resuming threadpool\n");
    threadpool->pause = false;
    ggml_cond_broadcast(&threadpool->cond);
}
#endif

void ggml_threadpool_pause(struct ggml_threadpool * threadpool) {
#ifndef GGML_USE_OPENMP
    ggml_mutex_lock(&threadpool->mutex);
    if (!threadpool->pause) {
       ggml_threadpool_pause_locked(threadpool);
    }
    ggml_mutex_unlock(&threadpool->mutex);
#else
    UNUSED(threadpool);
#endif
}

void ggml_threadpool_resume(struct ggml_threadpool * threadpool) {
#ifndef GGML_USE_OPENMP
    ggml_mutex_lock(&threadpool->mutex);
    if (threadpool->pause) {
       ggml_threadpool_resume_locked(threadpool);
    }
    ggml_mutex_unlock(&threadpool->mutex);
#else
    UNUSED(threadpool);
#endif
}

struct ggml_cplan ggml_graph_plan(
          const struct ggml_cgraph * cgraph,
                               int   n_threads,
            struct ggml_threadpool * threadpool) {

    if (threadpool == NULL) {
        //GGML_PRINT_DEBUG("Threadpool is not specified. Will create a disposable threadpool : n_threads %d\n", n_threads);
    }
    if (n_threads <= 0) {
        n_threads = threadpool ? threadpool->n_threads : GGML_DEFAULT_N_THREADS;
    }

#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
    // Emscripten without pthreads support can only use a single thread
    n_threads = 1;
#endif

#if defined(__wasi__)
    // WASI doesn't support parallelism yet
    n_threads = 1;
#endif

    size_t work_size = 0;

    struct ggml_cplan cplan;
    memset(&cplan, 0, sizeof(struct ggml_cplan));

    int max_tasks = 1;

    // thread scheduling for the different operations + work buffer size estimation
    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];

        // skipped nodes should not wake threads or grow the work buffer
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        const int n_tasks = ggml_get_n_tasks(node, n_threads);

        max_tasks = MAX(max_tasks, n_tasks);

        size_t cur = 0;

        if (!ggml_cpu_extra_work_size(n_threads, node, &cur)) {
            switch (node->op) {
                case GGML_OP_CPY:
                case GGML_OP_DUP:
                    {
                        if (ggml_is_quantized(node->type) ||
                            // F16 -> BF16 and BF16 -> F16 copies go through intermediate F32
                            (node->src[0]->type == GGML_TYPE_F16  && node->src[1] && node->src[1]->type == GGML_TYPE_BF16) ||
                            (node->src[0]->type == GGML_TYPE_BF16 && node->src[1] && node->src[1]->type == GGML_TYPE_F16) ||
                            // conversion between F32 and I32
                            (node->src[0]->type == GGML_TYPE_F32 && node->src[1] && node->src[1]->type == GGML_TYPE_I32) ||
                            (node->src[0]->type == GGML_TYPE_I32 && node->src[1] && node->src[1]->type == GGML_TYPE_F32)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_ADD:
                case GGML_OP_ADD_ID:
                    {
                        if (ggml_is_quantized(node->src[0]->type) || ggml_needs_scale(node->src[0]->type)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_ACC:
                    {
                        if (ggml_is_quantized(node->src[0]->type)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[1]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_COUNT_EQUAL:
                    {
                        cur = ggml_type_size(node->type)*n_tasks;
                    } break;
                case GGML_OP_MUL_MAT:
                    {
                        const enum ggml_type vec_dot_type = type_traits_cpu[node->src[0]->type].vec_dot_type;
                        if (node->src[1]->type != vec_dot_type) {
                            cur = ggml_row_size(vec_dot_type, ggml_nelements(node->src[1]));
                        }
                        // Workspace for tiled (see tiled.h)
                        cur = GGML_PAD(cur, 64);
                        cur += ggml_tiled_wdata_size(n_tasks, node);
                    } break;
                case GGML_OP_MUL_MAT_ID:
                    {
                        cur = 0;
                        const struct ggml_tensor * src0 = node->src[0];
                        const struct ggml_tensor * src1 = node->src[1];
                        const struct ggml_tensor * ids = node->src[2];
                        const enum ggml_type vec_dot_type = type_traits_cpu[src0->type].vec_dot_type;
                        const int n_as = src0->ne[2];
                        // src1
                        if (src1->type != vec_dot_type) {
                            cur += ggml_row_size(vec_dot_type, ggml_nelements(src1)) + sizeof(int64_t);
                        }
                        // matrix_row_counts
                        cur += n_as * sizeof(int64_t) + sizeof(int64_t);
                        // matrix_rows
                        cur += n_as*ids->ne[0]*ids->ne[1]*sizeof(struct mmid_row_mapping) + sizeof(int64_t);
                        // atomic_current_chunk
                        cur += CACHE_LINE_SIZE*n_as + CACHE_LINE_SIZE;
                        // Workspace for tiled (see tiled.h)
                        cur = GGML_PAD(cur, 64);
                        cur += ggml_tiled_wdata_size(n_tasks, node);
                    } break;
                case GGML_OP_OUT_PROD:
                    {
                        if (ggml_is_quantized(node->src[0]->type) || ggml_needs_scale(node->src[0]->type) ||
                            node->src[0]->type == GGML_TYPE_F16) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_SET_ROWS:
                    {
                        if ((node->src[0]->type == GGML_TYPE_F16  && node->type != GGML_TYPE_F16) ||
                            (node->src[0]->type == GGML_TYPE_BF16 && node->type != GGML_TYPE_BF16)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_ROPE:
                case GGML_OP_ROPE_BACK:
                    {
                        cur = ggml_type_size(GGML_TYPE_F32) * node->ne[0] * n_tasks;
                    } break;
                case GGML_OP_CONV_TRANSPOSE_1D:
                    {
                        GGML_ASSERT(node->src[0]->ne[3] == 1);
                        GGML_ASSERT(node->src[1]->ne[2] == 1);
                        GGML_ASSERT(node->src[1]->ne[3] == 1);

                        const int64_t ne00 = node->src[0]->ne[0];  // K
                        const int64_t ne01 = node->src[0]->ne[1];  // Cout
                        const int64_t ne02 = node->src[0]->ne[2];  // Cin
                        const int64_t ne10 = node->src[1]->ne[0];  // L
                        const int64_t ne11 = node->src[1]->ne[1];  // Cin

                        if ((node->src[0]->type == GGML_TYPE_F16 ||
                             node->src[0]->type == GGML_TYPE_BF16) &&
                            node->src[1]->type == GGML_TYPE_F32) {
                            cur += sizeof(float)*ne10*ne11;
                            cur += sizeof(ggml_fp16_t)*ne00*ne01*ne02;
                        } else if (node->src[0]->type == GGML_TYPE_F32 &&
                                   node->src[1]->type == GGML_TYPE_F32) {
                            cur += sizeof(float)*ne00*ne01*ne02;
                            cur += sizeof(float)*ne10*ne11;
                        } else {
                            GGML_ABORT("fatal error");
                        }
                    } break;
                case GGML_OP_CONV_2D:
                case GGML_OP_CONV_3D:
                    {
                        cur = GGML_IM2COL_WORK_SIZE;
                    } break;
                case GGML_OP_CONV_TRANSPOSE_2D:
                    {
                        const int64_t ne00 = node->src[0]->ne[0]; // W
                        const int64_t ne01 = node->src[0]->ne[1]; // H
                        const int64_t ne02 = node->src[0]->ne[2]; // Channels Out
                        const int64_t ne03 = node->src[0]->ne[3]; // Channels In

                        const int64_t ne10 = node->src[1]->ne[0]; // W
                        const int64_t ne11 = node->src[1]->ne[1]; // H
                        const int64_t ne12 = node->src[1]->ne[2]; // Channels In
                        const int64_t ne13 = node->src[1]->ne[3]; // Batch

                        GGML_ASSERT(node->src[0]->type == GGML_TYPE_F16 || node->src[0]->type == GGML_TYPE_F32);
                        GGML_ASSERT(node->src[1]->type == GGML_TYPE_F32);

                        cur += sizeof(float) * ne10 * ne11 * ne12 * ne13;
                        cur += ggml_type_size(node->src[0]->type) * ne00 * ne01 * ne02 * ne03;

                    } break;
                case GGML_OP_TOP_K:
                    {
                        cur += sizeof(int32_t)*node->src[0]->ne[0]*n_tasks;
                    } break;
                case GGML_OP_FLASH_ATTN_EXT:
                    {
                        const int64_t neq2 = node->src[0]->ne[2]; // number of query heads
                        const int64_t DK = node->src[1]->ne[0];
                        const int64_t DV = node->src[2]->ne[0];

                        // Tiled flash attention scratch (tile sizes defined in common.h)
                        // Per-thread: Q_q + KQ + mask + VKQ32 + V32 + K_f32 + k_tmp + padding
                        size_t prefill  = sizeof(float)*(GGML_FA_TILE_Q*DK + 2*GGML_FA_TILE_Q*GGML_FA_TILE_KV + GGML_FA_TILE_Q*DV + GGML_FA_TILE_KV*DV + GGML_FA_TILE_KV*DK + DK)*n_tasks;

                        // Decode path: n_kv_chunks = n_tasks (one chunk per thread)
                        // Per-thread: VKQ accmulator (DV), partial M, partial S + intra-thread scratch for V, Q and VKQ
                        size_t n_chunks = n_tasks;
                        size_t decode   = sizeof(float)*(neq2*n_chunks*(2+DV) + n_tasks*(DK + 2*DV));

                        cur += MAX(MAX(prefill, decode), ggml_fa_sve_wsize(node, n_tasks));
                    } break;
                case GGML_OP_FLASH_ATTN_BACK:
                    {
                        const int64_t    D = node->src[0]->ne[0];
                        const int64_t ne11 = ggml_up(node->src[1]->ne[1], GGML_SOFT_MAX_UNROLL);
                        const int64_t mxDn = MAX(D, ne11) * 2; // *2 because of S and SM in ggml_compute_forward_flash_attn_back
                        if (node->src[1]->type == GGML_TYPE_F32) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        } else if (node->src[1]->type == GGML_TYPE_F16) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        } else if (node->src[1]->type == GGML_TYPE_BF16) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        }
                    } break;

                case GGML_OP_CROSS_ENTROPY_LOSS:
                    {
                        cur = ggml_type_size(node->type)*(n_tasks + node->src[0]->ne[0]*n_tasks);
                    } break;
                case GGML_OP_GATED_DELTA_NET:
                    {
                        const int64_t S_v  = node->src[2]->ne[0];
                        const int64_t K    = ggml_get_op_params_i32(node, 0);
                        const bool    keep = node->src[6] && ggml_get_op_params_i32(node, 2) != 0;
                        const int64_t per_thread = S_v + (K > 1 || keep ? S_v * S_v : 0) + (node->src[0]->type != GGML_TYPE_F32 ? 3 * S_v : 0);
                        cur = per_thread * sizeof(float) * n_tasks;
#ifdef GGML_USE_CPU_SDOT
                        { const size_t cw = ggml_gdn_sve_work_size(node, n_tasks); if (cw > cur) cur = cw; }   // chunked prefill form
#endif
                    } break;
                case GGML_OP_COUNT:
                    {
                        GGML_ABORT("fatal error");
                    }
                case GGML_OP_RMS_NORM:
                    {
                        cur = 512 * (n_tasks / 12 + 2);   // partial sums of one long row (ops.cpp)
                    } break;
                case GGML_OP_LIGHTNING_INDEXER:
                    {
                        // temp buffer for dequantizing lightning indexer keys
                        const int64_t ne10 = node->src[1]->ne[0];
                        cur += sizeof(float)*ne10*n_tasks;
                        // LI-T (ops.cpp): per thread Q^T [D][16*NV] + weights [16*NV] + slack, NV <= 4
                        cur += sizeof(float)*(node->src[0]->ne[0]*64 + 64 + 64)*n_tasks;
                        // LI-TB8 (sdot/fa.cpp): the keys quantized to int8 once per node, [S][NKV][D] + one f32 scale per key row
                        cur += (size_t) (ne10 + sizeof(float) * (ne10 / 32 + 1)) * node->src[1]->ne[2] * node->src[1]->ne[3] + 512;   // + group scales (LI-TB8G)
                        if (node->src[1]->type == GGML_TYPE_F16) cur += sizeof(float)*(ne10*64 + 128)*(8 + 1)*n_tasks + 512;   // f16 keys: 8 tokens per thread (LI_TG)
                    } break;
                default:
                    break;
            }
        }

        work_size = MAX(work_size, cur);
    }

#ifdef GGML_USE_CPU_SDOT
    work_size = MAX(work_size, GGML_NORM_CHAIN_WORK);   // the partial sums of ggml_compute_forward_norm_chain
#endif
    if (work_size > 0) {
        work_size += CACHE_LINE_SIZE*(n_threads);
    }

    cplan.threadpool = threadpool;
    cplan.n_threads  = MIN(max_tasks, n_threads);
    cplan.work_size  = work_size;
    cplan.work_data  = NULL;

    return cplan;
}


// Try to fuse the current node with subsequent nodes for better performance.
// Returns the number of nodes skipped by fusion (>=1), or 0 if no fusion was applied.
static bool ggml_cpu_disable_fusion = false;  // initialized once in ggml_cpu_init(), read-only afterwards

static int ggml_cpu_use_count(const struct ggml_cgraph * g, const struct ggml_tensor * t) {
    const size_t p = ggml_hash_find(&g->visited_hash_set, t);
    if (p == GGML_HASHSET_FULL || !ggml_bitset_get(g->visited_hash_set.used, p)) return 0;
    return g->use_counts[p];
}

#ifdef GGML_USE_CPU_SDOT
// router chain on thread 0: probs = softmax(logits); ids = top-k(probs) (descending, lowest index first on ties); w = probs[ids] / max(sum(probs[ids]), cmin)
static void ggml_moe_route_compute(const struct ggml_compute_params * params, struct ggml_tensor * sm, struct ggml_tensor * am, struct ggml_tensor * dv, int k, float cmin) {
    if (params->ith != 0) return;
    static int dbg = -1;
    if (dbg < 0) { const char * e = getenv("GGML_FUSE_DEBUG"); dbg = e && atoi(e); }
    if (dbg > 0) { static int once = 0; if (!once++) fprintf(stderr, "moe-route fused (n=%d k=%d)\n", (int) sm->ne[0], k); }
    const int n = (int) sm->ne[0];
    const float * x = (const float *) sm->src[0]->data;
    float * pr = (float *) sm->data;
    float mx = -INFINITY; for (int i = 0; i < n; i++) mx = x[i] > mx ? x[i] : mx;
    const double sum = ggml_vec_soft_max_f32(n, pr, x, mx);
    const float inv = (float) (1.0 / sum);
    for (int i = 0; i < n; i++) pr[i] *= inv;
    int32_t * ids = (int32_t *) am->data;
    ggml_moe_topk_f32(pr, n, k, ids);
    double s = 0.0; float w[16];
    for (int e = 0; e < k; e++) { w[e] = pr[ids[e]]; s += w[e]; }
    float sf = (float) s; sf = sf < cmin ? cmin : sf;
    for (int e = 0; e < k; e++) *(float *) ((char *) dv->data + (size_t) e * dv->nb[0]) = w[e] / sf;
}
#endif

#ifdef GGML_USE_CPU_SDOT
static bool ggml_cpu_is_swiglu(const struct ggml_tensor * t) {   // gate first; plain or clamped (ggml_swiglu_clamp)
    return t->op == GGML_OP_GLU && (ggml_get_glu_op(t) == GGML_GLU_OP_SWIGLU || ggml_get_glu_op(t) == GGML_GLU_OP_SWIGLU_CLAMP) && ggml_get_op_params_i32(t, 1) == 0;
}
// gate matmul, up matmul and SwiGLU of one FFN / MoE block (decode) -> one node (GGML_FUSE_GLU=0 disables)
static bool ggml_cpu_glu_triple(const struct ggml_cgraph * cgraph, int node_n, int nth, int * iu, int * ig) {
    static int glu_en = -1;
    if (glu_en < 0) { const char * e = getenv("GGML_FUSE_GLU"); glu_en = e ? atoi(e) : 1; }   // FX700: 51.2 vs 47.5 tok/s
    struct ggml_tensor * node = cgraph->nodes[node_n];
    if (!glu_en || ggml_cpu_disable_fusion || nth <= 1 || (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID)) return false;
    int idx[2], c = 0;
    for (int i = node_n + 1; i < cgraph->n_nodes && c < 2; i++) if (!ggml_op_is_empty(cgraph->nodes[i]->op)) idx[c++] = i;
    if (c < 2) return false;
    struct ggml_tensor * up = cgraph->nodes[idx[0]], * glu = cgraph->nodes[idx[1]];
    if (up->op == node->op && ggml_cpu_is_swiglu(glu) &&
        glu->src[0] == node && glu->src[1] == up && ggml_cpu_use_count(cgraph, node) == 1 && ggml_cpu_use_count(cgraph, up) == 1 &&
        ggml_sdot_glu_eligible(node, up, glu, nth)) { *iu = idx[0]; *ig = idx[1]; return true; }
    // build_moe_ffn emits up, gate, SwiGLU(gate, up): node is the up matmul, the next one the gate (compute takes both from glu)
    struct ggml_tensor * gate = up;
    const bool pre = node->src[0]->type == GGML_TYPE_MXFP4 || node->src[0]->type == GGML_TYPE_Q8_0 || node->src[0]->type == GGML_TYPE_BF16 ||   // no other fused form in decode
                     (node->op == GGML_OP_MUL_MAT_ID && node->src[2] && node->src[2]->ne[1] > 1) ||
                     (node->op == GGML_OP_MUL_MAT && node->src[1] && node->src[1]->ne[1] * node->src[1]->ne[2] * node->src[1]->ne[3] > 1);
    if (pre && gate->op == node->op && ggml_cpu_is_swiglu(glu) &&
        glu->src[0] == gate && glu->src[1] == node && ggml_cpu_use_count(cgraph, node) == 1 && ggml_cpu_use_count(cgraph, gate) == 1 &&
        ggml_sdot_glu_eligible(gate, node, glu, nth)) { *iu = idx[0]; *ig = idx[1]; return true; }
    return false;
}

// ---- batching of independent decode matmuls (GGML_BATCH=1 enables; default off since dsXJ/dsXK: tg64 d0 0 vs 1 in 5 pairs
// 93.55/93.40/93.33/92.95/93.28 vs 92.58/92.14/92.07/86.10/92.83 - the engines now carry most of the decode graph) ----
// At a barrier-free decode matmul (sdot dense / MoE one-token, f32 GEMV, or a gate/up/SwiGLU triple), later nodes of the same kinds
// whose inputs are already computed are pulled forward and run in the same phase, back to back with no barrier between them; the
// threads that finish one start the next, and the small ones fill the idle time of the big ones. A pulled node must not read
// anything written by the nodes it jumps over (or by the other members), and its output buffer must not overlap anything those
// nodes read or write (the allocator reuses memory). Its index goes on a per-thread skip list; every thread takes the same
// decisions, so the lists agree.
#define BATCH_WIN 64
#define BATCH_MAX 8
static int ggml_cpu_batch_enabled(void) {
    static int v = -1;
    if (v < 0) { const char * e = getenv("GGML_BATCH"); v = e ? atoi(e) : 0; }
    return v;
}
struct brange { const char * p; size_t n; };
static inline struct brange ggml_br(const struct ggml_tensor * t) {
    const struct ggml_tensor * r = t->view_src ? t->view_src : t;
    struct brange b = { (const char *) r->data, ggml_nbytes(r) };
    if (t->view_src) { b.p = (const char *) t->data; b.n = ggml_nbytes(t); }   // the view itself (subrange of the root)
    return b;
}
static inline bool ggml_br_ov(struct brange a, struct brange b) { return a.p && b.p && a.p < b.p + b.n && b.p < a.p + a.n; }
// kind: 0 no, 1 single barrier-free matmul, 2 gate/up/SwiGLU triple (iu, ig set)
static int ggml_cpu_batch_kind(const struct ggml_cgraph * cgraph, int i, int nth, int * iu, int * ig) {
    struct ggml_tensor * n = cgraph->nodes[i];
    if (n->op != GGML_OP_MUL_MAT && n->op != GGML_OP_MUL_MAT_ID) return 0;
    if ((n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) return 0;
    if (n->op == GGML_OP_MUL_MAT_ID && n->src[2] && n->src[2]->ne[1] > 1) return 0;   // prefill MoE (incl. fused GLU): barriers inside
    if (n->op == GGML_OP_MUL_MAT && n->src[1] && n->src[1]->ne[1] * n->src[1]->ne[2] * n->src[1]->ne[3] > 1) return 0;   // prefill dense
    if (ggml_cpu_glu_triple(cgraph, i, nth, iu, ig)) return 2;
    if (ggml_sdot_batchable(n, nth)) return 1;
    if (n->op == GGML_OP_MUL_MAT && ggml_f32_gemv_eligible(n)) return 1;
    return 0;
}

// The batch plan of a graph, built once by one thread before the workers start (the scan is far too slow to repeat on every
// thread at every node), and reused while the graph's structure and buffers stay the same (hash).
// first[i] >= 0: node i starts a batch, whose members are mem[first[i] .. first[i] + cnt[i]); skip[i]: node i runs in a batch.
static bool ggml_cpu_node_tiny(const struct ggml_tensor * node);
static int ggml_cpu_tiny_enabled(void);
struct bplan {
    uint64_t hash, uid; int n, nth, cap, mcap, nmem; long n_built;
    int32_t * first; uint8_t * cnt, * skip, * k0; int32_t * iu0, * ig0;
    int32_t * mem, * mkind, * miu, * mig;
};
#define BPLAN_N 4   // target and draft (MTP) graphs alternate: keep a few plans
static struct bplan g_bps[BPLAN_N]; static struct bplan * g_bpp = &g_bps[0]; static long g_bp_tick = 0; static long g_bp_used[BPLAN_N];
#define g_bp (*g_bpp)

static uint64_t ggml_cpu_graph_hash(const struct ggml_cgraph * g, int nth) {
    uint64_t h = 1469598103934665603ull ^ (uint64_t) g->n_nodes ^ ((uint64_t) nth << 40);
#define HM(x) h = (h ^ (uint64_t) (x)) * 1099511628211ull
    for (int i = 0; i < g->n_nodes; i++) {
        const struct ggml_tensor * t = g->nodes[i];
        HM((uintptr_t) t); HM(t->op | (t->flags & GGML_TENSOR_FLAG_COMPUTE) << 16 | (uint64_t) t->type << 24); HM(t->ne[0]); HM(t->ne[1]); HM(t->ne[2]);
        HM((uintptr_t) (t->view_src ? t->view_src->data : t->data));
        const bool mm = t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID;
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            const struct ggml_tensor * x = t->src[s];
            if (!x) continue;
            HM((uintptr_t) x); HM((uintptr_t) (x->view_src ? x->view_src->data : x->data));
            if (mm) HM((uintptr_t) x->data);   // exact operand addresses of the candidates (KV-cache view offsets elsewhere may move)
        }
    }
#undef HM
    return h;
}

// analysis of one start node: members that may run in its phase
static int ggml_cpu_batch_analyze(const struct ggml_cgraph * cgraph, int node_n, int nth, const uint8_t * skip,
                                  int * k0o, int * iu0o, int * ig0o, int * mem, int * mkind, int * miu, int * mig) {
    int iu0 = -1, ig0 = -1;
    const int k0 = ggml_cpu_batch_kind(cgraph, node_n, nth, &iu0, &ig0);
    if (k0 == 0) return 0;
    static struct brange rd[BATCH_WIN * 4], wr[BATCH_WIN];
    struct brange mrd[BATCH_MAX * 8 + 8], mwr[BATCH_MAX + 1]; int nrd = 0, nwr = 0, nmrd = 0, nmwr = 0, nm = 0;
    struct ggml_tensor * n0 = cgraph->nodes[node_n];
    const int last0 = k0 == 2 ? ig0 : node_n;
    for (int s = 0; s < GGML_MAX_SRC; s++) if (n0->src[s]) mrd[nmrd++] = ggml_br(n0->src[s]);
    if (k0 == 2) for (int s = 0; s < GGML_MAX_SRC; s++) if (cgraph->nodes[iu0]->src[s]) mrd[nmrd++] = ggml_br(cgraph->nodes[iu0]->src[s]);
    mwr[nmwr++] = ggml_br(k0 == 2 ? cgraph->nodes[ig0] : n0);
    int skip_to = -1;
    for (int j = last0 + 1; j < cgraph->n_nodes && j <= node_n + BATCH_WIN && nm < BATCH_MAX; j++) {
        struct ggml_tensor * t = cgraph->nodes[j];
        if (j <= skip_to) continue;
        if (ggml_op_is_empty(t->op) || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
        int iu = -1, ig = -1;
        const int kj = skip[j] ? 0 : ggml_cpu_batch_kind(cgraph, j, nth, &iu, &ig);
        bool ok = kj > 0 && nmrd + 8 <= BATCH_MAX * 8;
        if (ok) {
            struct ggml_tensor * parts[2] = { t, kj == 2 ? cgraph->nodes[iu] : NULL };
            const struct brange dst = ggml_br(kj == 2 ? cgraph->nodes[ig] : t);
            for (int q = 0; q < 2 && ok; q++) {
                if (!parts[q]) continue;
                for (int s = 0; s < GGML_MAX_SRC && ok; s++) {
                    if (!parts[q]->src[s]) continue;
                    const struct brange r = ggml_br(parts[q]->src[s]);
                    for (int x = 0; x < nwr && ok; x++)  if (ggml_br_ov(r, wr[x]))  ok = false;   // input produced by a jumped node
                    for (int x = 0; x < nmwr && ok; x++) if (ggml_br_ov(r, mwr[x])) ok = false;   // or by another member
                }
            }
            for (int x = 0; x < nwr && ok; x++)  if (ggml_br_ov(dst, wr[x]))  ok = false;
            for (int x = 0; x < nrd && ok; x++)  if (ggml_br_ov(dst, rd[x]))  ok = false;
            for (int x = 0; x < nmwr && ok; x++) if (ggml_br_ov(dst, mwr[x])) ok = false;
            for (int x = 0; x < nmrd && ok; x++) if (ggml_br_ov(dst, mrd[x])) ok = false;
            if (ok) {
                mem[nm] = j; mkind[nm] = kj; miu[nm] = iu; mig[nm] = ig; nm++;
                for (int q = 0; q < 2; q++) if (parts[q]) for (int s = 0; s < GGML_MAX_SRC; s++) if (parts[q]->src[s]) mrd[nmrd++] = ggml_br(parts[q]->src[s]);
                mwr[nmwr++] = dst;
                if (kj == 2) skip_to = ig;
                continue;
            }
        }
        if (nwr >= BATCH_WIN || nrd + GGML_MAX_SRC > BATCH_WIN * 4) break;
        wr[nwr++] = ggml_br(t);
        for (int s = 0; s < GGML_MAX_SRC; s++) if (t->src[s]) rd[nrd++] = ggml_br(t->src[s]);
    }
    *k0o = k0; *iu0o = iu0; *ig0o = ig0;
    return nm;
}

// called on one thread before the workers start; returns whether the plan applies to this graph
static bool ggml_cpu_batch_plan(const struct ggml_cgraph * g, int nth) {
    if (nth <= 1 || !ggml_cpu_batch_enabled() || ggml_cpu_disable_fusion || g->n_nodes < 2) return false;
    g_bp_tick++;
    // a graph that the scheduler split once keeps its uid while llama.cpp reuses it: same nodes at the same addresses, no hash over them
    if (g->uid != 0) for (int k = 0; k < BPLAN_N; k++)
        if (g_bps[k].first && g_bps[k].uid == g->uid && g_bps[k].n == g->n_nodes && g_bps[k].nth == nth) { g_bpp = &g_bps[k]; g_bp_used[k] = g_bp_tick; return true; }
    const uint64_t h = ggml_cpu_graph_hash(g, nth);
    for (int k = 0; k < BPLAN_N; k++)
        if (g_bps[k].first && g_bps[k].hash == h && g_bps[k].n == g->n_nodes && g_bps[k].nth == nth) { g_bpp = &g_bps[k]; g_bpp->uid = g->uid; g_bp_used[k] = g_bp_tick; return true; }
    { int lru = 0; for (int k = 1; k < BPLAN_N; k++) if (g_bp_used[k] < g_bp_used[lru]) lru = k; g_bpp = &g_bps[lru]; g_bp_used[lru] = g_bp_tick; }
    static long n_built_all = 0; n_built_all++;
    const int n = g->n_nodes;
    if (n > g_bp.cap) {
        free(g_bp.first); free(g_bp.cnt); free(g_bp.skip); free(g_bp.k0); free(g_bp.iu0); free(g_bp.ig0);
        g_bp.first = malloc(n * sizeof(int32_t)); g_bp.cnt = malloc(n); g_bp.skip = malloc(n); g_bp.k0 = malloc(n);
        g_bp.iu0 = malloc(n * sizeof(int32_t)); g_bp.ig0 = malloc(n * sizeof(int32_t)); g_bp.cap = n;
    }
    memset(g_bp.skip, 0, n); g_bp.nmem = 0;
    for (int i = 0; i < n; i++) g_bp.first[i] = -1;
    int mem[BATCH_MAX], mkind[BATCH_MAX], miu[BATCH_MAX], mig[BATCH_MAX];
    for (int i = 0; i < n; i++) {
        if (g_bp.skip[i]) continue;
        const struct ggml_tensor * t = g->nodes[i];
        if (ggml_op_is_empty(t->op) || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_nelements(t) == 0 || (ggml_cpu_tiny_enabled() && ggml_cpu_node_tiny(t))) continue;
        int k0, iu0, ig0;
        const int nm = ggml_cpu_batch_analyze(g, i, nth, g_bp.skip, &k0, &iu0, &ig0, mem, mkind, miu, mig);
        if (nm == 0) continue;
        if (g_bp.nmem + nm > g_bp.mcap) {
            g_bp.mcap = 2 * (g_bp.nmem + nm) + 64;
            g_bp.mem = realloc(g_bp.mem, g_bp.mcap * sizeof(int32_t)); g_bp.mkind = realloc(g_bp.mkind, g_bp.mcap * sizeof(int32_t));
            g_bp.miu = realloc(g_bp.miu, g_bp.mcap * sizeof(int32_t)); g_bp.mig = realloc(g_bp.mig, g_bp.mcap * sizeof(int32_t));
        }
        g_bp.first[i] = g_bp.nmem; g_bp.cnt[i] = (uint8_t) nm; g_bp.k0[i] = (uint8_t) k0; g_bp.iu0[i] = iu0; g_bp.ig0[i] = ig0;
        for (int m = 0; m < nm; m++) {
            g_bp.mem[g_bp.nmem] = mem[m]; g_bp.mkind[g_bp.nmem] = mkind[m]; g_bp.miu[g_bp.nmem] = miu[m]; g_bp.mig[g_bp.nmem] = mig[m]; g_bp.nmem++;
            g_bp.skip[mem[m]] = 1;
            if (mkind[m] == 2) { g_bp.skip[miu[m]] = 1; g_bp.skip[mig[m]] = 1; }
        }
        if (k0 == 2) i = ig0;   // the triple's own nodes
    }
    g_bp.hash = h; g_bp.uid = g->uid; g_bp.n = n; g_bp.nth = nth; g_bp.n_built = n_built_all;
    static int dbg = -1; if (dbg < 0) { const char * e = getenv("GGML_FUSE_DEBUG"); dbg = e ? atoi(e) : 0; }
    if (dbg && g_bp.n_built <= 3) {
        int nb = 0; for (int i = 0; i < n; i++) nb += g_bp.first[i] >= 0;
        fprintf(stderr, "batch plan #%ld: %d nodes, %d batches, %d members\n", g_bp.n_built, n, nb, g_bp.nmem);
        int shown = 0;
        for (int i = 0; i < n && shown < 12; i++) if (g_bp.first[i] >= 0) {
            shown++; fprintf(stderr, "batch at %d (%s):", i, g->nodes[i]->name);
            for (int m = 0; m < g_bp.cnt[i]; m++) fprintf(stderr, " %d(%s)", g_bp.mem[g_bp.first[i] + m], g->nodes[g_bp.mem[g_bp.first[i] + m]]->name);
            fprintf(stderr, "\n");
        }
    }
    return true;
}
static bool g_bp_on = false;   // set per graph in ggml_graph_compute

// runs the batch that starts at node_n (plan entry): returns the extra contiguous nodes consumed by the start node
static int ggml_cpu_batch_run(const struct ggml_cgraph * cgraph, int node_n, const struct ggml_compute_params * params) {
    const int f = g_bp.first[node_n], nm = g_bp.cnt[node_n], k0 = g_bp.k0[node_n];
    struct ggml_tensor * n0 = cgraph->nodes[node_n];
    struct ggml_compute_params p = *params;
    if (k0 == 2) ggml_sdot_glu_compute(&p, n0, cgraph->nodes[g_bp.iu0[node_n]], cgraph->nodes[g_bp.ig0[node_n]]);
    else ggml_compute_forward(&p, n0);
    for (int m = f; m < f + nm; m++) {
        if (g_bp.mkind[m] == 2) ggml_sdot_glu_compute(&p, cgraph->nodes[g_bp.mem[m]], cgraph->nodes[g_bp.miu[m]], cgraph->nodes[g_bp.mig[m]]);
        else ggml_compute_forward(&p, cgraph->nodes[g_bp.mem[m]]);
    }
    return k0 == 2 ? g_bp.ig0[node_n] - node_n : 0;
}
#endif

static int ggml_cpu_try_fuse_ops(
        const struct ggml_cgraph * cgraph,
        const int node_n,
        const struct ggml_compute_params * params,
        const struct ggml_cplan * cplan) {

    if (ggml_cpu_disable_fusion || cplan->use_ref) {
        return 0;
    }

    struct ggml_tensor * node = cgraph->nodes[node_n];

#ifdef GGML_USE_CPU_SDOT
    // [RMS_NORM -> MUL ->] ADD -> RMS_NORM -> MUL of one token as one node (ggml_compute_forward_norm_chain). q209, one node: Muse (6656) + 3%, Qwen4 (2048) + 4% at 0 and - 1% at 8k: left out
    if ((node->op == GGML_OP_RMS_NORM || node->op == GGML_OP_ADD) && node->ne[0] > 2048 && ggml_nelements(node) <= 8 * node->ne[0]) {
        const int f = node->op == GGML_OP_RMS_NORM ? 0 : 2; struct ggml_tensor * c[5] = { NULL, NULL, NULL, NULL, NULL }; int last = -1, k = f;
        static const enum ggml_op ops[5] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
        for (int i = node_n; i < cgraph->n_nodes && k < 5; i++) {
            struct ggml_tensor * n = cgraph->nodes[i];
            if (i > node_n && (ggml_op_is_empty(n->op) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0)) continue;
            if (n->op != ops[k] || (g_bp_on && (g_bp.first[i] >= 0 || g_bp.skip[i]))) break;
            if (k != 2 && k != 4 && ((n->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_cpu_use_count(cgraph, n) != 1)) break;   // not written: only the next of the chain may read it
            c[k++] = n; last = i;
        }
        if (k == 5 && params->wsize >= GGML_NORM_CHAIN_WORK && ggml_norm_chain_eligible(c[0], c[1], c[2], c[3], c[4], params->nth)) { ggml_compute_forward_norm_chain(params, c[0], c[1], c[2], c[3], c[4]); return last - node_n; }
    }
#endif

    if (node->op == GGML_OP_RMS_NORM) {
        // RMS_NORM + MUL fusion
        const enum ggml_op fuse_ops[] = { GGML_OP_RMS_NORM, GGML_OP_MUL };
        if (ggml_can_fuse(cgraph, node_n, fuse_ops, 2)) {
            struct ggml_tensor * mul_node = cgraph->nodes[node_n + 1];
            const struct ggml_tensor * mul_w = (mul_node->src[0] == node)
                ? mul_node->src[1] : mul_node->src[0];
            if (node->src[0]->type  == GGML_TYPE_F32 &&
                mul_node->type      == GGML_TYPE_F32 &&
                mul_w->type         == GGML_TYPE_F32 &&
                mul_w->ne[0]        == node->ne[0]   &&
                mul_w->nb[0]        == sizeof(float)) {

                ggml_compute_forward_rms_norm_mul_fused(params, node, mul_node);
                return 1;
            }
        }
    }

#ifdef GGML_USE_CPU_SDOT
    if (node->op == GGML_OP_SCALE) {
        // decode hc mix: SCALE(s) -> SILU -> MUL_MAT as one node: every thread runs the matmul on the SCALE input and applies
        // silu(x * s) while quantizing its activations (ggml_sdot_xsilu_compute). Neither the SCALE nor the SILU output is written:
        // each has exactly one reader, the next node of the chain. The matmul output must not overlap the SCALE input it reads.
        int is = -1, im = -1;
        for (int i = node_n + 1, k = 0; i < cgraph->n_nodes && k < 2; i++) {
            const struct ggml_tensor * n = cgraph->nodes[i];
            if (ggml_op_is_empty(n->op) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
            if (k++ == 0) is = i; else im = i;
        }
        if (im > 0) {
            struct ggml_tensor * si = cgraph->nodes[is];
            struct ggml_tensor * mm = cgraph->nodes[im];
            const struct ggml_tensor * x = node->src[0];
            float sb[2]; memcpy(sb, node->op_params, sizeof sb);
            if (si->op == GGML_OP_UNARY && ggml_get_unary_op(si) == GGML_UNARY_OP_SILU && si->src[0] == node && mm->op == GGML_OP_MUL_MAT &&
                mm->src[1] == si && sb[1] == 0.0f && sb[0] != 0.0f && ggml_cpu_use_count(cgraph, node) == 1 && ggml_cpu_use_count(cgraph, si) == 1 &&
                node->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && ggml_are_same_shape(node, x) && ggml_is_contiguous(x) &&
                !(g_bp_on && (g_bp.first[im] >= 0 || g_bp.skip[im])) && ggml_sdot_xsilu_eligible(mm, x, params->nth)) {
                const char * x0 = (const char *) x->data, * x1 = x0 + ggml_nbytes(x);
                const char * d0 = (const char *) mm->data, * d1 = d0 + ggml_nbytes(mm);
                if (x1 <= d0 || d1 <= x0) {
                    ggml_sdot_xsilu_compute(params, mm, x, sb[0]);
                    static int dbg = -1; if (dbg < 0) { const char * e = getenv("GGML_FUSE_DEBUG"); dbg = e ? atoi(e) : 0; }
                    if (dbg && params->ith == 0) { static int said = 0; if (said++ < 2) fprintf(stderr, "xsilu fused: %s -> %s -> %s\n", node->name, si->name, mm->name); }
                    return im - node_n;
                }
            }
        }
    }
    {
        int iu, ig;
        if (ggml_cpu_glu_triple(cgraph, node_n, params->nth, &iu, &ig)) {
            ggml_sdot_glu_compute(params, node, cgraph->nodes[iu], cgraph->nodes[ig]);
            return ig - node_n;
        }
    }
#endif

#ifdef GGML_USE_CPU_SDOT
    static int route_en = -1;
    if (route_en < 0) { const char * e = getenv("GGML_FUSE_ROUTE"); route_en = e ? atoi(e) : 1; }   // FX700: 48.2 vs 45.4 tok/s
    if (route_en && node->op == GGML_OP_SOFT_MAX && node->type == GGML_TYPE_F32 && node->src[0] && !node->src[1] && !node->src[2] &&
        node->ne[0] >= 8 && node->ne[0] <= 1024 && node->ne[1] == 1 && node->ne[2] == 1 && node->ne[3] == 1 &&
        node->src[0]->type == GGML_TYPE_F32 && node->src[0]->nb[0] == 4 && node->nb[0] == 4 && ggml_cpu_use_count(cgraph, node) == 2) {
        float sc, mb; memcpy(&sc, (const float *) node->op_params + 0, 4); memcpy(&mb, (const float *) node->op_params + 1, 4);
        // MoE router (llama-graph build_moe_ffn): SOFT_MAX, ARGSORT(desc)+top-k view, GET_ROWS(probs, ids), SUM_ROWS, CLAMP, DIV  ->  one node on thread 0
        int idx[5], c = 0;
        for (int i = node_n + 1; i < cgraph->n_nodes && c < 5; i++) if (!ggml_op_is_empty(cgraph->nodes[i]->op)) idx[c++] = i;
        if (sc == 1.0f && mb == 0.0f && c == 5) {
            struct ggml_tensor * am = cgraph->nodes[idx[0]], * gr = cgraph->nodes[idx[1]], * sr = cgraph->nodes[idx[2]], * cl = cgraph->nodes[idx[3]], * dv = cgraph->nodes[idx[4]];
#define GGML_ROOT(t) ((t)->view_src ? (t)->view_src : (t))
            bool ok = am->op == GGML_OP_ARGSORT && gr->op == GGML_OP_GET_ROWS && sr->op == GGML_OP_SUM_ROWS && cl->op == GGML_OP_CLAMP && dv->op == GGML_OP_DIV &&
                      am->src[0] == node && ggml_get_op_params_i32(am, 0) == GGML_SORT_ORDER_DESC && am->type == GGML_TYPE_I32 && am->ne[0] == node->ne[0] && am->ne[1] == 1 &&
                      ggml_cpu_use_count(cgraph, am) == 1 && gr->type == GGML_TYPE_F32 && gr->src[0] && GGML_ROOT(gr->src[0]) == node && gr->src[1] &&
                      gr->src[1]->view_src == am && gr->src[1]->view_offs == 0 && gr->src[1]->ne[0] <= 16 && gr->src[1]->ne[1] == 1 && gr->src[1]->ne[2] == 1 && gr->src[1]->nb[0] == 4 &&
                      gr->ne[0] == 1 && gr->ne[1] == gr->src[1]->ne[0] && gr->ne[2] == 1 &&
                      GGML_ROOT(sr->src[0]) == gr && sr->type == GGML_TYPE_F32 && cl->src[0] == sr && cl->type == GGML_TYPE_F32 &&
                      GGML_ROOT(dv->src[0]) == gr && dv->src[1] == cl && dv->type == GGML_TYPE_F32 && dv->ne[0] == gr->ne[1] && dv->ne[1] == 1 && dv->ne[2] == 1 && dv->nb[0] == 4 &&
                      ggml_cpu_use_count(cgraph, gr) == 1 && ggml_cpu_use_count(cgraph, sr) == 1 && ggml_cpu_use_count(cgraph, cl) == 1;
            if (ok && gr->src[0] != node) ok = ggml_cpu_use_count(cgraph, gr->src[0]) == 1;      // reshape of the probabilities feeds only the gather
            if (ok && dv->src[0] != gr)   ok = ggml_cpu_use_count(cgraph, dv->src[0]) == 2;      // reshape of the gathered weights feeds SUM_ROWS and DIV
            // the full ARGSORT tensor is only partly written (first k entries): its sole consumer must be the top-k view
            if (ok) ok = gr->src[1]->op == GGML_OP_VIEW && gr->src[1]->src[0] == am && gr->src[1]->ne[0] * 4 + gr->src[1]->view_offs <= (size_t) am->ne[0] * 4;
#undef GGML_ROOT
            if (ok) {
                float cmin; memcpy(&cmin, (const float *) cl->op_params + 0, 4);
                ggml_moe_route_compute(params, node, am, dv, (int) gr->src[1]->ne[0], cmin);
                return idx[4] - node_n;
            }
        }
    }
#endif

    // ARGSORT read only through a view of its first k entries per row (MoE top-k): partial sort (GGML_ARGSORT_TOPK=0: full sort)
    {
        static int topk_en = -1;
        if (topk_en < 0) { const char * e = getenv("GGML_ARGSORT_TOPK"); topk_en = e ? atoi(e) : 1; }
        if (topk_en && node->op == GGML_OP_ARGSORT && node->type == GGML_TYPE_I32 && node->src[0] && node->src[0]->type == GGML_TYPE_F32 &&
            node->src[0]->nb[0] == 4 && node->ne[0] <= 1024 && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_cpu_use_count(cgraph, node) == 1) {
            const enum ggml_sort_order ord = (enum ggml_sort_order) ggml_get_op_params_i32(node, 0);
            // the view must follow with only empty ops in between: the return value skips to it (n_fused > 0 = this node is done)
            for (int i = node_n + 1; i < cgraph->n_nodes; i++) {
                const struct ggml_tensor * v = cgraph->nodes[i];
                if (v->op == GGML_OP_VIEW && v->src[0] == node) {
                    if ((ord == GGML_SORT_ORDER_ASC || ord == GGML_SORT_ORDER_DESC) && v->view_offs == 0 && v->ne[0] < node->ne[0] &&
                        v->ne[1] == node->ne[1] && v->ne[2] == node->ne[2] && v->ne[3] == node->ne[3] && v->nb[1] == node->nb[1] &&
                        v->nb[2] == node->nb[2] && v->nb[3] == node->nb[3] && v->nb[0] == 4) {
                        ggml_compute_forward_argsort_top_k(params, node, (int) v->ne[0]);
                        return i - node_n;
                    }
                    break;
                }
                if (!ggml_op_is_empty(v->op)) break;
            }
        }
    }

#ifdef GGML_USE_CPU_SDOT
    if (node->op == GGML_OP_MUL && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && node->type == GGML_TYPE_F32 &&
        node->ne[2] == 1 && node->ne[3] == 1 && node->ne[1] >= 2 && node->ne[1] <= 16 && node->src[0] && node->src[1]) {
        // ffn_moe_weighted = experts[n_embd,n_used] * w[1,n_used], then n_used row views summed by a chain of n_used-1 ADDs (decode only)
        const struct ggml_tensor * ex = node->src[0], * w = node->src[1];
        const int ne = (int) node->ne[1];
        if (ex->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && ggml_are_same_shape(ex, node) && ex->nb[0] == 4 &&
            w->ne[0] == 1 && w->ne[1] == ne && w->ne[2] == 1 && w->ne[3] == 1 && ggml_cpu_use_count(cgraph, node) == ne) {
            int i = node_n + 1;
            while (i < cgraph->n_nodes && ggml_op_is_empty(cgraph->nodes[i]->op)) i++;
            const struct ggml_tensor * prev = NULL;
            bool ok = true;
            int last = -1;
            for (int k = 1; k < ne && ok; k++, i++) {
                while (i < cgraph->n_nodes && ggml_op_is_empty(cgraph->nodes[i]->op)) i++;   // row views may be interleaved with the ADDs
                if (i >= cgraph->n_nodes) { ok = false; break; }
                const struct ggml_tensor * add = cgraph->nodes[i];
                const struct ggml_tensor * a0 = add->src[0], * a1 = add->src[1];
                ok = add->op == GGML_OP_ADD && add->type == GGML_TYPE_F32 && add->ne[0] == node->ne[0] && add->ne[1] == 1 && add->ne[2] == 1 && add->ne[3] == 1 &&
                     add->nb[0] == 4 && a0 && a1 && a1->view_src == node && a1->view_offs == (size_t) k * node->nb[1] && a1->type == GGML_TYPE_F32 && a1->nb[0] == 4 &&
                     a1->ne[0] == node->ne[0] && a1->ne[1] == 1 && ggml_cpu_use_count(cgraph, a1) == 1;
                if (ok && k == 1) ok = a0->view_src == node && a0->view_offs == 0 && a0->type == GGML_TYPE_F32 && a0->nb[0] == 4 && ggml_cpu_use_count(cgraph, a0) == 1;
                if (ok && k > 1)  ok = a0 == prev && ggml_cpu_use_count(cgraph, prev) == 1 && (prev->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
                prev = add; last = i;
            }
            if (ok && last > 0) {
                struct ggml_tensor * dst = cgraph->nodes[last];
                const struct ggml_tensor * r0 = ex->view_src ? ex->view_src : ex, * r1 = w->view_src ? w->view_src : w;
                const char * d0 = (const char *) dst->data;
                const bool overlap = (d0 < (const char *) r0->data + ggml_nbytes(r0) && (const char *) r0->data < d0 + ggml_nbytes(dst)) ||
                                     (d0 < (const char *) r1->data + ggml_nbytes(r1) && (const char *) r1->data < d0 + ggml_nbytes(dst));
                if (!overlap) {
                    ggml_moe_sum_compute(params, node, dst);
                    return last - node_n;
                }
            }
        }
    }
#endif

    return 0;
}


// ---- per-op profiling (GGML_OP_PROF=1), thread 0 only ----
#define PROF_MAX 512
struct prof_ent { char key[160]; double comp_us; double wait_us; long n; double gop; double gb; int cat; };
static struct prof_ent g_prof[PROF_MAX];
static int  g_prof_n = 0;
static int  g_prof_on = -1;
static int  g_prof_reg = 0;
static int  g_prof_every = 200;
static long g_prof_graphs = 0;
// GGML_OP_PROF: time spent outside the graph (llama.cpp graph build, allocation, input / output copies) between two decode graphs
static double g_gc_gap_us = 0, g_gc_wall_us = 0; static long g_gc_n = 0; static int64_t g_gc_last_end = 0;
static float g_gc_walls[4096];   // per-graph wall (us) of the profiled graphs: median and tail
// GGML_OP_PROF_RU=1 (with GGML_OP_PROF): per decode graph, what each compute thread suffered (getrusage(RUSAGE_THREAD): involuntary
// context switches = preempted, major / minor page faults) and what the kernel did meanwhile (/proc/vmstat kswapd scanning,
// /proc/pressure/memory stall time, CPU ticks of each kswapd and the CPU it last ran on). Printed for the slow graphs at exit.
// It tells a preempted thread (kswapd or another task on its core) from a faulting one (reclaimed or migrated weight pages).
struct ru_rec { float wall; int niv, nv, maj, minf; int nt; unsigned char t[8], tniv[8], tmaj[8]; long long scan, steal, direct, psome, pfull, swin; int kt[8]; short kc[8]; };
static struct ru_rec g_ru[4096];
static int g_ru_on = -1;
#if defined(__linux__)
#include <sys/resource.h>
#include <dirent.h>
#include <fcntl.h>
struct ru_cum { long niv, nv, maj, minf; char pad[256 - 4 * sizeof(long)]; };
static struct ru_cum g_ru_cum[256], g_ru_prev[256];
static int g_ksw_pid[8], g_ksw_n = -1;
static void ru_thread_sample(int ith) {   // each compute thread, end of its part of a decode graph
#ifdef RUSAGE_THREAD
    if (ith >= 256) return;
    struct rusage u; if (getrusage(RUSAGE_THREAD, &u) != 0) return;
    g_ru_cum[ith].niv = u.ru_nivcsw; g_ru_cum[ith].nv = u.ru_nvcsw; g_ru_cum[ith].maj = u.ru_majflt; g_ru_cum[ith].minf = u.ru_minflt;
#else
    (void) ith;
#endif
}
static void ru_threads_collect(int nth, long idx) {   // thread 0 after the graph's last barrier: per-thread deltas of this graph
    if (idx < 0 || idx >= 4096) return;
    struct ru_rec * r = &g_ru[idx]; memset(r, 0, sizeof(*r));
    for (int i = 0; i < nth && i < 256; i++) {
        const long dn = g_ru_cum[i].niv - g_ru_prev[i].niv, dv = g_ru_cum[i].nv - g_ru_prev[i].nv;
        const long dm = g_ru_cum[i].maj - g_ru_prev[i].maj, df = g_ru_cum[i].minf - g_ru_prev[i].minf;
        g_ru_prev[i] = g_ru_cum[i];
        r->niv += dn; r->nv += dv; r->maj += dm; r->minf += df;
        if ((dn > 0 || dm > 0) && r->nt < 8) { r->t[r->nt] = i; r->tniv[r->nt] = dn > 255 ? 255 : dn; r->tmaj[r->nt] = dm > 255 ? 255 : dm; r->nt++; }
    }
}
static long long ru_read_key(const char * path, const char * key) {
    char buf[8192]; int fd = open(path, O_RDONLY); if (fd < 0) return -1;
    ssize_t n = read(fd, buf, sizeof(buf) - 1); close(fd); if (n <= 0) return -1; buf[n] = 0;
    const size_t kl = strlen(key);
    for (char * p = buf; p && *p; p = strchr(p, '\n'), p = p ? p + 1 : NULL) if (!strncmp(p, key, kl) && p[kl] == ' ') return atoll(p + kl + 1);
    return -1;
}
static long long ru_psi_total(const char * which) {   // "some avg10=.. avg60=.. avg300=.. total=N"
    char buf[512]; int fd = open("/proc/pressure/memory", O_RDONLY); if (fd < 0) return -1;
    ssize_t n = read(fd, buf, sizeof(buf) - 1); close(fd); if (n <= 0) return -1; buf[n] = 0;
    char * p = strstr(buf, which); if (!p) return -1; p = strstr(p, "total="); return p ? atoll(p + 6) : -1;
}
static void ru_ksw_find(void) {
    g_ksw_n = 0; DIR * d = opendir("/proc"); if (!d) return; struct dirent * e;
    while ((e = readdir(d)) && g_ksw_n < 8) {
        if (e->d_name[0] < '0' || e->d_name[0] > '9') continue;
        char p[300], c[32] = {0}; snprintf(p, sizeof(p), "/proc/%s/comm", e->d_name);
        int fd = open(p, O_RDONLY); if (fd < 0) continue; ssize_t n = read(fd, c, sizeof(c) - 1); close(fd);
        if (n > 6 && !strncmp(c, "kswapd", 6)) { int k = atoi(c + 6); if (k >= 0 && k < 8) { g_ksw_pid[k] = atoi(e->d_name); if (k + 1 > g_ksw_n) g_ksw_n = k + 1; } }
    }
    closedir(d);
}
static void ru_ksw_stat(int k, long long * ticks, int * cpu) {
    *ticks = -1; *cpu = -1; if (!g_ksw_pid[k]) return;
    char p[64], buf[1024]; snprintf(p, sizeof(p), "/proc/%d/stat", g_ksw_pid[k]);
    int fd = open(p, O_RDONLY); if (fd < 0) return; ssize_t n = read(fd, buf, sizeof(buf) - 1); close(fd); if (n <= 0) return; buf[n] = 0;
    char * q = strrchr(buf, ')'); if (!q) return; q += 2;   // field 3 onwards
    long long f[40] = {0}; int i = 3; char * save = NULL;
    for (char * t = strtok_r(q, " ", &save); t && i < 40; t = strtok_r(NULL, " ", &save), i++) f[i] = atoll(t);
    *ticks = f[14] + f[15]; *cpu = (int) f[39];
}
static void ru_system_sample(long idx, float wall) {   // main thread, after the graph's wall is known
    static long long ps = -1, pst, pd, pps, ppf, psw, pk[8];
    if (g_ksw_n < 0) ru_ksw_find();
    const long long sc = ru_read_key("/proc/vmstat", "pgscan_kswapd"), st = ru_read_key("/proc/vmstat", "pgsteal_kswapd");
    const long long dr = ru_read_key("/proc/vmstat", "pgscan_direct"), so = ru_psi_total("some"), fu = ru_psi_total("full");
    const long long sw = ru_read_key("/proc/vmstat", "pswpin");
    long long kt[8]; int kc[8]; for (int k = 0; k < g_ksw_n; k++) ru_ksw_stat(k, &kt[k], &kc[k]);
    if (idx >= 0 && idx < 4096 && ps >= 0) {
        struct ru_rec * r = &g_ru[idx]; r->wall = wall;
        r->scan = sc - ps; r->steal = st - pst; r->direct = dr - pd; r->psome = so - pps; r->pfull = fu - ppf; r->swin = sw - psw;
        for (int k = 0; k < g_ksw_n; k++) { r->kt[k] = (int) (kt[k] - pk[k]); r->kc[k] = (short) kc[k]; }
    }
    ps = sc; pst = st; pd = dr; pps = so; ppf = fu; psw = sw; for (int k = 0; k < g_ksw_n; k++) pk[k] = kt[k];
}
static void ru_dump(long n, float p50) {
    fprintf(stderr, "=== GGML_OP_PROF_RU: graphs slower than 1.5 x p50 (%.0f us); kswapd ticks are 10 ms, kswapdN@cpu = last CPU it ran on ===\n", p50);
    double fs[6] = {0}, ss[6] = {0}; long nf = 0, ns = 0; int shown = 0;
    for (long i = 1; i < n && i < 4096; i++) {   // record 0 holds deltas since before the skip
        const struct ru_rec * r = &g_ru[i]; const int slow = r->wall > 1.5f * p50;
        double * a = slow ? ss : fs; a[0] += r->niv; a[1] += r->maj; a[2] += r->minf; a[3] += r->scan; a[4] += r->psome; a[5] += r->nv; if (slow) ns++; else nf++;
        if (!slow || shown >= 40) continue;
        shown++;
        fprintf(stderr, "  g%-4ld %6.1f ms  invol-csw %3d  majflt %3d  minflt %4d  scan %6lld steal %6lld direct %4lld  psi some %6lld full %6lld us  swapin %4lld  ksw",
                i, r->wall / 1000, r->niv, r->maj, r->minf, r->scan, r->steal, r->direct, r->psome, r->pfull, r->swin);
        for (int k = 0; k < g_ksw_n; k++) fprintf(stderr, " %d:%d@%d", k, r->kt[k], r->kc[k]);
        fprintf(stderr, "  thr");
        for (int j = 0; j < r->nt; j++) fprintf(stderr, " %d(c%d,f%d)", r->t[j], r->tniv[j], r->tmaj[j]);
        fprintf(stderr, "\n");
    }
    if (nf) fprintf(stderr, "  fast graphs (%ld): per graph invol-csw %.2f  majflt %.2f  minflt %.1f  vol-csw %.1f  kswapd scan %.0f  psi some %.0f us\n", nf, fs[0]/nf, fs[1]/nf, fs[2]/nf, fs[5]/nf, fs[3]/nf, fs[4]/nf);
    if (ns) fprintf(stderr, "  slow graphs (%ld): per graph invol-csw %.2f  majflt %.2f  minflt %.1f  vol-csw %.1f  kswapd scan %.0f  psi some %.0f us\n", ns, ss[0]/ns, ss[1]/ns, ss[2]/ns, ss[5]/ns, ss[3]/ns, ss[4]/ns);
}
#else
static void ru_thread_sample(int ith) { (void) ith; }
static void ru_threads_collect(int nth, long idx) { (void) nth; (void) idx; }
static void ru_system_sample(long idx, float wall) { (void) idx; (void) wall; }
static void ru_dump(long n, float p50) { (void) n; (void) p50; }
#endif
static void ggml_prof_dump(void) {
    static struct prof_ent tmp[PROF_MAX]; memcpy(tmp, g_prof, sizeof(g_prof)); int n0 = g_prof_n;
    double tc=0, tw=0;
    for (int i=0;i<g_prof_n;i++){tc+=g_prof[i].comp_us;tw+=g_prof[i].wait_us;}
    {struct prof_ent * g_prof = tmp; int g_prof_n = n0;
    fprintf(stderr, "\n=== GGML_OP_PROF (thread 0): compute %.1f ms, barrier-wait %.1f ms ===\n", tc/1000, tw/1000);
    if (g_gc_n) fprintf(stderr, "=== per decode graph: wall in ggml_graph_compute %.0f us, host gap between graphs %.0f us (%ld graphs) ===\n", g_gc_wall_us / g_gc_n, g_gc_gap_us / g_gc_n, g_gc_n);
    if (g_gc_n) {   // distribution: a mean pulled up by a few slow graphs (preemption, a stalled thread) vs a slower typical graph
        long n = g_gc_n < 4096 ? g_gc_n : 4096; float v[4096]; memcpy(v, g_gc_walls, n * sizeof(float));
        for (long i = 1; i < n; i++) { float x = v[i]; long j = i - 1; while (j >= 0 && v[j] > x) { v[j + 1] = v[j]; j--; } v[j + 1] = x; }
        fprintf(stderr, "=== per decode graph wall: min %.0f  p50 %.0f  p90 %.0f  max %.0f us ===\n", v[0], v[n / 2], v[(n * 9) / 10], v[n - 1]);
        if (g_ru_on > 0) ru_dump(n, v[n / 2]);
    }
    fprintf(stderr, "%-78s %9s %9s %7s %9s %6s %7s\n", "op[type,shape,mode]", "comp_ms", "wait_ms", "calls", "us/call", "TOPS", "GB/s");
    for (int k=0;k<g_prof_n;k++){
        int b=k; for (int i=k+1;i<g_prof_n;i++) if (g_prof[i].comp_us+g_prof[i].wait_us > g_prof[b].comp_us+g_prof[b].wait_us) b=i;
        struct prof_ent t=g_prof[k]; g_prof[k]=g_prof[b]; g_prof[b]=t;
        fprintf(stderr, "%-78s %9.1f %9.1f %7ld %9.1f %6.2f %7.0f\n", g_prof[k].key, g_prof[k].comp_us/1000, g_prof[k].wait_us/1000, g_prof[k].n, (g_prof[k].comp_us+g_prof[k].wait_us)/(g_prof[k].n?g_prof[k].n:1), g_prof[k].gop*1000.0/(g_prof[k].comp_us+g_prof[k].wait_us+1e-9), g_prof[k].gb*1e6/(g_prof[k].comp_us+g_prof[k].wait_us+1e-9));
    }
    // roofline by category: time (compute+wait on thread 0) vs bytes / 917 GB/s (pinned STREAM read) and ops / 24.55 TOPS
    static const char * cn[] = {"MUL_MAT dense", "MUL_MAT_ID moe", "FLASH_ATTN", "GATED_DELTA_NET", "GET_ROWS", "elementwise/norm/other", "(unused)"};
    double ct[8]={0}, cb[8]={0}, cg[8]={0}, cc[8]={0}; long cn_calls[8]={0};
    for (int k=0;k<g_prof_n;k++){ int c=g_prof[k].cat; ct[c]+=g_prof[k].comp_us+g_prof[k].wait_us; cb[c]+=g_prof[k].gb; cg[c]+=g_prof[k].gop; cc[c]+=g_prof[k].comp_us; cn_calls[c]+=g_prof[k].n; }
    fprintf(stderr, "--- roofline (all calls in this dump; ideal = max(bytes/917 GB/s, ops/24.55 TOPS)) ---\n");
    fprintf(stderr, "%-24s %9s %9s %9s %9s %7s\n", "category", "ms", "calls", "GB", "ideal_ms", "eff%");
    double tt=0, ti=0;
    for (int c=0;c<6;c++){ double ib = cb[c]/0.917, io = cg[c]/24.55; double id = ib>io?ib:io; tt+=ct[c]; ti+=id;
        fprintf(stderr, "%-24s %9.1f %9ld %9.2f %9.2f %7.1f\n", cn[c], ct[c]/1000, cn_calls[c], cb[c], id, ct[c]>0?100.0*id*1000.0/ct[c]:0.0); }
    fprintf(stderr, "%-24s %9.1f %9s %9s %9.2f %7.1f\n", "TOTAL", tt/1000, "", "", ti, tt>0?100.0*ti*1000.0/tt:0.0);
    }
}
static double ggml_prof_gop(const struct ggml_tensor * node) {
    if (node->op == GGML_OP_MUL_MAT)    return 2.0 * node->src[0]->ne[0] * node->src[0]->ne[1] * node->ne[1] * node->ne[2] * node->ne[3] * 1e-9;
    if (node->op == GGML_OP_MUL_MAT_ID) return 2.0 * node->src[0]->ne[0] * node->src[0]->ne[1] * node->ne[1] * node->ne[2] * 1e-9;
    if (node->op == GGML_OP_FLASH_ATTN_EXT && node->src[1]) return 4.0 * node->src[0]->ne[0] * node->src[0]->ne[1] * node->src[1]->ne[1] * node->src[0]->ne[2] * 1e-9;  // non-causal count
    return 0.0;
}
static double ggml_prof_bytes(const struct ggml_tensor * node) {   // bytes that must cross memory once (GB), weights as stored in the model
    #define NB(t) ((t) ? (double) ggml_nbytes(t) : 0.0)
    double b = 0.0;
    if (node->op == GGML_OP_MUL_MAT) {
        b = NB(node->src[0]);
    } else if (node->op == GGML_OP_MUL_MAT_ID) {
        const double per_exp = NB(node->src[0]) / (double) node->src[0]->ne[2];
        double ne = (double) node->ne[1] * node->ne[2]; if (ne > node->src[0]->ne[2]) ne = node->src[0]->ne[2];
        b = per_exp * ne;
    } else if (node->op == GGML_OP_FLASH_ATTN_EXT && node->src[1]) {
        b = NB(node->src[1]) + NB(node->src[2]);
    } else if (node->op == GGML_OP_GET_ROWS) {
        b = (double) node->ne[0] * node->ne[1] * node->ne[2] * (double) ggml_type_size(node->src[0]->type) / (double) ggml_blck_size(node->src[0]->type);
    } else {
        if (node->op == GGML_OP_GATED_DELTA_NET) { b = 2.0 * NB(node->src[5]); }   // state read + write
        for (int i = 0; i < GGML_MAX_SRC; i++) if (node->src[i] && node->op != GGML_OP_GATED_DELTA_NET) b += NB(node->src[i]);
        b += NB(node);
    }
    #undef NB
    return b * 1e-9;
}
static int ggml_prof_cat(const struct ggml_tensor * node) {
    switch (node->op) {
        case GGML_OP_MUL_MAT: return 0;
        case GGML_OP_MUL_MAT_ID: return 1;
        case GGML_OP_FLASH_ATTN_EXT: return 2;
        case GGML_OP_GATED_DELTA_NET: return 3;
        case GGML_OP_GET_ROWS: return 4;
        default: return 5;
    }
}
static struct prof_ent * ggml_prof_get(const struct ggml_tensor * node) {
    char key[160];
    const char * st = node->src[0] ? ggml_type_name(node->src[0]->type) : "-";
    const char * mode = (node->op == GGML_OP_MUL_MAT_ID ? node->ne[2] : node->ne[1]) > 1 ? "pp" : "tg";
    if (node->op == GGML_OP_MUL_MAT) {
        // GGML_OP_PROF_NAMES=1: also the weight's name (without its blk.N. prefix), its buffer type and whether src1 is contiguous
        static int names = -1;
        if (names < 0) names = getenv("GGML_OP_PROF_NAMES") && atoi(getenv("GGML_OP_PROF_NAMES"));
        if (names) {
            const char * nm = node->src[0]->name, * dot = nm;
            if (!strncmp(nm, "blk.", 4)) { dot = strchr(nm + 4, '.'); dot = dot ? dot + 1 : nm; }
            const char * bt = node->src[0]->buffer ? ggml_backend_buft_name(ggml_backend_buffer_get_type(node->src[0]->buffer)) : "-";
            snprintf(key, sizeof(key), "MUL_MAT[%s K=%ld M=%ld T=%ld,%s %.28s %.12s%s]", st, (long) node->src[0]->ne[0], (long) node->src[0]->ne[1],
                     (long) (node->ne[1]*node->ne[2]*node->ne[3]), mode, dot, bt, ggml_is_contiguous(node->src[1]) ? "" : " src1-nc");
        } else
        snprintf(key, sizeof(key), "MUL_MAT[%s K=%ld M=%ld T=%ld,%s]", st, (long) node->src[0]->ne[0], (long) node->src[0]->ne[1], (long) (node->ne[1]*node->ne[2]*node->ne[3]), mode);
    } else if (node->op == GGML_OP_MUL_MAT_ID) {
        snprintf(key, sizeof(key), "MUL_MAT_ID[%s K=%ld M=%ld E=%ld used=%ld tok=%ld,%s]", st, (long) node->src[0]->ne[0], (long) node->src[0]->ne[1], (long) node->src[0]->ne[2], (long) node->ne[1], (long) node->ne[2], mode);
    } else if (node->op == GGML_OP_FLASH_ATTN_EXT && node->src[1]) {
        snprintf(key, sizeof(key), "FLASH_ATTN_EXT[D=%ld H=%ld Hkv=%ld Nq=%ld Nkv=%ld k=%s,%s]", (long) node->src[0]->ne[0], (long) node->src[0]->ne[2], (long) node->src[1]->ne[2], (long) node->src[0]->ne[1], (long) node->src[1]->ne[1], ggml_type_name(node->src[1]->type), mode);
    } else if (node->op == GGML_OP_UNARY) {
        snprintf(key, sizeof(key), "UNARY.%s[ne=%ldx%ldx%ldx%ld,%s]", ggml_unary_op_name(ggml_get_unary_op(node)), (long) node->ne[0], (long) node->ne[1], (long) node->ne[2], (long) node->ne[3], mode);
    } else if (node->op == GGML_OP_RMS_NORM || node->op == GGML_OP_GATED_DELTA_NET || node->op == GGML_OP_IM2COL || node->op == GGML_OP_GET_ROWS ||
               node->op == GGML_OP_MUL || node->op == GGML_OP_ADD || node->op == GGML_OP_SSM_CONV || node->op == GGML_OP_CONCAT || node->op == GGML_OP_UNARY || node->op == GGML_OP_GLU ||
               (int) node->op >= (int) GGML_OP_COUNT - 8) {
        snprintf(key, sizeof(key), "%s[%s ne=%ldx%ldx%ldx%ld,%s]", ggml_op_name(node->op), st, (long) node->ne[0], (long) node->ne[1], (long) node->ne[2], (long) node->ne[3], mode);
    } else {
        snprintf(key, sizeof(key), "%s[%s,%s]", ggml_op_name(node->op), st, mode);
    }
    for (int i=0;i<g_prof_n;i++) if (!strcmp(g_prof[i].key,key)) return &g_prof[i];
    if (g_prof_n >= PROF_MAX) return &g_prof[PROF_MAX-1];
    struct prof_ent * e = &g_prof[g_prof_n++]; memset(e,0,sizeof(*e)); e->cat = ggml_prof_cat(node); snprintf(e->key,sizeof(e->key),"%s",key); return e;
}

// Tiny nodes (a few KB of data) cost less than one barrier: thread 0 runs them alone (nth = 1) and the barriers between
// consecutive tiny nodes are dropped. GGML_TINY=0 disables.
static int ggml_cpu_tiny_enabled(void) {
    static int v = -1;
#ifdef GGML_USE_CPU_SDOT
    if (v < 0) { const char * e = getenv("GGML_TINY"); v = e ? atoi(e) : 1; }   // FX700: 45.9 vs 44.4 tok/s
#else
    if (v < 0) { const char * e = getenv("GGML_TINY"); v = e ? atoi(e) : 0; }
#endif
    return v;
}

// GGML_NEXT_PF=N: at the end of a node, before its barrier, every thread requests the first N lines (256 B) that it will read of the next one-token
// matrix (and of the one after it on the same input: gate, up), so the wait covers the first misses
static int ggml_cpu_next_pf(void) {
    static int v = -1;
    if (v < 0) { const char * e = getenv("GGML_NEXT_PF"); v = e ? atoi(e) : 0; }
    return v;
}

static int ggml_cpu_wpf_enabled(void) {
    static int v = -1;
    if (v < 0) { const char * e = getenv("GGML_WPF"); v = e ? atoi(e) : 0; }
    return v;
}

// Tiny nodes read data that other cores (other CMGs) just wrote; thread 0 would pull those lines one miss after the other.
// GGML_TINY_PF=1: issue all line prefetches of the sources (and destination) first so the misses overlap.
static int ggml_cpu_tiny_pf_enabled(void) {
    static int v = -1;
#ifdef GGML_USE_CPU_SDOT
    if (v < 0) { const char * e = getenv("GGML_TINY_PF"); v = e ? atoi(e) : 1; }
#else
    if (v < 0) { const char * e = getenv("GGML_TINY_PF"); v = e ? atoi(e) : 0; }
#endif
    return v;
}
static void ggml_cpu_tiny_prefetch(const struct ggml_tensor * node) {
#if defined(__aarch64__)
    for (int s = -1; s < GGML_MAX_SRC; s++) {
        const struct ggml_tensor * t = s < 0 ? node : node->src[s];
        if (!t || !t->data) continue;
        const size_t nbytes = ggml_nbytes(t);
        if (nbytes == 0 || nbytes > 65536) continue;
        const char * p = (const char *) t->data;
        for (size_t o = 0; o < nbytes; o += 256) {
            if (s < 0) __asm__ volatile("prfm pstl1keep, [%0]" :: "r"(p + o)); else __asm__ volatile("prfm pldl1keep, [%0]" :: "r"(p + o));
        }
        if (s < 0) __asm__ volatile("prfm pstl1keep, [%0]" :: "r"(p + nbytes - 1)); else __asm__ volatile("prfm pldl1keep, [%0]" :: "r"(p + nbytes - 1));
    }
#else
    (void) node;
#endif
}

static bool ggml_cpu_node_tiny(const struct ggml_tensor * node) {
    const int64_t LIM = 8192;
    // many short rows are not tiny: per-row cost (index math, a memcpy or a kernel call per row) dominates. In prefill the MoE
    // weight normalization GET_ROWS(1x8x512) > SUM_ROWS(1x512) > CLAMP > DIV(8x512) ran on thread 0 alone: 4096 rows, 330 us per
    // layer, 12.9 ms per 512-token prefill. GGML_TINY_ROWS (default 128, 0 = no limit). Decode tiny nodes have at most 64 rows.
    static int max_rows = -1;
    if (max_rows < 0) { const char * e = getenv("GGML_TINY_ROWS"); max_rows = e ? atoi(e) : 128; if (max_rows <= 0) max_rows = INT_MAX; }
    if (node->op != GGML_OP_SET_ROWS && ggml_nrows(node) > max_rows) return false;
    switch (node->op) {
        case GGML_OP_ADD: case GGML_OP_SUB: case GGML_OP_MUL: case GGML_OP_DIV: case GGML_OP_SCALE:
        case GGML_OP_CLAMP: case GGML_OP_FILL: case GGML_OP_CPY: case GGML_OP_CONT: case GGML_OP_DUP:
        case GGML_OP_SQR: case GGML_OP_SQRT: case GGML_OP_CONCAT:
        case GGML_OP_SUM_ROWS: case GGML_OP_L2_NORM:
            return ggml_nelements(node) <= LIM && (!node->src[0] || ggml_nelements(node->src[0]) <= LIM);
        case GGML_OP_UNARY: case GGML_OP_GLU: case GGML_OP_SOFT_MAX:
#if defined(__ARM_FEATURE_SVE)
            if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SOFTPLUS && node->src[0]->type == GGML_TYPE_F32) return ggml_nelements(node) <= 512;   // vectorized
#endif
            // exp/log inside: about 8 ns per element on one thread, so a much lower limit
            return ggml_nelements(node) <= 256 && (!node->src[0] || ggml_nelements(node->src[0]) <= 512);
        case GGML_OP_SET_ROWS:
            return node->src[0] && ggml_nelements(node->src[0]) <= LIM;
        case GGML_OP_GET_ROWS:
            return node->src[0] && !ggml_is_quantized(node->src[0]->type) && ggml_nelements(node) <= LIM && ggml_nelements(node->src[0]) <= (1 << 20);
        case GGML_OP_CUSTOM: {   // the fused GDN gates (64 values, thread 0 does all of it anyway)
            const char * id = ggml_internal_op_id(node);
            return id && strcmp(id, "ggml_internal_gdn_gates") == 0 && ggml_nelements(node) <= 256;
        }
        default:
            return false;
    }
}

static struct ggml_tensor * ggml_cpu_next_node(const struct ggml_cgraph * cgraph, int node_n) {
    for (int i = node_n + 1; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * n = cgraph->nodes[i];
        if (ggml_op_is_empty(n->op) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
        if (ggml_nelements(n) == 0) continue;   // skipped without a barrier by the node loop: the node after it must decide about ours (Inkling 2, 2 - 3 tokens a pass)
        return n;
    }
    return NULL;
}

// ---- node trace (GGML_NODE_TRACE=K): per-node timeline of the K-th large graph, thread 0 ----
// ---------------------------------------------------------------- deep profiling
// GGML_TL=K: per-thread timeline of graph K (1-based, counting every graph this process computes). Each thread records, for every
//   node it passes, t0 (node start), t1 (own work done = arrival at the barrier) and t2 (barrier left). Written at the end of that
//   graph to GGML_TL_FILE (default /tmp/ggml-tl-<pid>.csv); analyze with a64fx/tools/tl-analyze.py.
// GGML_PMU=1: per-thread hardware counters (perf_event group: cycles, instructions, STALL_BACKEND, STALL_FRONTEND, L1D and L2D
//   refills) around each node's work and around its barrier, summed per node index over all graphs after GGML_PMU_SKIP graphs,
//   written at exit to GGML_PMU_FILE (default /tmp/ggml-pmu-<pid>.csv). Counter reads are syscalls: use a separate run for timing.
#define TL_MAXN 8192
#define TL_MAXT 64
struct tl_ev { int32_t node; int16_t flags; int16_t pad; uint64_t t0, t1, t2; };
static struct tl_ev * g_tl_buf[TL_MAXT];
static int g_tl_cnt[TL_MAXT];
static int g_tl_k = -1;
static atomic_int g_tl_graph;   // graphs finished
// GGML_CHK=K: value checksums of graph K (1-based, like GGML_TL): for every node thread 0 writes name, op, shape, sum, sum of squares
// and the first element right after the node is complete (before its buffer can be reused), to GGML_CHK_FILE (default
// /tmp/ggml-chk-<pid>.csv). Compare two runs with a64fx/tools/tl-analyze.py chk A B. Debug only (serial pass over each output).
static int g_chk_k = -1;
static FILE * g_chk_f = NULL;
static void ggml_chk_node(const struct ggml_tensor * t, int idx) {
    if (!g_chk_f) {
        char fn[256]; const char * e = getenv("GGML_CHK_FILE");
        if (e) snprintf(fn, sizeof fn, "%s", e); else snprintf(fn, sizeof fn, "/tmp/ggml-chk-%d.csv", (int) getpid());
        g_chk_f = fopen(fn, "w"); if (!g_chk_f) return;
        fprintf(g_chk_f, "idx,name,op,ne0,ne1,ne2,sum,sumsq,first\n");
    }
    if (t->type != GGML_TYPE_F32 || !t->data) return;
    double s = 0, q = 0; float first = 0; bool have = false;
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++) for (int64_t i2 = 0; i2 < t->ne[2]; i2++) for (int64_t i1 = 0; i1 < t->ne[1]; i1++) {
        const float * r = (const float *) ((const char *) t->data + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3]);
        for (int64_t i0 = 0; i0 < t->ne[0]; i0++) { const float v = *(const float *) ((const char *) r + i0*t->nb[0]); s += v; q += (double) v * v; if (!have) { first = v; have = true; } }
    }
    char nm[64]; snprintf(nm, sizeof nm, "%s", t->name); for (char * c = nm; *c; c++) if (*c == ',') *c = ';';
    fprintf(g_chk_f, "%d,%s,%s,%ld,%ld,%ld,%.9e,%.9e,%.9e\n", idx, nm, ggml_op_name(t->op), (long) t->ne[0], (long) t->ne[1], (long) t->ne[2], s, q, (double) first);
}
static inline uint64_t tl_now(void) {
#if defined(__aarch64__)
    uint64_t v; __asm__ volatile("isb; mrs %0, cntvct_el0" : "=r"(v)); return v;
#else
    return (uint64_t) ggml_time_us() * 1000;
#endif
}
static double tl_ticks_per_us(void) {
#if defined(__aarch64__)
    uint64_t f; __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f)); return (double) f / 1e6;
#else
    return 1000.0;
#endif
}
static void tl_dump(const struct ggml_cgraph * g, int nth) {
    char fn[256]; const char * e = getenv("GGML_TL_FILE");
    if (e) snprintf(fn, sizeof fn, "%s", e); else snprintf(fn, sizeof fn, "/tmp/ggml-tl-%d.csv", (int) getpid());
    FILE * f = fopen(fn, "w"); if (!f) return;
    uint64_t tmin = UINT64_MAX;
    for (int t = 0; t < nth && t < TL_MAXT; t++) for (int i = 0; i < g_tl_cnt[t]; i++) if (g_tl_buf[t][i].t0 < tmin) tmin = g_tl_buf[t][i].t0;
    const double tpu = tl_ticks_per_us();
    fprintf(f, "# ticks_per_us=%.3f nth=%d n_nodes=%d graph=%d\nith,node,op,name,ne0,ne1,ne2,src0type,flags,t0_us,t1_us,t2_us\n", tpu, nth, g->n_nodes, g_tl_k);
    for (int t = 0; t < nth && t < TL_MAXT; t++) for (int i = 0; i < g_tl_cnt[t]; i++) {
        const struct tl_ev * ev = &g_tl_buf[t][i]; const struct ggml_tensor * n = g->nodes[ev->node];
        char op[40];
        if (n->op == GGML_OP_UNARY) snprintf(op, sizeof op, "UNARY.%s", ggml_unary_op_name(ggml_get_unary_op(n)));
        else if (n->op == GGML_OP_GLU) snprintf(op, sizeof op, "GLU.%s", ggml_glu_op_name(ggml_get_glu_op(n)));
        else snprintf(op, sizeof op, "%s", ggml_op_name(n->op));
        fprintf(f, "%d,%d,%s,%s,%ld,%ld,%ld,%s,%d,%.3f,%.3f,%.3f\n", t, ev->node, op, n->name, (long) n->ne[0], (long) n->ne[1], (long) n->ne[2],
                n->src[0] ? ggml_type_name(n->src[0]->type) : "-", ev->flags,
                (ev->t0 - tmin) / tpu, (ev->t1 - tmin) / tpu, (ev->t2 - tmin) / tpu);
    }
    fclose(f);
    fprintf(stderr, "GGML_TL: wrote %s (graph %d, %d threads)\n", fn, g_tl_k, nth);
}

#if defined(__linux__)
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <sys/ioctl.h>
#define PMU_NEV 6
struct pmu_acc { uint64_t c[2][PMU_NEV]; uint64_t calls; double ns[2]; };   // [0] node work, [1] its barrier
static int g_pmu_on = -1; static long g_pmu_skip = 0; static atomic_int g_pmu_failed;
static __thread int g_pmu_fd = -1;
static struct pmu_acc * g_pmu_tab[TL_MAXT];      // per thread, per node index
static const char * g_pmu_label[TL_MAXN];       // node labels (thread 0)
static atomic_int g_pmu_graphs;
static int pmu_open(void) {
    // GGML_PMU=1: stalls and data refills; GGML_PMU=2: instruction-cache refills and TLB walks (Arm common events)
    struct pmu_ev { uint32_t type; uint64_t cfg; };
    static const struct pmu_ev ev1[PMU_NEV] = {
        { PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES }, { PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS },
        { PERF_TYPE_RAW, 0x24 /* STALL_BACKEND */ }, { PERF_TYPE_RAW, 0x23 /* STALL_FRONTEND */ },
        { PERF_TYPE_RAW, 0x03 /* L1D_CACHE_REFILL */ }, { PERF_TYPE_RAW, 0x17 /* L2D_CACHE_REFILL */ } };
    static const struct pmu_ev ev2[PMU_NEV] = {
        { PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES }, { PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS },
        { PERF_TYPE_RAW, 0x01 /* L1I_CACHE_REFILL */ }, { PERF_TYPE_RAW, 0x02 /* L1I_TLB_REFILL */ },
        { PERF_TYPE_RAW, 0x34 /* DTLB_WALK */ }, { PERF_TYPE_RAW, 0x35 /* ITLB_WALK */ } };
    static const struct pmu_ev ev3[PMU_NEV] = {
        { PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES }, { PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS },
        { PERF_TYPE_RAW, 0x05 /* L1D_TLB_REFILL */ }, { PERF_TYPE_RAW, 0x2D /* L2D_TLB_REFILL */ },
        { PERF_TYPE_RAW, 0x02 /* L1I_TLB_REFILL */ }, { PERF_TYPE_RAW, 0x01 /* L1I_CACHE_REFILL */ } };
    const struct pmu_ev * ev = g_pmu_on == 3 ? ev3 : g_pmu_on == 2 ? ev2 : ev1;
    int lead = -1;
    for (int i = 0; i < PMU_NEV; i++) {
        struct perf_event_attr a; memset(&a, 0, sizeof a);
        a.size = sizeof a; a.type = ev[i].type; a.config = ev[i].cfg; a.exclude_kernel = 1; a.exclude_hv = 1;
        a.read_format = PERF_FORMAT_GROUP; a.disabled = (i == 0);
        const int fd = (int) syscall(SYS_perf_event_open, &a, 0, -1, lead, 0);
        if (fd < 0) {
            if (i == 0) { if (atomic_exchange(&g_pmu_failed, 1) == 0) fprintf(stderr, "GGML_PMU: perf_event_open failed (errno %d); check /proc/sys/kernel/perf_event_paranoid\n", errno); return -2; }
            fprintf(stderr, "GGML_PMU: event %d unavailable (errno %d), its column stays 0\n", i, errno); continue;
        }
        if (i == 0) lead = fd;
    }
    ioctl(lead, PERF_EVENT_IOC_ENABLE, 0);
    return lead;
}
static inline void pmu_read(uint64_t * v) {
    uint64_t buf[1 + PMU_NEV]; memset(buf, 0, sizeof buf);
    if (read(g_pmu_fd, buf, sizeof buf) <= 0) { memset(v, 0, PMU_NEV * 8); return; }
    for (int i = 0; i < PMU_NEV; i++) v[i] = i < (int) buf[0] ? buf[1 + i] : 0;
}
static void pmu_dump(void) {
    char fn[256]; const char * e = getenv("GGML_PMU_FILE");
    if (e) snprintf(fn, sizeof fn, "%s", e); else snprintf(fn, sizeof fn, "/tmp/ggml-pmu-%d.csv", (int) getpid());
    FILE * f = fopen(fn, "w"); if (!f) return;
    fprintf(f, "# graphs=%d skip=%ld set=%d\nnode,label,calls,part,ns_sum_threads,cycles,instr,%s\n", atomic_load(&g_pmu_graphs), g_pmu_skip, g_pmu_on,
            g_pmu_on == 3 ? "l1d_tlb_refill,l2d_tlb_refill,l1i_tlb_refill,l1i_refill" :
            g_pmu_on == 2 ? "l1i_refill,l1i_tlb_refill,dtlb_walk,itlb_walk" : "stall_be,stall_fe,l1d_refill,l2d_refill");
    for (int n = 0; n < TL_MAXN; n++) {
        if (!g_pmu_label[n]) continue;
        for (int p = 0; p < 4; p++) {   // 0 work, 1 barrier (all threads); 2 work, 3 barrier (thread 0 alone)
            uint64_t c[PMU_NEV] = {0}; double ns = 0; uint64_t calls = 0;
            for (int t = 0; t < (p >= 2 ? 1 : TL_MAXT); t++) if (g_pmu_tab[t]) { const struct pmu_acc * a = &g_pmu_tab[t][n]; for (int i = 0; i < PMU_NEV; i++) c[i] += a->c[p & 1][i]; ns += a->ns[p & 1] * 1000.0 / tl_ticks_per_us(); if (t == 0) calls = a->calls; }
            if (!calls) continue;
            static const char * pn[4] = { "work", "barrier", "work_t0", "barrier_t0" };
            fprintf(f, "%d,%s,%llu,%s,%.0f,%llu,%llu,%llu,%llu,%llu,%llu\n", n, g_pmu_label[n], (unsigned long long) calls, pn[p], ns,
                    (unsigned long long) c[0], (unsigned long long) c[1], (unsigned long long) c[2], (unsigned long long) c[3], (unsigned long long) c[4], (unsigned long long) c[5]);
        }
    }
    fclose(f);
    fprintf(stderr, "GGML_PMU: wrote %s\n", fn);
}
#endif

struct trace_ent { int idx; int fused; int tiny; char op[28]; char name[28]; long ne[3]; double comp, wait; };
static struct trace_ent g_trace[4096]; static int g_trace_n = 0, g_trace_seen = 0;
static void ggml_trace_dump(void) {
    fprintf(stderr, "\n=== GGML_NODE_TRACE (thread 0, one graph, %d nodes executed) ===\n idx  op                       name                       ne0 x ne1 x ne2        tiny fused   comp_us  wait_us\n", g_trace_n);
    double tc = 0, tw = 0;
    for (int i = 0; i < g_trace_n; i++) { tc += g_trace[i].comp; tw += g_trace[i].wait; if (i < 280) fprintf(stderr, "%4d  %-24s %-26s %6ld x %5ld x %-5ld %4d %5d %9.1f %8.1f\n", g_trace[i].idx, g_trace[i].op, g_trace[i].name, g_trace[i].ne[0], g_trace[i].ne[1], g_trace[i].ne[2], g_trace[i].tiny, g_trace[i].fused, g_trace[i].comp, g_trace[i].wait); }
    fprintf(stderr, "--- total: comp %.1f us, wait %.1f us over %d nodes ---\n", tc, tw, g_trace_n);
    static char keys[96][28]; static double kc[96], kw[96]; static int kn[96]; int nk = 0;
    for (int i = 0; i < g_trace_n; i++) { int k = 0; for (; k < nk; k++) if (!strcmp(keys[k], g_trace[i].op)) break; if (k == nk && nk < 96) { snprintf(keys[nk], 28, "%s", g_trace[i].op); kc[nk] = kw[nk] = 0; kn[nk] = 0; nk++; } if (k < 96) { kc[k] += g_trace[i].comp; kw[k] += g_trace[i].wait; kn[k]++; } }
    for (int a = 0; a < nk; a++) for (int b = a + 1; b < nk; b++) if (kc[b] + kw[b] > kc[a] + kw[a]) { double t; int ti; char tk[28]; t = kc[a]; kc[a] = kc[b]; kc[b] = t; t = kw[a]; kw[a] = kw[b]; kw[b] = t; ti = kn[a]; kn[a] = kn[b]; kn[b] = ti; memcpy(tk, keys[a], 28); memcpy(keys[a], keys[b], 28); memcpy(keys[b], tk, 28); }
    fprintf(stderr, "--- by op (this graph): op nodes comp_us wait_us avg_us ---\n");
    for (int k = 0; k < nk && k < 24; k++) fprintf(stderr, "%-26s %5d %9.1f %9.1f %7.2f\n", keys[k], kn[k], kc[k], kw[k], (kc[k] + kw[k]) / kn[k]);
    g_trace_n = 0;
}

// Flush subnormal floats to zero (FPCR.FZ: scalar, Advanced SIMD and SVE) on every compute thread. A64FX handles subnormal
// operands and results slowly; the strongly decaying GDN state of a few heads in layers 0 and 1 goes subnormal over a prompt, and
// one thread ran 7x longer there in every 512-token prefill (17 + 13 ms). tlD (fx15): prefill graph 973 -> 907 ms, GDN 94 -> 65 ms,
// pp512 median 511.5 -> 558.5 (+9.2%, mirrored), greedy output identical. Default on; GGML_FZ=0 keeps subnormals.
static void ggml_cpu_apply_fz(void) {
#if defined(__aarch64__)
    static int fz = -1;
    // GGML_FZ=2 also sets FPCR.FZ16 (half-precision data processing; under test: f16 KV cache / f16 conv operands)
    if (fz < 0) { const char * e = getenv("GGML_FZ"); fz = e ? atoi(e) : 1; }
    if (!fz) return;
    const uint64_t want = (1ull << 24) | (fz >= 2 ? (1ull << 19) : 0);
    uint64_t f; __asm__ volatile("mrs %0, fpcr" : "=r"(f));
    if ((f & want) != want) { f |= want; __asm__ volatile("msr fpcr, %0" : : "r"(f)); }
#endif
}

// GGML_NODE_TRACE counts graphs with more nodes than this (GGML_NODE_TRACE_MIN, 1000: a whole model; a pipeline stage has fewer)
static int g_trace_min = 1000;

// GGML_CPU_PLAN_PROF=1 also: thread 0's way into the parallel region, the graph itself, and the way out (us per graph)
static int g_rg_on = -1; static double g_rg[3] = {0, 0, 0}; static long g_rg_n = 0; static int64_t g_rg_t[2]; static float g_rg_b[4096];
static int rg_cmp(const void * a, const void * b) { const float x = *(const float *) a, y = *(const float *) b; return (x > y) - (x < y); }
static void rg_dump(void) { if (g_rg_n) qsort(g_rg_b, g_rg_n < 4096 ? g_rg_n : 4096, sizeof(float), rg_cmp); if (g_rg_n) fprintf(stderr, "GGML_CPU_PLAN_PROF region: %ld graphs, before %.1f us, first node to last barrier %.1f us, after %.1f us; before: p50 %.0f, p90 %.0f, max %.0f us\n", g_rg_n, g_rg[0] / g_rg_n, g_rg[1] / g_rg_n, g_rg[2] / g_rg_n,
    (double) g_rg_b[(g_rg_n < 4096 ? g_rg_n : 4096) / 2], (double) g_rg_b[(g_rg_n < 4096 ? g_rg_n : 4096) * 9 / 10], (double) g_rg_b[(g_rg_n < 4096 ? g_rg_n : 4096) - 1]); }

static thread_ret_t ggml_graph_compute_thread(void * data) {
    struct ggml_compute_state * state = (struct ggml_compute_state *) data;
    struct ggml_threadpool    * tp    = state->threadpool;
    ggml_tls_ith = state->ith;
    ggml_cpu_apply_fz();

    const struct ggml_cgraph * cgraph = tp->cgraph;
    const struct ggml_cplan  * cplan  = tp->cplan;

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_set_numa_thread_affinity(state->ith);
#else
    set_numa_thread_affinity(state->ith);
#endif

    struct ggml_compute_params params = {
        /*.ith        =*/ state->ith,
        /*.nth        =*/ atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK,
        /*.wsize      =*/ cplan->work_size,
        /*.wdata      =*/ cplan->work_data,
        /*.threadpool =*/ tp,
        /*.use_ref    =*/ cplan->use_ref,
    };

#ifdef GGML_USE_OPENMP
    GGML_PRINT_DEBUG("thread #%d compute-start cplan %p\n", state->ith, (const void *)cplan);
#else
    GGML_PRINT_DEBUG("thread #%d compute-start cplan %p last-graph %d\n", state->ith, (const void *)cplan, state->last_graph);
#endif

    if (g_rg_on > 0 && state->ith == 0) g_rg_t[0] = ggml_time_us();
#ifdef GGML_USE_CPU_SDOT
    if (g_ra_on < 0) g_ra_on = ggml_sdot_ra_on();
    if (g_ra_on > 0 && ggml_sdot_ra_begin(cgraph->uid, params.nth)) {
        for (int i = 0; i < cgraph->n_nodes; i++) {
            const struct ggml_tensor * t = cgraph->nodes[i]; int iu, ig;
            if (t->op != GGML_OP_MUL_MAT) continue;
            if (ggml_cpu_glu_triple(cgraph, i, params.nth, &iu, &ig)) {
                const struct ggml_tensor * gl = cgraph->nodes[ig];
                ggml_sdot_ra_add(gl->src[0], gl->src[1], state->ith, params.nth); i = ig;
            } else ggml_sdot_ra_add(t, NULL, state->ith, params.nth);
        }
    }
#endif
    bool wpf_done = false; int chain_start = 0;
    int trace_on = 0;
    if (state->ith == 0) {
        static int trace_k = -1;
        if (trace_k < 0) { const char * e = getenv("GGML_NODE_TRACE"); trace_k = e ? atoi(e) : 0; if (getenv("GGML_NODE_TRACE_MIN")) g_trace_min = atoi(getenv("GGML_NODE_TRACE_MIN")); }
        if (trace_k > 0 && cgraph->n_nodes > g_trace_min && g_trace_seen + 1 == trace_k) { trace_on = 1; g_trace_n = 0; }
    }
#ifdef GGML_USE_CPU_SDOT
    const bool bp_on = g_bp_on && g_bp.nth == params.nth;   // the plan was built for this thread count
#endif
    if (g_tl_k < 0) { const char * e = getenv("GGML_TL"); g_tl_k = e ? atoi(e) : 0; }
    const int tl_on = g_tl_k > 0 && atomic_load(&g_tl_graph) + 1 == g_tl_k && state->ith < TL_MAXT;
    if (g_chk_k < 0 && state->ith == 0) { const char * e = getenv("GGML_CHK"); g_chk_k = e ? atoi(e) : 0; }
    const int chk_graph = g_chk_k > 0 && atomic_load(&g_tl_graph) + 1 == g_chk_k;   // every thread: the extra barrier below
    const int chk_on = chk_graph && state->ith == 0;
    // allocate and touch the event buffer one graph early: faulting 256 KB per thread inside the recorded graph (48 threads at once,
    // on the process's memory-map lock) put 10-20 ms stalls into MoE nodes of the recorded graph (FX700, dsA / dsB)
    if (g_tl_k > 1 && atomic_load(&g_tl_graph) + 2 == g_tl_k && state->ith < TL_MAXT && !g_tl_buf[state->ith]) {
        g_tl_buf[state->ith] = (struct tl_ev *) malloc(sizeof(struct tl_ev) * TL_MAXN);
        memset(g_tl_buf[state->ith], 0, sizeof(struct tl_ev) * TL_MAXN);
    }
    if (tl_on) { if (!g_tl_buf[state->ith]) g_tl_buf[state->ith] = (struct tl_ev *) malloc(sizeof(struct tl_ev) * TL_MAXN); g_tl_cnt[state->ith] = 0; }
#if defined(__linux__)
    if (g_pmu_on < 0 && state->ith == 0) { const char * e = getenv("GGML_PMU"); g_pmu_skip = getenv("GGML_PMU_SKIP") ? atol(getenv("GGML_PMU_SKIP")) : 0; g_pmu_on = (e && atoi(e) > 0) ? (atoi(e) >= 2 && atoi(e) <= 3 ? atoi(e) : 1) : 0; if (g_pmu_on) atexit(pmu_dump); }
    const int pmu_on = g_pmu_on > 0 && state->ith < TL_MAXT && atomic_load(&g_pmu_graphs) >= g_pmu_skip;
    if (pmu_on && g_pmu_fd == -1 && !atomic_load(&g_pmu_failed)) g_pmu_fd = pmu_open();
    if (pmu_on && !g_pmu_tab[state->ith]) g_pmu_tab[state->ith] = (struct pmu_acc *) calloc(TL_MAXN, sizeof(struct pmu_acc));
    uint64_t pmu_a[PMU_NEV], pmu_b[PMU_NEV], pmu_c[PMU_NEV];
#endif
    for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit(&tp->abort, memory_order_relaxed) != node_n; node_n++) {
        struct ggml_tensor * node = cgraph->nodes[node_n];

        if (ggml_op_is_empty(node->op)) {
            // skip NOPs
            continue;
        }

        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
#ifdef GGML_USE_CPU_SDOT
        if (bp_on && g_bp.skip[node_n]) {
            continue;   // computed in an earlier batch (its barrier came with that batch)
        }
#endif

        // nodes that produce zero elements (state-reset FILL/GET_ROWS/CPY with 0 rows) do nothing: skip them and their barrier on every thread
        if (ggml_nelements(node) == 0) {
            continue;
        }

        // TODO: move fused-op detection into ggml_graph_plan so fusion decisions are made once at planning time
        // Try fused ops, fall back to normal compute
        if (g_prof_on < 0) { const char * e = getenv("GGML_OP_PROF"); g_prof_on = (e && *e && *e != '0'); if (g_prof_on && atoi(e) > 1) g_prof_every = atoi(e); }
        const int64_t prof_t0 = ((g_prof_on || trace_on) && state->ith == 0) ? ggml_time_us() : 0;
        const int tl_node = node_n;
        const uint64_t tl_t0 = tl_on ? tl_now() : 0;
#if defined(__linux__)
        const uint64_t pmu_ta = (pmu_on && g_pmu_fd >= 0) ? tl_now() : 0;
        if (pmu_on && g_pmu_fd >= 0) pmu_read(pmu_a);
#endif
        bool tiny = ggml_cpu_tiny_enabled() && params.nth > 1 && ggml_cpu_node_tiny(node);
        if (!tiny) { wpf_done = false; chain_start = node_n + 1; }
        int n_fused = 0; bool batched = false;
#ifdef GGML_USE_CPU_SDOT
        if (bp_on && g_bp.first[node_n] >= 0) {   // the plan made the same tiny / empty decisions
            n_fused = ggml_cpu_batch_run(cgraph, node_n, &params); batched = true;
        }
#endif
        if (!batched) n_fused = (!tiny || node->op == GGML_OP_SOFT_MAX || node->op == GGML_OP_SCALE) ? ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan) : 0;   // the router chain starts at a (tiny) SOFT_MAX, the hc mix at a (tiny) SCALE
        if (n_fused > 0 && node->op == GGML_OP_SCALE) tiny = false;   // SCALE -> SILU -> MUL_MAT ran on all threads: barrier after it
        struct ggml_tensor * prof_node = node;
        if (n_fused > 0) {
            node_n += n_fused;
        } else if (batched) {
            // done in ggml_cpu_batch
        } else if (tiny) {
            if (state->ith != 0 && ggml_cpu_wpf_enabled() && !wpf_done) {
                // idle during the chain of tiny nodes: pull the next big matmul's weights into this CMG's L2
                wpf_done = true;
                for (int i = node_n + 1; i < cgraph->n_nodes && i < node_n + 64; i++) {
                    struct ggml_tensor * nx = cgraph->nodes[i];
                    if (ggml_op_is_empty(nx->op) || (nx->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_cpu_node_tiny(nx)) continue;
                    if (nx->op == GGML_OP_MUL_MAT || nx->op == GGML_OP_MUL_MAT_ID) {
                        bool ready = true;
                        if (nx->op == GGML_OP_MUL_MAT_ID) {   // the expert ids must come from before this chain
                            const struct ggml_tensor * ids = nx->src[2]; const struct ggml_tensor * root = ids->view_src ? ids->view_src : ids;
                            ready = false;
                            for (int j = chain_start - 1; j >= 0 && j >= chain_start - 12; j--) if (cgraph->nodes[j] == root) { ready = true; break; }
                        }
                        if (ready) ggml_sdot_prefetch(nx, state->ith, params.nth);
                    }
                    break;
                }
            }
            if (state->ith == 0) {
                if (ggml_cpu_tiny_pf_enabled()) ggml_cpu_tiny_prefetch(node);
                struct ggml_compute_params solo = params; solo.ith = 0; solo.nth = 1;
                ggml_tls_solo = 1;
                ggml_compute_forward(&solo, node);
                ggml_tls_solo = 0;
            }
        } else {
            ggml_compute_forward(&params, node);
        }
        const int64_t prof_t1 = prof_t0 ? ggml_time_us() : 0;
        const uint64_t tl_t1 = tl_on ? tl_now() : 0;
#if defined(__linux__)
        if (pmu_on && g_pmu_fd >= 0) pmu_read(pmu_b);
        const uint64_t pmu_tb = (pmu_on && g_pmu_fd >= 0) ? tl_now() : 0;
#endif

        if (state->ith == 0 && cplan->abort_callback &&
                cplan->abort_callback(cplan->abort_callback_data)) {
            atomic_store_explicit(&tp->abort, node_n + 1, memory_order_relaxed);
            tp->ec    = GGML_STATUS_ABORTED;
        }

#ifdef GGML_USE_CPU_SDOT
        if (!tiny && ggml_cpu_next_pf() > 0 && params.nth >= 16) {
            const struct ggml_tensor * m = NULL;
            for (int i = node_n + 1, k = 0; i < cgraph->n_nodes && k < 12; i++) {
                const struct ggml_tensor * t = cgraph->nodes[i];
                if (ggml_op_is_empty(t->op)) continue;
                k++;
                if (t->op != GGML_OP_MUL_MAT) { if (m) break; continue; }
                if (m && t->src[1] != m->src[1]) break;
                ggml_sdot_prefetch_start(t, state->ith, params.nth, ggml_cpu_next_pf());
                if (m) break;
                m = t;
            }
        }
#endif

        bool synced = false;
        if (node_n + 1 < cgraph->n_nodes) {
            struct ggml_tensor * nx = tiny ? ggml_cpu_next_node(cgraph, node_n) : NULL;
            if (!(nx && ggml_cpu_node_tiny(nx) && nx->op != GGML_OP_SOFT_MAX && nx->op != GGML_OP_SCALE)) {   // those two may start a chain that all threads run
                ggml_barrier(state->threadpool);
                synced = true;
            }
        }
        if (chk_on && !batched) ggml_chk_node(cgraph->nodes[node_n], node_n);   // complete: after its barrier, or computed by thread 0 (tiny)
        // the other threads must not start the next node while thread 0 reads this one: the next node may write it in place
        // (SILU on SSM_CONV, MUL on RMS_NORM, ...), which made decode checksums differ run to run at 48 threads but not at 1
        if (chk_graph && !batched && synced) ggml_barrier(state->threadpool);
        if (tl_on && g_tl_cnt[state->ith] < TL_MAXN) {
            struct tl_ev * ev = &g_tl_buf[state->ith][g_tl_cnt[state->ith]++];
            ev->node = tl_node; ev->flags = (int16_t) ((tiny ? 1 : 0) | (batched ? 2 : 0) | (n_fused > 0 ? 4 : 0)); ev->t0 = tl_t0; ev->t1 = tl_t1; ev->t2 = tl_now();
        }
#if defined(__linux__)
        if (pmu_on && g_pmu_fd >= 0 && tl_node < TL_MAXN) {
            pmu_read(pmu_c);
            struct pmu_acc * a = &g_pmu_tab[state->ith][tl_node];
            for (int i = 0; i < PMU_NEV; i++) { a->c[0][i] += pmu_b[i] - pmu_a[i]; a->c[1][i] += pmu_c[i] - pmu_b[i]; }
            const uint64_t pmu_tc = tl_now();
            a->ns[0] += (double) (pmu_tb - pmu_ta); a->ns[1] += (double) (pmu_tc - pmu_tb);   // ticks, converted at dump
            a->calls++;
            if (state->ith == 0 && !g_pmu_label[tl_node]) {
                char * l = (char *) malloc(96);
                snprintf(l, 96, "%s|%s|%s|%ldx%ldx%ld%s", prof_node->op == GGML_OP_UNARY ? ggml_unary_op_name(ggml_get_unary_op(prof_node)) : ggml_op_name(prof_node->op),
                         prof_node->src[0] ? ggml_type_name(prof_node->src[0]->type) : "-", prof_node->name, (long) prof_node->ne[0], (long) prof_node->ne[1], (long) prof_node->ne[2],
                         tiny ? "|tiny" : batched ? "|batched" : n_fused > 0 ? "|fused" : "");
                for (char * p = l; *p; p++) if (*p == ',') *p = ';';
                g_pmu_label[tl_node] = l;
            }
        }
#endif
        if (prof_t0) {
            const int64_t prof_t2 = ggml_time_us();
            if (g_prof_on) {
                struct prof_ent * pe = ggml_prof_get(prof_node);
                pe->comp_us += (double)(prof_t1 - prof_t0); pe->wait_us += (double)(prof_t2 - prof_t1); pe->n++; pe->gop += ggml_prof_gop(prof_node); pe->gb += ggml_prof_bytes(prof_node);
            }
            if (trace_on && g_trace_n < 4096) {
                struct trace_ent * te = &g_trace[g_trace_n++];
                te->idx = node_n; te->fused = n_fused; te->tiny = tiny;
                if (prof_node->op == GGML_OP_UNARY) snprintf(te->op, sizeof te->op, "UNARY.%s", ggml_unary_op_name(ggml_get_unary_op(prof_node)));
                else if (prof_node->op == GGML_OP_GLU) snprintf(te->op, sizeof te->op, "GLU.%s", ggml_glu_op_name(ggml_get_glu_op(prof_node)));
                else snprintf(te->op, sizeof te->op, "%s", ggml_op_name(prof_node->op));
                snprintf(te->name, sizeof te->name, "%s", prof_node->name);
                te->ne[0] = prof_node->ne[0]; te->ne[1] = prof_node->ne[1]; te->ne[2] = prof_node->ne[2];
                te->comp = (double)(prof_t1 - prof_t0); te->wait = (double)(prof_t2 - prof_t1);
            }
        }
    }

#ifdef GGML_USE_OPENMP
    GGML_PRINT_DEBUG("thread #%d compute-done cplan %p\n", state->ith, (const void *)cplan);
#else
    GGML_PRINT_DEBUG("thread #%d compute-done cplan %p last-graph %d\n", state->ith, (const void *)cplan, state->last_graph);
#endif

    if (g_ru_on < 0 && state->ith == 0) { const char * e = getenv("GGML_OP_PROF_RU"); g_ru_on = e && atoi(e) > 0; }
    const int ru_graph = g_ru_on > 0 && g_prof_on > 0 && cgraph->n_nodes > 1000;
    if (ru_graph) ru_thread_sample(state->ith);

    ggml_barrier(state->threadpool);

    if (g_rg_on > 0 && state->ith == 0) g_rg_t[1] = ggml_time_us();
    if (g_prof_on > 0 && state->ith == 0) {
        // GGML_OP_PROF_SKIP=N: forget everything measured in the first N graphs (cold weights, page faults, prefill)
        static long skip = -1; if (skip < 0) { const char * e = getenv("GGML_OP_PROF_SKIP"); skip = e ? atol(e) : 0; }
        ++g_prof_graphs;
        if (skip > 0 && g_prof_graphs == skip) { g_prof_n = 0; g_gc_gap_us = g_gc_wall_us = 0; g_gc_n = 0; }
        if (ru_graph) ru_threads_collect(params.nth, g_gc_n);
        if ((g_prof_graphs % g_prof_every) == 0) {
            ggml_prof_dump();
            // GGML_OP_PROF_WINDOW=1: every table shows only the graphs since the last one
            static int win = -1; if (win < 0) { const char * e = getenv("GGML_OP_PROF_WINDOW"); win = e && atoi(e) > 0; }
            if (win) { g_prof_n = 0; g_gc_gap_us = g_gc_wall_us = 0; g_gc_n = 0; }
        }
    }
    if (state->ith == 0 && cgraph->n_nodes > g_trace_min) { if (trace_on) ggml_trace_dump(); g_trace_seen++; }
    if (state->ith == 0) {
        if (tl_on) tl_dump(cgraph, params.nth);
        if (chk_on && g_chk_f) { fflush(g_chk_f); fprintf(stderr, "GGML_CHK: graph %d written\n", g_chk_k); }
        atomic_fetch_add(&g_tl_graph, 1);
#if defined(__linux__)
        if (g_pmu_on > 0) atomic_fetch_add(&g_pmu_graphs, 1);
#endif
    }

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_clear_numa_thread_affinity_threaded(state->ith);
#endif

    return 0;
}

#ifndef GGML_USE_OPENMP

// check if thread is ready to proceed (exit from polling or sleeping)
// returns true if loops should exit, sets state->pending to indicate new work
static inline bool ggml_graph_compute_thread_ready(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    if (state->pending || threadpool->stop || threadpool->pause) { return true; }

    // check for new graph/work
    int n_graph   = atomic_load_explicit(&threadpool->n_graph, memory_order_relaxed);
    int n_threads = n_graph & GGML_THREADPOOL_N_THREADS_MASK;
    if (n_graph != state->last_graph) {
        state->pending    = (state->ith < n_threads);
        state->last_graph = n_graph;
        return true;
    }

    return false;
}

// sync thread state after polling
static inline void ggml_graph_compute_thread_sync(struct ggml_compute_state * state) {
    // TSAN doesn't support standalone fence yet, we use a dummy read-modify-write instead
    #ifdef GGML_TSAN_ENABLED
    atomic_fetch_add_explicit(&state->threadpool->n_graph, 0, memory_order_seq_cst);
    #else
    atomic_thread_fence(memory_order_seq_cst);
    #endif
    UNUSED(state);
}

static inline bool ggml_graph_compute_poll_for_work(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    // This seems to make 0 ... 100 a decent range for polling level across modern processors.
    // Perhaps, we can adjust it dynamically based on load and things.
    const uint64_t n_rounds = 1024UL * 128 * threadpool->poll;

    for (uint64_t i=0; !ggml_graph_compute_thread_ready(state) && i < n_rounds; i++) {
        // No new work. Keep polling.
        ggml_thread_cpu_relax();
    }

    return state->pending;
}

static inline bool ggml_graph_compute_check_for_work(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    if (ggml_graph_compute_poll_for_work(state)) {
        ggml_graph_compute_thread_sync(state);
        return state->pending;
    }

    ggml_mutex_lock_shared(&threadpool->mutex);
    while (!ggml_graph_compute_thread_ready(state)) {
        // No new work. Wait for the signal.
        GGML_PRINT_DEBUG("thread #%d waiting for work (sleeping)\n", state->ith);
        ggml_cond_wait(&threadpool->cond, &threadpool->mutex);
    }
    ggml_mutex_unlock_shared(&threadpool->mutex);

    return state->pending;
}

static thread_ret_t ggml_graph_compute_secondary_thread(void* data) {
    struct ggml_compute_state * state = (struct ggml_compute_state *) data;
    struct ggml_threadpool * threadpool = state->threadpool;

    ggml_thread_apply_priority(threadpool->prio);
    if (ggml_thread_cpumask_is_valid(state->cpumask)) {
        ggml_thread_apply_affinity(state->cpumask);
    }

    while (true) {
        // Check if we need to sleep
        while (threadpool->pause) {
            GGML_PRINT_DEBUG("thread #%d inside pause loop\n", state->ith);
            ggml_mutex_lock_shared(&threadpool->mutex);
            if (threadpool->pause) {
                ggml_cond_wait(&threadpool->cond, &threadpool->mutex);
            }
            GGML_PRINT_DEBUG("thread #%d resuming after wait\n", state->ith);
            ggml_mutex_unlock_shared(&threadpool->mutex);
        }

        // This needs to be checked for after the cond_wait
        if (threadpool->stop) break;

        // Check if there is new work
        // The main thread is the only one that can dispatch new work

        ggml_graph_compute_check_for_work(state);
        if (state->pending) {
            state->pending = false;
            ggml_graph_compute_thread(state);
        }
    }

    return (thread_ret_t) 0;
}

// Start processing new graph
static void ggml_graph_compute_kickoff(struct ggml_threadpool * threadpool, int n_threads)
{
    // Always take the mutex here because the worker threads are doing hybrid poll/wait

    ggml_mutex_lock(&threadpool->mutex);

    // Update the number of active threads and the graph count
    int n_graph = atomic_load_explicit(&threadpool->n_graph, memory_order_relaxed) >> GGML_THREADPOOL_N_THREADS_BITS;
    n_graph = ((n_graph + 1) << GGML_THREADPOOL_N_THREADS_BITS) | (n_threads & GGML_THREADPOOL_N_THREADS_MASK);

    GGML_PRINT_DEBUG("compute-kickoff: n_threads %d n_graph %d\n", n_threads, n_graph);

    // Indicate the graph is ready to be processed
    // We need the full seq-cst fence here because of the polling threads (used in thread_sync)
    atomic_store_explicit(&threadpool->n_graph, n_graph, memory_order_seq_cst);

    if (threadpool->pause) {
       // Update main thread prio and affinity to match the threadpool settings
       ggml_thread_apply_priority(threadpool->prio);
       if (ggml_thread_cpumask_is_valid(threadpool->workers[0].cpumask)) {
           ggml_thread_apply_affinity(threadpool->workers[0].cpumask);
       }

       // resume does cond broadcast
       ggml_threadpool_resume_locked(threadpool);
    } else {
       ggml_cond_broadcast(&threadpool->cond);
    }

    ggml_mutex_unlock(&threadpool->mutex);
}

#endif // GGML_USE_OPENMP

// pool state holds GGML_CACHE_ALIGN members: the allocation itself must start on a hardware line (256 B on A64FX); ggml_aligned_malloc only guarantees 64
static void * ggml_pool_malloc(size_t size) {
#if defined(__linux__) && defined(GGML_CPU_CACHE_LINE)
    const size_t a = GGML_CACHE_LINE;
    void * p = aligned_alloc(a, (size + a - 1) / a * a);
    GGML_ASSERT(p != NULL);
    return p;
#else
    return ggml_aligned_malloc(size);
#endif
}

static struct ggml_threadpool * ggml_threadpool_new_impl(
    struct ggml_threadpool_params * tpp,
               struct ggml_cgraph * cgraph,
                struct ggml_cplan * cplan) {

    struct ggml_threadpool * threadpool = ggml_pool_malloc(sizeof(struct ggml_threadpool));
    {
        threadpool->cgraph           = cgraph;
        threadpool->cplan            = cplan;
        threadpool->n_graph          = 0;
        threadpool->n_barrier        = 0;
        threadpool->n_barrier_passed = 0;
        threadpool->hb = (struct ggml_hbar *) aligned_alloc(256, sizeof(struct ggml_hbar));
        memset(threadpool->hb, 0, sizeof(struct ggml_hbar));
        threadpool->current_chunk    = 0;
        threadpool->stop             = false;
        threadpool->pause            = tpp->paused;
        threadpool->abort            = -1;
        threadpool->workers          = NULL;
        threadpool->n_threads        = tpp->n_threads;
        threadpool->poll             = tpp->poll;
        threadpool->prio             = tpp->prio;
        threadpool->ec               = GGML_STATUS_SUCCESS;
    }

    // Allocate and init workers state
    const size_t workers_size = sizeof(struct ggml_compute_state) * tpp->n_threads;
    struct ggml_compute_state * workers = ggml_pool_malloc(workers_size);

    memset(workers, 0, workers_size);
    for (int j = 0; j < tpp->n_threads; j++) {
        workers[j].threadpool = threadpool;
        workers[j].ith        = j;
    }

    threadpool->workers = workers;

#ifdef GGML_USE_OPENMP
    int32_t cpumask_iter = 0;

    // Compute CPU masks for each thread
    for (int j = 0; j < tpp->n_threads; j++) {
        ggml_thread_cpumask_next(tpp->cpumask, workers[j].cpumask, tpp->strict_cpu, &cpumask_iter);
    }
#else // GGML_USE_OPENMP
    ggml_mutex_init(&threadpool->mutex);
    ggml_cond_init(&threadpool->cond);

    // Spin the threads for all workers, and update CPU placements.
    // Place the main thread last (towards the higher numbered CPU cores).

    int32_t cpumask_iter = 0;

    for (int j = 1; j < tpp->n_threads; j++) {
        ggml_thread_cpumask_next(tpp->cpumask, workers[j].cpumask, tpp->strict_cpu, &cpumask_iter);

        int32_t rc = ggml_thread_create(&workers[j].thrd, NULL, ggml_graph_compute_secondary_thread, &workers[j]);
        GGML_ASSERT(rc == 0);
    }

    ggml_thread_cpumask_next(tpp->cpumask, workers[0].cpumask, tpp->strict_cpu, &cpumask_iter);

    if (!threadpool->pause) {
        // Update main thread prio and affinity at the start, otherwise we'll do it in resume
        ggml_thread_apply_priority(threadpool->prio);
        if (ggml_thread_cpumask_is_valid(threadpool->workers[0].cpumask)) {
            ggml_thread_apply_affinity(threadpool->workers[0].cpumask);
        }
    }
#endif // GGML_USE_OPENMP

    return threadpool;
}

struct ggml_threadpool * ggml_threadpool_new(struct ggml_threadpool_params * tpp) {
    return ggml_threadpool_new_impl(tpp, NULL, NULL);
}

#ifdef GGML_USE_OPENMP
// Graphs without a thread pool of the caller's (llama_decode with none attached): keep the ones made here for the next graph. s008: a new one per
// graph cost ~100 us, and everything that sdot keeps per pool (slots, shared input rows) was allocated and touched again in every step, 170 us in the
// first matrix, and never freed. GGML_POOL_KEEP=0: a new one each time
#define GGML_KEPT_POOLS 8
static struct ggml_threadpool * g_kept_pools[GGML_KEPT_POOLS];   // changed only under ggml_critical_section
static bool kept_pools_on(void) { static int v = -1; if (v < 0) { const char * e = getenv("GGML_POOL_KEEP"); v = !(e && atoi(e) == 0); } return v; }
static struct ggml_threadpool * kept_pool_take(int n_threads) {
    if (!kept_pools_on()) return NULL;
    struct ggml_threadpool * p = NULL;
    ggml_critical_section_start();
    for (int i = 0; i < GGML_KEPT_POOLS; i++) if (g_kept_pools[i] && g_kept_pools[i]->n_threads == n_threads) { p = g_kept_pools[i]; g_kept_pools[i] = NULL; break; }
    ggml_critical_section_end();
    return p;
}
static bool kept_pool_give(struct ggml_threadpool * p) {
    if (!kept_pools_on()) return false;
    bool ok = false;
    ggml_critical_section_start();
    for (int i = 0; i < GGML_KEPT_POOLS; i++) if (!g_kept_pools[i]) { g_kept_pools[i] = p; ok = true; break; }
    ggml_critical_section_end();
    return ok;
}
#endif

enum ggml_status ggml_graph_compute(struct ggml_cgraph * cgraph, struct ggml_cplan * cplan) {
    ggml_cpu_init();
    if (g_rg_on < 0) { const char * e = getenv("GGML_CPU_PLAN_PROF"); g_rg_on = e && atoi(e) > 0; if (g_rg_on) atexit(rg_dump); }
    const int64_t rg_t0 = g_rg_on > 0 ? ggml_time_us() : 0;
    const int64_t gc_t_in = (g_prof_on != 0 && cgraph->n_nodes > 1000) ? ggml_time_us() : 0;
#ifdef GGML_USE_CPU_SDOT
    g_bp_on = !cplan->use_ref && ggml_cpu_batch_plan(cgraph, cplan->n_threads);
#endif
    if (gc_t_in && g_gc_last_end) { g_gc_gap_us += (double)(gc_t_in - g_gc_last_end); }

    GGML_ASSERT(cplan);
    GGML_ASSERT(cplan->n_threads > 0);
    GGML_ASSERT(cplan->work_size == 0 || cplan->work_data != NULL);

    int n_threads                               = cplan->n_threads;
    struct ggml_threadpool * threadpool = cplan->threadpool;

    bool disposable_threadpool = false;

#ifdef GGML_USE_OPENMP
    if (threadpool == NULL && (threadpool = kept_pool_take(n_threads)) != NULL) disposable_threadpool = true;
#endif
    if (threadpool == NULL) {
        //GGML_PRINT_DEBUG("Threadpool is not specified. Will create a disposable threadpool : n_threads %d\n", n_threads);
        disposable_threadpool = true;

        struct ggml_threadpool_params ttp = ggml_threadpool_params_default(n_threads);
        threadpool = ggml_threadpool_new_impl(&ttp, cgraph, cplan);
    } else {
        // Reset some of the parameters that need resetting
        // No worker threads should be accessing the parameters below at this stage
        threadpool->cgraph           = cgraph;
        threadpool->cplan            = cplan;
        threadpool->current_chunk    = 0;
        threadpool->abort            = -1;
        threadpool->ec               = GGML_STATUS_SUCCESS;
    }

#ifdef GGML_USE_OPENMP
    if (n_threads > 1) {
        #pragma omp parallel num_threads(n_threads)
        {
            #pragma omp single
            {
                // update the number of threads from the actual number of threads that we got from OpenMP
                n_threads = omp_get_num_threads();
                atomic_store_explicit(&threadpool->n_graph, n_threads, memory_order_relaxed);
            }

            // Apply thread CPU mask and priority
            int ith = omp_get_thread_num();

            ggml_thread_apply_priority(threadpool->prio);
            if (ggml_thread_cpumask_is_valid(threadpool->workers[ith].cpumask)) {
                ggml_thread_apply_affinity(threadpool->workers[ith].cpumask);
            }
            ggml_graph_compute_thread(&threadpool->workers[ith]);
        }
    } else {
        atomic_store_explicit(&threadpool->n_graph, 1, memory_order_relaxed);
        ggml_graph_compute_thread(&threadpool->workers[0]);
    }
#else
    if (n_threads > threadpool->n_threads) {
        GGML_LOG_WARN("cplan requested more threads (%d) than available (%d)\n", n_threads, threadpool->n_threads);
        n_threads = threadpool->n_threads;
    }

    // Kick all threads to start the new graph
    ggml_graph_compute_kickoff(threadpool, n_threads);

    // This is a work thread too
    ggml_graph_compute_thread(&threadpool->workers[0]);
#endif

    // don't leave affinity set on the main thread
    clear_numa_thread_affinity();

    if (rg_t0) { const int64_t t = ggml_time_us(); g_rg[0] += (double) (g_rg_t[0] - rg_t0); if (g_rg_n < 4096) g_rg_b[g_rg_n] = (float) (g_rg_t[0] - rg_t0); g_rg[1] += (double) (g_rg_t[1] - g_rg_t[0]); g_rg[2] += (double) (t - g_rg_t[1]); g_rg_n++; }

    enum ggml_status ret = threadpool->ec;

#ifdef GGML_USE_OPENMP
    if (disposable_threadpool && kept_pool_give(threadpool)) disposable_threadpool = false;
#endif
    if (disposable_threadpool) {
        ggml_threadpool_free(threadpool);
    }

    if (gc_t_in) { g_gc_last_end = ggml_time_us(); g_gc_wall_us += (double)(g_gc_last_end - gc_t_in); if (g_gc_n < 4096) g_gc_walls[g_gc_n] = (float) (g_gc_last_end - gc_t_in);
                   if (g_ru_on > 0) ru_system_sample(g_gc_n, (float) (g_gc_last_end - gc_t_in));
                   g_gc_n++; }
    return ret;
}

enum ggml_status ggml_graph_compute_with_ctx(struct ggml_context * ctx, struct ggml_cgraph * cgraph, int n_threads) {
    struct ggml_cplan cplan = ggml_graph_plan(cgraph, n_threads, NULL);

    cplan.work_data = (uint8_t *)ggml_new_buffer(ctx, cplan.work_size);

    return ggml_graph_compute(cgraph, &cplan);
}

void ggml_cpu_fp32_to_fp32(const float * x, float * y, int64_t n) {
    memcpy(y, x, n * sizeof(float));
}

void ggml_cpu_fp32_to_fp16(const float * x, ggml_fp16_t * y, int64_t n) {
    int64_t i = 0;
#if defined(__F16C__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        __m512 x_vec = _mm512_loadu_ps(x + i);
        __m256i y_vec = _mm512_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm256_storeu_si256((__m256i *)(y + i), y_vec);
    }
#endif
    for (; i + 7 < n; i += 8) {
        __m256 x_vec = _mm256_loadu_ps(x + i);
        __m128i y_vec = _mm256_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i *)(y + i), y_vec);
    }
    for (; i + 3 < n; i += 4) {
        __m128 x_vec = _mm_loadu_ps(x + i);
        __m128i y_vec = _mm_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm_storel_epi64((__m128i *)(y + i), y_vec);
    }
#elif defined(__riscv_zvfh)
    for (int vl; i < n; i += vl) {
        vl = __riscv_vsetvl_e32m2(n - i);
        vfloat32m2_t vx = __riscv_vle32_v_f32m2(&x[i], vl);
        vfloat16m1_t vy = __riscv_vfncvt_f_f_w_f16m1(vx, vl);
        __riscv_vse16_v_f16m1((ggml_riscv_f16_t *)&y[i], vy, vl);
    }
#elif defined(__VXE__) || defined(__VXE2__)
    for (; i + 7 < n; i += 8) {
        const uint32x4_t v_yl = __lzs_f32cx4_to_f16(vec_xl(0, x + i + 0));
        const uint32x4_t v_yh = __lzs_f32cx4_to_f16(vec_xl(0, x + i + 4));
        vec_xst(vec_pack(v_yl, v_yh), 0, (uint16_t *)(y + i));
    }
#endif
    for (; i < n; ++i) {
        y[i] = GGML_CPU_FP32_TO_FP16(x[i]);
    }
}

void ggml_cpu_fp16_to_fp32(const ggml_fp16_t * x, float * y, int64_t n) {
    int64_t i = 0;
#if defined(__F16C__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        __m256i x_vec = _mm256_loadu_si256((const __m256i *)(x + i));
        __m512 y_vec = _mm512_cvtph_ps(x_vec);
        _mm512_storeu_ps(y + i, y_vec);
    }
#endif
    for (; i + 7 < n; i += 8) {
        __m128i x_vec = _mm_loadu_si128((const __m128i *)(x + i));
        __m256 y_vec = _mm256_cvtph_ps(x_vec);
        _mm256_storeu_ps(y + i, y_vec);
    }
    for (; i + 3 < n; i += 4) {
        __m128i x_vec = _mm_loadl_epi64((const __m128i *)(x + i));
        __m128 y_vec = _mm_cvtph_ps(x_vec);
        _mm_storeu_ps(y + i, y_vec);
    }

#elif defined(__riscv_v) && defined(__riscv_zvfhmin)
    // calculate step size
    const int epr = __riscv_vsetvlmax_e16m2();
    const int step = epr * 2;
    const int np = (n & ~(step - 1));

    // unroll by 2
    for (; i < np; i += step) {
        vfloat16m2_t ax0 = __riscv_vle16_v_f16m2((const ggml_riscv_f16_t*)x + i, epr);
        vfloat32m4_t ay0 = __riscv_vfwcvt_f_f_v_f32m4(ax0, epr);
        __riscv_vse32_v_f32m4(y + i, ay0, epr);

        vfloat16m2_t ax1 = __riscv_vle16_v_f16m2((const ggml_riscv_f16_t*)x + i + epr, epr);
        vfloat32m4_t ay1 = __riscv_vfwcvt_f_f_v_f32m4(ax1, epr);
        __riscv_vse32_v_f32m4(y + i + epr, ay1, epr);
    }

    // leftovers
    int vl;
    for (i = np; i < n; i += vl) {
        vl = __riscv_vsetvl_e16m2(n - i);
        vfloat16m2_t ax0 = __riscv_vle16_v_f16m2((const ggml_riscv_f16_t*)x + i, vl);
        vfloat32m4_t ay0 = __riscv_vfwcvt_f_f_v_f32m4(ax0, vl);
        __riscv_vse32_v_f32m4(y + i, ay0, vl);
    }

#endif

    for (; i < n; ++i) {
        y[i] = GGML_CPU_FP16_TO_FP32(x[i]);
    }
}

void ggml_cpu_fp32_to_bf16(const float * x, ggml_bf16_t * y, int64_t n) {
    int64_t i = 0;
    for (; i < n; ++i) {
        y[i] = GGML_FP32_TO_BF16(x[i]);
    }
}

void ggml_cpu_fp32_to_i32(const float * x, int32_t * y, int64_t n) {
    int64_t i = 0;
    for (; i < n; ++i) {
        y[i] = x[i];
    }
}

void ggml_cpu_bf16_to_fp32(const ggml_bf16_t * x, float * y, int64_t n) {
    int64_t i = 0;
#if defined(__AVX2__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        _mm512_storeu_ps(y + i,
                        _mm512_castsi512_ps(
                            _mm512_slli_epi32(
                                _mm512_cvtepu16_epi32(
                                    _mm256_loadu_si256(
                                        (const __m256i *)(x + i))),
                                16)));
    }
#endif
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(y + i,
                        _mm256_castsi256_ps(
                            _mm256_slli_epi32(
                                _mm256_cvtepu16_epi32(
                                    _mm_loadu_si128(
                                        (const __m128i *)(x + i))),
                                16)));
    }
#elif defined(__riscv_v) && defined(__riscv_zvfbfmin)
    // calculate step size
    const int epr = __riscv_vsetvlmax_e16m2();
    const int step = epr * 2;
    const int np = (n & ~(step - 1));

    // unroll by 2
    for (; i < np; i += step) {
        vbfloat16m2_t ax0 = __riscv_vle16_v_bf16m2((const __bf16*)x + i, epr);
        vfloat32m4_t ay0 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax0, epr);
        __riscv_vse32_v_f32m4(y + i, ay0, epr);

        vbfloat16m2_t ax1 = __riscv_vle16_v_bf16m2((const __bf16*)x + i + epr, epr);
        vfloat32m4_t ay1 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax1, epr);
        __riscv_vse32_v_f32m4(y + i + epr, ay1, epr);
    }

    // leftovers
    int vl;
    for (i = np; i < n; i += vl) {
        vl = __riscv_vsetvl_e16m2(n - i);
        vbfloat16m2_t ax0 = __riscv_vle16_v_bf16m2((const __bf16*)x + i, vl);
        vfloat32m4_t ay0 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax0, vl);
        __riscv_vse32_v_f32m4(y + i, ay0, vl);
    }
#endif
    for (; i < n; i++) {
        y[i] = GGML_BF16_TO_FP32(x[i]);
    }
}

int ggml_cpu_has_avx(void) {
#if defined(__AVX__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx_vnni(void) {
#if defined(__AVXVNNI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx2(void) {
#if defined(__AVX2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512(void) {
#if defined(__AVX512F__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_vbmi(void) {
#if defined(__AVX512VBMI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_vnni(void) {
#if defined(__AVX512VNNI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_bf16(void) {
#if defined(__AVX512BF16__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_amx_int8(void) {
#if defined(__AMX_INT8__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_bmi2(void) {
#if defined(__BMI2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_fma(void) {
#if defined(__FMA__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_arm_fma(void) {
#if defined(__ARM_FEATURE_FMA)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_riscv_v(void) {
#if defined(__riscv_v)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_get_rvv_vlen(void) {
#if defined(__riscv) && defined(__riscv_v)
    return ggml_riscv_arch_features.rvv_vlen;
#else
    return 0;
#endif
}

int ggml_cpu_has_f16c(void) {
#if defined(__F16C__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_fp16_va(void) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_wasm_simd(void) {
#if defined(__wasm_simd128__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_llamafile(void) {
#if defined(GGML_USE_LLAMAFILE)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sse3(void) {
#if defined(__SSE3__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_ssse3(void) {
#if defined(__SSSE3__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_vsx(void) {
#if defined(__POWER9_VECTOR__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_vxe(void) {
#if defined(__VXE__) || defined(__VXE2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_neon(void) {
#if defined(__ARM_ARCH) && defined(__ARM_NEON)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_dotprod(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_DOTPROD)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sve(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SVE)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_matmul_int8(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_MATMUL_INT8)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_get_sve_cnt(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SVE)
    return ggml_arm_arch_features.sve_cnt;
#else
    return 0;
#endif
}

int ggml_cpu_has_sme(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SME)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sme2(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SME2)
    return 1;
#else
    return 0;
#endif
}

void ggml_cpu_init(void) {
    // needed to initialize ggml_time
    {
        struct ggml_init_params params = { 0, NULL, false };
        struct ggml_context * ctx = ggml_init(params);
        ggml_free(ctx);
    }

    ggml_critical_section_start();

    static bool is_first_call = true;

    if (is_first_call) {
        // initialize GELU, Quick GELU, SILU and EXP F32 tables
        {
            const uint64_t t_start = ggml_time_us(); UNUSED(t_start);

            for (int i = 0; i < (1 << 16); ++i) {
                union {
                    uint16_t u16;
                    ggml_fp16_t fp16;
                } u = {i};
                float f = GGML_COMPUTE_FP16_TO_FP32(u.fp16);
                ggml_table_f32_f16[i] = f;
                ggml_table_gelu_f16[i] = GGML_CPU_FP32_TO_FP16(ggml_gelu_f32(f));
                ggml_table_gelu_quick_f16[i] = GGML_CPU_FP32_TO_FP16(ggml_gelu_quick_f32(f));
            }

            // initialize E8M0 half table (256 entries)
            for (int i = 0; i < (1 << 8); ++i) {
                ggml_table_f32_e8m0_half[i] = GGML_E8M0_TO_FP32_HALF(i);
            }

            // initialize UE4M3 table (256 entries)
            for (int i = 0; i < (1 << 8); ++i) {
                ggml_table_f32_ue4m3[i] = ggml_ue4m3_to_fp32(i);
                ggml_table_f32_f8_e4m3[i] = ggml_f8_e4m3_to_fp32(i);
            }

            const uint64_t t_end = ggml_time_us(); UNUSED(t_end);

            GGML_PRINT_DEBUG("%s: GELU, Quick GELU, SILU and EXP tables initialized in %f ms\n", __func__, (t_end - t_start)/1000.0);

#ifdef GGML_USE_OPENMP
            //if (!getenv("OMP_WAIT_POLICY")) {
            //    // set the wait policy to active, so that OpenMP threads don't sleep
            //    setenv("OMP_WAIT_POLICY", "active", 0)
            //}

            if (!getenv("KMP_BLOCKTIME")) {
                // set the time to wait before sleeping a thread
                // this is less aggressive than setting the wait policy to active, but should achieve similar results in most cases
#ifdef _WIN32
                _putenv_s("KMP_BLOCKTIME", "200"); // 200ms
#else
                setenv("KMP_BLOCKTIME", "200", 0); // 200ms
#endif
            }
#endif
        }

#if defined(__ARM_ARCH)
        ggml_init_arm_arch_features();
#endif

#if defined(__riscv)
        ggml_init_riscv_arch_features();
#endif

        {
            const char * env = getenv("GGML_CPU_DISABLE_FUSION");
            ggml_cpu_disable_fusion = (env != NULL && atoi(env) == 1);
        }

        is_first_call = false;
    }

    ggml_critical_section_end();
}
