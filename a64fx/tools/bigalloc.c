// LD_PRELOAD: who asks for large blocks? Every malloc / calloc / realloc / posix_memalign / aligned_alloc / free of BIGALLOC_MB (32) and more with its call chain, to the file BIGALLOC_LOG:
// "+ address bytes  frames.."  "- address bytes". Frames as file offsets of the program, for addr2line. clang -shared -fPIC -O1 bigalloc.c -o bigalloc.so -ldl
#define _GNU_SOURCE
#include <dlfcn.h>
#include <execinfo.h>
#include <fcntl.h>
#include <malloc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
static void * (*r_malloc)(size_t), * (*r_realloc)(void *, size_t), * (*r_calloc)(size_t, size_t), * (*r_aligned)(size_t, size_t); static int (*r_memalign)(void **, size_t, size_t); static void (*r_free)(void *);
static size_t lim = (size_t) 32 << 20; static int fd = -1; static __thread int in; static char boot[65536]; static size_t nboot;
__attribute__((constructor)) static void init(void) {
    if (r_free) return; in = 1;
    r_malloc = dlsym(RTLD_NEXT, "malloc"); r_realloc = dlsym(RTLD_NEXT, "realloc"); r_calloc = dlsym(RTLD_NEXT, "calloc"); r_aligned = dlsym(RTLD_NEXT, "aligned_alloc"); r_memalign = dlsym(RTLD_NEXT, "posix_memalign"); r_free = dlsym(RTLD_NEXT, "free");
    if (getenv("BIGALLOC_MB")) lim = (size_t) atol(getenv("BIGALLOC_MB")) << 20;
    if (getenv("BIGALLOC_LOG")) fd = open(getenv("BIGALLOC_LOG"), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    void * f[2]; backtrace(f, 2);   // loads libgcc now
    in = 0;
}
static void say(char c, void * p, size_t n) {
    if (fd < 0 || in) return; in = 1; char s[1200]; time_t t = time(0); struct tm m; localtime_r(&t, &m);
    int k = snprintf(s, sizeof s, "%c %02d:%02d:%02d %p %zu", c, m.tm_hour, m.tm_min, m.tm_sec, p, n);
    if (c == '+') { void * f[24]; int q = backtrace(f, 24); for (int i = 2; i < q && k < 1100; i++) { Dl_info d; if (dladdr(f[i], &d) && d.dli_fbase) k += snprintf(s + k, sizeof s - k, " %s+0x%lx", strrchr(d.dli_fname, '/') ? strrchr(d.dli_fname, '/') + 1 : d.dli_fname, (unsigned long) ((char *) f[i] - (char *) d.dli_fbase)); } }
    s[k++] = '\n'; if (write(fd, s, k) < 0) {} in = 0;
}
void * malloc(size_t n) { if (!r_free) init(); void * p = r_malloc(n); if (n >= lim) say('+', p, n); return p; }
void * calloc(size_t a, size_t b) { if (!r_calloc) { void * p = boot + nboot; nboot += (a * b + 63) & ~(size_t) 63; return nboot <= sizeof boot ? p : 0; } void * p = r_calloc(a, b); if (a * b >= lim) say('+', p, a * b); return p; }
void * realloc(void * o, size_t n) { if (!r_free) init(); const size_t b = o ? malloc_usable_size(o) : 0; if (b >= lim) say('-', o, b); void * p = r_realloc(o, n); if (n >= lim) say('+', p, n); return p; }
void * aligned_alloc(size_t a, size_t n) { if (!r_free) init(); void * p = r_aligned(a, n); if (n >= lim) say('+', p, n); return p; }
int posix_memalign(void ** o, size_t a, size_t n) { if (!r_free) init(); int e = r_memalign(o, a, n); if (n >= lim) say('+', *o, n); return e; }
void free(void * p) { if ((char *) p >= boot && (char *) p < boot + sizeof boot) return; if (!r_free) init(); if (p && fd >= 0 && !in) { const size_t b = malloc_usable_size(p); if (b >= lim) say('-', p, b); } r_free(p); }
