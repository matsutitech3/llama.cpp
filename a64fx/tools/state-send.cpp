// A slot's saved state from the node that reads prompts to the one that answers: a file over InfiniBand verbs (the link of pipe-ring.h; the nodes accept no TCP on
// their IPoIB addresses and their Ethernet carries 0.1 GB/s). PIPE_LINK=tcp: over the TCP connection itself, for tests.
//   receiver:  state-send recv PORT DIR HOST[,HOST]     files from these hosts only, into DIR
//   sender:    state-send send HOST PORT FILE           returns once the file is there
#include "pipe-ring.h"
#include <arpa/inet.h>
#include <fcntl.h>
#include <set>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
struct req { uint64_t size; char name[120]; };
static const size_t PART = 16u << 20;
static bool tcp() { const char * l = getenv("PIPE_LINK"); return l && !strcmp(l, "tcp"); }
static void serve(int fd, const std::string & dir) {
    tune(fd); req r; recv_all(fd, &r, sizeof r); r.name[sizeof r.name - 1] = 0;
    const char * b = strrchr(r.name, '/'); const std::string name = b ? b + 1 : r.name; if (name.empty() || name[0] == '.') return;
    const int f = open((dir + "/" + name).c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600); if (f < 0) die("open");
    std::vector<char> m; uint64_t left = r.size;
#ifdef PIPE_RDMA
    static vlink v; if (!tcp() && !v.init(fd, true, PART, 4)) { fprintf(stderr, "verbs setup failed\n"); return; }
#endif
    while (left) {
#ifdef PIPE_RDMA
        if (!tcp()) v.recv(m); else
#endif
        { m.resize(std::min<uint64_t>(left, PART)); recv_all(fd, m.data(), m.size()); }
        for (size_t o = 0; o < m.size(); ) { const ssize_t k = write(f, m.data() + o, m.size() - o); if (k <= 0) die("write"); o += (size_t) k; }
        left -= m.size();
    }
    close(f); char ok = 1; send_all(fd, &ok, 1);
}
int main(int argc, char ** argv) {
    if (argc >= 5 && !strcmp(argv[1], "recv")) {
        signal(SIGCHLD, SIG_IGN); std::set<uint32_t> from; std::string l = std::string(argv[4]) + ",";
        for (size_t a = 0, e; (e = l.find(',', a)) != std::string::npos; a = e + 1) {
            addrinfo h{}, * res = nullptr; h.ai_family = AF_INET; if (e == a || getaddrinfo(l.substr(a, e - a).c_str(), nullptr, &h, &res)) continue;
            for (addrinfo * i = res; i; i = i->ai_next) from.insert(((sockaddr_in *) i->ai_addr)->sin_addr.s_addr);
            freeaddrinfo(res);
        }
        const int lfd = listen_on(atoi(argv[2]));
        for (;;) {
            sockaddr_in a{}; socklen_t n = sizeof a; const int fd = accept(lfd, (sockaddr *) &a, &n); if (fd < 0) continue;
            if (!from.count(a.sin_addr.s_addr)) { fprintf(stderr, "refused %s\n", inet_ntoa(a.sin_addr)); close(fd); continue; }
            if (fork() == 0) { close(lfd); serve(fd, argv[3]); _exit(0); }   // the queue pair goes with the process
            close(fd);
        }
    }
    if (argc < 5 || strcmp(argv[1], "send")) { fprintf(stderr, "state-send recv PORT DIR HOSTS | send HOST PORT FILE\n"); return 2; }
    const int f = open(argv[4], O_RDONLY); struct stat st; if (f < 0 || fstat(f, &st)) die(argv[4]);
    const int fd = connect_to(argv[2], atoi(argv[3])); req r{}; r.size = (uint64_t) st.st_size; const char * b = strrchr(argv[4], '/'); snprintf(r.name, sizeof r.name, "%s", b ? b + 1 : argv[4]);
    send_all(fd, &r, sizeof r); std::vector<char> m(PART);
#ifdef PIPE_RDMA
    static vlink v; if (!tcp() && !v.init(fd, false, PART)) { fprintf(stderr, "verbs setup failed\n"); return 1; }
#endif
    for (uint64_t left = r.size; left; left -= m.size()) {
        m.resize(std::min<uint64_t>(left, PART));
        for (size_t o = 0; o < m.size(); ) { const ssize_t k = read(f, m.data() + o, m.size() - o); if (k <= 0) die("read"); o += (size_t) k; }
#ifdef PIPE_RDMA
        if (!tcp()) v.send(m); else
#endif
        send_all(fd, m.data(), m.size());
    }
    char ok = 0; recv_all(fd, &ok, 1); return ok == 1 ? 0 : 1;
}
