/*
 * Pin only WORLD Gloo listeners into a configured port range.
 *
 * This shim intercepts bind(0) through LD_PRELOAD. vLLM exports the port range
 * after resolving the LWD topology and tags WORLD group creation with
 * GLOO_FIXPORT_TAG. Other groups and non-matching sockets use native bind.
 *
 * BASE/SPAN are read at bind time because the shim loads before Python parses
 * the topology. A WORLD-tagged bind that fails a filter is logged as
 * WORLD NOT PINNED and passed through to aid deployment debugging.
 *
 * Gloo enables SO_REUSEADDR before bind. Disable it while scanning so address
 * conflicts fail at bind rather than listen, then restore it. Start scanning at
 * a PID-derived offset to reduce contention between workers.
 *
 * Each worker has one WORLD listener. The default span is the DP rank count;
 * an explicit span can reserve restart/TIME_WAIT headroom. Open
 * [BASE, BASE+SPAN) in both directions on the edge-cloud firewall.
 *
 * Build: gcc -O2 -Wall -Wextra -shared -fPIC
 *        -o libgloofixport.so gloo_fixport.c -ldl
 * Deploy with the matching vllm and vllm-ascend changes. Check that each worker
 * logs exactly one "tag=world ... bind OK" line.
 */
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

static int (*real_bind)(int, const struct sockaddr*, socklen_t);

static int g_base = -1;   /* Range base; non-positive bypasses the shim. */
static int g_span = 8;    /* Fallback span; Python normally exports it. */
static int g_verbose = 1; /* Diagnostic logging switch. */
static int g_seq = 0;     /* Rewritten bind count in this process. */
static char g_comm[17];   /* /proc/self/comm for diagnostics. */
static char g_ifip[INET6_ADDRSTRLEN]; /* Optional local-IP filter. */

__attribute__((format(printf, 1, 2))) static void logf_(const char* fmt, ...) {
  if (!g_verbose) {
    return;
  }
  char buf[288];
  va_list ap;
  va_start(ap, fmt);
  int n = vsnprintf(buf, sizeof(buf), fmt, ap);
  va_end(ap);
  if (n <= 0) {
    return;
  }
  if (n >= (int)sizeof(buf)) {
    n = (int)sizeof(buf) - 1;
  }
  ssize_t r =
      write(STDERR_FILENO, buf, (size_t)n); /* Unbuffered worker diagnostics. */
  (void)r;
}

__attribute__((constructor)) static void gloofix_init(void) {
  real_bind =
      (int (*)(int, const struct sockaddr*, socklen_t))dlsym(RTLD_NEXT, "bind");
  if (real_bind == NULL) {
    const char* err = dlerror();
    logf_("[gloofix][FATAL] dlsym(RTLD_NEXT,\"bind\") failed: %s\n",
          err ? err : "unknown");
    return;
  }

  g_comm[0] = '\0';
  int fd = open("/proc/self/comm", O_RDONLY);
  if (fd >= 0) {
    ssize_t n = read(fd, g_comm, sizeof(g_comm) - 1);
    close(fd);
    if (n > 0) {
      g_comm[n] = '\0';
      g_comm[strcspn(g_comm, "\n")] = '\0';
    }
  }

  /* Defer port-range configuration until bind time; see refresh_env. */
  logf_("[gloofix] loaded pid=%d comm=%s mode=world-only env=lazy\n",
        (int)getpid(), g_comm);
}

static void refresh_env(void) {
  /* Python exports BASE/SPAN after preload. Bind calls are rare, so refresh
   * the process environment for each call. */
  const char* s;
  g_base = ((s = getenv("GLOO_FIXPORT_BASE")) != NULL) ? atoi(s) : -1;
  g_span = (((s = getenv("GLOO_FIXPORT_SPAN")) != NULL) && atoi(s) > 0)
               ? atoi(s)
               : 8;
  if ((s = getenv("GLOO_FIXPORT_VERBOSE")) != NULL) {
    g_verbose = atoi(s);
  }
  if (((s = getenv("GLOO_FIXPORT_IF_IP")) != NULL) && s[0] != '\0') {
    snprintf(g_ifip, sizeof(g_ifip), "%s", s);
  }
  if (g_base > 65535) {
    g_base = -1;
  }
  if (g_base > 0 && g_base + g_span - 1 > 65535) {
    g_span = 65536 - g_base;
  }
}

static int is_stream_socket(int fd) {
  int type;
  socklen_t l = sizeof(type);
  if (getsockopt(fd, SOL_SOCKET, SO_TYPE, &type, &l) != 0) {
    return 0;
  }
  return type == SOCK_STREAM;
}

int bind(int fd, const struct sockaddr* addr, socklen_t len) {
  if (real_bind == NULL) {
    errno = ENOSYS;
    return -1;
  }

  refresh_env();
  if (g_base <= 0) {
    goto pass;
  }

  /* Pin WORLD binds only. Python's os.environ updates the process
   * environment seen by getenv(), and new_group creates the listener inline. */
  const char* tag = getenv("GLOO_FIXPORT_TAG");
  if (tag == NULL || strncmp(tag, "world:", 6) != 0) {
    goto pass; /* Keep native ephemeral allocation for other groups. */
  }

  /* Log tagged binds that fail the filters, then use native bind. */
  if (addr == NULL ||
      (addr->sa_family != AF_INET && addr->sa_family != AF_INET6)) {
    logf_(
        "[gloofix][WORLD NOT PINNED] pid=%d unexpected family=%d, "
        "native bind\n",
        (int)getpid(), addr ? (int)addr->sa_family : -1);
    goto pass;
  }

  struct sockaddr_storage ss;
  size_t need = (addr->sa_family == AF_INET) ? sizeof(struct sockaddr_in)
                                             : sizeof(struct sockaddr_in6);
  if ((size_t)len < need) {
    logf_(
        "[gloofix][WORLD NOT PINNED] pid=%d short sockaddr len=%u, "
        "native bind\n",
        (int)getpid(), (unsigned)len);
    goto pass;
  }
  /* Never copy beyond sockaddr_storage. This shim intercepts process-wide
   * bind calls and cannot assume conventional lengths from every caller. */
  if ((size_t)len > sizeof(ss)) {
    logf_(
        "[gloofix][WORLD NOT PINNED] pid=%d oversized sockaddr len=%u "
        "(max %u), native bind\n",
        (int)getpid(), (unsigned)len, (unsigned)sizeof(ss));
    goto pass;
  }
  memcpy(&ss, addr, len);

  char ip[INET6_ADDRSTRLEN] = {0};
  in_port_t* pp = NULL;
  int skip = 0;

  if (ss.ss_family == AF_INET) {
    struct sockaddr_in* a = (struct sockaddr_in*)&ss;
    uint32_t h = ntohl(a->sin_addr.s_addr);
    if ((h >> 24) == 127 || a->sin_addr.s_addr == INADDR_ANY) {
      skip = 1; /* Leave loopback/wildcard listeners native. */
    }
    inet_ntop(AF_INET, &a->sin_addr, ip, sizeof(ip));
    pp = &a->sin_port;
  } else {
    struct sockaddr_in6* a = (struct sockaddr_in6*)&ss;
    if (IN6_IS_ADDR_LOOPBACK(&a->sin6_addr) ||
        IN6_IS_ADDR_UNSPECIFIED(&a->sin6_addr)) {
      skip = 1;
    }
    inet_ntop(AF_INET6, &a->sin6_addr, ip, sizeof(ip));
    pp = &a->sin6_port;
  }

  if (skip) {
    logf_(
        "[gloofix][WORLD NOT PINNED] pid=%d %s binds loopback/wildcard "
        "addr, native bind\n",
        (int)getpid(), tag);
    goto pass;
  }
  if (ntohs(*pp) != 0) {
    /* Respect an explicitly requested port. */
    goto pass;
  }
  if (!is_stream_socket(fd)) {
    logf_(
        "[gloofix][WORLD NOT PINNED] pid=%d non-TCP socket, native "
        "bind\n",
        (int)getpid());
    goto pass;
  }
  if (g_ifip[0] != '\0' && strcmp(ip, g_ifip) != 0) {
    logf_(
        "[gloofix][WORLD NOT PINNED] pid=%d %s not on ifip %s, "
        "native bind\n",
        (int)getpid(), ip, g_ifip);
    goto pass;
  }

  /* Pin the WORLD listener into the configured range. */

  /* Surface conflicts at bind rather than listen; see the file header. */
  int had_reuse = 0;
  socklen_t rl = sizeof(had_reuse);
  (void)getsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &had_reuse, &rl);
  if (had_reuse) {
    int zero = 0;
    (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &zero, sizeof(zero));
  }

  /* Spread workers across the range and scan cyclically. */
  int start = (int)(getpid() % (unsigned int)g_span);
  int rc = -1;
  int used_port = -1;
  int last_errno = 0;

  for (int i = 0; i < g_span; i++) {
    int off = (start + i) % g_span;
    in_port_t cand = (in_port_t)(g_base + off);
    *pp = htons(cand);
    errno = 0;
    rc = real_bind(fd, (struct sockaddr*)&ss, len);
    if (rc == 0) {
      used_port = g_base + off;
      break;
    }
    last_errno = errno;
    if (errno != EADDRINUSE) {
      logf_(
          "[gloofix] pid=%d comm=%s bind %s:%u errno=%d(%s), "
          "fallback to native\n",
          (int)getpid(), g_comm, ip, cand, errno, strerror(errno));
      break;
    }
    /* Occupied port, including TIME_WAIT: try the next candidate. */
  }

  if (had_reuse) {
    int one = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  }

  if (rc == 0) {
    logf_("[gloofix] pid=%d comm=%s seq=%d tag=%s bind OK fd=%d %s:%u\n",
          (int)getpid(), g_comm, ++g_seq, tag, fd, ip, (unsigned)used_port);
    return 0;
  }
  if (last_errno == EADDRINUSE) {
    logf_(
        "[gloofix] pid=%d comm=%s band [%d,%d) exhausted for %s "
        "(tag=%s)\n",
        (int)getpid(), g_comm, g_base, g_base + g_span, ip, tag);
    errno = EADDRINUSE;
    return -1;
  }
  /* For other errors, restore native behavior after restoring REUSEADDR. */
  goto pass;

pass:
  return real_bind(fd, addr, len);
}
