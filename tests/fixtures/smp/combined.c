/* SPDX-License-Identifier: BSD-3-Clause */
/*
 * Litmus 4 guest (host half: tests/smp_combined.rs). An ordinary driver on the
 * BSP serves one named call, "combined", whose argument is the host peer's
 * UDP port on 127.0.0.1. While serving it, the BSP makes one host call,
 * "combined.hold" (an async host function: the BSP thread parks, the host's
 * future stays pending outside VM entry), and three worker threads run an
 * AP filesystem transfer, a loopback datagram echo and a timed wait.
 *
 * The workers start only on the peer's "G", which the host sends after its
 * async function was actually invoked, so nothing the host witnesses
 * can precede it. Placement is not assumed: the workers meet at a spin barrier
 * (no yielding), so all three are running at once, and each CPU is read before
 * and after. They must be three distinct APs. The timed wait is timer progress
 * on an AP, not evidence of a parked vCPU.
 *
 * Build per README.md with the driver headers (the repository's drivers directory) on the include path.
 */
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#include <uk/plat/smp.h>
#include <uk/thread.h>

#include "hl_fc.h"
#include "hl_env.h"
#include "hl_driver.h"

#define XFER 196731
#define ROUNDS 64

static struct sockaddr_in peer;
static unsigned arrived;

static long long now_ms(void)
{
	struct timespec t;

	clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec * 1000LL + t.tv_nsec / 1000000;
}

/* Wait for the peer's go-ahead on `s`, which has already said hello. */
static int go(int s)
{
	struct pollfd p = { .fd = s, .events = POLLIN };
	char g = 0;

	if (sendto(s, "R", 1, 0, (struct sockaddr *)&peer, sizeof(peer)) != 1)
		return -1;
	if (poll(&p, 1, 5000) != 1 || recv(s, &g, 1, 0) != 1 || g != 'G')
		return -1;
	return 0;
}

/* All three workers running at once, on the same CPU before and after. */
static int meet(unsigned *cpu)
{
	unsigned c = ukplat_smp_idx();
	long long t0 = now_ms();

	__atomic_add_fetch(&arrived, 1, __ATOMIC_SEQ_CST);
	while (__atomic_load_n(&arrived, __ATOMIC_SEQ_CST) < 3)
		if (now_ms() - t0 > 2000) {
			printf("combined meet: timeout cpu=%u arrived=%u\n", c,
			       __atomic_load_n(&arrived, __ATOMIC_SEQ_CST));
			return -1;
		}
	if (ukplat_smp_idx() != c) {
		printf("combined meet: moved cpu %u -> %u\n", c,
		       (unsigned)ukplat_smp_idx());
		return -1;
	}
	*cpu = c;
	return 0;
}

static int sock(void)
{
	struct sockaddr_in any = { .sin_family = AF_INET };
	int s = socket(AF_INET, SOCK_DGRAM, 0);

	any.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	if (s >= 0 && bind(s, (struct sockaddr *)&any, sizeof(any))) {
		close(s);
		return -1;
	}
	return s;
}

static void *fs_worker(void *unused)
{
	static unsigned char buf[4096];
	unsigned cpu;
	int fd, n;
	size_t done = 0;

	(void)unused;
	{
		int s = sock();

		if (s < 0 || go(s)) {
			puts("combined fs: no go-ahead");
			return (void *)1;
		}
		close(s);
	}
	if (meet(&cpu)) {
		puts("combined fs: workers did not run at once");
		return (void *)1;
	}
	fd = open("/mnt/ap/gate.bin", O_RDONLY);
	if (fd < 0)
		return (void *)1;
	if (read(fd, buf, 4) != 4 || memcmp(buf, "GATE", 4)) {
		puts("combined fs: gate.bin");
		return (void *)1;
	}
	close(fd);
	fd = open("/mnt/ap/xfer.bin", O_RDWR | O_CREAT | O_TRUNC, 0644);
	if (fd < 0)
		return (void *)1;
	while (done < XFER) {
		size_t k = XFER - done < sizeof(buf) ? XFER - done : sizeof(buf);

		for (size_t i = 0; i < k; i++)
			buf[i] = (unsigned char)((done + i) * 31 + 7);
		if (write(fd, buf, k) != (ssize_t)k) {
			puts("combined fs: write");
			return (void *)1;
		}
		done += k;
	}
	if (lseek(fd, 0, SEEK_SET) != 0)
		return (void *)1;
	for (done = 0; done < XFER; done += (size_t)n) {
		n = (int)read(fd, buf, sizeof(buf));
		if (n <= 0)
			return (void *)1;
		for (int i = 0; i < n; i++)
			if (buf[i] != (unsigned char)((done + i) * 31 + 7)) {
				puts("combined fs: read back");
				return (void *)1;
			}
	}
	close(fd);
	if (ukplat_smp_idx() != cpu)
		return (void *)1;
	printf("combined fs cpu=%u ok\n", cpu);
	printf("combined xfer fs bytes=%d ok\n", XFER);
	return NULL;
}

static void *net_worker(void *unused)
{
	unsigned char out[1024], in[2048];
	unsigned cpu;
	int s = sock();

	(void)unused;
	if (s < 0 || go(s)) {
		puts("combined net: no go-ahead");
		return (void *)1;
	}
	if (meet(&cpu)) {
		puts("combined net: workers did not run at once");
		return (void *)1;
	}
	for (int seq = 0; seq < ROUNDS; seq++) {
		struct pollfd p = { .fd = s, .events = POLLIN };

		out[0] = 'E';
		out[1] = (unsigned char)seq;
		for (int i = 0; i < 1022; i++)
			out[2 + i] = (unsigned char)(seq * 13 + i * 31 + 7);
		if (sendto(s, out, sizeof(out), 0, (struct sockaddr *)&peer,
			   sizeof(peer)) != (ssize_t)sizeof(out) ||
		    poll(&p, 1, 2000) != 1 ||
		    recv(s, in, sizeof(in), 0) != (ssize_t)sizeof(out) ||
		    memcmp(in, out, sizeof(out))) {
			printf("combined net: echo %d\n", seq);
			return (void *)1;
		}
	}
	if (ukplat_smp_idx() != cpu)
		return (void *)1;
	close(s);
	printf("combined net cpu=%u ok\n", cpu);
	printf("combined xfer udp bytes=%d ok\n", ROUNDS * 1024);
	return NULL;
}

/* 0 if `s` reports exactly POLLOUT at once (nothing queued, never read). */
static int writable_ready(int s)
{
	struct pollfd p = { .fd = s, .events = POLLOUT };

	return poll(&p, 1, 0) != 1 || p.revents != POLLOUT;
}

static void *deadline_worker(void *unused)
{
	struct pollfd idle_in;
	unsigned cpu;
	long long t0;
	int s = sock(), idle = sock(), writable = sock();

	(void)unused;
	/* `writable` stays open and unread: always ready for POLLOUT. */
	if (s < 0 || idle < 0 || writable < 0 || go(s)) {
		puts("combined deadline: no go-ahead");
		return (void *)1;
	}
	if (meet(&cpu)) {
		puts("combined deadline: workers did not run at once");
		return (void *)1;
	}
	/* The companion must be POLLOUT-ready now and after the wait. */
	if (writable_ready(writable)) {
		puts("combined deadline: companion not writable");
		return (void *)1;
	}
	idle_in.fd = idle;
	idle_in.events = POLLIN;
	idle_in.revents = 0;
	if (sendto(s, "S", 1, 0, (struct sockaddr *)&peer, sizeof(peer)) != 1)
		return (void *)1;
	t0 = now_ms();
	if (poll(&idle_in, 1, 300) != 0 || now_ms() - t0 < 250) {
		puts("combined deadline: poll did not time out");
		return (void *)1;
	}
	if (writable_ready(writable)) {
		puts("combined deadline: companion not writable after the wait");
		return (void *)1;
	}
	if (sendto(s, "D", 1, 0, (struct sockaddr *)&peer, sizeof(peer)) != 1 ||
	    ukplat_smp_idx() != cpu)
		return (void *)1;
	printf("combined deadline cpu=%u ok\n", cpu);
	close(writable);
	close(idle);
	close(s);
	return NULL;
}

#define NCAND 12
#define SELECT_MS 3000

static unsigned roles_taken;
static unsigned role_cpu_mask;
static unsigned role_cpu[3];
static unsigned cand_cpu[NCAND];

/*
 * A candidate reports its CPU, then atomically takes one role on a CPU that is
 * nonzero and not already holding a role. Duplicates and BSP candidates retire
 * without touching the workload. Selected candidates wait (sleeping, not
 * spinning) until all three roles exist, then run their role.
 */
static void *candidate(void *arg)
{
	static void *(*const body[3])(void *) = { fs_worker, net_worker,
						   deadline_worker };
	unsigned idx = (unsigned)(uintptr_t)arg;
	unsigned c, r;
	long long t0 = now_ms();

#ifdef UK_THREADF_PINNED
	uk_thread_pin(uk_thread_current());
#endif
	c = ukplat_smp_idx();
	cand_cpu[idx] = c;
	if (c == 0 || c >= 32)
		return NULL;
	if (__atomic_fetch_or(&role_cpu_mask, 1u << c, __ATOMIC_SEQ_CST) &
	    (1u << c))
		return NULL;
	for (;;) {
		r = __atomic_load_n(&roles_taken, __ATOMIC_SEQ_CST);
		if (r >= 3)
			return NULL;
		if (__atomic_compare_exchange_n(&roles_taken, &r, r + 1, 0,
						__ATOMIC_SEQ_CST,
						__ATOMIC_SEQ_CST))
			break;
	}
	role_cpu[r] = c;
	while (__atomic_load_n(&roles_taken, __ATOMIC_SEQ_CST) < 3)
		if (now_ms() - t0 > SELECT_MS || (usleep(1000), 0)) {
			printf("combined role %u on cpu %u: no three APs\n", r, c);
			return (void *)1;
		}
	if (ukplat_smp_idx() != c) {
		puts("combined role: moved before start");
		return (void *)1;
	}
	printf("combined role %u cpu=%u\n", r, c);
	return body[r](NULL);
}

static int dispatch(const uint8_t *fc, size_t fc_len)
{
	pthread_t t[NCAND];
	int made = 0;
	char port[8];
	size_t n, got;
	const char *arg = fc_arg_string(fc, fc_len, 1, &n);
	const char *reply;
	int bad = 0, r;

	if (!fc_name_is(fc, fc_len, "Call") || !arg || n == 0 ||
	    n >= sizeof(port))
		return -1;
	memcpy(port, arg, n);
	port[n] = '\0';
	peer = (struct sockaddr_in){ .sin_family = AF_INET,
				     .sin_port = htons((unsigned short)atoi(port)) };
	peer.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	arrived = 0;
	roles_taken = 0;
	role_cpu_mask = 0;
	for (; made < NCAND; made++)
		if (pthread_create(&t[made], NULL, candidate,
				   (void *)(uintptr_t)made))
			break;
	if (made != NCAND || ukplat_smp_idx() != 0) {
		puts("combined: could not start every worker on the BSP call");
		bad = 1;
	} else {
		/* Parks this thread until the host's pending future completes. */
		r = hl_host_call("combined.hold", 13, "h1", 2, &reply, &got);
		if (r != 0 || got != 5 || memcmp(reply, "ok:h1", 5)) {
			printf("combined hostcall: r=%d errno=%d\n", r, errno);
			bad = 1;
		} else {
			printf("combined hostcall cpu=%u ok\n", (unsigned)ukplat_smp_idx());
		}
	}
	/* Join what was created; a failed join or a worker that did not
	 * return NULL is a failure, never a default success. */
	for (int i = 0; i < made; i++) {
		void *rc = (void *)1;

		if (pthread_join(t[i], &rc)) {
			printf("combined: join %d failed\n", i);
			bad = 1;
		}
		bad |= rc != NULL;
	}
	{
		unsigned mask = 0;

		for (int i = 0; i < made; i++)
			mask |= 1u << cand_cpu[i];
		printf("combined placement: candidates=%d cpumask=0x%x roles=%u"
		       " cpus=%u,%u,%u\n", made, mask, roles_taken,
		       role_cpu[0], role_cpu[1], role_cpu[2]);
		if (roles_taken != 3) {
			puts("combined: three distinct APs never became available");
			bad = 1;
		}
	}
	if (bad)
		return 1;
	puts("combined joined ok");
	return hl_set_result("joined", 6) ? -1 : 0;
}

int main(void)
{
	if (hl_driver_init("combined"))
		return 1;
	hl_driver_serve_calls();
	hl_driver_run(dispatch);
}
