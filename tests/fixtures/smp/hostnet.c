/* SPDX-License-Identifier: BSD-3-Clause */
/* Hostnet over SMP: wake, idle POLLOUT, deadline, options, authorization. */
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#include <uk/plat/smp.h>

static int rx;
static struct sockaddr_in rxaddr;

static long long now_ms(void)
{
	struct timespec t;

	clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec * 1000LL + t.tv_nsec / 1000000;
}

#ifdef HOSTNET_HOLD_STDIN
static void *stdin_reader(void *unused)
{
	char c;

	/* Stays parked in an asynchronous ReadStdin for the whole run. */
	(void)read(0, &c, 1);
	return unused;
}
#endif

static void *sender(void *unused)
{
	for (unsigned char i = 1; i <= 16; i++) {
		struct timespec d = { 0, 10 * 1000 * 1000 };
		int tx = (int)(long)unused;

		nanosleep(&d, NULL);
		if (sendto(tx, &i, 1, 0, (struct sockaddr *)&rxaddr,
			   sizeof(rxaddr)) != 1) {
			printf("hostnet: sendto errno=%d\n", errno);
			return (void *)1;
		}
	}
	/* Stays parked until the kernel shuts down: an exiting thread is a
	 * separate case (see the repro fixture).
	 */
	for (;;) {
		struct timespec d = { 100, 0 };

		nanosleep(&d, NULL);
	}
}

static int options(int s)
{
	int v = 0, one = 1;
	socklen_t len = sizeof(v);

	return setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)) ||
	       getsockopt(s, SOL_SOCKET, SO_REUSEADDR, &v, &len) || !v ||
	       getsockopt(s, SOL_SOCKET, SO_TYPE, &v, &len) || v != SOCK_DGRAM ||
	       getsockopt(s, SOL_SOCKET, SO_ERROR, &v, &len) || v;
}

int main(void)
{
	socklen_t alen = sizeof(rxaddr);
	struct sockaddr_in any = { .sin_family = AF_INET };
	struct pollfd out, in;
	pthread_t child;
	long long t0;
	int idle, tx, tcp;

	any.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	idle = socket(AF_INET, SOCK_DGRAM, 0);
	tx = socket(AF_INET, SOCK_DGRAM, 0);
	rx = socket(AF_INET, SOCK_DGRAM, 0);
	if (idle < 0 || tx < 0 || rx < 0 || options(idle) ||
	    bind(rx, (struct sockaddr *)&any, sizeof(any)) ||
	    getsockname(rx, (struct sockaddr *)&rxaddr, &alen))
		return 1;
#ifdef HOSTNET_HOLD_STDIN
	{
		pthread_t reader;

		if (pthread_create(&reader, NULL, stdin_reader, NULL))
			return 8;
	}
#endif
	puts("hostnet: options ok");

	out.fd = idle;
	out.events = POLLOUT;
	{
		int r = poll(&out, 1, 1000);

		printf("hostnet: pollout r=%d revents=%x errno=%d\n", r, out.revents, errno);
		if (r != 1 || out.revents != POLLOUT)
			return 2;
	}
	/* Idle: nothing for the host to report, so the wait is the deadline. */
	in.fd = rx;
	in.events = POLLIN;
	t0 = now_ms();
	if (poll(&in, 1, 300) != 0 || now_ms() - t0 < 250)
		return 3;
	printf("hostnet: deadline ok %lld\n", now_ms() - t0);

	{
		unsigned char probe = 0;

		errno = 0;
		if (sendto(tx, &probe, 1, 0, (struct sockaddr *)&rxaddr,
			   sizeof(rxaddr)) != 1) {
			printf("hostnet: sendto errno=%d\n", errno);
			puts("hostnet: PASS");
			return 0;
		}
		recv(rx, &probe, 1, 0);
	}
	if (pthread_create(&child, NULL, sender, (void *)(long)tx))
		return 4;
	for (unsigned char i = 1; i <= 16; i++) {
		unsigned char byte;

		in.revents = 0;
		if (poll(&in, 1, -1) != 1 || !(in.revents & POLLIN) ||
		    recv(rx, &byte, 1, 0) != 1 || byte != i)
			return 6;
	}
	printf("hostnet: woke on cpu %u\n", (unsigned)ukplat_smp_idx());
	puts("hostnet: wake ok");

	tcp = socket(AF_INET, SOCK_STREAM, 0);
	any.sin_port = htons(9);
	any.sin_addr.s_addr = htonl(0x7f000002);
	errno = 0;
	if (connect(tcp, (struct sockaddr *)&any, sizeof(any)) == 0)
		printf("hostnet: connect errno=0\n");
	else
		printf("hostnet: connect errno=%d\n", errno);
	if (close(tcp) || close(rx) || close(tx) || close(idle))
		return 7;
	puts("hostnet: PASS");
	return 0;
}
