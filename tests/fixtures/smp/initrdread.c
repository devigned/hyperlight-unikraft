/* SPDX-License-Identifier: BSD-3-Clause */
/* Inspects the initrd the host mapped (GetInitrdBase/Size): checks the base
 * matches the length's window, walks the whole newc archive to its trailer,
 * and checks one known file ("hello" or "etc/hosts", the latter as a stock
 * rootfs has it) and the zero padding to the page end.  Prints the base and
 * length for the host to compare; exits 0 only if everything holds.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <uk/plat/memory.h>

#define LOW_BASE 0xFEF00000UL
#define LOW_MAX 0x10BC000UL
#define HIGH_BASE 0x100000000UL

static const char hosts[] =
	"127.0.0.1 localhost unikraft\n::1 localhost unikraft\n";

/* All eight digits must be hex, else ~0 (which no bounds check admits). */
static unsigned long hex8(const unsigned char *p)
{
	unsigned long v = 0;

	for (int i = 0; i < 8; i++) {
		unsigned char c = p[i];

		if (c >= '0' && c <= '9')
			v = v * 16 + (c - '0');
		else if (c >= 'A' && c <= 'F')
			v = v * 16 + (c - 'A' + 10);
		else if (c >= 'a' && c <= 'f')
			v = v * 16 + (c - 'a' + 10);
		else
			return ~0UL;
	}
	return v;
}

static unsigned long align4(unsigned long v)
{
	return (v + 3) & ~3UL;
}

static int named(const unsigned char *name, unsigned long nlen, const char *lit)
{
	return nlen == strlen(lit) + 1 && !memcmp(name, lit, nlen);
}

int main(void)
{
	struct ukplat_memregion_desc *md;
	const unsigned char *base, *end;
	unsigned long entries = 0;
	int found = 0, trailer = 0;

	if (ukplat_memregion_find_initrd0(&md) < 0) {
		printf("initrdread: no initrd region\n");
		return 2;
	}
	printf("initrdread: base=%lx len=%lu\n", (unsigned long)md->pbase,
	       (unsigned long)md->len);
	if (md->pbase != (md->len <= LOW_MAX ? LOW_BASE : HIGH_BASE)) {
		printf("initrdread: wrong window for the length\n");
		return 3;
	}
	base = (const unsigned char *)md->vbase;
	end = base + md->len;
	for (const unsigned char *q = end; q < base + md->pg_count * 4096; q++)
		if (*q) {
			printf("initrdread: padding not zero\n");
			return 4;
		}
	unsigned long off = 0, len = md->len;

	/* Every size is checked against the bytes remaining, as an integer,
	 * before any pointer is formed from it.
	 */
	while (len - off >= 110 && !memcmp(base + off, "070701", 6)) {
		const unsigned char *h = base + off;
		unsigned long size = hex8(h + 6 + 8 * 6);
		unsigned long nlen = hex8(h + 6 + 8 * 11);
		unsigned long doff;

		if (nlen == 0 || nlen > len - off - 110) {
			printf("initrdread: bad name length\n");
			return 5;
		}
		const unsigned char *name = h + 110;

		doff = align4(off + 110 + nlen);
		if (doff > len || size > len - doff || name[nlen - 1]) {
			printf("initrdread: entry past the end\n");
			return 5;
		}
		const unsigned char *data = base + doff;

		entries++;
		if (named(name, nlen, "TRAILER!!!")) {
			trailer = 1;
			break;
		}
		if (named(name, nlen, "hello")) {
			if (size != 6 || memcmp(data, "hello\n", 6)) {
				printf("initrdread: wrong bytes\n");
				return 6;
			}
			found = 1;
		} else if (named(name, nlen, "etc/hosts") ||
			   named(name, nlen, "./etc/hosts")) {
			if (size != sizeof(hosts) - 1 ||
			    memcmp(data, hosts, size)) {
				printf("initrdread: wrong hosts bytes\n");
				return 6;
			}
			found = 1;
		}
		off = align4(doff + size);
		if (off > len)
			break;
	}
	if (!trailer || !found) {
		printf("initrdread: trailer=%d found=%d\n", trailer, found);
		return 7;
	}
	printf("initrdread: entries=%lu PASS\n", entries);
	return 0;
}
