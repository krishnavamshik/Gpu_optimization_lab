// Plain C, CPU only — cross-compiled on the laptop with aarch64-linux-gnu-gcc.
#include <stdio.h>
#include <unistd.h>
#include <sys/utsname.h>

int main(void) {
    struct utsname u;
    char host[256];
    uname(&u);
    gethostname(host, sizeof host);
    printf("hello from %s (%s %s), %ld CPU cores\n", host, u.sysname, u.machine, sysconf(_SC_NPROCESSORS_ONLN));
    return 0;
}
