#define _GNU_SOURCE
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ptrace.h>
#include <sys/types.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <unistd.h>

typedef struct {
    uint64_t pc;
    uint64_t count;
} pc_slot_t;

#define HT_SIZE 65536
static pc_slot_t ht[HT_SIZE];

static void record_pc(uint64_t pc) {
    uint32_t idx = (uint32_t)((pc * 11400714819323198485ULL) >> 48) & (HT_SIZE - 1);
    for (uint32_t p = 0; p < HT_SIZE; p++) {
        uint32_t s = (idx + p) & (HT_SIZE - 1);
        if (ht[s].count == 0) { ht[s].pc = pc; ht[s].count = 1; return; }
        if (ht[s].pc == pc) { ht[s].count++; return; }
    }
}

static uint64_t find_base_addr(pid_t pid, const char *exe_suffix) {
    char path[64];
    snprintf(path, sizeof(path), "/proc/%d/maps", pid);
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    char line[512];
    uint64_t base = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strstr(line, exe_suffix)) {
            uint64_t start = 0, off = 0;
            if (sscanf(line, "%lx-%*x %*s %lx", &start, &off) == 2 && off == 0) {
                base = start;
                break;
            }
        }
    }
    fclose(f);
    return base;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <target_exe> [args...]\n", argv[0]);
        return 2;
    }
    pid_t pid = fork();
    if (pid == 0) {
        ptrace(PTRACE_TRACEME, 0, NULL, NULL);
        execv(argv[1], argv + 1);
        perror("execv");
        _exit(127);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) { perror("waitpid exec"); return 3; }

    // Continue until first SIGSTOP (start of bracket)
    ptrace(PTRACE_CONT, pid, NULL, NULL);
    while (waitpid(pid, &status, 0) > 0) {
        if (WIFSTOPPED(status) && WSTOPSIG(status) == SIGSTOP) break;
        if (WIFEXITED(status) || WIFSIGNALED(status)) {
            fprintf(stderr, "child exited before bracket\n");
            return 4;
        }
        ptrace(PTRACE_CONT, pid, NULL, (void *)(long)WSTOPSIG(status));
    }

    uint64_t base = find_base_addr(pid, "compute_bench");
    uint64_t total_steps = 0;
    struct user_regs_struct regs;

    // Single-step until second SIGSTOP
    for (;;) {
        if (ptrace(PTRACE_SINGLESTEP, pid, NULL, NULL) != 0) break;
        if (waitpid(pid, &status, 0) < 0) break;
        if (WIFEXITED(status) || WIFSIGNALED(status)) break;
        if (WIFSTOPPED(status)) {
            int sig = WSTOPSIG(status);
            if (sig == SIGSTOP) break;
            if (sig == SIGTRAP) {
                ptrace(PTRACE_GETREGS, pid, NULL, &regs);
                uint64_t rel = (regs.rip >= base && base > 0) ? (regs.rip - base) : regs.rip;
                record_pc(rel);
                total_steps++;
            }
        }
    }
    ptrace(PTRACE_CONT, pid, NULL, NULL);
    waitpid(pid, &status, 0);

    printf("BASE 0x%lx\n", base);
    printf("TOTAL_DYNAMIC_INSTS %lu\n", total_steps);
    for (uint32_t i = 0; i < HT_SIZE; i++) {
        if (ht[i].count > 0) {
            printf("PC 0x%lx %lu\n", ht[i].pc, ht[i].count);
        }
    }
    return 0;
}
