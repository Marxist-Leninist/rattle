#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>

/* Rattle owns all argv storage for the duration of this call, including the
 * NULL terminator. Neither the vector nor the pointed-to strings are mutated. */
int sg_run_wait_linux(const char *const *argv) {
    if (!argv || !argv[0] || argv[0][0] != '/') return -EINVAL;
    posix_spawn_file_actions_t actions;
    int rc = posix_spawn_file_actions_init(&actions);
    if (rc != 0) return -rc;
    rc = posix_spawn_file_actions_addclosefrom_np(&actions, 3);
    if (rc != 0) {
        posix_spawn_file_actions_destroy(&actions);
        return -rc;
    }
    pid_t child;
    char *const empty_env[] = {NULL};
    rc = posix_spawn(&child, argv[0], &actions, NULL, (char *const *)argv, empty_env);
    posix_spawn_file_actions_destroy(&actions);
    if (rc != 0) return -rc;
    int status;
    pid_t result;
    do {
        result = waitpid(child, &status, 0);
    } while (result == -1 && errno == EINTR);
    if (result == -1) return -errno;
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    if (WIFSIGNALED(status)) return 256 + WTERMSIG(status);
    return -EIO;
}
