// SPDX-License-Identifier: Apache-2.0
// Verification-only model. phase tracks the completed initialisation steps.
#define NULL ((void *)0)
#define SIGPIPE 13
#define SIGINT 2
#define SIGTERM 15
#define POSIX_SPAWN_SETSIGDEF 4
#define POSIX_SPAWN_SETSIGMASK 8
typedef int pid_t;
typedef struct { int ready; } posix_spawn_file_actions_t;
typedef struct { int ready; } posix_spawnattr_t;
typedef struct { int mark; } sigset_t;
int phase, released, failure, spawned, handle;
/*@ ghost int acquired; */
char **owned;
const uint8_t *program;

/*@ requires phase == 0 && failure == 0 && \valid(a);
    assigns phase, failure, a->ready;
    ensures 0 <= \result <= 4095 && failure == \result;
    ensures \result == 0 ==> phase == 1 && a->ready == 1;
    ensures \result != 0 ==> phase == 0;
*/
int posix_spawn_file_actions_init(posix_spawn_file_actions_t *a);

/*@ requires phase == 1 && failure == 0 && \valid(a) && a->ready == 1 && fd == 3;
    assigns phase, failure;
    ensures 0 <= \result <= 4095 && failure == \result;
    ensures phase == (\result == 0 ? 2 : 1);
*/
int posix_spawn_file_actions_addclosefrom_np(posix_spawn_file_actions_t *a, int fd);

/*@ requires phase == 2 && failure == 0 && \valid(a);
    assigns phase, failure, a->ready;
    ensures 0 <= \result <= 4095 && failure == \result;
    ensures \result == 0 ==> phase == 3 && a->ready == 1;
    ensures \result != 0 ==> phase == 2;
*/
int posix_spawnattr_init(posix_spawnattr_t *a);

/*@ requires \valid(s) && (phase == 3 || phase == 4) && failure == 0;
    assigns phase, s->mark;
    ensures phase == \old(phase)+1 && s->mark == phase;
    ensures \result == 0;
*/
int sigemptyset(sigset_t *s);

/*@ requires \valid(s) && s->mark == phase && 5 <= phase <= 7;
    requires sig == (phase == 5 ? 13 : (phase == 6 ? 2 : 15));
    assigns phase, s->mark;
    ensures phase == \old(phase)+1 && s->mark == phase;
    ensures \result == 0;
*/
int sigaddset(sigset_t *s, int sig);

/*@ requires phase == 8 && failure == 0 && \valid(a) && a->ready == 1;
    requires \valid_read(s) && s->mark == 4;
    assigns phase, failure;
    ensures 0 <= \result <= 4095 && failure == \result;
    ensures phase == (\result == 0 ? 9 : 8);
*/
int posix_spawnattr_setsigmask(posix_spawnattr_t *a, sigset_t *s);

/*@ requires phase == 9 && failure == 0 && \valid(a) && a->ready == 1;
    requires \valid_read(s) && s->mark == 8;
    assigns phase, failure;
    ensures 0 <= \result <= 4095 && failure == \result;
    ensures phase == (\result == 0 ? 10 : 9);
*/
int posix_spawnattr_setsigdefault(posix_spawnattr_t *a, sigset_t *s);

/*@ requires phase == 10 && failure == 0 && \valid(a) && a->ready == 1;
    requires flags == 12;
    assigns phase, failure;
    ensures 0 <= \result <= 4095 && failure == \result;
    ensures phase == (\result == 0 ? 11 : 10);
*/
int posix_spawnattr_setflags(posix_spawnattr_t *a, int flags);

/*@ requires phase == 11 && failure == 0 && \valid(p);
    requires \valid_read(a) && a->ready == 1 && \valid_read(t) && t->ready == 1;
    requires path == program && args == owned && released == 0;
    requires \valid_read(env) && env[0] == \null;
    assigns phase, failure, spawned, *p;
    ensures 0 <= \result <= 4095 && failure == \result;
    ensures \result == 0 ==> phase == 12 && 0 < spawned && *p == spawned;
    ensures \result != 0 ==> phase == 11 && spawned == 0;
*/
int posix_spawn(pid_t *p, char *path, posix_spawn_file_actions_t *a,
                posix_spawnattr_t *t, char **args, char **env);

/*@ requires phase == 12 && pid == spawned && pid > 0 && failure == 0;
    assigns phase, handle;
    ensures phase == 13 && -4095 <= \result && handle == \result;
*/
static int child_pidfd_open(pid_t pid);

/*@ requires 3 <= phase <= 13 && (failure != 0 || phase == 13);
    requires \valid(a) && a->ready == 1;
    assigns phase, a->ready;
    ensures phase == 2 && a->ready == 0;
*/
int posix_spawnattr_destroy(posix_spawnattr_t *a);

/*@ requires (phase == 1 || phase == 2) && \valid(a) && a->ready == 1;
    assigns phase, a->ready;
    ensures phase == 0 && a->ready == 0;
*/
int posix_spawn_file_actions_destroy(posix_spawn_file_actions_t *a);

/*@ requires acquired == 1 && phase == 0 && released == 0 && v == owned && v != \null;
    requires spawned > 0 || failure != 0;
    assigns released;
    ensures released == 1;
*/
void free(char **v);
