#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate an opt-in private bounded-retry variant from exact reviewed inputs."""
import argparse, hashlib, json, shutil
from pathlib import Path
if not __debug__:
    raise RuntimeError("Optimized Python disables required validation")
PINS={
 'linux.c':'69a39446eda3df4e14fc53059b2001bb05588e173c7996dc43a1a0a4c2e4cd37',
 'src/lib.rt':'e9992cffae27c84f69ceeb78b1d36fc50d911b172d18040537a34100085e18ed',
 'src/lifecycle.rt':'19c77bb49d51fa4d0bdca92fbc94d43584a4e05d28ed89f9880d4bbb0be50bf8',
 'build.sh':'0efdbca7111aa41329617271f2274a4d1719872f37cfee605ee412d61b3cab9b',
 'abi.h':'dd5b41e9d0c48b219023ab1b7bcd9c791b7788e2d6100658ecf637b39402c581'}
RETRY='c9fef1e75cf781b9ceca935dbca6617ecda4d1c14b9d525a3dc019df1829509d'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def replace_function(text, signature, body):
    assert text.count(signature)==1, signature
    start=text.index(signature);end=text.index('\n}',start)+2
    return text[:start]+body+text[end:]
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--retry',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    assert {n:sha(a.base/n) for n in PINS}==PINS,'Base inputs differ'
    assert sha(a.retry)==RETRY,'Retry helper differs'
    a.output.mkdir(parents=True,exist_ok=False)
    for n in PINS:
        target=a.output/n;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(a.base/n,target)
    shutil.copy2(a.retry,a.output/'src/retry.rt')
    c=(a.base/'linux.c').read_text()
    c=replace_function(c,'static int child_pidfd_open(','''static int child_pidfd_open(pid_t pid) {
    long fd = syscall(SYS_pidfd_open, pid, 0);
    return fd < 0 ? -errno : (int)fd;
}''')
    c=replace_function(c,'int32_t rt_child_wait(','''int32_t rt_child_wait(int32_t pid, int32_t poll) {
    if (pid <= 0) return -EINVAL;
    int status;
    pid_t r = waitpid(pid, &status, poll ? WNOHANG : 0);
    if (r == 0) return 0;
    if (r < 0) return -errno;
    if (WIFEXITED(status)) return 1 + WEXITSTATUS(status);
    if (WIFSIGNALED(status)) return 256 + WTERMSIG(status);
    return -4096; /* Private retryable nonterminal-status sentinel. */
}''')
    c=replace_function(c,'int32_t rt_child_stop(','''int32_t rt_child_stop(int32_t pid, int32_t *pidfd, int32_t force) {
    if (pid <= 0 || pidfd == NULL) return EINVAL;
    if (*pidfd < 0) {
        int policy = child_reaping_policy();
        if (policy) return policy;
        *pidfd = child_pidfd_open(pid);
        if (*pidfd < 0) return -*pidfd;
    }
    siginfo_t info = {0};
    int r = waitid(P_PIDFD, (id_t)*pidfd, &info, WEXITED | WNOHANG | WNOWAIT);
    if (r < 0) return errno;
    if (info.si_pid) return 0;
    r = (int)syscall(SYS_pidfd_send_signal, *pidfd,
                     force ? SIGKILL : SIGTERM, NULL, 0);
    return r < 0 && errno != ESRCH ? errno : 0;
}''')
    assert 'errno == EINTR' not in c and 'for (;;)' not in c
    (a.output/'linux.c').write_text(c)
    s=(a.base/'src/lib.rt').read_text();s=s.replace('mod lifecycle;','mod lifecycle;\nmod retry;',1)
    old='        let value = unsafe { rt_child_wait(self.pid, poll) };'
    assert s.count(old)==1
    s=s.replace(old,'''        let mut remaining = 63u32;
        let mut value = unsafe { rt_child_wait(self.pid, poll) };
        while retry::retry(&mut remaining, value == -4 || value == -4096) {
            value = unsafe { rt_child_wait(self.pid, poll) };
        }
        if value == -4096 { value = -11; }''')
    old='        let raw = unsafe { rt_child_stop(self.pid, &mut self.fd, force) };'
    assert s.count(old)==1
    s=s.replace(old,'''        let mut remaining = 63u32;
        let mut raw = unsafe { rt_child_stop(self.pid, &mut self.fd, force) };
        while retry::retry(&mut remaining, raw == 4) {
            raw = unsafe { rt_child_stop(self.pid, &mut self.fd, force) };
        }''')
    (a.output/'src/lib.rt').write_text(s)
    assert {n:sha(a.base/n) for n in PINS}==PINS and sha(a.retry)==RETRY,'Inputs changed'
    files=[p for p in a.output.rglob('*') if p.is_file()]
    receipt={'profile':'opt_in_bounded_64_attempts','base_sha256':PINS,'retry_source_sha256':RETRY,
        'generated_sha256':{str(p.relative_to(a.output)):sha(p) for p in sorted(files)},
        'maximum_wait_attempts_per_observe':64,'maximum_stop_attempts_per_signal':64,
        'spawn_replayed':False,'release_retried':False,'native_verdict':False,
        'blocking_host_call_termination_proved':False,'unproved_build_retained':True}
    (a.output/'generation.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
