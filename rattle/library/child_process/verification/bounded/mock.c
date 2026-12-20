#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
static int mode, finished, waits, stops, closes, spawns;
void rt_mock_reset(int32_t m) { mode=m; finished=waits=stops=closes=spawns=0; }
int32_t rt_mock_count(int32_t n) { return n==0?waits:n==1?stops:n==2?closes:spawns; }
void rt_mock_finish(void) { finished=1; }
int32_t rt_child_spawn(const uint8_t *data, size_t len, int32_t *fd) {
    (void)data;(void)len; ++spawns; *fd=42; return 123;
}
int32_t rt_child_wait(int32_t pid, int32_t poll) {
    (void)poll; if(pid!=123)abort(); ++waits;
    if(finished)return 1;
    if(mode==3)return -10;
    if(mode>=4 && mode<=6)return 0;
    if((mode==2 || mode==7) && waits==64)return 1;
    if(mode==1 || mode==7)return -4096;
    if(mode==8)return waits%2?-4:-4096;
    return -4;
}
int32_t rt_child_stop(int32_t pid,int32_t *fd,int32_t force) {
    (void)force;if(pid!=123 || *fd!=42)abort();++stops;
    if(mode==6)return 10;
    if(mode==5 && stops==64)return 0;
    return 4;
}
void rt_child_release(int32_t fd) { if(fd>=0){if(fd!=42)abort();++closes;} }
