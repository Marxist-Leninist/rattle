#include <fcntl.h>

int sg_test_fd_is_open(void) {
    return fcntl(9, F_GETFD) != -1;
}
