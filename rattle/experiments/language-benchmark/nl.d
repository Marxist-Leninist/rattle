import core.sys.posix.unistd : read;
import core.stdc.stdio : printf, fflush, stdout;
import core.stdc.errno : errno, EINTR;
int main() {
    ubyte[32768] buf=void; ulong total=0;
    while (true) {
        auto got=read(0,buf.ptr,buf.length);
        if (got<0 && errno==EINTR) continue;
        if (got<0) return 1;
        if (got==0) break;
        foreach (b; buf[0 .. cast(size_t)got]) total+=cast(ulong)(b==10);
    }
    return printf("%llu\n",total)<0 || fflush(stdout)!=0;
}
