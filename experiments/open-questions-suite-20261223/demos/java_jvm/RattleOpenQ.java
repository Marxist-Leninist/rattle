public class RattleOpenQ {
    static { System.loadLibrary("rattle_openq_jni"); }
    public static native long ctSelect(long condBit, long a, long b);
    public static native boolean quorumSafe(long n, long q1, long q2, long f, long isBft);
    public static native boolean sliceValid(long ptr, long off, long len, long cap, long align);
    public static void main(String[] args) {
        if (ctSelect(1, 777777L, 888888L) != 777777L) throw new AssertionError("ct1");
        if (ctSelect(0, 777777L, 888888L) != 888888L) throw new AssertionError("ct0");
        if (!quorumSafe(4, 3, 3, 1, 1)) throw new AssertionError("bft4");
        if (quorumSafe(3, 2, 2, 1, 1)) throw new AssertionError("bft3");
        if (!sliceValid(4096, 16, 48, 64, 8)) throw new AssertionError("slice_ok");
        if (sliceValid(4096, 32, 48, 64, 8)) throw new AssertionError("slice_oob");
        System.out.println("JAVA_JVM_JNI_LIVE_PASS: ctSelect + quorumSafe + sliceValid verified");
    }
}
