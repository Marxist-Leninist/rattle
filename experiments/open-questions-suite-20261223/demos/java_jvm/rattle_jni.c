#include <jni.h>
#include <stdint.h>
extern uint64_t rattle_oq_ct_select_u64(uint64_t, uint64_t, uint64_t);
extern uint64_t rattle_oq_quorum_safe(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
extern uint64_t rattle_oq_interop_slice_valid(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);

JNIEXPORT jlong JNICALL Java_RattleOpenQ_ctSelect(JNIEnv *e, jclass c, jlong cond, jlong a, jlong b) {
    (void)e; (void)c;
    return (jlong)rattle_oq_ct_select_u64((uint64_t)cond, (uint64_t)a, (uint64_t)b);
}
JNIEXPORT jboolean JNICALL Java_RattleOpenQ_quorumSafe(JNIEnv *e, jclass c, jlong n, jlong q1, jlong q2, jlong f, jlong bft) {
    (void)e; (void)c;
    return rattle_oq_quorum_safe((uint64_t)n, (uint64_t)q1, (uint64_t)q2, (uint64_t)f, (uint64_t)bft) == 1 ? JNI_TRUE : JNI_FALSE;
}
JNIEXPORT jboolean JNICALL Java_RattleOpenQ_sliceValid(JNIEnv *e, jclass c, jlong p, jlong o, jlong l, jlong cap, jlong al) {
    (void)e; (void)c;
    return rattle_oq_interop_slice_valid((uint64_t)p, (uint64_t)o, (uint64_t)l, (uint64_t)cap, (uint64_t)al) == 1 ? JNI_TRUE : JNI_FALSE;
}
