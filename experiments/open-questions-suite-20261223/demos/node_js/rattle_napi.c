#include <node_api.h>
#include <stdint.h>
extern uint64_t rattle_oq_ct_select_u64(uint64_t, uint64_t, uint64_t);
extern uint64_t rattle_oq_interop_slice_valid(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
extern uint64_t rattle_oq_quorum_safe(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);

static napi_value js_ct_select(napi_env env, napi_callback_info info) {
    size_t argc = 3; napi_value argv[3];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    int64_t c = 0, a = 0, b = 0;
    napi_get_value_int64(env, argv[0], &c);
    napi_get_value_int64(env, argv[1], &a);
    napi_get_value_int64(env, argv[2], &b);
    uint64_t res = rattle_oq_ct_select_u64((uint64_t)c, (uint64_t)a, (uint64_t)b);
    napi_value out; napi_create_int64(env, (int64_t)res, &out);
    return out;
}

static napi_value js_slice_valid(napi_env env, napi_callback_info info) {
    size_t argc = 3; napi_value argv[3];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    void *data = NULL; size_t byte_len = 0;
    napi_get_typedarray_info(env, argv[0], NULL, &byte_len, &data, NULL, NULL);
    int64_t off = 0, len = 0;
    napi_get_value_int64(env, argv[1], &off);
    napi_get_value_int64(env, argv[2], &len);
    uint64_t ptr_norm = ((uint64_t)(uintptr_t)data) % 1000000000000ULL;
    if (ptr_norm == 0) ptr_norm = 1;
    uint64_t ok = rattle_oq_interop_slice_valid(ptr_norm, (uint64_t)off, (uint64_t)len, (uint64_t)byte_len, 1);
    napi_value out; napi_get_boolean(env, ok == 1, &out);
    return out;
}

static napi_value init(napi_env env, napi_value exports) {
    napi_value f1, f2;
    napi_create_function(env, "ctSelect", NAPI_AUTO_LENGTH, js_ct_select, NULL, &f1);
    napi_create_function(env, "sliceValid", NAPI_AUTO_LENGTH, js_slice_valid, NULL, &f2);
    napi_set_named_property(env, exports, "ctSelect", f1);
    napi_set_named_property(env, exports, "sliceValid", f2);
    return exports;
}
NAPI_MODULE(NODE_GYP_MODULE_NAME, init)
