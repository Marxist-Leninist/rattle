#define _CRT_SECURE_NO_WARNINGS
#include "rattle_lm_gpu.h"

#include <windows.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Minimal OpenCL 1.2+ ABI (used ONLY at init to compile C + inline PTX to SM 7.5 PTX)
 * ============================================================================ */

typedef int32_t  cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef uint64_t cl_bitfield;
typedef cl_bitfield cl_device_type;
typedef cl_uint  cl_platform_info;
typedef cl_uint  cl_device_info;
typedef cl_uint  cl_program_info;
typedef cl_uint  cl_program_build_info;

typedef struct _cl_platform_id* cl_platform_id;
typedef struct _cl_device_id*   cl_device_id;
typedef struct _cl_context*     cl_context;
typedef struct _cl_program*     cl_program;

#define CL_SUCCESS              0
#define CL_DEVICE_TYPE_GPU      (1ULL << 2)
#define CL_PLATFORM_NAME        0x0902
#define CL_DEVICE_NAME          0x102B
#define CL_PROGRAM_BINARY_SIZES 0x1165
#define CL_PROGRAM_BINARIES     0x1166
#define CL_PROGRAM_BUILD_LOG    0x1183

typedef cl_int (*pfn_clGetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*);
typedef cl_int (*pfn_clGetPlatformInfo)(cl_platform_id, cl_platform_info, size_t, void*, size_t*);
typedef cl_int (*pfn_clGetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*);
typedef cl_int (*pfn_clGetDeviceInfo)(cl_device_id, cl_device_info, size_t, void*, size_t*);
typedef cl_context (*pfn_clCreateContext)(const intptr_t*, cl_uint, const cl_device_id*, void*, void*, cl_int*);
typedef cl_int (*pfn_clReleaseContext)(cl_context);
typedef cl_program (*pfn_clCreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*);
typedef cl_int (*pfn_clBuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*);
typedef cl_int (*pfn_clGetProgramInfo)(cl_program, cl_program_info, size_t, void*, size_t*);
typedef cl_int (*pfn_clGetProgramBuildInfo)(cl_program, cl_device_id, cl_program_build_info, size_t, void*, size_t*);
typedef cl_int (*pfn_clReleaseProgram)(cl_program);

/* ============================================================================
 * Minimal CUDA Driver API (dynamically loaded from nvcuda.dll)
 * ============================================================================ */

typedef int      CUresult;
typedef int      CUdevice;
typedef uint64_t CUdeviceptr;
typedef void*    CUcontext;
typedef void*    CUmodule;
typedef void*    CUfunction;
typedef void*    CUstream;
typedef void*    CUevent;
typedef void*    CUgraph;
typedef void*    CUgraphExec;

#define CUDA_SUCCESS 0
#define CU_STREAM_NON_BLOCKING 1
#define CU_EVENT_DEFAULT 0
#define CU_EVENT_DISABLE_TIMING 2
#define CU_STREAM_CAPTURE_MODE_GLOBAL 0
#define CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT 16
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR 75
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR 76

typedef CUresult (*pfn_cuInit)(unsigned int);
typedef CUresult (*pfn_cuDriverGetVersion)(int*);
typedef CUresult (*pfn_cuDeviceGet)(CUdevice*, int);
typedef CUresult (*pfn_cuDeviceGetName)(char*, int, CUdevice);
typedef CUresult (*pfn_cuDeviceTotalMem_v2)(size_t*, CUdevice);
typedef CUresult (*pfn_cuDeviceGetAttribute)(int*, int, CUdevice);
typedef CUresult (*pfn_cuCtxCreate_v2)(CUcontext*, unsigned int, CUdevice);
typedef CUresult (*pfn_cuCtxDestroy_v2)(CUcontext);
typedef CUresult (*pfn_cuCtxSetCurrent)(CUcontext);
typedef CUresult (*pfn_cuModuleLoadData)(CUmodule*, const void*);
typedef CUresult (*pfn_cuModuleUnload)(CUmodule);
typedef CUresult (*pfn_cuModuleGetFunction)(CUfunction*, CUmodule, const char*);
typedef CUresult (*pfn_cuMemAlloc_v2)(CUdeviceptr*, size_t);
typedef CUresult (*pfn_cuMemFree_v2)(CUdeviceptr);
typedef CUresult (*pfn_cuMemHostAlloc)(void**, size_t, unsigned int);
typedef CUresult (*pfn_cuMemFreeHost)(void*);
typedef CUresult (*pfn_cuMemcpyHtoD_v2)(CUdeviceptr, const void*, size_t);
typedef CUresult (*pfn_cuMemcpyDtoH_v2)(void*, CUdeviceptr, size_t);
typedef CUresult (*pfn_cuMemcpyHtoDAsync_v2)(CUdeviceptr, const void*, size_t, CUstream);
typedef CUresult (*pfn_cuMemcpyDtoHAsync_v2)(void*, CUdeviceptr, size_t, CUstream);
typedef CUresult (*pfn_cuStreamCreate)(CUstream*, unsigned int);
typedef CUresult (*pfn_cuStreamDestroy_v2)(CUstream);
typedef CUresult (*pfn_cuStreamSynchronize)(CUstream);
typedef CUresult (*pfn_cuStreamBeginCapture_v2)(CUstream, int);
typedef CUresult (*pfn_cuStreamEndCapture)(CUstream, CUgraph*);
typedef CUresult (*pfn_cuGraphInstantiateWithFlags)(CUgraphExec*, CUgraph, unsigned long long);
typedef CUresult (*pfn_cuGraphLaunch)(CUgraphExec, CUstream);
typedef CUresult (*pfn_cuGraphExecDestroy)(CUgraphExec);
typedef CUresult (*pfn_cuGraphDestroy)(CUgraph);
typedef CUresult (*pfn_cuEventCreate)(CUevent*, unsigned int);
typedef CUresult (*pfn_cuEventDestroy_v2)(CUevent);
typedef CUresult (*pfn_cuEventRecord)(CUevent, CUstream);
typedef CUresult (*pfn_cuEventSynchronize)(CUevent);
typedef CUresult (*pfn_cuEventElapsedTime)(float*, CUevent, CUevent);
typedef CUresult (*pfn_cuLaunchKernel)(
    CUfunction, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, CUstream, void**, void**
);

typedef struct {
    HMODULE dll;
    pfn_cuInit                    Init;
    pfn_cuDriverGetVersion        DriverGetVersion;
    pfn_cuDeviceGet               DeviceGet;
    pfn_cuDeviceGetName           DeviceGetName;
    pfn_cuDeviceTotalMem_v2       DeviceTotalMem;
    pfn_cuDeviceGetAttribute      DeviceGetAttribute;
    pfn_cuCtxCreate_v2            CtxCreate;
    pfn_cuCtxDestroy_v2           CtxDestroy;
    pfn_cuCtxSetCurrent           CtxSetCurrent;
    pfn_cuModuleLoadData          ModuleLoadData;
    pfn_cuModuleUnload            ModuleUnload;
    pfn_cuModuleGetFunction       ModuleGetFunction;
    pfn_cuMemAlloc_v2             MemAlloc;
    pfn_cuMemFree_v2              MemFree;
    pfn_cuMemHostAlloc            MemHostAlloc;
    pfn_cuMemFreeHost             MemFreeHost;
    pfn_cuMemcpyHtoD_v2           MemcpyHtoD;
    pfn_cuMemcpyDtoH_v2           MemcpyDtoH;
    pfn_cuMemcpyHtoDAsync_v2      MemcpyHtoDAsync;
    pfn_cuMemcpyDtoHAsync_v2      MemcpyDtoHAsync;
    pfn_cuStreamCreate            StreamCreate;
    pfn_cuStreamDestroy_v2        StreamDestroy;
    pfn_cuStreamSynchronize       StreamSynchronize;
    pfn_cuStreamBeginCapture_v2   StreamBeginCapture;
    pfn_cuStreamEndCapture        StreamEndCapture;
    pfn_cuGraphInstantiateWithFlags GraphInstantiateWithFlags;
    pfn_cuGraphLaunch             GraphLaunch;
    pfn_cuGraphExecDestroy        GraphExecDestroy;
    pfn_cuGraphDestroy            GraphDestroy;
    pfn_cuEventCreate             EventCreate;
    pfn_cuEventDestroy_v2         EventDestroy;
    pfn_cuEventRecord             EventRecord;
    pfn_cuEventSynchronize        EventSynchronize;
    pfn_cuEventElapsedTime        EventElapsedTime;
    pfn_cuLaunchKernel            LaunchKernel;
} CudaApi;

static CudaApi g_cu;
static int g_cu_loaded = 0;
static char g_last_err[4096] = {0};

static void set_error(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_last_err, sizeof(g_last_err), fmt, ap);
    va_end(ap);
}

RLM_API int32_t rattle_gpu_last_error(char* out_buf, int32_t out_cap) {
    int len = (int)strlen(g_last_err);
    if (out_buf && out_cap > 0) {
        int n = (len < out_cap - 1) ? len : (out_cap - 1);
        memcpy(out_buf, g_last_err, (size_t)n);
        out_buf[n] = '\0';
        return n;
    }
    return len;
}

static int load_cuda_driver(void) {
    if (g_cu_loaded) return 0;
    HMODULE dll = LoadLibraryA("nvcuda.dll");
    if (!dll) {
        set_error("LoadLibraryA(\"nvcuda.dll\") failed (winerr=%lu)", (unsigned long)GetLastError());
        return -1;
    }
    memset(&g_cu, 0, sizeof(g_cu));
    g_cu.dll = dll;
#define LOAD_CU(field, name) do { \
    g_cu.field = (pfn_##name)GetProcAddress(dll, #name); \
    if (!g_cu.field) { \
        set_error("GetProcAddress(%s) from nvcuda.dll failed", #name); \
        return -1; \
    } \
} while (0)
    LOAD_CU(Init, cuInit);
    LOAD_CU(DriverGetVersion, cuDriverGetVersion);
    LOAD_CU(DeviceGet, cuDeviceGet);
    LOAD_CU(DeviceGetName, cuDeviceGetName);
    LOAD_CU(DeviceTotalMem, cuDeviceTotalMem_v2);
    LOAD_CU(DeviceGetAttribute, cuDeviceGetAttribute);
    LOAD_CU(CtxCreate, cuCtxCreate_v2);
    LOAD_CU(CtxDestroy, cuCtxDestroy_v2);
    LOAD_CU(CtxSetCurrent, cuCtxSetCurrent);
    LOAD_CU(ModuleLoadData, cuModuleLoadData);
    LOAD_CU(ModuleUnload, cuModuleUnload);
    LOAD_CU(ModuleGetFunction, cuModuleGetFunction);
    LOAD_CU(MemAlloc, cuMemAlloc_v2);
    LOAD_CU(MemFree, cuMemFree_v2);
    LOAD_CU(MemHostAlloc, cuMemHostAlloc);
    LOAD_CU(MemFreeHost, cuMemFreeHost);
    LOAD_CU(MemcpyHtoD, cuMemcpyHtoD_v2);
    LOAD_CU(MemcpyDtoH, cuMemcpyDtoH_v2);
    LOAD_CU(MemcpyHtoDAsync, cuMemcpyHtoDAsync_v2);
    LOAD_CU(MemcpyDtoHAsync, cuMemcpyDtoHAsync_v2);
    LOAD_CU(StreamCreate, cuStreamCreate);
    LOAD_CU(StreamDestroy, cuStreamDestroy_v2);
    LOAD_CU(StreamSynchronize, cuStreamSynchronize);
    LOAD_CU(StreamBeginCapture, cuStreamBeginCapture_v2);
    LOAD_CU(StreamEndCapture, cuStreamEndCapture);
    LOAD_CU(GraphInstantiateWithFlags, cuGraphInstantiateWithFlags);
    LOAD_CU(GraphLaunch, cuGraphLaunch);
    LOAD_CU(GraphExecDestroy, cuGraphExecDestroy);
    LOAD_CU(GraphDestroy, cuGraphDestroy);
    LOAD_CU(EventCreate, cuEventCreate);
    LOAD_CU(EventDestroy, cuEventDestroy_v2);
    LOAD_CU(EventRecord, cuEventRecord);
    LOAD_CU(EventSynchronize, cuEventSynchronize);
    LOAD_CU(EventElapsedTime, cuEventElapsedTime);
    LOAD_CU(LaunchKernel, cuLaunchKernel);
#undef LOAD_CU

    CUresult cr = g_cu.Init(0);
    if (cr != CUDA_SUCCESS) {
        set_error("cuInit(0) failed (%d)", cr);
        return -1;
    }
    g_cu_loaded = 1;
    return 0;
}

/* ============================================================================
 * SM 7.5 Kernel Source (v2.1: Tensor Core FlashAttention-2 + Zero-Shuffle FP32
 * FlashAttention + K=32 TC-GEMMs + Fused Bias-Bwd + Float4 LN + Split-N EmbB)
 * ============================================================================ */

static const char* K_PART_0_HELPERS =
"#define LN_EPS 1e-5f\n"
"\n"
"static inline int bid_x(void)  { int r; asm(\"mov.u32 %0, %%ctaid.x;\"  : \"=r\"(r)); return r; }\n"
"static inline int bid_y(void)  { int r; asm(\"mov.u32 %0, %%ctaid.y;\"  : \"=r\"(r)); return r; }\n"
"static inline int bid_z(void)  { int r; asm(\"mov.u32 %0, %%ctaid.z;\"  : \"=r\"(r)); return r; }\n"
"static inline int tid_x(void)  { int r; asm(\"mov.u32 %0, %%tid.x;\"    : \"=r\"(r)); return r; }\n"
"static inline int ntid_x(void) { int r; asm(\"mov.u32 %0, %%ntid.x;\"   : \"=r\"(r)); return r; }\n"
"static inline int ncta_x(void) { int r; asm(\"mov.u32 %0, %%nctaid.x;\" : \"=r\"(r)); return r; }\n"
"static inline void warp_sync(void) { asm volatile(\"bar.warp.sync 0xffffffff;\"); }\n"
"\n"
"static inline float shfl_xor(float v, int mask) {\n"
"    float r;\n"
"    asm(\"shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;\" : \"=f\"(r) : \"f\"(v), \"r\"(mask));\n"
"    return r;\n"
"}\n"
"\n"
"static inline float warp_sum(float v) {\n"
"    v += shfl_xor(v, 16);\n"
"    v += shfl_xor(v, 8);\n"
"    v += shfl_xor(v, 4);\n"
"    v += shfl_xor(v, 2);\n"
"    v += shfl_xor(v, 1);\n"
"    return v;\n"
"}\n"
"\n"
"static inline float warp_max(float v) {\n"
"    v = fmax(v, shfl_xor(v, 16));\n"
"    v = fmax(v, shfl_xor(v, 8));\n"
"    v = fmax(v, shfl_xor(v, 4));\n"
"    v = fmax(v, shfl_xor(v, 2));\n"
"    v = fmax(v, shfl_xor(v, 1));\n"
"    return v;\n"
"}\n"
"\n"
"static inline float quad_sum(float v) {\n"
"    v += shfl_xor(v, 2);\n"
"    v += shfl_xor(v, 1);\n"
"    return v;\n"
"}\n"
"\n"
"static inline float quad_max(float v) {\n"
"    v = fmax(v, shfl_xor(v, 2));\n"
"    v = fmax(v, shfl_xor(v, 1));\n"
"    return v;\n"
"}\n"
"\n"
"static inline uint f2h2(float a, float b) {\n"
"    uint r;\n"
"    asm(\"{ .reg .b16 h0, h1; cvt.rn.f16.f32 h0, %1; cvt.rn.f16.f32 h1, %2; mov.b32 %0, {h0, h1}; }\"\n"
"        : \"=r\"(r) : \"f\"(a), \"f\"(b));\n"
"    return r;\n"
"}\n"
"\n"
"__kernel void zero_f32(__global float* buf, int n) {\n"
"    int idx = bid_x() * ntid_x() + tid_x();\n"
"    if (idx < n) buf[idx] = 0.0f;\n"
"}\n"
"\n"
"__kernel void embed_fwd(\n"
"    __global const uint* inp,\n"
"    __global const float* params,\n"
"    int off_wte, int off_wpe,\n"
"    __global float* out,\n"
"    int B, int S, int D\n"
") {\n"
"    int idx = bid_x() * ntid_x() + tid_x();\n"
"    int total = B * S * D;\n"
"    if (idx >= total) return;\n"
"    int d = idx % D;\n"
"    int n = idx / D;\n"
"    int t = n % S;\n"
"    uint tok = inp[n];\n"
"    out[idx] = params[off_wte + (int)tok * D + d] + params[off_wpe + t * D + d];\n"
"}\n"
"\n"
"/* 4-way Split-N atomic-free coalesced wte backward */\n"
"__kernel void embed_bwd_wte_split(\n"
"    __global const uint* inp,\n"
"    __global const float* dx,\n"
"    __global float* out_buf,\n"
"    int off_wte,\n"
"    int N, int V, int D, int split_n\n"
") {\n"
"    int v = bid_x();\n"
"    if (v >= V) return;\n"
"    int sp = bid_y();\n"
"    int tid = tid_x();\n"
"    int chunk = (N + split_n - 1) / split_n;\n"
"    int n_start = sp * chunk;\n"
"    int n_end = n_start + chunk;\n"
"    if (n_end > N) n_end = N;\n"
"    __local uint tok_tile[256];\n"
"\n"
"    int base_dst = (split_n == 1) ? (off_wte + v * D) : (sp * V * D + v * D);\n"
"    for (int d = tid; d < D; d += 128) {\n"
"        float acc = 0.0f;\n"
"        for (int nb = n_start; nb < n_end; nb += 256) {\n"
"            int cnt = n_end - nb;\n"
"            if (cnt > 256) cnt = 256;\n"
"            for (int i = tid; i < cnt; i += 128) tok_tile[i] = inp[nb + i];\n"
"            barrier(CLK_LOCAL_MEM_FENCE);\n"
"            for (int i = 0; i < cnt; ++i) {\n"
"                if ((int)tok_tile[i] == v) acc += dx[(nb + i) * D + d];\n"
"            }\n"
"            barrier(CLK_LOCAL_MEM_FENCE);\n"
"        }\n"
"        out_buf[base_dst + d] = acc;\n"
"    }\n"
"}\n"
"\n"
"__kernel void embed_bwd_wpe(\n"
"    __global const float* dx,\n"
"    __global float* grads,\n"
"    int off_wpe,\n"
"    int B, int S, int T_max, int D\n"
") {\n"
"    int t = bid_x();\n"
"    if (t >= T_max) return;\n"
"    int tid = tid_x();\n"
"    for (int d = tid; d < D; d += 128) {\n"
"        float acc = 0.0f;\n"
"        if (t < S) {\n"
"            for (int b = 0; b < B; ++b) acc += dx[(b * S + t) * D + d];\n"
"        }\n"
"        grads[off_wpe + t * D + d] = acc;\n"
"    }\n"
"}\n"
;

static const char* K_PART_1_LN_REDUCE =
"/* 4-warp / 4-row register-resident LayerNorm forward (float4 fast path for D==128) */\n"
"__kernel void ln_fwd(\n"
"    __global const float* x,\n"
"    __global const float* params,\n"
"    int off_g, int off_b,\n"
"    __global float* y,\n"
"    __global float* out_mean,\n"
"    __global float* out_rstd,\n"
"    int N, int D\n"
") {\n"
"    int tid = tid_x();\n"
"    int warp = tid >> 5;\n"
"    int lane = tid & 31;\n"
"    int row = bid_x() * 4 + warp;\n"
"    if (row >= N) return;\n"
"\n"
"    if (D == 128) {\n"
"        int base4 = row * 32 + lane;\n"
"        float4 xv = ((__global const float4*)x)[base4];\n"
"        float mean = warp_sum(xv.x + xv.y + xv.z + xv.w) * (1.0f / 128.0f);\n"
"        float d0 = xv.x - mean, d1 = xv.y - mean, d2 = xv.z - mean, d3 = xv.w - mean;\n"
"        float rstd = rsqrt(warp_sum(d0*d0 + d1*d1 + d2*d2 + d3*d3) * (1.0f / 128.0f) + LN_EPS);\n"
"        int off_d = lane * 4;\n"
"        float4 gv = (float4)(params[off_g + off_d], params[off_g + off_d + 1],\n"
"                             params[off_g + off_d + 2], params[off_g + off_d + 3]);\n"
"        float4 bv = (float4)(params[off_b + off_d], params[off_b + off_d + 1],\n"
"                             params[off_b + off_d + 2], params[off_b + off_d + 3]);\n"
"        ((__global float4*)y)[base4] = (float4)(d0*rstd*gv.x+bv.x, d1*rstd*gv.y+bv.y,\n"
"                                                d2*rstd*gv.z+bv.z, d3*rstd*gv.w+bv.w);\n"
"        if (lane == 0) { out_mean[row] = mean; out_rstd[row] = rstd; }\n"
"        return;\n"
"    }\n"
"    int base = row * D;\n"
"    float sum = 0.0f;\n"
"    for (int d = lane; d < D; d += 32) sum += x[base + d];\n"
"    float mean = warp_sum(sum) / (float)D;\n"
"    float vsum = 0.0f;\n"
"    for (int d = lane; d < D; d += 32) { float df = x[base + d] - mean; vsum += df * df; }\n"
"    float rstd = rsqrt(warp_sum(vsum) / (float)D + LN_EPS);\n"
"    for (int d = lane; d < D; d += 32)\n"
"        y[base + d] = (x[base + d] - mean) * rstd * params[off_g + d] + params[off_b + d];\n"
"    if (lane == 0) { out_mean[row] = mean; out_rstd[row] = rstd; }\n"
"}\n"
"\n"
"/* 4-warp / 4-row register-resident LayerNorm backward dx */\n"
"__kernel void ln_bwd_dx(\n"
"    __global const float* dy,\n"
"    __global const float* x,\n"
"    __global const float* mean_buf,\n"
"    __global const float* rstd_buf,\n"
"    __global const float* params,\n"
"    int off_g,\n"
"    __global float* dx_out,\n"
"    int add_to_dx,\n"
"    int N, int D\n"
") {\n"
"    int tid = tid_x();\n"
"    int warp = tid >> 5;\n"
"    int lane = tid & 31;\n"
"    int row = bid_x() * 4 + warp;\n"
"    if (row >= N) return;\n"
"    float mean = mean_buf[row];\n"
"    float rstd = rstd_buf[row];\n"
"\n"
"    if (D == 128) {\n"
"        int base4 = row * 32 + lane;\n"
"        float4 xv = ((__global const float4*)x)[base4];\n"
"        float4 dyv = ((__global const float4*)dy)[base4];\n"
"        int off_d = lane * 4;\n"
"        float4 gv = (float4)(params[off_g + off_d], params[off_g + off_d + 1],\n"
"                             params[off_g + off_d + 2], params[off_g + off_d + 3]);\n"
"        float xh0 = (xv.x - mean)*rstd, xh1 = (xv.y - mean)*rstd;\n"
"        float xh2 = (xv.z - mean)*rstd, xh3 = (xv.w - mean)*rstd;\n"
"        float dg0 = dyv.x*gv.x, dg1 = dyv.y*gv.y, dg2 = dyv.z*gv.z, dg3 = dyv.w*gv.w;\n"
"        float s1 = warp_sum(dg0 + dg1 + dg2 + dg3) * (1.0f / 128.0f);\n"
"        float s2 = warp_sum(dg0*xh0 + dg1*xh1 + dg2*xh2 + dg3*xh3) * (1.0f / 128.0f);\n"
"        float4 dxv = (float4)(rstd*(dg0 - s1 - xh0*s2), rstd*(dg1 - s1 - xh1*s2),\n"
"                              rstd*(dg2 - s1 - xh2*s2), rstd*(dg3 - s1 - xh3*s2));\n"
"        if (add_to_dx) dxv += ((__global const float4*)dx_out)[base4];\n"
"        ((__global float4*)dx_out)[base4] = dxv;\n"
"        return;\n"
"    }\n"
"    int base = row * D;\n"
"    float s1 = 0.0f, s2 = 0.0f;\n"
"    for (int d = lane; d < D; d += 32) {\n"
"        float xh = (x[base + d] - mean) * rstd;\n"
"        float dg = dy[base + d] * params[off_g + d];\n"
"        s1 += dg; s2 += dg * xh;\n"
"    }\n"
"    s1 = warp_sum(s1) / (float)D;\n"
"    s2 = warp_sum(s2) / (float)D;\n"
"    for (int d = lane; d < D; d += 32) {\n"
"        float xh = (x[base + d] - mean) * rstd;\n"
"        float dg = dy[base + d] * params[off_g + d];\n"
"        float val = rstd * (dg - s1 - xh * s2);\n"
"        if (add_to_dx) dx_out[base + d] += val;\n"
"        else dx_out[base + d] = val;\n"
"    }\n"
"}\n"
"\n"
"/* Fused LayerNorm backward (dx + partial dgamma/dbeta in ONE pass over x & dy for D==128!) */\n"
"__kernel void ln_bwd_fused_d128(\n"
"    __global const float* dy,\n"
"    __global const float* x,\n"
"    __global const float* mean_buf,\n"
"    __global const float* rstd_buf,\n"
"    __global const float* params,\n"
"    int off_g, int off_b,\n"
"    __global float* dx_out,\n"
"    __global float* gb_out,\n"
"    int add_to_dx,\n"
"    int N, int split_n\n"
") {\n"
"    __local float4 sg4[4][33];\n"
"    __local float4 sb4[4][33];\n"
"    int tid = tid_x();\n"
"    int warp = tid >> 5;\n"
"    int lane = tid & 31;\n"
"    int sp = bid_x();\n"
"    int chunk = (N + split_n - 1) / split_n;\n"
"    int n_start = sp * chunk;\n"
"    int n_end = n_start + chunk;\n"
"    if (n_end > N) n_end = N;\n"
"\n"
"    int off_d = lane * 4;\n"
"    float4 gv = (float4)(params[off_g + off_d], params[off_g + off_d + 1],\n"
"                         params[off_g + off_d + 2], params[off_g + off_d + 3]);\n"
"    float4 ag = (float4)(0.0f), ab = (float4)(0.0f);\n"
"    __global const float4* dy4 = (__global const float4*)dy;\n"
"    __global const float4* x4  = (__global const float4*)x;\n"
"    __global float4* dx4       = (__global float4*)dx_out;\n"
"\n"
"    for (int row = n_start + warp; row < n_end; row += 4) {\n"
"        int base4 = row * 32 + lane;\n"
"        float mean = mean_buf[row];\n"
"        float rstd = rstd_buf[row];\n"
"        float4 xv = x4[base4];\n"
"        float4 dyv = dy4[base4];\n"
"        float xh0 = (xv.x - mean)*rstd, xh1 = (xv.y - mean)*rstd;\n"
"        float xh2 = (xv.z - mean)*rstd, xh3 = (xv.w - mean)*rstd;\n"
"        ag.x = fma(dyv.x, xh0, ag.x); ag.y = fma(dyv.y, xh1, ag.y);\n"
"        ag.z = fma(dyv.z, xh2, ag.z); ag.w = fma(dyv.w, xh3, ag.w);\n"
"        ab += dyv;\n"
"        float dg0 = dyv.x*gv.x, dg1 = dyv.y*gv.y, dg2 = dyv.z*gv.z, dg3 = dyv.w*gv.w;\n"
"        float s1 = warp_sum(dg0 + dg1 + dg2 + dg3) * (1.0f / 128.0f);\n"
"        float s2 = warp_sum(dg0*xh0 + dg1*xh1 + dg2*xh2 + dg3*xh3) * (1.0f / 128.0f);\n"
"        float4 dxv = (float4)(rstd*(dg0 - s1 - xh0*s2), rstd*(dg1 - s1 - xh1*s2),\n"
"                              rstd*(dg2 - s1 - xh2*s2), rstd*(dg3 - s1 - xh3*s2));\n"
"        if (add_to_dx) dxv += dx4[base4];\n"
"        dx4[base4] = dxv;\n"
"    }\n"
"    sg4[warp][lane] = ag;\n"
"    sb4[warp][lane] = ab;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (warp == 0) {\n"
"        float4 gs = sg4[0][lane] + sg4[1][lane] + sg4[2][lane] + sg4[3][lane];\n"
"        float4 bs = sb4[0][lane] + sb4[1][lane] + sb4[2][lane] + sb4[3][lane];\n"
"        int c = lane * 4;\n"
"        int dg_base = (split_n == 1) ? off_g : (sp * 256);\n"
"        int db_base = (split_n == 1) ? off_b : (sp * 256 + 128);\n"
"        gb_out[dg_base + c] = gs.x; gb_out[dg_base + c + 1] = gs.y;\n"
"        gb_out[dg_base + c + 2] = gs.z; gb_out[dg_base + c + 3] = gs.w;\n"
"        gb_out[db_base + c] = bs.x; gb_out[db_base + c + 1] = bs.y;\n"
"        gb_out[db_base + c + 2] = bs.z; gb_out[db_base + c + 3] = bs.w;\n"
"    }\n"
"}\n"
"\n"
"__kernel void ln_bwd_gb_split(\n"
"    __global const float* dy,\n"
"    __global const float* x,\n"
"    __global const float* mean_buf,\n"
"    __global const float* rstd_buf,\n"
"    __global float* out_buf,\n"
"    int off_g, int off_b,\n"
"    int N, int D, int split_n\n"
") {\n"
"    __local float sg[8][33];\n"
"    __local float sb[8][33];\n"
"    int tid = tid_x();\n"
"    int tx = tid & 31;\n"
"    int ty = tid >> 5;\n"
"    int sp = bid_y();\n"
"    int chunk = (N + split_n - 1) / split_n;\n"
"    int n_start = sp * chunk;\n"
"    int n_end = n_start + chunk;\n"
"    if (n_end > N) n_end = N;\n"
"    int col = bid_x() * 32 + tx;\n"
"    float acc_g = 0.0f, acc_b = 0.0f;\n"
"    if (col < D) {\n"
"        for (int n = n_start + ty; n < n_end; n += 8) {\n"
"            float d = dy[n * D + col];\n"
"            acc_g = fma(d, (x[n * D + col] - mean_buf[n]) * rstd_buf[n], acc_g);\n"
"            acc_b += d;\n"
"        }\n"
"    }\n"
"    sg[ty][tx] = acc_g; sb[ty][tx] = acc_b;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (ty == 0 && col < D) {\n"
"        float gs = sg[0][tx]+sg[1][tx]+sg[2][tx]+sg[3][tx]+sg[4][tx]+sg[5][tx]+sg[6][tx]+sg[7][tx];\n"
"        float bs = sb[0][tx]+sb[1][tx]+sb[2][tx]+sb[3][tx]+sb[4][tx]+sb[5][tx]+sb[6][tx]+sb[7][tx];\n"
"        if (split_n == 1) { out_buf[off_g + col] = gs; out_buf[off_b + col] = bs; }\n"
"        else { out_buf[sp*(2*D) + col] = gs; out_buf[sp*(2*D) + D + col] = bs; }\n"
"    }\n"
"}\n"
"\n"
"__kernel void ln_bwd_gb_reduce(\n"
"    __global const float* scratch,\n"
"    __global float* grads,\n"
"    int off_g, int off_b,\n"
"    int D, int split_n\n"
") {\n"
"    int col = bid_x() * ntid_x() + tid_x();\n"
"    if (col >= D) return;\n"
"    float gs = 0.0f, bs = 0.0f;\n"
"    for (int sp = 0; sp < split_n; ++sp) {\n"
"        gs += scratch[sp * (2 * D) + col];\n"
"        bs += scratch[sp * (2 * D) + D + col];\n"
"    }\n"
"    grads[off_g + col] = gs;\n"
"    grads[off_b + col] = bs;\n"
"}\n"
"\n"
"/* Fused Split-K reduction: reduces BOTH dW (w_count) AND dB (b_count) in ONE launch */\n"
"__kernel void splitk_reduce_wb(\n"
"    __global const float* w_scratch,\n"
"    __global const float* b_scratch,\n"
"    __global float* grads,\n"
"    int off_w, int w_count,\n"
"    int off_b, int b_count,\n"
"    int splits\n"
") {\n"
"    int idx = bid_x() * ntid_x() + tid_x();\n"
"    if (idx < w_count) {\n"
"        float acc = 0.0f;\n"
"        for (int s = 0; s < splits; ++s) acc += w_scratch[s * w_count + idx];\n"
"        grads[off_w + idx] = acc;\n"
"    } else if (idx < w_count + b_count) {\n"
"        int bi = idx - w_count;\n"
"        float acc = 0.0f;\n"
"        for (int s = 0; s < splits; ++s) acc += b_scratch[s * b_count + bi];\n"
"        grads[off_b + bi] = acc;\n"
"    }\n"
"}\n"
;

static const char* K_PART_2_SGEMM =
"/* ==========================================================================\n"
" * Pure IEEE-754 FP32 Register-Blocked 128x64x16 (8x8/thread, 128 threads)\n"
" * 4.0 FMAs per SMEM load, half global B traffic, zero bank conflicts\n"
" * ========================================================================== */\n"
"\n"
"__kernel void sgemm_nn_fused(\n"
"    __global const float* A,\n"
"    __global const float* params,\n"
"    int off_B, int off_bias,\n"
"    __global float* aux,\n"
"    __global float* C,\n"
"    int mode,\n"
"    int M, int K, int N\n"
") {\n"
"    int tid = tid_x();\n"
"    int tx = tid & 7;\n"
"    int ty = tid >> 3;\n"
"    int m0 = bid_y() * 128;\n"
"    int n0 = bid_x() * 64;\n"
"\n"
"    __local float As[16][129];\n"
"    __local float Bs[16][65];\n"
"\n"
"    float acc[8][8];\n"
"    #pragma unroll\n"
"    for (int i = 0; i < 8; ++i)\n"
"        #pragma unroll\n"
"        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;\n"
"\n"
"    int la_k = tid & 15, la_m = tid >> 4;\n"
"    int lb_n = tid & 63, lb_k = tid >> 6;\n"
"\n"
"    for (int kb = 0; kb < K; kb += 16) {\n"
"        int gka = kb + la_k;\n"
"        #pragma unroll\n"
"        for (int u = 0; u < 16; ++u) {\n"
"            int gm = m0 + la_m + u * 8;\n"
"            As[la_k][la_m + u * 8] = (gm < M && gka < K) ? A[gm * K + gka] : 0.0f;\n"
"        }\n"
"        int gn = n0 + lb_n;\n"
"        #pragma unroll\n"
"        for (int u = 0; u < 8; ++u) {\n"
"            int gk = kb + lb_k + u * 2;\n"
"            Bs[lb_k + u * 2][lb_n] = (gk < K && gn < N) ? params[off_B + gk * N + gn] : 0.0f;\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"        #pragma unroll\n"
"        for (int k = 0; k < 16; ++k) {\n"
"            float av[8], bv[8];\n"
"            #pragma unroll\n"
"            for (int i = 0; i < 8; ++i) av[i] = As[k][ty + i * 16];\n"
"            #pragma unroll\n"
"            for (int j = 0; j < 8; ++j) bv[j] = Bs[k][tx + j * 8];\n"
"            #pragma unroll\n"
"            for (int i = 0; i < 8; ++i)\n"
"                #pragma unroll\n"
"                for (int j = 0; j < 8; ++j)\n"
"                    acc[i][j] = fma(av[i], bv[j], acc[i][j]);\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"\n"
"    float bias_v[8];\n"
"    #pragma unroll\n"
"    for (int j = 0; j < 8; ++j) {\n"
"        int c = n0 + tx + j * 8;\n"
"        bias_v[j] = (c < N) ? params[off_bias + c] : 0.0f;\n"
"    }\n"
"    #pragma unroll\n"
"    for (int i = 0; i < 8; ++i) {\n"
"        int r = m0 + ty + i * 16;\n"
"        if (r >= M) continue;\n"
"        #pragma unroll\n"
"        for (int j = 0; j < 8; ++j) {\n"
"            int c = n0 + tx + j * 8;\n"
"            if (c >= N) continue;\n"
"            int idx = r * N + c;\n"
"            float val = acc[i][j] + bias_v[j];\n"
"            if (mode == 1) C[idx] = val + aux[idx];\n"
"            else if (mode == 2) { C[idx] = val; aux[idx] = val / (1.0f + exp(-val)); }\n"
"            else C[idx] = val;\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"__kernel void sgemm_nt_fused(\n"
"    __global const float* A,\n"
"    __global const float* params,\n"
"    int off_B,\n"
"    __global const float* aux,\n"
"    __global float* C,\n"
"    int mode,\n"
"    int M, int K, int N\n"
") {\n"
"    int tid = tid_x();\n"
"    int tx = tid & 7;\n"
"    int ty = tid >> 3;\n"
"    int m0 = bid_y() * 128;\n"
"    int n0 = bid_x() * 64;\n"
"\n"
"    __local float As[16][129];\n"
"    __local float Bs[16][65];\n"
"\n"
"    float acc[8][8];\n"
"    #pragma unroll\n"
"    for (int i = 0; i < 8; ++i)\n"
"        #pragma unroll\n"
"        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;\n"
"\n"
"    int lk = tid & 15, lrow = tid >> 4;\n"
"\n"
"    for (int kb = 0; kb < K; kb += 16) {\n"
"        int gk = kb + lk;\n"
"        #pragma unroll\n"
"        for (int u = 0; u < 16; ++u) {\n"
"            int gm = m0 + lrow + u * 8;\n"
"            As[lk][lrow + u * 8] = (gm < M && gk < K) ? A[gm * K + gk] : 0.0f;\n"
"        }\n"
"        #pragma unroll\n"
"        for (int u = 0; u < 8; ++u) {\n"
"            int gn = n0 + lrow + u * 8;\n"
"            Bs[lk][lrow + u * 8] = (gn < N && gk < K) ? params[off_B + gn * K + gk] : 0.0f;\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"        #pragma unroll\n"
"        for (int k = 0; k < 16; ++k) {\n"
"            float av[8], bv[8];\n"
"            #pragma unroll\n"
"            for (int i = 0; i < 8; ++i) av[i] = As[k][ty + i * 16];\n"
"            #pragma unroll\n"
"            for (int j = 0; j < 8; ++j) bv[j] = Bs[k][tx + j * 8];\n"
"            #pragma unroll\n"
"            for (int i = 0; i < 8; ++i)\n"
"                #pragma unroll\n"
"                for (int j = 0; j < 8; ++j)\n"
"                    acc[i][j] = fma(av[i], bv[j], acc[i][j]);\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"\n"
"    #pragma unroll\n"
"    for (int i = 0; i < 8; ++i) {\n"
"        int r = m0 + ty + i * 16;\n"
"        if (r >= M) continue;\n"
"        #pragma unroll\n"
"        for (int j = 0; j < 8; ++j) {\n"
"            int c = n0 + tx + j * 8;\n"
"            if (c >= N) continue;\n"
"            int idx = r * N + c;\n"
"            float val = acc[i][j];\n"
"            if (mode == 1) {\n"
"                float x = aux[idx];\n"
"                float sig = 1.0f / (1.0f + exp(-x));\n"
"                val *= sig * (1.0f + x * (1.0f - sig));\n"
"            }\n"
"            C[idx] = val;\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"/* Split-K 128x64x16 TN SGEMM (8x8/thread, 128 threads) + FUSED bias backward */\n"
"__kernel void sgemm_tn_splitk_wb(\n"
"    __global const float* A,\n"
"    __global const float* B,\n"
"    __global float* out_buf,\n"
"    __global float* bias_buf,\n"
"    int off_dst, int off_bias,\n"
"    int M, int K, int N,\n"
"    int split_k, int k_chunk\n"
") {\n"
"    int tid = tid_x();\n"
"    int tx = tid & 7;\n"
"    int ty = tid >> 3;\n"
"    int m0 = bid_y() * 128;\n"
"    int n0 = bid_x() * 64;\n"
"    int sp = bid_z();\n"
"    int k_start = sp * k_chunk;\n"
"    int k_end = k_start + k_chunk;\n"
"    if (k_end > K) k_end = K;\n"
"\n"
"    __local float As[16][129];\n"
"    __local float Bs[16][65];\n"
"\n"
"    float acc[8][8];\n"
"    #pragma unroll\n"
"    for (int i = 0; i < 8; ++i)\n"
"        #pragma unroll\n"
"        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;\n"
"\n"
"    int lc = tid & 63, lk = tid >> 6;\n"
"    int gm0 = m0 + lc, gm1 = m0 + 64 + lc;\n"
"    int gn = n0 + lc;\n"
"    float b_col_sum = 0.0f;\n"
"\n"
"    for (int kb = k_start; kb < k_end; kb += 16) {\n"
"        #pragma unroll\n"
"        for (int u = 0; u < 8; ++u) {\n"
"            int gk = kb + lk + u * 2;\n"
"            int ks = lk + u * 2;\n"
"            As[ks][lc]      = (gk < k_end && gm0 < M) ? A[gk * M + gm0] : 0.0f;\n"
"            As[ks][64 + lc] = (gk < k_end && gm1 < M) ? A[gk * M + gm1] : 0.0f;\n"
"            float bv        = (gk < k_end && gn < N)  ? B[gk * N + gn]  : 0.0f;\n"
"            Bs[ks][lc]      = bv;\n"
"            b_col_sum += bv;\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"        #pragma unroll\n"
"        for (int k = 0; k < 16; ++k) {\n"
"            float av[8], bv[8];\n"
"            #pragma unroll\n"
"            for (int i = 0; i < 8; ++i) av[i] = As[k][ty + i * 16];\n"
"            #pragma unroll\n"
"            for (int j = 0; j < 8; ++j) bv[j] = Bs[k][tx + j * 8];\n"
"            #pragma unroll\n"
"            for (int i = 0; i < 8; ++i)\n"
"                #pragma unroll\n"
"                for (int j = 0; j < 8; ++j)\n"
"                    acc[i][j] = fma(av[i], bv[j], acc[i][j]);\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"\n"
"    int base = (split_k == 1) ? off_dst : (sp * M * N);\n"
"    #pragma unroll\n"
"    for (int i = 0; i < 8; ++i) {\n"
"        int r = m0 + ty + i * 16;\n"
"        if (r >= M) continue;\n"
"        #pragma unroll\n"
"        for (int j = 0; j < 8; ++j) {\n"
"            int c = n0 + tx + j * 8;\n"
"            if (c >= N) continue;\n"
"            out_buf[base + r * N + c] = acc[i][j];\n"
"        }\n"
"    }\n"
"    if (bid_y() == 0) {\n"
"        As[lk][lc] = b_col_sum;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        if (lk == 0 && gn < N) {\n"
"            float tot = As[0][lc] + As[1][lc];\n"
"            if (split_k == 1) out_buf[off_bias + gn] = tot;\n"
"            else bias_buf[sp * N + gn] = tot;\n"
"        }\n"
"    }\n"
"}\n"
;

static const char* K_PART_3_TC_GEMM =
"/* ==========================================================================\n"
" * Turing SM 7.5 Tensor Core 64x64x32 GEMM Suite (mma.sync.aligned.m16n8k8)\n"
" * K-tile=32 halves barriers, stride-20 SMEM [64][20] = zero bank conflicts\n"
" * Fused bias backward inside tc_gemm_tn_splitk_wb (zero extra DRAM traffic!)\n"
" * ========================================================================== */\n"
"\n"
"#define TC_MMA_STEP(As_h2, Bs_h2, wm, wn, gid, tg, acc, kbase) do { \\\n"
"    int kp = (kbase) + tg; \\\n"
"    uint a0_0 = As_h2[wm + gid][kp],      a1_0 = As_h2[wm + gid + 8][kp]; \\\n"
"    uint a0_1 = As_h2[wm + 16 + gid][kp], a1_1 = As_h2[wm + 24 + gid][kp]; \\\n"
"    uint b0 = Bs_h2[wn + gid][kp],        b1 = Bs_h2[wn + 8 + gid][kp]; \\\n"
"    uint b2 = Bs_h2[wn + 16 + gid][kp],   b3 = Bs_h2[wn + 24 + gid][kp]; \\\n"
"    asm volatile(\"mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\" \\\n"
"        : \"+f\"(acc[0][0][0]), \"+f\"(acc[0][0][1]), \"+f\"(acc[0][0][2]), \"+f\"(acc[0][0][3]) : \"r\"(a0_0), \"r\"(a1_0), \"r\"(b0)); \\\n"
"    asm volatile(\"mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\" \\\n"
"        : \"+f\"(acc[0][1][0]), \"+f\"(acc[0][1][1]), \"+f\"(acc[0][1][2]), \"+f\"(acc[0][1][3]) : \"r\"(a0_0), \"r\"(a1_0), \"r\"(b1)); \\\n"
"    asm volatile(\"mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\" \\\n"
"        : \"+f\"(acc[0][2][0]), \"+f\"(acc[0][2][1]), \"+f\"(acc[0][2][2]), \"+f\"(acc[0][2][3]) : \"r\"(a0_0), \"r\"(a1_0), \"r\"(b2)); \\\n"
"    asm volatile(\"mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\" \\\n"
"        : \"+f\"(acc[0][3][0]), \"+f\"(acc[0][3][1]), \"+f\"(acc[0][3][2]), \"+f\"(acc[0][3][3]) : \"r\"(a0_0), \"r\"(a1_0), \"r\"(b3)); \\\n"
"    asm volatile(\"mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\" \\\n"
"        : \"+f\"(acc[1][0][0]), \"+f\"(acc[1][0][1]), \"+f\"(acc[1][0][2]), \"+f\"(acc[1][0][3]) : \"r\"(a0_1), \"r\"(a1_1), \"r\"(b0)); \\\n"
"    asm volatile(\"mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\" \\\n"
"        : \"+f\"(acc[1][1][0]), \"+f\"(acc[1][1][1]), \"+f\"(acc[1][1][2]), \"+f\"(acc[1][1][3]) : \"r\"(a0_1), \"r\"(a1_1), \"r\"(b1)); \\\n"
"    asm volatile(\"mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\" \\\n"
"        : \"+f\"(acc[1][2][0]), \"+f\"(acc[1][2][1]), \"+f\"(acc[1][2][2]), \"+f\"(acc[1][2][3]) : \"r\"(a0_1), \"r\"(a1_1), \"r\"(b2)); \\\n"
"    asm volatile(\"mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\" \\\n"
"        : \"+f\"(acc[1][3][0]), \"+f\"(acc[1][3][1]), \"+f\"(acc[1][3][2]), \"+f\"(acc[1][3][3]) : \"r\"(a0_1), \"r\"(a1_1), \"r\"(b3)); \\\n"
"} while (0)\n"
"\n"
"#define TC_MMA_K32(As_h2, Bs_h2, wm, wn, gid, tg, acc) do { \\\n"
"    TC_MMA_STEP(As_h2, Bs_h2, wm, wn, gid, tg, acc, 0); \\\n"
"    TC_MMA_STEP(As_h2, Bs_h2, wm, wn, gid, tg, acc, 4); \\\n"
"    TC_MMA_STEP(As_h2, Bs_h2, wm, wn, gid, tg, acc, 8); \\\n"
"    TC_MMA_STEP(As_h2, Bs_h2, wm, wn, gid, tg, acc, 12); \\\n"
"} while (0)\n"
"\n"
"/* 64x64x32 TC-GEMM NN (128 threads = 4 warps = 6 blocks/SM, float2 interior loads!) */\n"
"__kernel void tc_gemm_nn_fused(\n"
"    __global const float* A,\n"
"    __global const float* params,\n"
"    int off_B, int off_bias,\n"
"    __global float* aux,\n"
"    __global float* C,\n"
"    int mode,\n"
"    int M, int K, int N\n"
") {\n"
"    int tid = tid_x();\n"
"    int warp = tid >> 5;\n"
"    int lane = tid & 31;\n"
"    int gid = lane >> 2;\n"
"    int tg = lane & 3;\n"
"    int wm = (warp >> 1) * 32;\n"
"    int wn = (warp & 1) * 32;\n"
"    int m0 = bid_y() * 64;\n"
"    int n0 = bid_x() * 64;\n"
"\n"
"    __local uint As_h2[64][20];\n"
"    __local uint Bs_h2[64][20];\n"
"\n"
"    float acc[2][4][4];\n"
"    #pragma unroll\n"
"    for (int mi = 0; mi < 2; ++mi)\n"
"        #pragma unroll\n"
"        for (int ni = 0; ni < 4; ++ni)\n"
"            #pragma unroll\n"
"            for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;\n"
"\n"
"    int la_m = tid >> 4, la_kp = tid & 15;\n"
"    int lb_n = tid & 63, lb_kp0 = tid >> 6;\n"
"    int full_m = (m0 + 64 <= M) && ((K & 1) == 0);\n"
"    int full_n = (n0 + 64 <= N);\n"
"\n"
"    for (int kb = 0; kb < K; kb += 32) {\n"
"        int gka = kb + 2 * la_kp;\n"
"        if (full_m && kb + 32 <= K) {\n"
"            __global const float2* A2 = (__global const float2*)A;\n"
"            int k2 = K >> 1, gka2 = gka >> 1;\n"
"            #pragma unroll\n"
"            for (int u = 0; u < 8; ++u) {\n"
"                int gm = m0 + la_m + u * 8;\n"
"                float2 v = A2[gm * k2 + gka2];\n"
"                As_h2[la_m + u * 8][la_kp] = f2h2(v.x, v.y);\n"
"            }\n"
"        } else {\n"
"            #pragma unroll\n"
"            for (int u = 0; u < 8; ++u) {\n"
"                int gm = m0 + la_m + u * 8;\n"
"                float v0 = (gm < M && gka < K) ? A[gm * K + gka] : 0.0f;\n"
"                float v1 = (gm < M && gka + 1 < K) ? A[gm * K + gka + 1] : 0.0f;\n"
"                As_h2[la_m + u * 8][la_kp] = f2h2(v0, v1);\n"
"            }\n"
"        }\n"
"        int gn = n0 + lb_n;\n"
"        if (full_n && kb + 32 <= K) {\n"
"            #pragma unroll\n"
"            for (int u = 0; u < 8; ++u) {\n"
"                int kp = lb_kp0 + u * 2;\n"
"                int gk = kb + 2 * kp;\n"
"                Bs_h2[lb_n][kp] = f2h2(params[off_B + gk * N + gn], params[off_B + (gk + 1) * N + gn]);\n"
"            }\n"
"        } else {\n"
"            #pragma unroll\n"
"            for (int u = 0; u < 8; ++u) {\n"
"                int kp = lb_kp0 + u * 2;\n"
"                int gk = kb + 2 * kp;\n"
"                float v0 = (gk < K && gn < N) ? params[off_B + gk * N + gn] : 0.0f;\n"
"                float v1 = (gk + 1 < K && gn < N) ? params[off_B + (gk + 1) * N + gn] : 0.0f;\n"
"                Bs_h2[lb_n][kp] = f2h2(v0, v1);\n"
"            }\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        TC_MMA_K32(As_h2, Bs_h2, wm, wn, gid, tg, acc);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"\n"
"    #pragma unroll\n"
"    for (int mi = 0; mi < 2; ++mi) {\n"
"        int r0 = m0 + wm + mi * 16 + gid;\n"
"        int r1 = r0 + 8;\n"
"        #pragma unroll\n"
"        for (int ni = 0; ni < 4; ++ni) {\n"
"            int c0 = n0 + wn + ni * 8 + 2 * tg;\n"
"            int c1 = c0 + 1;\n"
"            float b0 = (c0 < N) ? params[off_bias + c0] : 0.0f;\n"
"            float b1 = (c1 < N) ? params[off_bias + c1] : 0.0f;\n"
"            if (r0 < M && c0 < N) {\n"
"                int idx = r0 * N + c0; float v = acc[mi][ni][0] + b0;\n"
"                if (mode == 1) C[idx] = v + aux[idx];\n"
"                else if (mode == 2) { C[idx] = v; aux[idx] = v / (1.0f + exp(-v)); }\n"
"                else C[idx] = v;\n"
"            }\n"
"            if (r0 < M && c1 < N) {\n"
"                int idx = r0 * N + c1; float v = acc[mi][ni][1] + b1;\n"
"                if (mode == 1) C[idx] = v + aux[idx];\n"
"                else if (mode == 2) { C[idx] = v; aux[idx] = v / (1.0f + exp(-v)); }\n"
"                else C[idx] = v;\n"
"            }\n"
"            if (r1 < M && c0 < N) {\n"
"                int idx = r1 * N + c0; float v = acc[mi][ni][2] + b0;\n"
"                if (mode == 1) C[idx] = v + aux[idx];\n"
"                else if (mode == 2) { C[idx] = v; aux[idx] = v / (1.0f + exp(-v)); }\n"
"                else C[idx] = v;\n"
"            }\n"
"            if (r1 < M && c1 < N) {\n"
"                int idx = r1 * N + c1; float v = acc[mi][ni][3] + b1;\n"
"                if (mode == 1) C[idx] = v + aux[idx];\n"
"                else if (mode == 2) { C[idx] = v; aux[idx] = v / (1.0f + exp(-v)); }\n"
"                else C[idx] = v;\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
;

static const char* K_PART_4_TC_BWD =
"/* 64x64x32 TC-GEMM NT (128 threads = 4 warps = 6 blocks/SM, float2 loads, zero stack spill!) */\n"
"__kernel void tc_gemm_nt_fused(\n"
"    __global const float* A,\n"
"    __global const float* params,\n"
"    int off_B,\n"
"    __global const float* aux,\n"
"    __global float* C,\n"
"    int mode,\n"
"    float in_scale,\n"
"    float out_scale,\n"
"    int M, int K, int N\n"
") {\n"
"    int tid = tid_x();\n"
"    int warp = tid >> 5;\n"
"    int lane = tid & 31;\n"
"    int gid = lane >> 2;\n"
"    int tg = lane & 3;\n"
"    int wm = (warp >> 1) * 32;\n"
"    int wn = (warp & 1) * 32;\n"
"    int m0 = bid_y() * 64;\n"
"    int n0 = bid_x() * 64;\n"
"\n"
"    __local uint As_h2[64][20];\n"
"    __local uint Bs_h2[64][20];\n"
"\n"
"    float acc[2][4][4];\n"
"    #pragma unroll\n"
"    for (int mi = 0; mi < 2; ++mi)\n"
"        #pragma unroll\n"
"        for (int ni = 0; ni < 4; ++ni)\n"
"            #pragma unroll\n"
"            for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;\n"
"\n"
"    int lr = tid >> 4, lkp = tid & 15;\n"
"    int full_m = (m0 + 64 <= M) && ((K & 1) == 0);\n"
"    int full_n = (n0 + 64 <= N) && ((K & 1) == 0);\n"
"\n"
"    for (int kb = 0; kb < K; kb += 32) {\n"
"        int gk = kb + 2 * lkp;\n"
"        if (full_m && kb + 32 <= K) {\n"
"            __global const float2* A2 = (__global const float2*)A;\n"
"            int k2 = K >> 1, gk2 = gk >> 1;\n"
"            #pragma unroll\n"
"            for (int u = 0; u < 8; ++u) {\n"
"                int gm = m0 + lr + u * 8;\n"
"                float2 v = A2[gm * k2 + gk2];\n"
"                As_h2[lr + u * 8][lkp] = f2h2(v.x * in_scale, v.y * in_scale);\n"
"            }\n"
"        } else {\n"
"            #pragma unroll\n"
"            for (int u = 0; u < 8; ++u) {\n"
"                int gm = m0 + lr + u * 8;\n"
"                float v0 = (gm < M && gk < K) ? (A[gm * K + gk] * in_scale) : 0.0f;\n"
"                float v1 = (gm < M && gk + 1 < K) ? (A[gm * K + gk + 1] * in_scale) : 0.0f;\n"
"                As_h2[lr + u * 8][lkp] = f2h2(v0, v1);\n"
"            }\n"
"        }\n"
"        if (full_n && kb + 32 <= K && ((off_B & 1) == 0)) {\n"
"            __global const float2* P2 = (__global const float2*)(params + off_B);\n"
"            int k2 = K >> 1, gk2 = gk >> 1;\n"
"            #pragma unroll\n"
"            for (int u = 0; u < 8; ++u) {\n"
"                int gn = n0 + lr + u * 8;\n"
"                float2 v = P2[gn * k2 + gk2];\n"
"                Bs_h2[lr + u * 8][lkp] = f2h2(v.x, v.y);\n"
"            }\n"
"        } else {\n"
"            #pragma unroll\n"
"            for (int u = 0; u < 8; ++u) {\n"
"                int gn = n0 + lr + u * 8;\n"
"                float v0 = (gn < N && gk < K) ? params[off_B + gn * K + gk] : 0.0f;\n"
"                float v1 = (gn < N && gk + 1 < K) ? params[off_B + gn * K + gk + 1] : 0.0f;\n"
"                Bs_h2[lr + u * 8][lkp] = f2h2(v0, v1);\n"
"            }\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        TC_MMA_K32(As_h2, Bs_h2, wm, wn, gid, tg, acc);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"\n"
"    #pragma unroll\n"
"    for (int mi = 0; mi < 2; ++mi) {\n"
"        int r0 = m0 + wm + mi * 16 + gid;\n"
"        int r1 = r0 + 8;\n"
"        #pragma unroll\n"
"        for (int ni = 0; ni < 4; ++ni) {\n"
"            int c0 = n0 + wn + ni * 8 + 2 * tg;\n"
"            int c1 = c0 + 1;\n"
"            if (r0 < M && c0 < N) {\n"
"                int idx = r0 * N + c0; float v = acc[mi][ni][0] * out_scale;\n"
"                if (mode == 1) { float x = aux[idx]; float s = 1.0f/(1.0f+exp(-x)); v *= s*(1.0f+x*(1.0f-s)); }\n"
"                C[idx] = v;\n"
"            }\n"
"            if (r0 < M && c1 < N) {\n"
"                int idx = r0 * N + c1; float v = acc[mi][ni][1] * out_scale;\n"
"                if (mode == 1) { float x = aux[idx]; float s = 1.0f/(1.0f+exp(-x)); v *= s*(1.0f+x*(1.0f-s)); }\n"
"                C[idx] = v;\n"
"            }\n"
"            if (r1 < M && c0 < N) {\n"
"                int idx = r1 * N + c0; float v = acc[mi][ni][2] * out_scale;\n"
"                if (mode == 1) { float x = aux[idx]; float s = 1.0f/(1.0f+exp(-x)); v *= s*(1.0f+x*(1.0f-s)); }\n"
"                C[idx] = v;\n"
"            }\n"
"            if (r1 < M && c1 < N) {\n"
"                int idx = r1 * N + c1; float v = acc[mi][ni][3] * out_scale;\n"
"                if (mode == 1) { float x = aux[idx]; float s = 1.0f/(1.0f+exp(-x)); v *= s*(1.0f+x*(1.0f-s)); }\n"
"                C[idx] = v;\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"__kernel void tc_gemm_tn_splitk_wb(\n"
"    __global const float* A,\n"
"    __global const float* B,\n"
"    __global float* out_buf,\n"
"    __global float* bias_buf,\n"
"    int off_dst, int off_bias,\n"
"    float in_scale_b,\n"
"    float out_scale,\n"
"    int M, int K, int N,\n"
"    int split_k, int k_chunk\n"
") {\n"
"    int tid = tid_x();\n"
"    int warp = tid >> 5;\n"
"    int lane = tid & 31;\n"
"    int gid = lane >> 2;\n"
"    int tg = lane & 3;\n"
"    int wm = (warp >> 1) * 32;\n"
"    int wn = (warp & 1) * 32;\n"
"    int m0 = bid_y() * 64;\n"
"    int n0 = bid_x() * 64;\n"
"    int sp = bid_z();\n"
"    int k_start = sp * k_chunk;\n"
"    int k_end = k_start + k_chunk;\n"
"    if (k_end > K) k_end = K;\n"
"\n"
"    __local uint As_h2[64][20];\n"
"    __local uint Bs_h2[64][20];\n"
"    __local float bsum_s[2][64];\n"
"\n"
"    float acc[2][4][4];\n"
"    #pragma unroll\n"
"    for (int mi = 0; mi < 2; ++mi)\n"
"        #pragma unroll\n"
"        for (int ni = 0; ni < 4; ++ni)\n"
"            #pragma unroll\n"
"            for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;\n"
"\n"
"    int lc = tid & 63, lkp0 = tid >> 6;\n"
"    int gm = m0 + lc;\n"
"    int gn = n0 + lc;\n"
"    float b_col_sum = 0.0f;\n"
"    int full_mn = (m0 + 64 <= M) && (n0 + 64 <= N);\n"
"\n"
"    for (int kb = k_start; kb < k_end; kb += 32) {\n"
"        if (full_mn && kb + 32 <= k_end) {\n"
"            #pragma unroll\n"
"            for (int u = 0; u < 8; ++u) {\n"
"                int kp = lkp0 + u * 2;\n"
"                int gk = kb + 2 * kp;\n"
"                As_h2[lc][kp] = f2h2(A[gk * M + gm], A[(gk + 1) * M + gm]);\n"
"                float b0 = B[gk * N + gn];\n"
"                float b1 = B[(gk + 1) * N + gn];\n"
"                b_col_sum += b0 + b1;\n"
"                Bs_h2[lc][kp] = f2h2(b0 * in_scale_b, b1 * in_scale_b);\n"
"            }\n"
"        } else {\n"
"            #pragma unroll\n"
"            for (int u = 0; u < 8; ++u) {\n"
"                int kp = lkp0 + u * 2;\n"
"                int gk = kb + 2 * kp;\n"
"                float a0 = (gk < k_end && gm < M) ? A[gk * M + gm] : 0.0f;\n"
"                float a1 = (gk + 1 < k_end && gm < M) ? A[(gk + 1) * M + gm] : 0.0f;\n"
"                As_h2[lc][kp] = f2h2(a0, a1);\n"
"                float b0 = (gk < k_end && gn < N) ? B[gk * N + gn] : 0.0f;\n"
"                float b1 = (gk + 1 < k_end && gn < N) ? B[(gk + 1) * N + gn] : 0.0f;\n"
"                b_col_sum += b0 + b1;\n"
"                Bs_h2[lc][kp] = f2h2(b0 * in_scale_b, b1 * in_scale_b);\n"
"            }\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        TC_MMA_K32(As_h2, Bs_h2, wm, wn, gid, tg, acc);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"\n"
"    int base = (split_k == 1) ? off_dst : (sp * M * N);\n"
"    #pragma unroll\n"
"    for (int mi = 0; mi < 2; ++mi) {\n"
"        int r0 = m0 + wm + mi * 16 + gid;\n"
"        int r1 = r0 + 8;\n"
"        #pragma unroll\n"
"        for (int ni = 0; ni < 4; ++ni) {\n"
"            int c0 = n0 + wn + ni * 8 + 2 * tg;\n"
"            int c1 = c0 + 1;\n"
"            if (r0 < M && c0 < N) out_buf[base + r0 * N + c0] = acc[mi][ni][0] * out_scale;\n"
"            if (r0 < M && c1 < N) out_buf[base + r0 * N + c1] = acc[mi][ni][1] * out_scale;\n"
"            if (r1 < M && c0 < N) out_buf[base + r1 * N + c0] = acc[mi][ni][2] * out_scale;\n"
"            if (r1 < M && c1 < N) out_buf[base + r1 * N + c1] = acc[mi][ni][3] * out_scale;\n"
"        }\n"
"    }\n"
"    if (bid_y() == 0) {\n"
"        bsum_s[lkp0][lc] = b_col_sum;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        if (lkp0 == 0 && gn < N) {\n"
"            float tot = bsum_s[0][lc] + bsum_s[1][lc];\n"
"            if (split_k == 1) out_buf[off_bias + gn] = tot;\n"
"            else bias_buf[sp * N + gn] = tot;\n"
"        }\n"
"    }\n"
"}\n"
;

static const char* K_PART_5_FP32_FLASH_ATTN =
"/* ==========================================================================\n"
" * Pure IEEE-754 FP32 Zero-Shuffle FlashAttention (4-query / 4-key SMEM FMA)\n"
" * Eliminates ALL inner-loop warp_sum shuffles -> 100% pure FMA throughput!\n"
" * ========================================================================== */\n"
"\n"
"__kernel void attn_fwd_flash_fp32(\n"
"    __global const float* qkv,\n"
"    __global float* att_out,\n"
"    __global float* lse_out,\n"
"    __global float* probs_dbg,\n"
"    int save_probs,\n"
"    int B, int S, int D, int H, int HD,\n"
"    float scale\n"
") {\n"
"    int tid = tid_x();\n"
"    int warp = tid >> 5;\n"
"    int lane = tid & 31;\n"
"    int q_base = bid_x() * 16;\n"
"    int bh = bid_y();\n"
"    int b = bh / H;\n"
"    int h = bh - b * H;\n"
"    int stride_qkv = 3 * D;\n"
"    int q_off = warp * 4;\n"
"\n"
"    __local float Qs[16][33];\n"
"    __local float Ks[32][33];\n"
"    __local float Vs[32][33];\n"
"    __local float Ps[16][33];\n"
"\n"
"    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;\n"
"    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;\n"
"    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;\n"
"\n"
"    int qp0 = q_base + q_off, qp1 = qp0 + 1, qp2 = qp0 + 2, qp3 = qp0 + 3;\n"
"    for (int qi = 0; qi < 4; ++qi) {\n"
"        int qp = q_base + q_off + qi;\n"
"        Qs[q_off + qi][lane] = (qp < S && lane < HD)\n"
"            ? (qkv[(b * S + qp) * stride_qkv + h * HD + lane] * scale) : 0.0f;\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"    for (int kb = 0; kb < S; kb += 32) {\n"
"        if (kb > q_base + 15) break;\n"
"        for (int r = warp; r < 32; r += 4) {\n"
"            int kp = kb + r;\n"
"            if (kp < S && lane < HD) {\n"
"                int base = (b * S + kp) * stride_qkv + h * HD + lane;\n"
"                Ks[r][lane] = qkv[base + D];\n"
"                Vs[r][lane] = qkv[base + 2 * D];\n"
"            } else {\n"
"                Ks[r][lane] = 0.0f; Vs[r][lane] = 0.0f;\n"
"            }\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"        if (kb <= qp3) {\n"
"            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;\n"
"            #pragma unroll 8\n"
"            for (int d = 0; d < HD; ++d) {\n"
"                float kv = Ks[lane][d];\n"
"                s0 = fma(Qs[q_off + 0][d], kv, s0);\n"
"                s1 = fma(Qs[q_off + 1][d], kv, s1);\n"
"                s2 = fma(Qs[q_off + 2][d], kv, s2);\n"
"                s3 = fma(Qs[q_off + 3][d], kv, s3);\n"
"            }\n"
"            int kp = kb + lane;\n"
"            int v0 = (qp0 < S && kp <= qp0 && kp < S);\n"
"            int v1 = (qp1 < S && kp <= qp1 && kp < S);\n"
"            int v2 = (qp2 < S && kp <= qp2 && kp < S);\n"
"            int v3 = (qp3 < S && kp <= qp3 && kp < S);\n"
"            s0 = v0 ? s0 : -1e30f; s1 = v1 ? s1 : -1e30f;\n"
"            s2 = v2 ? s2 : -1e30f; s3 = v3 ? s3 : -1e30f;\n"
"\n"
"            float mn0 = fmax(m0, warp_max(s0)), mn1 = fmax(m1, warp_max(s1));\n"
"            float mn2 = fmax(m2, warp_max(s2)), mn3 = fmax(m3, warp_max(s3));\n"
"            float p0 = v0 ? exp(s0 - mn0) : 0.0f, p1 = v1 ? exp(s1 - mn1) : 0.0f;\n"
"            float p2 = v2 ? exp(s2 - mn2) : 0.0f, p3 = v3 ? exp(s3 - mn3) : 0.0f;\n"
"            float lt0 = warp_sum(p0), lt1 = warp_sum(p1);\n"
"            float lt2 = warp_sum(p2), lt3 = warp_sum(p3);\n"
"            float a0 = (m0 > -1e29f) ? exp(m0 - mn0) : 0.0f;\n"
"            float a1 = (m1 > -1e29f) ? exp(m1 - mn1) : 0.0f;\n"
"            float a2 = (m2 > -1e29f) ? exp(m2 - mn2) : 0.0f;\n"
"            float a3 = (m3 > -1e29f) ? exp(m3 - mn3) : 0.0f;\n"
"            o0 *= a0; o1 *= a1; o2 *= a2; o3 *= a3;\n"
"            l0 = l0 * a0 + lt0; l1 = l1 * a1 + lt1;\n"
"            l2 = l2 * a2 + lt2; l3 = l3 * a3 + lt3;\n"
"            m0 = mn0; m1 = mn1; m2 = mn2; m3 = mn3;\n"
"\n"
"            Ps[q_off + 0][lane] = p0; Ps[q_off + 1][lane] = p1;\n"
"            Ps[q_off + 2][lane] = p2; Ps[q_off + 3][lane] = p3;\n"
"            warp_sync();\n"
"\n"
"            int klim = qp3 - kb + 1;\n"
"            if (klim > S - kb) klim = S - kb;\n"
"            if (klim > 32) klim = 32;\n"
"            for (int r = 0; r < klim; ++r) {\n"
"                float vv = Vs[r][lane];\n"
"                o0 = fma(Ps[q_off + 0][r], vv, o0);\n"
"                o1 = fma(Ps[q_off + 1][r], vv, o1);\n"
"                o2 = fma(Ps[q_off + 2][r], vv, o2);\n"
"                o3 = fma(Ps[q_off + 3][r], vv, o3);\n"
"            }\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"\n"
"    float os[4] = {o0, o1, o2, o3};\n"
"    float ms[4] = {m0, m1, m2, m3};\n"
"    float ls[4] = {l0, l1, l2, l3};\n"
"    float lse_f[4];\n"
"    for (int qi = 0; qi < 4; ++qi) {\n"
"        int qp = q_base + q_off + qi;\n"
"        lse_f[qi] = ms[qi] + log(ls[qi]);\n"
"        if (qp < S) {\n"
"            if (lane < HD) att_out[(b * S + qp) * D + h * HD + lane] = os[qi] / ls[qi];\n"
"            if (lane == 0) lse_out[bh * S + qp] = lse_f[qi];\n"
"        }\n"
"    }\n"
"\n"
"    if (save_probs) {\n"
"        for (int qi = 0; qi < 4; ++qi) {\n"
"            int qp = q_base + q_off + qi;\n"
"            if (qp >= S) continue;\n"
"            int row_base = (bh * S + qp) * S;\n"
"            for (int k = 0; k < S; ++k) {\n"
"                float kv = (lane < HD) ? qkv[(b * S + k) * stride_qkv + D + h * HD + lane] : 0.0f;\n"
"                float sc = warp_sum(Qs[q_off + qi][lane] * kv);\n"
"                if (lane == 0) probs_dbg[row_base + k] = (k <= qp) ? exp(sc - lse_f[qi]) : 0.0f;\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"__kernel void attn_bwd_dq_flash_fp32(\n"
"    __global const float* qkv,\n"
"    __global const float* att_out,\n"
"    __global const float* d_att_out,\n"
"    __global const float* lse_buf,\n"
"    __global float* D_buf,\n"
"    __global float* d_qkv,\n"
"    int B, int S, int D, int H, int HD,\n"
"    float scale\n"
") {\n"
"    int tid = tid_x();\n"
"    int warp = tid >> 5;\n"
"    int lane = tid & 31;\n"
"    int q_base = bid_x() * 16;\n"
"    int bh = bid_y();\n"
"    int b = bh / H;\n"
"    int h = bh - b * H;\n"
"    int stride_qkv = 3 * D;\n"
"    int q_off = warp * 4;\n"
"\n"
"    __local float Qs[16][33];\n"
"    __local float dOs[16][33];\n"
"    __local float Ks[32][33];\n"
"    __local float Vs[32][33];\n"
"    __local float dSs[16][33];\n"
"\n"
"    float lse_r[4], D_r[4];\n"
"    int qp0 = q_base + q_off, qp1 = qp0 + 1, qp2 = qp0 + 2, qp3 = qp0 + 3;\n"
"    for (int qi = 0; qi < 4; ++qi) {\n"
"        int qp = q_base + q_off + qi;\n"
"        float ov = 0.0f, dov = 0.0f;\n"
"        if (qp < S && lane < HD) {\n"
"            Qs[q_off + qi][lane] = qkv[(b * S + qp) * stride_qkv + h * HD + lane] * scale;\n"
"            int r_o = (b * S + qp) * D + h * HD + lane;\n"
"            ov = att_out[r_o]; dov = d_att_out[r_o];\n"
"            dOs[q_off + qi][lane] = dov;\n"
"        } else {\n"
"            Qs[q_off + qi][lane] = 0.0f; dOs[q_off + qi][lane] = 0.0f;\n"
"        }\n"
"        lse_r[qi] = (qp < S) ? lse_buf[bh * S + qp] : 0.0f;\n"
"        D_r[qi] = warp_sum(ov * dov);\n"
"        if (qp < S && lane == 0) D_buf[bh * S + qp] = D_r[qi];\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"    float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;\n"
"    for (int kb = 0; kb < S; kb += 32) {\n"
"        if (kb > q_base + 15) break;\n"
"        for (int r = warp; r < 32; r += 4) {\n"
"            int kp = kb + r;\n"
"            if (kp < S && lane < HD) {\n"
"                int base = (b * S + kp) * stride_qkv + h * HD + lane;\n"
"                Ks[r][lane] = qkv[base + D];\n"
"                Vs[r][lane] = qkv[base + 2 * D];\n"
"            } else {\n"
"                Ks[r][lane] = 0.0f; Vs[r][lane] = 0.0f;\n"
"            }\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"        if (kb <= qp3) {\n"
"            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;\n"
"            float dp0 = 0.0f, dp1 = 0.0f, dp2 = 0.0f, dp3 = 0.0f;\n"
"            #pragma unroll 8\n"
"            for (int d = 0; d < HD; ++d) {\n"
"                float kv = Ks[lane][d];\n"
"                float vv = Vs[lane][d];\n"
"                s0 = fma(Qs[q_off + 0][d], kv, s0); dp0 = fma(dOs[q_off + 0][d], vv, dp0);\n"
"                s1 = fma(Qs[q_off + 1][d], kv, s1); dp1 = fma(dOs[q_off + 1][d], vv, dp1);\n"
"                s2 = fma(Qs[q_off + 2][d], kv, s2); dp2 = fma(dOs[q_off + 2][d], vv, dp2);\n"
"                s3 = fma(Qs[q_off + 3][d], kv, s3); dp3 = fma(dOs[q_off + 3][d], vv, dp3);\n"
"            }\n"
"            int kp = kb + lane;\n"
"            dSs[q_off + 0][lane] = (qp0 < S && kp <= qp0 && kp < S) ? (exp(s0 - lse_r[0]) * (dp0 - D_r[0]) * scale) : 0.0f;\n"
"            dSs[q_off + 1][lane] = (qp1 < S && kp <= qp1 && kp < S) ? (exp(s1 - lse_r[1]) * (dp1 - D_r[1]) * scale) : 0.0f;\n"
"            dSs[q_off + 2][lane] = (qp2 < S && kp <= qp2 && kp < S) ? (exp(s2 - lse_r[2]) * (dp2 - D_r[2]) * scale) : 0.0f;\n"
"            dSs[q_off + 3][lane] = (qp3 < S && kp <= qp3 && kp < S) ? (exp(s3 - lse_r[3]) * (dp3 - D_r[3]) * scale) : 0.0f;\n"
"            warp_sync();\n"
"\n"
"            int klim = qp3 - kb + 1;\n"
"            if (klim > S - kb) klim = S - kb;\n"
"            if (klim > 32) klim = 32;\n"
"            for (int r = 0; r < klim; ++r) {\n"
"                float kv = Ks[r][lane];\n"
"                dq0 = fma(dSs[q_off + 0][r], kv, dq0);\n"
"                dq1 = fma(dSs[q_off + 1][r], kv, dq1);\n"
"                dq2 = fma(dSs[q_off + 2][r], kv, dq2);\n"
"                dq3 = fma(dSs[q_off + 3][r], kv, dq3);\n"
"            }\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"\n"
"    float dqs[4] = {dq0, dq1, dq2, dq3};\n"
"    for (int qi = 0; qi < 4; ++qi) {\n"
"        int qp = q_base + q_off + qi;\n"
"        if (qp < S && lane < HD) d_qkv[(b * S + qp) * stride_qkv + h * HD + lane] = dqs[qi];\n"
"    }\n"
"}\n"
"\n"
"__kernel void attn_bwd_dkv_flash_fp32(\n"
"    __global const float* qkv,\n"
"    __global const float* d_att_out,\n"
"    __global const float* lse_buf,\n"
"    __global const float* D_buf,\n"
"    __global float* d_qkv,\n"
"    int B, int S, int D, int H, int HD,\n"
"    float scale\n"
") {\n"
"    int tid = tid_x();\n"
"    int warp = tid >> 5;\n"
"    int lane = tid & 31;\n"
"    int k_base = bid_x() * 16;\n"
"    int bh = bid_y();\n"
"    int b = bh / H;\n"
"    int h = bh - b * H;\n"
"    int stride_qkv = 3 * D;\n"
"    int k_off = warp * 4;\n"
"\n"
"    __local float Ks[16][33];\n"
"    __local float Vs[16][33];\n"
"    __local float Qs[32][33];\n"
"    __local float dOs[32][33];\n"
"    __local float Ps[16][33];\n"
"    __local float dSs[16][33];\n"
"    __local float lse_s[32];\n"
"    __local float D_s[32];\n"
"\n"
"    int kp0 = k_base + k_off, kp1 = kp0 + 1, kp2 = kp0 + 2, kp3 = kp0 + 3;\n"
"    for (int ki = 0; ki < 4; ++ki) {\n"
"        int kp = k_base + k_off + ki;\n"
"        if (kp < S && lane < HD) {\n"
"            int base = (b * S + kp) * stride_qkv + h * HD + lane;\n"
"            Ks[k_off + ki][lane] = qkv[base + D] * scale;\n"
"            Vs[k_off + ki][lane] = qkv[base + 2 * D];\n"
"        } else {\n"
"            Ks[k_off + ki][lane] = 0.0f; Vs[k_off + ki][lane] = 0.0f;\n"
"        }\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"    float dk0 = 0.0f, dk1 = 0.0f, dk2 = 0.0f, dk3 = 0.0f;\n"
"    float dv0 = 0.0f, dv1 = 0.0f, dv2 = 0.0f, dv3 = 0.0f;\n"
"\n"
"    for (int qb = k_base; qb < S; qb += 32) {\n"
"        for (int r = warp; r < 32; r += 4) {\n"
"            int qp = qb + r;\n"
"            if (qp < S && lane < HD) {\n"
"                Qs[r][lane]  = qkv[(b * S + qp) * stride_qkv + h * HD + lane];\n"
"                dOs[r][lane] = d_att_out[(b * S + qp) * D + h * HD + lane];\n"
"            } else {\n"
"                Qs[r][lane] = 0.0f; dOs[r][lane] = 0.0f;\n"
"            }\n"
"            if (lane == 0) {\n"
"                lse_s[r] = (qp < S) ? lse_buf[bh * S + qp] : 0.0f;\n"
"                D_s[r]   = (qp < S) ? D_buf[bh * S + qp] : 0.0f;\n"
"            }\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"        if (qb + 31 >= kp0) {\n"
"            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;\n"
"            float dp0 = 0.0f, dp1 = 0.0f, dp2 = 0.0f, dp3 = 0.0f;\n"
"            #pragma unroll 8\n"
"            for (int d = 0; d < HD; ++d) {\n"
"                float qv = Qs[lane][d];\n"
"                float dov = dOs[lane][d];\n"
"                s0 = fma(Ks[k_off + 0][d], qv, s0); dp0 = fma(Vs[k_off + 0][d], dov, dp0);\n"
"                s1 = fma(Ks[k_off + 1][d], qv, s1); dp1 = fma(Vs[k_off + 1][d], dov, dp1);\n"
"                s2 = fma(Ks[k_off + 2][d], qv, s2); dp2 = fma(Vs[k_off + 2][d], dov, dp2);\n"
"                s3 = fma(Ks[k_off + 3][d], qv, s3); dp3 = fma(Vs[k_off + 3][d], dov, dp3);\n"
"            }\n"
"            int qp = qb + lane;\n"
"            float lse_q = lse_s[lane], D_q = D_s[lane];\n"
"            float p0 = (kp0 < S && qp >= kp0 && qp < S) ? exp(s0 - lse_q) : 0.0f;\n"
"            float p1 = (kp1 < S && qp >= kp1 && qp < S) ? exp(s1 - lse_q) : 0.0f;\n"
"            float p2 = (kp2 < S && qp >= kp2 && qp < S) ? exp(s2 - lse_q) : 0.0f;\n"
"            float p3 = (kp3 < S && qp >= kp3 && qp < S) ? exp(s3 - lse_q) : 0.0f;\n"
"            Ps[k_off + 0][lane] = p0; dSs[k_off + 0][lane] = p0 * (dp0 - D_q) * scale;\n"
"            Ps[k_off + 1][lane] = p1; dSs[k_off + 1][lane] = p1 * (dp1 - D_q) * scale;\n"
"            Ps[k_off + 2][lane] = p2; dSs[k_off + 2][lane] = p2 * (dp2 - D_q) * scale;\n"
"            Ps[k_off + 3][lane] = p3; dSs[k_off + 3][lane] = p3 * (dp3 - D_q) * scale;\n"
"            warp_sync();\n"
"\n"
"            int r_start = kp0 - qb;\n"
"            if (r_start < 0) r_start = 0;\n"
"            int r_end = S - qb;\n"
"            if (r_end > 32) r_end = 32;\n"
"            for (int r = r_start; r < r_end; ++r) {\n"
"                float qv = Qs[r][lane];\n"
"                float dov = dOs[r][lane];\n"
"                dv0 = fma(Ps[k_off + 0][r],  dov, dv0); dk0 = fma(dSs[k_off + 0][r], qv, dk0);\n"
"                dv1 = fma(Ps[k_off + 1][r],  dov, dv1); dk1 = fma(dSs[k_off + 1][r], qv, dk1);\n"
"                dv2 = fma(Ps[k_off + 2][r],  dov, dv2); dk2 = fma(dSs[k_off + 2][r], qv, dk2);\n"
"                dv3 = fma(Ps[k_off + 3][r],  dov, dv3); dk3 = fma(dSs[k_off + 3][r], qv, dk3);\n"
"            }\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"\n"
"    float dks[4] = {dk0, dk1, dk2, dk3};\n"
"    float dvs[4] = {dv0, dv1, dv2, dv3};\n"
"    for (int ki = 0; ki < 4; ++ki) {\n"
"        int kp = k_base + k_off + ki;\n"
"        if (kp < S && lane < HD) {\n"
"            int base = (b * S + kp) * stride_qkv + h * HD + lane;\n"
"            d_qkv[base + D]     = dks[ki];\n"
"            d_qkv[base + 2 * D] = dvs[ki];\n"
"        }\n"
"    }\n"
"}\n"
;

static const char* K_PART_6_TC_FLASH_FWD_DQ =
"/* ==========================================================================\n"
" * Turing SM 7.5 Tensor Core FlashAttention-2 (HD <= 32, mma.sync.m16n8k8)\n"
" * 4 warps = 128 threads, 64 queries/block (16/warp), BK=32 keys/tile\n"
" * Register-resident P/dS -> ZERO SMEM roundtrip for softmax probabilities!\n"
" * ========================================================================== */\n"
"\n"
"#define TC_ATTN_MMA_STEP(a0, a1, B_h2, gid, tg, out4, ks) do { \\\n"
"    int kp = (ks) * 4 + tg; \\\n"
"    uint b0 = B_h2[0  + gid][kp], b1 = B_h2[8  + gid][kp]; \\\n"
"    uint b2 = B_h2[16 + gid][kp], b3 = B_h2[24 + gid][kp]; \\\n"
"    asm volatile(\"mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\" \\\n"
"        : \"+f\"(out4[0][0]), \"+f\"(out4[0][1]), \"+f\"(out4[0][2]), \"+f\"(out4[0][3]) : \"r\"(a0[ks]), \"r\"(a1[ks]), \"r\"(b0)); \\\n"
"    asm volatile(\"mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\" \\\n"
"        : \"+f\"(out4[1][0]), \"+f\"(out4[1][1]), \"+f\"(out4[1][2]), \"+f\"(out4[1][3]) : \"r\"(a0[ks]), \"r\"(a1[ks]), \"r\"(b1)); \\\n"
"    asm volatile(\"mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\" \\\n"
"        : \"+f\"(out4[2][0]), \"+f\"(out4[2][1]), \"+f\"(out4[2][2]), \"+f\"(out4[2][3]) : \"r\"(a0[ks]), \"r\"(a1[ks]), \"r\"(b2)); \\\n"
"    asm volatile(\"mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\" \\\n"
"        : \"+f\"(out4[3][0]), \"+f\"(out4[3][1]), \"+f\"(out4[3][2]), \"+f\"(out4[3][3]) : \"r\"(a0[ks]), \"r\"(a1[ks]), \"r\"(b3)); \\\n"
"} while (0)\n"
"\n"
"#define TC_ATTN_MMA_16x32(a0, a1, B_h2, gid, tg, out4) do { \\\n"
"    TC_ATTN_MMA_STEP(a0, a1, B_h2, gid, tg, out4, 0); \\\n"
"    TC_ATTN_MMA_STEP(a0, a1, B_h2, gid, tg, out4, 1); \\\n"
"    TC_ATTN_MMA_STEP(a0, a1, B_h2, gid, tg, out4, 2); \\\n"
"    TC_ATTN_MMA_STEP(a0, a1, B_h2, gid, tg, out4, 3); \\\n"
"} while (0)\n"
"\n"
"__kernel void tc_attn_fwd_flash(\n"
"    __global const float* qkv,\n"
"    __global float* att_out,\n"
"    __global float* lse_out,\n"
"    __global float* probs_dbg,\n"
"    int save_probs,\n"
"    int B, int S, int D, int H, int HD,\n"
"    float scale\n"
") {\n"
"    int tid = tid_x();\n"
"    int warp = tid >> 5;\n"
"    int lane = tid & 31;\n"
"    int gid = lane >> 2;\n"
"    int tg = lane & 3;\n"
"    int q_base = bid_x() * 64;\n"
"    int q_w = q_base + warp * 16;\n"
"    int bh = bid_y();\n"
"    int b = bh / H;\n"
"    int h = bh - b * H;\n"
"    int stride_qkv = 3 * D;\n"
"\n"
"    __local float Kf[32][33];\n"
"    __local float Vf[32][33];\n"
"    __local uint Ks_h2[32][20];\n"
"    __local uint Vs_t_h2[32][20];\n"
"\n"
"    int r0 = q_w + gid;\n"
"    int r1 = r0 + 8;\n"
"    uint q_a0[4], q_a1[4];\n"
"    #pragma unroll\n"
"    for (int ks = 0; ks < 4; ++ks) {\n"
"        int d0 = ks * 8 + 2 * tg;\n"
"        int d1 = d0 + 1;\n"
"        float q00 = (r0 < S && d0 < HD) ? (qkv[(b * S + r0) * stride_qkv + h * HD + d0] * scale) : 0.0f;\n"
"        float q01 = (r0 < S && d1 < HD) ? (qkv[(b * S + r0) * stride_qkv + h * HD + d1] * scale) : 0.0f;\n"
"        float q10 = (r1 < S && d0 < HD) ? (qkv[(b * S + r1) * stride_qkv + h * HD + d0] * scale) : 0.0f;\n"
"        float q11 = (r1 < S && d1 < HD) ? (qkv[(b * S + r1) * stride_qkv + h * HD + d1] * scale) : 0.0f;\n"
"        q_a0[ks] = f2h2(q00, q01);\n"
"        q_a1[ks] = f2h2(q10, q11);\n"
"    }\n"
"\n"
"    float o_acc[4][4];\n"
"    #pragma unroll\n"
"    for (int ni = 0; ni < 4; ++ni)\n"
"        #pragma unroll\n"
"        for (int q = 0; q < 4; ++q) o_acc[ni][q] = 0.0f;\n"
"    float m0 = -1e30f, m1 = -1e30f;\n"
"    float l0 = 0.0f, l1 = 0.0f;\n"
"\n"
"    for (int kb = 0; kb < S; kb += 32) {\n"
"        if (kb > q_base + 63) break;\n"
"        for (int r = warp; r < 32; r += 4) {\n"
"            int kp = kb + r;\n"
"            if (kp < S && lane < HD) {\n"
"                int base = (b * S + kp) * stride_qkv + h * HD + lane;\n"
"                Kf[r][lane] = qkv[base + D];\n"
"                Vf[r][lane] = qkv[base + 2 * D];\n"
"            } else {\n"
"                Kf[r][lane] = 0.0f; Vf[r][lane] = 0.0f;\n"
"            }\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        /* Pack Ks_h2[k][kp] along d, and Vs_t_h2[d][kp] along k */\n"
"        for (int r = warp; r < 32; r += 4) {\n"
"            if (lane < 16) {\n"
"                Ks_h2[r][lane]   = f2h2(Kf[r][2 * lane],     Kf[r][2 * lane + 1]);\n"
"                Vs_t_h2[r][lane] = f2h2(Vf[2 * lane][r],     Vf[2 * lane + 1][r]);\n"
"            }\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"        if (kb <= q_w + 15) {\n"
"            float s_acc[4][4];\n"
"            #pragma unroll\n"
"            for (int ni = 0; ni < 4; ++ni)\n"
"                #pragma unroll\n"
"                for (int q = 0; q < 4; ++q) s_acc[ni][q] = 0.0f;\n"
"            TC_ATTN_MMA_16x32(q_a0, q_a1, Ks_h2, gid, tg, s_acc);\n"
"\n"
"            float rm0 = -1e30f, rm1 = -1e30f;\n"
"            #pragma unroll\n"
"            for (int ni = 0; ni < 4; ++ni) {\n"
"                int k0 = kb + ni * 8 + 2 * tg;\n"
"                int k1 = k0 + 1;\n"
"                if (!(r0 < S && k0 <= r0 && k0 < S)) s_acc[ni][0] = -1e30f;\n"
"                if (!(r0 < S && k1 <= r0 && k1 < S)) s_acc[ni][1] = -1e30f;\n"
"                if (!(r1 < S && k0 <= r1 && k0 < S)) s_acc[ni][2] = -1e30f;\n"
"                if (!(r1 < S && k1 <= r1 && k1 < S)) s_acc[ni][3] = -1e30f;\n"
"                rm0 = fmax(rm0, fmax(s_acc[ni][0], s_acc[ni][1]));\n"
"                rm1 = fmax(rm1, fmax(s_acc[ni][2], s_acc[ni][3]));\n"
"            }\n"
"            float m0_new = fmax(m0, quad_max(rm0));\n"
"            float m1_new = fmax(m1, quad_max(rm1));\n"
"            float ls0 = 0.0f, ls1 = 0.0f;\n"
"            uint p_a0[4], p_a1[4];\n"
"            #pragma unroll\n"
"            for (int ni = 0; ni < 4; ++ni) {\n"
"                int k0 = kb + ni * 8 + 2 * tg;\n"
"                int k1 = k0 + 1;\n"
"                float p00 = (r0 < S && k0 <= r0 && k0 < S) ? exp(s_acc[ni][0] - m0_new) : 0.0f;\n"
"                float p01 = (r0 < S && k1 <= r0 && k1 < S) ? exp(s_acc[ni][1] - m0_new) : 0.0f;\n"
"                float p10 = (r1 < S && k0 <= r1 && k0 < S) ? exp(s_acc[ni][2] - m1_new) : 0.0f;\n"
"                float p11 = (r1 < S && k1 <= r1 && k1 < S) ? exp(s_acc[ni][3] - m1_new) : 0.0f;\n"
"                ls0 += p00 + p01; ls1 += p10 + p11;\n"
"                p_a0[ni] = f2h2(p00, p01);\n"
"                p_a1[ni] = f2h2(p10, p11);\n"
"            }\n"
"            float a0 = (m0 > -1e29f) ? exp(m0 - m0_new) : 0.0f;\n"
"            float a1 = (m1 > -1e29f) ? exp(m1 - m1_new) : 0.0f;\n"
"            #pragma unroll\n"
"            for (int ni = 0; ni < 4; ++ni) {\n"
"                o_acc[ni][0] *= a0; o_acc[ni][1] *= a0;\n"
"                o_acc[ni][2] *= a1; o_acc[ni][3] *= a1;\n"
"            }\n"
"            l0 = l0 * a0 + quad_sum(ls0);\n"
"            l1 = l1 * a1 + quad_sum(ls1);\n"
"            m0 = m0_new; m1 = m1_new;\n"
"\n"
"            TC_ATTN_MMA_16x32(p_a0, p_a1, Vs_t_h2, gid, tg, o_acc);\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"\n"
"    float inv_l0 = (r0 < S) ? (1.0f / l0) : 0.0f;\n"
"    float inv_l1 = (r1 < S) ? (1.0f / l1) : 0.0f;\n"
"    float lse0 = (r0 < S) ? (m0 + log(l0)) : 0.0f;\n"
"    float lse1 = (r1 < S) ? (m1 + log(l1)) : 0.0f;\n"
"    #pragma unroll\n"
"    for (int ni = 0; ni < 4; ++ni) {\n"
"        int d0 = ni * 8 + 2 * tg;\n"
"        int d1 = d0 + 1;\n"
"        if (r0 < S && d0 < HD) att_out[(b * S + r0) * D + h * HD + d0] = o_acc[ni][0] * inv_l0;\n"
"        if (r0 < S && d1 < HD) att_out[(b * S + r0) * D + h * HD + d1] = o_acc[ni][1] * inv_l0;\n"
"        if (r1 < S && d0 < HD) att_out[(b * S + r1) * D + h * HD + d0] = o_acc[ni][2] * inv_l1;\n"
"        if (r1 < S && d1 < HD) att_out[(b * S + r1) * D + h * HD + d1] = o_acc[ni][3] * inv_l1;\n"
"    }\n"
"    if (tg == 0) {\n"
"        if (r0 < S) lse_out[bh * S + r0] = lse0;\n"
"        if (r1 < S) lse_out[bh * S + r1] = lse1;\n"
"    }\n"
"\n"
"    if (save_probs) {\n"
"        for (int k = 0; k < S; ++k) {\n"
"            float s0 = 0.0f, s1 = 0.0f;\n"
"            for (int d = tg; d < HD; d += 4) {\n"
"                float kv = qkv[(b * S + k) * stride_qkv + D + h * HD + d];\n"
"                if (r0 < S) s0 = fma(qkv[(b * S + r0) * stride_qkv + h * HD + d] * scale, kv, s0);\n"
"                if (r1 < S) s1 = fma(qkv[(b * S + r1) * stride_qkv + h * HD + d] * scale, kv, s1);\n"
"            }\n"
"            s0 = quad_sum(s0); s1 = quad_sum(s1);\n"
"            if (tg == 0) {\n"
"                if (r0 < S) probs_dbg[(bh * S + r0) * S + k] = (k <= r0) ? exp(s0 - lse0) : 0.0f;\n"
"                if (r1 < S) probs_dbg[(bh * S + r1) * S + k] = (k <= r1) ? exp(s1 - lse1) : 0.0f;\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"__kernel void tc_attn_bwd_dq_flash(\n"
"    __global const float* qkv,\n"
"    __global const float* att_out,\n"
"    __global const float* d_att_out,\n"
"    __global const float* lse_buf,\n"
"    __global float* D_buf,\n"
"    __global float* d_qkv,\n"
"    float in_scale, float out_scale,\n"
"    int B, int S, int D, int H, int HD,\n"
"    float scale\n"
") {\n"
"    int tid = tid_x();\n"
"    int warp = tid >> 5;\n"
"    int lane = tid & 31;\n"
"    int gid = lane >> 2;\n"
"    int tg = lane & 3;\n"
"    int q_base = bid_x() * 64;\n"
"    int q_w = q_base + warp * 16;\n"
"    int bh = bid_y();\n"
"    int b = bh / H;\n"
"    int h = bh - b * H;\n"
"    int stride_qkv = 3 * D;\n"
"\n"
"    __local float Kf[32][33];\n"
"    __local float Vf[32][33];\n"
"    __local uint Ks_h2[32][20];\n"
"    __local uint Vs_h2[32][20];\n"
"    __local uint Ks_t_h2[32][20];\n"
"\n"
"    int r0 = q_w + gid;\n"
"    int r1 = r0 + 8;\n"
"    uint q_a0[4], q_a1[4], do_a0[4], do_a1[4];\n"
"    float ddot0 = 0.0f, ddot1 = 0.0f;\n"
"    #pragma unroll\n"
"    for (int ks = 0; ks < 4; ++ks) {\n"
"        int d0 = ks * 8 + 2 * tg;\n"
"        int d1 = d0 + 1;\n"
"        float q00 = 0.0f, q01 = 0.0f, q10 = 0.0f, q11 = 0.0f;\n"
"        float do00 = 0.0f, do01 = 0.0f, do10 = 0.0f, do11 = 0.0f;\n"
"        if (r0 < S) {\n"
"            int bq = (b * S + r0) * stride_qkv + h * HD;\n"
"            int bo = (b * S + r0) * D + h * HD;\n"
"            if (d0 < HD) { q00 = qkv[bq + d0] * scale; float dv = d_att_out[bo + d0]; ddot0 = fma(att_out[bo + d0], dv, ddot0); do00 = dv * in_scale; }\n"
"            if (d1 < HD) { q01 = qkv[bq + d1] * scale; float dv = d_att_out[bo + d1]; ddot0 = fma(att_out[bo + d1], dv, ddot0); do01 = dv * in_scale; }\n"
"        }\n"
"        if (r1 < S) {\n"
"            int bq = (b * S + r1) * stride_qkv + h * HD;\n"
"            int bo = (b * S + r1) * D + h * HD;\n"
"            if (d0 < HD) { q10 = qkv[bq + d0] * scale; float dv = d_att_out[bo + d0]; ddot1 = fma(att_out[bo + d0], dv, ddot1); do10 = dv * in_scale; }\n"
"            if (d1 < HD) { q11 = qkv[bq + d1] * scale; float dv = d_att_out[bo + d1]; ddot1 = fma(att_out[bo + d1], dv, ddot1); do11 = dv * in_scale; }\n"
"        }\n"
"        q_a0[ks] = f2h2(q00, q01); q_a1[ks] = f2h2(q10, q11);\n"
"        do_a0[ks] = f2h2(do00, do01); do_a1[ks] = f2h2(do10, do11);\n"
"    }\n"
"    float D0 = quad_sum(ddot0), D1 = quad_sum(ddot1);\n"
"    float lse0 = (r0 < S) ? lse_buf[bh * S + r0] : 0.0f;\n"
"    float lse1 = (r1 < S) ? lse_buf[bh * S + r1] : 0.0f;\n"
"    if (tg == 0) {\n"
"        if (r0 < S) D_buf[bh * S + r0] = D0;\n"
"        if (r1 < S) D_buf[bh * S + r1] = D1;\n"
"    }\n"
"    float D0_s = D0 * in_scale, D1_s = D1 * in_scale;\n"
"\n"
"    float dq_acc[4][4];\n"
"    #pragma unroll\n"
"    for (int ni = 0; ni < 4; ++ni)\n"
"        #pragma unroll\n"
"        for (int q = 0; q < 4; ++q) dq_acc[ni][q] = 0.0f;\n"
"\n"
"    for (int kb = 0; kb < S; kb += 32) {\n"
"        if (kb > q_base + 63) break;\n"
"        for (int r = warp; r < 32; r += 4) {\n"
"            int kp = kb + r;\n"
"            if (kp < S && lane < HD) {\n"
"                int base = (b * S + kp) * stride_qkv + h * HD + lane;\n"
"                Kf[r][lane] = qkv[base + D];\n"
"                Vf[r][lane] = qkv[base + 2 * D];\n"
"            } else {\n"
"                Kf[r][lane] = 0.0f; Vf[r][lane] = 0.0f;\n"
"            }\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        for (int r = warp; r < 32; r += 4) {\n"
"            if (lane < 16) {\n"
"                Ks_h2[r][lane]   = f2h2(Kf[r][2 * lane],     Kf[r][2 * lane + 1]);\n"
"                Vs_h2[r][lane]   = f2h2(Vf[r][2 * lane],     Vf[r][2 * lane + 1]);\n"
"                Ks_t_h2[r][lane] = f2h2(Kf[2 * lane][r],     Kf[2 * lane + 1][r]);\n"
"            }\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"        if (kb <= q_w + 15) {\n"
"            float s_acc[4][4], dp_acc[4][4];\n"
"            #pragma unroll\n"
"            for (int ni = 0; ni < 4; ++ni)\n"
"                #pragma unroll\n"
"                for (int q = 0; q < 4; ++q) { s_acc[ni][q] = 0.0f; dp_acc[ni][q] = 0.0f; }\n"
"            TC_ATTN_MMA_16x32(q_a0,  q_a1,  Ks_h2, gid, tg, s_acc);\n"
"            TC_ATTN_MMA_16x32(do_a0, do_a1, Vs_h2, gid, tg, dp_acc);\n"
"\n"
"            uint ds_a0[4], ds_a1[4];\n"
"            #pragma unroll\n"
"            for (int ni = 0; ni < 4; ++ni) {\n"
"                int k0 = kb + ni * 8 + 2 * tg;\n"
"                int k1 = k0 + 1;\n"
"                float ds00 = (r0 < S && k0 <= r0 && k0 < S) ? (exp(s_acc[ni][0] - lse0) * (dp_acc[ni][0] - D0_s) * scale) : 0.0f;\n"
"                float ds01 = (r0 < S && k1 <= r0 && k1 < S) ? (exp(s_acc[ni][1] - lse0) * (dp_acc[ni][1] - D0_s) * scale) : 0.0f;\n"
"                float ds10 = (r1 < S && k0 <= r1 && k0 < S) ? (exp(s_acc[ni][2] - lse1) * (dp_acc[ni][2] - D1_s) * scale) : 0.0f;\n"
"                float ds11 = (r1 < S && k1 <= r1 && k1 < S) ? (exp(s_acc[ni][3] - lse1) * (dp_acc[ni][3] - D1_s) * scale) : 0.0f;\n"
"                ds_a0[ni] = f2h2(ds00, ds01);\n"
"                ds_a1[ni] = f2h2(ds10, ds11);\n"
"            }\n"
"            TC_ATTN_MMA_16x32(ds_a0, ds_a1, Ks_t_h2, gid, tg, dq_acc);\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"\n"
"    #pragma unroll\n"
"    for (int ni = 0; ni < 4; ++ni) {\n"
"        int d0 = ni * 8 + 2 * tg;\n"
"        int d1 = d0 + 1;\n"
"        if (r0 < S && d0 < HD) d_qkv[(b * S + r0) * stride_qkv + h * HD + d0] = dq_acc[ni][0] * out_scale;\n"
"        if (r0 < S && d1 < HD) d_qkv[(b * S + r0) * stride_qkv + h * HD + d1] = dq_acc[ni][1] * out_scale;\n"
"        if (r1 < S && d0 < HD) d_qkv[(b * S + r1) * stride_qkv + h * HD + d0] = dq_acc[ni][2] * out_scale;\n"
"        if (r1 < S && d1 < HD) d_qkv[(b * S + r1) * stride_qkv + h * HD + d1] = dq_acc[ni][3] * out_scale;\n"
"    }\n"
"}\n"
;

static const char* K_PART_7_TC_FLASH_DKV_CE_OPT =
"__kernel void tc_attn_bwd_dkv_flash(\n"
"    __global const float* qkv,\n"
"    __global const float* d_att_out,\n"
"    __global const float* lse_buf,\n"
"    __global const float* D_buf,\n"
"    __global float* d_qkv,\n"
"    float in_scale, float out_scale,\n"
"    int B, int S, int D, int H, int HD,\n"
"    float scale\n"
") {\n"
"    int tid = tid_x();\n"
"    int warp = tid >> 5;\n"
"    int lane = tid & 31;\n"
"    int gid = lane >> 2;\n"
"    int tg = lane & 3;\n"
"    int k_base = bid_x() * 64;\n"
"    int k_w = k_base + warp * 16;\n"
"    int bh = bid_y();\n"
"    int b = bh / H;\n"
"    int h = bh - b * H;\n"
"    int stride_qkv = 3 * D;\n"
"\n"
"    __local float Qf[32][33];\n"
"    __local float dOf[32][33];\n"
"    __local uint Qs_h2[32][20];\n"
"    __local uint dOs_h2[32][20];\n"
"    __local uint Qs_t_h2[32][20];\n"
"    __local uint dOs_t_h2[32][20];\n"
"    __local float lse_s[32];\n"
"    __local float D_s[32];\n"
"\n"
"    int r0 = k_w + gid;\n"
"    int r1 = r0 + 8;\n"
"    uint k_a0[4], k_a1[4], v_a0[4], v_a1[4];\n"
"    #pragma unroll\n"
"    for (int ks = 0; ks < 4; ++ks) {\n"
"        int d0 = ks * 8 + 2 * tg;\n"
"        int d1 = d0 + 1;\n"
"        float k00 = 0.0f, k01 = 0.0f, k10 = 0.0f, k11 = 0.0f;\n"
"        float v00 = 0.0f, v01 = 0.0f, v10 = 0.0f, v11 = 0.0f;\n"
"        if (r0 < S) {\n"
"            int base = (b * S + r0) * stride_qkv + h * HD;\n"
"            if (d0 < HD) { k00 = qkv[base + D + d0] * scale; v00 = qkv[base + 2 * D + d0]; }\n"
"            if (d1 < HD) { k01 = qkv[base + D + d1] * scale; v01 = qkv[base + 2 * D + d1]; }\n"
"        }\n"
"        if (r1 < S) {\n"
"            int base = (b * S + r1) * stride_qkv + h * HD;\n"
"            if (d0 < HD) { k10 = qkv[base + D + d0] * scale; v10 = qkv[base + 2 * D + d0]; }\n"
"            if (d1 < HD) { k11 = qkv[base + D + d1] * scale; v11 = qkv[base + 2 * D + d1]; }\n"
"        }\n"
"        k_a0[ks] = f2h2(k00, k01); k_a1[ks] = f2h2(k10, k11);\n"
"        v_a0[ks] = f2h2(v00, v01); v_a1[ks] = f2h2(v10, v11);\n"
"    }\n"
"\n"
"    float dk_acc[4][4], dv_acc[4][4];\n"
"    #pragma unroll\n"
"    for (int ni = 0; ni < 4; ++ni)\n"
"        #pragma unroll\n"
"        for (int q = 0; q < 4; ++q) { dk_acc[ni][q] = 0.0f; dv_acc[ni][q] = 0.0f; }\n"
"\n"
"    for (int qb = k_base; qb < S; qb += 32) {\n"
"        for (int r = warp; r < 32; r += 4) {\n"
"            int qp = qb + r;\n"
"            if (qp < S && lane < HD) {\n"
"                Qf[r][lane]  = qkv[(b * S + qp) * stride_qkv + h * HD + lane];\n"
"                dOf[r][lane] = d_att_out[(b * S + qp) * D + h * HD + lane] * in_scale;\n"
"            } else {\n"
"                Qf[r][lane] = 0.0f; dOf[r][lane] = 0.0f;\n"
"            }\n"
"            if (lane == 0) {\n"
"                lse_s[r] = (qp < S) ? lse_buf[bh * S + qp] : 0.0f;\n"
"                D_s[r]   = (qp < S) ? (D_buf[bh * S + qp] * in_scale) : 0.0f;\n"
"            }\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        for (int r = warp; r < 32; r += 4) {\n"
"            if (lane < 16) {\n"
"                Qs_h2[r][lane]    = f2h2(Qf[r][2 * lane],     Qf[r][2 * lane + 1]);\n"
"                dOs_h2[r][lane]   = f2h2(dOf[r][2 * lane],    dOf[r][2 * lane + 1]);\n"
"                Qs_t_h2[r][lane]  = f2h2(Qf[2 * lane][r],     Qf[2 * lane + 1][r]);\n"
"                dOs_t_h2[r][lane] = f2h2(dOf[2 * lane][r],    dOf[2 * lane + 1][r]);\n"
"            }\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"        if (qb + 31 >= k_w) {\n"
"            float st_acc[4][4], dpt_acc[4][4];\n"
"            #pragma unroll\n"
"            for (int ni = 0; ni < 4; ++ni)\n"
"                #pragma unroll\n"
"                for (int q = 0; q < 4; ++q) { st_acc[ni][q] = 0.0f; dpt_acc[ni][q] = 0.0f; }\n"
"            TC_ATTN_MMA_16x32(k_a0, k_a1, Qs_h2,  gid, tg, st_acc);\n"
"            TC_ATTN_MMA_16x32(v_a0, v_a1, dOs_h2, gid, tg, dpt_acc);\n"
"\n"
"            uint pt_a0[4], pt_a1[4], dst_a0[4], dst_a1[4];\n"
"            #pragma unroll\n"
"            for (int ni = 0; ni < 4; ++ni) {\n"
"                int ql0 = ni * 8 + 2 * tg;\n"
"                int ql1 = ql0 + 1;\n"
"                int q0 = qb + ql0;\n"
"                int q1 = qb + ql1;\n"
"                float lseq0 = lse_s[ql0], lseq1 = lse_s[ql1];\n"
"                float Dq0   = D_s[ql0],   Dq1   = D_s[ql1];\n"
"                float p00 = (r0 < S && q0 >= r0 && q0 < S) ? exp(st_acc[ni][0] - lseq0) : 0.0f;\n"
"                float p01 = (r0 < S && q1 >= r0 && q1 < S) ? exp(st_acc[ni][1] - lseq1) : 0.0f;\n"
"                float p10 = (r1 < S && q0 >= r1 && q0 < S) ? exp(st_acc[ni][2] - lseq0) : 0.0f;\n"
"                float p11 = (r1 < S && q1 >= r1 && q1 < S) ? exp(st_acc[ni][3] - lseq1) : 0.0f;\n"
"                pt_a0[ni]  = f2h2(p00, p01);\n"
"                pt_a1[ni]  = f2h2(p10, p11);\n"
"                dst_a0[ni] = f2h2(p00 * (dpt_acc[ni][0] - Dq0) * scale, p01 * (dpt_acc[ni][1] - Dq1) * scale);\n"
"                dst_a1[ni] = f2h2(p10 * (dpt_acc[ni][2] - Dq0) * scale, p11 * (dpt_acc[ni][3] - Dq1) * scale);\n"
"            }\n"
"            TC_ATTN_MMA_16x32(pt_a0,  pt_a1,  dOs_t_h2, gid, tg, dv_acc);\n"
"            TC_ATTN_MMA_16x32(dst_a0, dst_a1, Qs_t_h2,  gid, tg, dk_acc);\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"\n"
"    #pragma unroll\n"
"    for (int ni = 0; ni < 4; ++ni) {\n"
"        int d0 = ni * 8 + 2 * tg;\n"
"        int d1 = d0 + 1;\n"
"        if (r0 < S) {\n"
"            int base = (b * S + r0) * stride_qkv + h * HD;\n"
"            if (d0 < HD) { d_qkv[base + D + d0] = dk_acc[ni][0] * out_scale; d_qkv[base + 2*D + d0] = dv_acc[ni][0] * out_scale; }\n"
"            if (d1 < HD) { d_qkv[base + D + d1] = dk_acc[ni][1] * out_scale; d_qkv[base + 2*D + d1] = dv_acc[ni][1] * out_scale; }\n"
"        }\n"
"        if (r1 < S) {\n"
"            int base = (b * S + r1) * stride_qkv + h * HD;\n"
"            if (d0 < HD) { d_qkv[base + D + d0] = dk_acc[ni][2] * out_scale; d_qkv[base + 2*D + d0] = dv_acc[ni][2] * out_scale; }\n"
"            if (d1 < HD) { d_qkv[base + D + d1] = dk_acc[ni][3] * out_scale; d_qkv[base + 2*D + d1] = dv_acc[ni][3] * out_scale; }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"/* Warp-Parallel Cross-Entropy, On-GPU Scalar Finalize & Vectorized AdamW */\n"
"__kernel void ce_fwd_bwd(\n"
"    __global const float* logits,\n"
"    __global const uint* tgt,\n"
"    __global float* row_losses,\n"
"    __global float* d_logits,\n"
"    int write_grad,\n"
"    int N, int V\n"
") {\n"
"    int tid = tid_x();\n"
"    int warp = tid >> 5;\n"
"    int lane = tid & 31;\n"
"    int row = bid_x() * 4 + warp;\n"
"    if (row >= N) return;\n"
"    int base = row * V;\n"
"    uint t = tgt[row];\n"
"\n"
"    if (V <= 96) {\n"
"        float v0 = (lane < V)      ? logits[base + lane]      : -1e30f;\n"
"        float v1 = (lane + 32 < V) ? logits[base + lane + 32] : -1e30f;\n"
"        float v2 = (lane + 64 < V) ? logits[base + lane + 64] : -1e30f;\n"
"        float m = warp_max(fmax(v0, fmax(v1, v2)));\n"
"        float e0 = (lane < V)      ? exp(v0 - m) : 0.0f;\n"
"        float e1 = (lane + 32 < V) ? exp(v1 - m) : 0.0f;\n"
"        float e2 = (lane + 64 < V) ? exp(v2 - m) : 0.0f;\n"
"        float s = warp_sum(e0 + e1 + e2);\n"
"        if (lane == 0) row_losses[row] = -(logits[base + (int)t] - m) + log(s);\n"
"        if (write_grad) {\n"
"            float inv_s = 1.0f / s;\n"
"            float inv_n = 1.0f / (float)N;\n"
"            if (lane < V)      d_logits[base + lane]      = (e0 * inv_s - ((lane == (int)t) ? 1.0f : 0.0f)) * inv_n;\n"
"            if (lane + 32 < V) d_logits[base + lane + 32] = (e1 * inv_s - ((lane + 32 == (int)t) ? 1.0f : 0.0f)) * inv_n;\n"
"            if (lane + 64 < V) d_logits[base + lane + 64] = (e2 * inv_s - ((lane + 64 == (int)t) ? 1.0f : 0.0f)) * inv_n;\n"
"        }\n"
"        return;\n"
"    }\n"
"    float m_loc = -1e30f;\n"
"    for (int v = lane; v < V; v += 32) m_loc = fmax(m_loc, logits[base + v]);\n"
"    float m = warp_max(m_loc);\n"
"    float s_loc = 0.0f;\n"
"    for (int v = lane; v < V; v += 32) s_loc += exp(logits[base + v] - m);\n"
"    float s = warp_sum(s_loc);\n"
"    if (lane == 0) row_losses[row] = -(logits[base + (int)t] - m) + log(s);\n"
"    if (write_grad) {\n"
"        float inv_s = 1.0f / s, inv_n = 1.0f / (float)N;\n"
"        for (int v = lane; v < V; v += 32)\n"
"            d_logits[base + v] = (exp(logits[base + v] - m) * inv_s - ((v == (int)t) ? 1.0f : 0.0f)) * inv_n;\n"
"    }\n"
"}\n"
"\n"
"__kernel void sum_partial_p1(__global const float* x, __global float* partials, int n) {\n"
"    int tid = tid_x();\n"
"    int gid = bid_x() * 256 + tid;\n"
"    int stride = ncta_x() * 256;\n"
"    float acc = 0.0f;\n"
"    for (int i = gid; i < n; i += stride) acc += x[i];\n"
"    __local float sbuf[256];\n"
"    sbuf[tid] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (int s = 128; s > 0; s >>= 1) { if (tid < s) sbuf[tid] += sbuf[tid + s]; barrier(CLK_LOCAL_MEM_FENCE); }\n"
"    if (tid == 0) partials[bid_x()] = sbuf[0];\n"
"}\n"
"\n"
"__kernel void sum_sq_partial_p1(__global const float* x, __global float* partials, int n) {\n"
"    int tid = tid_x();\n"
"    int gid = bid_x() * 256 + tid;\n"
"    int stride = ncta_x() * 256;\n"
"    int n4 = n >> 2;\n"
"    float acc = 0.0f;\n"
"    __global const float4* x4 = (__global const float4*)x;\n"
"    for (int i = gid; i < n4; i += stride) {\n"
"        float4 v = x4[i];\n"
"        acc = fma(v.x, v.x, acc); acc = fma(v.y, v.y, acc);\n"
"        acc = fma(v.z, v.z, acc); acc = fma(v.w, v.w, acc);\n"
"    }\n"
"    if (gid == 0) { for (int i = n4 * 4; i < n; ++i) acc = fma(x[i], x[i], acc); }\n"
"    __local float sbuf[256];\n"
"    sbuf[tid] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (int s = 128; s > 0; s >>= 1) { if (tid < s) sbuf[tid] += sbuf[tid + s]; barrier(CLK_LOCAL_MEM_FENCE); }\n"
"    if (tid == 0) partials[bid_x()] = sbuf[0];\n"
"}\n"
"\n"
"__kernel void finalize_step_scalars(\n"
"    __global const float* loss_partials, int n_loss_p, int N_tokens,\n"
"    __global const float* gsq_partials, int n_gsq_p,\n"
"    __global const float* cfg, __global float* out_scalars\n"
") {\n"
"    int tid = tid_x();\n"
"    __local float sl[64], sg[64];\n"
"    sl[tid] = (tid < n_loss_p) ? loss_partials[tid] : 0.0f;\n"
"    sg[tid] = (tid < n_gsq_p)  ? gsq_partials[tid]  : 0.0f;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (int s = 32; s > 0; s >>= 1) { if (tid < s) { sl[tid] += sl[tid + s]; sg[tid] += sg[tid + s]; } barrier(CLK_LOCAL_MEM_FENCE); }\n"
"    if (tid == 0) {\n"
"        float gnorm = sqrt(sg[0]);\n"
"        float clip = cfg[7];\n"
"        out_scalars[0] = sl[0] / (float)N_tokens;\n"
"        out_scalars[1] = gnorm;\n"
"        out_scalars[2] = (clip > 0.0f && gnorm > clip) ? (clip / gnorm) : 1.0f;\n"
"    }\n"
"}\n"
"\n"
"__kernel void adamw_update_dev(\n"
"    __global float* params, __global const float* grads,\n"
"    __global float* m_buf, __global float* v_buf,\n"
"    __global const uchar* decay_mask, int n_params,\n"
"    __global const float* cfg, __global const float* out_scalars\n"
") {\n"
"    int i = bid_x() * 256 + tid_x();\n"
"    if (i >= n_params) return;\n"
"    float lr = cfg[0], beta1 = cfg[1], beta2 = cfg[2];\n"
"    float inv_bc1 = cfg[3], inv_bc2 = cfg[4], eps = cfg[5], wd = cfg[6];\n"
"    float g = grads[i] * out_scalars[2];\n"
"    float m = fma(beta1, m_buf[i], (1.0f - beta1) * g);\n"
"    float v = fma(beta2, v_buf[i], (1.0f - beta2) * g * g);\n"
"    m_buf[i] = m; v_buf[i] = v;\n"
"    float w = params[i];\n"
"    if (decay_mask[i] != 0) w -= lr * wd * w;\n"
"    params[i] = w - lr * (m * inv_bc1) / (sqrt(v * inv_bc2) + eps);\n"
"}\n"
;

static char* compile_kernels_to_ptx(void) {
    HMODULE ocl = LoadLibraryA("OpenCL.dll");
    if (!ocl) {
        set_error("LoadLibraryA(\"OpenCL.dll\") failed (winerr=%lu)", (unsigned long)GetLastError());
        return NULL;
    }
    pfn_clGetPlatformIDs          fGetPlat   = (pfn_clGetPlatformIDs)GetProcAddress(ocl, "clGetPlatformIDs");
    pfn_clGetPlatformInfo         fGetPInfo  = (pfn_clGetPlatformInfo)GetProcAddress(ocl, "clGetPlatformInfo");
    pfn_clGetDeviceIDs            fGetDevs   = (pfn_clGetDeviceIDs)GetProcAddress(ocl, "clGetDeviceIDs");
    pfn_clGetDeviceInfo           fGetDInfo  = (pfn_clGetDeviceInfo)GetProcAddress(ocl, "clGetDeviceInfo");
    pfn_clCreateContext           fCreateCtx = (pfn_clCreateContext)GetProcAddress(ocl, "clCreateContext");
    pfn_clReleaseContext          fRelCtx    = (pfn_clReleaseContext)GetProcAddress(ocl, "clReleaseContext");
    pfn_clCreateProgramWithSource fCreatePrg = (pfn_clCreateProgramWithSource)GetProcAddress(ocl, "clCreateProgramWithSource");
    pfn_clBuildProgram            fBuildPrg  = (pfn_clBuildProgram)GetProcAddress(ocl, "clBuildProgram");
    pfn_clGetProgramInfo          fGetPrgInf = (pfn_clGetProgramInfo)GetProcAddress(ocl, "clGetProgramInfo");
    pfn_clGetProgramBuildInfo     fGetBldInf = (pfn_clGetProgramBuildInfo)GetProcAddress(ocl, "clGetProgramBuildInfo");
    pfn_clReleaseProgram          fRelPrg    = (pfn_clReleaseProgram)GetProcAddress(ocl, "clReleaseProgram");

    if (!fGetPlat || !fGetPInfo || !fGetDevs || !fGetDInfo || !fCreateCtx ||
        !fRelCtx || !fCreatePrg || !fBuildPrg || !fGetPrgInf || !fGetBldInf || !fRelPrg) {
        set_error("Missing required OpenCL.dll entry points for PTX compilation");
        FreeLibrary(ocl);
        return NULL;
    }

    cl_uint n_plat = 0;
    if (fGetPlat(0, NULL, &n_plat) != CL_SUCCESS || n_plat == 0) {
        set_error("No OpenCL platforms found");
        FreeLibrary(ocl);
        return NULL;
    }
    cl_platform_id* plats = (cl_platform_id*)calloc(n_plat, sizeof(cl_platform_id));
    fGetPlat(n_plat, plats, NULL);
    cl_device_id nv_dev = NULL;
    for (cl_uint p = 0; p < n_plat && !nv_dev; ++p) {
        char pname[128] = {0};
        fGetPInfo(plats[p], CL_PLATFORM_NAME, sizeof(pname) - 1, pname, NULL);
        cl_uint nd = 0;
        if (fGetDevs(plats[p], CL_DEVICE_TYPE_GPU, 0, NULL, &nd) != CL_SUCCESS || nd == 0) continue;
        cl_device_id* devs = (cl_device_id*)calloc(nd, sizeof(cl_device_id));
        fGetDevs(plats[p], CL_DEVICE_TYPE_GPU, nd, devs, NULL);
        for (cl_uint d = 0; d < nd; ++d) {
            char dname[128] = {0};
            fGetDInfo(devs[d], CL_DEVICE_NAME, sizeof(dname) - 1, dname, NULL);
            if (strstr(pname, "NVIDIA") || strstr(dname, "NVIDIA") || strstr(dname, "RTX")) {
                nv_dev = devs[d];
                break;
            }
        }
        free(devs);
    }
    free(plats);

    if (!nv_dev) {
        set_error("No NVIDIA OpenCL GPU device found for SM 7.5 PTX compilation");
        FreeLibrary(ocl);
        return NULL;
    }

    cl_int err = CL_SUCCESS;
    cl_context cctx = fCreateCtx(NULL, 1, &nv_dev, NULL, NULL, &err);
    if (err != CL_SUCCESS || !cctx) {
        set_error("clCreateContext failed (%d)", err);
        FreeLibrary(ocl);
        return NULL;
    }

    const char* parts[8] = {
        K_PART_0_HELPERS,
        K_PART_1_LN_REDUCE,
        K_PART_2_SGEMM,
        K_PART_3_TC_GEMM,
        K_PART_4_TC_BWD,
        K_PART_5_FP32_FLASH_ATTN,
        K_PART_6_TC_FLASH_FWD_DQ,
        K_PART_7_TC_FLASH_DKV_CE_OPT
    };
    size_t lens[8];
    for (int i = 0; i < 8; ++i) lens[i] = strlen(parts[i]);

    cl_program prog = fCreatePrg(cctx, 8, parts, lens, &err);
    if (err != CL_SUCCESS || !prog) {
        set_error("clCreateProgramWithSource failed (%d)", err);
        fRelCtx(cctx);
        FreeLibrary(ocl);
        return NULL;
    }

    err = fBuildPrg(prog, 1, &nv_dev, "-cl-std=CL1.2 -cl-mad-enable", NULL, NULL);
    if (err != CL_SUCCESS) {
        char log_buf[3584] = {0};
        fGetBldInf(prog, nv_dev, CL_PROGRAM_BUILD_LOG, sizeof(log_buf) - 1, log_buf, NULL);
        set_error("OpenCL->PTX compile failed (%d): %s", err, log_buf);
        fRelPrg(prog);
        fRelCtx(cctx);
        FreeLibrary(ocl);
        return NULL;
    }

    size_t ptx_size = 0;
    err = fGetPrgInf(prog, CL_PROGRAM_BINARY_SIZES, sizeof(size_t), &ptx_size, NULL);
    if (err != CL_SUCCESS || ptx_size == 0) {
        set_error("clGetProgramInfo(CL_PROGRAM_BINARY_SIZES) failed (%d)", err);
        fRelPrg(prog);
        fRelCtx(cctx);
        FreeLibrary(ocl);
        return NULL;
    }

    char* ptx = (char*)malloc(ptx_size + 1);
    if (!ptx) {
        set_error("Out of memory allocating %zu bytes for PTX", ptx_size);
        fRelPrg(prog);
        fRelCtx(cctx);
        FreeLibrary(ocl);
        return NULL;
    }
    unsigned char* bins[1] = {(unsigned char*)ptx};
    err = fGetPrgInf(prog, CL_PROGRAM_BINARIES, sizeof(bins), bins, NULL);
    ptx[ptx_size] = '\0';

    fRelPrg(prog);
    fRelCtx(cctx);
    FreeLibrary(ocl);

    if (err != CL_SUCCESS) {
        free(ptx);
        set_error("clGetProgramInfo(CL_PROGRAM_BINARIES) failed (%d)", err);
        return NULL;
    }
    return ptx;
}

/* ============================================================================
 * Parameter Layout Helper (exact match with src/cpu_ref.rt)
 * ============================================================================ */

typedef struct {
    int off_ln1_g, off_ln1_b;
    int off_wqkv, off_bqkv;
    int off_wo, off_bo;
    int off_ln2_g, off_ln2_b;
    int off_w1, off_b1;
    int off_w2, off_b2;
} LayerOffsets;

typedef struct {
    int off_wte;
    int off_wpe;
    LayerOffsets* layers;
    int off_lnf_g, off_lnf_b;
    int off_lm_w, off_lm_b;
    int total_params;
} ParamLayout;

static int compute_layout(
    int V, int T_max, int L, int D, int D_FF,
    ParamLayout* out
) {
    int p = 0;
    if (out) out->off_wte = p;
    p += V * D;
    if (out) out->off_wpe = p;
    p += T_max * D;

    for (int l = 0; l < L; ++l) {
        if (out && out->layers) {
            LayerOffsets* lo = &out->layers[l];
            lo->off_ln1_g = p; p += D;
            lo->off_ln1_b = p; p += D;
            lo->off_wqkv  = p; p += D * (3 * D);
            lo->off_bqkv  = p; p += 3 * D;
            lo->off_wo    = p; p += D * D;
            lo->off_bo    = p; p += D;
            lo->off_ln2_g = p; p += D;
            lo->off_ln2_b = p; p += D;
            lo->off_w1    = p; p += D * D_FF;
            lo->off_b1    = p; p += D_FF;
            lo->off_w2    = p; p += D_FF * D;
            lo->off_b2    = p; p += D;
        } else {
            p += D + D + D * (3 * D) + 3 * D + D * D + D
               + D + D + D * D_FF + D_FF + D_FF * D + D;
        }
    }
    if (out) out->off_lnf_g = p;
    p += D;
    if (out) out->off_lnf_b = p;
    p += D;
    if (out) out->off_lm_w = p;
    p += D * V;
    if (out) out->off_lm_b = p;
    p += V;
    if (out) out->total_params = p;
    return p;
}

RLM_API int32_t rattle_gpu_param_count(
    int32_t vocab_size,
    int32_t max_seq_len,
    int32_t n_layers,
    int32_t d_model,
    int32_t d_ff
) {
    return compute_layout(vocab_size, max_seq_len, n_layers, d_model, d_ff, NULL);
}

/* ============================================================================
 * Context Structure & Ring-Buffered CUDA Graph Cache
 * ============================================================================ */

#define RING_SLOTS 4
#define MAX_SPLIT_K 32
#define MAX_SPLIT_N 32

typedef struct {
    float lr;
    float beta1;
    float beta2;
    float inv_bc1;
    float inv_bc2;
    float eps;
    float weight_decay;
    float grad_clip;
} StepConfig;

typedef struct {
    CUdeviceptr x_in;
    CUdeviceptr ln1_out;
    CUdeviceptr ln1_mean;
    CUdeviceptr ln1_rstd;
    CUdeviceptr qkv;
    CUdeviceptr att_lse;
    CUdeviceptr att_out;
    CUdeviceptr x_mid;
    CUdeviceptr ln2_out;
    CUdeviceptr ln2_mean;
    CUdeviceptr ln2_rstd;
    CUdeviceptr ff1_pre;
    CUdeviceptr ff1_act;
    CUdeviceptr att_probs_dbg;
} LayerActs;

struct RattleGpuCtx {
    int V, T_max, L, D, H, HD, D_FF, B_max, N_max;
    int use_tensor_cores;
    ParamLayout layout;
    uint64_t vram_bytes;
    char dev_info[512];

    CUdevice   cu_dev;
    CUcontext  cu_ctx;
    CUmodule   cu_mod;
    CUstream   stream;

    CUfunction f_zero_f32;
    CUfunction f_embed_fwd;
    CUfunction f_embed_bwd_wte_split;
    CUfunction f_embed_bwd_wpe;
    CUfunction f_ln_fwd;
    CUfunction f_ln_bwd_dx;
    CUfunction f_ln_bwd_fused_d128;
    CUfunction f_ln_bwd_gb_split;
    CUfunction f_ln_bwd_gb_reduce;
    CUfunction f_splitk_reduce_wb;
    CUfunction f_sgemm_nn_fused;
    CUfunction f_sgemm_nt_fused;
    CUfunction f_sgemm_tn_splitk_wb;
    CUfunction f_tc_gemm_nn_fused;
    CUfunction f_tc_gemm_nt_fused;
    CUfunction f_tc_gemm_tn_splitk_wb;
    CUfunction f_attn_fwd_flash_fp32;
    CUfunction f_attn_bwd_dq_flash_fp32;
    CUfunction f_attn_bwd_dkv_flash_fp32;
    CUfunction f_tc_attn_fwd_flash;
    CUfunction f_tc_attn_bwd_dq_flash;
    CUfunction f_tc_attn_bwd_dkv_flash;
    CUfunction f_ce_fwd_bwd;
    CUfunction f_sum_partial_p1;
    CUfunction f_sum_sq_partial_p1;
    CUfunction f_finalize_step_scalars;
    CUfunction f_adamw_update_dev;

    CUdeviceptr d_params;
    CUdeviceptr d_grads;
    CUdeviceptr d_m;
    CUdeviceptr d_v;
    CUdeviceptr d_decay_mask;

    CUdeviceptr d_inp;
    CUdeviceptr d_tgt;
    CUdeviceptr d_cfg;
    CUdeviceptr d_out_scalars;

    LayerActs* acts;

    CUdeviceptr d_x_final;
    CUdeviceptr d_lnf_out;
    CUdeviceptr d_lnf_mean;
    CUdeviceptr d_lnf_rstd;
    CUdeviceptr d_logits;
    CUdeviceptr d_row_losses;

    CUdeviceptr d_d_logits;
    CUdeviceptr d_dx;
    CUdeviceptr d_dx_tmp;
    CUdeviceptr d_d_att_out;
    CUdeviceptr d_att_D;
    CUdeviceptr d_d_qkv;
    CUdeviceptr d_d_ff1_pre;
    CUdeviceptr d_splitk_scratch;
    CUdeviceptr d_bias_scratch;
    CUdeviceptr d_partials_loss;
    CUdeviceptr d_partials_gsq;

    uint32_t*   h_inp[RING_SLOTS];
    uint32_t*   h_tgt[RING_SLOTS];
    StepConfig* h_cfg[RING_SLOTS];
    float*      h_out_scalars[RING_SLOTS];
    CUevent     slot_done[RING_SLOTS];
    int         slot_pending[RING_SLOTS];
    CUgraphExec graph_exec[RING_SLOTS];
    int         graph_B;
    int         graph_S;
    int         graph_tc_mode;
    int         ring_idx;
    int         last_slot;
};

static int cu_alloc(RattleGpuCtx* c, CUdeviceptr* ptr, size_t bytes, const char* name) {
    CUresult cr = g_cu.MemAlloc(ptr, bytes);
    if (cr != CUDA_SUCCESS) {
        set_error("cuMemAlloc_v2(%s, %zu bytes) failed (%d)", name, bytes, cr);
        return -1;
    }
    c->vram_bytes += (uint64_t)bytes;
    return 0;
}

static void cu_free(CUdeviceptr* ptr) {
    if (ptr && *ptr) {
        g_cu.MemFree(*ptr);
        *ptr = 0;
    }
}

static void invalidate_graphs(RattleGpuCtx* c) {
    if (!c) return;
    if (c->stream) g_cu.StreamSynchronize(c->stream);
    for (int s = 0; s < RING_SLOTS; ++s) {
        if (c->graph_exec[s]) {
            g_cu.GraphExecDestroy(c->graph_exec[s]);
            c->graph_exec[s] = NULL;
        }
        c->slot_pending[s] = 0;
    }
    c->graph_B = 0;
    c->graph_S = 0;
    c->graph_tc_mode = -1;
}

static unsigned int ceil_div(int a, int b) {
    return (unsigned int)((a + b - 1) / b);
}

static float pick_bwd_tc_scale(int N_tok) {
    if (N_tok >= 1024) return 1024.0f;
    if (N_tok >= 256)  return 256.0f;
    return 64.0f;
}

/* ============================================================================
 * Kernel Launch Wrappers
 * ============================================================================ */

static int run_zero_f32(RattleGpuCtx* c, CUdeviceptr buf, int n) {
    void* args[] = {&buf, &n};
    CUresult cr = g_cu.LaunchKernel(c->f_zero_f32, ceil_div(n, 256), 1, 1, 256, 1, 1, 0, c->stream, args, NULL);
    return (cr == CUDA_SUCCESS) ? 0 : -1;
}

static int run_gemm_nn_fused(
    RattleGpuCtx* c,
    CUdeviceptr A, int off_B, int off_bias,
    CUdeviceptr aux, CUdeviceptr C,
    int mode, int M, int K, int N
) {
    CUdeviceptr aux_arg = aux ? aux : C;
    void* args[] = {&A, &c->d_params, &off_B, &off_bias, &aux_arg, &C, &mode, &M, &K, &N};
    unsigned int gx = ceil_div(N, 64);
    CUresult cr;
    if (c->use_tensor_cores) {
        cr = g_cu.LaunchKernel(c->f_tc_gemm_nn_fused, gx, ceil_div(M, 64), 1, 128, 1, 1, 0, c->stream, args, NULL);
    } else {
        cr = g_cu.LaunchKernel(c->f_sgemm_nn_fused, gx, ceil_div(M, 128), 1, 128, 1, 1, 0, c->stream, args, NULL);
    }
    return (cr == CUDA_SUCCESS) ? 0 : -1;
}

static int run_gemm_nt_fused(
    RattleGpuCtx* c,
    CUdeviceptr A, int off_B, CUdeviceptr aux, CUdeviceptr C,
    int mode, int M, int K, int N, int N_tok
) {
    CUdeviceptr aux_arg = aux ? aux : C;
    unsigned int gx = ceil_div(N, 64);
    CUresult cr;
    if (c->use_tensor_cores) {
        float in_scale = pick_bwd_tc_scale(N_tok);
        float out_scale = 1.0f / in_scale;
        void* args[] = {&A, &c->d_params, &off_B, &aux_arg, &C, &mode, &in_scale, &out_scale, &M, &K, &N};
        cr = g_cu.LaunchKernel(c->f_tc_gemm_nt_fused, gx, ceil_div(M, 64), 1, 128, 1, 1, 0, c->stream, args, NULL);
    } else {
        void* args[] = {&A, &c->d_params, &off_B, &aux_arg, &C, &mode, &M, &K, &N};
        cr = g_cu.LaunchKernel(c->f_sgemm_nt_fused, gx, ceil_div(M, 128), 1, 128, 1, 1, 0, c->stream, args, NULL);
    }
    return (cr == CUDA_SUCCESS) ? 0 : -1;
}

/* Fused dW + dB overwrite in ONE GEMM + ONE reduce! */
static int run_gemm_tn_wb_overwrite(
    RattleGpuCtx* c,
    CUdeviceptr A, CUdeviceptr B, int off_dst, int off_bias,
    int M, int K, int N
) {
    int split_k = 1;
    if (K >= 512) {
        split_k = ((M * N) <= 16384) ? 32 : 16;
    }
    int align = c->use_tensor_cores ? 32 : 16;
    int k_chunk = (split_k == 1) ? K : ((((K + split_k - 1) / split_k) + (align - 1)) & ~(align - 1));
    if (split_k > 1) {
        int active = (K + k_chunk - 1) / k_chunk;
        if (active < split_k) split_k = active;
    }
    CUdeviceptr out_buf = (split_k == 1) ? c->d_grads : c->d_splitk_scratch;
    unsigned int gx = ceil_div(N, 64);
    CUresult cr;
    if (c->use_tensor_cores) {
        float in_scale_b = pick_bwd_tc_scale(K);
        float out_scale = 1.0f / in_scale_b;
        void* args[] = {&A, &B, &out_buf, &c->d_bias_scratch, &off_dst, &off_bias,
                        &in_scale_b, &out_scale, &M, &K, &N, &split_k, &k_chunk};
        cr = g_cu.LaunchKernel(c->f_tc_gemm_tn_splitk_wb, gx, ceil_div(M, 64), (unsigned int)split_k, 128, 1, 1, 0, c->stream, args, NULL);
    } else {
        void* args[] = {&A, &B, &out_buf, &c->d_bias_scratch, &off_dst, &off_bias,
                        &M, &K, &N, &split_k, &k_chunk};
        cr = g_cu.LaunchKernel(c->f_sgemm_tn_splitk_wb, gx, ceil_div(M, 128), (unsigned int)split_k, 128, 1, 1, 0, c->stream, args, NULL);
    }
    if (cr != CUDA_SUCCESS) return -1;

    if (split_k > 1) {
        int w_count = M * N;
        int b_count = N;
        void* rargs[] = {&c->d_splitk_scratch, &c->d_bias_scratch, &c->d_grads,
                         &off_dst, &w_count, &off_bias, &b_count, &split_k};
        cr = g_cu.LaunchKernel(c->f_splitk_reduce_wb, ceil_div(w_count + b_count, 256), 1, 1,
                               256, 1, 1, 0, c->stream, rargs, NULL);
        if (cr != CUDA_SUCCESS) return -1;
    }
    return 0;
}

static int run_ln_fwd(
    RattleGpuCtx* c, CUdeviceptr x, int off_g, int off_b,
    CUdeviceptr y, CUdeviceptr mean_b, CUdeviceptr rstd_b, int N
) {
    void* args[] = {&x, &c->d_params, &off_g, &off_b, &y, &mean_b, &rstd_b, &N, &c->D};
    CUresult cr = g_cu.LaunchKernel(c->f_ln_fwd, ceil_div(N, 4), 1, 1, 128, 1, 1, 0, c->stream, args, NULL);
    return (cr == CUDA_SUCCESS) ? 0 : -1;
}

static int run_ln_bwd(
    RattleGpuCtx* c, CUdeviceptr dy, CUdeviceptr x, CUdeviceptr mean_b, CUdeviceptr rstd_b,
    int off_g, int off_b, CUdeviceptr dx_out, int add_to_dx, int N
) {
    CUresult cr;
    if (c->D == 128) {
        int split_n = (N >= 512) ? 60 : 1;
        CUdeviceptr gb_out = (split_n == 1) ? c->d_grads : c->d_splitk_scratch;
        void* f_args[] = {&dy, &x, &mean_b, &rstd_b, &c->d_params, &off_g, &off_b,
                          &dx_out, &gb_out, &add_to_dx, &N, &split_n};
        cr = g_cu.LaunchKernel(
            c->f_ln_bwd_fused_d128, (unsigned int)split_n, 1, 1,
            128, 1, 1, 0, c->stream, f_args, NULL
        );
        if (cr != CUDA_SUCCESS) return -1;
        if (split_n > 1) {
            void* r_args[] = {&c->d_splitk_scratch, &c->d_grads, &off_g, &off_b, &c->D, &split_n};
            cr = g_cu.LaunchKernel(c->f_ln_bwd_gb_reduce, 1, 1, 1, 128, 1, 1, 0, c->stream, r_args, NULL);
            if (cr != CUDA_SUCCESS) return -1;
        }
        return 0;
    }

    int split_n = (N >= 512) ? 16 : 1;
    CUdeviceptr gb_out = (split_n == 1) ? c->d_grads : c->d_splitk_scratch;
    void* gb_args[] = {&dy, &x, &mean_b, &rstd_b, &gb_out, &off_g, &off_b, &N, &c->D, &split_n};
    cr = g_cu.LaunchKernel(
        c->f_ln_bwd_gb_split, ceil_div(c->D, 32), (unsigned int)split_n, 1,
        256, 1, 1, 0, c->stream, gb_args, NULL
    );
    if (cr != CUDA_SUCCESS) return -1;
    if (split_n > 1) {
        void* r_args[] = {&c->d_splitk_scratch, &c->d_grads, &off_g, &off_b, &c->D, &split_n};
        cr = g_cu.LaunchKernel(c->f_ln_bwd_gb_reduce, ceil_div(c->D, 256), 1, 1, 256, 1, 1, 0, c->stream, r_args, NULL);
        if (cr != CUDA_SUCCESS) return -1;
    }

    void* dx_args[] = {&dy, &x, &mean_b, &rstd_b, &c->d_params, &off_g, &dx_out, &add_to_dx, &N, &c->D};
    cr = g_cu.LaunchKernel(c->f_ln_bwd_dx, ceil_div(N, 4), 1, 1, 128, 1, 1, 0, c->stream, dx_args, NULL);
    return (cr == CUDA_SUCCESS) ? 0 : -1;
}

static int run_attn_fwd(RattleGpuCtx* c, LayerActs* a, int B, int S, int save_probs) {
    float scale = 1.0f / sqrtf((float)c->HD);
    void* args[] = {&a->qkv, &a->att_out, &a->att_lse, &a->att_probs_dbg, &save_probs,
                    &B, &S, &c->D, &c->H, &c->HD, &scale};
    CUresult cr;
    if (c->use_tensor_cores) {
        cr = g_cu.LaunchKernel(
            c->f_tc_attn_fwd_flash, ceil_div(S, 64), (unsigned int)(B * c->H), 1,
            128, 1, 1, 0, c->stream, args, NULL
        );
    } else {
        cr = g_cu.LaunchKernel(
            c->f_attn_fwd_flash_fp32, ceil_div(S, 16), (unsigned int)(B * c->H), 1,
            128, 1, 1, 0, c->stream, args, NULL
        );
    }
    return (cr == CUDA_SUCCESS) ? 0 : -1;
}

static int run_attn_bwd(RattleGpuCtx* c, LayerActs* a, int B, int S) {
    float scale = 1.0f / sqrtf((float)c->HD);
    int N = B * S;
    CUresult cr;
    if (c->use_tensor_cores) {
        float in_scale = pick_bwd_tc_scale(N);
        float out_scale = 1.0f / in_scale;
        void* dq_args[] = {&a->qkv, &a->att_out, &c->d_d_att_out, &a->att_lse, &c->d_att_D, &c->d_d_qkv,
                           &in_scale, &out_scale, &B, &S, &c->D, &c->H, &c->HD, &scale};
        cr = g_cu.LaunchKernel(
            c->f_tc_attn_bwd_dq_flash, ceil_div(S, 64), (unsigned int)(B * c->H), 1,
            128, 1, 1, 0, c->stream, dq_args, NULL
        );
        if (cr != CUDA_SUCCESS) return -1;

        void* dkv_args[] = {&a->qkv, &c->d_d_att_out, &a->att_lse, &c->d_att_D, &c->d_d_qkv,
                            &in_scale, &out_scale, &B, &S, &c->D, &c->H, &c->HD, &scale};
        cr = g_cu.LaunchKernel(
            c->f_tc_attn_bwd_dkv_flash, ceil_div(S, 64), (unsigned int)(B * c->H), 1,
            128, 1, 1, 0, c->stream, dkv_args, NULL
        );
    } else {
        void* dq_args[] = {&a->qkv, &a->att_out, &c->d_d_att_out, &a->att_lse, &c->d_att_D, &c->d_d_qkv,
                           &B, &S, &c->D, &c->H, &c->HD, &scale};
        cr = g_cu.LaunchKernel(
            c->f_attn_bwd_dq_flash_fp32, ceil_div(S, 16), (unsigned int)(B * c->H), 1,
            128, 1, 1, 0, c->stream, dq_args, NULL
        );
        if (cr != CUDA_SUCCESS) return -1;

        void* dkv_args[] = {&a->qkv, &c->d_d_att_out, &a->att_lse, &c->d_att_D, &c->d_d_qkv,
                            &B, &S, &c->D, &c->H, &c->HD, &scale};
        cr = g_cu.LaunchKernel(
            c->f_attn_bwd_dkv_flash_fp32, ceil_div(S, 16), (unsigned int)(B * c->H), 1,
            128, 1, 1, 0, c->stream, dkv_args, NULL
        );
    }
    return (cr == CUDA_SUCCESS) ? 0 : -1;
}

static int run_embed_bwd(RattleGpuCtx* c, int B, int S) {
    int N = B * S;
    int split_n = (N >= 1024) ? 4 : 1;
    CUdeviceptr wte_out = (split_n == 1) ? c->d_grads : c->d_splitk_scratch;
    void* wte_args[] = {&c->d_inp, &c->d_dx, &wte_out, &c->layout.off_wte, &N, &c->V, &c->D, &split_n};
    if (g_cu.LaunchKernel(c->f_embed_bwd_wte_split, (unsigned int)c->V, (unsigned int)split_n, 1,
                          128, 1, 1, 0, c->stream, wte_args, NULL) != CUDA_SUCCESS) return -1;
    if (split_n > 1) {
        int w_count = c->V * c->D;
        int b_count = 0;
        int off_b = 0;
        void* rargs[] = {&c->d_splitk_scratch, &c->d_bias_scratch, &c->d_grads,
                         &c->layout.off_wte, &w_count, &off_b, &b_count, &split_n};
        if (g_cu.LaunchKernel(c->f_splitk_reduce_wb, ceil_div(w_count, 256), 1, 1,
                              256, 1, 1, 0, c->stream, rargs, NULL) != CUDA_SUCCESS) return -1;
    }
    void* wpe_args[] = {&c->d_dx, &c->d_grads, &c->layout.off_wpe, &B, &S, &c->T_max, &c->D};
    if (g_cu.LaunchKernel(c->f_embed_bwd_wpe, (unsigned int)c->T_max, 1, 1,
                          128, 1, 1, 0, c->stream, wpe_args, NULL) != CUDA_SUCCESS) return -1;
    return 0;
}

static int run_ce_kernel(RattleGpuCtx* c, int N, int write_grad) {
    void* args[] = {&c->d_logits, &c->d_tgt, &c->d_row_losses, &c->d_d_logits, &write_grad, &N, &c->V};
    CUresult cr = g_cu.LaunchKernel(c->f_ce_fwd_bwd, ceil_div(N, 4), 1, 1, 128, 1, 1, 0, c->stream, args, NULL);
    return (cr == CUDA_SUCCESS) ? 0 : -1;
}

/* ============================================================================
 * Context Creation / Destruction
 * ============================================================================ */

RLM_API RattleGpuCtx* rattle_gpu_create(
    int32_t vocab_size,
    int32_t max_seq_len,
    int32_t n_layers,
    int32_t d_model,
    int32_t n_heads,
    int32_t d_ff,
    int32_t max_batch_size
) {
    if (load_cuda_driver() != 0) return NULL;
    if (d_model % n_heads != 0 || (d_model / n_heads) > 32) {
        set_error("Invalid head geometry: d_model=%d n_heads=%d (requires HD<=32)", d_model, n_heads);
        return NULL;
    }

    RattleGpuCtx* c = (RattleGpuCtx*)calloc(1, sizeof(RattleGpuCtx));
    if (!c) {
        set_error("Out of host memory");
        return NULL;
    }

    c->V = vocab_size;
    c->T_max = max_seq_len;
    c->L = n_layers;
    c->D = d_model;
    c->H = n_heads;
    c->HD = d_model / n_heads;
    c->D_FF = d_ff;
    c->B_max = max_batch_size;
    c->N_max = max_batch_size * max_seq_len;
    c->use_tensor_cores = 0;
    c->graph_tc_mode = -1;

    c->layout.layers = (LayerOffsets*)calloc((size_t)n_layers, sizeof(LayerOffsets));
    c->acts = (LayerActs*)calloc((size_t)n_layers, sizeof(LayerActs));
    if (!c->layout.layers || !c->acts) {
        set_error("Out of host memory for layers");
        rattle_gpu_destroy(c);
        return NULL;
    }
    compute_layout(c->V, c->T_max, c->L, c->D, c->D_FF, &c->layout);

    char* ptx = compile_kernels_to_ptx();
    if (!ptx) {
        rattle_gpu_destroy(c);
        return NULL;
    }

    CUresult cr = g_cu.DeviceGet(&c->cu_dev, 0);
    if (cr != CUDA_SUCCESS) {
        free(ptx);
        set_error("cuDeviceGet(0) failed (%d)", cr);
        rattle_gpu_destroy(c);
        return NULL;
    }

    char dname[128] = {0};
    size_t total_mem = 0;
    int drv_ver = 0, sm_maj = 0, sm_min = 0, sm_cnt = 0;
    g_cu.DriverGetVersion(&drv_ver);
    g_cu.DeviceGetName(dname, sizeof(dname) - 1, c->cu_dev);
    g_cu.DeviceTotalMem(&total_mem, c->cu_dev);
    g_cu.DeviceGetAttribute(&sm_maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, c->cu_dev);
    g_cu.DeviceGetAttribute(&sm_min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, c->cu_dev);
    g_cu.DeviceGetAttribute(&sm_cnt, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, c->cu_dev);
    snprintf(c->dev_info, sizeof(c->dev_info),
             "CUDA Driver %d.%d (nvcuda.dll + SM %d.%d PTX + Graphs + TC FlashAttn-2) | %s | %d SMs | %llu MiB",
             drv_ver / 1000, (drv_ver % 1000) / 10, sm_maj, sm_min,
             dname, sm_cnt, (unsigned long long)(total_mem / (1024ULL * 1024ULL)));

    cr = g_cu.CtxCreate(&c->cu_ctx, 0, c->cu_dev);
    if (cr != CUDA_SUCCESS || !c->cu_ctx) {
        free(ptx);
        set_error("cuCtxCreate_v2 failed (%d)", cr);
        rattle_gpu_destroy(c);
        return NULL;
    }

    cr = g_cu.ModuleLoadData(&c->cu_mod, ptx);
    free(ptx);
    if (cr != CUDA_SUCCESS || !c->cu_mod) {
        set_error("cuModuleLoadData failed (%d)", cr);
        rattle_gpu_destroy(c);
        return NULL;
    }

    cr = g_cu.StreamCreate(&c->stream, CU_STREAM_NON_BLOCKING);
    if (cr != CUDA_SUCCESS || !c->stream) {
        set_error("cuStreamCreate failed (%d)", cr);
        rattle_gpu_destroy(c);
        return NULL;
    }

#define GET_FN(field, name) do { \
    cr = g_cu.ModuleGetFunction(&c->field, c->cu_mod, #name); \
    if (cr != CUDA_SUCCESS || !c->field) { \
        set_error("cuModuleGetFunction(%s) failed (%d)", #name, cr); \
        rattle_gpu_destroy(c); \
        return NULL; \
    } \
} while (0)
    GET_FN(f_zero_f32, zero_f32);
    GET_FN(f_embed_fwd, embed_fwd);
    GET_FN(f_embed_bwd_wte_split, embed_bwd_wte_split);
    GET_FN(f_embed_bwd_wpe, embed_bwd_wpe);
    GET_FN(f_ln_fwd, ln_fwd);
    GET_FN(f_ln_bwd_dx, ln_bwd_dx);
    GET_FN(f_ln_bwd_fused_d128, ln_bwd_fused_d128);
    GET_FN(f_ln_bwd_gb_split, ln_bwd_gb_split);
    GET_FN(f_ln_bwd_gb_reduce, ln_bwd_gb_reduce);
    GET_FN(f_splitk_reduce_wb, splitk_reduce_wb);
    GET_FN(f_sgemm_nn_fused, sgemm_nn_fused);
    GET_FN(f_sgemm_nt_fused, sgemm_nt_fused);
    GET_FN(f_sgemm_tn_splitk_wb, sgemm_tn_splitk_wb);
    GET_FN(f_tc_gemm_nn_fused, tc_gemm_nn_fused);
    GET_FN(f_tc_gemm_nt_fused, tc_gemm_nt_fused);
    GET_FN(f_tc_gemm_tn_splitk_wb, tc_gemm_tn_splitk_wb);
    GET_FN(f_attn_fwd_flash_fp32, attn_fwd_flash_fp32);
    GET_FN(f_attn_bwd_dq_flash_fp32, attn_bwd_dq_flash_fp32);
    GET_FN(f_attn_bwd_dkv_flash_fp32, attn_bwd_dkv_flash_fp32);
    GET_FN(f_tc_attn_fwd_flash, tc_attn_fwd_flash);
    GET_FN(f_tc_attn_bwd_dq_flash, tc_attn_bwd_dq_flash);
    GET_FN(f_tc_attn_bwd_dkv_flash, tc_attn_bwd_dkv_flash);
    GET_FN(f_ce_fwd_bwd, ce_fwd_bwd);
    GET_FN(f_sum_partial_p1, sum_partial_p1);
    GET_FN(f_sum_sq_partial_p1, sum_sq_partial_p1);
    GET_FN(f_finalize_step_scalars, finalize_step_scalars);
    GET_FN(f_adamw_update_dev, adamw_update_dev);
#undef GET_FN

    size_t P = (size_t)c->layout.total_params;
    size_t N = (size_t)c->N_max;
    size_t D = (size_t)c->D;
    size_t FF = (size_t)c->D_FF;
    size_t V = (size_t)c->V;
    size_t lse_elems = (size_t)c->B_max * (size_t)c->H * (size_t)c->T_max;
    size_t dbg_probs = (size_t)c->H * (size_t)c->T_max * (size_t)c->T_max;
    size_t max_w_scratch = 16 * D * (3 * D);
    if (16 * D * FF > max_w_scratch) max_w_scratch = 16 * D * FF;
    if (32 * D * D > max_w_scratch)  max_w_scratch = 32 * D * D;
    if (4 * V * D > max_w_scratch)   max_w_scratch = 4 * V * D;
    size_t max_bias_cols = 3 * D;
    if (FF > max_bias_cols) max_bias_cols = FF;
    if (V > max_bias_cols)  max_bias_cols = V;

#define ALLOC(ptr, bytes) if (cu_alloc(c, &(ptr), (bytes), #ptr) != 0) { rattle_gpu_destroy(c); return NULL; }
    ALLOC(c->d_params, P * sizeof(float));
    ALLOC(c->d_grads, P * sizeof(float));
    ALLOC(c->d_m, P * sizeof(float));
    ALLOC(c->d_v, P * sizeof(float));
    ALLOC(c->d_decay_mask, P * sizeof(uint8_t));

    ALLOC(c->d_inp, N * sizeof(uint32_t));
    ALLOC(c->d_tgt, N * sizeof(uint32_t));
    ALLOC(c->d_cfg, sizeof(StepConfig));
    ALLOC(c->d_out_scalars, 4 * sizeof(float));

    for (int l = 0; l < c->L; ++l) {
        LayerActs* a = &c->acts[l];
        ALLOC(a->x_in,          N * D * sizeof(float));
        ALLOC(a->ln1_out,       N * D * sizeof(float));
        ALLOC(a->ln1_mean,      N * sizeof(float));
        ALLOC(a->ln1_rstd,      N * sizeof(float));
        ALLOC(a->qkv,           N * 3 * D * sizeof(float));
        ALLOC(a->att_lse,       lse_elems * sizeof(float));
        ALLOC(a->att_out,       N * D * sizeof(float));
        ALLOC(a->x_mid,         N * D * sizeof(float));
        ALLOC(a->ln2_out,       N * D * sizeof(float));
        ALLOC(a->ln2_mean,      N * sizeof(float));
        ALLOC(a->ln2_rstd,      N * sizeof(float));
        ALLOC(a->ff1_pre,       N * FF * sizeof(float));
        ALLOC(a->ff1_act,       N * FF * sizeof(float));
        ALLOC(a->att_probs_dbg, dbg_probs * sizeof(float));
    }

    ALLOC(c->d_x_final,        N * D * sizeof(float));
    ALLOC(c->d_lnf_out,        N * D * sizeof(float));
    ALLOC(c->d_lnf_mean,       N * sizeof(float));
    ALLOC(c->d_lnf_rstd,       N * sizeof(float));
    ALLOC(c->d_logits,         N * V * sizeof(float));
    ALLOC(c->d_row_losses,     N * sizeof(float));

    ALLOC(c->d_d_logits,       N * V * sizeof(float));
    ALLOC(c->d_dx,             N * D * sizeof(float));
    ALLOC(c->d_dx_tmp,         N * D * sizeof(float));
    ALLOC(c->d_d_att_out,      N * D * sizeof(float));
    ALLOC(c->d_att_D,          lse_elems * sizeof(float));
    ALLOC(c->d_d_qkv,          N * 3 * D * sizeof(float));
    ALLOC(c->d_d_ff1_pre,      N * FF * sizeof(float));
    ALLOC(c->d_splitk_scratch, max_w_scratch * sizeof(float));
    ALLOC(c->d_bias_scratch,   (size_t)MAX_SPLIT_K * max_bias_cols * sizeof(float));
    ALLOC(c->d_partials_loss,  64 * sizeof(float));
    ALLOC(c->d_partials_gsq,   64 * sizeof(float));
#undef ALLOC

    for (int s = 0; s < RING_SLOTS; ++s) {
        if (g_cu.MemHostAlloc((void**)&c->h_inp[s], N * sizeof(uint32_t), 0) != CUDA_SUCCESS ||
            g_cu.MemHostAlloc((void**)&c->h_tgt[s], N * sizeof(uint32_t), 0) != CUDA_SUCCESS ||
            g_cu.MemHostAlloc((void**)&c->h_cfg[s], sizeof(StepConfig), 0) != CUDA_SUCCESS ||
            g_cu.MemHostAlloc((void**)&c->h_out_scalars[s], 4 * sizeof(float), 0) != CUDA_SUCCESS ||
            g_cu.EventCreate(&c->slot_done[s], CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) {
            set_error("Pinned host/event allocation failed for ring slot %d", s);
            rattle_gpu_destroy(c);
            return NULL;
        }
    }

    run_zero_f32(c, c->d_m, (int)P);
    run_zero_f32(c, c->d_v, (int)P);
    g_cu.StreamSynchronize(c->stream);
    return c;
}

RLM_API void rattle_gpu_destroy(RattleGpuCtx* c) {
    if (!c) return;
    if (c->cu_ctx) g_cu.CtxSetCurrent(c->cu_ctx);
    invalidate_graphs(c);

    for (int s = 0; s < RING_SLOTS; ++s) {
        if (c->slot_done[s]) g_cu.EventDestroy(c->slot_done[s]);
        if (c->h_inp[s]) g_cu.MemFreeHost(c->h_inp[s]);
        if (c->h_tgt[s]) g_cu.MemFreeHost(c->h_tgt[s]);
        if (c->h_cfg[s]) g_cu.MemFreeHost(c->h_cfg[s]);
        if (c->h_out_scalars[s]) g_cu.MemFreeHost(c->h_out_scalars[s]);
    }

    if (c->acts) {
        for (int l = 0; l < c->L; ++l) {
            LayerActs* a = &c->acts[l];
            cu_free(&a->x_in); cu_free(&a->ln1_out); cu_free(&a->ln1_mean); cu_free(&a->ln1_rstd);
            cu_free(&a->qkv); cu_free(&a->att_lse); cu_free(&a->att_out); cu_free(&a->x_mid);
            cu_free(&a->ln2_out); cu_free(&a->ln2_mean); cu_free(&a->ln2_rstd);
            cu_free(&a->ff1_pre); cu_free(&a->ff1_act); cu_free(&a->att_probs_dbg);
        }
        free(c->acts);
    }
    free(c->layout.layers);

    cu_free(&c->d_params); cu_free(&c->d_grads); cu_free(&c->d_m); cu_free(&c->d_v); cu_free(&c->d_decay_mask);
    cu_free(&c->d_inp); cu_free(&c->d_tgt); cu_free(&c->d_cfg); cu_free(&c->d_out_scalars);
    cu_free(&c->d_x_final); cu_free(&c->d_lnf_out); cu_free(&c->d_lnf_mean); cu_free(&c->d_lnf_rstd);
    cu_free(&c->d_logits); cu_free(&c->d_row_losses);
    cu_free(&c->d_d_logits); cu_free(&c->d_dx); cu_free(&c->d_dx_tmp); cu_free(&c->d_d_att_out);
    cu_free(&c->d_att_D); cu_free(&c->d_d_qkv); cu_free(&c->d_d_ff1_pre);
    cu_free(&c->d_splitk_scratch); cu_free(&c->d_bias_scratch);
    cu_free(&c->d_partials_loss); cu_free(&c->d_partials_gsq);

    if (c->stream) g_cu.StreamDestroy(c->stream);
    if (c->cu_mod) g_cu.ModuleUnload(c->cu_mod);
    if (c->cu_ctx) g_cu.CtxDestroy(c->cu_ctx);
    free(c);
}

RLM_API int32_t rattle_gpu_set_mode(RattleGpuCtx* c, int32_t use_tensor_cores) {
    if (!c) return -1;
    int m = (use_tensor_cores != 0) ? 1 : 0;
    if (c->use_tensor_cores != m) {
        c->use_tensor_cores = m;
        invalidate_graphs(c);
    }
    return 0;
}

RLM_API int32_t rattle_gpu_device_info(RattleGpuCtx* c, char* out_buf, int32_t out_cap) {
    if (!c) return -1;
    int len = (int)strlen(c->dev_info);
    if (out_buf && out_cap > 0) {
        int n = (len < out_cap - 1) ? len : (out_cap - 1);
        memcpy(out_buf, c->dev_info, (size_t)n);
        out_buf[n] = '\0';
        return n;
    }
    return len;
}

RLM_API uint64_t rattle_gpu_vram_bytes(RattleGpuCtx* c) {
    return c ? c->vram_bytes : 0;
}

RLM_API int32_t rattle_gpu_upload_params(RattleGpuCtx* c, const float* params, int32_t n_params) {
    if (!c || !params || n_params != c->layout.total_params) return -1;
    g_cu.StreamSynchronize(c->stream);
    return (g_cu.MemcpyHtoD(c->d_params, params, (size_t)n_params * sizeof(float)) == CUDA_SUCCESS) ? 0 : -1;
}

RLM_API int32_t rattle_gpu_download_params(RattleGpuCtx* c, float* out_params, int32_t n_params) {
    if (!c || !out_params || n_params != c->layout.total_params) return -1;
    g_cu.StreamSynchronize(c->stream);
    return (g_cu.MemcpyDtoH(out_params, c->d_params, (size_t)n_params * sizeof(float)) == CUDA_SUCCESS) ? 0 : -1;
}

RLM_API int32_t rattle_gpu_download_grads(RattleGpuCtx* c, float* out_grads, int32_t n_params) {
    if (!c || !out_grads || n_params != c->layout.total_params) return -1;
    g_cu.StreamSynchronize(c->stream);
    return (g_cu.MemcpyDtoH(out_grads, c->d_grads, (size_t)n_params * sizeof(float)) == CUDA_SUCCESS) ? 0 : -1;
}

RLM_API int32_t rattle_gpu_init_adamw(RattleGpuCtx* c, const uint8_t* decay_mask, int32_t n_params) {
    if (!c || !decay_mask || n_params != c->layout.total_params) return -1;
    g_cu.StreamSynchronize(c->stream);
    if (g_cu.MemcpyHtoD(c->d_decay_mask, decay_mask, (size_t)n_params * sizeof(uint8_t)) != CUDA_SUCCESS) return -1;
    if (run_zero_f32(c, c->d_m, n_params) != 0) return -1;
    if (run_zero_f32(c, c->d_v, n_params) != 0) return -1;
    g_cu.StreamSynchronize(c->stream);
    return 0;
}

/* ============================================================================
 * Core Forward & Backward Compute Sequences (graph-capture safe, zero host sync)
 * ============================================================================ */

static int enqueue_forward_compute(RattleGpuCtx* c, int B, int S, int save_probs_dbg) {
    int N = B * S;

    {
        CUdeviceptr dst = (c->L > 0) ? c->acts[0].x_in : c->d_x_final;
        void* args[] = {&c->d_inp, &c->d_params, &c->layout.off_wte, &c->layout.off_wpe,
                        &dst, &B, &S, &c->D};
        if (g_cu.LaunchKernel(c->f_embed_fwd, ceil_div(N * c->D, 256), 1, 1,
                              256, 1, 1, 0, c->stream, args, NULL) != CUDA_SUCCESS) return -1;
    }

    for (int l = 0; l < c->L; ++l) {
        LayerActs* a = &c->acts[l];
        LayerOffsets* lo = &c->layout.layers[l];
        CUdeviceptr x_next = (l + 1 < c->L) ? c->acts[l + 1].x_in : c->d_x_final;

        if (run_ln_fwd(c, a->x_in, lo->off_ln1_g, lo->off_ln1_b, a->ln1_out, a->ln1_mean, a->ln1_rstd, N) != 0) return -1;
        if (run_gemm_nn_fused(c, a->ln1_out, lo->off_wqkv, lo->off_bqkv, 0, a->qkv, 0, N, c->D, 3 * c->D) != 0) return -1;
        if (run_attn_fwd(c, a, B, S, save_probs_dbg) != 0) return -1;
        if (run_gemm_nn_fused(c, a->att_out, lo->off_wo, lo->off_bo, a->x_in, a->x_mid, 1, N, c->D, c->D) != 0) return -1;
        if (run_ln_fwd(c, a->x_mid, lo->off_ln2_g, lo->off_ln2_b, a->ln2_out, a->ln2_mean, a->ln2_rstd, N) != 0) return -1;
        if (run_gemm_nn_fused(c, a->ln2_out, lo->off_w1, lo->off_b1, a->ff1_act, a->ff1_pre, 2, N, c->D, c->D_FF) != 0) return -1;
        if (run_gemm_nn_fused(c, a->ff1_act, lo->off_w2, lo->off_b2, a->x_mid, x_next, 1, N, c->D_FF, c->D) != 0) return -1;
    }

    if (run_ln_fwd(c, c->d_x_final, c->layout.off_lnf_g, c->layout.off_lnf_b,
                   c->d_lnf_out, c->d_lnf_mean, c->d_lnf_rstd, N) != 0) return -1;
    if (run_gemm_nn_fused(c, c->d_lnf_out, c->layout.off_lm_w, c->layout.off_lm_b,
                          0, c->d_logits, 0, N, c->D, c->V) != 0) return -1;
    return 0;
}

static int enqueue_backward_compute(RattleGpuCtx* c, int B, int S) {
    int N = B * S;

    /* 1. LM head backward (fused dW + dB in 1 GEMM + 1 reduce!) */
    if (run_gemm_tn_wb_overwrite(c, c->d_lnf_out, c->d_d_logits, c->layout.off_lm_w, c->layout.off_lm_b, c->D, N, c->V) != 0) return -1;
    if (run_gemm_nt_fused(c, c->d_d_logits, c->layout.off_lm_w, 0, c->d_dx_tmp, 0, N, c->V, c->D, N) != 0) return -1;

    /* 2. Final LN backward */
    if (run_ln_bwd(c, c->d_dx_tmp, c->d_x_final, c->d_lnf_mean, c->d_lnf_rstd,
                   c->layout.off_lnf_g, c->layout.off_lnf_b, c->d_dx, 0, N) != 0) return -1;

    /* 3. Layers backward */
    for (int l = c->L - 1; l >= 0; --l) {
        LayerActs* a = &c->acts[l];
        LayerOffsets* lo = &c->layout.layers[l];

        if (run_gemm_tn_wb_overwrite(c, a->ff1_act, c->d_dx, lo->off_w2, lo->off_b2, c->D_FF, N, c->D) != 0) return -1;
        if (run_gemm_nt_fused(c, c->d_dx, lo->off_w2, a->ff1_pre, c->d_d_ff1_pre, 1, N, c->D, c->D_FF, N) != 0) return -1;

        if (run_gemm_tn_wb_overwrite(c, a->ln2_out, c->d_d_ff1_pre, lo->off_w1, lo->off_b1, c->D, N, c->D_FF) != 0) return -1;
        if (run_gemm_nt_fused(c, c->d_d_ff1_pre, lo->off_w1, 0, c->d_dx_tmp, 0, N, c->D_FF, c->D, N) != 0) return -1;

        if (run_ln_bwd(c, c->d_dx_tmp, a->x_mid, a->ln2_mean, a->ln2_rstd,
                       lo->off_ln2_g, lo->off_ln2_b, c->d_dx, 1, N) != 0) return -1;

        if (run_gemm_tn_wb_overwrite(c, a->att_out, c->d_dx, lo->off_wo, lo->off_bo, c->D, N, c->D) != 0) return -1;
        if (run_gemm_nt_fused(c, c->d_dx, lo->off_wo, 0, c->d_d_att_out, 0, N, c->D, c->D, N) != 0) return -1;

        if (run_attn_bwd(c, a, B, S) != 0) return -1;

        if (run_gemm_tn_wb_overwrite(c, a->ln1_out, c->d_d_qkv, lo->off_wqkv, lo->off_bqkv, c->D, N, 3 * c->D) != 0) return -1;
        if (run_gemm_nt_fused(c, c->d_d_qkv, lo->off_wqkv, 0, c->d_dx_tmp, 0, N, 3 * c->D, c->D, N) != 0) return -1;

        if (run_ln_bwd(c, c->d_dx_tmp, a->x_in, a->ln1_mean, a->ln1_rstd,
                       lo->off_ln1_g, lo->off_ln1_b, c->d_dx, 1, N) != 0) return -1;
    }

    /* 4. Embeddings backward */
    if (run_embed_bwd(c, B, S) != 0) return -1;
    return 0;
}

static int enqueue_opt_step(RattleGpuCtx* c, int N) {
    int P = c->layout.total_params;
    int n_loss_p = 16;
    int n_gsq_p = 64;

    void* lp_args[] = {&c->d_row_losses, &c->d_partials_loss, &N};
    if (g_cu.LaunchKernel(c->f_sum_partial_p1, (unsigned int)n_loss_p, 1, 1,
                          256, 1, 1, 0, c->stream, lp_args, NULL) != CUDA_SUCCESS) return -1;

    void* gp_args[] = {&c->d_grads, &c->d_partials_gsq, &P};
    if (g_cu.LaunchKernel(c->f_sum_sq_partial_p1, (unsigned int)n_gsq_p, 1, 1,
                          256, 1, 1, 0, c->stream, gp_args, NULL) != CUDA_SUCCESS) return -1;

    void* fin_args[] = {&c->d_partials_loss, &n_loss_p, &N,
                        &c->d_partials_gsq, &n_gsq_p, &c->d_cfg, &c->d_out_scalars};
    if (g_cu.LaunchKernel(c->f_finalize_step_scalars, 1, 1, 1,
                          64, 1, 1, 0, c->stream, fin_args, NULL) != CUDA_SUCCESS) return -1;

    void* ad_args[] = {&c->d_params, &c->d_grads, &c->d_m, &c->d_v,
                       &c->d_decay_mask, &P, &c->d_cfg, &c->d_out_scalars};
    if (g_cu.LaunchKernel(c->f_adamw_update_dev, ceil_div(P, 256), 1, 1,
                          256, 1, 1, 0, c->stream, ad_args, NULL) != CUDA_SUCCESS) return -1;
    return 0;
}

static int ensure_train_graphs(RattleGpuCtx* c, int B, int S) {
    if (c->graph_exec[0] && c->graph_B == B && c->graph_S == S && c->graph_tc_mode == c->use_tensor_cores) {
        return 0;
    }
    invalidate_graphs(c);
    int N = B * S;

    for (int s = 0; s < RING_SLOTS; ++s) {
        CUresult cr = g_cu.StreamBeginCapture(c->stream, CU_STREAM_CAPTURE_MODE_GLOBAL);
        if (cr != CUDA_SUCCESS) {
            set_error("cuStreamBeginCapture_v2 failed (%d)", cr);
            invalidate_graphs(c);
            return -1;
        }
        int ok = 0;
        if (g_cu.MemcpyHtoDAsync(c->d_inp, c->h_inp[s], (size_t)N * sizeof(uint32_t), c->stream) != CUDA_SUCCESS) ok = -1;
        if (ok == 0 && g_cu.MemcpyHtoDAsync(c->d_tgt, c->h_tgt[s], (size_t)N * sizeof(uint32_t), c->stream) != CUDA_SUCCESS) ok = -1;
        if (ok == 0 && g_cu.MemcpyHtoDAsync(c->d_cfg, c->h_cfg[s], sizeof(StepConfig), c->stream) != CUDA_SUCCESS) ok = -1;
        if (ok == 0) ok = enqueue_forward_compute(c, B, S, 0);
        if (ok == 0) ok = run_ce_kernel(c, N, 1);
        if (ok == 0) ok = enqueue_backward_compute(c, B, S);
        if (ok == 0) ok = enqueue_opt_step(c, N);
        if (ok == 0 && g_cu.MemcpyDtoHAsync(c->h_out_scalars[s], c->d_out_scalars, 2 * sizeof(float), c->stream) != CUDA_SUCCESS) ok = -1;

        CUgraph g = NULL;
        cr = g_cu.StreamEndCapture(c->stream, &g);
        if (ok != 0 || cr != CUDA_SUCCESS || !g) {
            if (g) g_cu.GraphDestroy(g);
            set_error("CUDA Graph capture failed (ok=%d, cr=%d)", ok, cr);
            invalidate_graphs(c);
            return -1;
        }
        cr = g_cu.GraphInstantiateWithFlags(&c->graph_exec[s], g, 0);
        g_cu.GraphDestroy(g);
        if (cr != CUDA_SUCCESS || !c->graph_exec[s]) {
            set_error("cuGraphInstantiateWithFlags failed (%d)", cr);
            invalidate_graphs(c);
            return -1;
        }
    }
    c->graph_B = B;
    c->graph_S = S;
    c->graph_tc_mode = c->use_tensor_cores;
    c->ring_idx = 0;
    c->last_slot = 0;
    return 0;
}

/* ============================================================================
 * Public Evaluation, Parity, Training & Profiling APIs
 * ============================================================================ */

RLM_API int32_t rattle_gpu_forward(
    RattleGpuCtx* c,
    const uint32_t* inp,
    const uint32_t* tgt,
    int32_t batch_size,
    int32_t seq_len,
    float* out_logits,
    float* out_loss
) {
    if (!c || !inp || batch_size <= 0 || batch_size > c->B_max || seq_len <= 0 || seq_len > c->T_max) return -1;
    int N = batch_size * seq_len;
    int save_dbg = (batch_size == 1) ? 1 : 0;

    if (g_cu.MemcpyHtoDAsync(c->d_inp, inp, (size_t)N * sizeof(uint32_t), c->stream) != CUDA_SUCCESS) return -1;
    if (enqueue_forward_compute(c, batch_size, seq_len, save_dbg) != 0) return -1;

    if (tgt && out_loss) {
        if (g_cu.MemcpyHtoDAsync(c->d_tgt, tgt, (size_t)N * sizeof(uint32_t), c->stream) != CUDA_SUCCESS) return -1;
        if (run_ce_kernel(c, N, 0) != 0) return -1;
        int n_lp = 16;
        void* lp_args[] = {&c->d_row_losses, &c->d_partials_loss, &N};
        if (g_cu.LaunchKernel(c->f_sum_partial_p1, (unsigned int)n_lp, 1, 1,
                              256, 1, 1, 0, c->stream, lp_args, NULL) != CUDA_SUCCESS) return -1;
        float h_part[16] = {0};
        if (g_cu.StreamSynchronize(c->stream) != CUDA_SUCCESS) return -1;
        if (g_cu.MemcpyDtoH(h_part, c->d_partials_loss, 16 * sizeof(float)) != CUDA_SUCCESS) return -1;
        double sum = 0.0;
        for (int i = 0; i < 16; ++i) sum += (double)h_part[i];
        *out_loss = (float)(sum / (double)N);
    }

    if (out_logits) {
        if (g_cu.StreamSynchronize(c->stream) != CUDA_SUCCESS) return -1;
        if (g_cu.MemcpyDtoH(out_logits, c->d_logits, (size_t)N * (size_t)c->V * sizeof(float)) != CUDA_SUCCESS) return -1;
    } else if (!tgt || !out_loss) {
        if (g_cu.StreamSynchronize(c->stream) != CUDA_SUCCESS) return -1;
    }
    return 0;
}

RLM_API int32_t rattle_gpu_max_upper_tri_attn(
    RattleGpuCtx* c,
    int32_t batch_size,
    int32_t seq_len,
    float* out_max_upper
) {
    if (!c || !out_max_upper || batch_size != 1 || seq_len <= 0 || seq_len > c->T_max) return -1;
    g_cu.StreamSynchronize(c->stream);
    size_t count = (size_t)c->H * (size_t)seq_len * (size_t)seq_len;
    float* host = (float*)malloc(count * sizeof(float));
    if (!host) return -1;
    float max_val = 0.0f;
    for (int l = 0; l < c->L; ++l) {
        if (g_cu.MemcpyDtoH(host, c->acts[l].att_probs_dbg, count * sizeof(float)) != CUDA_SUCCESS) {
            free(host);
            return -1;
        }
        for (int h = 0; h < c->H; ++h) {
            for (int q = 0; q < seq_len; ++q) {
                size_t row_base = ((size_t)h * seq_len + q) * seq_len;
                for (int k = q + 1; k < seq_len; ++k) {
                    float a = fabsf(host[row_base + k]);
                    if (a > max_val) max_val = a;
                }
            }
        }
    }
    free(host);
    *out_max_upper = max_val;
    return 0;
}

RLM_API int32_t rattle_gpu_forward_backward(
    RattleGpuCtx* c,
    const uint32_t* inp,
    const uint32_t* tgt,
    int32_t batch_size,
    int32_t seq_len,
    float* out_logits,
    float* out_loss
) {
    if (!c || !inp || !tgt || batch_size <= 0 || batch_size > c->B_max || seq_len <= 0 || seq_len > c->T_max) return -1;
    int N = batch_size * seq_len;
    if (g_cu.MemcpyHtoDAsync(c->d_inp, inp, (size_t)N * sizeof(uint32_t), c->stream) != CUDA_SUCCESS) return -1;
    if (g_cu.MemcpyHtoDAsync(c->d_tgt, tgt, (size_t)N * sizeof(uint32_t), c->stream) != CUDA_SUCCESS) return -1;
    if (enqueue_forward_compute(c, batch_size, seq_len, 0) != 0) return -1;
    if (run_ce_kernel(c, N, 1) != 0) return -1;
    if (enqueue_backward_compute(c, batch_size, seq_len) != 0) return -1;

    if (out_loss) {
        int n_lp = 16;
        void* lp_args[] = {&c->d_row_losses, &c->d_partials_loss, &N};
        if (g_cu.LaunchKernel(c->f_sum_partial_p1, (unsigned int)n_lp, 1, 1,
                              256, 1, 1, 0, c->stream, lp_args, NULL) != CUDA_SUCCESS) return -1;
    }

    if (g_cu.StreamSynchronize(c->stream) != CUDA_SUCCESS) return -1;

    if (out_loss) {
        float h_part[16] = {0};
        if (g_cu.MemcpyDtoH(h_part, c->d_partials_loss, 16 * sizeof(float)) != CUDA_SUCCESS) return -1;
        double sum = 0.0;
        for (int i = 0; i < 16; ++i) sum += (double)h_part[i];
        *out_loss = (float)(sum / (double)N);
    }
    if (out_logits) {
        if (g_cu.MemcpyDtoH(out_logits, c->d_logits, (size_t)N * (size_t)c->V * sizeof(float)) != CUDA_SUCCESS) return -1;
    }
    return 0;
}

RLM_API int32_t rattle_gpu_train_step(
    RattleGpuCtx* c,
    const uint32_t* inp,
    const uint32_t* tgt,
    int32_t batch_size,
    int32_t seq_len,
    int32_t step_num,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float grad_clip,
    float* out_loss,
    float* out_grad_norm
) {
    if (!c || !inp || !tgt || step_num <= 0) return -1;
    if (batch_size <= 0 || batch_size > c->B_max || seq_len <= 0 || seq_len > c->T_max) return -1;
    if (ensure_train_graphs(c, batch_size, seq_len) != 0) return -1;

    int slot = c->ring_idx % RING_SLOTS;
    c->ring_idx++;
    if (c->slot_pending[slot]) {
        if (g_cu.EventSynchronize(c->slot_done[slot]) != CUDA_SUCCESS) return -1;
        c->slot_pending[slot] = 0;
    }

    int N = batch_size * seq_len;
    memcpy(c->h_inp[slot], inp, (size_t)N * sizeof(uint32_t));
    memcpy(c->h_tgt[slot], tgt, (size_t)N * sizeof(uint32_t));

    StepConfig* cfg = c->h_cfg[slot];
    cfg->lr = lr; cfg->beta1 = beta1; cfg->beta2 = beta2;
    cfg->inv_bc1 = (float)(1.0 / (1.0 - pow((double)beta1, (double)step_num)));
    cfg->inv_bc2 = (float)(1.0 / (1.0 - pow((double)beta2, (double)step_num)));
    cfg->eps = eps; cfg->weight_decay = weight_decay; cfg->grad_clip = grad_clip;

    if (g_cu.GraphLaunch(c->graph_exec[slot], c->stream) != CUDA_SUCCESS) return -1;
    if (g_cu.EventRecord(c->slot_done[slot], c->stream) != CUDA_SUCCESS) return -1;
    c->slot_pending[slot] = 1;
    c->last_slot = slot;

    if (out_loss || out_grad_norm) {
        if (g_cu.EventSynchronize(c->slot_done[slot]) != CUDA_SUCCESS) return -1;
        c->slot_pending[slot] = 0;
        if (out_loss)      *out_loss      = c->h_out_scalars[slot][0];
        if (out_grad_norm) *out_grad_norm = c->h_out_scalars[slot][1];
    }
    return 0;
}

RLM_API int32_t rattle_gpu_last_step_metrics(RattleGpuCtx* c, float* out_loss, float* out_grad_norm) {
    if (!c) return -1;
    if (g_cu.StreamSynchronize(c->stream) != CUDA_SUCCESS) return -1;
    for (int s = 0; s < RING_SLOTS; ++s) c->slot_pending[s] = 0;
    if (out_loss)      *out_loss      = c->h_out_scalars[c->last_slot][0];
    if (out_grad_norm) *out_grad_norm = c->h_out_scalars[c->last_slot][1];
    return 0;
}

RLM_API int32_t rattle_gpu_sync(RattleGpuCtx* c) {
    if (!c) return -1;
    CUresult cr = g_cu.StreamSynchronize(c->stream);
    for (int s = 0; s < RING_SLOTS; ++s) c->slot_pending[s] = 0;
    return (cr == CUDA_SUCCESS) ? 0 : -1;
}

/* ============================================================================
 * Per-Component CUDA Event Profiler
 * ============================================================================ */

static float ev_ms(CUevent a, CUevent b) {
    float ms = 0.0f;
    g_cu.EventElapsedTime(&ms, a, b);
    return ms;
}

RLM_API int32_t rattle_gpu_profile_step(
    RattleGpuCtx* c,
    const uint32_t* inp,
    const uint32_t* tgt,
    int32_t batch_size,
    int32_t seq_len,
    int32_t step_num,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float grad_clip,
    char* out_buf,
    int32_t out_cap
) {
    if (!c || !inp || !tgt || !out_buf || out_cap <= 0) return -1;
    g_cu.StreamSynchronize(c->stream);
    int B = batch_size, S = seq_len, N = B * S;

    StepConfig cfg;
    cfg.lr = lr; cfg.beta1 = beta1; cfg.beta2 = beta2;
    cfg.inv_bc1 = (float)(1.0 / (1.0 - pow((double)beta1, (double)step_num)));
    cfg.inv_bc2 = (float)(1.0 / (1.0 - pow((double)beta2, (double)step_num)));
    cfg.eps = eps; cfg.weight_decay = weight_decay; cfg.grad_clip = grad_clip;
    memcpy(c->h_inp[0], inp, (size_t)N * sizeof(uint32_t));
    memcpy(c->h_tgt[0], tgt, (size_t)N * sizeof(uint32_t));
    memcpy(c->h_cfg[0], &cfg, sizeof(StepConfig));

    CUevent e0, e1;
    g_cu.EventCreate(&e0, CU_EVENT_DEFAULT);
    g_cu.EventCreate(&e1, CU_EVENT_DEFAULT);

    double t_h2d = 0, t_emb_f = 0, t_ln_f = 0, t_gemm_f = 0, t_attn_f = 0, t_ce = 0;
    double t_gemm_dx = 0, t_gemm_dwb = 0, t_ln_b = 0, t_attn_b = 0, t_emb_b = 0, t_opt = 0;

#define TIME_OP(acc, ...) do { \
    g_cu.EventRecord(e0, c->stream); \
    __VA_ARGS__; \
    g_cu.EventRecord(e1, c->stream); \
    g_cu.EventSynchronize(e1); \
    (acc) += (double)ev_ms(e0, e1); \
} while (0)

    TIME_OP(t_h2d, {
        g_cu.MemcpyHtoDAsync(c->d_inp, c->h_inp[0], (size_t)N * sizeof(uint32_t), c->stream);
        g_cu.MemcpyHtoDAsync(c->d_tgt, c->h_tgt[0], (size_t)N * sizeof(uint32_t), c->stream);
        g_cu.MemcpyHtoDAsync(c->d_cfg, c->h_cfg[0], sizeof(StepConfig), c->stream);
    });

    TIME_OP(t_emb_f, {
        CUdeviceptr dst = (c->L > 0) ? c->acts[0].x_in : c->d_x_final;
        void* args[] = {&c->d_inp, &c->d_params, &c->layout.off_wte, &c->layout.off_wpe,
                        &dst, &B, &S, &c->D};
        g_cu.LaunchKernel(c->f_embed_fwd, ceil_div(N * c->D, 256), 1, 1, 256, 1, 1, 0, c->stream, args, NULL);
    });

    for (int l = 0; l < c->L; ++l) {
        LayerActs* a = &c->acts[l];
        LayerOffsets* lo = &c->layout.layers[l];
        CUdeviceptr x_next = (l + 1 < c->L) ? c->acts[l + 1].x_in : c->d_x_final;
        TIME_OP(t_ln_f,   run_ln_fwd(c, a->x_in, lo->off_ln1_g, lo->off_ln1_b, a->ln1_out, a->ln1_mean, a->ln1_rstd, N));
        TIME_OP(t_gemm_f, run_gemm_nn_fused(c, a->ln1_out, lo->off_wqkv, lo->off_bqkv, 0, a->qkv, 0, N, c->D, 3 * c->D));
        TIME_OP(t_attn_f, run_attn_fwd(c, a, B, S, 0));
        TIME_OP(t_gemm_f, run_gemm_nn_fused(c, a->att_out, lo->off_wo, lo->off_bo, a->x_in, a->x_mid, 1, N, c->D, c->D));
        TIME_OP(t_ln_f,   run_ln_fwd(c, a->x_mid, lo->off_ln2_g, lo->off_ln2_b, a->ln2_out, a->ln2_mean, a->ln2_rstd, N));
        TIME_OP(t_gemm_f, run_gemm_nn_fused(c, a->ln2_out, lo->off_w1, lo->off_b1, a->ff1_act, a->ff1_pre, 2, N, c->D, c->D_FF));
        TIME_OP(t_gemm_f, run_gemm_nn_fused(c, a->ff1_act, lo->off_w2, lo->off_b2, a->x_mid, x_next, 1, N, c->D_FF, c->D));
    }
    TIME_OP(t_ln_f,   run_ln_fwd(c, c->d_x_final, c->layout.off_lnf_g, c->layout.off_lnf_b,
                                 c->d_lnf_out, c->d_lnf_mean, c->d_lnf_rstd, N));
    TIME_OP(t_gemm_f, run_gemm_nn_fused(c, c->d_lnf_out, c->layout.off_lm_w, c->layout.off_lm_b,
                                        0, c->d_logits, 0, N, c->D, c->V));
    TIME_OP(t_ce,     run_ce_kernel(c, N, 1));

    TIME_OP(t_gemm_dwb, run_gemm_tn_wb_overwrite(c, c->d_lnf_out, c->d_d_logits, c->layout.off_lm_w, c->layout.off_lm_b, c->D, N, c->V));
    TIME_OP(t_gemm_dx,  run_gemm_nt_fused(c, c->d_d_logits, c->layout.off_lm_w, 0, c->d_dx_tmp, 0, N, c->V, c->D, N));
    TIME_OP(t_ln_b,     run_ln_bwd(c, c->d_dx_tmp, c->d_x_final, c->d_lnf_mean, c->d_lnf_rstd,
                                   c->layout.off_lnf_g, c->layout.off_lnf_b, c->d_dx, 0, N));

    for (int l = c->L - 1; l >= 0; --l) {
        LayerActs* a = &c->acts[l];
        LayerOffsets* lo = &c->layout.layers[l];
        TIME_OP(t_gemm_dwb, run_gemm_tn_wb_overwrite(c, a->ff1_act, c->d_dx, lo->off_w2, lo->off_b2, c->D_FF, N, c->D));
        TIME_OP(t_gemm_dx,  run_gemm_nt_fused(c, c->d_dx, lo->off_w2, a->ff1_pre, c->d_d_ff1_pre, 1, N, c->D, c->D_FF, N));
        TIME_OP(t_gemm_dwb, run_gemm_tn_wb_overwrite(c, a->ln2_out, c->d_d_ff1_pre, lo->off_w1, lo->off_b1, c->D, N, c->D_FF));
        TIME_OP(t_gemm_dx,  run_gemm_nt_fused(c, c->d_d_ff1_pre, lo->off_w1, 0, c->d_dx_tmp, 0, N, c->D_FF, c->D, N));
        TIME_OP(t_ln_b,     run_ln_bwd(c, c->d_dx_tmp, a->x_mid, a->ln2_mean, a->ln2_rstd,
                                       lo->off_ln2_g, lo->off_ln2_b, c->d_dx, 1, N));
        TIME_OP(t_gemm_dwb, run_gemm_tn_wb_overwrite(c, a->att_out, c->d_dx, lo->off_wo, lo->off_bo, c->D, N, c->D));
        TIME_OP(t_gemm_dx,  run_gemm_nt_fused(c, c->d_dx, lo->off_wo, 0, c->d_d_att_out, 0, N, c->D, c->D, N));
        TIME_OP(t_attn_b,   run_attn_bwd(c, a, B, S));
        TIME_OP(t_gemm_dwb, run_gemm_tn_wb_overwrite(c, a->ln1_out, c->d_d_qkv, lo->off_wqkv, lo->off_bqkv, c->D, N, 3 * c->D));
        TIME_OP(t_gemm_dx,  run_gemm_nt_fused(c, c->d_d_qkv, lo->off_wqkv, 0, c->d_dx_tmp, 0, N, 3 * c->D, c->D, N));
        TIME_OP(t_ln_b,     run_ln_bwd(c, c->d_dx_tmp, a->x_in, a->ln1_mean, a->ln1_rstd,
                                       lo->off_ln1_g, lo->off_ln1_b, c->d_dx, 1, N));
    }

    TIME_OP(t_emb_b, run_embed_bwd(c, B, S));
    TIME_OP(t_opt,   enqueue_opt_step(c, N));
#undef TIME_OP

    g_cu.EventDestroy(e0);
    g_cu.EventDestroy(e1);

    double total = t_h2d + t_emb_f + t_ln_f + t_gemm_f + t_attn_f + t_ce
                 + t_gemm_dx + t_gemm_dwb + t_ln_b + t_attn_b + t_emb_b + t_opt;
    int len = snprintf(
        out_buf, (size_t)out_cap,
        "GPU Event Kernel Sum=%.3f ms | H2D=%.3f | EmbF=%.3f | LNF=%.3f | GEMM_F=%.3f | AttnF=%.3f | CE=%.3f | GEMM_dX=%.3f | GEMM_dWB=%.3f | LNB=%.3f | AttnB=%.3f | EmbB=%.3f | Opt=%.3f",
        total, t_h2d, t_emb_f, t_ln_f, t_gemm_f, t_attn_f, t_ce,
        t_gemm_dx, t_gemm_dwb, t_ln_b, t_attn_b, t_emb_b, t_opt
    );
    return (len < out_cap) ? len : (out_cap - 1);
}
