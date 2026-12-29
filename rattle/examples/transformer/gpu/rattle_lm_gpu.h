#ifndef RATTLE_LM_GPU_H
#define RATTLE_LM_GPU_H

#include <stdint.h>

#ifdef _WIN32
#define RLM_API __declspec(dllexport)
#else
#define RLM_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Opaque GPU context holding CUDA Driver (nvcuda.dll) context, SM 7.5 PTX
 * module (compiled zero-install via OpenCL.dll), CUDA Graph ring cache,
 * and pre-allocated device buffers for one Rattle transformer configuration.
 */
typedef struct RattleGpuCtx RattleGpuCtx;

/* Parameter count helper (exact match with src/cpu_ref.rt layout). */
RLM_API int32_t rattle_gpu_param_count(
    int32_t vocab_size,
    int32_t max_seq_len,
    int32_t n_layers,
    int32_t d_model,
    int32_t d_ff
);

/* Create CUDA Driver context on RTX 2060, compile SM 7.5 PTX kernels via
 * OpenCL.dll, load module into nvcuda.dll, and allocate buffers.
 * Returns NULL on failure; call rattle_gpu_last_error() for diagnostic text.
 */
RLM_API RattleGpuCtx* rattle_gpu_create(
    int32_t vocab_size,
    int32_t max_seq_len,
    int32_t n_layers,
    int32_t d_model,
    int32_t n_heads,
    int32_t d_ff,
    int32_t max_batch_size
);

RLM_API void rattle_gpu_destroy(RattleGpuCtx* ctx);

/* Select GEMM precision mode:
 *   0 = Pure IEEE-754 FP32 (register-blocked 64x64x16 coalesced SGEMM + Split-K)
 *   1 = Turing Tensor Core Mixed Precision (mma.sync.aligned.m16n8k8 FP16 inputs
 *       with power-of-2 backward scaling, FP32 accumulation, FP32 master weights,
 *       FP32 FlashAttention / LayerNorm / Cross-Entropy / AdamW)
 */
RLM_API int32_t rattle_gpu_set_mode(RattleGpuCtx* ctx, int32_t use_tensor_cores);

/* Query device info strings & VRAM allocation stats. */
RLM_API int32_t rattle_gpu_device_info(
    RattleGpuCtx* ctx,
    char* out_buf,
    int32_t out_cap
);

RLM_API uint64_t rattle_gpu_vram_bytes(RattleGpuCtx* ctx);

/* Copy last error string into out_buf (NUL-terminated), returns length. */
RLM_API int32_t rattle_gpu_last_error(char* out_buf, int32_t out_cap);

/* Upload/download flat fp32 parameter vector [total_params]. */
RLM_API int32_t rattle_gpu_upload_params(
    RattleGpuCtx* ctx,
    const float* params,
    int32_t n_params
);

RLM_API int32_t rattle_gpu_download_params(
    RattleGpuCtx* ctx,
    float* out_params,
    int32_t n_params
);

/* Download flat fp32 gradient vector [total_params] after forward_backward. */
RLM_API int32_t rattle_gpu_download_grads(
    RattleGpuCtx* ctx,
    float* out_grads,
    int32_t n_params
);

/* Upload AdamW weight-decay mask [total_params] (1 = apply decay, 0 = no decay)
 * and zero Adam moments m, v.
 */
RLM_API int32_t rattle_gpu_init_adamw(
    RattleGpuCtx* ctx,
    const uint8_t* decay_mask,
    int32_t n_params
);

/* Forward pass only (for eval, inference, causal perturbation checks).
 * inp: [batch * seq_len] token IDs (uint32)
 * tgt: optional [batch * seq_len] target IDs (may be NULL if out_loss is NULL)
 * out_logits: optional [batch * seq_len * vocab_size] fp32 output (may be NULL)
 * out_loss: optional scalar mean cross-entropy loss (may be NULL)
 */
RLM_API int32_t rattle_gpu_forward(
    RattleGpuCtx* ctx,
    const uint32_t* inp,
    const uint32_t* tgt,
    int32_t batch_size,
    int32_t seq_len,
    float* out_logits,
    float* out_loss
);

/* Inspect strict upper-triangle (k > q) max abs attention weight across all
 * layers and heads from the most recent B==1 forward pass.
 */
RLM_API int32_t rattle_gpu_max_upper_tri_attn(
    RattleGpuCtx* ctx,
    int32_t batch_size,
    int32_t seq_len,
    float* out_max_upper
);

/* Exact forward + analytical backward (NO optimizer update, NO clipping).
 * Used for CPU-vs-GPU numerical parity verification.
 */
RLM_API int32_t rattle_gpu_forward_backward(
    RattleGpuCtx* ctx,
    const uint32_t* inp,
    const uint32_t* tgt,
    int32_t batch_size,
    int32_t seq_len,
    float* out_logits,
    float* out_loss
);

/* Full GPU training step via CUDA Graph: forward + CE + analytical backward +
 * on-GPU grad-norm clip + AdamW update.
 * - If out_loss != NULL || out_grad_norm != NULL: synchronizes stream before
 *   returning exact step loss & pre-clip grad L2 norm.
 * - If out_loss == NULL && out_grad_norm == NULL: enqueues asynchronously into
 *   a 4-slot ring-buffered CUDA Graph pipeline (race-free CPU/GPU overlap);
 *   call rattle_gpu_sync() or rattle_gpu_last_step_metrics() to read back.
 */
RLM_API int32_t rattle_gpu_train_step(
    RattleGpuCtx* ctx,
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
);

/* Synchronize GPU stream and fetch the most recently enqueued step's loss & grad norm. */
RLM_API int32_t rattle_gpu_last_step_metrics(
    RattleGpuCtx* ctx,
    float* out_loss,
    float* out_grad_norm
);

/* Run one non-graphed profiling step with CUDA Events (no weight corruption if
 * called before resetting weights) and write a human-readable per-component
 * millisecond breakdown into out_buf.
 */
RLM_API int32_t rattle_gpu_profile_step(
    RattleGpuCtx* ctx,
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
);

/* Synchronize GPU stream (cuStreamSynchronize) for exact wall-clock timing. */
RLM_API int32_t rattle_gpu_sync(RattleGpuCtx* ctx);

#ifdef __cplusplus
}
#endif

#endif /* RATTLE_LM_GPU_H */
