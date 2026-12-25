"""Rattle-emitted PTX v2 DiffusionBlocks Model with Stability Controls,
Detached 2-Pass Local Training, and GPU Multi-Sample Probability Mixture.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import native_v2 as native


class Block(nn.Module):
    def __init__(self, w, h, heads=4):
        super().__init__()
        self.heads = heads
        self.w = w
        self.an = nn.LayerNorm(w)
        self.fn = nn.LayerNorm(w)
        self.qkv = native.Linear(w, 3 * w)
        self.out = native.Linear(w, w)
        self.up = native.Linear(w, h)
        self.down = native.Linear(h, w)

    def forward(self, x, mask):
        B, T, W = x.shape
        h = self.heads
        d = W // h
        q, k, v = self.qkv(self.an(x)).reshape(B, T, 3, h, d).permute(2, 0, 3, 1, 4).unbind(0)
        native.COUNT["attention_matmul_fwd_mac"] += 2 * B * T * T * W
        if torch.is_grad_enabled() and q.requires_grad:
            native.COUNT["attention_matmul_bwd_est_mac"] += 4 * B * T * T * W
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(d)
        scores = scores.masked_fill(~mask, -float("inf"))
        a = torch.softmax(scores, dim=-1) @ v
        x = x + self.out(a.transpose(1, 2).contiguous().reshape(B, T, W))
        return x + self.down(F.relu(self.up(self.fn(x))))


class ModelV2(nn.Module):
    def __init__(self, arm, w, h, t, k, seed):
        super().__init__()
        self.arm = arm
        self.w = w
        self.t = t
        self.k = k
        torch.manual_seed(seed)
        self.emb = nn.Embedding(256, w)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.pos = nn.Parameter(torch.empty(t, w))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(Block(w, h) for _ in range(k if arm == "standard" else 1))
        self.final = nn.LayerNorm(w)
        self.head = native.Linear(w, 256)
        g = torch.Generator().manual_seed(332211 + w)
        cb = torch.randn((256, w), generator=g)
        cb = 0.5 * math.sqrt(w) * F.normalize(cb, dim=-1)
        self.register_buffer("codebook", cb)
        self.register_buffer("time_direction", torch.linspace(-1, 1, w))
        self.register_buffer("ar_mask", torch.ones(t, t, dtype=torch.bool).tril())
        self.register_buffer("db_mask", native.mask(t))

    def clean(self, x):
        return self.emb(x) + self.pos[: x.shape[1]]

    def mixed(self, x, z, tcond):
        T = x.shape[1]
        clean = self.clean(x)
        noisy = z + self.pos[:T] + tcond[:, None, None] * self.time_direction
        return torch.cat([clean, noisy], dim=1)

    def denoise(self, x, z, sigma):
        T = x.shape[1]
        s2 = sigma * sigma
        den = s2 + 0.25
        cskip = 0.25 / den
        cout = sigma * 0.5 / den.sqrt()
        cin = den.rsqrt()
        cnoise = sigma.log() / 4.0
        zero = torch.zeros_like(z)
        scaled = native.blend(z, zero, cin, torch.zeros_like(cin))
        h = self.mixed(x, scaled, cnoise)
        mask = self.db_mask if T == self.t else native.mask(T)
        f = self.final(self.blocks[0](h, mask)[:, T:])
        return native.blend(z, f, cskip, cout)

    def stable_diff_loss(self, x, y, sigma, eps, w_cap=8.0, snr_norm=False):
        """Rattle-stabilized 1-pass DiffusionBlocks loss using GPU db_gpu_stable_edm_weight."""
        clean = self.codebook[y]
        z = native.blend(clean, eps, torch.ones_like(sigma), sigma)
        d = self.denoise(x, z, sigma)
        logits = self.head(d)
        ce = F.cross_entropy(logits.transpose(1, 2), y, reduction="none").mean(1)
        if snr_norm:
            # Bounded high-noise SNR weight in (0, 1] computed via Rattle PTX db_gpu_stable_edm_weight:
            # w_edm = (sigma^2 + 0.25) / (0.25 * sigma^2) => 1 / (0.25 * w_edm) = sigma^2 / (sigma^2 + 0.25)
            w_edm = native.stable_edm_weight(sigma, w_cap=250004.0, sigma_data_sq=0.25)
            w = 1.0 / (0.25 * w_edm)
        else:
            w = native.stable_edm_weight(sigma, w_cap=w_cap, sigma_data_sq=0.25) / w_cap
        return (w * ce).mean()

    def detached_twopass_step(self, x, y, sigma1, eps, w_cap=8.0, snr_norm=False, step_ratio=0.5):
        """Detached 2-Pass DiffusionBlocks: strictly O(1) activation memory (ZERO BPTT across passes).
        Pass 1 computes local gradient and immediately frees its graph via backward().
        Then z2 = stop_grad(euler(z1, d1.detach(), sigma1, sigma2)) runs Pass 2 on the model's
        own self-generated Euler state with a separate local backward().
        """
        clean = self.codebook[y]
        z1 = native.blend(clean, eps, torch.ones_like(sigma1), sigma1)
        d1 = self.denoise(x, z1, sigma1)
        logits1 = self.head(d1)
        ce1 = F.cross_entropy(logits1.transpose(1, 2), y, reduction="none").mean(1)
        if snr_norm:
            w1 = 1.0 / (0.25 * native.stable_edm_weight(sigma1, w_cap=250004.0, sigma_data_sq=0.25))
        else:
            w1 = native.stable_edm_weight(sigma1, w_cap=w_cap, sigma_data_sq=0.25) / w_cap
        loss1 = 0.5 * (w1 * ce1).mean()

        # Detach state BEFORE backward so Pass 1 graph can be freed completely (O(1) peak memory!)
        z1_det = z1.detach()
        d1_det = d1.detach()
        loss1_val = float(loss1.detach())
        loss1.backward()
        del z1, d1, logits1, ce1, w1, loss1

        # Construct self-generated Euler state z2 along the real descending trajectory (zero grad!)
        with torch.no_grad():
            sigma2 = (sigma1 * step_ratio).clamp(min=0.002)
            # Per-example descending Euler via Rattle PTX db_gpu_euler (exact non-expansive kernel!)
            z2_rows = []
            for bi in range(x.shape[0]):
                s_cur = float(sigma1[bi].item())
                s_nxt = min(float(sigma2[bi].item()), s_cur)
                z2_rows.append(native.euler(z1_det[bi : bi + 1], d1_det[bi : bi + 1], s_cur, s_nxt))
            z2 = torch.cat(z2_rows, dim=0).detach()

        # Pass 2: local forward + backward on self-generated state z2 (no BPTT into Pass 1!)
        d2 = self.denoise(x, z2, sigma2)
        logits2 = self.head(d2)
        ce2 = F.cross_entropy(logits2.transpose(1, 2), y, reduction="none").mean(1)
        if snr_norm:
            w2 = 1.0 / (0.25 * native.stable_edm_weight(sigma2, w_cap=250004.0, sigma_data_sq=0.25))
        else:
            w2 = native.stable_edm_weight(sigma2, w_cap=w_cap, sigma_data_sq=0.25) / w_cap
        loss2 = 0.5 * (w2 * ce2).mean()
        loss2_val = float(loss2.detach())
        loss2.backward()
        return loss1_val + loss2_val

    def sample_logits(self, x, eps, steps):
        B = x.shape[0]
        rho = 7.0
        lo = 0.002
        hi = 80.0
        sig = [(hi ** (1.0 / rho) + (lo ** (1.0 / rho) - hi ** (1.0 / rho)) * i / max(1, steps - 1)) ** rho for i in range(steps)]
        sig[0] = 80.0
        sig.append(0.0)
        z = 80.0 * eps
        for a, b in zip(sig, sig[1:]):
            d = self.denoise(x, z, torch.full((B,), a, device=x.device))
            z = native.euler(z, d, a, b)
        return self.head(z)

    def sample_mixture_logp(self, x, ng, draws=4, tau=1.0):
        """Rattle GPU Multi-Sample Probability Mixture using db_gpu_scaled_log_softmax + db_gpu_mix_logprobs."""
        B, T = x.shape
        lp_draws = []
        for _ in range(draws):
            eps = torch.randn((B, T, self.w), generator=ng).cuda()
            logits = self.sample_logits(x, eps, self.k)
            lp_draws.append(native.scaled_log_softmax(logits, tau=tau))
        lp_stack = torch.stack(lp_draws, dim=0).contiguous()
        if draws == 1:
            return lp_stack[0]
        return native.mix_logprobs(lp_stack)
