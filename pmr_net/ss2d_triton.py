"""Authentic 4-Direction 2D Selective State-Space Model (SS2D / Mamba) in pure Triton.

Zero nvcc / mamba_ssm wheel dependency — runs natively on PyTorch 2.11+cu128 & Blackwell sm_120.
Implements the exact Mamba / VMamba discrete selective scan across 4 2D scan directions
(row-fwd, row-bwd, col-fwd, col-bwd) with O(HW * D * N) linear complexity and exact autograd
backward verified against pure-PyTorch reference.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from .model_v5 import ChannelLayerNorm2d


@triton.jit
def _ssm_fwd_kernel(
    u_ptr,
    dt_ptr,
    A_ptr,
    B_ptr,
    C_ptr,
    D_ptr,
    y_ptr,
    h_ptr,
    B_total: tl.constexpr,
    D_dim: tl.constexpr,
    L_len,
    N_state: tl.constexpr,
    SAVE_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offs < D_dim
    n_offs = tl.arange(0, N_state)

    # Load A[d, n] (D, N) and D[d] (D,) into registers
    a_val = tl.load(A_ptr + d_offs[:, None] * N_state + n_offs[None, :], mask=d_mask[:, None], other=0.0).to(tl.float32)
    d_skip = tl.load(D_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

    # State register [BLOCK_D, N_state]
    h = tl.zeros((BLOCK_D, N_state), dtype=tl.float32)

    base_u = pid_b * D_dim * L_len
    base_bc = pid_b * N_state * L_len
    base_h = pid_b * D_dim * L_len * N_state

    for t in range(0, L_len):
        u_t = tl.load(u_ptr + base_u + d_offs * L_len + t, mask=d_mask, other=0.0).to(tl.float32)
        dt_t = tl.load(dt_ptr + base_u + d_offs * L_len + t, mask=d_mask, other=0.0).to(tl.float32)
        b_t = tl.load(B_ptr + base_bc + n_offs * L_len + t).to(tl.float32)
        c_t = tl.load(C_ptr + base_bc + n_offs * L_len + t).to(tl.float32)

        a_bar = tl.exp(dt_t[:, None] * a_val)
        b_bar_u = (dt_t * u_t)[:, None] * b_t[None, :]
        h = a_bar * h + b_bar_u

        if SAVE_H:
            h_idx = base_h + (d_offs[:, None] * L_len + t) * N_state + n_offs[None, :]
            tl.store(h_ptr + h_idx, h, mask=d_mask[:, None])

        y_t = tl.sum(h * c_t[None, :], axis=1) + d_skip * u_t
        tl.store(y_ptr + base_u + d_offs * L_len + t, y_t, mask=d_mask)


@triton.jit
def _ssm_bwd_kernel(
    u_ptr,
    dt_ptr,
    A_ptr,
    B_ptr,
    C_ptr,
    D_ptr,
    h_ptr,
    dy_ptr,
    du_ptr,
    ddt_ptr,
    dA_ptr,
    dB_ptr,
    dC_ptr,
    dD_ptr,
    B_total: tl.constexpr,
    D_dim: tl.constexpr,
    L_len,
    N_state: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offs < D_dim
    n_offs = tl.arange(0, N_state)

    a_val = tl.load(A_ptr + d_offs[:, None] * N_state + n_offs[None, :], mask=d_mask[:, None], other=0.0).to(tl.float32)
    d_skip = tl.load(D_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

    dh_next = tl.zeros((BLOCK_D, N_state), dtype=tl.float32)
    da_acc = tl.zeros((BLOCK_D, N_state), dtype=tl.float32)
    dd_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    base_u = pid_b * D_dim * L_len
    base_bc = pid_b * N_state * L_len
    base_h = pid_b * D_dim * L_len * N_state

    for rev in range(0, L_len):
        t = L_len - 1 - rev
        u_t = tl.load(u_ptr + base_u + d_offs * L_len + t, mask=d_mask, other=0.0).to(tl.float32)
        dt_t = tl.load(dt_ptr + base_u + d_offs * L_len + t, mask=d_mask, other=0.0).to(tl.float32)
        dy_t = tl.load(dy_ptr + base_u + d_offs * L_len + t, mask=d_mask, other=0.0).to(tl.float32)
        b_t = tl.load(B_ptr + base_bc + n_offs * L_len + t).to(tl.float32)
        c_t = tl.load(C_ptr + base_bc + n_offs * L_len + t).to(tl.float32)

        h_idx = base_h + (d_offs[:, None] * L_len + t) * N_state + n_offs[None, :]
        h_t = tl.load(h_ptr + h_idx, mask=d_mask[:, None], other=0.0).to(tl.float32)
        if t > 0:
            h_prev_idx = base_h + (d_offs[:, None] * L_len + (t - 1)) * N_state + n_offs[None, :]
            h_prev = tl.load(h_ptr + h_prev_idx, mask=d_mask[:, None], other=0.0).to(tl.float32)
        else:
            h_prev = tl.zeros((BLOCK_D, N_state), dtype=tl.float32)

        dh = dy_t[:, None] * c_t[None, :] + dh_next
        a_bar = tl.exp(dt_t[:, None] * a_val)

        # Accumulate parameter grads
        dd_acc += dy_t * u_t
        da_acc += dh * a_bar * h_prev * dt_t[:, None]

        # Per-timestep input grads
        du_t = dy_t * d_skip + tl.sum(dh * (dt_t[:, None] * b_t[None, :]), axis=1)
        ddt_t = tl.sum(dh * (a_val * a_bar * h_prev + b_t[None, :] * u_t[:, None]), axis=1)
        tl.store(du_ptr + base_u + d_offs * L_len + t, du_t, mask=d_mask)
        tl.store(ddt_ptr + base_u + d_offs * L_len + t, ddt_t, mask=d_mask)

        # Reduce across BLOCK_D and atomically add to dB[pid_b, n, t] and dC[pid_b, n, t]
        dc_t = tl.sum(tl.where(d_mask[:, None], dy_t[:, None] * h_t, 0.0), axis=0)
        db_t = tl.sum(tl.where(d_mask[:, None], dh * (dt_t * u_t)[:, None], 0.0), axis=0)
        tl.atomic_add(dC_ptr + base_bc + n_offs * L_len + t, dc_t)
        tl.atomic_add(dB_ptr + base_bc + n_offs * L_len + t, db_t)

        dh_next = dh * a_bar

    # Atomically accumulate dA[d, n] and dD[d] across pid_b
    tl.atomic_add(dA_ptr + d_offs[:, None] * N_state + n_offs[None, :], da_acc, mask=d_mask[:, None])
    tl.atomic_add(dD_ptr + d_offs, dd_acc, mask=d_mask)


class _SelectiveScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, dt, A, B, C, D):
        # u, dt: (B_tot, D, L); A: (D, N); B, C: (B_tot, N, L); D: (D,)
        u_f = u.contiguous().float()
        dt_f = dt.contiguous().float()
        A_f = A.contiguous().float()
        B_f = B.contiguous().float()
        C_f = C.contiguous().float()
        D_f = D.contiguous().float()

        B_tot, D_dim, L_len = u_f.shape
        N_state = A_f.shape[1]
        y = torch.empty_like(u_f)
        need_bwd = any(ctx.needs_input_grad)
        h = torch.empty((B_tot, D_dim, L_len, N_state), device=u_f.device, dtype=torch.float32) if need_bwd else torch.empty(1, device=u_f.device, dtype=torch.float32)

        BLOCK_D = 32
        grid = (B_tot, triton.cdiv(D_dim, BLOCK_D))
        _ssm_fwd_kernel[grid](
            u_f, dt_f, A_f, B_f, C_f, D_f, y, h,
            B_total=B_tot, D_dim=D_dim, L_len=L_len, N_state=N_state,
            SAVE_H=need_bwd, BLOCK_D=BLOCK_D,
            num_warps=4,
        )
        if need_bwd:
            ctx.save_for_backward(u_f, dt_f, A_f, B_f, C_f, D_f, h)
        ctx.in_dtype = u.dtype
        return y.to(dtype=u.dtype)

    @staticmethod
    def backward(ctx, dy):
        u_f, dt_f, A_f, B_f, C_f, D_f, h = ctx.saved_tensors
        dy_f = dy.contiguous().float()
        B_tot, D_dim, L_len = u_f.shape
        N_state = A_f.shape[1]

        du = torch.empty_like(u_f)
        ddt = torch.empty_like(dt_f)
        dA = torch.zeros_like(A_f)
        dB = torch.zeros_like(B_f)
        dC = torch.zeros_like(C_f)
        dD = torch.zeros_like(D_f)

        BLOCK_D = 32
        grid = (B_tot, triton.cdiv(D_dim, BLOCK_D))
        _ssm_bwd_kernel[grid](
            u_f, dt_f, A_f, B_f, C_f, D_f, h, dy_f,
            du, ddt, dA, dB, dC, dD,
            B_total=B_tot, D_dim=D_dim, L_len=L_len, N_state=N_state,
            BLOCK_D=BLOCK_D,
            num_warps=4,
        )
        return (
            du.to(ctx.in_dtype),
            ddt.to(ctx.in_dtype),
            dA.to(A_f.dtype),
            dB.to(ctx.in_dtype),
            dC.to(ctx.in_dtype),
            dD.to(D_f.dtype),
        )


@torch.compiler.disable
def selective_scan_triton(u, dt, A, B, C, D):
    return _SelectiveScanFn.apply(u, dt, A, B, C, D)


class SS2D(nn.Module):
    """4-Direction 2D Selective State-Space Module (VMamba / MambaIR exact formulation)."""

    def __init__(self, d_model: int, d_state: int = 16, expand: float = 1.5, dt_rank: int | None = None):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(round(d_model * expand))
        self.dt_rank = dt_rank or max(16, math.ceil(d_model / 16))

        # Input projection splits into scan path x and multiplicative gate z
        self.in_proj = nn.Conv2d(d_model, self.d_inner * 2, kernel_size=1, bias=False)
        self.dw_conv = nn.Conv2d(self.d_inner, self.d_inner, kernel_size=3, padding=1, groups=self.d_inner, bias=True)

        # Shared input-dependent (dt_rank, B, C) projections for each of the 4 scan directions
        self.x_proj = nn.Linear(self.d_inner, 4 * (self.dt_rank + 2 * d_state), bias=False)
        self.dt_projs = nn.ModuleList([nn.Linear(self.dt_rank, self.d_inner, bias=True) for _ in range(4)])

        # Initialize dt bias so softplus(dt) starts in [0.001, 0.1] (standard Mamba init)
        for proj in self.dt_projs:
            dt_init = torch.exp(torch.rand(self.d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
            inv_sp = dt_init + torch.log(-torch.expm1(-dt_init))
            with torch.no_grad():
                proj.bias.copy_(inv_sp)

        # HiPPO-inspired log-A initialization (negative real eigenvalues -> guaranteed stability!)
        a_init = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(a_init))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        self.out_norm = ChannelLayerNorm2d(self.d_inner)
        self.out_proj = nn.Conv2d(self.d_inner, d_model, kernel_size=1, bias=True)
        # Zero-init residual projection (exact apples-to-apples parity with _GlobalMDTAAxial!)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        L = h * w
        xz = self.in_proj(x)
        x_s, z = xz.chunk(2, dim=1)
        x_s = F.silu(self.dw_conv(x_s))

        # Construct 4 directional 1D sequences: [row-fwd, row-bwd, col-fwd, col-bwd] -> (B*4, D_in, L)
        x_row = x_s.reshape(b, self.d_inner, L)
        x_col = x_s.transpose(2, 3).contiguous().reshape(b, self.d_inner, L)
        xs = torch.stack([x_row, torch.flip(x_row, dims=[-1]), x_col, torch.flip(x_col, dims=[-1])], dim=1)  # (B, 4, D, L)

        # Project input-dependent (dt, B, C) per direction
        # Compute on (B, L, D) once and gather in the 4 scan orders
        x_row_t = x_row.transpose(1, 2)  # (B, L, D)
        proj_all = self.x_proj(x_row_t).view(b, L, 4, self.dt_rank + 2 * self.d_state)  # (B, L, 4, R+2N)
        # Reorder directions 1 (row-bwd), 2 (col-fwd), 3 (col-bwd)
        p0 = proj_all[:, :, 0, :]
        p1 = torch.flip(proj_all[:, :, 1, :], dims=[1])
        p2_hw = proj_all[:, :, 2, :].view(b, h, w, -1).transpose(1, 2).contiguous().view(b, L, -1)
        p3_hw = torch.flip(proj_all[:, :, 3, :].view(b, h, w, -1).transpose(1, 2).contiguous().view(b, L, -1), dims=[1])

        dts, Bs, Cs = [], [], []
        for idx, p_dir in enumerate((p0, p1, p2_hw, p3_hw)):
            dt_r, B_d, C_d = torch.split(p_dir, [self.dt_rank, self.d_state, self.d_state], dim=-1)
            dt_d = F.softplus(self.dt_projs[idx](dt_r)).transpose(1, 2)  # (B, D, L)
            dts.append(dt_d)
            Bs.append(B_d.transpose(1, 2))  # (B, N, L)
            Cs.append(C_d.transpose(1, 2))  # (B, N, L)

        u_cat = xs.reshape(b * 4, self.d_inner, L)
        dt_cat = torch.stack(dts, dim=1).reshape(b * 4, self.d_inner, L)
        B_cat = torch.stack(Bs, dim=1).reshape(b * 4, self.d_state, L)
        C_cat = torch.stack(Cs, dim=1).reshape(b * 4, self.d_state, L)
        A = -torch.exp(self.A_log.float())

        y_cat = selective_scan_triton(u_cat, dt_cat, A, B_cat, C_cat, self.D)
        y_dirs = y_cat.view(b, 4, self.d_inner, L)

        # Merge all 4 scan directions back into 2D spatial layout
        y0 = y_dirs[:, 0].view(b, self.d_inner, h, w)
        y1 = torch.flip(y_dirs[:, 1], dims=[-1]).view(b, self.d_inner, h, w)
        y2 = y_dirs[:, 2].view(b, self.d_inner, w, h).transpose(2, 3)
        y3 = torch.flip(y_dirs[:, 3], dims=[-1]).view(b, self.d_inner, w, h).transpose(2, 3)

        y = (y0 + y1 + y2 + y3) * 0.25
        y = self.out_norm(y) * F.silu(z)
        return self.out_proj(y)


class SS2DBottleneckBlock(nn.Module):
    """Pre-Norm 2D Selective State-Space Bottleneck Block (drop-in replacement for _GlobalMDTAAxial)."""

    def __init__(self, channels: int, d_state: int = 16, expand: float = 1.5):
        super().__init__()
        self.norm = ChannelLayerNorm2d(channels)
        self.ss2d = SS2D(d_model=channels, d_state=d_state, expand=expand)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ss2d(self.norm(x))


def _test_exactness_and_speed():
    import time

    dev = torch.device("cuda")
    torch.manual_seed(42)

    # 1. Exact forward & backward parity vs pure-PyTorch reference loop
    B_tot, D_dim, L_len, N_st = 4, 48, 37, 16
    u = torch.randn(B_tot, D_dim, L_len, device=dev, requires_grad=True)
    dt = F.softplus(torch.randn(B_tot, D_dim, L_len, device=dev) - 2.0).detach().requires_grad_(True)
    A = (-torch.exp(torch.randn(D_dim, N_st, device=dev) * 0.5)).detach().requires_grad_(True)
    B = (torch.randn(B_tot, N_st, L_len, device=dev) * 0.3).detach().requires_grad_(True)
    C = (torch.randn(B_tot, N_st, L_len, device=dev) * 0.3).detach().requires_grad_(True)
    D = torch.randn(D_dim, device=dev, requires_grad=True)
    dy = torch.randn(B_tot, D_dim, L_len, device=dev)

    # PyTorch reference
    u_r, dt_r, A_r, B_r, C_r, D_r = [t.clone().detach().requires_grad_(True) for t in (u, dt, A, B, C, D)]
    h = torch.zeros(B_tot, D_dim, N_st, device=dev)
    ys = []
    for t in range(L_len):
        a_bar = torch.exp(dt_r[:, :, t : t + 1] * A_r.unsqueeze(0))
        h = a_bar * h + (dt_r[:, :, t : t + 1] * u_r[:, :, t : t + 1]) * B_r[:, :, t].unsqueeze(1)
        ys.append((h * C_r[:, :, t].unsqueeze(1)).sum(dim=-1) + D_r.unsqueeze(0) * u_r[:, :, t])
    y_ref = torch.stack(ys, dim=-1)
    (y_ref * dy).sum().backward()

    # Triton implementation
    y_tri = selective_scan_triton(u, dt, A, B, C, D)
    (y_tri * dy).sum().backward()

    print("=== Triton SS2D Forward/Backward Exactness Check ===")
    print(f"  fwd max err : {(y_tri - y_ref).abs().max().item():.3e}")
    for nm, gt, gr in [
        ("du ", u.grad, u_r.grad),
        ("ddt", dt.grad, dt_r.grad),
        ("dA ", A.grad, A_r.grad),
        ("dB ", B.grad, B_r.grad),
        ("dC ", C.grad, C_r.grad),
        ("dD ", D.grad, D_r.grad),
    ]:
        err = (gt - gr).abs().max().item()
        print(f"  {nm} max err : {err:.3e}")
        assert err < 1e-3, f"Gradient mismatch in {nm}: {err}"

    # 2. Speed & VRAM benchmark at 768x768 (H/16 = 48x48, BS=2) and 4K (136x240, BS=1)
    blk = SS2DBottleneckBlock(224, d_state=16, expand=1.5).to(dev)
    x_tr = torch.randn(2, 224, 48, 48, device=dev, requires_grad=True)
    for i in range(5):
        if i == 2:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        blk.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = blk(x_tr)
        y.sum().backward()
    torch.cuda.synchronize()
    print(f"  Train 768px H/16 (BS=2, fwd+bwd): {(time.perf_counter()-t0)*1000/3:.2f} ms/block")

    blk.eval()
    x_4k = torch.randn(1, 224, 136, 240, device=dev)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = blk(x_4k)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            _ = blk(x_4k)
        torch.cuda.synchronize()
    print(f"  Infer 4K H/16 (136x240, bf16):    {(time.perf_counter()-t0)*1000/5:.2f} ms/block")
    print("ALL SS2D TRITON CHECKS PASSED!")


if __name__ == "__main__":
    _test_exactness_and_speed()
