"""Optional FP16 kernels for the frozen Transformer search copy only."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate(QKV, COS, SIN, OUT, pairs, N: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
    # Each program handles consecutive pairs in Q or K. The head has 32 channels,
    # with channel j paired with j+16. V stays a view of the original projection.
    which = tl.program_id(1)
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = idx < pairs
    token = idx // (D // 2)
    col = (idx // 16 % (D // 32)) * 32 + idx % 16
    src = token * (3 * D) + which * D + col
    dst = which * (pairs * 2) + token * D + col
    pos = idx % (N * (D // 2))
    a = tl.load(QKV + src, valid, 0.)
    b = tl.load(QKV + src + 16, valid, 0.)
    c = tl.load(COS + pos, valid, 0.)
    s = tl.load(SIN + pos, valid, 0.)
    tl.store(OUT + dst, a * c - b * s, valid)
    tl.store(OUT + dst + 16, b * c + a * s, valid)


def rotate(qkv, cos, sin):
    batch, n, _, heads, size = qkv.shape
    qk = qkv.new_empty((2, batch, n, heads, size))
    pairs = batch * n * heads * 16
    _rotate[(triton.cdiv(pairs, 512), 2)](
        qkv, cos, sin, qk, pairs, n, heads * size, 512, enable_fp_fusion=False)
    q, k = qk.unbind(0)
    return q.transpose(1, 2), k.transpose(1, 2)


@triton.jit
def _gate(GU, OUT, count, H: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = idx < count
    src = idx + idx // H * H
    g = tl.load(GU + src, valid, 0.).to(tl.float32)
    u = tl.load(GU + src + H, valid, 0.)
    # Round SiLU to FP16 at the same point as in the original two operators.
    tl.store(OUT + idx, (g * tl.sigmoid(g)).to(tl.float16) * u, valid)


def gate(gate_up):
    h = gate_up.shape[-1] // 2
    out = gate_up.new_empty((*gate_up.shape[:-1], h))
    _gate[(triton.cdiv(out.numel(), 1024),)](gate_up, out, out.numel(), h, 1024)
    return out


@triton.jit
def _add_norm(X, Y, W, SUM, OUT, rows, D: tl.constexpr, EPS: tl.constexpr,
              BLOCK: tl.constexpr, ROWS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, BLOCK)
    offsets = row[:, None] * D + col[None, :]
    valid = (row[:, None] < rows) & (col[None, :] < D)
    x = tl.load(X + offsets, valid, 0.)
    y = tl.load(Y + offsets, valid, 0.)
    total = (x + y).to(tl.float16)
    tl.store(SUM + offsets, total, valid)
    z = total.to(tl.float32)
    scale = tl.rsqrt(tl.sum(z * z, axis=1) / D + EPS)
    weight = tl.load(W + col, col < D, 0.).to(tl.float32)
    tl.store(OUT + offsets, z * scale[:, None] * weight[None, :], valid)


def add_norm(x, update, norm):
    residual, out = torch.empty_like(x), torch.empty_like(x)
    width = x.shape[-1]
    rows = x.numel() // width
    _add_norm[(triton.cdiv(rows, 8),)](
        x, update, norm.weight, residual, out, rows, width, norm.eps,
        triton.next_power_of_2(width), 8)
    return residual, out


@torch.no_grad()
def _refresh(model, incompatible_keys=None):
    # The graph holds pointers to these buffers, including after an optimizer step.
    for block in model.blocks:
        for layer in block.layers:
            phase = (model.xy @ layer.frequency).view_as(layer.rope_cos)
            layer.rope_cos.copy_(phase.cos())
            layer.rope_sin.copy_(phase.sin())


@torch.no_grad()
def _validate_kernels(layer, mode):
    """Compile and check a non-aligned input before any graph capture or learning."""
    device = layer.frequency.device
    rng = torch.Generator(device=device).manual_seed(47)

    def sample(*dims):
        return torch.randn(*dims, generator=rng, device=device, dtype=torch.float16)

    # Use an odd token count to exercise partial blocks.
    n = 13
    if mode != "gate":
        qkv = sample(1, n, 3, layer.heads, 32)
        c, s = layer.rope_cos[:n], layer.rope_sin[:n]
        for actual, source in zip(rotate(qkv, c, s), qkv.unbind(2)[:2]):
            a, b = source.chunk(2, dim=-1)
            expected = torch.cat((a * c - b * s, b * c + a * s), dim=-1).transpose(1, 2)
            torch.testing.assert_close(actual, expected, atol=.002, rtol=.001)
    if mode != "rope":
        gu = sample(1, n, layer.gate_up.out_features)
        g, u = gu.chunk(2, dim=-1)
        torch.testing.assert_close(gate(gu), torch.nn.functional.silu(g) * u, atol=.002, rtol=.001)
    if mode == "all":
        x, y = sample(2, 1, n, layer.heads * 32)
        expected = x + y
        torch.testing.assert_close(add_norm(x, y, layer.ffn_norm), (expected, layer.ffn_norm(expected)),
                                   atol=.005, rtol=.005)


def configure(model, mode):
    """Configure once, after conversion to FP16. Preserve state_dict and deepcopy."""
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Fusion requires a frozen evaluation copy")
    if model.architecture != "transformer" or model.stem.weight.dtype != torch.float16:
        raise ValueError("Fusion requires an FP16 Transformer")
    if mode not in ("rope", "gate", "combined", "all"):
        raise ValueError(f"Unknown fusion mode {mode}")
    for block in model.blocks:
        for layer in block.layers:
            if layer.fusion != "off":
                raise ValueError("Fusion already configured")
            layer.fusion = mode
            if mode != "gate":
                shape = (len(model.xy), layer.heads, 16)
                for name in ("rope_cos", "rope_sin"):
                    layer.register_buffer(name, model.xy.new_empty(shape), persistent=False)
    if mode != "gate":
        _refresh(model)
        model.register_load_state_dict_post_hook(_refresh)
    _validate_kernels(model.blocks[0].layers[0], mode)
