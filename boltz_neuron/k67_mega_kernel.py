"""K-67: Pairformer megakernel -- one triangle-multiplication direction in ONE NKI kernel, pair tensor resident in SBUF.

The layout that makes every stage agree (K-67):

    partition = the pair tensor's COLUMN index, free = (row, channel)

    z_sb[k, i, c]  "=" z[i, k, c]      (token = i*N + k, so one DMA per row i moves 128 consecutive tokens)

With it:
  * LayerNorm is per token over c, and c is a free axis -> `bn_stats`/`bn_aggr` per partition, NO transpose;
  * the projections need c on partitions, so ONE 128x128 transpose per row gives xn^T[c, k], which is then the
    matmul's *stationary* operand: dst = [k, out_channels] -- already back in the [k, i, c] convention;
  * the contraction o[i, j, c] = sum_k a[i, k, c] b[j, k, c] is, per channel, stationary = b[k, j-block],
    moving = a[k, i-block] -> PSUM[j, i] -- the output keeps the same convention, so the output LayerNorm and the
    HBM write need no transpose either.

Stages (same math as boltz_neuron.patches._tm_prologue + _tm_epilogue_res, eps 1e-5):
  LN(z) -> a|b = (xn Wp^T) * sigmoid(xn Wg^T) * mask  and  gate = sigmoid(xn Wgo^T)
        -> o = contract(a, b)  ->  out = res + (LN(o) Wpo^T) * gate

N <= 128 (one row block) keeps everything resident; larger N needs streaming (follow-up).
"""
import nki
import nki.isa as nisa
import nki.language as nl

_C = 128


@nki.jit
def trimul_mega(z, mask, wpgT, wgT, bpg, bg, wpoT, bpo, wpgT2=None, wgT2=None, bpg2=None, bg2=None,
                wpoT2=None, bpo2=None, outgoing=True, cblk=8, dge="auto"):
    """z, mask: [N*N, C] / [N*N, 1] token-major (token = row*N + col).
    LayerNorm gamma/beta are FOLDED INTO THE WEIGHTS by the caller (see fold_ln):
      wpgT [C, 3C] = (gamma1 * [Wp | Wgo])^T,  wgT [C, 2C] = (gamma1 * Wg)^T,  wpoT [C, C] = (gamma2 * Wpo)^T
      bpg  [128, 3C] = beta1 @ [Wp | Wgo]^T,   bg  [128, 2C] = beta1 @ Wg^T,   bpo [128, C] = beta2 @ Wpo^T
    -> out [N*N, C] bf16 = z + (LN(o) Wpo^T) * sigmoid(LN(z) Wgo^T), same math as _tm_epilogue_res(prologue(z))."""
    T, C = z.shape
    assert C == _C
    N = 1
    while N * N < T:
        N += 1
    assert N * N == T and N <= 128, "trimul_mega: N <= 128 (fully resident form)"
    assert _C % cblk == 0
    out = nl.ndarray((T, C), dtype=z.dtype, buffer=nl.shared_hbm)
    dkw = {"auto": {}, "none": {"dge_mode": nisa.dge_mode.none}, "sw": {"dge_mode": nisa.dge_mode.swdge}}[dge]

    def _dir(W, src, dst, og):
        # ---- resident weights (gamma folded in; beta as an additive per-output-channel row) ----
        wpg = nl.ndarray((_C, 3 * C), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=wpg[0:_C, 0:3 * C], src=W[0][0:_C, 0:3 * C])
        wg = nl.ndarray((_C, 2 * C), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=wg[0:_C, 0:2 * C], src=W[1][0:_C, 0:2 * C])
        wpo = nl.ndarray((_C, C), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=wpo[0:_C, 0:C], src=W[4][0:_C, 0:C])
        bpg_sb = nl.ndarray((_C, 3 * C), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=bpg_sb[0:_C, 0:3 * C], src=W[2][0:_C, 0:3 * C])
        bg_sb = nl.ndarray((_C, 2 * C), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=bg_sb[0:_C, 0:2 * C], src=W[3][0:_C, 0:2 * C])
        bpo_sb = nl.ndarray((_C, C), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=bpo_sb[0:_C, 0:C], src=W[5][0:_C, 0:C])

        # ---- resident activations: z, a|b, gate, o ----
        z_sb = src
        y_sb = nl.ndarray((N, N, 2 * C), dtype=nl.bfloat16, buffer=nl.sbuf)    # a = [..., 0:C], b = [..., C:2C]
        gt_sb = nl.ndarray((N, N, C), dtype=nl.bfloat16, buffer=nl.sbuf)
        o_sb = nl.ndarray((N, N, C), dtype=nl.bfloat16, buffer=nl.sbuf)

        # ---- stage 1: LN(z) -> a|b (masked) and the output gate ----
        # The Scalar Engine reloads its activation table on every change of function (1,283 ns): interleaving rsqrt
        # (LayerNorm) with sigmoid (gates) cost 478 reloads = 306 of 376 us per core (K-67 first version). So the
        # LayerNorm statistics for ALL rows run first (one rsqrt over the whole [col, row] tile), and the per-row loop
        # that follows uses only sigmoid. The statistics are 512 B per partition, so this costs no SBUF.
        rs_sb = nl.ndarray((N, N), dtype=nl.float32, buffer=nl.sbuf)          # rstd per (col, row)
        mu_sb = nl.ndarray((N, N), dtype=nl.float32, buffer=nl.sbuf)

        def _stats(src):
            for i in range(N):
                stt = nl.ndarray((N, 6), dtype=nl.float32, buffer=nl.sbuf)
                nisa.bn_stats(dst=stt[0:N, 0:6], data=src[0:N, i, 0:C])
                mv = nl.ndarray((N, 2), dtype=nl.float32, buffer=nl.sbuf)
                nisa.bn_aggr(dst=mv[0:N, 0:2], data=stt[0:N, 0:6])
                nisa.tensor_copy(dst=mu_sb[0:N, i:i + 1], src=mv[0:N, 0:1], engine=nisa.vector_engine)
                nisa.tensor_scalar(dst=rs_sb[0:N, i:i + 1], data=mv[0:N, 1:2], op0=nl.add, operand0=1e-5,
                                   engine=nisa.vector_engine)
            nisa.activation(dst=rs_sb[0:N, 0:N], op=nl.rsqrt, data=rs_sb[0:N, 0:N])
            nisa.tensor_tensor(dst=mu_sb[0:N, 0:N], data1=mu_sb[0:N, 0:N], data2=rs_sb[0:N, 0:N], op=nl.multiply)
            nisa.tensor_scalar(dst=mu_sb[0:N, 0:N], data=mu_sb[0:N, 0:N], op0=nl.multiply, operand0=-1.0,
                               engine=nisa.vector_engine)

        def _norm(dst, src, row):
            """(x - mean) * rstd in ONE Scalar-Engine instruction (gamma/beta live in the weights)."""
            nisa.activation(dst=dst[0:N, 0:C], op=nl.copy, data=src[0:N, row, 0:C], scale=rs_sb[0:N, row:row + 1],
                            bias=mu_sb[0:N, row:row + 1])

        _stats(z_sb)
        for i in range(N):
            xn = nl.ndarray((N, C), dtype=nl.bfloat16, buffer=nl.sbuf)
            _norm(xn, z_sb, i)
            tp = nl.ndarray((C, N), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_transpose(dst=tp[0:C, 0:N], data=xn[0:N, 0:C])
            xnT = nl.ndarray((C, N), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=xnT[0:C, 0:N], src=tp[0:C, 0:N], engine=nisa.vector_engine)
            pa = nl.ndarray((N, 3 * C), dtype=nl.float32, buffer=nl.psum)      # [p (2C) | gate-out (C)]
            nisa.nc_matmul(dst=pa[0:N, 0:3 * C], stationary=xnT[0:C, 0:N], moving=wpg[0:C, 0:3 * C])
            nisa.tensor_tensor(dst=pa[0:N, 0:3 * C], data1=pa[0:N, 0:3 * C], data2=bpg_sb[0:N, 0:3 * C], op=nl.add)
            pg = nl.ndarray((N, 2 * C), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=pg[0:N, 0:2 * C], stationary=xnT[0:C, 0:N], moving=wg[0:C, 0:2 * C])
            nisa.tensor_tensor(dst=pg[0:N, 0:2 * C], data1=pg[0:N, 0:2 * C], data2=bg_sb[0:N, 0:2 * C], op=nl.add)
            sg = nl.ndarray((N, 2 * C), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.activation(dst=sg[0:N, 0:2 * C], op=nl.sigmoid, data=pg[0:N, 0:2 * C])       # sigmoid only
            nisa.activation(dst=gt_sb[0:N, i, 0:C], op=nl.sigmoid, data=pa[0:N, 2 * C:3 * C])
            pm = nl.ndarray((N, 2 * C), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=pm[0:N, 0:2 * C], data=pa[0:N, 0:2 * C], op0=nl.multiply, operand0=m_sb[0:N, i:i + 1],
                               engine=nisa.vector_engine)
            nisa.tensor_tensor(dst=y_sb[0:N, i, 0:2 * C], data1=pm[0:N, 0:2 * C], data2=sg[0:N, 0:2 * C], op=nl.multiply)

        # ---- stage 2: contraction. outgoing o[i,j,c] = sum_k a[i,k,c] b[j,k,c]; incoming = sum_k a[k,i,c] b[k,j,c] ----
        # outgoing: stationary = b[k, j, c] (k on partitions), moving = a[k, i-range, c] -> PSUM[j, i]
        # incoming: the sum runs over the ROW index, i.e. over the free axis of this layout; transpose a and b first
        #           (one 128x128 PE transpose per (channel, block)) and then the same matmul form applies.
        if not og:
            for c0 in range(0, C, cblk):
                for h in range(2):
                    for c in range(c0, c0 + cblk):
                        tt = nl.ndarray((N, N), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=tt[0:N, 0:N], data=y_sb[0:N, 0:N, h * C + c])
                        nisa.tensor_copy(dst=y_sb[0:N, 0:N, h * C + c], src=tt[0:N, 0:N], engine=nisa.vector_engine)
        for c0 in range(0, C, cblk):
            po = nl.ndarray((N, cblk, N), dtype=nl.float32, buffer=nl.psum)
            for ci in range(cblk):
                c = c0 + ci
                nisa.nc_matmul(dst=po[0:N, ci, 0:N], stationary=y_sb[0:N, 0:N, C + c], moving=y_sb[0:N, 0:N, c])
            for ci in range(cblk):
                eng = (nisa.scalar_engine, nisa.vector_engine)[ci % 2]
                nisa.tensor_copy(dst=o_sb[0:N, 0:N, c0 + ci], src=po[0:N, ci, 0:N], engine=eng)

        # ---- stage 3: LN(o) -> p_out -> * gate -> + z -> HBM (statistics first, then no ACT function at all) ----
        _stats(o_sb)
        for i in range(N):
            on = nl.ndarray((N, C), dtype=nl.bfloat16, buffer=nl.sbuf)
            _norm(on, o_sb, i)
            tp = nl.ndarray((C, N), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_transpose(dst=tp[0:C, 0:N], data=on[0:N, 0:C])
            onT = nl.ndarray((C, N), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=onT[0:C, 0:N], src=tp[0:C, 0:N], engine=nisa.vector_engine)
            pr = nl.ndarray((N, C), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=pr[0:N, 0:C], stationary=onT[0:C, 0:N], moving=wpo[0:C, 0:C])
            nisa.tensor_tensor(dst=pr[0:N, 0:C], data1=pr[0:N, 0:C], data2=bpo_sb[0:N, 0:C], op=nl.add)
            q = nl.ndarray((N, C), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=q[0:N, 0:C], data1=pr[0:N, 0:C], data2=gt_sb[0:N, i, 0:C], op=nl.multiply)
            r = nl.ndarray((N, C), dtype=nl.bfloat16, buffer=nl.sbuf)
            if dst is None:
                nisa.tensor_tensor(dst=r[0:N, 0:C], data1=q[0:N, 0:C], data2=z_sb[0:N, i, 0:C], op=nl.add)
                nisa.dma_copy(dst=out[i * N:(i + 1) * N, 0:C], src=r[0:N, 0:C], **dkw)
            else:
                nisa.tensor_tensor(dst=dst[0:N, i, 0:C], data1=q[0:N, 0:C], data2=z_sb[0:N, i, 0:C], op=nl.add)

    # ---- load z and the mask once; run one or both directions with z resident in SBUF ----
    za_sb = nl.ndarray((N, N, C), dtype=nl.bfloat16, buffer=nl.sbuf)
    for i in range(N):
        nisa.dma_copy(dst=za_sb[0:N, i, 0:C], src=z[i * N:(i + 1) * N, 0:C], **dkw)
    m_sb = nl.ndarray((N, N), dtype=nl.float32, buffer=nl.sbuf)
    for i in range(N):
        nisa.dma_copy(dst=m_sb[0:N, i:i + 1], src=mask[i * N:(i + 1) * N, 0:1], **dkw)
    if wpgT2 is None:
        _dir((wpgT, wgT, bpg, bg, wpoT, bpo), za_sb, None, outgoing)
    else:
        zb_sb = nl.ndarray((N, N, C), dtype=nl.bfloat16, buffer=nl.sbuf)
        _dir((wpgT, wgT, bpg, bg, wpoT, bpo), za_sb, zb_sb, True)
        _dir((wpgT2, wgT2, bpg2, bg2, wpoT2, bpo2), zb_sb, None, False)
    return out


def fold_ln(tm):
    """torch helper: the 6 folded weight tensors trimul_mega takes, from a TriangleMultiplication module.
    LN(x) W^T = ((x - mean) * rstd) (gamma*W)^T + beta W^T."""
    import torch
    g1, b1 = tm.norm_in.weight.float(), tm.norm_in.bias.float()
    g2, b2 = tm.norm_out.weight.float(), tm.norm_out.bias.float()
    Wpg = torch.cat([tm.p_in.weight.float(), tm.g_out.weight.float()], 0)          # [3C, C]
    Wg = tm.g_in.weight.float()                                                     # [2C, C]
    Wpo = tm.p_out.weight.float()                                                   # [C, C]
    bc = lambda v: v.reshape(1, -1).expand(128, -1).contiguous().bfloat16()
    return ((Wpg * g1).t().contiguous().bfloat16(), (Wg * g1).t().contiguous().bfloat16(),
            bc(b1 @ Wpg.t()), bc(b1 @ Wg.t()), (Wpo * g2).t().contiguous().bfloat16(), bc(b2 @ Wpo.t()))
