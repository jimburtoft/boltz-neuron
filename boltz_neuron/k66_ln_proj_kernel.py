"""K-66: NKI LayerNorm + projection kernels for the Pairformer pair stack (trn2).

Profiling (K-66) showed the compiled XLA graphs for the triangle-multiplication prologue/epilogue and the pair
transition spend 43-54% of Tensor Engine time on LayerNorm statistics lowered as fp32 K=1 / M=1 matmuls (channels on
partitions) and 9-42% on layout transposes. These kernels keep tokens on partitions for LayerNorm (bn_stats / bn_aggr
on the Vector Engine), do ONE PE transpose per 128 tokens, and emit the projections directly in the layout the next
op needs.

tm_prologue(z, mask, ln_w, ln_b, wpT, wgT):
    z     [T, C=128] bf16 (T = N*N tokens, token-major)
    mask  [T, 1]     bf16 (pair mask)
    ln_w, ln_b [128, C] bf16 (LayerNorm gamma / beta, pre-broadcast over 128 partitions by the caller)
    wpT, wgT [C, 2C] bf16 (p_in.weight.T, g_in.weight.T)
  wgoT  [C, C] bf16 (optional) g_out.weight.T -- when given, the kernel emits the epilogue's output gate
                    sigmoid(xn @ Wgo^T) [T, C] instead of xn, so xn never leaves the chip (tm_epilogue's `gate`).
  -> xn or gate [T, C] bf16
     a   [C, T] bf16, b [C, T] bf16 (y = (xn Wp^T) * sigmoid(xn Wg^T) * mask, channels 0..C-1 / C..2C-1, channel-major)
Same math as boltz_neuron.patches._tm_prologue (eps 1e-5).
"""
import nki
import nki.isa as nisa
import nki.language as nl

_P = 128      # tokens per tile (partitions)
_BLK = 512    # tokens per projection block (one fp32 PSUM bank of moving columns)


@nki.jit
def tm_prologue(z, mask, ln_w, ln_b, wpT, wgT, wgoT=None, dge="auto", nacc=1):
    T, C = z.shape
    assert C == 128 and T % _BLK == 0
    C2 = wpT.shape[1]
    assert C2 == 2 * C
    xno = nl.ndarray((T, C), dtype=z.dtype, buffer=nl.shared_hbm)
    a = nl.ndarray((C, T), dtype=z.dtype, buffer=nl.shared_hbm)
    b = nl.ndarray((C, T), dtype=z.dtype, buffer=nl.shared_hbm)
    # DGE: static descriptors put every transfer on one Sync queue (13.7 ms of serialized DMA at 704 tokens, K-66);
    # the default lets the compiler spread them over the DMA queues.
    # DGE: static descriptors put every transfer on one Sync queue (13.7 ms of serialized DMA at 704 tokens, K-66);
    # swdge (the default here) generates them on GpSimd, which then saturates (99% busy); hwdge uses the Sync / Scalar
    # sequencers' DGE block.
    dkw = {"auto": {}, "none": {"dge_mode": nisa.dge_mode.none}, "hw": {"dge_mode": nisa.dge_mode.hwdge},
           "sw": {"dge_mode": nisa.dge_mode.swdge}}[dge]

    if nl.program_ndim() != 0:
        nprg = nl.num_programs(axes=0)
        pid = nl.program_id(axis=0)
    else:
        nprg = 1
        pid = 0
    assert T % (_BLK * nacc) == 0
    nblk = T // _BLK
    per = (nblk + nprg - 1) // nprg

    # constants: gamma / beta (broadcast over partitions), weights^T (K = input channels on partitions)
    g_sb = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
    be_sb = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=g_sb[0:_P, 0:C], src=ln_w[0:_P, 0:C])
    nisa.dma_copy(dst=be_sb[0:_P, 0:C], src=ln_b[0:_P, 0:C])
    wgo_sb = None
    if wgoT is not None:
        wgo_sb = nl.ndarray((C, C), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=wgo_sb[0:C, 0:C], src=wgoT[0:C, 0:C])
    wp_sb = nl.ndarray((C, C2), dtype=nl.bfloat16, buffer=nl.sbuf)
    wg_sb = nl.ndarray((C, C2), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=wp_sb[0:C, 0:C2], src=wpT[0:C, 0:C2])
    nisa.dma_copy(dst=wg_sb[0:C, 0:C2], src=wgT[0:C, 0:C2])
    ident = nl.shared_identity_matrix(_P, dtype=nl.bfloat16)

    ab_sb = nl.ndarray((C, 2, nacc, _BLK), dtype=nl.bfloat16, buffer=nl.sbuf) if nacc > 1 else None
    for bi in range(per):
        blk = pid * per + bi
        if blk < nblk:
            t0 = blk * _BLK
            acc = blk % nacc
            tp = nl.ndarray((C, _BLK), dtype=nl.bfloat16, buffer=nl.psum)        # xn^T (masked), 4 x 128 tokens
            tpu = nl.ndarray((C, _BLK), dtype=nl.bfloat16, buffer=nl.psum) if wgo_sb is not None else None
            for t in range(_BLK // _P):
                r0 = t0 + t * _P
                zt = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=zt[0:_P, 0:C], src=z[r0:r0 + _P, 0:C], **dkw)
                mt = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=mt[0:_P, 0:1], src=mask[r0:r0 + _P, 0:1], **dkw)
                st = nl.ndarray((_P, 6), dtype=nl.float32, buffer=nl.sbuf)
                nisa.bn_stats(dst=st[0:_P, 0:6], data=zt[0:_P, 0:C])
                mv = nl.ndarray((_P, 2), dtype=nl.float32, buffer=nl.sbuf)
                nisa.bn_aggr(dst=mv[0:_P, 0:2], data=st[0:_P, 0:6])
                rstd = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=rstd[0:_P, 0:1], data=mv[0:_P, 1:2], op0=nl.add, operand0=1e-5)
                nisa.activation(dst=rstd[0:_P, 0:1], op=nl.rsqrt, data=rstd[0:_P, 0:1])
                # xn = (z - mean) * gamma * rstd + beta   (two Vector Engine passes)
                u = nl.ndarray((_P, C), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=u[0:_P, 0:C], data=zt[0:_P, 0:C], op0=nl.subtract,
                                          operand0=mv[0:_P, 0:1], op1=nl.multiply, operand1=g_sb[0:_P, 0:C])
                xn = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=xn[0:_P, 0:C], data=u[0:_P, 0:C], op0=nl.multiply,
                                          operand0=rstd[0:_P, 0:1], op1=nl.add, operand1=be_sb[0:_P, 0:C])
                xm = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=xm[0:_P, 0:C], data=xn[0:_P, 0:C], op0=nl.multiply, operand0=mt[0:_P, 0:1],
                                   engine=nisa.vector_engine)
                nisa.nc_transpose(dst=tp[0:C, t * _P:(t + 1) * _P], data=xm[0:_P, 0:C])
                if wgo_sb is None:
                    nisa.dma_copy(dst=xno[r0:r0 + _P, 0:C], src=xn[0:_P, 0:C], **dkw)
                else:
                    nisa.nc_transpose(dst=tpu[0:C, t * _P:(t + 1) * _P], data=xn[0:_P, 0:C])
            xT = nl.ndarray((C, _BLK), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=xT[0:C, 0:_BLK], src=tp[0:C, 0:_BLK], engine=nisa.scalar_engine)
            if wgo_sb is not None:
                xuT = nl.ndarray((C, _BLK), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=xuT[0:C, 0:_BLK], src=tpu[0:C, 0:_BLK], engine=nisa.vector_engine)
                pgo = nl.ndarray((C, _BLK), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=pgo[0:C, 0:_BLK], stationary=wgo_sb[0:C, 0:C], moving=xuT[0:C, 0:_BLK])
                sgo = nl.ndarray((C, _BLK), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.activation(dst=sgo[0:C, 0:_BLK], op=nl.sigmoid, data=pgo[0:C, 0:_BLK])
                for t in range(_BLK // _P):
                    tg = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.psum)
                    nisa.nc_transpose(dst=tg[0:_P, 0:C], data=sgo[0:C, t * _P:(t + 1) * _P])
                    gs = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=gs[0:_P, 0:C], src=tg[0:_P, 0:C], engine=nisa.vector_engine)
                    nisa.dma_copy(dst=xno[t0 + t * _P:t0 + (t + 1) * _P, 0:C], src=gs[0:_P, 0:C], **dkw)
            for h in range(2):
                pp = nl.ndarray((C, _BLK), dtype=nl.float32, buffer=nl.psum)
                pg = nl.ndarray((C, _BLK), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=pp[0:C, 0:_BLK], stationary=wp_sb[0:C, h * C:(h + 1) * C], moving=xT[0:C, 0:_BLK])
                nisa.nc_matmul(dst=pg[0:C, 0:_BLK], stationary=wg_sb[0:C, h * C:(h + 1) * C], moving=xT[0:C, 0:_BLK])
                sg = nl.ndarray((C, _BLK), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.activation(dst=sg[0:C, 0:_BLK], op=nl.sigmoid, data=pg[0:C, 0:_BLK])
                y = nl.ndarray((C, _BLK), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=y[0:C, 0:_BLK], data1=pp[0:C, 0:_BLK], data2=sg[0:C, 0:_BLK], op=nl.multiply)
                if nacc > 1:
                    nisa.tensor_copy(dst=ab_sb[0:C, h, acc, 0:_BLK], src=y[0:C, 0:_BLK], engine=nisa.scalar_engine)
                else:
                    dst = a if h == 0 else b
                    nisa.dma_copy(dst=dst[0:C, t0:t0 + _BLK], src=y[0:C, 0:_BLK], **dkw)
            if nacc > 1 and acc == nacc - 1:
                g0 = t0 + _BLK - nacc * _BLK
                nisa.dma_copy(dst=a[0:C, g0:g0 + nacc * _BLK], src=ab_sb[0:C, 0, 0:nacc, 0:_BLK], **dkw)
                nisa.dma_copy(dst=b[0:C, g0:g0 + nacc * _BLK], src=ab_sb[0:C, 1, 0:nacc, 0:_BLK], **dkw)

    return xno, a, b

@nki.jit
def tm_epilogue(o, gate, wpoT, ln_w, ln_b, res, dge="auto", nacc=4):
    """trimul epilogue (same math as boltz_neuron.patches._tm_epilogue_res, eps 1e-5):
       o    [C, T] fp32/bf16 channel-major (the bmm output)
       gate [T, C] bf16  = sigmoid(xn @ Wgo^T) precomputed by the prologue kernel (or the caller)
       wpoT [C, C] bf16  = p_out.weight.T
       res  [T, C] bf16  = the residual (z into the trimul)
    -> z_out [T, C] bf16 = res + (LN(o^T) @ Wpo^T) * gate
    LN runs over the channel axis, so each 128-token block is transposed to token-major on the PE first."""
    C, T = o.shape
    assert C == 128 and T % (_BLK * nacc) == 0
    out = nl.ndarray((T, C), dtype=res.dtype, buffer=nl.shared_hbm)
    dkw = {"auto": {}, "none": {"dge_mode": nisa.dge_mode.none}, "sw": {"dge_mode": nisa.dge_mode.swdge}}[dge]
    if nl.program_ndim() != 0:
        nprg = nl.num_programs(axes=0); pid = nl.program_id(axis=0)
    else:
        nprg = 1; pid = 0
    nblk = T // _BLK
    per = (nblk + nprg - 1) // nprg
    g_sb = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
    be_sb = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=g_sb[0:_P, 0:C], src=ln_w[0:_P, 0:C])
    nisa.dma_copy(dst=be_sb[0:_P, 0:C], src=ln_b[0:_P, 0:C])
    wp_sb = nl.ndarray((C, C), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=wp_sb[0:C, 0:C], src=wpoT[0:C, 0:C])
    z_sb = nl.ndarray((_P, nacc, _BLK // _P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
    for bi in range(per):
        blk = pid * per + bi
        if blk < nblk:
            t0 = blk * _BLK
            acc = blk % nacc
            oT = nl.ndarray((C, _BLK), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=oT[0:C, 0:_BLK], src=o[0:C, t0:t0 + _BLK], **dkw)
            xT = nl.ndarray((C, _BLK), dtype=nl.bfloat16, buffer=nl.sbuf)
            for t in range(_BLK // _P):
                r0 = t0 + t * _P
                tp = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=tp[0:_P, 0:C], data=oT[0:C, t * _P:(t + 1) * _P])
                ot = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=ot[0:_P, 0:C], src=tp[0:_P, 0:C], engine=nisa.vector_engine)
                st = nl.ndarray((_P, 6), dtype=nl.float32, buffer=nl.sbuf)
                nisa.bn_stats(dst=st[0:_P, 0:6], data=ot[0:_P, 0:C])
                mv = nl.ndarray((_P, 2), dtype=nl.float32, buffer=nl.sbuf)
                nisa.bn_aggr(dst=mv[0:_P, 0:2], data=st[0:_P, 0:6])
                rstd = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=rstd[0:_P, 0:1], data=mv[0:_P, 1:2], op0=nl.add, operand0=1e-5)
                nisa.activation(dst=rstd[0:_P, 0:1], op=nl.rsqrt, data=rstd[0:_P, 0:1])
                u = nl.ndarray((_P, C), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=u[0:_P, 0:C], data=ot[0:_P, 0:C], op0=nl.subtract,
                                          operand0=mv[0:_P, 0:1], op1=nl.multiply, operand1=g_sb[0:_P, 0:C])
                xn = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=xn[0:_P, 0:C], data=u[0:_P, 0:C], op0=nl.multiply,
                                          operand0=rstd[0:_P, 0:1], op1=nl.add, operand1=be_sb[0:_P, 0:C])
                tp2 = nl.ndarray((C, _P), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=tp2[0:C, 0:_P], data=xn[0:_P, 0:C])
                nisa.tensor_copy(dst=xT[0:C, t * _P:(t + 1) * _P], src=tp2[0:C, 0:_P], engine=nisa.scalar_engine)
            # p_out projection: PSUM [C_out, BLK] channel-major, then transpose back to token-major per 128 tokens
            pp = nl.ndarray((C, _BLK), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=pp[0:C, 0:_BLK], stationary=wp_sb[0:C, 0:C], moving=xT[0:C, 0:_BLK])
            yT = nl.ndarray((C, _BLK), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=yT[0:C, 0:_BLK], src=pp[0:C, 0:_BLK], engine=nisa.scalar_engine)
            for t in range(_BLK // _P):
                r0 = t0 + t * _P
                tp3 = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=tp3[0:_P, 0:C], data=yT[0:C, t * _P:(t + 1) * _P])
                gt = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=gt[0:_P, 0:C], src=gate[r0:r0 + _P, 0:C], **dkw)
                rs = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=rs[0:_P, 0:C], src=res[r0:r0 + _P, 0:C], **dkw)
                pr = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=pr[0:_P, 0:C], data1=tp3[0:_P, 0:C], data2=gt[0:_P, 0:C], op=nl.multiply)
                nisa.tensor_tensor(dst=z_sb[0:_P, acc, t, 0:C], data1=pr[0:_P, 0:C], data2=rs[0:_P, 0:C], op=nl.add)
            if acc == nacc - 1:
                g0 = t0 + _BLK - nacc * _BLK
                for t in range(nacc * _BLK // _P):
                    nisa.dma_copy(dst=out[g0 + t * _P:g0 + (t + 1) * _P, 0:C], src=z_sb[0:_P, t // (_BLK // _P), t % (_BLK // _P), 0:C], **dkw)
    return out
