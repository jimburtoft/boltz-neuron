"""K-68: the tiled Pairformer megakernel -- everything between the two triangle-multiplication contractions fused
into ONE NKI kernel, in the token-blocked layout that scales to any N.

Why this shape (measured, K-66 / K-67):
  * the contraction stays `torch.bmm`: it already runs at 58-82 TFLOP/s at 384-704 tokens, the most efficient op in
    the layer;
  * a fully fused kernel cannot reach N >= 384 (the contraction needs a|b for every k, so fitting 192 KB/partition
    forces a 4-channel chunk at N=704 = 32 passes over z);
  * so the win has to come from fusing everything AROUND the two contractions, which is exactly what the shipped
    path does with compiled graphs (K-31 "MID") -- but a kernel can also apply the four K-67 levers:
      1. activation-table phasing: the Scalar Engine reloads its table (1,283 ns) on every change of activation
         function, so each phase uses ONE function;
      2. gamma/beta folded into the weights (one `activation(op=copy, scale=rstd, bias=-mu*rstd)` for LayerNorm);
      3. the folded-beta add as a K=1 accumulating matmul on the PE, not a Vector-Engine pass;
      4. PSUM->SBUF copies spread over ACT / DVE, and the compiler-default DGE (static descriptors serialize onto
         one queue: 0.32x, K-66).

mid_tiled(o, gate, res, mask, wpoT, bpo, wpgT2, wgT2, bpg2, bg2) -- the counterpart of patches._tm_mid:
    o     [C, T] bf16  channel-major, the first contraction's output
    gate  [T, C] bf16  sigmoid(xn1 Wgo1^T) from the prologue kernel
    res   [T, C] bf16  the residual (z into this triangle multiplication)
    mask  [T, 1] bf16
  -> z2    [T, C] bf16  = res + (LN(o^T) Wpo1^T) * gate            (the pair tensor after direction 1)
     gate2 [T, C] bf16  = sigmoid(LN(z2) Wgo2^T)                    (for the second epilogue)
     a2, b2 [C, T] bf16 = (LN(z2) Wp2^T) * sigmoid(LN(z2) Wg2^T) * mask, channel-major for the next bmm
All weights carry folded gamma/beta (see k67_mega_kernel.fold_ln). eps 1e-5, same math as stock.
"""
import nki
import nki.isa as nisa
import nki.language as nl

_P = 128      # tokens per partition tile
_BLK = 512    # tokens per block (one fp32 PSUM bank of moving columns)


@nki.jit
def mid_tiled(o, gate, res, mask, wpoT, bpo, wpgT2, wgT2, bpg2, bg2, dge="auto"):
    C, T = o.shape
    assert C == 128 and T % _BLK == 0
    C3 = wpgT2.shape[1]
    assert C3 == 3 * C
    z2 = nl.ndarray((T, C), dtype=gate.dtype, buffer=nl.shared_hbm)
    gate2 = nl.ndarray((T, C), dtype=gate.dtype, buffer=nl.shared_hbm)
    a2 = nl.ndarray((C, T), dtype=gate.dtype, buffer=nl.shared_hbm)
    b2 = nl.ndarray((C, T), dtype=gate.dtype, buffer=nl.shared_hbm)
    dkw = {"auto": {}, "none": {"dge_mode": nisa.dge_mode.none}, "sw": {"dge_mode": nisa.dge_mode.swdge}}[dge]

    if nl.program_ndim() != 0:
        nprg = nl.num_programs(axes=0)
        pid = nl.program_id(axis=0)
    else:
        nprg = 1
        pid = 0
    nblk = T // _BLK
    per = (nblk + nprg - 1) // nprg

    wpo = nl.ndarray((C, C), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=wpo[0:C, 0:C], src=wpoT[0:C, 0:C])
    wpg = nl.ndarray((C, 3 * C), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=wpg[0:C, 0:3 * C], src=wpgT2[0:C, 0:3 * C])
    wg = nl.ndarray((C, 2 * C), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=wg[0:C, 0:2 * C], src=wgT2[0:C, 0:2 * C])
    bpo_sb = nl.ndarray((1, C), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=bpo_sb[0:1, 0:C], src=bpo[0:1, 0:C])
    bpg_sb = nl.ndarray((1, 3 * C), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=bpg_sb[0:1, 0:3 * C], src=bpg2[0:1, 0:3 * C])
    bg_sb = nl.ndarray((1, 2 * C), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=bg_sb[0:1, 0:2 * C], src=bg2[0:1, 0:2 * C])
    ones = nl.ndarray((1, _P), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(dst=ones[0:1, 0:_P], value=1.0)
    onesb = nl.ndarray((1, _BLK), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(dst=onesb[0:1, 0:_BLK], value=1.0)
    onesc = nl.ndarray((1, C), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(dst=onesc[0:1, 0:C], value=1.0)

    NT = _BLK // _P
    for bi in range(per):
        blk = pid * per + bi
        if blk < nblk:
            t0 = blk * _BLK
            # ---- phase A: LayerNorm statistics of o (no activation function except one rsqrt for the block) ----
            mu = nl.ndarray((_P, NT), dtype=nl.float32, buffer=nl.sbuf)
            rs = nl.ndarray((_P, NT), dtype=nl.float32, buffer=nl.sbuf)
            oT_sb = nl.ndarray((_P, NT, C), dtype=nl.bfloat16, buffer=nl.sbuf)
            o_blk = nl.ndarray((C, _BLK), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=o_blk[0:C, 0:_BLK], src=o[0:C, t0:t0 + _BLK], **dkw)
            for t in range(NT):
                tp = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=tp[0:_P, 0:C], data=o_blk[0:C, t * _P:(t + 1) * _P])
                nisa.tensor_copy(dst=oT_sb[0:_P, t, 0:C], src=tp[0:_P, 0:C],
                                 engine=nisa.scalar_engine if (t % 2) else nisa.vector_engine)
                stt = nl.ndarray((_P, 6), dtype=nl.float32, buffer=nl.sbuf)
                nisa.bn_stats(dst=stt[0:_P, 0:6], data=oT_sb[0:_P, t, 0:C])
                mv = nl.ndarray((_P, 2), dtype=nl.float32, buffer=nl.sbuf)
                nisa.bn_aggr(dst=mv[0:_P, 0:2], data=stt[0:_P, 0:6])
                nisa.tensor_copy(dst=mu[0:_P, t:t + 1], src=mv[0:_P, 0:1], engine=nisa.vector_engine)
                nisa.tensor_scalar(dst=rs[0:_P, t:t + 1], data=mv[0:_P, 1:2], op0=nl.add, operand0=1e-5,
                                   engine=nisa.vector_engine)
            nisa.activation(dst=rs[0:_P, 0:NT], op=nl.rsqrt, data=rs[0:_P, 0:NT])          # ONE rsqrt per block
            nisa.tensor_tensor(dst=mu[0:_P, 0:NT], data1=mu[0:_P, 0:NT], data2=rs[0:_P, 0:NT], op=nl.multiply)
            nisa.tensor_scalar(dst=mu[0:_P, 0:NT], data=mu[0:_P, 0:NT], op0=nl.multiply, operand0=-1.0,
                               engine=nisa.vector_engine)
            # ---- phase B: z2 = res + (LN(o) Wpo^T) * gate ; then LayerNorm statistics of z2 ----
            z2_sb = nl.ndarray((_P, NT, C), dtype=nl.bfloat16, buffer=nl.sbuf)
            mu2 = nl.ndarray((_P, NT), dtype=nl.float32, buffer=nl.sbuf)
            rs2 = nl.ndarray((_P, NT), dtype=nl.float32, buffer=nl.sbuf)
            for t in range(NT):
                r0 = t0 + t * _P
                on = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.activation(dst=on[0:_P, 0:C], op=nl.copy, data=oT_sb[0:_P, t, 0:C], scale=rs[0:_P, t:t + 1],
                                bias=mu[0:_P, t:t + 1])
                tp = nl.ndarray((C, _P), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=tp[0:C, 0:_P], data=on[0:_P, 0:C])
                onT = nl.ndarray((C, _P), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=onT[0:C, 0:_P], src=tp[0:C, 0:_P],
                                 engine=nisa.scalar_engine if (t % 2) else nisa.vector_engine)
                pr = nl.ndarray((_P, C), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=pr[0:_P, 0:C], stationary=ones[0:1, 0:_P], moving=bpo_sb[0:1, 0:C], accumulate=False)
                nisa.nc_matmul(dst=pr[0:_P, 0:C], stationary=onT[0:C, 0:_P], moving=wpo[0:C, 0:C], accumulate=True)
                gt = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=gt[0:_P, 0:C], src=gate[r0:r0 + _P, 0:C], **dkw)
                rs_in = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=rs_in[0:_P, 0:C], src=res[r0:r0 + _P, 0:C], **dkw)
                q = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=q[0:_P, 0:C], data1=pr[0:_P, 0:C], data2=gt[0:_P, 0:C], op=nl.multiply)
                nisa.tensor_tensor(dst=z2_sb[0:_P, t, 0:C], data1=q[0:_P, 0:C], data2=rs_in[0:_P, 0:C], op=nl.add)
                nisa.dma_copy(dst=z2[r0:r0 + _P, 0:C], src=z2_sb[0:_P, t, 0:C], **dkw)
                stt = nl.ndarray((_P, 6), dtype=nl.float32, buffer=nl.sbuf)
                nisa.bn_stats(dst=stt[0:_P, 0:6], data=z2_sb[0:_P, t, 0:C])
                mv = nl.ndarray((_P, 2), dtype=nl.float32, buffer=nl.sbuf)
                nisa.bn_aggr(dst=mv[0:_P, 0:2], data=stt[0:_P, 0:6])
                nisa.tensor_copy(dst=mu2[0:_P, t:t + 1], src=mv[0:_P, 0:1], engine=nisa.vector_engine)
                nisa.tensor_scalar(dst=rs2[0:_P, t:t + 1], data=mv[0:_P, 1:2], op0=nl.add, operand0=1e-5,
                                   engine=nisa.vector_engine)
            nisa.activation(dst=rs2[0:_P, 0:NT], op=nl.rsqrt, data=rs2[0:_P, 0:NT])
            nisa.tensor_tensor(dst=mu2[0:_P, 0:NT], data1=mu2[0:_P, 0:NT], data2=rs2[0:_P, 0:NT], op=nl.multiply)
            nisa.tensor_scalar(dst=mu2[0:_P, 0:NT], data=mu2[0:_P, 0:NT], op0=nl.multiply, operand0=-1.0,
                               engine=nisa.vector_engine)
            # ---- phase C: the next prologue -- LN(z2) -> a2|b2 (channel-major, masked) and gate2 (unmasked) ----
            # The pair mask is binary, so masking xn before the projections equals masking y after them
            # ((0*xn)Wp * sigmoid((0*xn)Wg) = 0), which lets the mask be applied in token-major where it is a
            # per-partition scalar. The gate takes the UNMASKED xn (stock applies no mask to it).
            m_sb = nl.ndarray((_P, NT), dtype=nl.bfloat16, buffer=nl.sbuf)
            for t in range(NT):
                nisa.dma_copy(dst=m_sb[0:_P, t:t + 1], src=mask[t0 + t * _P:t0 + (t + 1) * _P, 0:1], **dkw)
            xT = nl.ndarray((C, _BLK), dtype=nl.bfloat16, buffer=nl.sbuf)
            mT = nl.ndarray((C, _BLK), dtype=nl.bfloat16, buffer=nl.sbuf)       # the token mask on every channel row
            for t in range(NT):
                xn = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.activation(dst=xn[0:_P, 0:C], op=nl.copy, data=z2_sb[0:_P, t, 0:C], scale=rs2[0:_P, t:t + 1],
                                bias=mu2[0:_P, t:t + 1])
                tp = nl.ndarray((C, _P), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=tp[0:C, 0:_P], data=xn[0:_P, 0:C])
                nisa.tensor_copy(dst=xT[0:C, t * _P:(t + 1) * _P], src=tp[0:C, 0:_P],
                                 engine=nisa.scalar_engine if (t % 2) else nisa.vector_engine)
                tpm = nl.ndarray((1, _P), dtype=nl.bfloat16, buffer=nl.psum)     # mask as a row: [1, 128 tokens]
                nisa.nc_transpose(dst=tpm[0:1, 0:_P], data=m_sb[0:_P, t:t + 1])
                mrow = nl.ndarray((1, _P), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=mrow[0:1, 0:_P], src=tpm[0:1, 0:_P], engine=nisa.vector_engine)
                pmk = nl.ndarray((C, _P), dtype=nl.float32, buffer=nl.psum)     # ones column x mask row -> [C, 128]
                nisa.nc_matmul(dst=pmk[0:C, 0:_P], stationary=onesc[0:1, 0:C], moving=mrow[0:1, 0:_P])
                nisa.tensor_copy(dst=mT[0:C, t * _P:(t + 1) * _P], src=pmk[0:C, 0:_P], engine=nisa.vector_engine)
            for h in range(2):
                pp = nl.ndarray((C, _BLK), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=pp[0:C, 0:_BLK], stationary=bpg_sb[0:1, h * C:(h + 1) * C], moving=onesb[0:1, 0:_BLK],
                               accumulate=False)
                nisa.nc_matmul(dst=pp[0:C, 0:_BLK], stationary=wpg[0:C, h * C:(h + 1) * C], moving=xT[0:C, 0:_BLK],
                               accumulate=True)
                pg = nl.ndarray((C, _BLK), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=pg[0:C, 0:_BLK], stationary=bg_sb[0:1, h * C:(h + 1) * C], moving=onesb[0:1, 0:_BLK],
                               accumulate=False)
                nisa.nc_matmul(dst=pg[0:C, 0:_BLK], stationary=wg[0:C, h * C:(h + 1) * C], moving=xT[0:C, 0:_BLK],
                               accumulate=True)
                sg = nl.ndarray((C, _BLK), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.activation(dst=sg[0:C, 0:_BLK], op=nl.sigmoid, data=pg[0:C, 0:_BLK])
                y = nl.ndarray((C, _BLK), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=y[0:C, 0:_BLK], data1=pp[0:C, 0:_BLK], data2=sg[0:C, 0:_BLK], op=nl.multiply)
                nisa.tensor_tensor(dst=y[0:C, 0:_BLK], data1=y[0:C, 0:_BLK], data2=mT[0:C, 0:_BLK], op=nl.multiply)
                nisa.dma_copy(dst=(a2 if h == 0 else b2)[0:C, t0:t0 + _BLK], src=y[0:C, 0:_BLK], **dkw)
            pgo = nl.ndarray((C, _BLK), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=pgo[0:C, 0:_BLK], stationary=bpg_sb[0:1, 2 * C:3 * C], moving=onesb[0:1, 0:_BLK],
                           accumulate=False)
            nisa.nc_matmul(dst=pgo[0:C, 0:_BLK], stationary=wpg[0:C, 2 * C:3 * C], moving=xT[0:C, 0:_BLK],
                           accumulate=True)
            sgo = nl.ndarray((C, _BLK), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.activation(dst=sgo[0:C, 0:_BLK], op=nl.sigmoid, data=pgo[0:C, 0:_BLK])
            for t in range(NT):
                tg = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=tg[0:_P, 0:C], data=sgo[0:C, t * _P:(t + 1) * _P])
                gs = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=gs[0:_P, 0:C], src=tg[0:_P, 0:C], engine=nisa.vector_engine)
                nisa.dma_copy(dst=gate2[t0 + t * _P:t0 + (t + 1) * _P, 0:C], src=gs[0:_P, 0:C], **dkw)
    return z2, gate2, a2, b2
