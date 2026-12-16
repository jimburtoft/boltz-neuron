"""K-73: the K-68 tiled MID kernel WITHOUT the folded gamma/beta -- bit-faithful to the compiled pair.

K-72 measured the K-68 pair as 3.29 A divergent end-to-end and traced it to a 6.9e-3 per-pair reassociation
amplified ~6.3x per layer by attention over 256 layer applications. A simulator attribution of the three
differences (results/k72/attrib.py, fp64 reference of the compiled order) isolated the cause exactly:

    mask applied AFTER the projections : rel 0.000e+00   (harmless)
    bn_stats/bn_aggr LayerNorm         : rel 0.000e+00   (THE speed lever -- K-66: LN statistics lowered to the
                                                          PE are 43-54% of the compiled pieces' PE time)
    gamma/beta folded into the weights : rel 2.518e-03   (the ENTIRE divergence)

So the speed lever and the divergence are separable. This kernel keeps `bn_stats` and the mask position and
applies gamma/beta explicitly to the normalized tile, exactly as the compiled graph does:

    xn = ((x - mean) * rstd) * gamma + beta        <- one extra Vector-Engine pass, no reordering

K-68's own table says the folding was worth the 1.046x -> 1.062x step, so this should land near 1.06-1.07x on the
pair with zero arithmetic reordering. Weights are the PLAIN (unfolded) ones: wpoT/wpgT2/wgT2 are W^T, and
g1/b1/g2/b2 are the LayerNorm parameters broadcast over 128 partitions.
"""
import nki
import nki.isa as nisa
import nki.language as nl

_P = 128      # tokens per partition tile
_BLK = 512    # tokens per block (one fp32 PSUM bank of moving columns)


@nki.jit
def mid_tiled_faithful(o, gate, res, mask, wpoT, g1, b1, wpgT2, wgT2, g2, b2, dge="auto"):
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
    g1_sb = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
    b1_sb = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=g1_sb[0:_P, 0:C], src=g1[0:_P, 0:C])
    nisa.dma_copy(dst=b1_sb[0:_P, 0:C], src=b1[0:_P, 0:C])
    g2_sb = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
    b2_sb = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=g2_sb[0:_P, 0:C], src=g2[0:_P, 0:C])
    nisa.dma_copy(dst=b2_sb[0:_P, 0:C], src=b2[0:_P, 0:C])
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
                nisa.tensor_copy(dst=oT_sb[0:_P, t, 0:C], src=tp[0:_P, 0:C], engine=nisa.vector_engine)
                stt = nl.ndarray((_P, 6), dtype=nl.float32, buffer=nl.sbuf)
                nisa.bn_stats(dst=stt[0:_P, 0:6], data=oT_sb[0:_P, t, 0:C])
                mv = nl.ndarray((_P, 2), dtype=nl.float32, buffer=nl.sbuf)
                nisa.bn_aggr(dst=mv[0:_P, 0:2], data=stt[0:_P, 0:6])
                nisa.tensor_copy(dst=mu[0:_P, t:t + 1], src=mv[0:_P, 0:1], engine=nisa.vector_engine)
                nisa.tensor_scalar(dst=rs[0:_P, t:t + 1], data=mv[0:_P, 1:2], op0=nl.add, operand0=1e-5,
                                   engine=nisa.vector_engine)
            nisa.activation(dst=rs[0:_P, 0:NT], op=nl.rsqrt, data=rs[0:_P, 0:NT])          # ONE rsqrt per block
            # ---- phase B: z2 = res + (LN(o) Wpo^T) * gate ; then LayerNorm statistics of z2 ----
            z2_sb = nl.ndarray((_P, NT, C), dtype=nl.bfloat16, buffer=nl.sbuf)
            mu2 = nl.ndarray((_P, NT), dtype=nl.float32, buffer=nl.sbuf)
            rs2 = nl.ndarray((_P, NT), dtype=nl.float32, buffer=nl.sbuf)
            for t in range(NT):
                r0 = t0 + t * _P
                onr = nl.ndarray((_P, C), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=onr[0:_P, 0:C], data=oT_sb[0:_P, t, 0:C], op0=nl.subtract,
                                          operand0=mu[0:_P, t:t + 1], op1=nl.multiply, operand1=g1_sb[0:_P, 0:C])
                on = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=on[0:_P, 0:C], data=onr[0:_P, 0:C], op0=nl.multiply,
                                          operand0=rs[0:_P, t:t + 1], op1=nl.add, operand1=b1_sb[0:_P, 0:C])
                tp = nl.ndarray((C, _P), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=tp[0:C, 0:_P], data=on[0:_P, 0:C])
                onT = nl.ndarray((C, _P), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=onT[0:C, 0:_P], src=tp[0:C, 0:_P], engine=nisa.vector_engine)
                pr = nl.ndarray((_P, C), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=pr[0:_P, 0:C], stationary=onT[0:C, 0:_P], moving=wpo[0:C, 0:C], accumulate=False)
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
                xnr = nl.ndarray((_P, C), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=xnr[0:_P, 0:C], data=z2_sb[0:_P, t, 0:C], op0=nl.subtract,
                                          operand0=mu2[0:_P, t:t + 1], op1=nl.multiply, operand1=g2_sb[0:_P, 0:C])
                xn = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=xn[0:_P, 0:C], data=xnr[0:_P, 0:C], op0=nl.multiply,
                                          operand0=rs2[0:_P, t:t + 1], op1=nl.add, operand1=b2_sb[0:_P, 0:C])
                tp = nl.ndarray((C, _P), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=tp[0:C, 0:_P], data=xn[0:_P, 0:C])
                nisa.tensor_copy(dst=xT[0:C, t * _P:(t + 1) * _P], src=tp[0:C, 0:_P], engine=nisa.vector_engine)
                tpm = nl.ndarray((1, _P), dtype=nl.bfloat16, buffer=nl.psum)     # mask as a row: [1, 128 tokens]
                nisa.nc_transpose(dst=tpm[0:1, 0:_P], data=m_sb[0:_P, t:t + 1])
                mrow = nl.ndarray((1, _P), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=mrow[0:1, 0:_P], src=tpm[0:1, 0:_P], engine=nisa.vector_engine)
                pmk = nl.ndarray((C, _P), dtype=nl.float32, buffer=nl.psum)     # ones column x mask row -> [C, 128]
                nisa.nc_matmul(dst=pmk[0:C, 0:_P], stationary=onesc[0:1, 0:C], moving=mrow[0:1, 0:_P])
                nisa.tensor_copy(dst=mT[0:C, t * _P:(t + 1) * _P], src=pmk[0:C, 0:_P], engine=nisa.vector_engine)
            for h in range(2):
                pp = nl.ndarray((C, _BLK), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=pp[0:C, 0:_BLK], stationary=wpg[0:C, h * C:(h + 1) * C], moving=xT[0:C, 0:_BLK],
                               accumulate=False)
                pg = nl.ndarray((C, _BLK), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=pg[0:C, 0:_BLK], stationary=wg[0:C, h * C:(h + 1) * C], moving=xT[0:C, 0:_BLK],
                               accumulate=False)
                sg = nl.ndarray((C, _BLK), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.activation(dst=sg[0:C, 0:_BLK], op=nl.sigmoid, data=pg[0:C, 0:_BLK])
                y = nl.ndarray((C, _BLK), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=y[0:C, 0:_BLK], data1=pp[0:C, 0:_BLK], data2=sg[0:C, 0:_BLK], op=nl.multiply)
                nisa.tensor_tensor(dst=y[0:C, 0:_BLK], data1=y[0:C, 0:_BLK], data2=mT[0:C, 0:_BLK], op=nl.multiply)
                nisa.dma_copy(dst=(a2 if h == 0 else b2)[0:C, t0:t0 + _BLK], src=y[0:C, 0:_BLK], **dkw)
            pgo = nl.ndarray((C, _BLK), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=pgo[0:C, 0:_BLK], stationary=wpg[0:C, 2 * C:3 * C], moving=xT[0:C, 0:_BLK],
                           accumulate=False)
            sgo = nl.ndarray((C, _BLK), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.activation(dst=sgo[0:C, 0:_BLK], op=nl.sigmoid, data=pgo[0:C, 0:_BLK])
            for t in range(NT):
                tg = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=tg[0:_P, 0:C], data=sgo[0:C, t * _P:(t + 1) * _P])
                gs = nl.ndarray((_P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=gs[0:_P, 0:C], src=tg[0:_P, 0:C], engine=nisa.vector_engine)
                nisa.dma_copy(dst=gate2[t0 + t * _P:t0 + (t + 1) * _P, 0:C], src=gs[0:_P, 0:C], **dkw)
    return z2, gate2, a2, b2
