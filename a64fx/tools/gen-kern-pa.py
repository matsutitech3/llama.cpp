#!/usr/bin/env python3
# Generates ggml/src/ggml-cpu/sdot/kern-pa.inc: hand-scheduled SVE inline-asm versions of kern_p's q4_g64 (packed) 2 x TK loop
# over 64-blocks, the same operations on the same values as kern_p<2, TK, 2, 0> (SCVTF), so results are bit-identical.
#
# Why: dsVI (A64FX PMU) on kern_p 2x12: 14.0k cycles per call, FLA 67% / FLB 64% busy, commit blocked by FP ops 24% / loads 11%.
# clang's code reloads pointers from the stack inside the epilogue and spills a few vectors; the epilogue is one dependent chain
# per (tile, token). Here every register is placed by hand: z0..z(2TK-1) accumulators, then weights / raw / broadcast / temps.
#
# Modes:
#   chain  : the epilogue as kern_p (per unit: SCVTF, load res, FMUL dw*d, FMLA, load ds, FMLA, store), clean registers
#   staged : the products dw*d of the block computed into L1 before its SDOTs (accumulator registers are free then); the
#            epilogue in batches of B units by stage: SCVTF all, load res + dd all, FMAD all, load ds all, FMLA all, store all
#
# Register map (TK <= 12): z0..z(2TK-1) acc (u = 2t + r); z24/z25 w lo (tile 0/1), z26/z27 w hi, z28/z29 raw, z30/z31 x.
# Epilogue reuses z24..z31. p0 = ptrue.s, p1 = ptrue.b.
import sys

def gen(tk, mode, batch=3):
    assert 1 <= tk <= 12
    mode_full = mode
    wpf = "p" in mode.split("_")[1:] if "_" in mode else False
    cvf = "f" in mode.split("_")[1:] if "_" in mode else False
    # z: zero the accumulators with loads from a zero vector (dd + 64) instead of MOV #0 (DUP imm runs on FLA only, LLVM
    #    A64FX model; dsVN: FLA 79% vs FLB 71%); m: lo nibble = AND with a 0x0f mask register (z31, loaded once) instead
    #    of MOVPRFX + AND #0xf (MOVPRFX is a separate FL op on A64FX): one x register (z30), d / ds reloaded per unit
    zl = "z" in mode.split("_")[1:] if "_" in mode else False
    mk = "m" in mode.split("_")[1:] if "_" in mode else False
    # q: weights with one scale + min per 256 (Muse Glimmer 1.5): four 64-blocks of SDOTs into the same accumulators, then one float step. The records then share d over
    #    256 values, and the last even record carries d * sum(q of all 256) @44
    q4 = "q" in mode.split("_")[1:] if "_" in mode else False
    mode = mode.split("_")[0]
    na = 2 * tk
    L = []
    e = L.append
    name = "kern_pa_%s_%d" % (mode_full, tk)
    def xb(t):          # base register for token t's record in the current half
        return ["%[xp]", "x10", "x11"][t // 4]
    def eb(t):          # base for token t's even record of the block being finished
        return ["x12", "x13", "x14"][t // 4]
    def rb(idx):        # res vector idx (16 floats = 64 B): base and mul-vl immediate
        return (["%[res]", "x15", "x16"][idx // 8], idx % 8)
    def db(idx):        # ddbuf vector idx
        return (["%[dd]", "x17", "x9"][idx // 8], idx % 8)
    e("ptrue p0.s")
    e("ptrue p1.b")
    e("add x15, %[res], #512")
    e("add x16, %[res], #1024")
    if mode.startswith("staged"):
        e("add x17, %[dd], #512")
        e("add x9, %[dd], #1024")
    if mk:
        e("ld1rb {z31.b}, p1/z, [%[dd]]")
    e("1:")
    if q4:
        for u in range(na): e("mov z%d.s, #0" % u)
        e("mov x8, #4")
        e("6:")
    # prefetch the next 64-block's records into L1 (pf bit 1)
    e("tbz %w[pf], #0, 2f")
    for o in range(0, 2 * tk * 64, 256):
        e("prfm pldl1keep, [%%[xp], #%d]" % (2 * tk * 64 + o))
    e("2:")
    if wpf:   # the next 64-block's weights (2 x 512 B per tile) into L1
        for o in (512, 768):
            e("prfm pldl1keep, [%%[w0], #%d]" % o)
            e("prfm pldl1keep, [%%[w1], #%d]" % o)
    e("add x10, %[xp], #256")
    e("add x11, %[xp], #512")
    if mode.startswith("staged"):
        # dw * d of this block into ddbuf (z0/z1 = dw, z2.. = d_t, products in z14..z23 rotating)
        e("ld1h {z0.s}, p0/z, [%[s0]]")
        e("ld1h {z1.s}, p0/z, [%[s1]]")
        e("fcvt z0.s, p0/m, z0.h")
        e("fcvt z1.s, p0/m, z1.h")
        for t in range(tk):
            e("ld1rw {z%d.s}, p0/z, [%s, #%d]" % (2 + t, xb(t), (t & 3) * 64 + 36))
        k = 0
        for t in range(tk):
            for r in range(2):
                u = 2 * t + r
                pz = 14 + (k % 10); k += 1
                e("fmul z%d.s, z%d.s, z%d.s" % (pz, r, 2 + t))
                b, i = db(u)
                e("st1w {z%d.s}, p0, [%s, #%d, mul vl]" % (pz, b, i))
    for u in range(0 if q4 else na):
        e(("ld1w {z%d.s}, p0/z, [%%[dd], #1, mul vl]" if zl else "mov z%d.s, #0") % u)
    def lo_unpack(dst, src):
        if mk:
            e("and z%d.d, z%d.d, z31.d" % (dst, src))
        else:
            e("movprfx z%d, z%d" % (dst, src))
            e("and z%d.b, z%d.b, #0xf" % (dst, dst))
    if mode.endswith("2"):
        # pipelined unpack (dsVK: an unpack feeding the next SDOTs costs ~30% at 24 accumulators; kern_p loads raw and unpacks
        # right before each group, exposing load + AND/LSR latency 8 times per 64-block): raw(j+1) is loaded at the start of
        # group lo(j), hi(j) = raw(j) >> 4 at the start of lo(j), lo(j+1) = raw(j+1) & 15 a few tokens into hi(j)
        e("ld1b {z28.b}, p1/z, [%[w0]]")
        e("ld1b {z29.b}, p1/z, [%[w1]]")
        lo_unpack(24, 28)
        lo_unpack(25, 29)
        for idx in range(8):
            h, j = idx // 4, idx % 4
            if j == 0 and h == 1:
                e("add %%[xp], %%[xp], #%d" % (tk * 64))
                e("add x10, %[xp], #256")
                e("add x11, %[xp], #512")
            if j == 0:
                e("tbz %w[pf], #2, 3f")
                e("prfm pldl2strm, [%[w0], %[l2d]]")
                e("prfm pldl2strm, [%[w1], %[l2d]]")
                e("3:")
            for hn in range(2):
                g = j + 4 * hn
                w0r, w1r = (24, 25) if hn == 0 else (26, 27)
                if hn == 0:
                    e("lsr z26.b, z28.b, #4")
                    e("lsr z27.b, z29.b, #4")
                    if idx < 7:
                        e("ld1b {z28.b}, p1/z, [%%[w0], #%d, mul vl]" % (idx + 1))
                        e("ld1b {z29.b}, p1/z, [%%[w1], #%d, mul vl]" % (idx + 1))
                for t in range(tk):
                    if hn == 1 and idx < 7 and t == min(4, tk - 1):
                        lo_unpack(24, 28)
                        lo_unpack(25, 29)
                    xv = 30 if mk else 30 + (t & 1)
                    e("ld1rw {z%d.s}, p0/z, [%s, #%d]" % (xv, xb(t), (t & 3) * 64 + 4 * g))
                    e("sdot z%d.s, z%d.b, z%d.b" % (2 * t, w0r, xv))
                    e("sdot z%d.s, z%d.b, z%d.b" % (2 * t + 1, w1r, xv))
    else:
        for h in range(2):
            if h == 1:
                e("add %%[xp], %%[xp], #%d" % (tk * 64))
                e("add x10, %[xp], #256")
                e("add x11, %[xp], #512")
            for j in range(4):
                if True:   # pf bit 4: L2 prefetch of the weights l2d ahead, one line per tile per 32-block
                    if j == 0:
                        e("tbz %w[pf], #2, 3f")
                        e("prfm pldl2strm, [%[w0], %[l2d]]")
                        e("prfm pldl2strm, [%[w1], %[l2d]]")
                        e("3:")
                e("ld1b {z28.b}, p1/z, [%%[w0], #%d, mul vl]" % (4 * h + j))
                e("ld1b {z29.b}, p1/z, [%%[w1], #%d, mul vl]" % (4 * h + j))
                e("movprfx z24, z28")
                e("and z24.b, z24.b, #0xf")
                e("movprfx z25, z29")
                e("and z25.b, z25.b, #0xf")
                e("lsr z26.b, z28.b, #4")
                e("lsr z27.b, z29.b, #4")
                for hn in range(2):
                    g = j + 4 * hn
                    wl, wh = (24, 25) if hn == 0 else (26, 27)
                    for t in range(tk):
                        xv = 30 + (t & 1)
                        e("ld1rw {z%d.s}, p0/z, [%s, #%d]" % (xv, xb(t), (t & 3) * 64 + 4 * g))
                        e("sdot z%d.s, z%d.b, z%d.b" % (2 * t, wl, xv))
                        e("sdot z%d.s, z%d.b, z%d.b" % (2 * t + 1, wh if False else wh, xv))
    # end of the block's SDOTs: records of this block's even half start at xp - tk*64 (xp points at the odd half)
    e("sub x12, %%[xp], #%d" % (tk * 64))
    e("add x13, x12, #256")
    e("add x14, x12, #512")
    e("add %%[xp], %%[xp], #%d" % (tk * 64))
    e("add %[w0], %[w0], #512")
    e("add %[w1], %[w1], #512")
    if q4:
        e("subs x8, x8, #1")
        e("b.ne 6b")
    # mw (fp32) into z24 / z25
    e("ld1h {z24.s}, p0/z, [%[s0], #1, mul vl]")
    e("ld1h {z25.s}, p0/z, [%[s1], #1, mul vl]")
    e("fcvt z24.s, p0/m, z24.h")
    e("fcvt z25.s, p0/m, z25.h")
    if mode.startswith("chain"):
        e("ld1h {z26.s}, p0/z, [%[s0]]")
        e("ld1h {z27.s}, p0/z, [%[s1]]")
        e("fcvt z26.s, p0/m, z26.h")
        e("fcvt z27.s, p0/m, z27.h")
        if cvf:
            for u in range(na): e("scvtf z%d.s, p0/m, z%d.s" % (u, u))
        for t in range(tk):
            if not mk:
                e("ld1rw {z30.s}, p0/z, [%s, #%d]" % (eb(t), (t & 3) * 64 + 36))   # d
                e("ld1rw {z31.s}, p0/z, [%s, #%d]" % (eb(t), (t & 3) * 64 + (44 if q4 else 40)))   # ds
            for r in range(2):
                u = 2 * t + r
                b, i = rb(r * tk + t)
                if not cvf: e("scvtf z%d.s, p0/m, z%d.s" % (u, u))
                e("ld1w {z28.s}, p0/z, [%s, #%d, mul vl]" % (b, i))
                if mk:   # z31 holds the mask: d and ds through z30, reloaded per unit
                    e("ld1rw {z30.s}, p0/z, [%s, #%d]" % (eb(t), (t & 3) * 64 + 36))
                e("fmul z29.s, z%d.s, z30.s" % (26 + r))
                e("fmla z28.s, p0/m, z%d.s, z29.s" % u)
                if mk:
                    e("ld1rw {z30.s}, p0/z, [%s, #%d]" % (eb(t), (t & 3) * 64 + 40))
                e("fmla z28.s, p0/m, z%d.s, z%d.s" % (24 + r, 30 if mk else 31))
                e("st1w {z28.s}, p0, [%s, #%d, mul vl]" % (b, i))
    else:
        units = [(t, r) for t in range(tk) for r in range(2)]
        for s in range(0, len(units), batch):
            bu = units[s:s + batch]
            for (t, r) in bu:
                u = 2 * t + r
                e("scvtf z%d.s, p0/m, z%d.s" % (u, u))
            for k, (t, r) in enumerate(bu):
                b, i = rb(r * tk + t)
                e("ld1w {z%d.s}, p0/z, [%s, #%d, mul vl]" % (26 + k, b, i))
                b2, i2 = db(2 * t + r)
                e("ld1w {z%d.s}, p0/z, [%s, #%d, mul vl]" % (29 + k, b2, i2))
            for k, (t, r) in enumerate(bu):
                u = 2 * t + r
                e("fmad z%d.s, p0/m, z%d.s, z%d.s" % (u, 29 + k, 26 + k))   # u = u * dd + R
            for k, (t, r) in enumerate(bu):
                e("ld1rw {z%d.s}, p0/z, [%s, #%d]" % (29 + k, eb(t), (t & 3) * 64 + 40))
            for k, (t, r) in enumerate(bu):
                u = 2 * t + r
                e("fmla z%d.s, p0/m, z%d.s, z%d.s" % (u, 24 + r, 29 + k))   # u += mw * ds
            for k, (t, r) in enumerate(bu):
                u = 2 * t + r
                b, i = rb(r * tk + t)
                e("st1w {z%d.s}, p0, [%s, #%d, mul vl]" % (u, b, i))
    e("add %%[s0], %%[s0], #%d" % (256 if q4 else 64))
    e("add %%[s1], %%[s1], #%d" % (256 if q4 else 64))
    e("subs %[n], %[n], #1")
    e("b.ne 1b")
    body = "\n".join('        "%s\\n"' % l for l in L)
    return name, body

def gen_ilv(tk, mode_full):
    # ilv: the float step of block b runs inside block b+1's first SDOT group, token by token: dsVM (PMU, ASM 6) leaves the FP
    # pipes ~25% idle, FL_COMP_WAIT 16%: the 2 x TK epilogue chains (SCVTF -> FMLA -> FMLA -> store) sit alone between two
    # blocks' SDOTs, and the in-order ROB (128) cannot reach the next block's SDOTs past ~170 epilogue instructions.
    # Here a token's accumulators are read (FMLA R += s * dd) and zeroed right before that token's first SDOT of the next block,
    # so the epilogue chains always have independent SDOTs next to them. Register budget: TK <= 10 (2x10: one x register).
    # dd = dw * d of block b is computed into ddbuf during block b's SDOT groups 1.. (two tokens per group), and the next
    # block's first raw weights are loaded and unpacked inside the last group (x8 = 512, or 0 on the last block).
    # Same operations on the same values as kern_p<2, TK, 2, 0>: bit-identical.
    assert 1 <= tk <= 10
    wpf = "p" in mode_full.split("_")[1:]
    na = 2 * tk
    WL, WH, RW = (na, na + 1), (na + 2, na + 3), (na + 4, na + 5)
    nx = 2 if 32 - (na + 6) >= 7 else 1
    XR = [na + 6 + i for i in range(nx)]
    T = list(range(na + 6 + nx, 32))
    assert len(T) >= 5
    L = []
    e = L.append
    name = "kern_pa_%s_%d" % (mode_full, tk)
    xb = lambda t: ["%[xp]", "x10", "x11"][t // 4]
    eb = lambda t: ["x12", "x13", "x14"][t // 4]
    rb = lambda i: (["%[res]", "x15", "x16"][i // 8], i % 8)
    db = lambda i: (["%[dd]", "x17", "x9"][i // 8], i % 8)
    def epi_head():          # previous block (s0 / s1 already advanced): SCVTF all, mw (fp32) into T0 / T1
        for u in range(na):
            e("scvtf z%d.s, p0/m, z%d.s" % (u, u))
        e("ld1h {z%d.s}, p0/z, [%%[s0], #-1, mul vl]" % T[0])
        e("ld1h {z%d.s}, p0/z, [%%[s1], #-1, mul vl]" % T[1])
        e("fcvt z%d.s, p0/m, z%d.h" % (T[0], T[0]))
        e("fcvt z%d.s, p0/m, z%d.h" % (T[1], T[1]))
    def epi_token(t, zero):  # R = (R + s * dd) + mw * ds, as kern_p's SCVTF float step
        R, D, DS = T[2], T[3], T[4]
        e("ld1rw {z%d.s}, p0/z, [%s, #%d]" % (DS, eb(t), (t & 3) * 64 + 40))
        for r in range(2):
            u = 2 * t + r
            b, i = rb(r * tk + t)
            b2, i2 = db(u)
            e("ld1w {z%d.s}, p0/z, [%s, #%d, mul vl]" % (R, b, i))
            e("ld1w {z%d.s}, p0/z, [%s, #%d, mul vl]" % (D, b2, i2))
            e("fmla z%d.s, p0/m, z%d.s, z%d.s" % (R, u, D))
            if zero:
                e("mov z%d.s, #0" % u)
            e("fmla z%d.s, p0/m, z%d.s, z%d.s" % (R, T[r], DS))
            e("st1w {z%d.s}, p0, [%s, #%d, mul vl]" % (R, b, i))
    def dd_head():           # dw of the current block (fp32) into T0 / T1
        e("ld1h {z%d.s}, p0/z, [%%[s0]]" % T[0])
        e("ld1h {z%d.s}, p0/z, [%%[s1]]" % T[1])
        e("fcvt z%d.s, p0/m, z%d.h" % (T[0], T[0]))
        e("fcvt z%d.s, p0/m, z%d.h" % (T[1], T[1]))
    def dd_token(t):
        e("ld1rw {z%d.s}, p0/z, [%s, #%d]" % (T[2], xb(t), (t & 3) * 64 + 36))
        for r in range(2):
            e("fmul z%d.s, z%d.s, z%d.s" % (T[3], T[r], T[2]))
            b, i = db(2 * t + r)
            e("st1w {z%d.s}, p0, [%s, #%d, mul vl]" % (T[3], b, i))
    def body(epi, first):
        e("tbz %w[pf], #0, 2f")
        for o in range(0, 2 * tk * 64, 256):
            e("prfm pldl1keep, [%%[xp], #%d]" % (2 * tk * 64 + o))
        e("2:")
        if wpf:
            for o in (512, 768):
                e("prfm pldl1keep, [%%[w0], #%d]" % o)
                e("prfm pldl1keep, [%%[w1], #%d]" % o)
        e("add x10, %[xp], #256")
        e("add x11, %[xp], #512")
        if epi:
            epi_head()
        if first:
            for u in range(na):
                e("mov z%d.s, #0" % u)
            e("ld1b {z%d.b}, p1/z, [%%[w0]]" % RW[0])
            e("ld1b {z%d.b}, p1/z, [%%[w1]]" % RW[1])
            for k in range(2):
                e("movprfx z%d, z%d" % (WL[k], RW[k]))
                e("and z%d.b, z%d.b, #0xf" % (WL[k], WL[k]))
        e("mov x8, #512")
        e("cmp %[n], #1")
        e("csel x8, x8, xzr, ne")
        nddg = (tk + 1) // 2
        for idx in range(8):
            h, j = idx // 4, idx % 4
            if j == 0 and h == 1:
                e("add %%[xp], %%[xp], #%d" % (tk * 64))
                e("add x10, %[xp], #256")
                e("add x11, %[xp], #512")
            if j == 0:
                e("tbz %w[pf], #2, 3f")
                e("prfm pldl2strm, [%[w0], %[l2d]]")
                e("prfm pldl2strm, [%[w1], %[l2d]]")
                e("3:")
            for hn in range(2):
                gi, g = 2 * idx + hn, j + 4 * hn
                wr = WL if hn == 0 else WH
                if hn == 0:
                    for k in range(2):
                        e("lsr z%d.b, z%d.b, #4" % (WH[k], RW[k]))
                    for k, wp in enumerate(("%[w0]", "%[w1]")):
                        if idx < 7:
                            e("ld1b {z%d.b}, p1/z, [%s, #%d, mul vl]" % (RW[k], wp, idx + 1))
                        else:
                            e("ld1b {z%d.b}, p1/z, [%s, x8]" % (RW[k], wp))
                if gi == 1:
                    dd_head()
                for t in range(tk):
                    if hn == 1 and t == min(4, tk - 1):
                        for k in range(2):
                            e("movprfx z%d, z%d" % (WL[k], RW[k]))
                            e("and z%d.b, z%d.b, #0xf" % (WL[k], WL[k]))
                    if epi and gi == 0:
                        epi_token(t, True)
                    xv = XR[t % nx]
                    e("ld1rw {z%d.s}, p0/z, [%s, #%d]" % (xv, xb(t), (t & 3) * 64 + 4 * g))
                    e("sdot z%d.s, z%d.b, z%d.b" % (2 * t, wr[0], xv))
                    e("sdot z%d.s, z%d.b, z%d.b" % (2 * t + 1, wr[1], xv))
                    if 1 <= gi <= nddg and t == min(1, tk - 1):
                        for tt in (2 * (gi - 1), 2 * (gi - 1) + 1):
                            if tt < tk:
                                dd_token(tt)
        e("sub x12, %%[xp], #%d" % (tk * 64))
        e("add x13, x12, #256")
        e("add x14, x12, #512")
        e("add %%[xp], %%[xp], #%d" % (tk * 64))
        e("add %[w0], %[w0], #512")
        e("add %[w1], %[w1], #512")
        e("add %[s0], %[s0], #64")
        e("add %[s1], %[s1], #64")
    e("ptrue p0.s")
    e("ptrue p1.b")
    e("add x15, %[res], #512")
    e("add x16, %[res], #1024")
    e("add x17, %[dd], #512")
    e("add x9, %[dd], #1024")
    body(False, True)
    e("subs %[n], %[n], #1")
    e("b.eq 8f")
    e("1:")
    body(True, False)
    e("subs %[n], %[n], #1")
    e("b.ne 1b")
    e("8:")
    epi_head()
    for t in range(tk):
        epi_token(t, False)
    body = "\n".join('        "%s\\n"' % l for l in L)
    return name, body

HDR = """// Generated by a64fx/tools/gen-kern-pa.py: do not edit. Hand-scheduled q4_g64 (packed) 2 x TK kern_p loop, bit-identical to
// kern_p<2, TK, 2, 0> (SCVTF float step). See the generator for the register map and modes.
"""

def func(tk, mode, batch=3):
    name, body = gen_ilv(tk, mode) if mode.startswith("ilv") else gen(tk, mode, batch)
    staged = mode.startswith("staged") or mode.startswith("ilv")
    return """
static __attribute__((noinline)) void %(name)s(const uint8_t * wq, const uint16_t * ws, int rt0, const uint8_t * xg,
        float * const * outs, int b_lo, int b_hi, int nb, int vlast, bool accum, int pf) {
    constexpr int TK = %(tk)d;
    const svbool_t p32 = svptrue_b32();
    const svbool_t pl = vlast < 16 ? svwhilelt_b32_s32(0, vlast) : p32;
    alignas(256) float res[2 * TK * 16];
    alignas(256) float dd[%(ddn)d];
    { uint32_t m = 0x0f0f0f0fu; memcpy(dd, &m, 4); for (int i = 16; i < 32; i++) dd[i] = 0.0f; }   // mask byte, zero vector
    for (int r = 0; r < 2; r++) {
        const svbool_t pr = r == 1 ? pl : p32;
        for (int t = 0; t < TK; t++)
            svst1_f32(p32, res + 16 * (r * TK + t), accum ? svld1_f32(pr, outs[t] + (size_t) (rt0 + r) * 16) : svdup_n_f32(0.0f));
    }
    const uint8_t * w0 = wq + ((size_t) rt0 * nb + b_lo) * 256, * w1 = wq + ((size_t) (rt0 + 1) * nb + b_lo) * 256;
    const uint16_t * s0 = ws + ((size_t) rt0 * nb + b_lo) * 16, * s1 = ws + ((size_t) (rt0 + 1) * nb + b_lo) * 16;
    const uint8_t * xp = xg + (size_t) b_lo * TK * 64;
    int64_t n = (b_hi - b_lo) / %(div)d;
    const int64_t l2d = g_pk_l2d;
    if (n > 0) {
    __asm__ volatile(
%(body)s
        : [w0] "+r"(w0), [w1] "+r"(w1), [s0] "+r"(s0), [s1] "+r"(s1), [xp] "+r"(xp), [n] "+r"(n)
        : [res] "r"(res), [dd] "r"(dd), [pf] "r"(pf), [l2d] "r"(l2d)
        : "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15", "x16", "x17", "p0", "p1", "memory", "cc",
          "z0", "z1", "z2", "z3", "z4", "z5", "z6", "z7", "z8", "z9", "z10", "z11", "z12", "z13", "z14", "z15",
          "z16", "z17", "z18", "z19", "z20", "z21", "z22", "z23", "z24", "z25", "z26", "z27", "z28", "z29", "z30", "z31");
    }
    for (int r = 0; r < 2; r++) {
        const svbool_t pr = r == 1 ? pl : p32;
        for (int t = 0; t < TK; t++) svst1_f32(pr, outs[t] + (size_t) (rt0 + r) * 16, svld1_f32(p32, res + 16 * (r * TK + t)));
    }
}
""" % dict(name=name, tk=tk, body=body, div=8 if "_q" in mode else 2, ddn=max(32, 2 * tk * 16 if staged else 32))

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "ggml/src/ggml-cpu/sdot/kern-pa.inc"
    s = HDR
    for tk in range(1, 13):
        for m in ("chain", "staged", "chain2", "staged2", "chain2_p", "chain2_p_f", "chain2_p_f_z", "chain2_p_f_z_m"):
            s += func(tk, m)
        s += func(tk, "chain2_p_f_q")
        if tk <= 10:
            s += func(tk, "ilv_p")
    s += """
typedef void (*kpa_fn)(const uint8_t *, const uint16_t *, int, const uint8_t *, float * const *, int, int, int, int, bool, int);
static const kpa_fn g_kpa_chain[12] = { %s };
static const kpa_fn g_kpa_staged[12] = { %s };
static const kpa_fn g_kpa_chain2[12] = { %s };
static const kpa_fn g_kpa_staged2[12] = { %s };
static const kpa_fn g_kpa_chain2p[12] = { %s };
static const kpa_fn g_kpa_chain2pf[12] = { %s };
static const kpa_fn g_kpa_ilv[12] = { %s };   // 2x11 / 2x12: chain2_p_f (registers)
static const kpa_fn g_kpa_c2z[12] = { %s };
static const kpa_fn g_kpa_c2zm[12] = { %s };
static const kpa_fn g_kpa_q256[12] = { %s };   // one scale per 256
""" % (tuple(", ".join("&kern_pa_%s_%d" % (m, t) for t in range(1, 13)) for m in ("chain", "staged", "chain2", "staged2", "chain2_p", "chain2_p_f"))
         + (", ".join(["&kern_pa_ilv_p_%d" % t for t in range(1, 11)] + ["&kern_pa_chain2_p_f_11", "&kern_pa_chain2_p_f_12"]),)
         + tuple(", ".join("&kern_pa_%s_%d" % (m, t) for t in range(1, 13)) for m in ("chain2_p_f_z", "chain2_p_f_z_m", "chain2_p_f_q")))
    open(out, "w").write(s)
    print("wrote", out)

# ---- SDOT throughput / latency microbench: N independent accumulators, `reps` rounds of N SDOTs (no loads), optionally one
# ld1rw per 2 SDOTs (the kernel's broadcast pattern) and the 4-bit unpack (AND + LSR per 24 SDOTs)
def gen_tp(n, ld, unpack):
    L = []
    e = L.append
    e("ptrue p0.s")
    e("ptrue p1.b")
    for i in range(n): e("mov z%d.s, #0" % i)
    e("1:")
    for i in range(n):
        if unpack and i % 24 == 0:
            e("movprfx z29, z28"); e("and z29.b, z29.b, #0xf"); e("lsr z27.b, z28.b, #4")
        x = 31
        if ld and i % 2 == 0:
            x = 30 + ((i // 2) & 1); e("ld1rw {z%d.s}, p0/z, [%%[buf], #%d]" % (x, 4 * ((i // 2) % 32)))
        elif ld:
            x = 30 + ((i // 2) & 1)
        e("sdot z%d.s, z%d.b, z%d.b" % (i, 29 if unpack else 28, x))
    e("subs %[n], %[n], #1")
    e("b.ne 1b")
    return "\n".join('        "%s\\n"' % l for l in L)

def tp_funcs():
    s = ""
    names = []
    for ld, up in ((0, 0), (1, 0), (1, 1)):
        for n in (4, 8, 12, 16, 20, 24, 26):
            nm = "sdot_tp_%d_%d_%d" % (n, ld, up)
            names.append((n, ld, up, nm))
            s += """
static __attribute__((noinline)) void %s(int64_t reps, const uint8_t * buf) {
    __asm__ volatile(
%s
        : [n] "+r"(reps) : [buf] "r"(buf) : "p0", "p1", "memory", "cc",
          "z0", "z1", "z2", "z3", "z4", "z5", "z6", "z7", "z8", "z9", "z10", "z11", "z12", "z13", "z14", "z15",
          "z16", "z17", "z18", "z19", "z20", "z21", "z22", "z23", "z24", "z25", "z26", "z27", "z28", "z29", "z30", "z31");
}
""" % (nm, gen_tp(n, ld, up))
    s += "\nstruct sdot_tp_ent { int n, ld, up; void (*fn)(int64_t, const uint8_t *); };\nstatic const sdot_tp_ent g_sdot_tp[] = {\n"
    s += ",\n".join("    { %d, %d, %d, &%s }" % (n, ld, up, nm) for n, ld, up, nm in names) + "\n};\n"
    return s

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "ggml/src/ggml-cpu/sdot/kern-pa.inc"
    open(out, "a").write(tp_funcs())
