#!/usr/bin/env python3
"""Losslessly repack a LoyalAI TQ1_G GGUF into PTQ1_G (29 B per 128 weights).

Every ternary tensor (GGML type 144, TQ1_G, 58 B / 256 weights) is unpacked to
exact trits {0, 1, 2} plus gain bytes g[4] and log-scale bytes s[2], split into
two 128-weight PTQ1_G blocks (type 146, 29 B / 128 weights, PTQ1_0 trit layout
plus g[2] and s[1]), and decoded back to verify zero differences on every
weight.

All metadata (except general.file_type: 144 -> 146) and all non-ternary tensors
(token_embd, output, attn_k, attn_v, norms, in_scale, out_scale, hadamard) are
copied byte-for-byte.

Usage:
    python scripts/repack-tq1g-to-ptq1g.py <src_tq1g.gguf> <dst_ptq1g.gguf>
"""
import argparse
import hashlib
import logging
import os
import struct
import time
import numpy as np

logger = logging.getLogger("repack-tq1g-to-ptq1g")

TQ1_G_TYPE = 144
PTQ1_G_TYPE = 146
PTQ1_G_FTYPE = 146

POW3_5 = np.array([1, 3, 9, 27, 81], dtype=np.uint8)
POW3_4 = np.array([1, 3, 9, 27], dtype=np.uint8)
GAIN_LUT = np.array([0.62, 0.86, 1.12, 1.48], dtype=np.float32)
SCALE_LUT = np.exp2((np.arange(256, dtype=np.float32) - 128.0) / 24.0).astype(np.float32)

# Precompute 256-entry trit decode tables matching C uint8 wrap-around math
_B = np.arange(256, dtype=np.uint16)[:, None]
DECODE5 = ((((_B * POW3_5[None, :]) & 0xFF) * 3) >> 8).astype(np.uint8)  # (256, 5)
DECODE4 = ((((_B * POW3_4[None, :]) & 0xFF) * 3) >> 8).astype(np.uint8)  # (256, 4)


def decode_tq1_g_trits(blk: np.ndarray) -> np.ndarray:
    """blk: (N, 58) uint8 -> (N, 256) uint8 trits in {0, 1, 2}."""
    n = blk.shape[0]
    out = np.empty((n, 256), dtype=np.uint8)
    d0 = DECODE5[blk[:, 0:32]]   # (N, 32, 5)
    out[:, 0:160] = d0.transpose(0, 2, 1).reshape(n, 160)
    d1 = DECODE5[blk[:, 32:48]]  # (N, 16, 5)
    out[:, 160:240] = d1.transpose(0, 2, 1).reshape(n, 80)
    d2 = DECODE4[blk[:, 48:52]]  # (N, 4, 4)
    out[:, 240:256] = d2.transpose(0, 2, 1).reshape(n, 16)
    return out


def encode_ptq1_g_blocks(trits: np.ndarray, g: np.ndarray, s: np.ndarray) -> np.ndarray:
    """trits: (M, 128) uint8 in {0, 1, 2}, g: (M, 2) uint8, s: (M, 1) uint8 -> (M, 29) uint8."""
    m = trits.shape[0]
    out = np.empty((m, 29), dtype=np.uint8)
    # qs[0..15]: m = 0..15, digit n = 0..4 -> element 16*n + m
    t0 = trits[:, 0:80].reshape(m, 5, 16).astype(np.uint32)
    v0 = (((t0[:, 0] * 3 + t0[:, 1]) * 3 + t0[:, 2]) * 3 + t0[:, 3]) * 3 + t0[:, 4]
    out[:, 0:16] = ((v0 * 256 + 242) // 243).astype(np.uint8)
    # qs[16..23]: m = 0..7, digit n = 0..4 -> element 80 + 8*n + m
    t1 = trits[:, 80:120].reshape(m, 5, 8).astype(np.uint32)
    v1 = (((t1[:, 0] * 3 + t1[:, 1]) * 3 + t1[:, 2]) * 3 + t1[:, 3]) * 3 + t1[:, 4]
    out[:, 16:24] = ((v1 * 256 + 242) // 243).astype(np.uint8)
    # qh[0..1]: m = 0..1, digit n = 0..3 -> element 120 + 2*n + m
    t2 = trits[:, 120:128].reshape(m, 4, 2).astype(np.uint32)
    v2 = ((t2[:, 0] * 3 + t2[:, 1]) * 3 + t2[:, 2]) * 3 + t2[:, 3]
    out[:, 24:26] = ((v2 * 256 + 80) // 81).astype(np.uint8)
    out[:, 26:28] = g
    out[:, 28:29] = s
    return out


def decode_ptq1_g_trits(blk: np.ndarray) -> np.ndarray:
    """blk: (M, 29) uint8 -> (M, 128) uint8 trits in {0, 1, 2}."""
    m = blk.shape[0]
    out = np.empty((m, 128), dtype=np.uint8)
    out[:, 0:80] = DECODE5[blk[:, 0:16]].transpose(0, 2, 1).reshape(m, 80)
    out[:, 80:120] = DECODE5[blk[:, 16:24]].transpose(0, 2, 1).reshape(m, 40)
    out[:, 120:128] = DECODE4[blk[:, 24:26]].transpose(0, 2, 1).reshape(m, 8)
    return out


def dequant_tq1_g_ref(blk: np.ndarray) -> np.ndarray:
    """Float32 reference decode matching dequantize_row_tq1_g."""
    trits = decode_tq1_g_trits(blk).astype(np.float32) - 1.0  # (N, 256)
    n = blk.shape[0]
    gbytes = blk[:, 52:56]  # (N, 4)
    gidx = np.empty((n, 16), dtype=np.uint8)
    for k in range(4):
        gidx[:, 4 * k + 0] = gbytes[:, k] & 3
        gidx[:, 4 * k + 1] = (gbytes[:, k] >> 2) & 3
        gidx[:, 4 * k + 2] = (gbytes[:, k] >> 4) & 3
        gidx[:, 4 * k + 3] = (gbytes[:, k] >> 6) & 3
    gains = GAIN_LUT[gidx]          # (N, 16)
    scales = SCALE_LUT[blk[:, 56:58]]  # (N, 2)
    a = gains * np.repeat(scales, 8, axis=1)
    return trits * np.repeat(a, 16, axis=1)


def dequant_ptq1_g_ref(blk: np.ndarray) -> np.ndarray:
    """Float32 reference decode matching dequantize_row_ptq1_g."""
    trits = decode_ptq1_g_trits(blk).astype(np.float32) - 1.0  # (M, 128)
    m = blk.shape[0]
    gbytes = blk[:, 26:28]  # (M, 2)
    gidx = np.empty((m, 8), dtype=np.uint8)
    for k in range(2):
        gidx[:, 4 * k + 0] = gbytes[:, k] & 3
        gidx[:, 4 * k + 1] = (gbytes[:, k] >> 2) & 3
        gidx[:, 4 * k + 2] = (gbytes[:, k] >> 4) & 3
        gidx[:, 4 * k + 3] = (gbytes[:, k] >> 6) & 3
    a = GAIN_LUT[gidx] * SCALE_LUT[blk[:, 28:29]]  # (M, 8)
    return trits * np.repeat(a, 16, axis=1)


def repack_and_verify(raw: bytes) -> bytes:
    assert len(raw) % 58 == 0
    src = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 58)
    n = src.shape[0]
    trits = decode_tq1_g_trits(src).reshape(2 * n, 128)
    g = src[:, 52:56].reshape(2 * n, 2)
    s = src[:, 56:58].reshape(2 * n, 1)
    dst = encode_ptq1_g_blocks(trits, g, s)
    # Full round-trip verification of trits, gains, and scale codes
    chk = decode_ptq1_g_trits(dst)
    if not np.array_equal(chk, trits):
        raise RuntimeError("PTQ1_G trit round-trip mismatch")
    if not np.array_equal(dst[:, 26:28], g) or not np.array_equal(dst[:, 28:29], s):
        raise RuntimeError("PTQ1_G gain/scale round-trip mismatch")
    idxs = sorted({0, n // 2, n - 1})
    src_s = src[idxs]
    dst_s = dst.reshape(n, 2, 29)[idxs].reshape(-1, 29)
    f_src = dequant_tq1_g_ref(src_s).reshape(-1)
    f_dst = dequant_ptq1_g_ref(dst_s).reshape(-1)
    if not np.array_equal(f_src, f_dst):
        diff = float(np.max(np.abs(f_src - f_dst)))
        raise RuntimeError(f"PTQ1_G float decode mismatch (max_diff={diff})")
    return dst.tobytes()


GGUF_TYPES = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}


def read_u(f, fmt):
    sz = struct.calcsize(fmt)
    b = f.read(sz)
    assert len(b) == sz
    return struct.unpack(fmt, b)[0], b


def read_raw_val(f, t):
    if t == 8:
        n, nb = read_u(f, "<Q")
        s = f.read(n)
        assert len(s) == n
        return nb + s, s.decode("utf-8", "replace")
    if t == 9:
        et, etb = read_u(f, "<I")
        n, nb = read_u(f, "<Q")
        parts = [etb, nb]
        val = None
        if et in GGUF_TYPES:
            elem_sz = struct.calcsize(GGUF_TYPES[et])
            raw = f.read(elem_sz * n)
            assert len(raw) == elem_sz * n
            parts.append(raw)
        else:
            for _ in range(n):
                vb, _ = read_raw_val(f, et)
                parts.append(vb)
        return b"".join(parts), val
    val, vb = read_u(f, GGUF_TYPES[t])
    return vb, val


def ggml_nbytes(tt: int, dims) -> int:
    ne = 1
    for d in dims:
        ne *= d
    sizes = {
        0: (1, 4),      # F32
        1: (1, 2),      # F16
        2: (32, 18),    # Q4_0
        3: (32, 20),    # Q4_1
        6: (32, 22),    # Q5_0
        7: (32, 24),    # Q5_1
        8: (32, 34),    # Q8_0
        12: (256, 144), # Q4_K
        13: (256, 176), # Q5_K
        14: (256, 210), # Q6_K
        30: (1, 2),     # BF16
        TQ1_G_TYPE: (256, 58),
        PTQ1_G_TYPE: (128, 29),
    }
    bs, ts = sizes[tt]
    assert ne % bs == 0, f"ne={ne} not divisible by block size {bs} for type {tt}"
    return (ne // bs) * ts


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Losslessly repack TQ1_G GGUF to PTQ1_G.")
    parser.add_argument("src", help="Input TQ1_G GGUF file")
    parser.add_argument("dst", help="Output PTQ1_G GGUF file")
    parser.add_argument("--write-sha256", action="store_true", help="Write SHA256SUMS next to dst")
    args = parser.parse_args()

    src_path, dst_path = args.src, args.dst
    tmp_path = dst_path + ".part"
    t0 = time.time()

    with open(src_path, "rb") as fin:
        magic = fin.read(4)
        assert magic == b"GGUF", f"bad magic: {magic!r}"
        ver, ver_b = read_u(fin, "<I")
        assert ver == 3, f"expected GGUF v3, got {ver}"
        nt, nt_b = read_u(fin, "<Q")
        nkv, nkv_b = read_u(fin, "<Q")

        kv_chunks = []
        align = 32
        changed_ftype = False
        for _ in range(nkv):
            kn, kn_b = read_u(fin, "<Q")
            kraw = fin.read(kn)
            key = kraw.decode("utf-8")
            vt, vt_b = read_u(fin, "<I")
            val_b, val = read_raw_val(fin, vt)
            if key == "general.alignment":
                align = int(val)
            if key == "general.file_type":
                assert vt == 4 and val == TQ1_G_TYPE, f"unexpected file_type {val} (t={vt})"
                val_b = struct.pack("<I", PTQ1_G_FTYPE)
                changed_ftype = True
            kv_chunks.append(kn_b + kraw + vt_b + val_b)
        assert changed_ftype, "general.file_type not found"

        tensors = []
        for _ in range(nt):
            nn, nn_b = read_u(fin, "<Q")
            nraw = fin.read(nn)
            name = nraw.decode("utf-8")
            nd, nd_b = read_u(fin, "<I")
            dims = []
            dims_b = []
            for _ in range(nd):
                d, db = read_u(fin, "<Q")
                dims.append(d)
                dims_b.append(db)
            tt, tt_b = read_u(fin, "<I")
            off, off_b = read_u(fin, "<Q")
            tensors.append((name, nn_b + nraw, nd_b + b"".join(dims_b), dims, tt, off))

        src_data_start = (fin.tell() + align - 1) // align * align

        out_entries = []
        cur_off = 0
        for name, name_b, dims_b, dims, tt, src_off in tensors:
            out_tt = PTQ1_G_TYPE if tt == TQ1_G_TYPE else tt
            if tt == TQ1_G_TYPE:
                assert dims[0] % 256 == 0, f"{name} dims[0]={dims[0]} not divisible by 256"
            src_sz = ggml_nbytes(tt, dims)
            dst_sz = ggml_nbytes(out_tt, dims)
            assert src_sz == dst_sz, (name, src_sz, dst_sz)
            pad = (-cur_off) % align
            cur_off += pad
            out_entries.append((name, name_b, dims_b, dims, tt, out_tt, src_off, cur_off, src_sz, dst_sz))
            cur_off += dst_sz

        os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
        sha = hashlib.sha256()

        def write_all(fout, data: bytes):
            fout.write(data)
            sha.update(data)

        with open(tmp_path, "wb") as fout:
            write_all(fout, magic + ver_b + nt_b + nkv_b)
            for c in kv_chunks:
                write_all(fout, c)
            for name, name_b, dims_b, dims, tt, out_tt, src_off, dst_off, src_sz, dst_sz in out_entries:
                write_all(fout, name_b + dims_b + struct.pack("<IQ", out_tt, dst_off))
            pos = fout.tell()
            hdr_pad = (-pos) % align
            if hdr_pad:
                write_all(fout, b"\x00" * hdr_pad)
            dst_data_start = fout.tell()
            assert dst_data_start == src_data_start, (dst_data_start, src_data_start)

            n_conv = 0
            n_copy = 0
            total_weights = 0
            for name, name_b, dims_b, dims, tt, out_tt, src_off, dst_off, src_sz, dst_sz in out_entries:
                rel = fout.tell() - dst_data_start
                if rel < dst_off:
                    write_all(fout, b"\x00" * (dst_off - rel))
                assert fout.tell() - dst_data_start == dst_off
                fin.seek(src_data_start + src_off)
                if tt == TQ1_G_TYPE:
                    raw = fin.read(src_sz)
                    assert len(raw) == src_sz
                    conv = repack_and_verify(raw)
                    assert len(conv) == dst_sz
                    write_all(fout, conv)
                    n_conv += 1
                    total_weights += (src_sz // 58) * 256
                    if n_conv % 52 == 0 or n_conv == 1:
                        logger.info(f"  converted {n_conv} ternary tensors ({total_weights / 1e9:.2f}B weights, {time.time() - t0:.1f}s)")
                else:
                    rem = src_sz
                    while rem > 0:
                        chunk = fin.read(min(rem, 16 * 1024 * 1024))
                        assert chunk
                        write_all(fout, chunk)
                        rem -= len(chunk)
                    n_copy += 1

    os.replace(tmp_path, dst_path)
    digest = sha.hexdigest()
    fsize = os.path.getsize(dst_path)
    logger.info(f"DONE in {time.time() - t0:.1f}s: {dst_path}")
    logger.info(f"  converted={n_conv} ({total_weights:,} weights verified bit-exact), copied={n_copy}")
    logger.info(f"  size={fsize:,} bytes ({fsize / 1e9:.3f} GB)")
    logger.info(f"  sha256={digest}")
    if args.write_sha256:
        with open(os.path.join(os.path.dirname(os.path.abspath(dst_path)), "SHA256SUMS"), "w", encoding="utf-8") as sf:
            sf.write(f"{digest}  {os.path.basename(dst_path)}\n")


if __name__ == "__main__":
    main()
