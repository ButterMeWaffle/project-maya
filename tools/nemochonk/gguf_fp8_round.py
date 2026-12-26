#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
"""Write a copy of a NemoChonk Nano GGUF whose attention, shared-expert and dense weights are rounded to MXFP8.

usage: gguf_fp8_round.py IN.gguf OUT.gguf [--release DIR]      (needs numpy)

Mistral's release stores these 112 matrices as BF16 next to a `.qscale_weight` (one power-of-two scale per 32 values of a
row), and its loader rounds them to FP8 E4M3 with those scales before use. GGUFs that keep the plain BF16 values miss that
step. This tool does it: value = scale * E4M3(weight / scale), ties to even, saturating at +-448. The results fit BF16
exactly, so tensor types, sizes and offsets stay as they are and every other byte is copied.

Two layouts are read, both with BF16 dense weights:
  * the release's own tensor names (Maya-L), which hold the scales too.
  * llama.cpp's names (blk.0.attn_q ...; Unsloth's UD-Q8_K_XL and its BF16 MTP file). Those hold no scales, so they come
    from the release's safetensors: from DIR if given, else from Hugging Face with range requests (about 27 MB; the weights
    are not downloaded).
A model in several files (an MTP file too): run this once per file and give each output the name of its input, in another
folder. All of them together have 112 matrices. The input file is only read.
"""
import argparse
import json
import os
import re
import shutil
import struct
import sys
import urllib.request

import numpy as np

HUB = "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/resolve/001e8a39c5a0559a4da5683056bcc5547f0a2a18/"
T_BF16 = 30
FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class Release:
    def __init__(self, folder):
        self.folder, self.heads = folder, {}
        self.map = json.loads(self.read("consolidated.safetensors.index.json"))["weight_map"]

    def read(self, name, off=0, size=None):
        if self.folder:
            with open(os.path.join(self.folder, name), "rb") as f:
                f.seek(off)
                return f.read() if size is None else f.read(size)
        h = {"User-Agent": "gguf_fp8_round"}
        if size is not None:
            h["Range"] = f"bytes={off}-{off + size - 1}"
        with urllib.request.urlopen(urllib.request.Request(HUB + name, headers=h), timeout=120) as r:
            if size is not None and r.status != 206:
                sys.exit("the server ignored the range request")
            return r.read()

    def scale(self, name):
        f = self.map[name]
        if f not in self.heads:
            n = struct.unpack("<Q", self.read(f, 0, 8))[0]
            self.heads[f] = (8 + n, json.loads(self.read(f, 8, n)))
        base, head = self.heads[f]
        t = head[name]
        a, b = t["data_offsets"]
        assert t["dtype"] == "F32"
        return np.frombuffer(self.read(f, base + a, b - a), "<f4").reshape(t["shape"])


def gguf_tensors(path):
    """name -> (type, dims, absolute offset)"""
    with open(path, "rb") as f:
        def rd(s):
            return struct.unpack("<" + s, f.read(struct.calcsize("<" + s)))

        def text():
            return f.read(rd("Q")[0]).decode("utf-8", "replace")

        def value(t):
            if t == 8:
                return text()
            if t == 9:
                et, n = rd("IQ")
                if et in FMT:
                    f.seek(struct.calcsize("<" + FMT[et]) * n, 1)
                else:
                    for _ in range(n):
                        value(et)
                return None
            return rd(FMT[t])[0]

        if f.read(4) != b"GGUF":
            sys.exit(f"{path} is not a GGUF")
        _, nt, nk = rd("IQQ")
        align = 32
        for _ in range(nk):
            k = text()
            v = value(rd("I")[0])
            if k == "general.alignment":
                align = v
        out = []
        for _ in range(nt):
            name = text()
            dims = rd("Q" * rd("I")[0])
            while len(dims) > 1 and dims[-1] == 1:      # some files write every shape with four dimensions
                dims = dims[:-1]
            typ, off = rd("IQ")
            out.append((name, typ, dims, off))
        base = (f.tell() + align - 1) // align * align
    return {n: (t, d, base + o) for n, t, d, o in out}


def e4m3(x):
    """x rounded to FP8 E4M3 (ties to even; finite, largest 448)"""
    a = np.abs(x)
    _, e = np.frexp(a)
    step = np.ldexp(np.float32(1), np.maximum(e - 1, -6) - 3).astype(np.float32)
    return np.copysign(np.minimum(np.rint(a / step) * step, np.float32(448)), x)


def targets(names):
    """(release name without suffix, GGUF tensor) for every matrix with scales"""
    # GGUF blocks are the mixer layers in order (attention or DeltaProduct); the FFN layer after a mixer is in its block.
    layers = sorted({int(m[1]) for n in names if (m := re.match(r"layers\.(\d+)\.", n))})
    ffn = {int(m[1]) for n in names if (m := re.match(r"layers\.(\d+)\.ffn\.", n))}
    block = {}
    for i in layers:
        if i not in ffn:
            block[i] = len(block)
    mtp = len(block)
    part = {"attention.wq": "attn_q", "attention.wk": "attn_k", "attention.wv": "attn_v", "attention.wo": "attn_output",
            "attention.indexer.wq_b": "indexer.attn_q_b", "shared_experts.w1": "ffn_up_shexp",
            "shared_experts.w2": "ffn_down_shexp", "ffn.ffn.w1": "ffn_up", "ffn.ffn.w2": "ffn_down"}
    for n in sorted(names):
        if not n.endswith(".qscale_weight"):
            continue
        s = n[:-len(".qscale_weight")]
        if s == "mtp_linear":
            yield s, f"blk.{mtp}.nextn.eh_proj.weight"
            continue
        m = re.match(r"(mtp_layers|layers)\.(\d+)\.(.+)$", s)
        i = int(m[2])
        b = mtp if m[1] == "mtp_layers" else block[i - 1 if i in ffn else i]
        yield s, f"blk.{b}.{part[m[3]]}.weight"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--release", help="folder with Mistral's safetensors (default: read the scales from Hugging Face)")
    a = ap.parse_args()
    if os.path.exists(a.dst):
        sys.exit(f"{a.dst} exists")
    have = gguf_tensors(a.src)
    own = [n for n in have if n.endswith(".qscale_weight")]
    if own:
        with open(a.src, "rb") as f:
            scales = {}
            for n in own:
                t, d, o = have[n]
                if t != 0 or len(d) != 2:
                    sys.exit(f"{n}: not a 2-D F32 tensor")
                f.seek(o)
                scales[n] = np.frombuffer(f.read(4 * d[0] * d[1]), "<f4").reshape(d[1], d[0])
        todo = [(n[:-len(".qscale_weight")], n.replace(".qscale_weight", ".weight")) for n in own]
        scale = scales.__getitem__
    elif any(n.startswith("blk.") for n in have):
        rel = Release(a.release)
        todo = [x for x in targets(rel.map) if x[1] in have]
        scale = rel.scale
    else:
        sys.exit("no scales in this file, and not a llama.cpp layout")
    if not todo:
        sys.exit("none of the matrices are in this file")
    for s, t in todo:                       # everything is checked before the copy is made
        if t not in have or have[t][0] != T_BF16 or len(have[t][1]) != 2:
            sys.exit(f"{t}: not a BF16 tensor of this file (is it a NemoChonk Nano MXFP4 GGUF with BF16 dense weights?)")
    print(f"{len(todo)} matrices; copying the file", flush=True)
    part = a.dst + ".part"
    shutil.copyfile(a.src, part)
    w = np.memmap(part, dtype=np.uint8, mode="r+")
    worst = 0.0
    for s, t in todo:
        q = scale(s + ".qscale_weight")
        _, (cols, rows), off = have[t]
        if q.shape != (rows, cols // 32):
            sys.exit(f"{t}: {rows}x{cols} does not fit its scales {q.shape}")
        v = w[off:off + rows * cols * 2].view("<u2")
        x = (v.astype(np.uint32) << 16).view(np.float32).reshape(rows, cols // 32, 32)
        y = e4m3(x / q[..., None]) * q[..., None] + np.float32(0)      # + 0: no negative zeros
        err = float(np.linalg.norm(y - x) / np.linalg.norm(x))
        if not err < 0.05:                  # other weights than the ones the scales belong to
            sys.exit(f"{t}: the rounding moves it by {err:.3f}; the scales do not belong to it")
        worst = max(worst, err)
        u = y.astype(np.float32).reshape(-1).view(np.uint32)
        assert not (u & 0xffff).any()
        v[:] = (u >> 16).astype(np.uint16)
    w.flush()
    os.replace(part, a.dst)
    print(f"{len(todo)} matrices rounded, largest relative change {worst:.4f}: {a.dst}")


if __name__ == "__main__":
    main()
