#!/usr/bin/env python3
"""最小 GGUF 元数据读取器（不依赖 gguf 包，只读文件头与 kv 段）。

用法:
    python gguf_info.py <模型.gguf> [--tensors]

输出:
    - 全部 kv 元数据（长数组截断）
    - --tensors 时同时输出张量表：名称 / 形状 / 量化类型 / 字节数
"""
import sys
import struct
import collections

GGUF_MAGIC = b"GGUF"

# GGUF value types
T_UINT8, T_INT8, T_UINT16, T_INT16, T_UINT32, T_INT32, T_FLOAT32, T_BOOL, \
    T_STRING, T_ARRAY, T_UINT64, T_INT64, T_FLOAT64 = range(13)

# ggml tensor types (子集，够用)
GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4",
}

# 每 32 权重字节数（用于估算），K-quant 用 QK_K=256
TYPE_BPW = {
    "F32": 4.0, "F16": 2.0, "BF16": 2.0,
    "Q4_0": 0.5625, "Q4_1": 0.625, "Q5_0": 0.6875, "Q5_1": 0.75,
    "Q8_0": 1.0625, "Q8_1": 1.125,
    "Q2_K": 0.328125, "Q3_K": 0.4375, "Q4_K": 0.5625, "Q5_K": 0.6875,
    "Q6_K": 0.8125, "Q8_K": 1.0625,
    "IQ2_XXS": 0.25, "IQ2_XS": 0.28125, "IQ2_S": 0.3125, "IQ2_M": 0.35,
    "IQ1_S": 0.1875, "IQ1_M": 0.21875, "IQ3_XXS": 0.34375, "IQ3_S": 0.4375,
    "IQ4_NL": 0.5625, "IQ4_XS": 0.5, "MXFP4": 0.53125,
    "TQ1_0": 0.34375, "TQ2_0": 0.28125,
}

SCALAR_FMT = {
    T_UINT8: "<B", T_INT8: "<b", T_UINT16: "<H", T_INT16: "<h",
    T_UINT32: "<I", T_INT32: "<i", T_FLOAT32: "<f", T_BOOL: "<?",
    T_UINT64: "<Q", T_INT64: "<q", T_FLOAT64: "<d",
}


class Reader:
    def __init__(self, path):
        self.f = open(path, "rb", buffering=1 << 20)
        self.pos = 0

    def read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError("unexpected EOF at %d" % self.pos)
        self.pos += n
        return b

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def string(self):
        n = self.u64()
        return self.read(n).decode("utf-8", "replace")

    def value(self, t):
        if t in SCALAR_FMT:
            fmt = SCALAR_FMT[t]
            return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]
        if t == T_STRING:
            return self.string()
        if t == T_ARRAY:
            et = self.u32()
            n = self.u64()
            # 大数组只保留少量样本
            keep = n if n <= 16 else 8
            out = [self.value(et) for _ in range(keep)]
            for _ in range(n - keep):
                self.value(et)
            if n > keep:
                out = out + ["... (%d more)" % (n - keep)]
            return out
        raise ValueError("bad type %d" % t)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    show_tensors = "--tensors" in sys.argv
    for path in args:
        r = Reader(path)
        magic = r.read(4)
        if magic != GGUF_MAGIC:
            print("%s: 不是 GGUF 文件" % path)
            continue
        version = r.u32()
        n_tensors = r.u64()
        n_kv = r.u64()
        print("=" * 78)
        print("FILE      : %s" % path)
        print("version   : %d\ntensors   : %d\nkv pairs  : %d" % (version, n_tensors, n_kv))

        meta = {}
        for _ in range(n_kv):
            k = r.string()
            t = r.u32()
            meta[k] = r.value(t)

        print("-" * 78)
        for k in sorted(meta):
            v = meta[k]
            s = repr(v)
            if len(s) > 300:
                s = s[:300] + "...(len=%d)" % len(v)
            print("%-52s = %s" % (k, s))

        # 张量表
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            n_dims = r.u32()
            dims = [r.u64() for _ in range(n_dims)]
            ttype = r.u32()
            off = r.u64()
            tensors.append((name, dims, ttype, off))

        # 统计：按类型 / 按角色（token_embd, blk.N.* 等）
        by_type = collections.Counter()
        by_type_bytes = collections.Counter()
        blk_type = collections.defaultdict(collections.Counter)
        blk_params = collections.Counter()
        total_params = 0
        total_bytes = 0
        total_tensor_bytes = 0
        for name, dims, ttype, off in tensors:
            tn = GGML_TYPES.get(ttype, "T%d" % ttype)
            n = 1
            for d in dims:
                n *= d
            nbytes = int(n * TYPE_BPW.get(tn, 0) )
            by_type[tn] += n
            by_type_bytes[tn] += nbytes
            total_params += n
            total_tensor_bytes += nbytes
            parts = name.split(".")
            if parts[0] == "blk":
                il = int(parts[1])
                role = ".".join(parts[2:])
                blk_type[il][tn] += n
                blk_params[il] += n
        print("-" * 78)
        print("参数量合计 : %.2f B" % (total_params / 1e9))
        print("权重字节合计(按类型估算): %.2f GiB / %.2f GB"
              % (total_tensor_bytes / 2**30, total_tensor_bytes / 1e9))
        print("分类型:")
        for tn, n in by_type.most_common():
            print("   %-8s %10.3f B params  ~%8.2f GiB"
                  % (tn, n / 1e9, by_type_bytes[tn] / 2**30))

        if show_tensors:
            print("-" * 78)
            for name, dims, ttype, off in tensors:
                tn = GGML_TYPES.get(ttype, "T%d" % ttype)
                n = 1
                for d in dims:
                    n *= d
                print("%-52s %-8s %-22s %10.2f MiB"
                      % (name, tn, "x".join(str(d) for d in reversed(dims)),
                         n * TYPE_BPW.get(tn, 0) / 2**20))


if __name__ == "__main__":
    main()
