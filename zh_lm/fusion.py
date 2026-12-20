"""用 NVRTC 编译模型用到的 CUDA 核。只跑原版 CUDA Graph 时不加载这个模块。"""
import ctypes as C
from functools import lru_cache
from pathlib import Path

import torch


def _call(fn, *args):
    status = fn(*args)
    if status:
        raise RuntimeError(f"{fn.__name__} 返回错误码 {status}")


@lru_cache(None)
def _compile(device, source="decode.cu", lookup=False):
    # 这台机器的 PyTorch 自带 NVRTC，直接编译 CUDA 源码就不用另配 C++ 工具链。
    path = Path(torch.__file__).parent / "lib" / "nvrtc64_130_0.dll"
    if not path.exists():
        raise RuntimeError("融合实验依赖 Windows CUDA 13 的 NVRTC，原版图回放不需要。")
    lib = C.WinDLL(str(path))
    driver = C.WinDLL("nvcuda.dll")
    src = Path(__file__).with_name(source).read_bytes()
    program = C.c_void_p()
    _call(lib.nvrtcCreateProgram, C.byref(program), src, source.encode(), 0, None, None)
    try:
        major, minor = torch.cuda.get_device_capability(device)
        target = f"--gpu-architecture=sm_{major}{minor}".encode()
        flags = [target, b"--std=c++17"]
        if lookup:
            flags.append(b"-DLOOKUP=1")
        opts = (C.c_char_p * len(flags))(*flags)
        size = C.c_size_t()
        if lib.nvrtcCompileProgram(program, len(opts), opts):
            _call(lib.nvrtcGetProgramLogSize, program, C.byref(size))
            log = C.create_string_buffer(size.value)
            _call(lib.nvrtcGetProgramLog, program, log)
            raise RuntimeError(log.value.decode(errors="replace"))
        _call(lib.nvrtcGetCUBINSize, program, C.byref(size))
        binary = C.create_string_buffer(size.value)
        _call(lib.nvrtcGetCUBIN, program, binary)
    finally:
        _call(lib.nvrtcDestroyProgram, C.byref(program))
    module = C.c_void_p()
    _call(driver.cuModuleLoadData, C.byref(module), binary)
    functions = {}
    names = ("rotate_store", "attend")
    if source == "fast.cu":
        names = ["activation", "residual", "pre_rope", "tiles", "best3"]
        names.extend(f"mv_{d}_{n}_{w}" for d in (768, 2048) for n in (1, 3) for w in (1, 2, 4))
    for name in names:
        fn = C.c_void_p()
        _call(driver.cuModuleGetFunction, C.byref(fn), module, name.encode())
        functions[name] = fn
    return driver, module, functions


class Kernels:
    def __init__(self, net, mode, *, rows=3, lookup=False):
        if rows not in (1, 3) or (lookup and rows != 3):
            raise ValueError("单步处理一行，三候选和 Lookup 处理三行。")
        self.rows, self.lookup = rows, lookup
        if mode not in ("rope", "attention", "both"):
            raise ValueError("融合方式应为 rope、attention 或 both。")
        c = net.cfg
        if (c.n_heads, c.n_kv_heads, c.head_dim) != (12, 4, 64):
            raise ValueError("这两个核只给当前 12 个查询头、4 个键值头的模型用。")
        for b in net.blocks:
            if not all(isinstance(n, torch.nn.Identity) for n in (b.attn.q_norm, b.attn.k_norm)):
                raise ValueError("当前融合核没做 QK 归一化。")
        self.rope = mode in ("rope", "both")
        self.attention = mode in ("attention", "both")
        self.device = net.embed.weight.device
        with torch.cuda.device(self.device):
            self.driver, self.module, self.functions = _compile(self.device, lookup=lookup)

    def _launch(self, name, grid, slots, tensors, strides=()):
        if torch.cuda.current_device() != self.device.index:
            raise ValueError("当前 CUDA 设备和模型不一致。")
        if (slots.device != self.device or slots.dtype != torch.long
                or slots.shape != (self.rows,) or not slots.is_contiguous()):
            raise ValueError("缓存位置应为同一设备上每行一个连续的 int64。")
        for x, shape in tensors:
            if x.device != self.device or x.dtype != torch.float32 or x.shape != shape:
                raise ValueError(f"{name} 的输入形状、设备或精度不符合要求。")
        # 图回放时不会再进 Python。传 slots 的显存地址，让 kernel 每步自己读最新位置。
        values = [C.c_void_p(x.data_ptr()) for x, _ in tensors]
        values.insert(3 if name == "rotate_store" else 2, C.c_void_p(slots.data_ptr()))
        values.extend(C.c_int(s) for s in strides)
        params = (C.c_void_p * len(values))(*(C.addressof(v) for v in values))
        # 捕获 CUDA Graph 时 PyTorch 切到了另一条 stream，手写 kernel 也要跟过去。
        stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)
        _call(self.driver.cuLaunchKernel, self.functions[name], *grid, 1, 256, 1, 1,
              0, stream, params, None)

    def rotate_store(self, z, cos, sin, slots, kv):
        n = self.rows
        angles = n if self.lookup else 1
        q = z.new_empty((1, n, 12, 64))
        if not all(x.is_contiguous() for x in (z, cos, sin, kv)):
            raise ValueError("旋转和写回用的是连续的 QKV、角度和缓存。")
        self._launch("rotate_store", (n, 4), slots, [
            (z, (1, n, 1280)), (cos, (angles, 64)), (sin, (angles, 64)),
            (q, (1, n, 12, 64)), (kv, (2, 4, 323, 64))])
        return q.transpose(1, 2)

    def attend(self, q, slots, kv):
        n = self.rows
        y = q.new_empty((1, n, 12, 64))
        if not kv.is_contiguous() or q.stride(-1) != 1:
            raise ValueError("缓存要连续，查询的最后一维也要连续。")
        # Q 转置后的形状相同，步长却可能不同。把步长传进去，省掉一次 contiguous() 拷贝。
        self._launch("attend", (12, n), slots, [
            (q, (1, 12, n, 64)), (kv, (2, 4, 323, 64)),
            (y, (1, n, 12, 64))], q.stride()[1:3])
        return y.transpose(1, 2)
