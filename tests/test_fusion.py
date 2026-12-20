import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

from zh_lm.model import apply_rope, build_model
from zh_lm.fusion import Kernels


@unittest.skipUnless(torch.cuda.is_available() and
                     (Path(torch.__file__).parent / "lib/nvrtc64_130_0.dll").exists(),
                     "融合测试用 Windows、CUDA 和 NVRTC 13")
class FusionTests(unittest.TestCase):
    @torch.inference_mode()
    def test_positions_and_isolation(self):
        # kernel 里写死了 12 个 Q head 和 4 个 KV head，不能套用其他测试的小模型配置。
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(37)
            net = build_model().cuda().eval()
        kernels = Kernels(net, "both")
        rng = torch.Generator(device="cuda").manual_seed(737)
        z = torch.randn(1, 3, 1280, device="cuda", generator=rng)
        # 320 个历史位置再加三个候选，正好写满 323 格。
        for n in (2, 7, 31, 32, 33, 192, 255, 256, 319, 320):
            with self.subTest(n=n):
                slots = torch.arange(n, n + 3, device="cuda")
                cos, sin = net.cos[n:n+1], net.sin[n:n+1]
                cache = torch.randn(2, 4, 323, 64, device="cuda", generator=rng)
                cache[:, :, n:] = 99.
                ref = cache.clone()
                q, k, v = [a.view(1, 3, -1, 64).transpose(1, 2)
                           for a in z.split((768, 256, 256), dim=-1)]
                ref[0, :, n:n+3] = apply_rope(k, cos, sin)[0]
                ref[1, :, n:n+3] = v[0]
                actual = kernels.rotate_store(z, cos, sin, slots, cache)
                self.assertTrue(torch.equal(actual, apply_rope(q, cos, sin)))
                self.assertTrue(torch.equal(cache, ref))
                y = kernels.attend(actual, slots, cache)
                for row in range(3):
                    # 把另外两个候选直接拿掉，再用 FP64 重算。这样能查出 kernel 有没有读到别人的 K/V。
                    k1, v1 = torch.cat((ref[:, :, :n], ref[:, :, n+row:n+row+1]), dim=2)
                    key = k1.repeat_interleave(3, dim=0).double()
                    val = v1.repeat_interleave(3, dim=0).double()
                    query = actual[0, :, row:row+1].double()
                    expected = F.softmax(query @ key.transpose(1, 2) / 8, -1) @ val
                    torch.testing.assert_close(y[0, :, row:row+1], expected.float(),
                                               atol=2e-6, rtol=2e-6)
