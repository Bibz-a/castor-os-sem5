"""Castor profiling worker (one process = one CUDA context).
Modes
  solo    : time forward+backward+SGD for one model at several batch sizes (also memory, FLOPs, NVML counters)
  pair    : run one model repeatedly inside a fixed wall-clock window; two of these started together
            on the same GPU measure co-location slow-down
  peak    : measure achievable FP32 matmul throughput of this GPU
Prints exactly one JSON line as its last output line.
"""
import sys, os, json, time, math, argparse, threading
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision

p = argparse.ArgumentParser()
p.add_argument("mode"); p.add_argument("--model", default="")
p.add_argument("--batches", default="")            # comma separated (solo)
p.add_argument("--batch", type=int, default=0)     # (pair)
p.add_argument("--duration", type=float, default=3.0)
p.add_argument("--start_at", type=float, default=0.0)
p.add_argument("--device", default="cuda")
p.add_argument("--img", type=int, default=224)     # ImageNet resolution (reduced in CPU test mode)
a = p.parse_args()
dev = torch.device(a.device)
CUDA = dev.type == "cuda"
sync = torch.cuda.synchronize if CUDA else (lambda: None)

# ------------------------------------------------------------------ model zoo (random weights, synthetic data)
class BasicBlock(nn.Module):
    def __init__(s, i, o, stride):
        super().__init__(); s.c1 = nn.Conv2d(i, o, 3, stride, 1, bias=False); s.b1 = nn.BatchNorm2d(o)
        s.c2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); s.b2 = nn.BatchNorm2d(o)
        s.sh = None if (stride == 1 and i == o) else nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))
    def forward(s, x):
        y = F.relu(s.b1(s.c1(x))); y = s.b2(s.c2(y)); return F.relu(y + (x if s.sh is None else s.sh(x)))
def resnet20():
    L = [nn.Conv2d(3, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU()]; i = 16
    for o, st in [(16, 1), (32, 2), (64, 2)]:
        for k in range(3): L.append(BasicBlock(i, o, st if k == 0 else 1)); i = o
    return nn.Sequential(*L, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 10))
def vgg11_cifar():
    cfg = [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"]; L = []; i = 3
    for c in cfg:
        if c == "M": L.append(nn.MaxPool2d(2))
        else: L += [nn.Conv2d(i, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU()]; i = c
    return nn.Sequential(*L, nn.Flatten(), nn.Linear(512, 10))
class DCGAN(nn.Module):
    def __init__(s):
        super().__init__()
        s.g = nn.Sequential(nn.ConvTranspose2d(100, 512, 4, 1, 0, bias=False), nn.BatchNorm2d(512), nn.ReLU(),
                            nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(),
                            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(),
                            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(),
                            nn.ConvTranspose2d(64, 3, 4, 2, 1, bias=False), nn.Tanh())
        s.d = nn.Sequential(nn.Conv2d(3, 64, 4, 2, 1, bias=False), nn.LeakyReLU(.2), nn.Conv2d(64, 128, 4, 2, 1, bias=False), nn.BatchNorm2d(128), nn.LeakyReLU(.2),
                            nn.Conv2d(128, 256, 4, 2, 1, bias=False), nn.BatchNorm2d(256), nn.LeakyReLU(.2), nn.Conv2d(256, 512, 4, 2, 1, bias=False), nn.BatchNorm2d(512),
                            nn.LeakyReLU(.2), nn.Conv2d(512, 1, 4, 1, 0, bias=False), nn.Flatten())
    def forward(s, z): return s.d(s.g(z))
class LSTMLM(nn.Module):
    def __init__(s):
        super().__init__(); s.e = nn.Embedding(10000, 200); s.r = nn.LSTM(200, 650, 2, batch_first=True); s.o = nn.Linear(650, 10000)
    def forward(s, x): return s.o(s.r(s.e(x))[0])
class NeuMF(nn.Module):
    def __init__(s):
        super().__init__(); s.u = nn.Embedding(6040, 64); s.i = nn.Embedding(3706, 64)
        s.m = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU()); s.o = nn.Linear(64 + 32, 1)
    def forward(s, u, i): return s.o(torch.cat([s.m(torch.cat([s.u(u), s.i(i)], 1)), s.u(u)[:, :32] * s.i(i)[:, :32]], 1))
class PointNet(nn.Module):
    def __init__(s):
        super().__init__(); s.f = nn.Sequential(nn.Conv1d(3, 64, 1), nn.BatchNorm1d(64), nn.ReLU(), nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
                                                nn.Conv1d(128, 1024, 1), nn.BatchNorm1d(1024), nn.ReLU()); s.h = nn.Sequential(nn.Linear(1024, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 16))
    def forward(s, x): return s.h(s.f(x).max(2)[0])
class SeqTransformer(nn.Module):       # Multi30K-style encoder-decoder
    def __init__(s, V=8000, d=256, L=3, T=32):
        super().__init__(); s.e = nn.Embedding(V, d); s.t = nn.Transformer(d, 8, L, L, 1024, batch_first=True); s.o = nn.Linear(d, V)
    def forward(s, x, y): return s.o(s.t(s.e(x), s.e(y)))
class BertSmall(nn.Module):            # compact BERT-style encoder (no pretrained weights are downloaded)
    def __init__(s, V=30522, d=512, L=4, T=128):
        super().__init__(); s.e = nn.Embedding(V, d); s.p = nn.Parameter(torch.zeros(1, T, d)); s.t = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 8, 2048, batch_first=True), L); s.o = nn.Linear(d, 2)
    def forward(s, x): return s.o(s.t(s.e(x) + s.p).mean(1))
class DeepSpeech2(nn.Module):
    def __init__(s):
        super().__init__(); s.c = nn.Sequential(nn.Conv2d(1, 32, (41, 11), (2, 2), (20, 5)), nn.BatchNorm2d(32), nn.Hardtanh(0, 20), nn.Conv2d(32, 32, (21, 11), (2, 1), (10, 5)), nn.BatchNorm2d(32), nn.Hardtanh(0, 20))
        s.r = nn.GRU(32 * 41, 512, 3, batch_first=True, bidirectional=True); s.o = nn.Linear(1024, 29)
    def forward(s, x):
        h = s.c(x); b, c, f, t = h.shape; h = h.permute(0, 3, 1, 2).reshape(b, t, c * f); return s.o(s.r(h)[0])

def build(name):
    """returns (module, batch_maker(b)->tuple, loss(module, tuple)->scalar, default per-GPU batch)"""
    ce = lambda lo, y: F.cross_entropy(lo.reshape(-1, lo.shape[-1]), y.reshape(-1))
    img = lambda b, s: (torch.randn(b, 3, s, s, device=dev), torch.randint(0, 10, (b,), device=dev))
    tv = torchvision.models
    if name == "CIFAR10_ResNet20":     return resnet20(), lambda b: img(b, 32), lambda m, d: F.cross_entropy(m(d[0]), d[1])
    if name == "CIFAR10_EfficientNet": return tv.efficientnet_b0(num_classes=10), lambda b: img(b, 32), lambda m, d: F.cross_entropy(m(d[0]), d[1])
    if name == "CIFAR10_MobileNetV2":  return tv.mobilenet_v2(num_classes=10), lambda b: img(b, 32), lambda m, d: F.cross_entropy(m(d[0]), d[1])
    if name == "CIFAR10_ResNet18":     return tv.resnet18(num_classes=10), lambda b: img(b, 32), lambda m, d: F.cross_entropy(m(d[0]), d[1])
    if name == "CIFAR10_VGG11":        return vgg11_cifar(), lambda b: img(b, 32), lambda m, d: F.cross_entropy(m(d[0]), d[1])
    if name == "ImageNet_MobileNetV3": return tv.mobilenet_v3_large(num_classes=1000), lambda b: (torch.randn(b, 3, a.img, a.img, device=dev), torch.randint(0, 1000, (b,), device=dev)), lambda m, d: F.cross_entropy(m(d[0]), d[1])
    if name == "ImageNet_ResNet50":    return tv.resnet50(num_classes=1000), lambda b: (torch.randn(b, 3, a.img, a.img, device=dev), torch.randint(0, 1000, (b,), device=dev)), lambda m, d: F.cross_entropy(m(d[0]), d[1])
    if name == "DCGAN":                return DCGAN(), lambda b: (torch.randn(b, 100, 1, 1, device=dev),), lambda m, d: F.binary_cross_entropy_with_logits(m(d[0]), torch.ones(d[0].shape[0], 1, device=dev))
    if name == "LSTM":                 return LSTMLM(), lambda b: (torch.randint(0, 10000, (b, 35), device=dev),) * 2, lambda m, d: ce(m(d[0]), d[1])
    if name == "NeuMF":                return NeuMF(), lambda b: (torch.randint(0, 6040, (b,), device=dev), torch.randint(0, 3706, (b,), device=dev), torch.rand(b, 1, device=dev)), lambda m, d: F.binary_cross_entropy_with_logits(m(d[0], d[1]), d[2])
    if name == "PointNet":             return PointNet(), lambda b: (torch.randn(b, 3, 1024, device=dev), torch.randint(0, 16, (b,), device=dev)), lambda m, d: F.cross_entropy(m(d[0]), d[1])
    if name == "Multi30K_Transformer": return SeqTransformer(), lambda b: (torch.randint(0, 8000, (b, 32), device=dev),) * 2, lambda m, d: ce(m(d[0], d[1]), d[1])
    if name == "BERT":                 return BertSmall(), lambda b: (torch.randint(0, 30522, (b, 128), device=dev), torch.randint(0, 2, (b,), device=dev)), lambda m, d: F.cross_entropy(m(d[0]), d[1])
    if name == "DeepSpeech2":          return DeepSpeech2(), lambda b: (torch.randn(b, 1, 161, 160, device=dev),), lambda m, d: m(d[0]).pow(2).mean()
    raise ValueError(name)

# ------------------------------------------------------------------ NVML sampler (optional)
class Nvml:
    def __init__(s):
        s.ok = False; s.g, s.m, s.tx, s.rx = [], [], [], []; s.stop = False
        if not CUDA: return
        try:
            import pynvml; s.nv = pynvml; pynvml.nvmlInit()
            idx = torch.cuda.current_device(); vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            if vis and vis.split(",")[0].strip().isdigit(): idx = int(vis.split(",")[0])
            s.h = pynvml.nvmlDeviceGetHandleByIndex(idx); s.ok = True
        except Exception:
            s.ok = False
    def _run(s):
        while not s.stop:
            try:
                u = s.nv.nvmlDeviceGetUtilizationRates(s.h); s.g.append(u.gpu); s.m.append(u.memory)
            except Exception: pass
            try:
                s.tx.append(s.nv.nvmlDeviceGetPcieThroughput(s.h, s.nv.NVML_PCIE_UTIL_TX_BYTES)); s.rx.append(s.nv.nvmlDeviceGetPcieThroughput(s.h, s.nv.NVML_PCIE_UTIL_RX_BYTES))
            except Exception: pass
            time.sleep(0.05)
    def start(s):
        s.g, s.m, s.tx, s.rx = [], [], [], []; s.stop = False
        if s.ok: s.th = threading.Thread(target=s._run, daemon=True); s.th.start()
    def end(s):
        s.stop = True
        if s.ok: s.th.join(timeout=1)
        mean = lambda v: float(sum(v) / len(v)) if v else float("nan")
        return dict(gpu_util=mean(s.g) / 100, mem_util=mean(s.m) / 100, pcie_tx=mean(s.tx) / 1e6, pcie_rx=mean(s.rx) / 1e6)   # PCIe in GB/s

# ------------------------------------------------------------------ helpers
def make_step(model, mk, lossf, b):
    opt = torch.optim.SGD(model.parameters(), lr=1e-4); data = mk(b)
    def step():
        opt.zero_grad(set_to_none=True); loss = lossf(model, data); loss.backward(); opt.step()
    return step
def timed(step, duration, min_iters=5, warm=3, t_start=None, t_stop=None):
    for _ in range(warm): step()
    sync(); ts = []
    if t_start is not None:                       # wall-clock window (pair mode)
        while time.time() < t_start: time.sleep(0.005)
        while time.time() < t_stop:
            s = time.perf_counter(); step(); sync(); ts.append(time.perf_counter() - s)
        ts = ts[1:-1] if len(ts) > 4 else ts
    else:
        t0 = time.time()
        while time.time() - t0 < duration or len(ts) < min_iters:
            s = time.perf_counter(); step(); sync(); ts.append(time.perf_counter() - s)
    return sum(ts) / len(ts), len(ts)

out = {}
try:
    if a.mode == "peak":
        n = 4096 if CUDA else 1024; x = torch.randn(n, n, device=dev); y = torch.randn(n, n, device=dev)
        for _ in range(3): x @ y
        sync(); t0 = time.perf_counter(); k = 20
        for _ in range(k): x @ y
        sync(); out = dict(peak_tflops=2 * n ** 3 * k / (time.perf_counter() - t0) / 1e12, gpu=torch.cuda.get_device_name(0) if CUDA else "cpu")
    elif a.mode == "solo":
        model, mk, lossf = build(a.model); model = model.to(dev).train()
        nparams = sum(q.numel() for q in model.parameters()); nv = Nvml(); res = []
        for b in [int(v) for v in a.batches.split(",")]:
            try:
                if CUDA: torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                step = make_step(model, mk, lossf, b)
                try:
                    from torch.utils.flop_counter import FlopCounterMode
                    with FlopCounterMode(display=False) as fc: step()
                    flops = float(fc.get_total_flops())
                except Exception: flops = float("nan")
                nv.start(); t, n = timed(step, a.duration); ind = nv.end()
                mem = (torch.cuda.max_memory_allocated() / 2 ** 30) if CUDA else float("nan")
                res.append(dict(batch=b, iter_s=t, n=n, mem_gb=mem, flops=flops, **ind))
            except RuntimeError as e:
                if "out of memory" in str(e).lower(): res.append(dict(batch=b, oom=True)); torch.cuda.empty_cache()
                else: raise
        out = dict(model=a.model, params=nparams, runs=res)
    elif a.mode == "pair":
        model, mk, lossf = build(a.model); model = model.to(dev).train(); step = make_step(model, mk, lossf, a.batch)
        for _ in range(3): step()
        sync(); ready = time.time() < a.start_at - 0.5
        t, n = timed(step, 0, warm=0, t_start=a.start_at, t_stop=a.start_at + a.duration)
        out = dict(model=a.model, batch=a.batch, iter_s=t, n=n, ready=bool(ready))
except Exception as e:
    out = dict(error=f"{type(e).__name__}: {e}"[:300])
print(json.dumps(out))