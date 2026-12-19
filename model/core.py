import torch, torch.nn as nn, math

class ATan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a=2.0):
        ctx.save_for_backward(x); ctx.a = a
        return (x >= 0).to(x.dtype)
    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors; a = ctx.a
        return g * (a / 2) / (1 + (math.pi / 2 * a * x) ** 2), None

class PowTwo(torch.autograd.Function):
    """Round weights to signed power of 2 (STE). Multiply -> shift."""
    @staticmethod
    def forward(ctx, w, lo=-8):
        s = torch.sign(w); e = torch.round(torch.log2(w.abs().clamp_min(1e-12))).clamp(lo, 0)
        q = s * 2.0 ** e
        return torch.where(w.abs() < 2.0 ** (lo - 1), torch.zeros_like(w), q)
    @staticmethod
    def backward(ctx, g): return g, None

class Lin(nn.Linear):
    def __init__(s, i, o, pow2=False): super().__init__(i, o, bias=False); s.pow2 = pow2
    def forward(s, x): return nn.functional.linear(x, PowTwo.apply(s.weight) if s.pow2 else s.weight)

class LIF(nn.Module):
    """Multi-step LIF. input [T,B,F] -> spikes [T,B,F]. beta=0.5 or 0.875 are shifts."""
    def __init__(s, beta=0.875, th=1.0): super().__init__(); s.beta, s.th = beta, th
    def forward(s, x):
        v = torch.zeros_like(x[0]); out = []
        for t in range(x.shape[0]):
            v = s.beta * v + x[t]
            sp = ATan.apply(v - s.th)
            v = v - sp.detach() * s.th
            out.append(sp)
        return torch.stack(out)

class SNN(nn.Module):
    def __init__(s, hid=256, T=15, pow2=False, beta=0.875):
        super().__init__(); s.T = T
        s.f1, s.f2 = Lin(784, hid, pow2), Lin(hid, 10, pow2)
        s.n1, s.n2 = LIF(beta), LIF(beta); s.count = 0
    def forward(s, x, enc="rate"):
        x = x.flatten(1)
        if enc == "rate":   inp = (torch.rand(s.T, *x.shape) < x).float()
        elif enc == "latency":  # bright pixel -> early single spike
            t = ((1 - x) * (s.T - 1)).round().long()
            inp = torch.zeros(s.T, *x.shape).scatter_(0, t[None], (x > 0.05).float()[None])
        s1 = s.n1(s.f1(inp)); s2 = s.n2(s.f2(s1))
        s.count = (inp.sum() + s1.sum() + s2.sum()).item() / x.shape[0]
        return s2.mean(0)  # rate readout

class LIFPar(nn.Module):
    """Parallel LIF, no reset: V = K @ X with K[t,s]=beta^(t-s) (causal, linear). All T at once. [T,B,F]."""
    def __init__(s, beta=0.875, th=1.0): super().__init__(); s.beta, s.th = beta, th
    def forward(s, x):
        T = x.shape[0]; i = torch.arange(T, device=x.device)
        d = (i[:, None] - i[None, :]).clamp_min(0).to(x.dtype)
        Km = torch.where(i[:, None] >= i[None, :], s.beta ** d, torch.zeros_like(d))
        v = (Km @ x.reshape(T, -1)).reshape(x.shape)
        return ATan.apply(v - s.th)

class LIFMT(nn.Module):
    """Parallel no-reset LIF with learnable per-neuron decay (multi-timescale) and threshold. [T,B,F]."""
    def __init__(s, F, th=1.0):
        super().__init__()
        s.b = nn.Parameter(torch.linspace(-2, 3, F))      # beta=sigmoid: 0.12 .. 0.95 spread
        s.th = nn.Parameter(torch.full((F,), th))
    def forward(s, x):
        T = x.shape[0]; i = torch.arange(T, device=x.device)
        d = (i[:, None] - i[None, :]).clamp_min(0).to(x.dtype)[..., None]
        Km = torch.where((i[:, None] >= i[None, :])[..., None], torch.sigmoid(s.b) ** d, torch.zeros_like(d))
        v = torch.einsum('tsf,sbf->tbf', Km, x)
        return ATan.apply(v - s.th)

class LIFV(LIFPar):
    """Returns the membrane voltage (no threshold) so several thresholds can read the same trace."""
    def forward(s, x):
        T = x.shape[0]; i = torch.arange(T, device=x.device)
        d = (i[:, None] - i[None, :]).clamp_min(0).to(x.dtype)
        Km = torch.where(i[:, None] >= i[None, :], s.beta ** d, torch.zeros_like(d))
        return (Km @ x.reshape(T, -1)).reshape(x.shape)
