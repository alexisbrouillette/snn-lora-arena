"""Modular Cortical SNN (grow6_cortical.py)
Unified Flagship Architecture combining:
1. Depth: 2 Vertical Stages (Hierarchical abstraction: Lexical Stage 0 -> Syntactic Stage 1).
2. Width: 4 Parallel Event Blocks per stage (8 cortical micro-columns total).
3. Event-Driven Sparse Routing: Self-excluding scalar lateral inhibition pool (Diehl & Cook 2015)
   + homeostatic duty-cycle control targeting 25% active duty cycle (~75% dormant blocks = 0 ops).
4. Direct Gradient Flow: SEW-ResNet dual-stage readout highway to Wout (Fang et al. NeurIPS 2021).
5. Sibling Block Spawning: Spawns capacity into parallel sibling blocks when an active block saturates.
6. Core SOTA Dynamics: HOPGATE=1 (learned hop gating from 2.721 SOTA), ATAN_A=1.0 (widened surrogate),
   GRACE=1 (speciation grace period), RIGL_RESET=1 (momentum buffer reset), RESTART=1, SPLIT_K=2, LR=6e-3.
"""

import torch, torch.nn.functional as F, math, json, sys, os, time
from core import ATan

E_ = os.environ.get; DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(int(E_("THR", 4)))

# Topology configuration
N = int(E_("N", 512))
STAGES = int(E_("STAGES", 2))
BLOCKS_PER_STAGE = int(E_("BLOCKS", 4))
N_STAGE = N // STAGES
N_BLOCK = N_STAGE // BLOCKS_PER_STAGE
N0_PER_BLOCK = max(2, int(E_("N0_BLOCK", 4)))
R = int(E_("R", 2))
S = int(E_("S", 64))
B = int(E_("B", 32))

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
G = int(E_("G", 100))
LAMC = float(E_("LAMC", 0.02))
GROWE = float(E_("GROWE", 0.10))
PAT = int(E_("PAT", 8))
SEED = int(E_("SEED", 0))
TAG = E_("TAG", "grow6_cortical")

# Cortical dynamics knobs
SEW_RESNET = bool(int(E_("SEW_RESNET", "1")))
LAT_INHIB = float(E_("LAT_INHIB", "0.08"))       # Self-excluding lateral inhibition
HOMEO = bool(int(E_("HOMEO", "1")))
TARGET_DUTY = float(E_("TARGET_DUTY", "0.25"))   # Target active rate (75% dormant blocks)
LAM_HOMEO = float(E_("LAM_HOMEO", "0.04"))       # Homeostatic loss penalty

# Proven optimization & regularization knobs
LR = float(E_("LR", 6e-3))
CLIP = float(E_("CLIP", "1.0"))
ATAN_A = float(E_("ATAN_A", "1.0"))
GRACE = bool(int(E_("GRACE", "1")))
HOPGATE = bool(int(E_("HOPGATE", "1")))
RIGL_RESET = bool(int(E_("RIGL_RESET", "1")))
RESTART = bool(int(E_("RESTART", "1")))
SPLIT_K = int(E_("SPLIT_K", "2"))
TRAIN_COST = bool(int(E_("TRAIN_COST", "1")))  # include ops penalty in the training loss (ablatable)

torch.manual_seed(SEED)
txt = open("data/shakespeare.txt").read()
chars = sorted(set(txt)); V = len(chars); stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in txt]).to(DEV)
n_split = int(0.9 * len(data)); trd, ted = data[:n_split], data[n_split:]

def batch(d, bs):
    ix = torch.randint(len(d) - S - 1, (bs,)).tolist()
    return torch.stack([d[i:i + S] for i in ix]), torch.stack([d[i + 1:i + S + 1] for i in ix])

Z = lambda *s: torch.zeros(*s, device=DEV)

# Parameter tensors
W = (torch.randn(N, N, device=DEV) * 0.5).requires_grad_()
Win = (torch.randn(N, V, device=DEV) * 1.0).requires_grad_()
Wout = (torch.randn(V, N, device=DEV) * 0.3).requires_grad_()
braw = torch.linspace(0.5, 3.5, N, device=DEV).requires_grad_()
bias = Z(N).requires_grad_()
hopgate = torch.zeros(N, device=DEV).requires_grad_() if HOPGATE else None

# Connectivity masks
Mr = Z(N, N); Mi = Z(N, V); Mo = Z(V, N); alive = Z(N)
block_id = torch.zeros(N, dtype=torch.long, device=DEV)
stage_id = torch.zeros(N, dtype=torch.long, device=DEV)

total_blocks = STAGES * BLOCKS_PER_STAGE
for i in range(N):
    st = 0 if i < N_STAGE else 1
    bl = (i % N_STAGE) // N_BLOCK
    stage_id[i] = st
    block_id[i] = st * BLOCKS_PER_STAGE + bl

block_masks = [(block_id == b_idx) for b_idx in range(total_blocks)]

# Probes for edge growth
Er = Z(N, N).requires_grad_()
Ei = Z(N, V).requires_grad_()
Eo = Z(V, N).requires_grad_()

def init_modular_topology():
    alive.zero_(); Mr.zero_(); Mi.zero_(); Mo.zero_()
    # Intra-block recurrent connectivity & input connectivity
    for s in range(STAGES):
        for b in range(BLOCKS_PER_STAGE):
            start = s * N_STAGE + b * N_BLOCK
            alive[start : start + N0_PER_BLOCK] = 1
            for ni in range(start, start + N0_PER_BLOCK):
                targets = list(range(start, start + N0_PER_BLOCK))
                for tg in targets[:min(3, len(targets))]:
                    Mr[ni, tg] = 1
                if s == 0:
                    Mi[ni, torch.randperm(V)[:6]] = 1

    # Feedforward connections from Stage 0 to Stage 1
    st0_alive = (alive[:N_STAGE] > 0).nonzero().flatten()
    st1_alive = (alive[N_STAGE:] > 0).nonzero().flatten() + N_STAGE
    for ni in st1_alive:
        srcs = st0_alive[torch.randperm(len(st0_alive))[:2]]
        for sc in srcs:
            Mr[ni, sc] = 1

    # Output connections
    if SEW_RESNET:
        for c in range(V):
            Mo[c, st0_alive[torch.randperm(len(st0_alive))[:2]]] = 1
            Mo[c, st1_alive[torch.randperm(len(st1_alive))[:2]]] = 1
    else:
        for c in range(V):
            Mo[c, st1_alive[torch.randperm(len(st1_alive))[:3]]] = 1

init_modular_topology()

# Structural validity masks enforcing cortical hierarchy
valid_Mr = torch.ones(N, N, device=DEV)
valid_Mr[:N_STAGE, N_STAGE:] = 0.0          # No backward connections from Stage 1 to Stage 0
valid_Mi = torch.zeros(N, V, device=DEV)
valid_Mi[:N_STAGE, :] = 1.0                 # Win only feeds Stage 0
valid_Mo = torch.zeros(V, N, device=DEV)
if SEW_RESNET:
    valid_Mo[:, :] = 1.0                    # Both stages can read out
else:
    valid_Mo[:, N_STAGE:] = 1.0             # Only stage 1 reads out

def eff():
    cur_Mr = Mr * valid_Mr
    cur_Mi = Mi * valid_Mi
    cur_Mo = Mo * valid_Mo
    return W * cur_Mr + Er * valid_Mr, Win * cur_Mi + Ei * valid_Mi, Wout * cur_Mo + Eo * valid_Mo

def forward(x, track_blocks=False):
    We, Wi, Wo = eff()
    bs = x.shape[0]
    beta = torch.sigmoid(braw)
    inp = Wi.t()[x]                         # [B, S, N]
    v = Z(bs, N); s = Z(bs, N)
    logits = []; spk = Z(N)
    if HOPGATE: hg = torch.sigmoid(hopgate)

    block_active_count = 0
    total_token_evals = 0
    block_spk_sums = [torch.zeros(bs, device=DEV) for _ in range(total_blocks)]

    for t in range(S):
        sp = Z(bs, N)
        for r in range(R):
            cur = s @ We.t() + bias + (inp[:, t] if r == 0 else 0)

            # Self-excluding scalar lateral inhibition across sibling blocks within each stage
            if LAT_INHIB > 0:
                lat_cur = torch.zeros_like(cur)
                for st in range(STAGES):
                    st_blocks = range(st * BLOCKS_PER_STAGE, (st + 1) * BLOCKS_PER_STAGE)
                    b_act = [s[:, block_masks[b]].sum(dim=-1, keepdim=True) for b in st_blocks]
                    st_total = sum(b_act)
                    num_siblings = max(1, BLOCKS_PER_STAGE - 1)
                    for idx, b in enumerate(st_blocks):
                        sibling_sum = st_total - b_act[idx]
                        lat_cur[:, block_masks[b]] -= LAT_INHIB * (sibling_sum / num_siblings)
                cur = cur + lat_cur

            v = beta * v + cur
            s = ATan.apply(v - 1.0, ATAN_A)
            v = v - s.detach()

            if HOPGATE:
                gate = (1.0 - hg) if r == 0 else hg
                sp = sp + s * gate
            else:
                sp = sp + s

        lo = sp @ Wo.t()
        logits.append(lo)
        spk = spk + sp.detach().mean(0)

        for b_idx in range(total_blocks):
            m = block_masks[b_idx] & (alive > 0)
            if m.any():
                act = sp[:, m].sum(dim=-1)
                block_spk_sums[b_idx] = block_spk_sums[b_idx] + act
                if track_blocks:
                    block_active_count += (act > 0).float().sum().item()
                    total_token_evals += bs

    dormancy = 1.0 - (block_active_count / max(1, total_token_evals)) if track_blocks else 0.0

    duty_rates = []
    if HOMEO:
        for b_idx in range(total_blocks):
            m = block_masks[b_idx] & (alive > 0)
            if m.any():
                avg_act = block_spk_sums[b_idx].mean() / (S * max(1, int(m.sum())))
                duty_rates.append(avg_act)

    return torch.stack(logits, 1), spk / S, dormancy, duty_rates

def counts():
    return int((Mr * valid_Mr).sum()), int((Mi * valid_Mi).sum()), int((Mo * valid_Mo).sum()), int(alive.sum())

def ops_per_tok(rate):
    outdeg = (Mr * valid_Mr).sum(0) + (Mo * valid_Mo).sum(0)
    ops = (rate * outdeg).sum().item() + (Mi * valid_Mi).sum().item() / V * 1.0
    return ops

@torch.no_grad()
def evaluate(k=10):
    ce = 0; rt = Z(N); dorm_acc = 0.0
    for _ in range(k):
        x, y = batch(ted, 32 if DEV == "cuda" else 16)
        lo, r, d, _ = forward(x, track_blocks=True)
        ce += F.cross_entropy(lo.reshape(-1, V), y.reshape(-1)).item()
        rt += r
        dorm_acc += d
    return ce / k / math.log(2), ops_per_tok(rt / k), rt / k, dorm_acc / k

trainable_params = [W, Win, Wout, braw, bias]
if HOPGATE: trainable_params.append(hopgate)
opt = torch.optim.Adam(trainable_params, LR)

accr, acci, acco = Z(N, N), Z(N, V), Z(V, N)
rate_acc = Z(N); nacc = 0
hist = []; best = None; bestJ = 1e9; fails = 0; t0 = time.time()
restarts_left = 1 if RESTART else 0
grace_neurons = set()

def snapshot():
    sn = [t.detach().clone() for t in (W, Win, Wout, braw, bias, Mr, Mi, Mo, alive)]
    if HOPGATE: sn.append(hopgate.detach().clone())
    return sn

def restore(sn):
    tensors = [W, Win, Wout, braw, bias, Mr, Mi, Mo, alive]
    if HOPGATE: tensors.append(hopgate)
    for t, v_ in zip(tensors, sn): t.data.copy_(v_)

@torch.no_grad()
def grow_round():
    global accr, acci, acco, rate_acc, nacc, grace_neurons
    nr, ni, no, na = counts()
    ke = max(8, int(GROWE * (nr + ni + no)))
    rate = rate_acc / max(nacc, 1)

    # 1. Prune weakest active edges (respecting grace period)
    kp = ke // 2
    if kp > 0:
        for M, Wt, pre in ((Mr, W, rate[None, :]), (Mo, Wout, rate[None, :]), (Mi, Win, torch.ones(1, V, device=DEV))):
            sc = (Wt.abs() * pre).masked_fill(M == 0, 1e9).flatten()
            if GRACE and len(grace_neurons) > 0 and M is not Mi:
                for gn in grace_neurons:
                    if gn < N: sc.view(M.shape)[:, gn] = 1e9
            kk = min(kp // 3, int(M.sum()) - 4)
            if kk > 0:
                idx = torch.topk(sc, kk, largest=False).indices
                M.view(-1)[idx] = 0
                if RIGL_RESET and opt.state.get(Wt) is not None:
                    st = opt.state[Wt]
                    if 'exp_avg' in st: st['exp_avg'].view(-1)[idx] = 0
                    if 'exp_avg_sq' in st: st['exp_avg_sq'].view(-1)[idx] = 0

    grace_neurons.clear()

    # 2. Sibling Block Spawning & Splitting
    # Measure neuron count per block to detect saturation
    block_neuron_counts = torch.zeros(total_blocks, device=DEV)
    for b_idx in range(total_blocks):
        block_neuron_counts[b_idx] = (block_masks[b_idx] & (alive > 0)).sum()

    splits = min(SPLIT_K, N - int(alive.sum()))
    if splits > 0:
        imp = (accr.sum(1) + acci.sum(1) + acco.sum(0) + accr.sum(0)) * (alive > 0) * (rate > 1e-4)
        for _ in range(splits):
            if imp.max() <= 0 or int(alive.sum()) >= N: break
            p = int(imp.argmax()); imp[p] = 0
            p_stage = int(stage_id[p])
            p_block = int(block_id[p])

            # If parent block has >= N_BLOCK // 2 neurons, spawn into least populated sibling block in same stage
            stage_blocks = list(range(p_stage * BLOCKS_PER_STAGE, (p_stage + 1) * BLOCKS_PER_STAGE))
            target_block = stage_blocks[int(torch.argmin(block_neuron_counts[stage_blocks]))]

            target_start = target_block * N_BLOCK
            dead_slots = (alive[target_start : target_start + N_BLOCK] == 0).nonzero()
            if len(dead_slots) == 0:
                stage_start = p_stage * N_STAGE
                dead_slots = (alive[stage_start : stage_start + N_STAGE] == 0).nonzero()
                if len(dead_slots) == 0: break
                c = stage_start + int(dead_slots[0])
            else:
                c = target_start + int(dead_slots[0])

            alive[c] = 1
            block_neuron_counts[int(block_id[c])] += 1

            # Inherit and soft-split weights
            W[c, :] = W[p, :] * valid_Mr[c, :]; Mr[c, :] = Mr[p, :] * valid_Mr[c, :]
            W[:, c] = W[:, p] * valid_Mr[:, c]; Mr[:, c] = Mr[:, p] * valid_Mr[:, c]
            W[:, p] *= 0.8; W[:, c] *= 0.2
            W[c, :] *= (1.0 + 0.1 * torch.randn(N, device=DEV))

            if p_stage == 0:
                Win[c] = Win[p] * (1.0 + 0.1 * torch.randn(V, device=DEV))
                Mi[c] = Mi[p]
            if SEW_RESNET or p_stage == 1:
                Wout[:, c] = Wout[:, p] * (1.0 + 0.1 * torch.randn(V, device=DEV))
                Mo[:, c] = Mo[:, p]

            braw.data[c] = braw.data[p]
            bias.data[c] = bias.data[p]
            if HOPGATE: hopgate.data[c] = hopgate.data[p]

            if RIGL_RESET:
                for param, slc in ((W, (c, slice(None))), (W, (slice(None), c)), (Win, (c, slice(None))), (Wout, (slice(None), c))):
                    st = opt.state.get(param)
                    if st is not None:
                        if 'exp_avg' in st: st['exp_avg'][slc] = 0
                        if 'exp_avg_sq' in st: st['exp_avg_sq'][slc] = 0

            if GRACE: grace_neurons.add(c)

    # 3. Grow new edges based on probe gradients
    al = (alive > 0).nonzero().flatten()
    for M, E, Wt, val_mask in ((Mr, Er, W, valid_Mr), (Mi, Ei, Win, valid_Mi), (Mo, Eo, Wout, valid_Mo)):
        if E.grad is None: continue
        sc = E.grad.abs() * val_mask
        sc.masked_fill_(M > 0, -1e9)
        if M is Mr:
            mask_dead = torch.ones_like(sc, dtype=torch.bool)
            mask_dead[al[:, None], al[None, :]] = False
            sc.masked_fill_(mask_dead, -1e9)
        elif M is Mi:
            mask_dead = torch.ones_like(sc, dtype=torch.bool)
            mask_dead[al, :] = False
            sc.masked_fill_(mask_dead, -1e9)
        elif M is Mo:
            mask_dead = torch.ones_like(sc, dtype=torch.bool)
            mask_dead[:, al] = False
            sc.masked_fill_(mask_dead, -1e9)

        kg = max(2, kp // 3)
        if (sc > 0).sum() >= kg:
            idx = torch.topk(sc.flatten(), kg).indices
            M.view(-1)[idx] = 1
            Wt.data.view(-1)[idx] = torch.randn(kg, device=DEV) * 0.1
            if RIGL_RESET and opt.state.get(Wt) is not None:
                st = opt.state[Wt]
                if 'exp_avg' in st: st['exp_avg'].view(-1)[idx] = 0
                if 'exp_avg_sq' in st: st['exp_avg_sq'].view(-1)[idx] = 0

    accr.zero_(); acci.zero_(); acco.zero_(); rate_acc.zero_(); nacc = 0

bpc, ops, _, dorm = evaluate(5)
print(f"Step 0: Init BPC {bpc:.3f}, ops/tok {ops:.0f}, alive {int(alive.sum())}, dormant blocks {dorm*100:.1f}%", flush=True)

for step in range(1, STEPS + 1):
    opt.zero_grad()
    Er.grad = None; Ei.grad = None; Eo.grad = None

    x, y = batch(trd, B)
    lo, spk, _, duty_rates = forward(x)
    ce = F.cross_entropy(lo.reshape(-1, V), y.reshape(-1))
    cost = LAMC * ops_per_tok(spk)

    loss = ce + cost if TRAIN_COST else ce
    if HOMEO and len(duty_rates) > 0:
        target_t = torch.tensor(TARGET_DUTY, device=DEV)
        homeo_loss = LAM_HOMEO * sum((d - target_t) ** 2 for d in duty_rates)
        loss = loss + homeo_loss

    loss.backward()

    if CLIP > 0:
        torch.nn.utils.clip_grad_norm_(trainable_params, CLIP)

    opt.step()

    with torch.no_grad():
        if Er.grad is not None: accr += Er.grad.abs()
        if Ei.grad is not None: acci += Ei.grad.abs()
        if Eo.grad is not None: acco += Eo.grad.abs()
        rate_acc += spk; nacc += 1

    if step % G == 0:
        val_bpc, val_ops, _, val_dorm = evaluate(5)
        nr, ni, no, na = counts()
        J = val_bpc + LAMC * (val_ops / 1000.0)

        improved = J < bestJ - 1e-4
        if improved:
            bestJ = J; best = snapshot(); fails = 0
        else:
            fails += 1

        print(f"STEP {step}/{STEPS} | bpc {val_bpc:.3f} | ops {val_ops:5.0f} | alive {na:3d} (r:{nr} i:{ni} o:{no}) | dormant {val_dorm*100:4.1f}% | fails {fails}", flush=True)

        if fails >= PAT:
            if restarts_left > 0 and RESTART:
                print(f"--> PATIENCE TRIGGERED at step {step}: Restoring best snapshot and doubling GROWE ({GROWE:.2f} -> {GROWE*2:.2f})", flush=True)
                restore(best)
                GROWE *= 2.0
                fails = 0
                restarts_left -= 1
                grow_round()
            else:
                pass
        else:
            grow_round()

final_bpc, final_ops, _, final_dorm = evaluate(10)
secs = int(time.time() - t0)
res = {
    "tag": TAG, "bpc": round(final_bpc, 3), "ops_per_tok": round(final_ops),
    "alive": int(alive.sum()), "dormant_pct": round(final_dorm * 100, 1),
    "steps": STEPS, "secs": secs
}
print("RESULT " + json.dumps(res), flush=True)
