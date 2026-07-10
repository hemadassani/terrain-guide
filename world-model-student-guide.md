# Terrain: Building a Predictive World Model for Loaded Humanoid Locomotion

**Technical guide. UC Berkeley AI Hackathon 2026, Nebius Physical AI Track.**

Every claim in this guide is either (a) cited to a published paper, (b) reproducible from a command or code block, or (c) explicitly marked **[measured by us]**. Design principles are grounded in the references at the end.

---

## 1. System Overview

| Stage | Component | Input | Output | Result |
|---|---|---|---|---|
| 1 | MLP locomotion policy (PPO) | proprioceptive state | joint-position targets | 70.59% fall-rate reduction, 600% longer transport before failure [measured by us] |
| 2 | CNN predictive world model | K stacked (state, action) frames | predicted next-state delta | 7x median distance under load vs. policy alone [measured by us] |
| 3 | Serving stack | 5 terrain parameters | joint trajectories | browser demo (FastAPI + Three.js URDF viewer) |

**Definition.** A world model is a learned dynamics function `f(state_t, action_t) -> state_{t+1}` used for prediction or planning (Ha and Schmidhuber, 2018).

**Hardware.** One Nebius L40S GPU. RL training ~10 h, world-model training ~2 h. Spend: ~$30 of a $150 credit [measured by us].

---

## 2. Architecture Selection: A Budget Problem

We attempted three architectures. Outcomes:

| Architecture | Hackathon (24 h) | Post-hackathon | Failure/success driver |
|---|---|---|---|
| vJEPA-based | not usable in window | **succeeded, best performer** (Section 8) | fixed integration cost: embodiment mapping, action-space bridging, data conversion. Days of work, not hours |
| Transformer dynamics model | overfit, val loss diverged | not revisited | low inductive bias requires large data; we had ~200k transitions from one policy |
| 1D-CNN delta predictor | **shipped** | still correct for its constraints | locality prior across time and joints matches robot dynamics, converges on small data |

**Grounding for the tradeoff:**

- Small MLP/CNN dynamics models trained on hundreds of thousands of transitions are standard and effective in model-based RL (Nagabandi et al., 2018; Chua et al., 2018).
- Predicting the state **delta** rather than the absolute next state is the established formulation in that literature (Nagabandi et al., 2018).
- Frozen large pretrained encoders plus small trained heads transfer with little downstream data (Assran et al., 2023; Bardes et al., 2024).

**Decision rule:**

```
time  < ~48 h, single embodiment, ~1e5 transitions  -> CNN/MLP delta predictor
time  in days, generalization needed                -> frozen pretrained encoder (JEPA) + trained head
data  >= 1e7 transitions                            -> transformer becomes viable
```

---

## 3. Cloud Setup (Nebius)

### 3.1 Account and billing, exact sequence

| Step | Action | Note |
|---|---|---|
| 1 | Sign up at `console.nebius.com` | standard email login, not SSO |
| 2 | Record tenant ID and project ID | shown in console header |
| 3 | Billing > add billing details | card required even with a promo code; credits draw down first, card is not auto-charged while credits remain |
| 4 | Apply promo code under Billing > Payments | if the field is not visible, the sponsor booth can apply it directly to your account |
| 5 | Token Factory (`tokenfactory.nebius.com`) is a separate system | separate API key, format `v1.`; console IAM tokens return 403 there |

```bash
# Verify a Token Factory key:
curl -s https://api.tokenfactory.nebius.com/v1/models \
  -H "Authorization: Bearer ${NEBIUS_TOKEN_FACTORY_KEY}" | head -c 400
```

### 3.2 GPU selection

**MISTAKE (2.5 h lost): provisioned an H100 first. Isaac Sim cannot run on it.**

Isaac Sim's renderer requires GPUs with ray-tracing (RT) cores. Error text, verbatim:

```
[Error] [gpu.foundation.plugin] No device could be created.
- Your GPUs do not support RayTracing: DXR or Vulkan ray_tracing
```

| Task | Works | Fails |
|---|---|---|
| Isaac Sim / Isaac Lab | L40S, RTX 6000 Ada, RTX 4090 | H100, H200, A100 (no RT cores) |
| Pure PyTorch training | any CUDA GPU | none |

If L40S (Intel host) shows "low capacity available," the AMD-host L40S pool is separate inventory. Try it.

### 3.3 VM creation checklist

```
[ ] Platform: gpu-l40s, 1 GPU preset
[ ] Boot disk: 250 GB
[ ] Image: Ubuntu 24.04 for NVIDIA GPUs (CUDA preinstalled)
[ ] SSH public key pasted in the form   <- cannot be added after creation
[ ] Public IP assigned                  <- 10.x.x.x unreachable from laptop
[ ] Preemptible: yes (about half price)
```

**MISTAKE (1 h lost): created two VMs without SSH keys. No post-creation fix exists. Deleted and recreated both.**

```powershell
# Laptop, before VM creation:
ssh-keygen -t ed25519
type $env:USERPROFILE\.ssh\id_ed25519.pub    # paste entire line into VM form
```

```bash
# Username is your account name, not ubuntu or root:
ssh -o StrictHostKeyChecking=no youruser@YOUR_VM_IP
nvidia-smi   # always the first command: confirm the GPU you are paying for
```

### 3.4 Cost control

| Fact | Consequence |
|---|---|
| Billing is per second while the VM runs | an idle GPU costs the same as a busy one |
| Stopping the VM preserves the disk | installed packages and checkpoints survive |
| `sudo shutdown -h now` from inside the VM stops the instance | same effect as the console Stop button |

```bash
# idle_guard.sh  (cron: */5 * * * * /home/you/idle_guard.sh)
# Shuts the VM down after 30 min of GPU idleness.
UTIL=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
STAMP=/tmp/gpu_last_busy
[ "$UTIL" -gt 5 ] && date +%s > "$STAMP"
LAST=$(cat "$STAMP" 2>/dev/null || echo 0)
[ $(( $(date +%s) - LAST )) -gt 1800 ] && sudo shutdown -h now
```

### 3.5 Add an agent in the terminal first

**MISTAKE (~6 h lost, the largest single loss): we ran SSH sessions, one-at-a-time pip installs, and manual log tailing from PowerShell for half the event.**

```bash
curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash -
sudo apt-get install -y nodejs
sudo npm install -g @anthropic-ai/claude-code
claude --dangerously-skip-permissions    # hackathon-only: no per-command approval
```

Delegable to the agent, verified during our run:

- full environment install including the error-fix loop
- launching and monitoring tmux training sessions
- periodic log checks and relaunch on crash
- stopping the VM when idle (Section 3.4)

---

## 4. Environment Install: One Script

**MISTAKE (2 h lost): installed everything in a venv, switched to conda mid-event, lost every package. Environments do not share. Pick one manager, never switch.**

```bash
# ============ FULL SETUP: Isaac Lab + Unitree G1 on L40S ============
wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p $HOME/miniconda3
source ~/miniconda3/etc/profile.d/conda.sh
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
conda create -n env_isaaclab python=3.10 -y
conda activate env_isaaclab
pip install --upgrade pip setuptools wheel

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Base isaacsim package contains no simulator; extensions do.
pip install isaacsim isaacsim-app isaacsim-extscache-kit isaacsim-extscache-kit-sdk \
    isaacsim-extscache-physics isaacsim-rl isaacsim-replicator \
    --extra-index-url https://pypi.nvidia.com

pip install 'flatdict==3.4.0'
pip install isaaclab --extra-index-url https://pypi.nvidia.com
pip install gymnasium prettytable argcomplete h5py toml hydra-core einops \
    warp-lang trimesh transformers imageio moviepy
pip install git+https://github.com/leggedrobotics/rsl_rl.git

cd ~
git clone https://github.com/unitreerobotics/unitree_rl_lab.git
git clone https://huggingface.co/datasets/unitreerobotics/unitree_model

python - <<'PY'
import site, os
p = os.path.join(site.getsitepackages()[0], 'sitecustomize.py')
open(p,'w').write('import collections, collections.abc\n'
 'collections.MutableMapping = collections.abc.MutableMapping\n'
 'collections.MutableSet = collections.abc.MutableSet\n'
 'collections.MutableSequence = collections.abc.MutableSequence\n')
PY
echo "SETUP COMPLETE"
```

Dependency landmines the script already defuses:

| Error | Cause | Fix in script |
|---|---|---|
| `No module named 'isaacsim.simulation_app'` | base package is a shell | install all `isaacsim-*` extensions |
| `No matching distribution found for rsl-rl` | GitHub-only package | `pip install git+...rsl_rl.git` |
| `Failed to build 'flatdict'`, missing `pkg_resources` | broken 4.0.1 build backend | pin `flatdict==3.4.0` |
| `AttributeError: collections.MutableMapping` | Python 3.10 removed aliases | sitecustomize shim |

---

## 5. Stage 1: RL Locomotion Policy

Method: PPO (Schulman et al., 2017) via rsl-rl, the massively parallel legged-locomotion pipeline of Rudin et al. (2022), on Isaac Lab's `Unitree-G1-29dof-Velocity` task with terrain curriculum.

### 5.1 Launch inside tmux

**MISTAKE (1 h + one dead run): first run died at iteration 7 of 8000 on an SSH reset. A bare `python train.py` is a child process of the SSH session.**

```bash
tmux new-session -d -s g1train \
  "bash -lc 'source ~/miniconda3/etc/profile.d/conda.sh && conda activate env_isaaclab && \
   cd ~/unitree_rl_lab && \
   python scripts/rsl_rl/train.py --headless --task Unitree-G1-29dof-Velocity \
     --max_iterations 8000 2>&1 | tee ~/g1_8k_run.log'"

tail -n 30 ~/g1_8k_run.log     # check any time
tmux attach -t g1train          # watch live; Ctrl+B then D detaches
```

Facts about the run [measured by us]:

| Property | Value |
|---|---|
| Iteration time on heightfield terrain | ~3.0 s (about 2x flat ground) |
| 8000 iterations | ~7 h wall clock on one L40S |
| Checkpoints | auto-saved to `logs/rsl_rl/<task>/<run>/model_*.pt` |

### 5.2 Training trajectory [measured by us]

| Metric | iter ~23 | iter ~287 | end of run | Reading |
|---|---|---|---|---|
| Mean reward | -2.86 | -0.52 | -0.10 | forward progress replaces falling |
| Episode length (steps) | 18 to 33 | 42 | 128 | 600% duration increase |
| Falls per 50-iter window | 340 | falling | 100 | 70.59% reduction |
| Catastrophic base-height collapses | frequent | rare | 0 sustained from iter ~1.7k | no face-plants |
| terrain_levels | 0.046 | rising | rising | curriculum auto-hardens terrain |

Diagnostic habit: watch termination reasons (`bad_orientation`, `base_height`). They state how the robot fails, which states what the reward function is missing.

---

## 6. Stage 2: CNN World Model

### 6.1 Data collection

Transitions logged: `(state, action, next_state)` from rollouts of the trained policy carrying a payload on uneven terrain.

```python
# collect_transitions.py
import numpy as np, torch, os

SHARD = 10_000
out = os.path.expanduser("~/wm_data"); os.makedirs(out, exist_ok=True)
buf = {"state": [], "action": [], "next_state": []}; shard = 0

def flush():
    global shard
    np.savez_compressed(f"{out}/shard_{shard:04d}.npz",
        **{k: np.asarray(v, dtype=np.float32) for k, v in buf.items()})
    [v.clear() for v in buf.values()]; shard += 1

obs, _ = env.reset()
for step in range(200_000):
    with torch.no_grad():
        action = policy(obs)
    next_obs, reward, done, info = env.step(action)
    if not done.any():                      # see MISTAKE below
        buf["state"].append(obs.cpu().numpy())
        buf["action"].append(action.cpu().numpy())
        buf["next_state"].append(next_obs.cpu().numpy())
        if len(buf["state"]) >= SHARD: flush()
        obs = next_obs
    else:
        obs, _ = env.reset()
flush()
```

**MISTAKE: logging transitions across episode resets teaches the model that robots teleport. Filter at the `done` flag. We detected this only when open-loop rollouts (6.4) exploded at random horizons.**

Document the state layout the moment it is decided (`DATA_SCHEMA.md`):

```markdown
state (float32):
  [0:29]   joint positions (rad), 29-DOF G1
  [29:58]  joint / actuator velocities (rad/s)
  [58:61]  base linear velocity (m/s)
  [61:64]  base angular velocity (rad/s)
  [64:67]  projected gravity
  [67:70]  velocity command (vx, vy, yaw)
  [70:76]  load pose relative to torso (position + orientation)
action: [0:29] target joint-position offsets
window: K=4 stacked frames in, delta-state at t+1 out
```

### 6.2 Model design, with grounding

| Choice | Reason | Grounding |
|---|---|---|
| Predict delta, not absolute next state | deltas are small and near zero-mean; capacity is not spent re-encoding the present | standard in learned-dynamics MBRL (Nagabandi et al., 2018) |
| Stack K=4 frames | velocity and contact context visible to the model | common practice since frame stacking in Atari DQN; needed because a single proprioceptive frame under-determines dynamics |
| 1D convolutions over the time axis | locality across time and joints matches physical dynamics; small data suffices | small learned-dynamics networks are effective at this scale (Chua et al., 2018) |
| Normalize with train-set statistics, save them | serving must apply identical normalization | standard practice |

Reference implementation. Substitute your exact dimensions and configs from your repo before publishing:

```python
# world_model.py
import torch, torch.nn as nn

class CNNWorldModel(nn.Module):
    def __init__(self, state_dim=76, action_dim=29, K=4, hidden=256):
        super().__init__()
        in_ch = state_dim + action_dim
        self.encoder = nn.Sequential(
            nn.Conv1d(in_ch, hidden, 3, padding=1), nn.SiLU(),
            nn.Conv1d(hidden, hidden, 3, padding=1), nn.SiLU(),
            nn.Conv1d(hidden, hidden, K, padding=0), nn.SiLU(),
        )
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(),
                                  nn.Linear(hidden, state_dim))

    def forward(self, states, actions):            # (B,K,Ds), (B,K,Da)
        x = torch.cat([states, actions], -1).transpose(1, 2)
        return self.head(self.encoder(x).squeeze(-1))   # delta-state
```

### 6.3 Training loop

```python
# train_wm.py
import torch, numpy as np, glob, os
from torch.utils.data import Dataset, DataLoader

class Transitions(Dataset):
    def __init__(self, pattern, K=4):
        d = [np.load(f) for f in sorted(glob.glob(pattern))]
        self.s  = np.concatenate([x["state"] for x in d])
        self.a  = np.concatenate([x["action"] for x in d])
        self.ns = np.concatenate([x["next_state"] for x in d])
        self.K = K
        self.mu, self.sd = self.s.mean(0), self.s.std(0) + 1e-6
        np.savez("norm_stats.npz", mu=self.mu, sd=self.sd)
    def __len__(self):  return len(self.s) - self.K
    def __getitem__(self, i):
        sl = slice(i, i + self.K)
        x  = (self.s[sl] - self.mu) / self.sd
        y  = (self.ns[i+self.K-1] - self.s[i+self.K-1]) / self.sd
        return (torch.from_numpy(x).float(),
                torch.from_numpy(self.a[sl]).float(),
                torch.from_numpy(y).float())

ds = Transitions(os.path.expanduser("~/wm_data/shard_*.npz"))
n_val = len(ds)//10
tr, va = torch.utils.data.random_split(ds, [len(ds)-n_val, n_val])
tl = DataLoader(tr, 512, shuffle=True,  num_workers=4, pin_memory=True)
vl = DataLoader(va, 512, shuffle=False, num_workers=2)

m = CNNWorldModel().cuda()
opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
best = float("inf")
for ep in range(50):
    m.train()
    for s,a,y in tl:
        loss = torch.nn.functional.mse_loss(m(s.cuda(),a.cuda()), y.cuda())
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)  # RL data has outliers
        opt.step()
    sched.step()
    m.eval(); v = 0
    with torch.no_grad():
        for s,a,y in vl:
            v += torch.nn.functional.mse_loss(m(s.cuda(),a.cuda()), y.cuda()).item()*len(s)
    v /= len(va); print(f"epoch {ep:02d}  val {v:.5f}")
    if v < best: best = v; torch.save(m.state_dict(), "wm_best.pt")
```

### 6.4 Evaluation: open-loop rollouts, not one-step MSE

One-step error understates compounding drift; multi-step open-loop error is the standard honest metric for learned dynamics (Nagabandi et al., 2018; Chua et al., 2018). No off-the-shelf test existed for our setup; we wrote it:

```python
@torch.no_grad()
def open_loop_rollout(model, init_window, actions, horizon=50):
    """Feed the model its OWN predictions for `horizon` steps."""
    K = init_window.shape[1]
    win, preds = init_window.clone(), []
    for t in range(horizon):
        nxt = win[:, -1] + model(win, actions[:, t:t+K])
        preds.append(nxt)
        win = torch.cat([win[:, 1:], nxt.unsqueeze(1)], 1)
    return torch.stack(preds, 1)
```

Failure signatures:

| Symptom | Likely cause |
|---|---|
| error explodes by step ~3 | deltas not normalized, or normalization stats mismatch |
| explosion at random horizons | reset-crossing transitions in the training data (Section 6.1) |
| smooth drift after 20-50 steps | expected behavior at this model scale |

**Result [measured by us]: 7x improvement in median distance traversed under load, world-model-guided vs. standard policy.**

---

## 7. Serving: Backend, Viewer, Deploy

Loop: browser sliders (incline, payload, friction, slopes, speed) -> FastAPI on the VM -> rollout -> joint trajectories -> Three.js URDF viewer.

```python
# backend/app.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

class RolloutRequest(BaseModel):
    incline_deg: float = 15; payload_kg: float = 20
    friction: float = 0.6;   num_slopes: int = 3; speed_mps: float = 1.2

@app.get("/api/health")
def health(): return {"status": "ok"}

@app.post("/api/rollout")
def rollout(req: RolloutRequest):
    frames = run_rollout(req)   # inference.py: condition env on params, step N
    return {"fps": 30, "frames": frames}
```

```bash
# VM:
uvicorn app:app --host 0.0.0.0 --port 8000
# Laptop; tunnel avoids all firewall configuration:
ssh -L 8000:localhost:8000 youruser@YOUR_VM_IP
```

**MISTAKE: HTTPS frontend (Vercel) calling an HTTP backend (VM IP) is blocked by browsers as mixed content. Fix server-side; the rewrite proxies on Vercel infrastructure, outside the browser rule:**

```json
// vercel.json
{ "rewrites": [
  { "source": "/api/:path*", "destination": "http://YOUR_VM_IP:8000/api/:path*" }
] }
```

Ship a client-side fallback rollout so the demo survives a dead backend during judging.

**MISTAKE: URDF meshes (~50 MB STLs) were correctly gitignored, but the fetch step was missing from the README. Every fresh clone rendered an invisible robot.**

```bash
git clone --depth 1 https://github.com/unitreerobotics/unitree_rl_gym.git /tmp/u
cp -r /tmp/u/resources/robots/g1_description/meshes public/robot/meshes
```

---

## 8. The JEPA Rebuild (Post-Hackathon)

A teammate rebuilt the JEPA approach with adequate time. It outperforms the CNN. Specification of the build:

| Component | Value |
|---|---|
| Vision-language backbone | Qwen3-VL-2B-Instruct |
| Video encoder | `facebook/vjepa2-vitl-fpc64-256`, frozen (V-JEPA 2) |
| Action head | DiT-B, trained from random initialization |
| Total parameters | ~2.77B |
| Robot | LeRobot SO-101 arm, 6-DOF joint-space |
| Task | place a pink Lego brick into a transparent box |
| Reference | the VLA-JEPA paper and its released configs (Droid, LIBERO, RT-1, FR3) |

The compute was not the hard part. The released VLA-JEPA configs all assume 8-dimensional end-effector-pose action and state. SO-101 is 6-DOF joint-space, a different action representation the codebase did not support. Work required, built from scratch:

| Gap | Deliverable |
|---|---|
| Action-space mismatch (8-dim EEF pose vs. 6-DOF joint space) | new embodiment mapping |
| No SO-101 configuration | new data configuration |
| LeRobot data format differs from the paper's | dataset format conversions |
| Pipeline assumed EEF pose end-to-end | new training pipeline bridging the representations |

Why this wins with time: the frozen V-JEPA 2 encoder carries large-scale pretrained video representations (Bardes et al., 2024); only the action head trains, so downstream data requirements drop sharply (Assran et al., 2023). The cost is the integration table above, which is measured in days. That cost is fixed, which is why it is unpayable inside 24 hours and routine the week after.

Replication: project page `salty.tenacelabs.com`; code and weights on the author's GitHub and Hugging Face.

---

## 9. Mistake Ledger, Ranked by Hours Lost

| # | Mistake | Hours | Fix |
|---|---|---|---|
| 1 | No terminal agent; drove SSH and pip manually from PowerShell for half the event | ~6 | agent on the VM in minute one (3.5); delegate installs, tmux, monitoring, VM stop |
| 2 | Provisioned H100 before checking Isaac Sim needs RT cores | ~2.5 | compatibility table (3.2) |
| 3 | Switched venv to conda mid-event, lost all packages | ~2 | one manager, one script (Section 4) |
| 4 | Idea churn: ten concepts in two hours | ~2 | lock in 30 minutes; the idea mutates during the build regardless |
| 5 | JEPA attempted under a 24 h deadline | ~3 | integration-heavy architectures go outside the hackathon window (Sections 2, 8) |
| 6 | First training run without tmux, died at iteration 7 on SSH reset | ~1 | tmux launch pattern (5.1) |
| 7 | Billing UI archaeology for the promo code | ~1 | booth applies it in minutes (3.1) |
| 8 | VM left running during frontend work | credits | Stop VM; disk persists; idle_guard.sh (3.4) |
| 9 | Reset-crossing transitions in world-model data | debugging time | filter at `done` (6.1); caught by open-loop eval (6.4) |
| 10 | Sponsor hackathon docs read at hour 7, not hour 1 | ~2 | the vendor's `hackathon-*.md` files contained the exact shortcuts needed |

---

## 10. Results Summary

| Claim | Number | Provenance |
|---|---|---|
| Fall-rate reduction, uneven terrain | 70.59% | falls per 50-iter window, 340 to 100 [measured by us] |
| Transport duration until failure | +600% | mean episode length, 18 to 128 steps [measured by us] |
| Median distance traversed under load | 7x | world-model-guided vs. standard policy, open-loop eval [measured by us] |
| Catastrophic base-height collapses | 0 sustained | from iteration ~1.7k [measured by us] |
| Compute | 1x L40S; ~10 h RL + ~2 h WM | ~$30 of credit [measured by us] |

Reporting convention: number, before/after, provenance. No adjectives.

---

## 11. Repository Layout

```
terrain/
├── README.md            # quickstart + MESH FETCH STEP
├── DATA_SCHEMA.md       # every state-vector index documented
├── setup_vm.sh          # Section 4, verbatim
├── idle_guard.sh        # Section 3.4
├── scripts/
│   ├── collect_transitions.py
│   ├── train_wm.py
│   └── eval_rollout.py
├── models/world_model.py
├── backend/             # app.py, inference.py, requirements.txt
├── frontend/            # Vite + Three.js URDF viewer
├── results/             # curves, rollout GIFs, numbers table
└── vercel.json          # mixed-content rewrite
```

## 12. Extensions

| Direction | Mechanism | Grounding |
|---|---|---|
| Terrain-conditioned world model | append the 5 terrain parameters to the model input | conditional dynamics models are standard MBRL practice |
| Planning (MPC) | sample action sequences, roll out in the model, execute the best | Chua et al. (2018) |
| Latent recurrent world model | add a recurrent latent state | the Dreamer line (Hafner et al., 2023) |
| Merge tracks | frozen V-JEPA 2 representations + lightweight trained dynamics head on Stage-2 data | Sections 6 and 8 combined |
| Sim-to-real anomaly detection | run the world model beside the deployed robot; flag transitions diverging from prediction | model-error-as-novelty is established in MBRL |

---

## References

- Ha, D. and Schmidhuber, J. (2018). World Models. arXiv:1803.10122.
- Schulman, J. et al. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347.
- Rudin, N. et al. (2022). Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning. CoRL. arXiv:2109.11978.
- Nagabandi, A. et al. (2018). Neural Network Dynamics for Model-Based Deep Reinforcement Learning with Model-Free Fine-Tuning. ICRA. arXiv:1708.02596.
- Chua, K. et al. (2018). Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models (PETS). NeurIPS. arXiv:1805.12114.
- Assran, M. et al. (2023). Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture (I-JEPA). CVPR. arXiv:2301.08243.
- Bardes, A. et al. (2024). Revisiting Feature Prediction for Learning Visual Representations from Video (V-JEPA). arXiv:2404.08471.
- Hafner, D. et al. (2023). Mastering Diverse Domains through World Models (DreamerV3). arXiv:2301.04104.
- The VLA-JEPA paper referenced by the rebuild in Section 8 (see the project page for the exact citation).

---

*Terrain, UC Berkeley AI Hackathon 2026, Nebius Physical AI Track. All [measured by us] numbers come from our training logs and custom evaluations; everything else is cited or reproducible from the commands above.*
