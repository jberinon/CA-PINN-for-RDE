"""
Physics-Informed Neural Network (PINN) + Variable Projection (VarPro)
calibration of the 2D Fisher-KPP equation 

    d_t u = D * Laplacian(u) + r * f(u),      (x, y) in [-L, L]^2, t in [0, T]

The network u_Theta(x, y, t) is trained to minimize

    L_E(Theta) = w_pde * L_PDE(Theta) + w_ic * L_IC(Theta) + w_bc * L_BC(Theta)
                 + w_data * L_data(Theta)

with an additional data-fidelity term

    L_data(Theta) = (1 / N_data) * sum_{l=1}^{N_data} |u_Theta(x_l,y_l,t_l) - u_exact(x_l,y_l,t_l)|^2

that penalizes the mismatch between the PINN approximation and N_data
observations of the exact/reference solution. This term is what actually
identifies (D, r) to their true physical values: without it, L_PDE + L_IC +
L_BC alone only enforce internal consistency of u_Theta with *some* pair
(D_hat, r_hat) profiled by VarPro, not with any particular ground truth.

where the PDE residual is

    R[u_Theta] = d_t u_Theta - D_hat * Laplacian(u_Theta) - r_hat * f(u_Theta)

Instead of treating D and r as free trainable scalars, VarPro is used: at every
training step the *linear* coefficients (D, r_1, ..., r_p) are "profiled out"
in closed form via ordinary least squares,

    theta_hat = (Phi^T Phi)^{-1} Phi^T z

with

    z_i      = d_t u_Theta(x_i, t_i)
    phi_1i   = Laplacian u_Theta(x_i, t_i)
    phi_ji   = f_{j-1}(u_Theta(x_i, t_i)),  j = 2, ..., p+1

Only the nonlinear network weights Theta are then updated by gradient descent
on L_E, using the current (closed-form) estimate theta_hat = (D_hat, r_hat)
plugged into the PDE residual. Because theta_hat is, by construction, a
stationary point of the (locally quadratic-in-theta) loss, the *envelope
theorem* guarantees that treating theta_hat as a constant when differentiating
L_E with respect to Theta gives the same gradient (to first order) as fully
differentiating through the least-squares solve. This is exactly the
classical Golub-Pereyra VarPro trick applied inside a PINN training loop
(sometimes called "VarPro-PINN" in the SciML literature, closely related to
PINN-SR / DeepMoD-style alternating/implicit sparse regression schemes).

Test 1: Varying numbers of collocation points: 500, 1000, 2000, 5000, 10000


Outputs
-------
* 2D_fisher_kpp_varpro_results_ncol_{n}.pdf   – diagnostic figure
* 2D_fisher_kpp_varpro_history_ncol_{n}.csv   – per-step loss / parameter history
* 2D_fisher_kpp_varpro_summary.csv            – one-row summary appended each run

Usage
-----
# Vary architecture and weights
python test1_varying_ncol.py --layers 6 --neurons 128 --n_col 5000 \
       --w_pde 1.0 --w_ic 20.0 --w_bc 20.0 --w_data 20.0
"""

import os
import math
import numpy as np
import torch
import torch.nn as nn
import csv
import datetime
import argparse
import time


import matplotlib
matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


# --------------------------------------------------------------------------
# 1. Network architecture
# --------------------------------------------------------------------------
class PINN(nn.Module):
    """
    Fully-connected tanh network  (x, y, t) -> u  (sigmoid output -> u in (0,1)).
    Trainable physics parameters D = exp(log_D) > 0  and  r = exp(log_r) > 0.
    """

    def __init__(self, n_layers: int, n_neurons: int,
                 D_init: float, r_init: float):
        super().__init__()
        # Input dim is now 3: (x, y, t)
        layers = [nn.Linear(3, n_neurons), nn.Tanh()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(n_neurons, n_neurons), nn.Tanh()]
        layers += [nn.Linear(n_neurons, 1), nn.Sigmoid()]
        self.net = nn.Sequential(*layers)

        self.log_D = nn.Parameter(torch.tensor(math.log(D_init)))
        self.log_r = nn.Parameter(torch.tensor(math.log(r_init)))

        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    @property
    def D(self): return torch.exp(self.log_D)

    @property
    def r(self): return torch.exp(self.log_r)

    def forward(self, x, y, t):
        return self.net(torch.cat([x, y, t], dim=1))


# --------------------------------------------------------------------------
# 2. Autograd helpers
# --------------------------------------------------------------------------
def grad(outputs, inputs):
    """d(outputs)/d(inputs), keeping the graph so higher order derivatives
    and backprop through the network parameters both work."""
    return torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
        retain_graph=True,
    )[0]


# --------------------------------------------------------------------------
# 3. Reaction-term library  f_1(u), ..., f_p(u)
#    (classical Fisher-KPP uses a single logistic term f(u) = u(1-u); the
#    list below can be extended to include e.g. u**2, u**3, 1-u, ... to let
#    VarPro perform sparse-regression-style model discovery.)
# --------------------------------------------------------------------------
REACTION_LIBRARY = [
    ("u*(1-u)", lambda u: u * (1.0 - u)),
]


def build_library(u):
    """Stacks [f_1(u), ..., f_p(u)] as columns -> tensor of shape (N, p)."""
    cols = [f(u) for _, f in REACTION_LIBRARY]
    return torch.cat(cols, dim=1)


# --------------------------------------------------------------------------
# 4. VarPro linear solve:  theta_hat = (Phi^T Phi)^{-1} Phi^T z
# --------------------------------------------------------------------------
'''
def varpro_solve(Phi, z, ridge=1e-8):
    """
    Ordinary least squares via the normal equations, exactly as specified:

        theta_hat = (Phi^T Phi)^{-1} Phi^T z

    A tiny ridge term is added to (Phi^T Phi) purely for numerical
    conditioning (collocation points can occasionally make Phi rank
    deficient early in training, e.g. Laplacian(u) approx 0 everywhere for
    an almost-flat network). Phi, z are detached constants: see module
    docstring for the envelope-theorem justification.
    """
    PtP = Phi.T @ Phi
    Ptz = Phi.T @ z
    p = PtP.shape[0]
    PtP = PtP + ridge * torch.eye(p, device=Phi.device, dtype=Phi.dtype)
    theta_hat = torch.linalg.solve(PtP, Ptz)
    return theta_hat  # shape (p, 1) -> [D, r_1, ..., r_{p-1}]
'''

# --------------------------------------------------------------------------
# 5. Problem setup: domain, initial condition, boundary sampling
# --------------------------------------------------------------------------
# spatial half-width: domain is [-L, L] x [-L, L]
# final time: domain is [0, T]

'''
def initial_condition(x, y, sigma=1.0, amplitude=0.9):
    """Smooth Gaussian bump initial condition u0(x, y)."""
    return amplitude * torch.exp(-(x**2 + y**2) / (2.0 * sigma**2))


def initial_condition_np(x, y, sigma=1.0, amplitude=0.9):
    """Numpy counterpart of initial_condition, used by the finite-difference
    reference solver below."""
    return amplitude * np.exp(-(x**2 + y**2) / (2.0 * sigma**2))
'''

def exact_travelling_wave(x, y, t, D, r):
    """Exact 2D planar travelling wave solution (uniform in y)."""
    amplitude = math.sqrt(r / (6.0 * D))
    speed = 5.0 * math.sqrt((r * D) / 6.0)
    z = amplitude * (x - speed * t)
    if isinstance(x, torch.Tensor):
        return 1.0 / (1.0 + torch.exp(z)) ** 2
    return 1.0 / (1.0 + np.exp(z)) ** 2


def initial_condition(x, y, D=1.0, r=1.0):
    """Travelling wave initial condition u0(x, y) at t = 0."""
    amplitude = math.sqrt(r / (6.0 * D))
    return 1.0 / (1.0 + torch.exp(amplitude * x)) ** 2


def initial_condition_np(x, y, D=1.0, r=1.0):
    """Numpy counterpart of initial_condition at t = 0."""
    amplitude = np.sqrt(r / (6.0 * D))
    return 1.0 / (1.0 + np.exp(amplitude * x)) ** 2


def sample_interior(n, args):
    x = (torch.rand(n, 1, device=device) * 2 - 1) * args.L
    y = (torch.rand(n, 1, device=device) * 2 - 1) * args.L 
    t = torch.rand(n, 1, device=device) * args.T
    x.requires_grad_(True)
    y.requires_grad_(True)
    t.requires_grad_(True)
    return x, y, t


def sample_ic(args):
    x = (torch.rand(args.n_ic, 1, device=device) * 2 - 1) * args.L
    y = (torch.rand(args.n_ic, 1, device=device) * 2 - 1) * args.L
    t = torch.zeros(args.n_ic, 1, device=device)
    return x, y, t


def sample_bc(args):
    """Sample points on the boundary of the square [-L,L]^2 at random times.
    Zero-Dirichlet boundary condition u = 0 is imposed on all four edges
    (this generalizes the 1D-style BC term u(-L,t), u(L,t) in the loss
    statement to the full 2D domain boundary)."""
    t = torch.rand(args.n_bc, 1, device=device) * args.T
    edge = torch.randint(0, 4, (args.n_bc,), device=device)
    s = (torch.rand(args.n_bc, 1, device=device) * 2 - 1) * args.L  # coordinate along the edge

    x = torch.empty(args.n_bc, 1, device=device)
    y = torch.empty(args.n_bc, 1, device=device)

    left = edge == 0
    right = edge == 1
    bottom = edge == 2
    top = edge == 3

    x[left, 0] = -args.L
    y[left, 0] = s[left, 0]

    x[right, 0] = args.L
    y[right, 0] = s[right, 0]

    x[bottom, 0] = s[bottom, 0]
    y[bottom, 0] = -args.L

    x[top, 0] = s[top, 0]
    y[top, 0] = args.L

    return x, y, t


# --------------------------------------------------------------------------
# 5b. Synthetic "exact" data: reference finite-difference solution
#     used to generate the N_data observations for the data term.
# --------------------------------------------------------------------------
def solve_fisher_kpp_fd(args, nx=101, ny=101, cfl=0.2, save_every=10):
    """Explicit (FTCS) finite-difference solver for
        u_t = D_true * Laplacian(u) + r_true * u * (1 - u)
    on [-L, L]^2 x [0, T] with the same Gaussian-bump IC and zero-Dirichlet
    BC used by the PINN. Returns saved snapshots + their (x, y, t) grids.
    """
    x_lin = np.linspace(-args.L, args.L, nx)
    y_lin = np.linspace(-args.L, args.L, ny)
    dx = x_lin[1] - x_lin[0]
    dy = y_lin[1] - y_lin[0]
    Xg, Yg = np.meshgrid(x_lin, y_lin)  # shape (ny, nx)

    # explicit-scheme stability limit for the diffusion term
    dt = cfl * min(dx, dy) ** 2 / max(args.D_true, 1e-8)
    nt = int(np.ceil(args.T / dt)) + 1
    dt = args.T / nt  # exact fit to [0, T]

    U = initial_condition_np(Xg, Yg).astype(np.float64)
    U[0, :] = U[-1, :] = U[:, 0] = U[:, -1] = 0.0  # enforce BC at t=0

    snapshots = [U.copy()]
    times = [0.0]

    for n in range(1, nt + 1):
        lap = np.zeros_like(U)
        lap[1:-1, 1:-1] = (
            (U[1:-1, 2:] - 2 * U[1:-1, 1:-1] + U[1:-1, :-2]) / dx**2
            + (U[2:, 1:-1] - 2 * U[1:-1, 1:-1] + U[:-2, 1:-1]) / dy**2
        )
        U = U + dt * (args.D_true * lap + args.r_true * U * (1.0 - U))
        U[0, :] = U[-1, :] = U[:, 0] = U[:, -1] = 0.0  # zero-Dirichlet BC

        if n % save_every == 0 or n == nt:
            snapshots.append(U.copy())
            times.append(n * dt)

    return {
        "x_lin": x_lin,
        "y_lin": y_lin,
        "t_grid": np.array(times),
        "U": np.stack(snapshots, axis=0),  # (n_saved, ny, nx)
    }


def _bilinear_interp(field, x_lin, y_lin, xq, yq):
    """Bilinear interpolation of a single 2D field (ny, nx) at query
    points xq, yq (1D numpy arrays)."""
    nx, ny = len(x_lin), len(y_lin)
    dx = x_lin[1] - x_lin[0]
    dy = y_lin[1] - y_lin[0]

    fx = np.clip((xq - x_lin[0]) / dx, 0, nx - 1 - 1e-9)
    fy = np.clip((yq - y_lin[0]) / dy, 0, ny - 1 - 1e-9)
    ix0 = np.floor(fx).astype(int)
    iy0 = np.floor(fy).astype(int)
    ix1, iy1 = ix0 + 1, iy0 + 1
    tx, ty = fx - ix0, fy - iy0

    f00 = field[iy0, ix0]
    f10 = field[iy0, ix1]
    f01 = field[iy1, ix0]
    f11 = field[iy1, ix1]

    return (
        f00 * (1 - tx) * (1 - ty)
        + f10 * tx * (1 - ty)
        + f01 * (1 - tx) * ty
        + f11 * tx * ty
    )

'''
def generate_synthetic_data(args, nx=101, ny=101):

    """Builds N_data noisy observations (x_l, y_l, t_l, u_l) of the exact
    reference solution (obtained via finite differences with known ground
    truth D_true, r_true) for use in the L_data loss term. Returns torch
    tensors ready to be passed into `compute_losses` / `train`.
    """
    rng = np.random.default_rng(args.seed)
    ref = solve_fisher_kpp_fd(args, nx=nx, ny=ny)


    x_obs = rng.uniform(-args.L, args.L, size=args.n_data)
    y_obs = rng.uniform(-args.L, args.L, size=args.n_data)
    t_obs = rng.uniform(0.0, args.T, size=args.n_data)

    # nearest saved time-snapshot for each observation time
    t_idx = np.searchsorted(ref["t_grid"], t_obs)
    t_idx = np.clip(t_idx, 0, len(ref["t_grid"]) - 1)

    u_obs = np.empty(args.n_data)
    for k in range(args.n_data):
        field = ref["U"][t_idx[k]]
        u_obs[k] = _bilinear_interp(
            field, ref["x_lin"], ref["y_lin"], x_obs[k : k + 1], y_obs[k : k + 1]
        )[0]

    if args.noise_std > 0:
        u_obs = u_obs + rng.normal(0.0, args.noise_std, size=args.n_data)

    to_t = lambda a: torch.tensor(a, dtype=torch.float32, device=device).reshape(-1, 1)
    return to_t(x_obs), to_t(y_obs), to_t(t_obs), to_t(u_obs)
'''

def generate_synthetic_data(args):
    rng = np.random.default_rng(args.seed)
    x_obs = rng.uniform(-args.L, args.L, size=args.n_data)
    y_obs = rng.uniform(-args.L, args.L, size=args.n_data)
    t_obs = rng.uniform(0.0, args.T, size=args.n_data)

    u_obs = exact_travelling_wave(x_obs, y_obs, t_obs, args.D_true, args.r_true)

    if args.noise_std > 0:
        u_obs = u_obs + rng.normal(0.0, args.noise_std, size=args.n_data)

    to_t = lambda a: torch.tensor(a, dtype=torch.float32, device=device).reshape(-1, 1)
    return to_t(x_obs), to_t(y_obs), to_t(t_obs), to_t(u_obs)


# --------------------------------------------------------------------------
# 6. Loss components
# --------------------------------------------------------------------------
def pde_residual(model, x, y, t):
    """Returns u_t, Laplacian(u), Phi (reaction library) at collocation pts."""
    u = model(x, y, t)
    u_t = grad(u, t)
    u_x = grad(u, x)
    u_y = grad(u, y)
    u_xx = grad(u_x, x)
    u_yy = grad(u_y, y)
    lap_u = u_xx + u_yy

    f_lib = build_library(u)                 # (N, p)
    Phi = torch.cat([lap_u, f_lib], dim=1)    # (N, 1+p): [Lap(u), f_1(u), ...]
    z = u_t
    #return u_t, lap_u, Phi, z
    return u, u_t, lap_u, Phi, z

def compute_losses(
    model, args,
    data=None,
    ridge=1e-8
):
    """`data`, if provided, is a tuple (x_data, y_data, t_data, u_data) of
    N_data observations of the exact/reference solution used to compute the
    L_data term."""

    '''
    # --- PDE + VarPro -----------------------------------------------------
    x_f, y_f, t_f = sample_interior(args.n_col, args)
    u_t, lap_u, Phi, z = pde_residual(model, x_f, y_f, t_f)

    # Profile out the linear coefficients theta = (D, r_1, ..., r_p) via OLS.
    # Detach: theta_hat is treated as constant w.r.t. Theta.
    theta_hat = varpro_solve(Phi.detach(), z.detach(), ridge=ridge)  # (1+p, 1)
    D_hat = theta_hat[0, 0]
    r_hat = theta_hat[1:, 0]  # (p,)
 
    f_lib = Phi[:, 1:]  # (N, p), still attached to the graph
    reaction = f_lib @ r_hat.unsqueeze(1)  # (N, 1)
    residual = u_t - D_hat * lap_u - reaction
    loss_pde = torch.mean(residual**2)
    '''

    x_f, y_f, t_f = sample_interior(args.n_col, args)
    u, u_t, lap_u, Phi, z = pde_residual(model, x_f, y_f, t_f)

    residual = u_t - model.D * lap_u - model.r * u * (1.0 - u)
    loss_pde = torch.mean(residual**2)

    # --- Initial condition -------------------------------------------------
    x_ic, y_ic, t_ic = sample_ic(args)
    u0_true = initial_condition(x_ic, y_ic, D=args.D_true, r=args.r_true)
    u0_pred = model(x_ic, y_ic, t_ic)
    loss_ic = torch.mean((u0_pred - u0_true) ** 2)

    '''
    # --- Boundary condition (zero-Dirichlet) --------------------------------
    x_bc, y_bc, t_bc = sample_bc(args)
    u_bc_pred = model(x_bc, y_bc, t_bc)
    loss_bc = torch.mean(u_bc_pred**2)
    '''

    # --- Boundary condition (Exact Dirichlet on [-L, L]^2) -----------------
    x_bc, y_bc, t_bc = sample_bc(args)
    u_bc_true = exact_travelling_wave(x_bc, y_bc, t_bc, D=args.D_true, r=args.r_true)
    u_bc_pred = model(x_bc, y_bc, t_bc)
    loss_bc = torch.mean((u_bc_pred - u_bc_true) ** 2)


    # --- Data difference : |u_Theta(x_l,y_l,t_l) - u_exact(x_l,y_l,t_l)|^2 ----
    if data is not None and args.w_data > 0:    #check this
        x_data, y_data, t_data, u_data = data
        u_data_pred = model(x_data, y_data, t_data)
        loss_data = torch.mean((u_data_pred - u_data) ** 2)
    else:
        loss_data = torch.zeros((), device=device)

    loss = args.w_pde * loss_pde + args.w_ic * loss_ic + args.w_bc * loss_bc + args.w_data * loss_data
    
    return (
        loss,
        loss_pde,
        loss_ic,
        loss_bc,
        loss_data,
        #D_hat.detach(),
        #r_hat.detach(),
        model.D, model.r
    )


# --------------------------------------------------------------------------
# 7. Training loop
# --------------------------------------------------------------------------
def train(
    args,
    device,
    data=None,
):
    """If `data` is None and w_data > 0, N_data synthetic observations are
    generated automatically from a finite-difference reference solution
    (see `generate_synthetic_data`) so the script runs standalone; pass your
    own `data=(x_data, y_data, t_data, u_data)` tuple to calibrate against
    real observations instead."""
    if data is None and args.w_data > 0:
        print(f"Generating {args.n_data} synthetic reference observations "
              f"(D_true={args.D_true}, r_true={args.r_true}) for the data term...")
        data = generate_synthetic_data(args)

    # -- Model -----------------------------------------------------------------
    
    model = PINN(args.layers, args.neurons, args.D_init, args.r_init).to(device)
    n_params = sum(p.numel() for p in model.parameters())  #check this
    print(f"Network:  {args.layers} hidden layers x {args.neurons} neurons  "
          f"({n_params:,} trainable params)")
    print(f"Init D={args.D_init:.4f}, r={args.r_init:.4f}  |  "
          f"n_col={args.n_col}, n_ic={args.n_ic}, n_bc={args.n_bc}, n_data={args.n_data}")
    print(f"Weights  w_pde={args.w_pde}, w_ic={args.w_ic}, w_bc={args.w_bc}, w_data={args.w_data}")
    

    history = {k: [] for k in ["epoch", "loss", "loss_pde", "loss_ic", "loss_bc", "loss_data", "D", "r"]}
    print_every = max(1, args.adam_epochs // 10)

    t0 = time.time()

    step_counter = 0

    # ---- Phase 1: Adam ------------------------------------------------
    optimizer = torch.optim.Adam(model.parameters(), lr=args.adam_lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.adam_epochs, eta_min=1e-5)


    for ep in range(1, args.adam_epochs + 1):  
        model.train()
        optimizer.zero_grad()
        loss, loss_pde, loss_ic, loss_bc, loss_data, D_hat, r_hat = compute_losses(model, args, data=data, ridge=1e-8)
        loss.backward()
        optimizer.step()
        scheduler.step()

        step_counter += 1 

        with torch.no_grad():
            history["epoch"].append(step_counter)
            history["loss"].append(loss.item())
            history["loss_pde"].append(loss_pde.item())
            history["loss_ic"].append(loss_ic.item())
            history["loss_bc"].append(loss_bc.item())
            history["loss_data"].append(loss_data.item())
            history["D"].append(D_hat.item())
            history["r"].append(r_hat.item())

        
        if ep % print_every == 0 or ep == 1:
            #r_str = ", ".join(f"{v:.4f}" for v in r_hat.tolist())
            print(
                f"[Adam {ep:5d}/{args.adam_epochs}] loss={loss.item():.3e} "
                f"(pde={loss_pde.item():.3e}, ic={loss_ic.item():.3e}, "
                f"bc={loss_bc.item():.3e}, data={loss_data.item():.3e}) | "
                #f"D_hat={D_hat.item():.4f} | r_hat={r_str} | "
                f"D_hat={D_hat.item():.4f} | r_hat={r_hat.item():.4f} | "
                f"({time.time()-t0:.1f}s)"
            )
        
    # ---- Phase 2: L-BFGS fine-tuning of the network weights -----------
    if args.lbfgs_epochs > 0:
        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=args.lbfgs_lr,
            max_iter=args.lbfgs_max_iter,
            history_size=args.lbfgs_history_size,
            line_search_fn="strong_wolfe",
        )

        _cache = {}

        def closure():
            lbfgs.zero_grad()
            loss, loss_pde, loss_ic, loss_bc, loss_data, D_hat, r_hat = compute_losses(
                model, args, data=data, ridge=1e-8)
            loss.backward()

            _cache.update(loss=loss, loss_pde=loss_pde, loss_ic=loss_ic, loss_bc=loss_bc, loss_data=loss_data, D_hat=D_hat, r_hat=r_hat)
            return loss


        for lbfgs_step in range(1, args.lbfgs_epochs + 1):     
            model.train()
            lbfgs.step(closure)

            with torch.no_grad():
                history["epoch"].append(step_counter + lbfgs_step)
                history["loss"].append(_cache["loss"].item())
                history["loss_pde"].append(_cache["loss_pde"].item())
                history["loss_ic"].append(_cache["loss_ic"].item())
                history["loss_bc"].append(_cache["loss_bc"].item()) 
                history["loss_data"].append(_cache["loss_data"].item())
                history["D"].append(_cache["D_hat"].item())
                history["r"].append(_cache["r_hat"].item())


            if lbfgs_step == 1 or lbfgs_step == args.lbfgs_epochs: 
                #r_str = ", ".join(f"{v:.4f}" for v in _cache["r_hat"].tolist())
                print(
                    f"[LBFGS {lbfgs_step:5d}/{args.lbfgs_epochs}] loss={_cache['loss'].item():.3e} "
                    f"(pde={_cache['loss_pde'].item():.3e}, ic={_cache['loss_ic'].item():.3e}, "
                    f"bc={_cache['loss_bc'].item():.3e}, data={_cache['loss_data'].item():.3e}) | "
                    #f"D_hat={_cache['D_hat'].item():.4f} | r_hat={r_str} | "
                    f"D_hat={D_hat.item():.4f} | r_hat={r_hat.item():.4f} | "
                    f"({time.time()-t0:.1f}s)"
                )

    '''
    # ---- Final high-precision estimate of (D, r) -----------------------
    # Evaluate VarPro on a large, fresh set of collocation points for a
    # low-variance final calibration estimate.
    with torch.no_grad():
        pass  # need grad for derivatives, so don't disable autograd here
    x_f, y_f, t_f = sample_interior(20000, args)      
    _, _, Phi, z = pde_residual(model, x_f, y_f, t_f)
    theta_final = varpro_solve(Phi.detach(), z.detach())
    D_final = theta_final[0, 0].item()
    r_final = theta_final[1:, 0].tolist()

    train_time = time.time() - t0
    '''

    D_final = model.D.item()
    r_final = model.r.item()
    train_time = time.time() - t0

    '''
    print("\n===== Final calibrated coefficients =====")
    print(f"D_hat = {D_final:.6f}")
    for (name, _), rv in zip(REACTION_LIBRARY, r_final): 
        print(f"r_hat [{name}] = {rv:.6f}")
    '''

    print("\n===== Final Identified Parameters =====")
    print(f"D_hat = {D_final:.6f}")
    print(f"r_hat = {r_final:.6f}")

    return model, D_final, r_final, history, train_time


# --------------------------------------------------------------------------
# 8. plot: 3 rows x 3 columns
#     row 1: exact solution | PINN solution | error, all at final time T
#     row 2: a selected 1D profile, exact vs. PINN (first 2 columns) | loss history
#     row 3: D convergence | r convergence | parameter relative errors
# --------------------------------------------------------------------------
@torch.no_grad()
def _eval_model_on_grid(model, x_lin, y_lin, t_value):
    """Evaluates the PINN on a regular (ny, nx) grid at a fixed time."""
    Xg, Yg = np.meshgrid(x_lin, y_lin)  # (ny, nx)
    x_flat = torch.tensor(Xg.ravel(), dtype=torch.float32, device=device).reshape(-1, 1)
    y_flat = torch.tensor(Yg.ravel(), dtype=torch.float32, device=device).reshape(-1, 1)
    t_flat = torch.full_like(x_flat, float(t_value))
    u_flat = model(x_flat, y_flat, t_flat).cpu().numpy().reshape(Xg.shape)
    return u_flat


def plot_results(
    model,
    history,
    args,
    profile="y0",   # "y0": horizontal slice through y=0 | "x0": vertical slice through x=0
    nx=101,
    ny=101,
    save_path="2D_fisher_kpp_varpro_results.pdf"
):
    """Builds and saves the 3x3  figure described above. Requires
    `D_true`, `r_true` to compute the finite-difference reference ("exact")
    solution shown in row 1/2; pass `D_true=None` to skip the exact/error
    panels (they will be left blank) if the ground truth is unknown."""
    
    D_final = history["D"][-1]
    r_final = history["r"][-1]
    r_final_val = r_final[0] if isinstance(r_final, (list, np.ndarray, torch.Tensor)) else r_final

    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(3, 3, figure=fig, height_ratios=[1.1, 1, 1], hspace=0.45, wspace=0.35, top=0.93, bottom=0.05)

    total_steps = len(history["loss"])

    have_exact = args.D_true is not None and args.r_true is not None

    '''
    if have_exact:
        ref = solve_fisher_kpp_fd(args, nx=nx, ny=ny)
        x_lin, y_lin = ref["x_lin"], ref["y_lin"]
        t_grid = ref["t_grid"]
        exact_all_t = ref["U"]  # Array of shape (Nt, ny, nx)
        exact_final = exact_all_t[-1]
        t_final = t_grid[-1]
    else:
        x_lin = np.linspace(-args.L, args.L, nx)
        y_lin = np.linspace(-args.L, args.L, ny)
        t_grid = np.linspace(0.0, args.T, 100)  # Always define t_grid here if exact solution is missing
        exact_all_t = None
        exact_final = np.full((ny, nx), np.nan)
        t_final = args.T
    '''

    x_lin = np.linspace(-args.L, args.L, nx)
    y_lin = np.linspace(-args.L, args.L, ny)
    t_grid = np.linspace(0.0, args.T, 100)
    t_final = t_grid[-1]

    if have_exact:
        Xg, Yg = np.meshgrid(x_lin, y_lin)
        exact_all_t = np.stack(
            [exact_travelling_wave(Xg, Yg, ti, args.D_true, args.r_true) for ti in t_grid],
            axis=0,
        )
        exact_final = exact_all_t[-1]
    else:
        exact_all_t = None
        exact_final = np.full((ny, nx), np.nan)

    pinn_final = _eval_model_on_grid(model, x_lin, y_lin, t_final)
    error_final = np.abs(exact_final - pinn_final)

    extent = [x_lin[0], x_lin[-1], y_lin[0], y_lin[-1]]

    # ---- Row 1: exact | pinn | error -----------------------------------
    ax0 = fig.add_subplot(gs[0, 0])
    im0 = ax0.imshow(exact_final, origin="lower", extent=extent, cmap="viridis")
    ax0.set_title(f"Exact  u(x,y,t_max)", fontsize=13)
    ax0.set_xlabel("x", fontsize=12); ax0.set_ylabel("y", fontsize=12)
    fig.colorbar(im0, ax=ax0)


    ax1 = fig.add_subplot(gs[0, 1])
    im1 = ax1.imshow(pinn_final, origin="lower", extent=extent, cmap="viridis",
                      vmin=np.nanmin(exact_final) if have_exact else None,
                      vmax=np.nanmax(exact_final) if have_exact else None)
    ax1.set_title(f"PINN  u(x,y,t_max)", fontsize=13)
    ax1.set_xlabel("x", fontsize=12); ax1.set_ylabel("y", fontsize=12)
    fig.colorbar(im1, ax=ax1)

    ax2 = fig.add_subplot(gs[0, 2])
    im2 = ax2.imshow(error_final, extent=extent, cmap="hot_r")
    ax2.set_title(f"|PINN - Exact|  (max={error_final.max():.2e})", fontsize=13)
    ax2.set_xlabel("x", fontsize=12); ax2.set_ylabel("y", fontsize=12)
    fig.colorbar(im2, ax=ax2)
    

    # ---- Row 2: selected profile, first 2 columns -------------------

    ax_profile = fig.add_subplot(gs[1, :2])
    time_indices = np.linspace(0, len(t_grid) - 1, 5, dtype=int)
    colors = plt.cm.plasma(np.linspace(0.1, 0.9, 5))

    if profile == "y0":
        idx_slice = int(np.argmin(np.abs(y_lin - 0.0)))
        coord = x_lin
        axis_label = "x  (at y = 0)"
    else:  # "x0"
        idx_slice = int(np.argmin(np.abs(x_lin - 0.0)))
        coord = y_lin
        axis_label = "y  (at x = 0)"

    for i, t_idx in enumerate(time_indices):
        ti = t_grid[t_idx]
        pinn_t = _eval_model_on_grid(model, x_lin, y_lin, ti)

        if profile == "y0":
            pinn_line = pinn_t[idx_slice, :]
            exact_line = exact_all_t[t_idx, idx_slice, :] if have_exact else None
        else:
            pinn_line = pinn_t[:, idx_slice] 
            exact_line = exact_all_t[t_idx, :, idx_slice] if have_exact else None

        if have_exact and exact_line is not None:
            ax_profile.plot(coord, exact_line, color=colors[i], lw=2, label=f"exact t={ti:.2f}")
        ax_profile.plot(coord, pinn_line, color=colors[i], lw=1.5, ls="--", label=f"PINN  t={ti:.2f}")

    ax_profile.set_xlabel(axis_label, fontsize=12)
    ax_profile.set_ylabel("u", fontsize=12)
    ax_profile.set_title(f"Profiles at selected times", fontsize=13)
    ax_profile.legend(fontsize=10, ncol=2)
   
    # Loss history
    epochs_hist = history.get("epoch", list(range(len(history["loss"]))))

    ax3 = fig.add_subplot(gs[1, 2])
    for key, label, ls in [("loss","Total","-"),("loss_pde","PDE","--"),("loss_ic","IC","--"),
                            ("loss_bc","BC","-."),("loss_data","Data",":")]:
        ax3.semilogy(epochs_hist, history[key], label=label, ls=ls)
    ax3.set_xlabel("Epoch", fontsize=12); ax3.set_ylabel("MSE loss", fontsize=12)
    ax3.set_title(f"Loss history [Adam + L-BFGS]", fontsize=13)
    ax3.legend(fontsize=10)
   
    # ---- Row 3:  D convergence | r convergence | relative errors ------------

    ax4 = fig.add_subplot(gs[2, 0])
    ax4.plot(epochs_hist, history["D"], lw=2, color="steelblue")
    if have_exact:
        ax4.axhline(args.D_true, color="red", ls="--", lw=1.5, label=f"True D={args.D_true}")
    ax4.set_xlabel("Epoch", fontsize=12); ax4.set_ylabel("D", fontsize=12)
    ax4.set_title(f"D convergence  (final={D_final:.5f})", fontsize=13)
    ax4.legend(fontsize=10)

    ax5 = fig.add_subplot(gs[2, 1])
    for j, (name, _) in enumerate(REACTION_LIBRARY):
        ax5.plot(epochs_hist, history["r"], lw=2, color="darkorange")
        if have_exact and j == 0:
            ax5.axhline(args.r_true, color="red", ls="--", lw=1.5, label=f"True r={args.r_true}")
    ax5.set_xlabel("Epoch", fontsize=12); ax5.set_ylabel("r", fontsize=12)
    ax5.set_title(f"r convergence. (final={r_final:.5f})", fontsize=13)
    ax5.legend(fontsize=10)

    ax6 = fig.add_subplot(gs[2, 2])
    rel_D = np.abs(np.array(history["D"]) - args.D_true) / args.D_true * 100
    rel_r = np.abs(np.array(history["r"]) - args.r_true) / args.r_true * 100
    ax6.semilogy(epochs_hist, rel_D, lw=2, color="steelblue",  label="D (%)")
    ax6.semilogy(epochs_hist, rel_r, lw=2, color="darkorange", label="r (%)")
    ax6.set_xlabel("Epoch", fontsize=12); ax6.set_ylabel("Relative error (%)", fontsize=12)
    ax6.set_title("Parameter relative error", fontsize=13)
    ax6.legend(fontsize=10)
    
    fig.suptitle(
        f"2D Fisher-KPP: PINN + VarPro [Adam + L-BFGS] | "
        f"D_true={args.D_true}, r_true={args.r_true} | "
        f"D_id={D_final:.4f}, r_id={r_final:.4f} | "
        f"{args.layers}L x {args.neurons}N | n_col={args.n_col} | "
        f"w=({args.w_pde},{args.w_ic},{args.w_bc},{args.w_data})",
        fontsize=14, y=1.01  
    )

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"\nSaved diagnostic plot to {save_path}")
    plt.close(fig)
    return fig

# --------------------------------------------------------------------------
def save_csv(args, history, train_time, D_final, r_final,
             summary_path="2D_fisher_kpp_summary.csv",
             history_path="2D_fisher_kpp_history.csv"):

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    D_true, r_true = args.D_true, args.r_true

    summary_fields = [
        "timestamp", 
        # domain
        "L", "T",
        # architecture
        "layers", "neurons", "n_trainable_params",
        # data
        "n_col", "n_ic", "n_bc", "n_data", "noise_std",
        # loss weights
        "w_pde", "w_ic", "w_bc", "w_data",
        # optimiser
        "adam_epochs", "adam_lr", 
        "lbfgs_epochs", "lbfgs_lr", "lbfgs_max_iter", "lbfgs_history_size", "seed",
        # physics
        "D_true", "r_true", "D_init", "r_init",
        # results
        "D_final", "r_final", "D_rel_err_pct", "r_rel_err_pct",
        "final_loss", "final_loss_pde", "final_loss_ic", "final_loss_bc", "final_loss_data",
        "train_time_s",
    ]

    
    n_params = sum(p.numel()
                   for p in PINN(args.layers, args.neurons,
                                 args.D_init, args.r_init).parameters())

    row = {
        "timestamp"         : timestamp,
        "L"                 : args.L,
        "T"                 : args.T,
        "layers"            : args.layers,
        "neurons"           : args.neurons,
        "n_trainable_params": n_params,
        "n_col"             : args.n_col,
        "n_ic"              : args.n_ic,
        "n_bc"              : args.n_bc,
        "n_data"            : args.n_data,
        "noise_std"         : args.noise_std,
        "w_pde"             : args.w_pde,
        "w_ic"              : args.w_ic,
        "w_bc"              : args.w_bc,
        "w_data"            : args.w_data,
        "adam_epochs"       : args.adam_epochs,
        "adam_lr"           : args.adam_lr,
        "lbfgs_epochs"      : args.lbfgs_epochs,
        "lbfgs_lr"          : args.lbfgs_lr,
        "lbfgs_max_iter"    : args.lbfgs_max_iter,
        "lbfgs_history_size": args.lbfgs_history_size,
        "seed"              : args.seed,
        "D_true"            : D_true,
        "r_true"            : r_true,
        "D_init"            : args.D_init,
        "r_init"            : args.r_init,
        "D_final"           : round(D_final, 8),
        #"r_final"           : round(r_final[0], 8),
        "r_final"           : round(r_final, 8),
        "D_rel_err_pct"     : round(abs(D_final - D_true) / D_true * 100, 4),
        "r_rel_err_pct"     : round(abs(r_final - r_true) / r_true * 100, 4),
        "final_loss"        : round(history["loss"][-1],      8),
        "final_loss_pde"    : round(history["loss_pde"][-1],  8),
        "final_loss_ic"     : round(history["loss_ic"][-1],   8),
        "final_loss_bc"     : round(history["loss_bc"][-1],   8),
        "final_loss_data"   : round(history["loss_data"][-1], 8),
        "train_time_s"      : round(train_time, 2),
    }

    write_header = not os.path.isfile(summary_path)
    with open(summary_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary_fields)
        if write_header:
            w.writeheader()
        w.writerow(row)
    print(f"Summary CSV  -> {summary_path}  (appended, {len(summary_fields)} columns)")

    history_fields = ["epoch", "loss", "loss_pde", "loss_ic", "loss_bc", "loss_data", "D", "r"]
    with open(history_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=history_fields)
        w.writeheader()
        for i in range(len(history["loss"])):
            w.writerow({
                "epoch"    : i + 1,
                "loss"     : round(history["loss"][i],      8),
                "loss_pde" : round(history["loss_pde"][i],  8),
                "loss_ic"  : round(history["loss_ic"][i],   8),
                "loss_bc"  : round(history["loss_bc"][i],   8),
                "loss_data": round(history["loss_data"][i], 8),
                "D"        : round(history["D"][i],         8),
                "r"        : round(history["r"][i],         8),
            })
    print(f"History CSV  -> {history_path}  ({len(history['loss'])} rows)")


# ------------------------------------------------------------------------------
# 9.  CLI
# ------------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="2D Fisher-KPP PINN parameter identification",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    g = p.add_argument_group("Domain")
    g.add_argument("--L", type=float, default=5.0,
               help="Spatial half-width: domain is [-L,L]^2")
    g.add_argument("--T", type=float, default=1.0,
               help="Final time: domain is [0,T]")

    g = p.add_argument_group("True physics parameters")
    g.add_argument("--D_true", type=float, default=1.0)
    g.add_argument("--r_true", type=float, default=1.0)

    g = p.add_argument_group("Initial guess")
    g.add_argument("--D_init", type=float, default=2.0) 
    g.add_argument("--r_init", type=float, default=2.0)

    g = p.add_argument_group("Network architecture")
    g.add_argument("--layers",  type=int, default=5,
                   help="Hidden layers (2-D needs slightly deeper net)")
    g.add_argument("--neurons", type=int, default=64)

    g = p.add_argument_group("Data")
    g.add_argument("--n_col",  type=int,   default=2000,
                   help="PDE collocation pts  (increase for 2-D coverage)")
    g.add_argument("--n_ic",   type=int,   default=500,
                   help="Initial condition pts")
    g.add_argument("--n_bc",   type=int,   default=500,
                   help="BC pts per boundary  (4 boundaries in 2-D)")
    g.add_argument("--n_data", type=int,   default=1000)
    g.add_argument("--noise_std",  type=float, default=0.0)
 
    g = p.add_argument_group("Loss weights")
    g.add_argument("--w_pde",  type=float, default=1)
    g.add_argument("--w_ic",   type=float, default=10)
    g.add_argument("--w_bc",   type=float, default=10)
    g.add_argument("--w_data", type=float, default=10)

    g = p.add_argument_group("Optimizer") 
    g.add_argument("--adam_epochs", type=int,   default=10000) 
    g.add_argument("--adam_lr",     type=float, default=1e-3) 
    g.add_argument("--lbfgs_epochs", type=int, default=200)  
    g.add_argument("--lbfgs_lr",    type=float, default=1.0)    
    g.add_argument("--lbfgs_max_iter",     type=int, default=20)
    g.add_argument("--lbfgs_history_size", type=int, default=50)

    g = p.add_argument_group("Misc")
    g.add_argument("--seed",        type=int, default=0)
    g.add_argument("--device",      type=str, default="cpu",
                   choices=["cpu", "cuda", "mps"])
    g.add_argument("--summary_csv", type=str, default="Without_VarPro/2D_fisher_kpp_novarpro_summary.csv")
    g.add_argument("--history_csv", type=str, default="Without_VarPro/2D_fisher_kpp_novarpro_history.csv")

    return p.parse_args()

 
# --------------------------------------------------------------------------
# 10. Entry point
# --------------------------------------------------------------------------

if __name__ == "__main__":
    args = parse_args()

    #n_col_values = [500, 1000, 2000, 5000, 10000]

    n_col_values = [2000] 
    
 
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU."); args.device = "cpu"
    if args.device == "mps" and not torch.backends.mps.is_available():
        print("MPS not available, falling back to CPU.");  args.device = "cpu"
    device = torch.device(args.device)
    print(f"Device: {device}")

    os.makedirs("Without_VarPro", exist_ok=True)

    for n in n_col_values:
        print(f"\n--- RUNNING EXPERIMENT: n_col = {n} ---")
        
        args.n_col = n
        
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

        model, D_final, r_final, history, train_time = train(args, device, data=None)

        os.makedirs("Without_VarPro", exist_ok=True)
        model_save_path = f"Without_VarPro/2D_fisher_kpp_novarpro_ncol_{n}.pt"
        torch.save(model.state_dict(), model_save_path)
        
        summary_path = args.summary_csv
        history_path = f"Without_VarPro/2D_fisher_kpp_novarpro_history_ncol_{n}.csv"

        save_csv(args, history, train_time, D_final, r_final,
                summary_path=summary_path,
                history_path=history_path)

        plot_filename = f"Without_VarPro/2D_fisher_kpp_novarpro_results_ncol_{n}.pdf"
        
        plot_results(model, history, args, profile="y0", nx=101, ny=101, save_path=plot_filename)

        print(f"\nAll experiments complete. Check {args.summary_csv} for your results!")


