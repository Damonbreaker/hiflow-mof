"""Joint (A, X) flow for post-assembly refinement (Ablation 34, CrystalFlow-style).

Variables per active atom i of one halo chunk:
    X_i  in R^3      Cartesian coordinates (halo atoms are fixed anchors)          -> E(3)-equivariant velocity v^X
    A_i  in R^{d_A}  continuous atom-type embedding  A = codebook[Z]                -> invariant velocity v^A

Linear (rectified-flow / CFM) interpolants, exactly as in CrystalFlow (Luo et al., 2025):
    A_t = (1-t) A_0 + t A_1,  v^A = A_1 - A_0        X_t = (1-t) X_0 + t X_1,  v^X = X_1 - X_0
Decoding at t = 1: nearest prototype (``argmin_k ||A - C_k||^2``) restricted to the site's allowed set; the same
distances give the logits ``-||A - C_k||^2 / tau`` of the auxiliary cross-entropy used in training.

``atom_type_mode``
  unconstrained   every active atom is mutable, allowed set = all elements (CrystalFlow DNG-style).
  valence_masked  backbone C/N/O/S/P/..., single-atom-bonded heteroatom H, and exotic metals are PINNED (v^A = 0 and
                  decoded type forced to the input type); only isovalent metals (M2 / M3 families) and terminal
                  -H/-F/-Cl/-Br on carbon may change, each restricted to its own family. N and valence are preserved.

Training pairs (the repo has no (PORMake, relaxed) ground truth, see audit_step1.py): the ARC structure is the
target (A_1 = codebook[Z_true], X_1 = ARC); the source is a *synthetic substitution + strain* of it:
  A_0 = codebook[Z_0] + sigma_A * eps, with Z_0 = Z_true except a fraction p_corrupt of mutable sites replaced by a random
        allowed element (chunks with prob p_clean_types receive no substitutions);
  X_0 = strained ARC coordinates (SHCF's make_x0) and, for a substituted terminal site, the substituent is moved along the
        parent bond to the bond length of the WRONG element (so C-Cl vs C-H geometry actually differs).
This teaches "which element belongs at this site given geometry + y*", i.e. a type *denoiser*; whether it can *improve*
a PORMake structure is exactly what the Step-3 go/no-go gates test.
"""
from __future__ import annotations

import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
A32 = HERE.parent / "ablation_32_seq_phys_chunk_cfm"
for _p in (A32, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from physics import bond_rep_losses, reference_graph, _cov  # noqa: E402
from seq_flow import FlowConfig, SeqPhysFlow, cfm_term  # noqa: E402

import elements as E  # noqa: E402
from joint_net import JointChunkFlowNet  # noqa: E402

MODES = ("unconstrained", "valence_masked", "fixed")


@dataclass
class JointConfig(FlowConfig):
    d_a: int = 16
    atom_type_mode: str = "valence_masked"
    sigma_a: float = 0.15  # std of the perturbation of the input type embedding (train and inference)
    p_corrupt: float = 0.30  # fraction of mutable sites that receive a wrong element in A_0
    p_clean_types: float = 0.20  # fraction of chunks without any substitution (identity must also be learnt)
    w_a: float = 1.0  # velocity MSE on v^A
    w_ce: float = 0.5  # nearest-prototype cross-entropy on the decoded A_hat
    tau: float = 0.5  # temperature of the prototype logits
    code_seed: int = 0


class JointFlow(SeqPhysFlow):
    def __init__(self, cfg: JointConfig | None = None):
        cfg = cfg or JointConfig()
        if cfg.atom_type_mode not in MODES:
            raise ValueError(f"atom_type_mode must be one of {MODES}")
        super().__init__(cfg)
        c = self.cfg
        self.net = JointChunkFlowNet(c.hidden, c.layers, c.time_dim, c.n_rbf, c.r_cut, c.cond, c.d_a)
        self.register_buffer("code", torch.from_numpy(E.build_codebook(c.d_a, c.code_seed)))  # (V, d_a)
        self.register_buffer("allowed_tab", torch.from_numpy(E.allowed_mask_table()))  # (N_CLS, V)
        self.register_buffer("mutable_cls", torch.tensor(E.MUTABLE_CLS, dtype=torch.long))

    # ---- masks ------------------------------------------------------------------------------------------
    def site_masks(self, z: torch.Tensor, act: torch.Tensor, cls: torch.Tensor):
        """-> (mut (B,N) bool, allowed (B,N,V) bool). Pinned atoms: not mutable, allowed = {their own Z}."""
        V = self.code.size(0)
        if self.cfg.atom_type_mode == "fixed":  # CrystalFlow CSP mode: A_0 == A_1, nothing is mutable
            return torch.zeros_like(act), torch.zeros(*z.shape, V, dtype=torch.bool, device=z.device)
        if self.cfg.atom_type_mode == "unconstrained":
            mut = act & (z > 0)
            allowed = torch.zeros(*z.shape, V, dtype=torch.bool, device=z.device)
            allowed[..., 1:] = True
        else:
            mut = act & torch.isin(cls, self.mutable_cls)
            allowed = self.allowed_tab[cls.clamp(0, E.N_CLS - 1)] & mut[..., None]
        return mut, allowed

    # ---- decoding ---------------------------------------------------------------------------------------
    def logits(self, a: torch.Tensor) -> torch.Tensor:
        """(B,N,V) = -||A - C_k||^2 / tau"""
        d2 = (a.unsqueeze(-2) - self.code.view(1, 1, *self.code.shape)).square().sum(-1)
        return -d2 / self.cfg.tau

    def decode(self, a: torch.Tensor, z_fallback: torch.Tensor, mut: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        lg = self.logits(a).masked_fill(~allowed, float("-inf"))
        z = lg.argmax(-1)
        return torch.where(mut, z, z_fallback)

    # ---- training ---------------------------------------------------------------------------------------
    def _corrupt(self, z1, mut, allowed, gen):
        c = self.cfg
        B, N = z1.shape
        V = self.code.size(0)
        clean = torch.rand(B, 1, device=z1.device, generator=gen) < c.p_clean_types
        pick = mut & (torch.rand(B, N, device=z1.device, generator=gen) < c.p_corrupt) & ~clean
        w = allowed.float()
        if c.atom_type_mode == "unconstrained":  # draw replacement elements from the batch's own element prior
            prior = torch.bincount(z1[mut], minlength=V).float() + 0.01
            w = w * prior.view(1, 1, V)
        w = w.scatter(-1, z1.unsqueeze(-1), 0.0)  # replacement must differ from the true element
        has = w.sum(-1) > 0
        pick = pick & has
        w = torch.where(has[..., None], w, torch.ones_like(w))
        zr = torch.multinomial(w.view(-1, V), 1, generator=gen).view(B, N)
        return torch.where(pick, zr, z1), pick

    def forward_loss(self, batch: dict[str, torch.Tensor], gen: torch.Generator | None = None) -> dict[str, torch.Tensor]:  # type: ignore[override]
        c = self.cfg
        z1, x1 = batch["z"], batch["x"]
        valid, is_halo, kind, y, cls = batch["valid"], batch["is_halo"], batch["kind"], batch["y"], batch["cls"]
        pvec, pz = batch["pvec"], batch["pz"]
        valid, is_halo, act = self._masks(valid, is_halo)
        B = x1.size(0)
        mut, allowed = self.site_masks(z1, act, cls)
        z0, corrupt = self._corrupt(z1, mut, allowed, gen)
        mf = mut[..., None].to(x1.dtype)

        code1 = self.code[z1]
        a1 = code1
        a0 = torch.where(mut[..., None], self.code[z0] + c.sigma_a * torch.randn(code1.shape, device=x1.device, generator=gen), code1)
        t = torch.rand(B, device=x1.device, generator=gen)
        tt = t[:, None, None]
        a_t = torch.where(mut[..., None], (1 - tt) * a0 + tt * a1, a1)

        # geometry of a wrong terminal substituent: same parent direction, bond length of the wrong element
        x1_src = x1
        term = corrupt & torch.isin(cls, torch.tensor([E.TERM_H, E.TERM_X], device=cls.device)) & (pvec.norm(dim=-1) > 1e-6)
        if bool(term.any()):
            r = _cov(z1)
            rp, r1, r0 = _cov(pz), r, _cov(z0)
            dlen = pvec.norm(dim=-1).clamp_min(1e-6)
            new_len = dlen * (rp + r0) / (rp + r1).clamp_min(1e-6)
            par = x1 + pvec
            u = -pvec / dlen[..., None]
            x1_src = torch.where(term[..., None], par + u * new_len[..., None], x1)
        x0 = self.make_x0(x1_src, act, gen)
        x_t = torch.where(act[..., None], (1 - tt) * x0 + tt * x1, x1)
        x_in = x_t
        if c.halo_noise > 0 and not c.no_halo:
            hn = torch.randn(x1.shape, device=x1.device, generator=gen) * c.halo_noise
            x_in = x_t + hn * (valid & is_halo)[..., None].to(x1.dtype)
        y_null = torch.rand(B, device=x1.device, generator=gen) < c.p_uncond
        v, va = self.net(a_t, x_in, is_halo, valid, kind, t, cls, mut, y, y_null)
        v_star = (x1 - x0) * act[..., None]
        va_star = (a1 - a0) * mf

        l_cfm = cfm_term(v, v_star, act, c.center_cfm)
        nm = mut.sum().clamp_min(1)
        l_a = ((va - va_star).square().sum(-1) * mut).sum() / nm
        a_hat = a_t + (1 - tt) * va
        lg = self.logits(a_hat).masked_fill(~allowed, -1e4)
        ce = nn.functional.cross_entropy(lg.view(-1, lg.size(-1)), z1.view(-1), reduction="none").view_as(z1)
        l_ce = (ce * mut).sum() / nm

        x_hat = x_t + (1 - tt) * v
        bond, nonbond, d_ref = reference_graph(x1, z1, valid, is_halo, c.bond_mult)
        l_bond, l_rep = bond_rep_losses(
            x_hat, bond, nonbond, d_ref, act.sum(1), c.rep_d0, t_weight=t**c.phys_t_power,
            z=z1, rep_heavy_only=c.rep_heavy_only, rep_d0_h=c.rep_d0_h,
        )
        loss = l_cfm + c.w_bond * l_bond + c.w_rep * l_rep + c.w_a * l_a + c.w_ce * l_ce
        with torch.no_grad():
            na = act.sum().clamp_min(1)
            pred = self.decode(a_hat, z1, mut, allowed)
            acc = ((pred == z1) & mut).sum() / nm
            id_acc = ((z0 == z1) & mut).sum() / nm  # accuracy of "keep the input type"
            nc = corrupt.sum().clamp_min(1)
            fix = ((pred == z1) & corrupt).sum() / nc
            rmsd1 = (((x_hat - x1).square().sum(-1) * act).sum() / na).sqrt()
        return {
            "loss": loss, "l_cfm": l_cfm.detach(), "l_bond": l_bond.detach(), "l_rep": l_rep.detach(),
            "l_a": l_a.detach(), "l_ce": l_ce.detach(), "type_acc": acc, "type_acc_identity_baseline": id_acc,
            "corrupt_restored": fix, "mut_frac": mut.sum() / act.sum().clamp_min(1), "rmsd_x1hat": rmsd1,
        }

    # ---- inference --------------------------------------------------------------------------------------
    def _vel(self, a, x, is_halo, valid, kind, t, cls, mut, y, cfg_scale: float):
        B = x.size(0)
        v, va = self.net(a, x, is_halo, valid, kind, t, cls, mut, y, None)
        if cfg_scale != 1.0 and self.cfg.cond:
            v0, va0 = self.net(a, x, is_halo, valid, kind, t, cls, mut, y, torch.ones(B, dtype=torch.bool, device=x.device))
            v, va = v0 + cfg_scale * (v - v0), va0 + cfg_scale * (va - va0)
        return v, va

    @torch.no_grad()
    def sample_joint(  # type: ignore[override]
        self,
        batch: dict[str, torch.Tensor],
        n_steps: int = 50,
        cfg_scale: float = 1.0,
        sigma_a: float | None = None,
        freeze_types: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Euler ODE from the PORMake state. Returns (x_out (B,N,3), z_out (B,N), diagnostics).

        ``freeze_types`` runs only the coordinate flow (== SHCF-style behaviour of this network, for ablation).
        """
        z0, x_in = batch["z"], batch["x"]
        valid, is_halo, kind, y, cls = batch["valid"], batch["is_halo"], batch["kind"], batch["y"], batch["cls"]
        valid, is_halo, act = self._masks(valid, is_halo)
        mut, allowed = self.site_masks(z0, act, cls)
        sa = self.cfg.sigma_a if sigma_a is None else float(sigma_a)
        code0 = self.code[z0]
        a = torch.where(mut[..., None], code0 + sa * torch.randn(code0.shape, device=x_in.device, generator=generator), code0)
        x = x_in.clone()
        B = x.size(0)
        n_steps = max(int(n_steps), 1)
        dt = 1.0 / n_steps
        mut_flow = mut & (not freeze_types)
        for s in range(n_steps):
            t0 = torch.full((B,), s * dt, device=x.device, dtype=x.dtype)
            v, va = self._vel(a, x, is_halo, valid, kind, t0, cls, mut_flow, y, cfg_scale)
            x = x + dt * v
            a = a + dt * va
        z_out = z0 if freeze_types else self.decode(a, z0, mut, allowed)
        x_out = torch.where(act[..., None], x, x_in)
        diag = {"mut": mut, "changed": (z_out != z0) & mut, "a_final": a}
        return x_out, z_out, diag

    # ---- io ---------------------------------------------------------------------------------------------
    def bundle(self) -> dict[str, Any]:
        return {"cfg": asdict(self.cfg), "state_dict": self.state_dict(), "joint": True}

    @classmethod
    def load_bundle(cls, path: str, map_location="cpu") -> "JointFlow":  # type: ignore[override]
        blob = torch.load(path, map_location=map_location, weights_only=False)
        known = {f.name for f in fields(JointConfig)}
        cfg = JointConfig(**{k: v for k, v in dict(blob.get("cfg") or {}).items() if k in known})
        m = cls(cfg)
        m.load_state_dict(blob["state_dict"])
        return m

    def warm_start_from_shcf(self, shcf_ckpt: str, map_location="cpu") -> dict:
        """Copy every shape-compatible tensor of a (read-only) SHCF checkpoint into this net (not the atom embedding)."""
        blob = torch.load(shcf_ckpt, map_location=map_location, weights_only=False)
        src = blob["state_dict"]
        dst = self.state_dict()
        loaded, skipped = [], []
        for k, v in src.items():
            if k in dst and dst[k].shape == v.shape:
                dst[k] = v
                loaded.append(k)
            else:
                skipped.append(k)
        self.load_state_dict(dst)
        return {"loaded": len(loaded), "skipped": skipped, "new_params": [k for k in dst if k not in src]}
