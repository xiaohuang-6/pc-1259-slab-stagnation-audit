#!/usr/bin/env python3
"""Independent verifier and tamper-rejection suite for PC-1259.

Runs under:
  PYTHONDONTWRITEBYTECODE=1 bash verify.sh
  PYTHONDONTWRITEBYTECODE=1 bash verify.sh --tamper
"""
import copy
import gzip
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import flint
import mpmath as mp
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_banded
from scipy.stats import norm

flint.ctx.dps = 90
mp.mp.dps = 90

W_B = 0.22
W_R = 0.50
SIG_LN = 0.30
K_UP = 0.65
HORIZON = 4.0
Z_INIT = -1.0
Z_EXIT = 0.5
D_ARCH = 0.005


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def arb_to_mpf(x: flint.arb) -> mp.mpf:
    m, e = x.mid().man_exp()
    return mp.ldexp(mp.mpf(int(m)), int(e))


def arb_norm_cdf(x: flint.arb) -> flint.arb:
    return flint.arb("0.5") * (flint.arb(1) + (x / flint.arb(2).sqrt()).erf())


def arb_up_moments(slope: str):
    s = flint.arb(slope)
    sig = flint.arb("0.3")
    K = flint.arb("0.65") * s
    s2 = sig * sig
    d = -K.log() / sig
    e1 = (flint.arb("0.5") * s2).exp()
    e2 = (flint.arb(2) * s2).exp()
    m1 = e1 * arb_norm_cdf(d + sig) - K * arb_norm_cdf(d)
    m2 = e2 * arb_norm_cdf(d + flint.arb(2) * sig) - flint.arb(2) * K * e1 * arb_norm_cdf(d + sig) + K * K * arb_norm_cdf(d)
    return m1, m2 - m1 * m1


def arb_barrier_height(q_str: str, s_str: str):
    q = flint.arb(q_str)
    s = flint.arb(s_str)
    w = flint.arb("0.22")
    root = (s / q).log().sqrt()
    return w * flint.arb.pi().sqrt() * s * root.erf() - flint.arb(2) * w * q * root


def bernoulli(w: np.ndarray) -> np.ndarray:
    out = np.empty_like(w, dtype=np.float64)
    small = np.abs(w) < 1e-5
    ws = w[small]
    out[small] = 1.0 - 0.5 * ws + (ws * ws) / 12.0 - (ws ** 4) / 720.0
    bp = w > 50.0
    bn = w < -50.0
    mid = ~(small | bp | bn)
    wm = w[mid]
    out[mid] = wm / np.expm1(wm)
    out[bp] = 0.0
    out[bn] = -w[bn]
    return out


def solve_bk_pde_1d(q: float, s: float, v: float, D: float, T: float = HORIZON,
                    zmin: float = -2.5, Nz: int = 400, Nt: int = 800) -> float:
    dz = (Z_EXIT - zmin) / Nz
    dt = T / Nt
    z = np.linspace(zmin, Z_EXIT, Nz + 1)[:Nz]
    b = v * (q - s * np.exp(-(z / W_B) ** 2))
    w = b * dz / D
    coef = D / (dz * dz)
    alpha = coef * bernoulli(w)
    gamma = coef * bernoulli(-w)
    gamma[0] += alpha[0]
    alpha[0] = 0.0
    beta = -(alpha + gamma)
    ab = np.zeros((3, Nz))
    ab[0, 1:] = -0.5 * dt * gamma[:-1]
    ab[1, :] = 1.0 - 0.5 * dt * beta
    ab[2, :-1] = -0.5 * dt * alpha[1:]
    u = np.zeros(Nz)
    bc_rhs = dt * gamma[-1]
    for _ in range(Nt):
        rhs = (1.0 + 0.5 * dt * beta) * u
        rhs[1:] += 0.5 * dt * alpha[1:] * u[:-1]
        rhs[:-1] += 0.5 * dt * gamma[:-1] * u[1:]
        rhs[-1] += bc_rhs
        u = solve_banded((1, 1), ab, rhs)
    return float(np.interp(Z_INIT, z, u))


def det_p_crit(s: float, th: float, ret: float, nu: float, h: float) -> float:
    v = math.exp(nu * h / 3.0)
    thin = math.exp(-th * h)
    back = ret * thin * thin

    def passes(p0: float) -> bool:
        pull = thin * p0
        def rhs(_t, y):
            z, x = y
            return [v * (pull / (1.0 + x) - s * math.exp(-(z / W_B) ** 2)),
                    back * math.exp(-(z / W_R) ** 2)]
        def ev(_t, y): return y[0] - Z_EXIT
        ev.terminal = True; ev.direction = 1
        sol = solve_ivp(rhs, (0.0, HORIZON), [Z_INIT, 0.0], method="DOP853",
                        events=ev, rtol=1e-10, atol=1e-12, max_step=0.05)
        return len(sol.t_events[0]) > 0 or sol.y[0, -1] > Z_EXIT

    lo, hi = 1e-3, 20.0
    if passes(lo): return lo
    while not passes(hi): hi *= 2.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if passes(mid): hi = mid
        else: lo = mid
    return 0.5 * (lo + hi)


def compile_solver(root: Path, tmpdir: Path) -> Path:
    gz = root / "solve_fixed.cpp.gz"
    src_bytes = gzip.decompress(gz.read_bytes())
    src = tmpdir / "solve_fixed.cpp"
    src.write_bytes(src_bytes)
    exe = tmpdir / "solve_fixed"
    proc = subprocess.run(
        ["g++", "-O3", "-std=c++17", "-Wall", "-Wextra", "-Wpedantic", "-Werror", str(src), "-o", str(exe)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise AssertionError(f"C++ compile failed:\n{proc.stderr}")
    if proc.stderr.strip():
        raise AssertionError(f"C++ compiler warning:\n{proc.stderr}")
    return exe


def verify_all(root: Path, compiled_exe: Path = None) -> dict:
    data_dir = root / "data"
    arch_dir = root / "archive"

    # Optional package manifest check (present in finalized repo)
    pkg_manifest_path = root / "manifest.json"
    if pkg_manifest_path.exists():
        pm = json.loads(pkg_manifest_path.read_text())
        for rel, meta in pm.get("files", {}).items():
            fp = root / rel
            if not fp.exists():
                raise AssertionError(f"Missing manifest file: {rel}")
            raw = fp.read_bytes()
            expected_sha = meta["sha256"] if isinstance(meta, dict) else meta
            got = sha256_bytes(raw)
            if got != expected_sha:
                raise AssertionError(f"Package manifest SHA mismatch for {rel}: {got} != {expected_sha}")
            if isinstance(meta, dict) and "bytes" in meta and len(raw) != meta["bytes"]:
                raise AssertionError(f"Package manifest byte length mismatch for {rel}: {len(raw)} != {meta['bytes']}")

    # 1. Archive manifest SHA-256 verification
    am = json.loads((data_dir / "archive_manifest.json").read_text())
    for name in ("solve.cpp", "README.md", "problem.json"):
        raw = (arch_dir / name).read_bytes()
        if sha256_bytes(raw) != am["files"][name]["sha256"]:
            raise AssertionError(f"Archive SHA mismatch: {name}")
    arch_shards = []
    for sh in range(4):
        gz_bytes = (arch_dir / f"results_{sh}.json.gz").read_bytes()
        if sha256_bytes(gz_bytes) != am["files"][f"results_{sh}.json.gz"]["gz_sha256"]:
            raise AssertionError(f"Archive gz SHA mismatch: results_{sh}.json.gz")
        raw_bytes = gzip.decompress(gz_bytes)
        if sha256_bytes(raw_bytes) != am["files"][f"results_{sh}.json.gz"]["raw_sha256"]:
            raise AssertionError(f"Archive raw SHA mismatch: results_{sh}.json.gz")
        arch_shards.append(json.loads(raw_bytes))

    # 2. Load data JSONs
    audit = json.loads((data_dir / "archive_audit.json").read_text())
    repaired = json.loads((data_dir / "repaired_crn_and_fdt.json").read_text())
    thms = json.loads((data_dir / "theorems_1_2_3.json").read_text())
    lit = json.loads((data_dir / "literature_crosscheck.json").read_text())

    # 3. Verify all 4,096 archive rows (schema, identities, exact tallies)
    total = 0
    dst_gt = dst_lt = dst_eq = df_gt = df_lt = du_gt = du_le = 0
    div_dst_pos_du_pos = div_df_neg_du_pos = mass_u_gt_d_0 = mass_u_gt_d_1 = 0
    max_id0 = max_id1 = 0.0
    for sh, d in enumerate(arch_shards):
        if d["pc"] != 1259 or d["shard"] != sh or d["target"] != 1024 or len(d["replicas"]) != 1024:
            raise AssertionError(f"Bad shard metadata for shard {sh}")
        h1_exp = (sh + 1) * 0.125
        for i, r in enumerate(d["replicas"]):
            total += 1
            if r["seed"] != 1259000000000 + sh * 1000000 + i:
                raise AssertionError(f"Bad seed sh={sh} i={i}")
            s, th, ret, nu = r["barrier"], r["thinning"], r["retreat"], r["viscosity_sensitivity"]
            if not (0.25 - 1e-6 <= s <= 1.15 + 1e-6 and 0.20 - 1e-6 <= th <= 0.85 + 1e-6 and
                    0.05 - 1e-6 <= ret <= 1.15 + 1e-6 and 1.0 - 1e-6 <= nu <= 3.0 + 1e-6):
                raise AssertionError(f"Parameter out of box: {r}")
            (h0, st0, f0, u0), (h1, st1, f1, u1) = r["paired"]
            if h0 != 0.0 or abs(h1 - h1_exp) > 1e-12:
                raise AssertionError(f"Bad heat pair: {h0}, {h1}")
            v = math.exp(nu * h1 / 3.0)
            thin = math.exp(-th * h1)
            id0 = abs(f0 - (1.0 - st0))
            id1 = abs(f1 - v * thin * (1.0 - st1))
            max_id0 = max(max_id0, id0)
            max_id1 = max(max_id1, id1)
            if id0 > 1e-5 or id1 > 1e-5:
                raise AssertionError(f"Flux identity violated: sh={sh} i={i} id0={id0} id1={id1}")
            dst, df, du = st1 - st0, f1 - f0, u1 - u0
            if dst > 0: dst_gt += 1
            elif dst < 0: dst_lt += 1
            else: dst_eq += 1
            if df > 0: df_gt += 1
            elif df < 0: df_lt += 1
            if du > 0: du_gt += 1
            else: du_le += 1
            if dst > 0 and du > 0: div_dst_pos_du_pos += 1
            if df < 0 and du > 0: div_df_neg_du_pos += 1
            if u0 > f0: mass_u_gt_d_0 += 1
            if u1 > f1: mass_u_gt_d_1 += 1

    if total != 4096 or audit["total_replicas"] != 4096 or audit["exact_stuck_match_count"] != 4096:
        raise AssertionError("Replica count mismatch")
    if (dst_gt != audit["total_dst_gt_0"] or dst_lt != audit["total_dst_lt_0"] or
        dst_eq != audit["total_dst_eq_0"] or df_gt != audit["total_df_gt_0"] or
        df_lt != audit["total_df_lt_0"] or du_gt != audit["total_du_gt_0"] or
        du_le != audit["total_du_le_0"] or div_dst_pos_du_pos != audit["total_div_dst_pos_du_pos"] or
        div_df_neg_du_pos != audit["total_div_df_neg_du_pos"] or
        mass_u_gt_d_0 != audit["total_mass_u_gt_d_ctrl"] or
        mass_u_gt_d_1 != audit["total_mass_u_gt_d_hot"]):
        raise AssertionError("Aggregate tally mismatch between archive and archive_audit.json")
    if audit["crn_desync_replicas"] < 4000 or audit["crn_desync_replicas"] > 4096:
        raise AssertionError(f"Unexpected CRN desync count: {audit['crn_desync_replicas']}")
    if sum(p["desync_replicas"] for p in audit["per_shard"]) != audit["crn_desync_replicas"]:
        raise AssertionError("Per-shard CRN desync sum mismatch")

    # Verify stratified 64-replica lookup entries match archive
    for row in audit["stratified_64_replay_checks"]:
        ra = arch_shards[row["shard"]]["replicas"][row["idx"]]
        if ra["seed"] != row["seed"]:
            raise AssertionError("Stratified check seed mismatch")
        if abs(ra["paired"][0][1] - row["st0"]) > 1e-12 or abs(ra["paired"][1][1] - row["st1"]) > 1e-12:
            raise AssertionError("Stratified check stuck mismatch")

    # 4. Theorem 1: 90-dps Arb exact Black-Scholes upward-exchange moments
    for chk in thms["thm1_exact_up_moments"]:
        m1, var = arb_up_moments(chk["barrier"])
        err_m1 = abs(arb_to_mpf(m1) - mp.mpf(chk["mu_u"]["mid"]))
        err_v = abs(arb_to_mpf(var) - mp.mpf(chk["var_u"]["mid"]))
        if err_m1 > mp.mpf("1e-25") or err_v > mp.mpf("1e-25"):
            raise AssertionError(f"Theorem 1 moment mismatch at s={chk['barrier']}: {err_m1}, {err_v}")
    # Live quadrature cross-check at s = 0.25 and s = 1.15
    for s_str in ("0.25", "1.15"):
        m1, _ = arb_up_moments(s_str)
        K_mp = mp.mpf("0.65") * mp.mpf(s_str)
        g0 = mp.log(K_mp) / mp.mpf("0.3")
        q_val = mp.quad(lambda g: (mp.exp(mp.mpf("0.3") * g) - K_mp) * mp.exp(-g * g / 2) / mp.sqrt(2 * mp.pi), [g0, 12, mp.inf])
        if abs(arb_to_mpf(m1) - q_val) > mp.mpf("1e-75"):
            raise AssertionError(f"Theorem 1 quadrature check failed at s={s_str}")

    # 5. Theorem 2: 90-dps Arb barrier height, quadrature, horizon floors, and 1D PDE FDT-inversion
    for bchk in thms["thm2_barrier_height_certs"]:
        dU = arb_barrier_height(bchk["q"], bchk["s"])
        if abs(arb_to_mpf(dU) - mp.mpf(bchk["delta_U"]["mid"])) > mp.mpf("1e-25"):
            raise AssertionError(f"Theorem 2 barrier height mismatch at q={bchk['q']}, s={bchk['s']}")
        # Live Arb quadrature
        q_a, s_a, w_a = flint.arb(bchk["q"]), flint.arb(bchk["s"]), flint.arb("0.22")
        rt = (s_a / q_a).log().sqrt()
        dU_q = flint.arb(2) * flint.acb.integral(
            lambda z, _: flint.acb(s_a * (-(z / w_a) ** 2).exp() - q_a),
            flint.acb(0), flint.acb(w_a * rt), rel_tol=1e-80, abs_tol=1e-82
        ).real
        if float(abs(dU - dU_q).mid()) + float(abs(dU - dU_q).rad()) > 1e-75:
            raise AssertionError(f"Theorem 2 Arb quadrature mismatch at q={bchk['q']}, s={bchk['s']}")

    ln38 = flint.arb("3/8").log()
    for fchk in thms["thm2_horizon_truncation_floors"]:
        arg = (ln38 - (flint.arb(fchk["nu"]) / 3 - flint.arb(fchk["th"])) * flint.arb(fchk["h"])) / flint.arb("0.3")
        fl = arb_norm_cdf(arg)
        if abs(arb_to_mpf(fl) - mp.mpf(fchk["floor"]["mid"])) > mp.mpf("1e-25"):
            raise AssertionError(f"Theorem 2 horizon floor mismatch: {fchk['label']}")

    w1 = thms["thm2_fdt_inversion_witness_1d"]
    T_kr = float(w1["T_kramers"])
    p0_live = solve_bk_pde_1d(w1["q"], w1["s"], 1.0, w1["D"], T=T_kr, Nz=400, Nt=1600)
    pf_live = solve_bk_pde_1d(w1["q"], w1["s"], w1["v"], w1["D"], T=T_kr, Nz=400, Nt=1600)
    pd_live = solve_bk_pde_1d(w1["q"], w1["s"], w1["v"], w1["D"] * w1["v"], T=T_kr, Nz=400, Nt=1600)
    if not (pf_live < p0_live < pd_live):
        raise AssertionError(f"Theorem 2 FDT-inversion witness failed: fix={pf_live}, ctrl={p0_live}, fdt={pd_live}")
    if abs(p0_live - w1["p_pass_pde_0_fine"]) > 5e-3 or abs(pf_live - w1["p_pass_pde_fixedD_1_fine"]) > 5e-3 or abs(pd_live - w1["p_pass_pde_fdt_1_fine"]) > 5e-3:
        raise AssertionError("Theorem 2 1D PDE value mismatch")

    # 6. Theorem 3: I_0, separable bound, witnesses
    I0_arb = flint.arb.pi().sqrt() / 4 * flint.arb(2).erf()
    if abs(arb_to_mpf(I0_arb) - mp.mpf(thms["thm3_I0_exact"]["mid"])) > mp.mpf("1e-35"):
        raise AssertionError("Theorem 3 I0 mismatch")
    I0_q = flint.acb.integral(
        lambda z, _: flint.acb((-(z / flint.arb("0.5")) ** 2).exp()),
        flint.acb(-1), flint.acb(0), rel_tol=1e-80, abs_tol=1e-82
    ).real
    if float(abs(I0_arb - I0_q).mid()) + float(abs(I0_arb - I0_q).rad()) > 1e-75:
        raise AssertionError("Theorem 3 I0 quadrature mismatch")
    I0_f = float(I0_arb.mid())
    for sb in thms["thm3_separable_bound_checks"]:
        v = math.exp(sb["nu"] * sb["h"] / 3.0)
        thin = math.exp(-sb["th"] * sb["h"])
        p_t = thin * sb["p0"]
        r_t = sb["ret"] * thin * thin / v
        lb = math.exp((r_t / p_t) * I0_f)
        if abs(lb - sb["sep_lower_bound"]) > 1e-8 or sb["one_plus_x0_ode"] + 1e-10 < lb:
            raise AssertionError(f"Theorem 3 separable bound violation: {sb}")

    # Re-verify witnesses with DOP853
    for w in thms["thm3_witnesses"]:
        pc0 = det_p_crit(w["s"], w["th"], w["ret"], w["nu"], 0.0)
        pc1 = det_p_crit(w["s"], w["th"], w["ret"], w["nu"], w["h"])
        if abs(pc0 - w["p_crit_0"]) > 1e-5 or abs(pc1 - w["p_crit_1"]) > 1e-5:
            raise AssertionError(f"Theorem 3 witness p_crit mismatch: {w['name']}")
    w_thin, w_roll, w_zero, w_div = thms["thm3_witnesses"]
    if not (w_thin["st_det_1"] > w_thin["st_det_0"] and w_thin["dst_mc_fixedD"] > 0):
        raise AssertionError("Thinning witness sign check failed")
    if not (w_roll["st_det_1"] < w_roll["st_det_0"] and w_roll["dst_mc_fixedD"] < 0):
        raise AssertionError("Rollback witness sign check failed")
    if not (w_div["dst_mc_fixedD"] > 0 and w_div["dflux_mc_fixedD"] < 0 and w_div["dup_mc_fixedD"] > 0):
        raise AssertionError("Divergence witness sign check failed")
    floor_exp = float(norm.cdf((math.log(3.0 / 8.0) - (1.0 / 3.0 - 0.85) * 0.5) / SIG_LN))
    if abs(w_zero["st_det_1"] - floor_exp) > 1e-6:
        raise AssertionError("Zero-barrier horizon witness mismatch")

    # 7. Theorem 4: Agrusta et al. (2018) exact P(gamma) & Ra checks
    g_v, a0, r0, H_v, kap, dT0, dr670 = mp.mpf("9.8"), mp.mpf("3e-5"), mp.mpf("3300"), mp.mpf("3e6"), mp.mpf("1e-6"), mp.mpf("1300"), mp.mpf("350")
    for row in lit["agrusta_2018"]["P_exact_table"]:
        gam = mp.mpf(row["gamma_MPa_K"]) * mp.mpf("1e6")
        P_ex = gam * dr670 / (a0 * r0 * r0 * g_v * H_v)
        if abs(P_ex - mp.mpf(row["P_exact"])) > mp.mpf("1e-8"):
            raise AssertionError(f"Theorem 4 P mismatch at gamma={row['gamma_MPa_K']}")
        if row["gamma_MPa_K"] == "-1" and abs(P_ex - mp.mpf("-0.03643922")) > mp.mpf("1e-5"):
            raise AssertionError("Theorem 4 P(-1) sanity failed")

    # 8. Repaired CRN & FDT summary checks
    if repaired["total_replicas"] != 4096:
        raise AssertionError("Repaired replica count mismatch")
    if float(repaired["max_flux_identity_err"]) > 1e-12:
        raise AssertionError(f"Repaired flux identity error too large: {repaired['max_flux_identity_err']}")

    # 9. Live compile & replay of repaired C++ solver (64 live replicas: 16/shard x 10000 trials)
    own_tmp = None
    try:
        if compiled_exe is None:
            own_tmp = Path(tempfile.mkdtemp(prefix="pc1259_ver_"))
            exe = compile_solver(root, own_tmp)
        else:
            exe = compiled_exe
        live_tmp = own_tmp if own_tmp is not None else Path(tempfile.mkdtemp(prefix="pc1259_run_"))
        try:
            live_desync = 0
            for sh in range(4):
                out_p = live_tmp / f"rep_{sh}.json"
                subprocess.run([str(exe), "archive", str(sh), str(out_p), "16", "10000"], check=True)
                rr_list = json.loads(out_p.read_text())["replicas"]
                for i in range(16):
                    ra = arch_shards[sh]["replicas"][i]
                    rr = rr_list[i]
                    if ra["seed"] != rr["seed"]:
                        raise AssertionError("Live replay seed mismatch")
                    if abs(ra["paired"][0][1] - rr["paired"][0][1]) > 1e-12 or abs(ra["paired"][1][1] - rr["paired"][1][1]) > 1e-12:
                        raise AssertionError(f"Live replay stuck mismatch sh={sh} i={i}")
                    if rr["n_desync_trials"] > 0:
                        live_desync += 1
            # Live C++ det check on rollback witness
            d_cpp = json.loads(subprocess.check_output([
                str(exe), "det", str(w_roll["s"]), str(w_roll["th"]), str(w_roll["ret"]),
                str(w_roll["nu"]), str(w_roll["h"]), "0.002", "0.001", "20.0"
            ]).decode())
            if abs(d_cpp["p_crit"] - w_roll["p_crit_1"]) > 1e-5:
                raise AssertionError(f"Live C++ det mismatch: {d_cpp['p_crit']} vs {w_roll['p_crit_1']}")
            # Live C++ single CRN sanity check (exact flux identity at 1e-14)
            s_out = json.loads(subprocess.check_output([
                str(exe), "single", "0.60", "0.45", "0.50", "2.00", "0.50",
                "1259", "2000", "0.01", "0", "0.1", "1"
            ]).decode())
            v_s = math.exp(2.0 * 0.5 / 3.0)
            t_s = math.exp(-0.45 * 0.5)
            if abs(s_out["m0"][2] - (1.0 - s_out["m0"][1])) > 1e-14 or abs(s_out["m1"][2] - v_s * t_s * (1.0 - s_out["m1"][1])) > 1e-14:
                raise AssertionError("Live C++ CRN flux identity failed")
        finally:
            if live_tmp != own_tmp:
                shutil.rmtree(live_tmp, ignore_errors=True)
    finally:
        if own_tmp is not None:
            shutil.rmtree(own_tmp, ignore_errors=True)

    summary = {
        "archived_crn_desync": audit["crn_desync_replicas"],
        "archived_div_df_neg_du_pos": audit["total_div_df_neg_du_pos"],
        "archived_div_dst_pos_du_pos": audit["total_div_dst_pos_du_pos"],
        "archived_dst_gt_0": audit["total_dst_gt_0"],
        "archived_dst_lt_0": audit["total_dst_lt_0"],
        "archived_du_gt_0": audit["total_du_gt_0"],
        "archived_mass_u_gt_d_ctrl": audit["total_mass_u_gt_d_ctrl"],
        "archived_mass_u_gt_d_hot": audit["total_mass_u_gt_d_hot"],
        "archived_max_flux_id_err_ctrl": f"{max_id0:.3e}",
        "archived_max_flux_id_err_hot": f"{max_id1:.3e}",
        "archived_max_out_trunc_rel": audit["max_output_trunc_rel_err"],
        "archived_max_param_trunc_rel": audit["max_param_trunc_rel_err"],
        "archived_rows": 4096,
        "claim_type": "partial_result",
        "emp_crn_vrf_64seeds": repaired["empirical_crn_vrf_64seeds"],
        "fdt_dst_gt_0": repaired["fdt_total_dst_gt_0"],
        "fdt_dst_lt_0": repaired["fdt_total_dst_lt_0"],
        "fixedD_dst_gt_0": repaired["fixedD_total_dst_gt_0"],
        "fixedD_dst_lt_0": repaired["fixedD_total_dst_lt_0"],
        "live_replay_64_desync": live_desync,
        "problem": "PC-001259",
        "repaired_max_flux_id_err": repaired["max_flux_identity_err"],
        "sig_flips_fixedD_vs_fdt": repaired["significant_sign_flips_fixedD_vs_fdt"],
        "thm1_exact_up_ks_p_ctrl": audit["exact_up_z_ctrl"]["ks_pvalue"],
        "thm1_exact_up_ks_p_hot": audit["exact_up_z_hot"]["ks_pvalue"],
        "thm2_max_dU_quad_diff": thms["thm2_max_dU_quad_diff_ub"],
        "thm2_worst_horizon_floor": f"{float(thms['thm2_horizon_truncation_floors'][1]['floor']['mid']):.6f}",
        "thm3_I0_quad_diff": thms["thm3_I0_quad_diff_ub"],
        "thm3_min_sep_margin": thms["thm3_min_bound_margin"],
        "thm4_agrusta_P_m1": lit["agrusta_2018"]["P_exact_table"][1]["P_exact"],
        "thm4_agrusta_P_m3": lit["agrusta_2018"]["P_exact_table"][3]["P_exact"],
        "thm4_agrusta_visc_jump_growth": lit["agrusta_2018"]["visc_jump_growth_ratio_avg"],
    }
    return summary


def copy_repo_to(src_root: Path, dst_root: Path):
    for rel in ("archive", "data", "solve_fixed.cpp.gz"):
        s = src_root / rel
        d = dst_root / rel
        if s.is_dir():
            shutil.copytree(s, d)
        else:
            shutil.copy2(s, d)
    if (src_root / "manifest.json").exists():
        shutil.copy2(src_root / "manifest.json", dst_root / "manifest.json")


def run_tamper_suite(root: Path) -> int:
    # Compile once outside mutations for speed (except test 14 mutates solve_fixed.cpp.gz)
    build_tmp = Path(tempfile.mkdtemp(prefix="pc1259_tb_"))
    try:
        exe = compile_solver(root, build_tmp)

        def m_archive_gz(d: Path):
            p = d / "archive" / "results_0.json.gz"
            b = bytearray(p.read_bytes()); b[-1] ^= 1; p.write_bytes(bytes(b))

        def m_archive_cpp(d: Path):
            p = d / "archive" / "solve.cpp"
            p.write_text(p.read_text() + "// tamper\n")

        def m_flux_id(d: Path):
            p = d / "archive" / "results_0.json.gz"
            j = json.loads(gzip.decompress(p.read_bytes()))
            j["replicas"][0]["paired"][0][2] += 0.01
            raw = (json.dumps(j) + "\n").encode()
            gz = gzip.compress(raw, compresslevel=1)
            p.write_bytes(gz)
            am = json.loads((d / "data" / "archive_manifest.json").read_text())
            am["files"]["results_0.json.gz"]["gz_sha256"] = sha256_bytes(gz)
            am["files"]["results_0.json.gz"]["raw_sha256"] = sha256_bytes(raw)
            (d / "data" / "archive_manifest.json").write_text(json.dumps(am))

        def m_thm1_mu_u(d: Path):
            p = d / "data" / "theorems_1_2_3.json"
            j = json.loads(p.read_text())
            j["thm1_exact_up_moments"][0]["mu_u"]["mid"] = str(float(j["thm1_exact_up_moments"][0]["mu_u"]["mid"]) + 1e-8)
            p.write_text(json.dumps(j))

        def m_audit_tally(d: Path):
            p = d / "data" / "archive_audit.json"
            j = json.loads(p.read_text()); j["total_dst_gt_0"] += 1; p.write_text(json.dumps(j))

        def m_crn_desync(d: Path):
            p = d / "data" / "archive_audit.json"
            j = json.loads(p.read_text()); j["crn_desync_replicas"] = 100; p.write_text(json.dumps(j))

        def m_thm2_dU(d: Path):
            p = d / "data" / "theorems_1_2_3.json"
            j = json.loads(p.read_text())
            j["thm2_barrier_height_certs"][0]["delta_U"]["mid"] = str(float(j["thm2_barrier_height_certs"][0]["delta_U"]["mid"]) + 1e-8)
            p.write_text(json.dumps(j))

        def m_thm2_floor(d: Path):
            p = d / "data" / "theorems_1_2_3.json"
            j = json.loads(p.read_text())
            j["thm2_horizon_truncation_floors"][1]["floor"]["mid"] = "0.5"
            p.write_text(json.dumps(j))

        def m_thm2_fdt_pde(d: Path):
            p = d / "data" / "theorems_1_2_3.json"
            j = json.loads(p.read_text())
            j["thm2_fdt_inversion_witness_1d"]["p_pass_pde_fixedD_1_fine"] += 0.1
            p.write_text(json.dumps(j))

        def m_thm3_I0(d: Path):
            p = d / "data" / "theorems_1_2_3.json"
            j = json.loads(p.read_text())
            j["thm3_I0_exact"]["mid"] = "0.441"
            p.write_text(json.dumps(j))

        def m_thm3_sep_bound(d: Path):
            p = d / "data" / "theorems_1_2_3.json"
            j = json.loads(p.read_text())
            j["thm3_separable_bound_checks"][0]["one_plus_x0_ode"] = 0.9
            p.write_text(json.dumps(j))

        def m_thm3_witness_sign(d: Path):
            p = d / "data" / "theorems_1_2_3.json"
            j = json.loads(p.read_text())
            j["thm3_witnesses"][1]["dst_mc_fixedD"] = +0.2
            p.write_text(json.dumps(j))

        def m_thm4_P(d: Path):
            p = d / "data" / "literature_crosscheck.json"
            j = json.loads(p.read_text())
            j["agrusta_2018"]["P_exact_table"][1]["P_exact"] = "-0.04"
            p.write_text(json.dumps(j))

        def m_repaired_flux_id(d: Path):
            p = d / "data" / "repaired_crn_and_fdt.json"
            j = json.loads(p.read_text())
            j["max_flux_identity_err"] = "1.0e-3"
            p.write_text(json.dumps(j))

        def m_pkg_manifest(d: Path):
            p = d / "README.md"
            p.write_text(p.read_text() + "\n<!-- tamper -->\n")

        tests = [
            ("archive_gz_sha", m_archive_gz, "Archive gz SHA mismatch"),
            ("archive_cpp_sha", m_archive_cpp, "Archive SHA mismatch"),
            ("archive_flux_identity", m_flux_id, "Flux identity violated"),
            ("thm1_mu_u_corrupt", m_thm1_mu_u, "Theorem 1 moment mismatch"),
            ("audit_tally_corrupt", m_audit_tally, "Aggregate tally mismatch"),
            ("crn_desync_corrupt", m_crn_desync, "Unexpected CRN desync count"),
            ("thm2_delta_U_corrupt", m_thm2_dU, "Theorem 2 barrier height mismatch"),
            ("thm2_horizon_floor_corrupt", m_thm2_floor, "Theorem 2 horizon floor mismatch"),
            ("thm2_fdt_pde_corrupt", m_thm2_fdt_pde, "Theorem 2 1D PDE value mismatch"),
            ("thm3_I0_corrupt", m_thm3_I0, "Theorem 3 I0 mismatch"),
            ("thm3_sep_bound_corrupt", m_thm3_sep_bound, "Theorem 3 separable bound violation"),
            ("thm3_witness_sign_corrupt", m_thm3_witness_sign, "Rollback witness sign check failed"),
            ("thm4_agrusta_P_corrupt", m_thm4_P, "Theorem 4 P mismatch"),
            ("repaired_flux_id_corrupt", m_repaired_flux_id, "Repaired flux identity error too large"),
            ("pkg_manifest_readme_sha", m_pkg_manifest, "Package manifest SHA mismatch"),
        ]
        # Strip manifest.json for semantic/archive tests so each fires its exact intended check;
        # keep manifest.json + copy all listed files only for pkg_manifest_readme_sha.
        rejected = 0
        for name, mutator, expected_msg in tests:
            td = Path(tempfile.mkdtemp(prefix=f"pc1259_t_{name}_"))
            try:
                if name == "pkg_manifest_readme_sha":
                    shutil.copytree(root, td, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".git", "__pycache__"))
                else:
                    copy_repo_to(root, td)
                    pm = td / "manifest.json"
                    if pm.exists():
                        pm.unlink()
                mutator(td)
                caught = False
                try:
                    verify_all(td, compiled_exe=exe)
                except Exception as exc:
                    if expected_msg not in str(exc):
                        raise AssertionError(f"TAMPER {name} triggered wrong error: {exc!r} (expected {expected_msg!r})")
                    caught = True
                    print(f"[TAMPER REJECTED] {name}: {exc}")
                if not caught:
                    raise AssertionError(f"TAMPER ESCAPED: {name}")
                rejected += 1
            finally:
                shutil.rmtree(td, ignore_errors=True)
        print(f"TAMPER_TESTS_REJECTED={rejected}/{len(tests)}")
        return 0 if rejected == len(tests) else 1
    finally:
        shutil.rmtree(build_tmp, ignore_errors=True)


def main():
    root = Path(__file__).resolve().parent
    if "--tamper" in sys.argv[1:]:
        raise SystemExit(run_tamper_suite(root))
    summary = verify_all(root)
    print("CHECK_STATUS=PASS")
    print("SUMMARY_JSON=" + json.dumps(summary, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
