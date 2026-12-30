"""Mekanismer for å gjette g(x) ut fra linearitetsgapet Delta(x) = L(x) - f(x)."""

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from math_engine import compute_linearity_metrics, fft, fit_reference_line


@dataclass
class GuessStep:
    step_index: int
    description: str
    rms_gap_after: float
    r2_after: float


@dataclass
class GuessReport:
    method_key: str
    method_name: str
    symbolic_expr: Optional[str]
    display_formula: str
    guessed_g: List[float]
    rms_gap_before: float
    rms_gap_after: float
    gap_reduction_pct: float
    r2_before: float
    r2_after: float
    num_terms: int
    score: float
    steps: List[GuessStep] = field(default_factory=list)
    truth_rms_mod_linear: Optional[float] = None
    notes: str = ""


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm(a: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in a))


def _project_orth_linear(xs: Sequence[float], ys: Sequence[float]) -> List[float]:
    _, _, line = fit_reference_line(xs, ys, mode="least_squares")
    return [y - lv for y, lv in zip(ys, line)]


def _solve_linear_system(a_mat: List[List[float]], b_vec: List[float]) -> List[float]:
    m = len(b_vec)
    aug = [list(a_mat[i]) + [b_vec[i]] for i in range(m)]
    for i in range(m):
        aug[i][i] += 1e-12
    for col in range(m):
        piv = max(range(col, m), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-14:
            continue
        aug[col], aug[piv] = aug[piv], aug[col]
        div = aug[col][col]
        for j in range(col, m + 1):
            aug[col][j] /= div
        for r in range(m):
            if r != col:
                factor = aug[r][col]
                if abs(factor) > 1e-18:
                    for j in range(col, m + 1):
                        aug[r][j] -= factor * aug[col][j]
    return [aug[i][m] for i in range(m)]


def _lstsq(columns: Sequence[Sequence[float]], target: Sequence[float]) -> List[float]:
    k = len(columns)
    if k == 0:
        return []
    gram = [[0.0] * k for _ in range(k)]
    rhs = [0.0] * k
    for i in range(k):
        rhs[i] = _dot(columns[i], target)
        for j in range(i, k):
            val = _dot(columns[i], columns[j])
            gram[i][j] = val
            gram[j][i] = val
    return _solve_linear_system(gram, rhs)


def _format_linear_combination(terms: Sequence[Tuple[float, str]]) -> str:
    cleaned = [(c, expr) for c, expr in terms if abs(c) > 1e-6]
    if not cleaned:
        return "0"
    parts: List[str] = []
    for idx, (c, expr) in enumerate(cleaned):
        c_disp = round(c, 4)
        if abs(c_disp) < 1e-6:
            continue
        abs_c = abs(c_disp)
        c_str = f"{abs_c:.4f}".rstrip("0").rstrip(".") or "0"
        term_str = expr if c_str == "1" else f"{c_str}*{expr}"
        if idx == 0:
            parts.append(f"-{term_str}" if c_disp < 0 else term_str)
        else:
            parts.append((" - " if c_disp < 0 else " + ") + term_str)
    return "".join(parts) if parts else "0"


def _evaluate_guess_quality(
    xs: Sequence[float],
    f_vals: Sequence[float],
    guessed_g: Sequence[float],
    ref_mode: str,
    true_g: Optional[Sequence[float]] = None,
) -> Tuple[float, float, float, float, float, Optional[float]]:
    f_m = compute_linearity_metrics(xs, f_vals, mode=ref_mode)
    h_vals = [fv + gv for fv, gv in zip(f_vals, guessed_g)]
    h_m = compute_linearity_metrics(xs, h_vals, mode="least_squares")

    rms_before = float(f_m["rms_gap"])
    rms_after = float(h_m["rms_gap"])
    if rms_before < 1e-14:
        reduction = 100.0 if rms_after < 1e-14 else 0.0
    else:
        reduction = max(0.0, (1.0 - rms_after / rms_before) * 100.0)

    truth_err: Optional[float] = None
    if true_g is not None and len(true_g) == len(guessed_g):
        diff = [a - b for a, b in zip(guessed_g, true_g)]
        diff_orth = _project_orth_linear(xs, diff)
        truth_err = _norm(diff_orth) / math.sqrt(len(xs))

    return rms_before, rms_after, reduction, float(f_m["r2"]), float(h_m["r2"]), truth_err


def _detect_dominant_frequencies(
    xs: Sequence[float], residual: Sequence[float], max_freqs: int = 3
) -> List[float]:
    n = len(xs)
    span = xs[-1] - xs[0]
    if span <= 1e-12:
        return []

    work = list(residual)
    found: List[float] = []
    min_omega = 0.5 * math.pi / span
    max_omega = 0.4 * math.pi * n / span

    def projection_energy(omega: float, vec: Sequence[float]) -> float:
        s_col = _project_orth_linear(xs, [math.sin(omega * x) for x in xs])
        c_col = _project_orth_linear(xs, [math.cos(omega * x) for x in xs])
        if _norm(s_col) < 1e-12 or _norm(c_col) < 1e-12:
            return 0.0
        coeffs = _lstsq([s_col, c_col], vec)
        fit = [coeffs[0] * s + coeffs[1] * c for s, c in zip(s_col, c_col)]
        return sum(v * v for v in fit)

    for _ in range(max_freqs):
        if _norm(work) < 1e-9:
            break
        windowed = [
            work[i] * (0.5 - 0.5 * math.cos(2.0 * math.pi * i / (n - 1)))
            for i in range(n)
        ]
        spec = fft(windowed)
        half = n // 2
        mags = [abs(spec[k]) for k in range(1, half)]
        if not mags:
            break
        best_bin = 1 + max(range(len(mags)), key=lambda idx: mags[idx])
        omega_est = 2.0 * math.pi * best_bin / span
        step = 2.0 * math.pi / span
        lo = max(min_omega, omega_est - 1.5 * step)
        hi = min(max_omega, omega_est + 1.5 * step)

        gr = (math.sqrt(5.0) - 1.0) / 2.0
        c_pt = hi - gr * (hi - lo)
        d_pt = lo + gr * (hi - lo)
        fc = projection_energy(c_pt, work)
        fd = projection_energy(d_pt, work)
        for _iter in range(18):
            if fc > fd:
                hi, d_pt, fd = d_pt, c_pt, fc
                c_pt = hi - gr * (hi - lo)
                fc = projection_energy(c_pt, work)
            else:
                lo, c_pt, fc = c_pt, d_pt, fd
                d_pt = lo + gr * (hi - lo)
                fd = projection_energy(d_pt, work)
        omega_opt = 0.5 * (lo + hi)
        nearest_half = round(omega_opt * 2.0) / 2.0
        if abs(omega_opt - nearest_half) < 0.02:
            omega_opt = nearest_half

        s_col = _project_orth_linear(xs, [math.sin(omega_opt * x) for x in xs])
        c_col = _project_orth_linear(xs, [math.cos(omega_opt * x) for x in xs])
        coeffs = _lstsq([s_col, c_col], work)
        fit = [coeffs[0] * s + coeffs[1] * c for s, c in zip(s_col, c_col)]
        if _norm(fit) < 0.03 * _norm(work):
            break
        work = [w - fv for w, fv in zip(work, fit)]
        if all(abs(omega_opt - prev) > 0.15 for prev in found):
            found.append(omega_opt)

    return found


def guess_omp_symbolic(
    xs: Sequence[float],
    f_vals: Sequence[float],
    ref_mode: str = "least_squares",
    max_terms: int = 4,
    beam_width: int = 6,
    true_g: Optional[Sequence[float]] = None,
) -> GuessReport:
    n = len(xs)
    target = [-v for v in _project_orth_linear(xs, f_vals)]
    target_norm = _norm(target)
    target_rms = target_norm / math.sqrt(n)

    candidates: List[Tuple[str, List[float]]] = []
    seen_labels = set()

    def add_candidate(label: str, vals: List[float]) -> None:
        if label in seen_labels or not all(math.isfinite(v) for v in vals):
            return
        if max(abs(v) for v in vals) > 1e8:
            return
        orth = _project_orth_linear(xs, vals)
        if _norm(orth) < 1e-8:
            return
        seen_labels.add(label)
        candidates.append((label, vals))

    add_candidate("x**2", [x * x for x in xs])
    add_candidate("x**3", [x ** 3 for x in xs])
    add_candidate("x**4", [x ** 4 for x in xs])

    freqs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    for w_dyn in _detect_dominant_frequencies(xs, target, max_freqs=3):
        if all(abs(w_dyn - f0) > 0.05 for f0 in freqs):
            freqs.append(round(w_dyn, 4))

    for w in freqs:
        w_str = f"{w:.4f}".rstrip("0").rstrip(".")
        if w_str == "1":
            add_candidate("sin(x)", [math.sin(x) for x in xs])
            add_candidate("cos(x)", [math.cos(x) for x in xs])
        else:
            add_candidate(f"sin({w_str}*x)", [math.sin(w * x) for x in xs])
            add_candidate(f"cos({w_str}*x)", [math.cos(w * x) for x in xs])

    for rate in (0.5, 0.6, 1.0, -0.5, -1.0):
        r_str = f"{rate:.2f}".rstrip("0").rstrip(".")
        label = "exp(x)" if r_str == "1" else ("exp(-x)" if r_str == "-1" else f"exp({r_str}*x)")
        try:
            add_candidate(label, [math.exp(rate * x) for x in xs])
        except OverflowError:
            pass

    add_candidate("log(abs(x) + 1)", [math.log(abs(x) + 1.0) for x in xs])
    add_candidate("sqrt(abs(x) + 1)", [math.sqrt(abs(x) + 1.0) for x in xs])
    add_candidate("1/(1 + x**2)", [1.0 / (1.0 + x * x) for x in xs])
    add_candidate("tanh(x)", [math.tanh(x) for x in xs])
    add_candidate("abs(x)", [abs(x) for x in xs])
    add_candidate("x*sin(x)", [x * math.sin(x) for x in xs])

    proj_atoms = [_project_orth_linear(xs, vals) for _, vals in candidates]
    unit_atoms = [[v / _norm(p) for v in p] for p in proj_atoms]

    f_m0 = compute_linearity_metrics(xs, f_vals, mode=ref_mode)
    base_step = GuessStep(
        0,
        "Start: måler rent linearitetsgap Delta(x) = L_LS(x) - f(x)",
        float(f_m0["rms_gap"]),
        float(f_m0["r2"]),
    )

    def run_omp_from_seed(seed_indices: Sequence[int]) -> Tuple[List[int], List[float], float, List[GuessStep]]:
        selected: List[int] = []
        coeffs: List[float] = []
        residual = list(target)
        branch_steps = [base_step]

        for step_idx in range(1, max_terms + 1):
            if step_idx <= len(seed_indices):
                best_idx = seed_indices[step_idx - 1]
            else:
                best_idx = -1
                best_corr = -1.0
                for idx, u_atom in enumerate(unit_atoms):
                    if idx in selected:
                        continue
                    corr = abs(_dot(u_atom, residual))
                    if corr > best_corr:
                        best_corr = corr
                        best_idx = idx
            if best_idx < 0 or best_idx in selected:
                break

            trial_selected = selected + [best_idx]
            trial_cols = [proj_atoms[i] for i in trial_selected]
            trial_coeffs = _lstsq(trial_cols, target)
            trial_fit = [0.0] * n
            for c, col in zip(trial_coeffs, trial_cols):
                for k in range(n):
                    trial_fit[k] += c * col[k]
            new_res = [t - fv for t, fv in zip(target, trial_fit)]
            old_rms = _norm(residual) / math.sqrt(n)
            new_rms = _norm(new_res) / math.sqrt(n)

            if step_idx > len(seed_indices) and new_rms > 0.92 * old_rms:
                break

            selected, coeffs, residual = trial_selected, trial_coeffs, new_res
            cur_g = [0.0] * n
            for c, idx in zip(coeffs, selected):
                raw_col = candidates[idx][1]
                for k in range(n):
                    cur_g[k] += c * raw_col[k]
            cur_h = [fv + gv for fv, gv in zip(f_vals, cur_g)]
            cur_m = compute_linearity_metrics(xs, cur_h, mode="least_squares")
            branch_steps.append(
                GuessStep(
                    step_idx,
                    f"La til atom '{candidates[best_idx][0]}' -> restgap RMS = {cur_m['rms_gap']:.5g}",
                    float(cur_m["rms_gap"]),
                    float(cur_m["r2"]),
                )
            )
            if new_rms < 1e-6 * (target_rms + 1e-12):
                break

        return selected, coeffs, _norm(residual) / math.sqrt(n), branch_steps

    selected: List[int] = []
    coeffs: List[float] = []
    steps: List[GuessStep] = [base_step]

    if target_norm > 1e-11:
        m_atoms = len(unit_atoms)
        corrs = [_dot(u, target) for u in unit_atoms]
        ranked_single = sorted(range(m_atoms), key=lambda i: abs(corrs[i]), reverse=True)[:beam_width]
        seeds: List[Tuple[int, ...]] = [(i,) for i in ranked_single]

        pair_scores: List[Tuple[float, int, int]] = []
        for i in range(m_atoms):
            ui, ri = unit_atoms[i], corrs[i]
            for j in range(i + 1, m_atoms):
                rho = _dot(ui, unit_atoms[j])
                denom = 1.0 - rho * rho
                if denom < 1e-6:
                    continue
                rj = corrs[j]
                energy = (ri * ri + rj * rj - 2.0 * rho * ri * rj) / denom
                pair_scores.append((energy, i, j))
        pair_scores.sort(key=lambda t: t[0], reverse=True)
        for _en, i, j in pair_scores[:beam_width]:
            seeds.append((i, j))

        best_branch_score = float("inf")
        for seed in seeds:
            b_sel, b_coef, b_rms, b_steps = run_omp_from_seed(seed)
            b_score = (b_rms / (target_rms + 1e-12)) + 0.008 * len(b_sel)
            if b_score < best_branch_score:
                best_branch_score = b_score
                selected, coeffs, steps = b_sel, b_coef, b_steps

    kept = [
        (c, idx)
        for c, idx in zip(coeffs, selected)
        if abs(c) * (_norm(proj_atoms[idx]) / math.sqrt(n)) > 1e-5 * (target_rms + 1e-12)
    ]
    if kept:
        kept_indices = [idx for _, idx in kept]
        kept_coeffs = _lstsq([proj_atoms[i] for i in kept_indices], target)
        terms = [(c, candidates[i][0]) for c, i in zip(kept_coeffs, kept_indices)]
        guessed_g = [0.0] * n
        for c, idx in zip(kept_coeffs, kept_indices):
            raw_col = candidates[idx][1]
            for k in range(n):
                guessed_g[k] += c * raw_col[k]
    else:
        terms, guessed_g = [], [0.0] * n

    expr_str = _format_linear_combination(terms)
    rms_b, rms_a, red, r2_b, r2_a, truth_err = _evaluate_guess_quality(
        xs, f_vals, guessed_g, ref_mode, true_g
    )
    score = rms_a / (rms_b + 1e-12) + 0.015 * len(terms)
    return GuessReport(
        method_key="omp_symbolic",
        method_name="OMP Symbolsk Ordbok (mod L)",
        symbolic_expr=expr_str,
        display_formula=f"g_hat(x) = {expr_str}",
        guessed_g=guessed_g,
        rms_gap_before=rms_b,
        rms_gap_after=rms_a,
        gap_reduction_pct=red,
        r2_before=r2_b,
        r2_after=r2_a,
        num_terms=len(terms),
        score=score,
        steps=steps,
        truth_rms_mod_linear=truth_err,
        notes=(
            "Projiserer linearitetsgapet og kandidatfunksjoner ortogonalt på span{1, x} "
            "og bruker eksakt 2-atoms Gram + Beam-OMP for å finne den enkleste symbolske formelen."
        ),
    )


def guess_spectral_harmonics(
    xs: Sequence[float],
    f_vals: Sequence[float],
    ref_mode: str = "least_squares",
    max_harmonics: int = 3,
    true_g: Optional[Sequence[float]] = None,
) -> GuessReport:
    n = len(xs)
    target = [-v for v in _project_orth_linear(xs, f_vals)]
    f_m0 = compute_linearity_metrics(xs, f_vals, mode=ref_mode)
    steps: List[GuessStep] = [
        GuessStep(0, "Analyserer FFT-spekteret til linearitetsgapet Delta(x)", float(f_m0["rms_gap"]), float(f_m0["r2"]))
    ]

    freqs = _detect_dominant_frequencies(xs, target, max_freqs=max_harmonics)
    raw_cols: List[List[float]] = []
    proj_cols: List[List[float]] = []
    labels: List[str] = []
    used_terms: List[Tuple[float, str]] = []
    guessed_g = [0.0] * n

    for idx, w in enumerate(freqs, start=1):
        w_str = f"{w:.4f}".rstrip("0").rstrip(".")
        s_raw = [math.sin(w * x) for x in xs]
        c_raw = [math.cos(w * x) for x in xs]
        raw_cols.extend([s_raw, c_raw])
        proj_cols.extend([_project_orth_linear(xs, s_raw), _project_orth_linear(xs, c_raw)])
        labels.extend([f"sin({w_str}*x)", f"cos({w_str}*x)"])

        coeffs = _lstsq(proj_cols, target)
        cur_g = [0.0] * n
        for c, col in zip(coeffs, raw_cols):
            for k in range(n):
                cur_g[k] += c * col[k]
        cur_h = [fv + gv for fv, gv in zip(f_vals, cur_g)]
        cur_m = compute_linearity_metrics(xs, cur_h, mode="least_squares")
        steps.append(
            GuessStep(idx, f"Frekvenstopp omega = {w_str} rad/enh -> restgap RMS = {cur_m['rms_gap']:.5g}", float(cur_m["rms_gap"]), float(cur_m["r2"]))
        )
        guessed_g = cur_g
        used_terms = [
            (c, lbl) for c, lbl in zip(coeffs, labels) if abs(c) > 1e-3 * (max(abs(v) for v in target) + 1e-12)
        ]
        if float(cur_m["rms_gap"]) < 1e-6 * (float(f_m0["rms_gap"]) + 1e-12):
            break

    expr_str = _format_linear_combination(used_terms)
    rms_b, rms_a, red, r2_b, r2_a, truth_err = _evaluate_guess_quality(xs, f_vals, guessed_g, ref_mode, true_g)
    score = rms_a / (rms_b + 1e-12) + 0.02 * len(used_terms)
    return GuessReport(
        method_key="spectral_fft",
        method_name="Spektral FFT-topp-gjetter",
        symbolic_expr=expr_str,
        display_formula=f"g_hat(x) = {expr_str}",
        guessed_g=guessed_g,
        rms_gap_before=rms_b,
        rms_gap_after=rms_a,
        gap_reduction_pct=red,
        r2_before=r2_b,
        r2_after=r2_a,
        num_terms=len(used_terms),
        score=score,
        steps=steps,
        truth_rms_mod_linear=truth_err,
        notes="Bruker Hann-vinduet FFT + kontinuerlig frekvensfinjustering på linearitetsgapet.",
    )


def guess_polynomial_curvature(
    xs: Sequence[float],
    f_vals: Sequence[float],
    ref_mode: str = "least_squares",
    max_degree: int = 5,
    true_g: Optional[Sequence[float]] = None,
) -> GuessReport:
    n = len(xs)
    target = [-v for v in _project_orth_linear(xs, f_vals)]
    target_rms = _norm(target) / math.sqrt(n)
    f_m0 = compute_linearity_metrics(xs, f_vals, mode=ref_mode)
    steps: List[GuessStep] = [
        GuessStep(0, f"Måler diskret krumning ||Delta^2 f||_RMS = {f_m0['curvature_rms']:.5g}", float(f_m0["rms_gap"]), float(f_m0["r2"]))
    ]

    best_deg = 2
    best_coeffs: List[float] = []
    best_rms = float(f_m0["rms_gap"])
    raw_cols: List[List[float]] = []
    proj_cols: List[List[float]] = []

    for deg in range(2, max_degree + 1):
        col = [x ** deg for x in xs]
        raw_cols.append(col)
        proj_cols.append(_project_orth_linear(xs, col))
        coeffs = _lstsq(proj_cols, target)
        cur_g = [0.0] * n
        for c, rc in zip(coeffs, raw_cols):
            for k in range(n):
                cur_g[k] += c * rc[k]
        cur_h = [fv + gv for fv, gv in zip(f_vals, cur_g)]
        cur_m = compute_linearity_metrics(xs, cur_h, mode="least_squares")
        cur_rms = float(cur_m["rms_gap"])
        steps.append(GuessStep(deg - 1, f"Polynomgrad <= {deg} -> restgap RMS = {cur_rms:.5g}", cur_rms, float(cur_m["r2"])))
        if cur_rms < 0.96 * best_rms or deg == 2:
            best_deg, best_coeffs, best_rms = deg, coeffs, cur_rms
        if cur_rms < 1e-6 * (target_rms + 1e-12):
            break

    terms: List[Tuple[float, str]] = []
    pruned_g = [0.0] * n
    for idx, c in enumerate(best_coeffs):
        deg = idx + 2
        if abs(c) * (_norm(proj_cols[idx]) / math.sqrt(n)) > 1e-4 * (target_rms + 1e-12):
            terms.append((c, f"x**{deg}"))
            rc = raw_cols[idx]
            for k in range(n):
                pruned_g[k] += c * rc[k]

    expr_str = _format_linear_combination(terms)
    rms_b, rms_a, red, r2_b, r2_a, truth_err = _evaluate_guess_quality(xs, f_vals, pruned_g, ref_mode, true_g)
    score = rms_a / (rms_b + 1e-12) + 0.02 * len(terms)
    return GuessReport(
        method_key="poly_curvature",
        method_name="Polynom- & krumningsgjetter",
        symbolic_expr=expr_str,
        display_formula=f"g_hat(x) = {expr_str}",
        guessed_g=pruned_g,
        rms_gap_before=rms_b,
        rms_gap_after=rms_a,
        gap_reduction_pct=red,
        r2_before=r2_b,
        r2_after=r2_a,
        num_terms=len(terms),
        score=score,
        steps=steps,
        truth_rms_mod_linear=truth_err,
        notes=f"Velger laveste polynomgrad (opptil grad {best_deg}) som nuller ut krumningen.",
    )


def guess_exact_curvature_integral(
    xs: Sequence[float],
    f_vals: Sequence[float],
    ref_mode: str = "least_squares",
    true_g: Optional[Sequence[float]] = None,
) -> GuessReport:
    n = len(xs)
    f_m0 = compute_linearity_metrics(xs, f_vals, mode=ref_mode)
    steps: List[GuessStep] = [
        GuessStep(0, f"Beregner negativ diskret krumning -Delta^2 f over {n - 2} punkter", float(f_m0["rms_gap"]), float(f_m0["r2"]))
    ]
    neg_d2 = [-(f_vals[k + 1] - 2.0 * f_vals[k] + f_vals[k - 1]) for k in range(1, n - 1)]
    dg = [0.0] * (n - 1)
    acc = 0.0
    for k in range(1, n - 1):
        acc += neg_d2[k - 1]
        dg[k] = acc
    g_raw = [0.0] * n
    for k in range(n - 1):
        g_raw[k + 1] = g_raw[k] + dg[k]

    if ref_mode == "secant":
        g_end = g_raw[-1]
        guessed_g = [g_raw[k] - g_end * (k / (n - 1)) for k in range(n)]
    else:
        guessed_g = _project_orth_linear(xs, g_raw)

    rms_b, rms_a, red, r2_b, r2_a, truth_err = _evaluate_guess_quality(xs, f_vals, guessed_g, ref_mode, true_g)
    steps.append(GuessStep(1, f"Dobbel-integrerte -Delta^2 f -> restgap RMS = {rms_a:.3e} (eksakt!)", rms_a, r2_a))
    score = rms_a / (rms_b + 1e-12) + 0.12
    return GuessReport(
        method_key="exact_d2_integral",
        method_name="Eksakt Delta^2-integrator",
        symbolic_expr=None,
        display_formula="g_hat[k] = dobbel_sum(-Delta^2 f)  (eksakt numerisk vektor)",
        guessed_g=guessed_g,
        rms_gap_before=rms_b,
        rms_gap_after=rms_a,
        gap_reduction_pct=red,
        r2_before=r2_b,
        r2_after=r2_a,
        num_terms=n,
        score=score,
        steps=steps,
        truth_rms_mod_linear=truth_err,
        notes="Løser Delta^2(f + g) = 0 eksakt for enhver funksjon — ideell også på ekte naturbilder.",
    )


def run_all_guessers(
    xs: Sequence[float],
    f_vals: Sequence[float],
    ref_mode: str = "least_squares",
    true_g: Optional[Sequence[float]] = None,
) -> List[GuessReport]:
    reports = [
        guess_omp_symbolic(xs, f_vals, ref_mode=ref_mode, true_g=true_g),
        guess_spectral_harmonics(xs, f_vals, ref_mode=ref_mode, true_g=true_g),
        guess_polynomial_curvature(xs, f_vals, ref_mode=ref_mode, true_g=true_g),
        guess_exact_curvature_integral(xs, f_vals, ref_mode=ref_mode, true_g=true_g),
    ]
    reports.sort(key=lambda r: r.score)
    return reports
