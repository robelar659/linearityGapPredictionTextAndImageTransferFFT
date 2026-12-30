"""Kjernemotor for uttrykksevaluering, lineærisering (+g(x)-g(x)), FFT og NTT/CRT."""

import ast
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


ALLOWED_FUNCS = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "exp": math.exp,
    "log": math.log,
    "ln": math.log,
    "log10": math.log10,
    "sqrt": math.sqrt,
    "abs": abs,
    "fabs": math.fabs,
}

ALLOWED_CONSTS = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


class ExpressionError(ValueError):
    """Feil ved parsing eller evaluering av matematisk formel."""


class _SafeEvaluator(ast.NodeVisitor):
    """Sikker AST-evaluator for 1D-funksjoner av x uten eval()."""

    def __init__(self, tree: ast.AST):
        self._tree = tree
        self._x = 0.0
        self._validate(tree)

    def _validate(self, node: ast.AST) -> None:
        if isinstance(node, ast.Expression):
            self._validate(node.body)
        elif isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float)):
                raise ExpressionError("Kun tallkonstanter er tillatt.")
        elif isinstance(node, ast.Name):
            if node.id != "x" and node.id not in ALLOWED_CONSTS:
                raise ExpressionError(
                    f"Ukjent variabel eller konstant: '{node.id}'. Bruk 'x', 'pi' eller 'e'."
                )
        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.UAdd, ast.USub)):
                raise ExpressionError("Ugyldig unær operator.")
            self._validate(node.operand)
        elif isinstance(node, ast.BinOp):
            if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
                raise ExpressionError("Kun +, -, *, / og ** (eller ^) er tillatt.")
            self._validate(node.left)
            self._validate(node.right)
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ExpressionError("Kun enkle funksjonskall som sin(x) er tillatt.")
            if node.func.id not in ALLOWED_FUNCS:
                raise ExpressionError(
                    f"Ukjent funksjon '{node.func.id}'. Tillatte: {', '.join(sorted(ALLOWED_FUNCS))}."
                )
            if node.keywords:
                raise ExpressionError("Navngitte argumenter er ikke tillatt.")
            for arg in node.args:
                self._validate(arg)
        else:
            raise ExpressionError(f"Ikke-tillatt uttrykkselement: {type(node).__name__}.")

    def eval_at(self, x_val: float) -> float:
        self._x = float(x_val)
        val = self.visit(self._tree.body)
        if not math.isfinite(val):
            raise ExpressionError(f"Uttrykket ga uendelig eller NaN ved x = {x_val:.4f}.")
        return float(val)

    def visit_Constant(self, node: ast.Constant) -> float:
        return float(node.value)

    def visit_Name(self, node: ast.Name) -> float:
        return self._x if node.id == "x" else float(ALLOWED_CONSTS[node.id])

    def visit_UnaryOp(self, node: ast.UnaryOp) -> float:
        val = self.visit(node.operand)
        return +val if isinstance(node.op, ast.UAdd) else -val

    def visit_BinOp(self, node: ast.BinOp) -> float:
        left = self.visit(node.left)
        right = self.visit(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if abs(right) < 1e-15:
                raise ExpressionError(f"Deling på null nær x = {self._x:.4f}.")
            return left / right
        if isinstance(node.op, ast.Pow):
            try:
                res = left ** right
            except (ZeroDivisionError, OverflowError, ValueError) as exc:
                raise ExpressionError(f"Potensfeil ved x = {self._x:.4f}: {exc}") from exc
            if isinstance(res, complex):
                raise ExpressionError(f"Komplekst resultat ved x = {self._x:.4f}.")
            return float(res)
        raise ExpressionError("Ugyldig binæroperator.")

    def visit_Call(self, node: ast.Call) -> float:
        func = ALLOWED_FUNCS[node.func.id]
        args = [self.visit(arg) for arg in node.args]
        try:
            return float(func(*args))
        except (ValueError, OverflowError, ZeroDivisionError) as exc:
            raise ExpressionError(f"Funksjonsfeil i {node.func.id}() ved x = {self._x:.4f}: {exc}") from exc


def compile_expression(expr: str) -> _SafeEvaluator:
    cleaned = (expr or "").strip()
    if not cleaned:
        cleaned = "0"
    cleaned = cleaned.replace("^", "**").replace(",", ".")
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(f"Syntaksfeil i formel '{expr}': {exc.msg}") from exc
    return _SafeEvaluator(tree)


def evaluate_expression(expr: str, xs: Sequence[float]) -> List[float]:
    evaluator = compile_expression(expr)
    return [evaluator.eval_at(x) for x in xs]


def make_grid(x_min: float, x_max: float, n_samples: int) -> List[float]:
    if n_samples < 8 or (n_samples & (n_samples - 1)) != 0:
        raise ValueError("n_samples må være en toerpotens >= 8 (f.eks. 64, 128, 256, 512).")
    if x_max <= x_min:
        raise ValueError("x_max må være større enn x_min.")
    step = (x_max - x_min) / (n_samples - 1)
    return [x_min + i * step for i in range(n_samples)]


def _bit_reverse_permute(arr: List[complex]) -> List[complex]:
    n = len(arr)
    out = list(arr)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            out[i], out[j] = out[j], out[i]
    return out


def fft(values: Sequence[complex]) -> List[complex]:
    """Eksakt iterativ Radix-2 Cooley-Tukey FFT (lengde N = 2^k)."""
    n = len(values)
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError("FFT krever lengde som er en toerpotens.")
    a = _bit_reverse_permute([complex(v) for v in values])
    length = 2
    while length <= n:
        half = length >> 1
        angle = -2.0 * math.pi / length
        w_len = complex(math.cos(angle), math.sin(angle))
        for start in range(0, n, length):
            w = 1.0 + 0.0j
            for j in range(half):
                u = a[start + j]
                v = a[start + j + half] * w
                a[start + j] = u + v
                a[start + j + half] = u - v
                w *= w_len
        length <<= 1
    return a


def ifft(spectrum: Sequence[complex]) -> List[complex]:
    """Invers Radix-2 FFT."""
    n = len(spectrum)
    conj = [complex(v).conjugate() for v in spectrum]
    transformed = fft(conj)
    inv_n = 1.0 / n
    return [v.conjugate() * inv_n for v in transformed]


NTT_PRIMES = (
    (998244353, 3),
    (1004535809, 3),
)


def ntt(values: Sequence[int], mod: int, primitive_root: int, invert: bool = False) -> List[int]:
    n = len(values)
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError("NTT krever toerpotens-lengde.")
    a = [int(v) % mod for v in values]
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]

    length = 2
    while length <= n:
        half = length >> 1
        w_len = pow(primitive_root, (mod - 1) // length, mod)
        if invert:
            w_len = pow(w_len, mod - 2, mod)
        for start in range(0, n, length):
            w = 1
            for k in range(half):
                u = a[start + k]
                v = (a[start + k + half] * w) % mod
                a[start + k] = (u + v) % mod
                a[start + k + half] = (u - v) % mod
                w = (w * w_len) % mod
        length <<= 1

    if invert:
        inv_n = pow(n, mod - 2, mod)
        a = [(v * inv_n) % mod for v in a]
    return a


def crt_combine_two(r1: int, p1: int, r2: int, p2: int) -> int:
    inv_p1 = pow(p1, p2 - 2, p2)
    t = ((r2 - r1) * inv_p1) % p2
    x = r1 + p1 * t
    m = p1 * p2
    if x >= m // 2:
        x -= m
    return x


@dataclass
class ModularCRTCheck:
    scale: int
    primes: Tuple[int, int]
    ntt_identity_errors: Tuple[int, int]
    crt_roundtrip_max_error: int
    max_abs_f_int: int
    max_abs_l_int: int
    max_abs_g_int: int


def verify_modular_linearization(
    f_vals: Sequence[float],
    l_vals: Sequence[float],
    g_vals: Sequence[float],
    scale: int = 1000,
) -> ModularCRTCheck:
    l_int = [int(round(v * scale)) for v in l_vals]
    g_int = [int(round(v * scale)) for v in g_vals]
    f_int = [li - gi for li, gi in zip(l_int, g_int)]

    (p1, _r1), (p2, _r2) = NTT_PRIMES
    errs = []
    rec_channels = []
    for p, root in NTT_PRIMES:
        ntt_f = ntt(f_int, p, root, invert=False)
        ntt_l = ntt(l_int, p, root, invert=False)
        ntt_g = ntt(g_int, p, root, invert=False)
        ntt_diff = [(a - b) % p for a, b in zip(ntt_l, ntt_g)]
        errs.append(max(abs(a - b) for a, b in zip(ntt_f, ntt_diff)))
        rec_channels.append(ntt(ntt_diff, p, root, invert=True))

    crt_rec = [crt_combine_two(a, p1, b, p2) for a, b in zip(rec_channels[0], rec_channels[1])]
    max_rt_err = max(abs(a - b) for a, b in zip(f_int, crt_rec))
    return ModularCRTCheck(
        scale=scale,
        primes=(p1, p2),
        ntt_identity_errors=(errs[0], errs[1]),
        crt_roundtrip_max_error=max_rt_err,
        max_abs_f_int=max(abs(v) for v in f_int),
        max_abs_l_int=max(abs(v) for v in l_int),
        max_abs_g_int=max(abs(v) for v in g_int),
    )


def fit_reference_line(
    xs: Sequence[float], ys: Sequence[float], mode: str = "least_squares"
) -> Tuple[float, float, List[float]]:
    n = len(xs)
    if mode == "secant":
        dx = xs[-1] - xs[0]
        a = (ys[-1] - ys[0]) / dx if abs(dx) > 1e-15 else 0.0
        b = ys[0] - a * xs[0]
    elif mode == "origin":
        s_xx = sum(x * x for x in xs)
        s_xy = sum(x * y for x, y in zip(xs, ys))
        a = s_xy / s_xx if abs(s_xx) > 1e-15 else 0.0
        b = 0.0
    else:
        mx = sum(xs) / n
        my = sum(ys) / n
        s_xx = sum((x - mx) ** 2 for x in xs)
        s_xy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        a = s_xy / s_xx if abs(s_xx) > 1e-15 else 0.0
        b = my - a * mx
    return a, b, [a * x + b for x in xs]


def compute_linearity_metrics(
    xs: Sequence[float], ys: Sequence[float], mode: str = "least_squares"
) -> Dict[str, object]:
    n = len(ys)
    a, b, line = fit_reference_line(xs, ys, mode=mode)
    gap = [lv - yv for lv, yv in zip(line, ys)]
    mse = sum(g * g for g in gap) / n
    rms_gap = math.sqrt(mse)
    max_gap = max(abs(g) for g in gap)

    my = sum(ys) / n
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum(g * g for g in gap)
    r2 = (1.0 if ss_res < 1e-15 else 0.0) if ss_tot < 1e-15 else max(0.0, 1.0 - ss_res / ss_tot)

    dx = xs[1] - xs[0]
    inv_dx2 = 1.0 / (dx * dx) if abs(dx) > 1e-15 else 1.0
    d2 = [0.0] * n
    for i in range(1, n - 1):
        d2[i] = (ys[i + 1] - 2.0 * ys[i] + ys[i - 1]) * inv_dx2
    if n >= 3:
        d2[0], d2[-1] = d2[1], d2[-2]
    d2_rms = math.sqrt(sum(v * v for v in d2[1:-1]) / max(1, n - 2))

    return {
        "slope": a,
        "intercept": b,
        "line": line,
        "gap": gap,
        "rms_gap": rms_gap,
        "max_gap": max_gap,
        "r2": r2,
        "curvature": d2,
        "curvature_rms": d2_rms,
    }


def compute_jensen_defect_matrix(
    ys: Sequence[float], grid_size: int = 32
) -> Tuple[List[List[float]], float]:
    n = len(ys)
    indices = [int(round(k * (n - 1) / (grid_size - 1))) for k in range(grid_size)]
    mat: List[List[float]] = []
    max_abs = 0.0
    for idx_i in indices:
        row: List[float] = []
        yi = ys[idx_i]
        for idx_j in indices:
            yj = ys[idx_j]
            mid_exact = 0.5 * (idx_i + idx_j)
            m0 = int(math.floor(mid_exact))
            m1 = min(n - 1, m0 + 1)
            frac = mid_exact - m0
            y_mid = (1.0 - frac) * ys[m0] + frac * ys[m1]
            defect = y_mid - 0.5 * (yi + yj)
            if abs(defect) > max_abs:
                max_abs = abs(defect)
            row.append(defect)
        mat.append(row)
    return mat, max_abs


@dataclass
class LinearizationResult:
    xs: List[float]
    f_vals: List[float]
    g_vals: List[float]
    alpha: float
    scaled_g: List[float]
    h_vals: List[float]
    f_reconstructed: List[float]
    fft_f: List[complex]
    fft_h: List[complex]
    fft_g: List[complex]
    fft_diff: List[complex]
    fft_identity_max_err: float
    ifft_roundtrip_max_err: float
    f_metrics: Dict[str, object]
    h_metrics: Dict[str, object]
    jensen_f: List[List[float]]
    jensen_h: List[List[float]]
    jensen_max_f: float
    jensen_max_h: float
    crt_check: ModularCRTCheck


def analyze_vectors(
    xs: Sequence[float],
    f_vals: Sequence[float],
    g_vals: Sequence[float],
    alpha: float = 1.0,
    ref_mode: str = "least_squares",
) -> LinearizationResult:
    """Kjør +g(x)-g(x) -> FFT -> IFFT -> CRT direkte på vilkårlige 1D-vektorer (f.eks. fra bilder)."""
    xs_l = [float(x) for x in xs]
    f_l = [float(v) for v in f_vals]
    g_l = [float(v) for v in g_vals]
    scaled_g = [alpha * v for v in g_l]
    h_vals = [fv + gv for fv, gv in zip(f_l, scaled_g)]

    fft_f = fft(f_l)
    fft_h = fft(h_vals)
    fft_g = fft(scaled_g)
    fft_diff = [hv - gv for hv, gv in zip(fft_h, fft_g)]
    f_reconstructed = [v.real for v in ifft(fft_diff)]

    fft_id_err = max(abs(a - b) for a, b in zip(fft_f, fft_diff))
    ifft_rt_err = max(abs(a - b) for a, b in zip(f_l, f_reconstructed))

    f_metrics = compute_linearity_metrics(xs_l, f_l, mode=ref_mode)
    h_metrics = compute_linearity_metrics(xs_l, h_vals, mode=ref_mode)
    jensen_f, jensen_max_f = compute_jensen_defect_matrix(f_l, grid_size=32)
    jensen_h, jensen_max_h = compute_jensen_defect_matrix(h_vals, grid_size=32)
    crt_check = verify_modular_linearization(f_l, h_vals, scaled_g, scale=1000)

    return LinearizationResult(
        xs=xs_l,
        f_vals=f_l,
        g_vals=g_l,
        alpha=alpha,
        scaled_g=scaled_g,
        h_vals=h_vals,
        f_reconstructed=f_reconstructed,
        fft_f=fft_f,
        fft_h=fft_h,
        fft_g=fft_g,
        fft_diff=fft_diff,
        fft_identity_max_err=fft_id_err,
        ifft_roundtrip_max_err=ifft_rt_err,
        f_metrics=f_metrics,
        h_metrics=h_metrics,
        jensen_f=jensen_f,
        jensen_h=jensen_h,
        jensen_max_f=jensen_max_f,
        jensen_max_h=jensen_max_h,
        crt_check=crt_check,
    )


def analyze_linearization(
    f_expr: str,
    g_expr: str,
    x_min: float,
    x_max: float,
    n_samples: int = 256,
    alpha: float = 1.0,
    ref_mode: str = "least_squares",
    g_override: Optional[Sequence[float]] = None,
) -> LinearizationResult:
    xs = make_grid(x_min, x_max, n_samples)
    f_vals = evaluate_expression(f_expr, xs)
    if g_override is not None:
        if len(g_override) != n_samples:
            raise ValueError("g_override må ha samme lengde som antall punkter N.")
        g_vals = [float(v) for v in g_override]
    else:
        g_vals = evaluate_expression(g_expr, xs)
    return analyze_vectors(xs, f_vals, g_vals, alpha=alpha, ref_mode=ref_mode)
