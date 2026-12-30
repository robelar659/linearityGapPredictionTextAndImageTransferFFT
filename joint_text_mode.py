"""Egen modus: Gitt f(x), et bilde I og en tekst T -> konstruer g(x) som lineæriserer f(x) OG genererer T.

Inkluderer både eksakte motorer og konkrete matematiske tilfeller der rekonstruksjon
er VANSKELIG eller beviselig UMULIG (ikke-koprimisk CRT, FFT-båndbegrensning,
IEEE-754 mantisse-kollaps, for liten tekstmodulus, støy og feil bilde).
"""

import hashlib
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from image_engine import LoadedImage, extract_image_profile
from math_engine import (
    compute_linearity_metrics,
    crt_combine_two,
    evaluate_expression,
    fft,
    fit_reference_line,
    ifft,
    make_grid,
    ntt,
    NTT_PRIMES,
)


CRT_LIN_PRIME = NTT_PRIMES[0][0]   # 998244353 (NTT-primtall for lineærisering)
CRT_LIN_ROOT = NTT_PRIMES[0][1]    # primitiv rot 3
CRT_TXT_PRIME = 257                # Fermat-primtall > 255 (dekker alle UTF-8-bytes 0..255)


@dataclass(frozen=True)
class ReconstructionScenario:
    key: str
    label: str
    difficulty: str        # "EKSAKT", "VANSKELIG", "UMULIG"
    engine_mode: str       # "crt_ring" eller "real_two_scale"
    summary: str


SCENARIOS: List[ReconstructionScenario] = [
    ReconstructionScenario(
        key="exact_crt",
        label="1. EKSAKT: CRT-ring Z/(p1*257)Z (gcd = 1)",
        difficulty="EKSAKT",
        engine_mode="crt_ring",
        summary=(
            "gcd(998244353, 257) = 1 gir en ekte ringisomorfi: g[k] lineæriserer f(x) "
            "eksakt mod p1 og genererer teksten T 100 % tapsfritt mod 257."
        ),
    ),
    ReconstructionScenario(
        key="exact_real_fft",
        label="2. EKSAKT: Reell to-skala FFT (eps=1e-5)",
        difficulty="EKSAKT",
        engine_mode="real_two_scale",
        summary=(
            "Makro-delen av g(x) retter ut f(x) før vanlig kompleks FFT, mens mikro-resten "
            "i skala eps = 1e-5 bærer teksten T + bilde I med god margin i 53-bit float64."
        ),
    ),
    ReconstructionScenario(
        key="impossible_crt_non_coprime",
        label="3. UMULIG: Ikke-koprimisk CRT (gcd=16)",
        difficulty="UMULIG",
        engine_mode="crt_ring",
        summary=(
            "Bruker m1 = 998244352 (delelig på 16) og m2 = 256 (delelig på 16). "
            "CRT krever r1 == r2 (mod 16) for at en løsning skal eksistere — ca. 15/16 av "
            "kongruensene er matematisk uløselige!"
        ),
    ),
    ReconstructionScenario(
        key="impossible_fft_lowpass",
        label="4. UMULIG: Lavpassfilter på FFT (25%)",
        difficulty="UMULIG",
        engine_mode="real_two_scale",
        summary=(
            "Nuller ut de øvre 75 % av frekvensene i FFT(g) (ikke-injektiv projeksjon). "
            "Makroformen til f(x) overlever delvis, men tekstinformasjonen i høyfrekvensene "
            "er irreversibelt tapt (umulig å rekonstruere)."
        ),
    ),
    ReconstructionScenario(
        key="impossible_float64_collapse",
        label="5. UMULIG: Float64-kollaps (f + 1e11)",
        difficulty="UMULIG",
        engine_mode="real_two_scale",
        summary=(
            "Legger til stort DC-nivå 1e11 på f(x) med eps = 1e-7. Da kreves > 18 desimalsifre, "
            "som overskrider 53-bit float64 (~15.9 sifre). Lineæriseringen ser perfekt ut, men "
            "tekstbitene svelges fullstendig av flyttallsavrunding!"
        ),
    ),
    ReconstructionScenario(
        key="hard_small_modulus",
        label="6. VANSKELIG: Liten modulus (mod 64)",
        difficulty="VANSKELIG",
        engine_mode="crt_ring",
        summary=(
            "gcd(p1, 64) = 1 så CRT har eksakt løsning og f+g er 100 % lineær, men 256 mulige "
            "bytes presses ned i 64 restklasser (4 ulike tegn per bøtte). Uten ekstra kontekst "
            "kolliderer bokstaver og norske tegn."
        ),
    ),
    ReconstructionScenario(
        key="hard_channel_noise",
        label="7. VANSKELIG: Kanalstøy på FFT (0.65e)",
        difficulty="VANSKELIG",
        engine_mode="real_two_scale",
        summary=(
            "Legger deterministisk støy med amplitude 0.65 * eps på g(x) etter FFT. Noen bytes "
            "holder seg innenfor +-0.5*eps og overlever, mens andre bikker over grensen og skaper "
            "delvis lesbar, korrupt tekst."
        ),
    ),
    ReconstructionScenario(
        key="hard_wrong_image",
        label="8. VANSKELIG: Feil bilde ved dekoding",
        difficulty="VANSKELIG",
        engine_mode="crt_ring",
        summary=(
            "Koder teksten mot bilde A, men dekoder mot bilde B. Både f(x) og lineæriseringen "
            "stemmer 100 %, men uten riktig bilde-nøkkel blir teksten uleselig."
        ),
    ),
]


def get_scenario_by_label(label: str) -> ReconstructionScenario:
    for sc in SCENARIOS:
        if sc.label == label:
            return sc
    return SCENARIOS[0]


def get_scenario_by_key(key: str) -> ReconstructionScenario:
    for sc in SCENARIOS:
        if sc.key == key:
            return sc
    return SCENARIOS[0]


@dataclass
class JointModeResult:
    scenario_key: str
    scenario_label: str
    difficulty_class: str              # "EKSAKT", "VANSKELIG", "UMULIG"
    engine_mode: str                   # "real_two_scale" eller "crt_ring"
    f_expr: str
    image_name: str
    decode_image_name: str
    original_text: str
    generated_text_direct: str
    generated_text_after_fft: str
    n_samples: int
    text_byte_len: int
    xs: List[float]
    f_raw_vals: List[float]
    img_profile_vals: List[float]
    f_eff_vals: List[float]
    g_vals: List[float]
    h_vals: List[float]
    f_reconstructed: List[float]
    g_text_residual: List[float]
    fft_f: List[complex]
    fft_h: List[complex]
    fft_g: List[complex]
    r2_before: float
    r2_after: float
    rms_gap_before: float
    rms_gap_after: float
    fft_identity_max_err: float
    f_roundtrip_max_err: float
    text_exact_direct: bool
    text_exact_after_fft: bool
    text_accuracy_pct: float
    text_error_count: int
    impossible_equations_count: int    # > 0 for ikke-koprimisk CRT
    sha256_orig: str
    sha256_generated: str
    crt_modulus_total: Optional[int]
    epsilon_scale: Optional[float]
    diff_preview: str
    explanation: str


def _next_pow2(n: int, minimum: int = 64) -> int:
    p = minimum
    while p < n:
        p <<= 1
    return p


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


def _diff_preview(orig: str, gen: str, max_items: int = 8) -> str:
    if orig == gen:
        return "Ingen avvik — g(x) genererer teksten 100 % eksakt tegn-for-tegn!"
    diffs: List[str] = []
    n = max(len(orig), len(gen))
    for i in range(n):
        c1 = orig[i] if i < len(orig) else "<slutt>"
        c2 = gen[i] if i < len(gen) else "<slutt>"
        if c1 != c2:
            diffs.append(f"pos {i}: '{c1}'->'{c2}'")
            if len(diffs) >= max_items:
                diffs.append("... (flere avvik)")
                break
    return "; ".join(diffs)


def _image_key_bytes(
    img: LoadedImage,
    n_samples: int,
    orientation: str = "horizontal",
    position_pct: float = 52.0,
    channel: str = "Y",
) -> Tuple[List[float], List[int]]:
    _xs, prof = extract_image_profile(
        img, orientation=orientation, position_pct=position_pct, channel=channel, n_samples=n_samples
    )
    return prof, [max(0, min(255, int(round(v * 255.0)))) for v in prof]


def _deterministic_noise(n: int, amplitude: float) -> List[float]:
    """Deterministisk pseudo-støy i [-amplitude, +amplitude] for reproduserbare tester."""
    out: List[float] = []
    state = 133742
    for _ in range(n):
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        u = (state / 0x7FFFFFFF) * 2.0 - 1.0
        out.append(u * amplitude)
    return out


def run_joint_scenario(
    f_expr: str,
    image: LoadedImage,
    text: str,
    scenario_key: str = "exact_crt",
    x_min: float = -3.5,
    x_max: float = 3.5,
    image_orientation: str = "horizontal",
    image_pos_pct: float = 52.0,
    image_channel: str = "Y",
    blend_image_in_f: float = 0.0,
    alt_image: Optional[LoadedImage] = None,
) -> JointModeResult:
    """Kjører ett av de 8 scenariene (eksakte, vanskelige og matematisk umulige)."""
    sc = get_scenario_by_key(scenario_key)
    if not text:
        raise ValueError("Teksten kan ikke være tom.")
    text_bytes = list(text.encode("utf-8"))
    orig_byte_len = len(text_bytes)
    n_samples = _next_pow2(max(orig_byte_len, 64), minimum=64)
    if n_samples > 4096:
        raise ValueError("Maks tekstlengde i denne modusen er 4096 UTF-8-bytes.")

    xs = make_grid(x_min, x_max, n_samples)
    f_raw = evaluate_expression(f_expr, xs)
    img_prof, img_bytes_enc = _image_key_bytes(
        image, n_samples, orientation=image_orientation, position_pct=image_pos_pct, channel=image_channel
    )

    if scenario_key == "hard_wrong_image":
        if alt_image is not None:
            dec_img = alt_image
            _dp, img_bytes_dec = _image_key_bytes(
                dec_img, n_samples, orientation=image_orientation, position_pct=image_pos_pct, channel=image_channel
            )
        else:
            dec_img = image
            img_bytes_dec = [(b + 73) % 256 for b in img_bytes_enc]
    else:
        dec_img = image
        img_bytes_dec = list(img_bytes_enc)

    # Grunnleggende f_eff
    dc_shift = 1e11 if scenario_key == "impossible_float64_collapse" else 0.0
    f_eff = [fv + blend_image_in_f * iv + dc_shift for fv, iv in zip(f_raw, img_prof)]
    f_metrics_before = compute_linearity_metrics(xs, f_eff, mode="least_squares")
    _a, _b, ref_line = fit_reference_line(xs, f_eff, mode="least_squares")
    padded_text_bytes = text_bytes + [0] * (n_samples - orig_byte_len)

    # ==================================================================
    # GRUPPE A: Reell to-skala FFT over R (eksakt / lavpass / float64-kollaps / støy)
    # ==================================================================
    if sc.engine_mode == "real_two_scale":
        epsilon = 1e-7 if scenario_key == "impossible_float64_collapse" else 1e-5
        step_macro = 256.0 * epsilon
        g_vals: List[float] = []
        g_text_res: List[float] = []
        for k in range(n_samples):
            ideal_g = ref_line[k] - f_eff[k]
            q_macro = round(ideal_g / step_macro)
            code_byte = (padded_text_bytes[k] + img_bytes_enc[k]) % 256
            gk = q_macro * step_macro + code_byte * epsilon
            g_vals.append(gk)
            g_text_res.append(gk - ideal_g)

        h_vals = [fv + gv for fv, gv in zip(f_eff, g_vals)]
        fft_f = fft(f_eff)
        fft_h = fft(h_vals)
        fft_g = fft(g_vals)

        # Påfør eventuell ødeleggende kanal på FFT(g) eller h
        fft_g_rx = list(fft_g)
        if scenario_key == "impossible_fft_lowpass":
            # Beholder bare de laveste 25 % av frekvensene (symmetrisk for reelt signal)
            keep = max(2, n_samples // 8)
            for k in range(keep, n_samples - keep + 1):
                fft_g_rx[k] = 0.0 + 0.0j

        fft_diff = [a - b for a, b in zip(fft_h, fft_g_rx)]
        f_rec = [z.real for z in ifft(fft_diff)]
        g_rec = [z.real for z in ifft(fft_g_rx)]

        if scenario_key == "hard_channel_noise":
            noise = _deterministic_noise(n_samples, amplitude=0.65 * epsilon)
            g_rec = [v + nv for v, nv in zip(g_rec, noise)]
        elif scenario_key == "impossible_float64_collapse":
            # Hent g tilbake fra h - f (der f har DC = 1e11 -> katastrofal kansellering i float64!)
            g_rec = [hv - fv for hv, fv in zip(h_vals, f_eff)]

        fft_id_err = max(abs(a - b) for a, b in zip(fft_f, fft_diff))
        f_rt_err = max(abs(a - b) for a, b in zip(f_eff, f_rec))

        def decode_real_g(vec_g: Sequence[float]) -> List[int]:
            out_b: List[int] = []
            for k in range(orig_byte_len):
                q_tot = int(round(vec_g[k] / epsilon))
                code_b = q_tot % 256
                out_b.append((code_b - img_bytes_dec[k]) % 256)
            return out_b

        dec_direct = decode_real_g(g_vals)
        dec_fft = decode_real_g(g_rec)
        gen_direct = bytes(dec_direct).decode("utf-8", errors="replace")
        gen_fft = bytes(dec_fft).decode("utf-8", errors="replace")

        h_metrics_after = compute_linearity_metrics(xs, h_vals, mode="least_squares")
        err_cnt = sum(1 for a, b in zip(text_bytes, dec_fft) if a != b)
        acc_pct = 100.0 * (orig_byte_len - err_cnt) / max(1, orig_byte_len)

        # For plotting når DC = 1e11, trekk ut DC-offset kun i kurvevisning? Nei, vis faktisk avvik!
        plot_f = [v - dc_shift for v in f_eff]
        plot_h = [v - dc_shift for v in h_vals]
        plot_f_rec = [v - dc_shift for v in f_rec]

        return JointModeResult(
            scenario_key=sc.key,
            scenario_label=sc.label,
            difficulty_class=sc.difficulty,
            engine_mode=sc.engine_mode,
            f_expr=f_expr + (" + 1e11" if dc_shift > 0 else ""),
            image_name=image.name,
            decode_image_name=dec_img.name,
            original_text=text,
            generated_text_direct=gen_direct,
            generated_text_after_fft=gen_fft,
            n_samples=n_samples,
            text_byte_len=orig_byte_len,
            xs=xs,
            f_raw_vals=f_raw,
            img_profile_vals=img_prof,
            f_eff_vals=plot_f,
            g_vals=g_vals,
            h_vals=plot_h,
            f_reconstructed=plot_f_rec,
            g_text_residual=[a - b for a, b in zip(g_rec, g_vals)] if scenario_key != "exact_real_fft" else g_text_res,
            fft_f=fft_f,
            fft_h=fft_h,
            fft_g=fft_g_rx,
            r2_before=float(f_metrics_before["r2"]),
            r2_after=float(h_metrics_after["r2"]),
            rms_gap_before=float(f_metrics_before["rms_gap"]),
            rms_gap_after=float(h_metrics_after["rms_gap"]),
            fft_identity_max_err=fft_id_err,
            f_roundtrip_max_err=f_rt_err,
            text_exact_direct=(gen_direct == text),
            text_exact_after_fft=(gen_fft == text),
            text_accuracy_pct=acc_pct,
            text_error_count=err_cnt,
            impossible_equations_count=(orig_byte_len if sc.difficulty == "UMULIG" else 0),
            sha256_orig=_sha16(text),
            sha256_generated=_sha16(gen_fft),
            crt_modulus_total=None,
            epsilon_scale=epsilon,
            diff_preview=_diff_preview(text, gen_fft),
            explanation=sc.summary,
        )

    # ==================================================================
    # GRUPPE B: CRT-ring scenarier
    #   - exact_crt: p1 = 998244353, m2 = 257 (gcd = 1, 100 % eksakt)
    #   - impossible_crt_non_coprime: m1 = 998244352, m2 = 256 (gcd = 256 -> ~99.6 % uløselige!)
    #   - hard_small_modulus: p1 = 998244353, m2 = 64 (gcd = 1, men 4-til-1 kollisjon!)
    #   - hard_wrong_image: p1 = 998244353, m2 = 257, feil bilde ved dekoding
    # ==================================================================
    scale_int = 1000
    f_int = [int(round(v * scale_int)) for v in f_eff]
    l_int = [int(round(v * scale_int)) for v in ref_line]
    f_int_float = [v / scale_int for v in f_int]

    if scenario_key == "impossible_crt_non_coprime":
        # m1 = 998244352 = 16 * 62390272, m2 = 256 -> gcd(m1, m2) = 16 (her bruker vi m1 = 16 * 62390273 slik at gcd = 16 eksakt)
        m1 = 16 * 62390273  # 998244368
        m2 = 256
        d = math.gcd(m1, m2)  # eksakt 16!
        # Løsbar hvis og bare hvis r1 == r2 (mod 16). Vi tvinger lineærisering mod m1 og måler tekstbrudd!
        inconsistent = 0
        g_vals_big: List[int] = []
        dec_bytes: List[int] = []
        res_plot: List[float] = []
        for k in range(n_samples):
            r1 = (l_int[k] - f_int[k]) % m1
            r2 = (padded_text_bytes[k] + img_bytes_enc[k]) % m2
            if k < orig_byte_len and (r1 % d) != (r2 % d):
                inconsistent += 1
            # Siden ingen løsning finnes for (r1 % d != r2 % d), må man ofre enten kanal 1 eller kanal 2.
            # Vi beholder kanal 1 (lineær mod m1) og løser den reduserte CRT-delen for de øvre bitene:
            r2_forced = (r2 - (r2 % d)) + (r1 % d)  # Nærmeste konsistente restklasse
            m1_r, m2_r = m1 // d, m2 // d
            inv_m1_r = pow(m1_r, -1, m2_r)
            t = (((r2_forced - r1) // d) * inv_m1_r) % m2_r
            g_big = r1 + m1 * t
            g_vals_big.append(g_big)
            if k < orig_byte_len:
                got_r2 = g_big % m2
                dec_bytes.append((got_r2 - img_bytes_dec[k]) % m2)
                res_plot.append(float(got_r2 - r2))

        gen_text = bytes(dec_bytes).decode("utf-8", errors="replace")
        err_cnt = sum(1 for a, b in zip(text_bytes, dec_bytes) if a != b)
        acc_pct = 100.0 * (orig_byte_len - err_cnt) / max(1, orig_byte_len)

        h_float = [v / scale_int for v in l_int]
        g_lin_float = [(lv - fv) / scale_int for lv, fv in zip(l_int, f_int)]
        fft_f = fft(f_int_float)
        fft_h = fft(h_float)
        fft_g = fft(g_lin_float)
        h_metrics_after = compute_linearity_metrics(xs, h_float, mode="least_squares")

        return JointModeResult(
            scenario_key=sc.key,
            scenario_label=sc.label,
            difficulty_class="UMULIG",
            engine_mode="crt_ring",
            f_expr=f_expr,
            image_name=image.name,
            decode_image_name=dec_img.name,
            original_text=text,
            generated_text_direct=gen_text,
            generated_text_after_fft=gen_text,
            n_samples=n_samples,
            text_byte_len=orig_byte_len,
            xs=xs,
            f_raw_vals=f_raw,
            img_profile_vals=img_prof,
            f_eff_vals=f_int_float,
            g_vals=g_lin_float,
            h_vals=h_float,
            f_reconstructed=list(f_int_float),
            g_text_residual=res_plot,
            fft_f=fft_f,
            fft_h=fft_h,
            fft_g=fft_g,
            r2_before=float(f_metrics_before["r2"]),
            r2_after=float(h_metrics_after["r2"]),
            rms_gap_before=float(f_metrics_before["rms_gap"]),
            rms_gap_after=float(h_metrics_after["rms_gap"]),
            fft_identity_max_err=0.0,
            f_roundtrip_max_err=0.0,
            text_exact_direct=(gen_text == text),
            text_exact_after_fft=(gen_text == text),
            text_accuracy_pct=acc_pct,
            text_error_count=err_cnt,
            impossible_equations_count=inconsistent,
            sha256_orig=_sha16(text),
            sha256_generated=_sha16(gen_text),
            crt_modulus_total=math.lcm(m1, m2),
            epsilon_scale=None,
            diff_preview=_diff_preview(text, gen_text),
            explanation=(
                f"UMULIG CRT-SYSTEM: gcd({m1}, {m2}) = {d} > 1. Hele {inconsistent} av {orig_byte_len} "
                f"kongruenser har r_lin != r_tekst (mod {d}) og har INGEN løsning i Z! "
                "Når lineæriseringskanalen bevares, ødelegges de 4 laveste bitene av nesten hver eneste byte."
            ),
        )

    # Koprimiske CRT-tilfeller: m2 = 64 (for liten kanal) eller m2 = 257 (eksakt / feil bilde)
    m2 = 64 if scenario_key == "hard_small_modulus" else CRT_TXT_PRIME
    g_crt_big: List[int] = []
    g_lin_mod_p1: List[int] = []
    g_txt_mod_m2: List[int] = []

    inv_p1_mod_m2 = pow(CRT_LIN_PRIME, -1, m2)
    m_tot = CRT_LIN_PRIME * m2
    for k in range(n_samples):
        r_lin = (l_int[k] - f_int[k]) % CRT_LIN_PRIME
        r_txt = (padded_text_bytes[k] + img_bytes_enc[k]) % m2
        t = ((r_txt - r_lin) * inv_p1_mod_m2) % m2
        g_big = r_lin + CRT_LIN_PRIME * t
        if g_big >= m_tot // 2:
            g_big -= m_tot
        g_crt_big.append(g_big)
        g_lin_mod_p1.append(r_lin)
        g_txt_mod_m2.append(r_txt)

    h_int_mod_p1 = [(f_int[k] + g_crt_big[k]) % CRT_LIN_PRIME for k in range(n_samples)]
    ntt_f = ntt(f_int, CRT_LIN_PRIME, CRT_LIN_ROOT, invert=False)
    ntt_h = ntt(h_int_mod_p1, CRT_LIN_PRIME, CRT_LIN_ROOT, invert=False)
    ntt_g = ntt(g_crt_big, CRT_LIN_PRIME, CRT_LIN_ROOT, invert=False)
    ntt_diff = [(a - b) % CRT_LIN_PRIME for a, b in zip(ntt_h, ntt_g)]
    ntt_id_err = max(abs(a - b) for a, b in zip(ntt_f, ntt_diff))

    f_rec_mod_p1 = ntt(ntt_diff, CRT_LIN_PRIME, CRT_LIN_ROOT, invert=True)
    half_p1 = CRT_LIN_PRIME // 2
    f_rec_signed = [v - CRT_LIN_PRIME if v >= half_p1 else v for v in f_rec_mod_p1]
    h_signed = [v - CRT_LIN_PRIME if v >= half_p1 else v for v in h_int_mod_p1]
    g_lin_signed = [v - CRT_LIN_PRIME if v >= half_p1 else v for v in g_lin_mod_p1]

    f_rec_float = [v / scale_int for v in f_rec_signed]
    h_float = [v / scale_int for v in h_signed]
    g_lin_float = [v / scale_int for v in g_lin_signed]
    f_rt_err = max(abs(a - b) for a, b in zip(f_int_float, f_rec_float))

    dec_bytes_ok: List[int] = []
    for k in range(orig_byte_len):
        r_txt = g_crt_big[k] % m2
        raw_b = (r_txt - img_bytes_dec[k]) % m2
        if scenario_key == "hard_small_modulus":
            # Prøv beste gjetning på "standard ASCII-vindu" [64..127] — likevel kolliderer mellomrom (32), tall (48..57) og æøå (>127)!
            guessed_b = raw_b + 64
            dec_bytes_ok.append(guessed_b)
        else:
            dec_bytes_ok.append(max(0, min(255, raw_b)))

    gen_text = bytes(dec_bytes_ok).decode("utf-8", errors="replace")
    err_cnt = sum(1 for a, b in zip(text_bytes, dec_bytes_ok) if a != b)
    acc_pct = 100.0 * (orig_byte_len - err_cnt) / max(1, orig_byte_len)

    fft_f = fft(f_int_float)
    fft_h = fft(h_float)
    fft_g = fft(g_lin_float)
    h_metrics_after = compute_linearity_metrics(xs, h_float, mode="least_squares")

    return JointModeResult(
        scenario_key=sc.key,
        scenario_label=sc.label,
        difficulty_class=sc.difficulty,
        engine_mode="crt_ring",
        f_expr=f_expr,
        image_name=image.name,
        decode_image_name=dec_img.name,
        original_text=text,
        generated_text_direct=gen_text,
        generated_text_after_fft=gen_text,
        n_samples=n_samples,
        text_byte_len=orig_byte_len,
        xs=xs,
        f_raw_vals=f_raw,
        img_profile_vals=img_prof,
        f_eff_vals=f_int_float,
        g_vals=g_lin_float,
        h_vals=h_float,
        f_reconstructed=f_rec_float,
        g_text_residual=[float(v) for v in g_txt_mod_m2],
        fft_f=fft_f,
        fft_h=fft_h,
        fft_g=fft_g,
        r2_before=float(f_metrics_before["r2"]),
        r2_after=float(h_metrics_after["r2"]),
        rms_gap_before=float(f_metrics_before["rms_gap"]),
        rms_gap_after=float(h_metrics_after["rms_gap"]),
        fft_identity_max_err=float(ntt_id_err),
        f_roundtrip_max_err=f_rt_err,
        text_exact_direct=(gen_text == text),
        text_exact_after_fft=(gen_text == text),
        text_accuracy_pct=acc_pct,
        text_error_count=err_cnt,
        impossible_equations_count=0,
        sha256_orig=_sha16(text),
        sha256_generated=_sha16(gen_text),
        crt_modulus_total=m_tot,
        epsilon_scale=None,
        diff_preview=_diff_preview(text, gen_text),
        explanation=sc.summary,
    )


# Bakoverkompatibel wrapper
def run_joint_f_image_to_text(
    f_expr: str,
    image: LoadedImage,
    text: str,
    engine_mode: str = "crt_ring",
    x_min: float = -3.5,
    x_max: float = 3.5,
    image_orientation: str = "horizontal",
    image_pos_pct: float = 52.0,
    image_channel: str = "Y",
    blend_image_in_f: float = 0.0,
    decode_image: Optional[LoadedImage] = None,
    epsilon: float = 1e-5,
) -> JointModeResult:
    if decode_image is not None and decode_image is not image:
        skey = "hard_wrong_image"
    else:
        skey = "crt_ring" if engine_mode == "crt_ring" else "exact_real_fft"
        if skey == "crt_ring":
            skey = "exact_crt"
    return run_joint_scenario(
        f_expr=f_expr,
        image=image,
        text=text,
        scenario_key=skey,
        x_min=x_min,
        x_max=x_max,
        image_orientation=image_orientation,
        image_pos_pct=image_pos_pct,
        image_channel=image_channel,
        blend_image_in_f=blend_image_in_f,
        alt_image=decode_image,
    )
