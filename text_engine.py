"""Tekstmotor: kode tekst som 1D-signal f(x), lag/gjett g(x), kjør FFT/NTT/CRT og test rekonstruksjon."""

import hashlib
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from gap_guesser import GuessReport, run_all_guessers
from math_engine import (
    LinearizationResult,
    analyze_vectors,
    crt_combine_two,
    evaluate_expression,
    fft,
    ifft,
    make_grid,
    ntt,
    NTT_PRIMES,
)


TEXT_PRESETS: List[Tuple[str, str, str]] = [
    (
        "1. Norsk prosa (æøå)",
        "Det kinesiske restteoremet (CRT) gjør FFT til en eksakt ringisomorfi! "
        "Ved å legge til og trekke fra g(x) på norsk tekst med æ, ø og å kan vi "
        "lineærisere signalet før FFT og rekonstruere hver eneste bokstav uten tap.",
        "25.0*sin(3.0*x) - 10.0*cos(5.0*x)",
    ),
    (
        "2. Periodisk rytmisk tekst",
        "ABCDabcd1234 ABCDabcd1234 ABCDabcd1234 ABCDabcd1234 "
        "ABCDabcd1234 ABCDabcd1234 ABCDabcd1234 ABCDabcd1234",
        "-18.0*sin(6.0*x) + 12.0*cos(2.0*x)",
    ),
    (
        "3. Python-kode (ASCII)",
        "def linearize_fft(f, g):\n"
        "    h = [a + b for a, b in zip(f, g)]\n"
        "    F = [u - v for u, v in zip(fft(h), fft(g))]\n"
        "    return [round(z.real) for z in ifft(F)]\n",
        "0.8*x**2 - 15.0*sin(4.0*x)",
    ),
    (
        "4. Stigende ASCII-rampe",
        "0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz",
        "-12.0*sin(2.5*x) + 0.5*x**2",
    ),
]


@dataclass
class TextReconstructionResult:
    original_text: str
    encoding_mode: str                   # "utf8_bytes" eller "codepoints"
    g_source_label: str
    orig_len: int
    padded_len: int
    xs: List[float]
    f_vals: List[float]
    g_vals: List[float]
    decode_g_vals: List[float]
    linearization: LinearizationResult
    guess_reports: List[GuessReport]
    fft_reconstructed_text: str
    crt_reconstructed_text: str
    fft_exact_match: bool
    crt_exact_match: bool
    fft_byte_accuracy_pct: float
    crt_byte_accuracy_pct: float
    fft_error_count: int
    crt_error_count: int
    fft_max_symbol_err: int
    crt_max_symbol_err: int
    sha256_orig: str
    sha256_fft: str
    sha256_crt: str
    diff_preview: str


def _next_pow2(n: int, minimum: int = 16) -> int:
    p = minimum
    while p < n:
        p <<= 1
    return p


def encode_text_signal(text: str, mode: str = "utf8_bytes") -> Tuple[List[int], int, int]:
    """Konverterer tekst til heltallsvektor pad-et til toerpotens N = 2^k."""
    if not text:
        raise ValueError("Teksten kan ikke være tom.")
    if mode == "codepoints":
        raw = [ord(ch) for ch in text]
    else:
        raw = list(text.encode("utf-8"))
    orig_len = len(raw)
    padded_len = _next_pow2(orig_len, minimum=16)
    if padded_len > 4096:
        raise ValueError("Maks tekstlengde i sanntidsvisningen er 4096 bytes/tegn.")
    # Pad med siste verdi for å unngå kunstig sprang ved høyre rand
    pad_val = raw[-1] if raw else 0
    padded = raw + [pad_val] * (padded_len - orig_len)
    return padded, orig_len, padded_len


def decode_text_signal(values: Sequence[int], orig_len: int, mode: str = "utf8_bytes") -> str:
    """Dekoder heltall tilbake til lesbar tekst (erstatter ugyldige sekvenser trygt hvis forvrengt)."""
    trimmed = [int(v) for v in values[:orig_len]]
    if mode == "codepoints":
        chars: List[str] = []
        for cp in trimmed:
            if 0 <= cp <= 0x10FFFF and not (0xD800 <= cp <= 0xDFFF):
                chars.append(chr(cp))
            else:
                chars.append("")
        return "".join(chars)
    clamped = bytes(max(0, min(255, v)) for v in trimmed)
    return clamped.decode("utf-8", errors="replace")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


def _build_diff_preview(orig: str, rec: str, max_diffs: int = 12) -> str:
    if orig == rec:
        return "Ingen avvik — 100 % identisk tegn-for-tegn!"
    diffs: List[str] = []
    n = max(len(orig), len(rec))
    for i in range(n):
        c1 = orig[i] if i < len(orig) else "<slutt>"
        c2 = rec[i] if i < len(rec) else "<slutt>"
        if c1 != c2:
            diffs.append(f"pos {i}: '{c1}' -> '{c2}'")
            if len(diffs) >= max_diffs:
                diffs.append("... (flere avvik utelatt)")
                break
    return "; ".join(diffs)


def _crt_integer_text_roundtrip(
    f_int: Sequence[int], g_enc_int: Sequence[int], g_dec_int: Sequence[int]
) -> List[int]:
    """Eksakt heltalls NTT + CRT over to store primtall: INTT(NTT(f + g_enc) - NTT(g_dec))."""
    h_int = [a + b for a, b in zip(f_int, g_enc_int)]
    (p1, _r1), (p2, _r2) = NTT_PRIMES
    rec_channels: List[List[int]] = []
    for p, root in NTT_PRIMES:
        ntt_h = ntt(h_int, p, root, invert=False)
        ntt_g_dec = ntt(g_dec_int, p, root, invert=False)
        ntt_diff = [(a - b) % p for a, b in zip(ntt_h, ntt_g_dec)]
        rec_channels.append(ntt(ntt_diff, p, root, invert=True))
    return [crt_combine_two(a, p1, b, p2) for a, b in zip(rec_channels[0], rec_channels[1])]


def analyze_text_linearization(
    text: str,
    g_mode: str = "exact_d2_integral",
    custom_g_expr: str = "25.0*sin(3.0*x)",
    encoding_mode: str = "utf8_bytes",
    alpha: float = 1.0,
    quantize_g_int: bool = False,
    decode_mode: str = "matching",       # "matching" | "zero_g" | "perturbed"
    ref_mode: str = "least_squares",
) -> TextReconstructionResult:
    """
    Tester +g(x)-g(x) -> FFT -> IFFT og eksakt NTT/CRT direkte på tekst.

    g_mode:
      - "custom_formula": evaluerer brukerens egen formel custom_g_expr på x in [-3, 3]
      - "exact_d2_integral": eksakt Delta^2-integrator (gjør tekstsignalet eksakt lineært)
      - "omp_symbolic": Beam-OMP symbolsk ordbok på tekstens linearitetsgap
      - "spectral_fft": Spektral FFT-topp-gjetter
      - "poly_curvature": Polynom- & krumningsgjetter
    """
    f_int_padded, orig_len, padded_len = encode_text_signal(text, mode=encoding_mode)
    xs = make_grid(-3.0, 3.0, padded_len)
    f_vals = [float(v) for v in f_int_padded]

    # Kjør alltid alle 4 gjettemekanismene på tekstsignalet for sammenligning
    reports = run_all_guessers(xs, f_vals, ref_mode=ref_mode)

    if g_mode == "custom_formula":
        raw_g = evaluate_expression(custom_g_expr, xs)
        g_label = f"Egen formel: g(x) = {custom_g_expr}"
    else:
        chosen = next((r for r in reports if r.method_key == g_mode), reports[0])
        raw_g = list(chosen.guessed_g)
        g_label = f"{chosen.method_name} ({chosen.display_formula})"

    scaled_g = [alpha * v for v in raw_g]
    if quantize_g_int:
        scaled_g = [float(int(round(v))) for v in scaled_g]

    # Dekodings-g(x): normalt identisk med kodings-g(x), men kan også teste feil g(x) (maskeringstest)
    if decode_mode == "zero_g":
        decode_g = [0.0] * padded_len
    elif decode_mode == "perturbed":
        decode_g = [v + 2.0 * math.sin(7.0 * x) + 1.5 for v, x in zip(scaled_g, xs)]
    else:
        decode_g = list(scaled_g)

    # Full lineariserings- og FFT-analyse (for grafer, R^2 og linearitetsgap)
    lin_res = analyze_vectors(xs, f_vals, scaled_g, alpha=1.0, ref_mode=ref_mode)

    # Eksplisitt rekonstruksjon med decode_g i FFT-domenet: IFFT(FFT(f + g) - FFT(g_dec))
    h_vals = [fv + gv for fv, gv in zip(f_vals, scaled_g)]
    spec_diff = [a - b for a, b in zip(fft(h_vals), fft(decode_g))]
    f_rec_float = [z.real for z in ifft(spec_diff)]
    f_rec_int_fft = [int(round(v)) for v in f_rec_float]

    # Eksakt heltalls NTT + CRT rekonstruksjon (skalert med S = 1000 når g er flyttall, ellers S = 1)
    scale_crt = 1 if quantize_g_int else 1000
    f_scaled_int = [v * scale_crt for v in f_int_padded]
    g_enc_scaled_int = [int(round(v * scale_crt)) for v in scaled_g]
    g_dec_scaled_int = [int(round(v * scale_crt)) for v in decode_g]
    crt_rec_scaled = _crt_integer_text_roundtrip(f_scaled_int, g_enc_scaled_int, g_dec_scaled_int)
    f_rec_int_crt = [int(round(v / scale_crt)) for v in crt_rec_scaled]

    # Dekod tilbake til tekst
    fft_text = decode_text_signal(f_rec_int_fft, orig_len, mode=encoding_mode)
    crt_text = decode_text_signal(f_rec_int_crt, orig_len, mode=encoding_mode)

    # Nøyaktighetsmål på de orig_len faktiske symbolene
    fft_errs = [abs(a - b) for a, b in zip(f_int_padded[:orig_len], f_rec_int_fft[:orig_len])]
    crt_errs = [abs(a - b) for a, b in zip(f_int_padded[:orig_len], f_rec_int_crt[:orig_len])]
    fft_err_cnt = sum(1 for e in fft_errs if e != 0)
    crt_err_cnt = sum(1 for e in crt_errs if e != 0)
    fft_acc = 100.0 * (orig_len - fft_err_cnt) / max(1, orig_len)
    crt_acc = 100.0 * (orig_len - crt_err_cnt) / max(1, orig_len)

    return TextReconstructionResult(
        original_text=text,
        encoding_mode=encoding_mode,
        g_source_label=g_label,
        orig_len=orig_len,
        padded_len=padded_len,
        xs=xs,
        f_vals=f_vals,
        g_vals=scaled_g,
        decode_g_vals=decode_g,
        linearization=lin_res,
        guess_reports=reports,
        fft_reconstructed_text=fft_text,
        crt_reconstructed_text=crt_text,
        fft_exact_match=(fft_text == text),
        crt_exact_match=(crt_text == text),
        fft_byte_accuracy_pct=fft_acc,
        crt_byte_accuracy_pct=crt_acc,
        fft_error_count=fft_err_cnt,
        crt_error_count=crt_err_cnt,
        fft_max_symbol_err=max(fft_errs) if fft_errs else 0,
        crt_max_symbol_err=max(crt_errs) if crt_errs else 0,
        sha256_orig=_sha256_text(text),
        sha256_fft=_sha256_text(fft_text),
        sha256_crt=_sha256_text(crt_text),
        diff_preview=_build_diff_preview(text, fft_text),
    )
