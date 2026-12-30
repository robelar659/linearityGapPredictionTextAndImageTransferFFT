"""Automatiserte enhetstester for WCAG-kontrast, formler, naturbilder og tekst-rekonstruksjon."""

import math
import unittest

from contrast import THEMES, contrast_ratio, wcag_grade
from gap_guesser import (
    guess_exact_curvature_integral,
    guess_omp_symbolic,
    guess_polynomial_curvature,
    guess_spectral_harmonics,
)
from image_engine import analyze_nature_image, discover_bundled_nature_images, load_image
from math_engine import ExpressionError, analyze_linearization, evaluate_expression, fft, ifft, make_grid
from presets import PRESETS
from joint_text_mode import SCENARIOS, run_joint_f_image_to_text, run_joint_scenario
from text_engine import TEXT_PRESETS, analyze_text_linearization


class TestContrastAccessibility(unittest.TestCase):
    def test_all_themes_meet_wcag_aaa_text_and_buttons(self) -> None:
        for name, pal in THEMES.items():
            self.assertGreaterEqual(pal.primary_contrast, 14.0, msg=f"{name} hovedtekst for lav kontrast")
            self.assertGreaterEqual(pal.muted_contrast, 9.0, msg=f"{name} sekundærtekst under AAA")
            self.assertGreaterEqual(pal.accent_contrast, 7.0, msg=f"{name} aksentknapp under AAA")
            self.assertEqual(wcag_grade(pal.primary_contrast), "AAA")
            for c_attr in ("c_f", "c_g", "c_l", "c_rec", "c_gap"):
                cr = contrast_ratio(getattr(pal, c_attr), pal.plot_bg)
                self.assertGreaterEqual(cr, 5.0, msg=f"{name}.{c_attr} har bare {cr:.2f}:1 mot plot_bg")


class TestMathAndGuessers(unittest.TestCase):
    def test_fft_ifft_and_safe_eval(self) -> None:
        xs = make_grid(-2.0, 2.0, 128)
        vals = [math.sin(3.0 * x) + 0.5 * x * x - 1.2 * x for x in xs]
        rec = [v.real for v in ifft(fft(vals))]
        self.assertLess(max(abs(a - b) for a, b in zip(vals, rec)), 1e-12)
        with self.assertRaises(ExpressionError):
            evaluate_expression("__import__('os').system('echo x')", xs)

    def test_all_8_presets_exact_linearization_and_omp_recovery(self) -> None:
        for preset in PRESETS:
            res = analyze_linearization(preset.f_expr, preset.g_expr, preset.x_min, preset.x_max, preset.n_samples)
            self.assertGreater(float(res.h_metrics["r2"]), 0.999999999)
            self.assertLess(res.fft_identity_max_err, 1e-10)
            self.assertEqual(res.crt_check.ntt_identity_errors, (0, 0))
            self.assertEqual(res.crt_check.crt_roundtrip_max_error, 0)

            rep = guess_omp_symbolic(res.xs, res.f_vals, true_g=res.g_vals)
            self.assertGreater(rep.gap_reduction_pct, 99.9)
            self.assertIsNotNone(rep.truth_rms_mod_linear)
            self.assertLess(rep.truth_rms_mod_linear, 1e-4)

    def test_specialized_guessers(self) -> None:
        p_harm = next(p for p in PRESETS if p.key == "multi_harmonic")
        xs = make_grid(p_harm.x_min, p_harm.x_max, 256)
        self.assertGreater(guess_spectral_harmonics(xs, evaluate_expression(p_harm.f_expr, xs)).gap_reduction_pct, 99.9)

        p_poly = next(p for p in PRESETS if p.key == "cubic")
        xs_p = make_grid(p_poly.x_min, p_poly.x_max, 256)
        self.assertGreater(guess_polynomial_curvature(xs_p, evaluate_expression(p_poly.f_expr, xs_p)).gap_reduction_pct, 99.99)

        self.assertLess(guess_exact_curvature_integral(xs, [math.sin(x * x) + 0.7 * x for x in xs]).rms_gap_after, 1e-12)


class TestNatureImageLinearization(unittest.TestCase):
    def test_all_3_bundled_nature_images(self) -> None:
        bundled = discover_bundled_nature_images()
        self.assertEqual(len(bundled), 3)
        for _title, path in bundled:
            img = load_image(path, max_dim=256)
            for orient in ("horizontal", "vertical"):
                res = analyze_nature_image(
                    img, orientation=orient, position_pct=50.0, channel="Y",
                    method_key="exact_d2_integral", n_samples=256,
                )
                self.assertGreater(res.active_guess.gap_reduction_pct, 99.9999)
                self.assertLess(res.linearization.fft_identity_max_err, 1e-11)
                self.assertEqual(res.linearization.crt_check.crt_roundtrip_max_error, 0)
                self.assertGreater(res.decomp_2d.psnr_db, 250.0)
                self.assertGreaterEqual(res.contrast_stats.recommended_overlay_ratio, 4.5)


class TestTextLinearizationAndReconstruction(unittest.TestCase):
    def test_exact_text_reconstruction_all_modes_and_utf8_norwegian(self) -> None:
        for _title, sample_text, custom_g in TEXT_PRESETS:
            for enc in ("utf8_bytes", "codepoints"):
                for g_mode in ("exact_d2_integral", "custom_formula", "omp_symbolic", "spectral_fft", "poly_curvature"):
                    res = analyze_text_linearization(
                        sample_text,
                        g_mode=g_mode,
                        custom_g_expr=custom_g,
                        encoding_mode=enc,
                        quantize_g_int=(g_mode == "custom_formula"),
                        decode_mode="matching",
                    )
                    self.assertTrue(res.fft_exact_match, msg=f"FFT tekstfeil i {g_mode}/{enc}")
                    self.assertTrue(res.crt_exact_match, msg=f"CRT tekstfeil i {g_mode}/{enc}")
                    self.assertEqual(res.sha256_orig, res.sha256_fft)
                    self.assertEqual(res.sha256_orig, res.sha256_crt)
                    self.assertEqual(res.fft_error_count, 0)
                    self.assertEqual(res.crt_error_count, 0)
                    if g_mode == "exact_d2_integral":
                        self.assertGreater(float(res.linearization.h_metrics["r2"]), 0.999999)

    def test_wrong_g_prevents_reconstruction_masking_check(self) -> None:
        _title, sample_text, custom_g = TEXT_PRESETS[0]
        res_bad = analyze_text_linearization(
            sample_text, g_mode="custom_formula", custom_g_expr=custom_g, decode_mode="perturbed"
        )
        self.assertFalse(res_bad.fft_exact_match)
        self.assertFalse(res_bad.crt_exact_match)
        self.assertGreater(res_bad.fft_error_count, 10)



class TestJointFormulaImageToTextMode(unittest.TestCase):
    def test_both_engines_linearize_f_and_generate_exact_text(self) -> None:
        bundled = discover_bundled_nature_images()
        img1 = load_image(bundled[0][1], max_dim=256)
        img2 = load_image(bundled[1][1], max_dim=256)
        sample_text = TEXT_PRESETS[0][1]

        for preset in (PRESETS[0], PRESETS[2], PRESETS[4]):
            for eng in ("crt_ring", "real_two_scale"):
                res = run_joint_f_image_to_text(
                    f_expr=preset.f_expr,
                    image=img1,
                    text=sample_text,
                    engine_mode=eng,
                    blend_image_in_f=0.4,
                )
                self.assertGreater(res.r2_after, 0.99999, msg=f"{eng} lineæriserte ikke {preset.title}")
                self.assertTrue(res.text_exact_direct, msg=f"{eng} direkte tekstfeil")
                self.assertTrue(res.text_exact_after_fft, msg=f"{eng} post-FFT tekstfeil")
                self.assertEqual(res.sha256_orig, res.sha256_generated)
                self.assertEqual(res.text_error_count, 0)
                if eng == "crt_ring":
                    self.assertEqual(res.fft_identity_max_err, 0.0)
                    self.assertEqual(res.f_roundtrip_max_err, 0.0)
                else:
                    self.assertLess(res.fft_identity_max_err, 1e-10)
                    self.assertLess(res.f_roundtrip_max_err, 1e-10)

        # Feil bilde ved dekoding skal IKKE gi originalteksten
        res_wrong = run_joint_f_image_to_text(
            f_expr=PRESETS[0].f_expr,
            image=img1,
            text=sample_text,
            engine_mode="crt_ring",
            decode_image=img2,
        )
        self.assertFalse(res_wrong.text_exact_after_fft)
        self.assertGreater(res_wrong.text_error_count, 50)


    def test_hard_and_impossible_scenarios_behave_as_mathematically_expected(self) -> None:
        bundled = discover_bundled_nature_images()
        img1 = load_image(bundled[0][1], max_dim=256)
        img2 = load_image(bundled[1][1], max_dim=256)
        sample_text = TEXT_PRESETS[0][1]

        # 3 UMULIGE scenarier: må feile tekst-rekonstruksjon kraftig
        for sc_key in ("impossible_crt_non_coprime", "impossible_fft_lowpass", "impossible_float64_collapse"):
            r = run_joint_scenario(PRESETS[0].f_expr, img1, sample_text, scenario_key=sc_key, alt_image=img2)
            self.assertEqual(r.difficulty_class, "UMULIG")
            self.assertFalse(r.text_exact_after_fft, msg=f"{sc_key} skulle vært umulig!")
            self.assertGreater(r.text_error_count, 100, msg=f"{sc_key} hadde uventet få feil")
            if sc_key == "impossible_crt_non_coprime":
                self.assertGreater(r.impossible_equations_count, 150)

        # 3 VANSKELIGE scenarier: må gi delvis eller fullstendig rekonstruksjonsfeil
        for sc_key in ("hard_small_modulus", "hard_channel_noise", "hard_wrong_image"):
            r = run_joint_scenario(PRESETS[0].f_expr, img1, sample_text, scenario_key=sc_key, alt_image=img2)
            self.assertEqual(r.difficulty_class, "VANSKELIG")
            self.assertFalse(r.text_exact_after_fft, msg=f"{sc_key} skulle gitt feil!")
            self.assertGreater(r.text_error_count, 10)


if __name__ == "__main__":
    unittest.main()
