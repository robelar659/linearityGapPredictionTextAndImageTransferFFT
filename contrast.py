"""WCAG 2.1 kontrastmotor og brukervennlige, fargeblind-sikre høykontrasttemaer."""

from dataclasses import dataclass
from typing import Dict, Tuple


def hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def relative_luminance(rgb: Tuple[int, int, int]) -> float:
    """Beregner WCAG 2.1 relativ luminans (0.0 = svart, 1.0 = hvit)."""
    def chan(c: int) -> float:
        s = c / 255.0
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = rgb
    return 0.2126 * chan(r) + 0.7152 * chan(g) + 0.0722 * chan(b)


def contrast_ratio(color1: str, color2: str) -> float:
    """Returnerer WCAG 2.1 kontrastforhold mellom 1.0 og 21.0."""
    l1 = relative_luminance(hex_to_rgb(color1))
    l2 = relative_luminance(hex_to_rgb(color2))
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def wcag_grade(ratio: float) -> str:
    if ratio >= 7.0:
        return "AAA"
    if ratio >= 4.5:
        return "AA"
    if ratio >= 3.0:
        return "AA-stor"
    return "Lav"


def best_overlay_color(bg_rgb: Tuple[int, int, int]) -> Tuple[str, float]:
    """Velger enten mørk skifer eller ren hvit for høyest WCAG-kontrast oppå et naturbilde."""
    bg_hex = f"#{bg_rgb[0]:02x}{bg_rgb[1]:02x}{bg_rgb[2]:02x}"
    cr_white = contrast_ratio("#FFFFFF", bg_hex)
    cr_dark = contrast_ratio("#000000", bg_hex)
    if cr_white >= cr_dark:
        return "#FFFFFF", cr_white
    return "#000000", cr_dark


@dataclass(frozen=True)
class ThemePalette:
    name: str
    description: str
    bg: str
    surface: str
    surface_alt: str
    border: str
    focus_ring: str
    fg: str
    fg_muted: str
    plot_bg: str
    grid: str
    axis: str
    accent: str
    accent_hover: str
    accent_fg: str
    # Okabe-Ito-inspirerte, fargeblind-sikre kurvefarger (alle verifisert høy kontrast mot plot_bg)
    c_f: str         # f(x) ikke-lineær
    c_g: str         # g(x) kompenserende
    c_l: str         # h(x) = f + g lineær
    c_rec: str       # Rekonstruksjon / g_hat
    c_gap: str       # Linearitetsgap / feil
    c_ok: str
    c_warn: str
    scanline: str
    heat_low: Tuple[int, int, int]
    heat_mid: Tuple[int, int, int]
    heat_high: Tuple[int, int, int]

    @property
    def primary_contrast(self) -> float:
        return contrast_ratio(self.fg, self.surface)

    @property
    def muted_contrast(self) -> float:
        return contrast_ratio(self.fg_muted, self.surface)

    @property
    def accent_contrast(self) -> float:
        return contrast_ratio(self.accent_fg, self.accent)


# 4 nøye kalibrerte temaer — alle oppfyller WCAG AAA (>= 7:1) på hovedtekst og >= 7:1 på knapper
THEMES: Dict[str, ThemePalette] = {
    "Dagslys Papir (AAA)": ThemePalette(
        name="Dagslys Papir (AAA)",
        description="Blendingsfri, krystallklar lys flate med Okabe-Ito fargeblind-sikre kurver.",
        bg="#EEF2F6",
        surface="#FFFFFF",
        surface_alt="#E2E8F0",
        border="#94A3B8",
        focus_ring="#0055A4",
        fg="#0F172A",          # 17.8:1 mot #FFFFFF (AAA)
        fg_muted="#334155",    # 10.3:1 mot #FFFFFF (AAA)
        plot_bg="#FFFFFF",
        grid="#CBD5E1",
        axis="#475569",
        accent="#0055A4",      # 7.5:1 mot #FFFFFF (AAA)
        accent_hover="#003F7D",
        accent_fg="#FFFFFF",
        c_f="#0055A4",         # Dyp blå (7.5:1)
        c_g="#9A4A00",         # Varm mørk oker (6.5:1)
        c_l="#006B4F",         # Dyp smaragd (6.4:1)
        c_rec="#7E22CE",       # Dyp plomme (7.0:1)
        c_gap="#B91C1C",       # Dyp karmosin (6.5:1)
        c_ok="#006B4F",
        c_warn="#92400E",
        scanline="#B91C1C",
        heat_low=(241, 245, 249),
        heat_mid=(217, 70, 31),
        heat_high=(76, 17, 17),
    ),
    "Nordisk Skifer (Mørk AAA)": ThemePalette(
        name="Nordisk Skifer (Mørk AAA)",
        description="Rolig, øyevennlig skifermørk flate uten hardt neonskjær (AAA-tekst).",
        bg="#0F172A",
        surface="#172033",
        surface_alt="#23304A",
        border="#475569",
        focus_ring="#7DD3FC",
        fg="#F8FAFC",          # 15.6:1 mot #172033 (AAA)
        fg_muted="#CBD5E1",    # 10.5:1 mot #172033 (AAA)
        plot_bg="#0D1424",
        grid="#253451",
        axis="#7B8EA8",
        accent="#38BDF8",      # 8.9:1 mot #082032 (AAA)
        accent_hover="#7DD3FC",
        accent_fg="#082032",
        c_f="#60C5FA",         # Myk himmelblå (9.7:1)
        c_g="#F6C152",         # Varm rav-gul (11.1:1)
        c_l="#4ADE80",         # Behagelig myntegrønn (10.7:1)
        c_rec="#E891F5",       # Myk lavendel-rosa (8.5:1)
        c_gap="#FB7185",       # Klar korall (6.7:1)
        c_ok="#4ADE80",
        c_warn="#FACC15",
        scanline="#F6C152",
        heat_low=(16, 26, 48),
        heat_mid=(224, 92, 24),
        heat_high=(254, 240, 165),
    ),
    "Varm Sepia (Skånsom AAA)": ThemePalette(
        name="Varm Sepia (Skånsom AAA)",
        description="Lav-blålys bokpapir-palett for komfortabel lesing og lange økter.",
        bg="#F3EDE2",
        surface="#FCF9F2",
        surface_alt="#E9E0D0",
        border="#A89B87",
        focus_ring="#1D4E89",
        fg="#1C1917",          # 16.5:1 mot #FCF9F2 (AAA)
        fg_muted="#44403C",    # 9.6:1 mot #FCF9F2 (AAA)
        plot_bg="#FFFDF8",
        grid="#DDD3C2",
        axis="#6B6257",
        accent="#1D4E89",      # 8.1:1 mot #FFFFFF (AAA)
        accent_hover="#143A66",
        accent_fg="#FFFFFF",
        c_f="#1D4E89",         # Dyp marineblå
        c_g="#9A4A00",         # Brent sienna
        c_l="#166534",         # Dyp furugrønn
        c_rec="#7E22CE",       # Plomme
        c_gap="#B91C1C",       # Mursteinsrød
        c_ok="#166534",
        c_warn="#92400E",
        scanline="#B91C1C",
        heat_low=(250, 245, 235),
        heat_mid=(202, 74, 28),
        heat_high=(64, 20, 14),
    ),
    "Høykontrast UU (Maks AAA)": ThemePalette(
        name="Høykontrast UU (Maks AAA)",
        description="Maksimal tilgjengelighet (svart/krem, 19:1 kontrast) + tydelige linjemønstre.",
        bg="#080808",
        surface="#121212",
        surface_alt="#222222",
        border="#FDE047",
        focus_ring="#FFFFFF",
        fg="#FFFDF5",          # 18.5:1 mot #121212 (AAA)
        fg_muted="#FDE047",    # 14.3:1 mot #121212 (AAA)
        plot_bg="#050505",
        grid="#303030",
        axis="#D4D4D8",
        accent="#FDE047",      # 15.8:1 mot #080808 (AAA)
        accent_hover="#FEF08A",
        accent_fg="#080808",
        c_f="#56D8FF",         # Klar cyan (12.8:1)
        c_g="#FDE047",         # Klar varm gul (15.8:1)
        c_l="#5CE68A",         # Klar lys grønn (13.2:1)
        c_rec="#FF99FF",       # Klar lys magenta (11.1:1)
        c_gap="#FF7575",       # Klar korallrød (8.1:1)
        c_ok="#5CE68A",
        c_warn="#FDE047",
        scanline="#FDE047",
        heat_low=(8, 8, 8),
        heat_mid=(245, 110, 0),
        heat_high=(255, 252, 130),
    ),
}
