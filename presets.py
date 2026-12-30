"""Forhåndsdefinerte par av (f(x), g(x)) for lineærisering + FFT-utforskning."""

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class FunctionPairPreset:
    key: str
    title: str
    category: str
    f_expr: str
    g_expr: str
    expected_linear: str
    x_min: float
    x_max: float
    n_samples: int
    description: str


PRESETS: List[FunctionPairPreset] = [
    FunctionPairPreset(
        key="parabola",
        title="1. Kvadratisk parabel (grad 2)",
        category="Polynom",
        f_expr="2.0*x + 1.0 + 0.5*x**2",
        g_expr="-0.5*x**2",
        expected_linear="2.0*x + 1.0",
        x_min=-4.0,
        x_max=4.0,
        n_samples=256,
        description=(
            "Klassisk kvadratisk krumning: g(x) = -0.5x^2 fjerner hele andreordensleddet "
            "slik at f(x) + g(x) = 2x + 1 blir en eksakt rett linje."
        ),
    ),
    FunctionPairPreset(
        key="cubic",
        title="2. Kubisk polynom (grad 3)",
        category="Polynom",
        f_expr="1.5*x - 2.0 + 0.15*x**3 - 0.3*x**2",
        g_expr="-0.15*x**3 + 0.3*x**2",
        expected_linear="1.5*x - 2.0",
        x_min=-3.5,
        x_max=3.5,
        n_samples=256,
        description=(
            "Sammensatt andre- og tredjeordens ikke-linearitet. Andreordensdifferansen "
            "Delta^2 f er lineær, og fjerdeordensdifferansen Delta^4 f er null."
        ),
    ),
    FunctionPairPreset(
        key="sine_ramp",
        title="3. Sinus-bølge på lineær rampe",
        category="Harmonisk",
        f_expr="1.2*x + 0.5 + 1.8*sin(3.0*x)",
        g_expr="-1.8*sin(3.0*x)",
        expected_linear="1.2*x + 0.5",
        x_min=-3.0,
        x_max=3.0,
        n_samples=256,
        description=(
            "En sterk harmonisk komponent oppå en lineær trend. I FFT-domenet skiller "
            "g(x) ut den skarpe frekvenstoppen fra rampens 1/k-spekter."
        ),
    ),
    FunctionPairPreset(
        key="multi_harmonic",
        title="4. To-frekvens harmonisk bølge",
        category="Harmonisk",
        f_expr="0.8*x + 1.0 + 1.2*sin(2.0*x) - 0.7*cos(5.0*x)",
        g_expr="-1.2*sin(2.0*x) + 0.7*cos(5.0*x)",
        expected_linear="0.8*x + 1.0",
        x_min=-3.141592653589793,
        x_max=3.141592653589793,
        n_samples=256,
        description=(
            "To overtoner med ulike frekvenser og faser på [-pi, pi]. Både spektral "
            "topp-gjetter og OMP identifiserer begge leddene fra linearitetsgapet."
        ),
    ),
    FunctionPairPreset(
        key="exponential",
        title="5. Eksponentiell vekst + trend",
        category="Eksponentiell",
        f_expr="-1.0*x + 2.0 + 0.4*exp(0.6*x)",
        g_expr="-0.4*exp(0.6*x)",
        expected_linear="-1.0*x + 2.0",
        x_min=-3.0,
        x_max=3.5,
        n_samples=256,
        description=(
            "Eksponentiell vekst gir asymmetrisk krumning og bredt FFT-spekter. "
            "Ved å trekke ut 0.4*exp(0.6x) reduseres signalet til en enkel lineær rampe."
        ),
    ),
    FunctionPairPreset(
        key="lorentzian",
        title="6. Lorentz-topp (rasjonell)",
        category="Rasjonell",
        f_expr="0.9*x - 0.5 + 2.5/(1.0 + x**2)",
        g_expr="-2.5/(1.0 + x**2)",
        expected_linear="0.9*x - 0.5",
        x_min=-4.0,
        x_max=4.0,
        n_samples=256,
        description=(
            "En glatt, lokalisert topp 2.5/(1 + x^2) som skaper tydelig lokalt "
            "linearitetsgap rundt origo."
        ),
    ),
    FunctionPairPreset(
        key="log_quad_hybrid",
        title="7. Logaritmisk + kvadratisk",
        category="Hybrid",
        f_expr="1.4*x + 0.2 + 1.5*log(abs(x) + 1.0) - 0.25*x**2",
        g_expr="-1.5*log(abs(x) + 1.0) + 0.25*x**2",
        expected_linear="1.4*x + 0.2",
        x_min=-3.5,
        x_max=3.5,
        n_samples=256,
        description=(
            "Kombinerer ikke-polynomisk logaritme med kvadratisk ledd. Tester om "
            "gjettemotoren klarer å skille ulike funksjonsfamilier i samme gap."
        ),
    ),
    FunctionPairPreset(
        key="tanh_abs",
        title="8. Tanh + absoluttverdi (knekk)",
        category="Ikke-glatt / Hybrid",
        f_expr="1.1*x + 0.3 + 1.6*tanh(x) + 0.6*abs(x)",
        g_expr="-1.6*tanh(x) - 0.6*abs(x)",
        expected_linear="1.1*x + 0.3",
        x_min=-3.5,
        x_max=3.5,
        n_samples=256,
        description=(
            "Blander glatt metning (tanh) med en skarp knekk i x = 0 (|x|). "
            "Viser hvordan både symbolsk OMP og eksakt Delta^2-integrasjon håndterer knekker."
        ),
    ),
]


def get_preset_by_title(title: str) -> FunctionPairPreset:
    for preset in PRESETS:
        if preset.title == title:
            return preset
    return PRESETS[0]
