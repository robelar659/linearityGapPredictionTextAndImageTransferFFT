"""Hovedgrensesnitt (Tkinter) for FFT-lineærisering (+g(x)-g(x)) v8.

Fikser i v8:
- ScrollableFrame bruker grid() med Canvas(width=10, height=10) slik at rullefeltet (rullegardinen)
  ALLTID er synlig og aldri skvises ut på smale paneler.
- ALLE 7 faner OG venstre kontrollpanel har egen vertikal rullegardin.
- Alle nedtrekksmenyer (TCombobox) dimensjoneres automatisk etter lengste tekstalternativ (+ margin),
  og nedtrekkslistene får full WCAG AAA-kontrast og full bredde slik at INGEN tekst kuttes.
- Alle verktøylinjer bruker auto-brytende WrapBar.
"""

import math
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional, Sequence, Tuple

from contrast import THEMES, ThemePalette, wcag_grade
from gap_guesser import GuessReport, run_all_guessers
from image_engine import (
    HAS_PIL,
    ImageTestResult,
    LoadedImage,
    analyze_nature_image,
    discover_bundled_nature_images,
    load_image,
)
from joint_text_mode import (
    SCENARIOS,
    JointModeResult,
    get_scenario_by_label,
    run_joint_scenario,
)
from math_engine import (
    ExpressionError,
    LinearizationResult,
    analyze_linearization,
    evaluate_expression,
)
from plot_canvas import (
    BarComparisonPlot,
    HeatmapCanvas,
    MultiCurvePlot,
    NatureImagePreviewCanvas,
)
from presets import PRESETS, get_preset_by_title
from text_engine import TEXT_PRESETS, TextReconstructionResult, analyze_text_linearization


def fit_combobox_width(cmb: ttk.Combobox, values: Sequence[str], extra: int = 3, min_w: int = 6) -> None:
    """Setter Combobox-bredden slik at 100 % av lengste tekst i listen alltid er synlig."""
    vals = [str(v) for v in values]
    cmb.configure(values=vals)
    longest = max((len(v) for v in vals), default=min_w)
    cmb.configure(width=max(min_w, longest + extra))


class WrapBar(tk.Frame):
    """Auto-brytende verktøylinje: pakker kontrollgrupper til ny linje så ingenting faller utenfor."""

    def __init__(self, master: tk.Widget, bg: str, padx: int = 6, pady: int = 4, hgap: int = 8, vgap: int = 5):
        super().__init__(master, bg=bg, height=34)
        self._padx = padx
        self._pady = pady
        self._hgap = hgap
        self._vgap = vgap
        self._groups: List[tk.Frame] = []
        self._layout_pending = False
        self.pack_propagate(False)
        self.bind("<Configure>", self._schedule_relayout)

    def add_group(self) -> tk.Frame:
        grp = tk.Frame(self, bg=self.cget("bg"))
        self._groups.append(grp)
        return grp

    def set_bg(self, bg: str) -> None:
        self.configure(bg=bg)
        for grp in self._groups:
            grp.configure(bg=bg)
        self._schedule_relayout()

    def _schedule_relayout(self, _event=None) -> None:
        if not self._layout_pending:
            self._layout_pending = True
            self.after_idle(self.relayout)

    def relayout(self) -> None:
        self._layout_pending = False
        avail_w = self.winfo_width()
        if avail_w < 60:
            return
        x = self._padx
        y = self._pady
        row_h = 0
        max_x = max(120, avail_w - self._padx)

        for grp in self._groups:
            grp.update_idletasks()
            gw = grp.winfo_reqwidth()
            gh = grp.winfo_reqheight()
            if x > self._padx and (x + gw) > max_x:
                x = self._padx
                y += row_h + self._vgap
                row_h = 0
            grp.place(x=x, y=y)
            x += gw + self._hgap
            if gh > row_h:
                row_h = gh

        total_h = max(28, y + row_h + self._pady)
        if abs(int(self.cget("height")) - total_h) > 1:
            self.configure(height=total_h)


class ScrollableFrame(tk.Frame):
    """
    Skrollbar beholder med grid()-layout og Canvas(width=10, height=10):
    - Vertikal rullegardin (kolonne 1) reserveres ALLTID og kan aldri skvises ut!
    - Valgfri horisontal rullegardin (rad 1) kan også aktiveres.
    - Mushjul fungerer over alle barn-widgets uten å forstyrre egne tekstbokser/tabeller.
    """

    _instances: List["ScrollableFrame"] = []
    _wheel_bound: bool = False

    def __init__(
        self,
        master: tk.Widget,
        bg: str,
        horizontal: bool = False,
        fill_viewport_height: bool = False,
        **kwargs,
    ):
        super().__init__(master, bg=bg, **kwargs)
        self._horizontal = horizontal
        self._fill_viewport_height = fill_viewport_height

        self.columnconfigure(0, weight=1)
        self.columnconfigure(1, weight=0)
        self.rowconfigure(0, weight=1)
        self.rowconfigure(1, weight=0)

        # KRITISK: width=10, height=10 hindrer at Canvas krever 378 px og dytter bort scrollbaren!
        self.canvas = tk.Canvas(self, bg=bg, width=10, height=10, highlightthickness=0, borderwidth=0)
        self.vbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.vbar.set)

        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.vbar.grid(row=0, column=1, sticky="ns")

        self.hbar: Optional[ttk.Scrollbar] = None
        if horizontal:
            self.hbar = ttk.Scrollbar(self, orient="horizontal", command=self.canvas.xview)
            self.canvas.configure(xscrollcommand=self.hbar.set)
            self.hbar.grid(row=1, column=0, sticky="ew")

        self.inner = tk.Frame(self.canvas, bg=bg)
        self._win_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", self._update_scrollregion)
        self.canvas.bind("<Configure>", self._on_canvas_resize)

        ScrollableFrame._instances.append(self)
        if not ScrollableFrame._wheel_bound:
            root = self.winfo_toplevel()
            root.bind_all("<MouseWheel>", ScrollableFrame._dispatch_wheel, add="+")
            root.bind_all("<Button-4>", ScrollableFrame._dispatch_linux_up, add="+")
            root.bind_all("<Button-5>", ScrollableFrame._dispatch_linux_down, add="+")
            ScrollableFrame._wheel_bound = True

    def _update_scrollregion(self, _event=None) -> None:
        bbox = self.canvas.bbox("all")
        if bbox:
            self.canvas.configure(scrollregion=(bbox[0], bbox[1], bbox[2], bbox[3] + 20))

    def _on_canvas_resize(self, event: tk.Event) -> None:
        req_w = self.inner.winfo_reqwidth()
        target_w = max(event.width, req_w) if self._horizontal else event.width
        self.canvas.itemconfigure(self._win_id, width=target_w)
        if self._fill_viewport_height:
            req_h = self.inner.winfo_reqheight()
            if event.height > req_h:
                self.canvas.itemconfigure(self._win_id, height=event.height)
            else:
                self.canvas.itemconfigure(self._win_id, height=req_h)
        self._update_scrollregion()

    @classmethod
    def _find_target_under_pointer(cls, x_root: int, y_root: int) -> Optional["ScrollableFrame"]:
        if not cls._instances:
            return None
        try:
            widget = cls._instances[0].winfo_containing(x_root, y_root)
        except Exception:
            return None
        if isinstance(widget, (tk.Text, ttk.Treeview)):
            return None
        cur = widget
        while cur is not None:
            if isinstance(cur, ScrollableFrame):
                return cur
            parent_name = cur.winfo_parent()
            if not parent_name:
                break
            try:
                cur = cur._nametowidget(parent_name)
            except Exception:
                break
        return None

    @classmethod
    def _dispatch_wheel(cls, event: tk.Event) -> None:
        target = cls._find_target_under_pointer(event.x_root, event.y_root)
        if target is None:
            return
        step = int(-1 * (event.delta / 120)) if abs(event.delta) >= 120 else (-1 if event.delta > 0 else 1)
        target.canvas.yview_scroll(step, "units")

    @classmethod
    def _dispatch_linux_up(cls, event: tk.Event) -> None:
        target = cls._find_target_under_pointer(event.x_root, event.y_root)
        if target is not None:
            target.canvas.yview_scroll(-3, "units")

    @classmethod
    def _dispatch_linux_down(cls, event: tk.Event) -> None:
        target = cls._find_target_under_pointer(event.x_root, event.y_root)
        if target is not None:
            target.canvas.yview_scroll(3, "units")

    def set_bg(self, bg: str) -> None:
        self.configure(bg=bg)
        self.canvas.configure(bg=bg)
        self.inner.configure(bg=bg)


class FFTLinearizationApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("FFT-Lineæriseringslab v8 — Full synlighet, Rullegardiner & Umulige Tilfeller")

        sw = max(860, self.winfo_screenwidth())
        sh = max(620, self.winfo_screenheight())
        win_w = min(1400, sw - 40)
        win_h = min(860, sh - 80)
        pos_x = max(0, (sw - win_w) // 2)
        pos_y = max(0, (sh - win_h) // 2 - 12)
        self.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")
        self.minsize(min(840, sw - 40), min(560, sh - 80))

        self.palette: ThemePalette = THEMES["Dagslys Papir (AAA)"]
        self.font_scale: int = 0
        self.thick_lines: bool = False
        self.sidebar_visible: bool = True
        self.wrap_bars: List[WrapBar] = []
        self.scroll_frames: List[ScrollableFrame] = []
        self.current_result: Optional[LinearizationResult] = None
        self.current_reports: List[GuessReport] = []
        self.active_g_override: Optional[List[float]] = None

        self.bundled_images: List[Tuple[str, str]] = discover_bundled_nature_images()
        self.loaded_image_cache: Dict[str, LoadedImage] = {}
        self.current_image: Optional[LoadedImage] = None
        self.current_image_result: Optional[ImageTestResult] = None
        self.current_text_result: Optional[TextReconstructionResult] = None
        self.current_joint_result: Optional[JointModeResult] = None

        # Variabler (Formler)
        self.theme_var = tk.StringVar(value="Dagslys Papir (AAA)")
        self.large_font_var = tk.BooleanVar(value=False)
        self.thick_lines_var = tk.BooleanVar(value=False)
        self.preset_var = tk.StringVar(value=PRESETS[0].title)
        self.f_var = tk.StringVar(value=PRESETS[0].f_expr)
        self.g_var = tk.StringVar(value=PRESETS[0].g_expr)
        self.xmin_var = tk.StringVar(value=str(PRESETS[0].x_min))
        self.xmax_var = tk.StringVar(value=str(PRESETS[0].x_max))
        self.n_var = tk.StringVar(value=str(PRESETS[0].n_samples))
        self.alpha_var = tk.DoubleVar(value=1.0)
        self.ref_mode_var = tk.StringVar(value="least_squares")
        self.fft_log_var = tk.BooleanVar(value=False)
        self.selected_method_var = tk.StringVar(value="Auto (beste metode)")

        # Bilde-kontroller (Fane 5)
        self.img_choice_var = tk.StringVar(value=self.bundled_images[0][0] if self.bundled_images else "")
        self.img_orient_var = tk.StringVar(value="horizontal")
        self.img_pos_var = tk.DoubleVar(value=52.0)
        self.img_chan_var = tk.StringVar(value="Y")
        self.img_method_var = tk.StringVar(value="Eksakt Delta^2-integrator")

        # Tekst-kontroller (Fane 6)
        self.txt_preset_var = tk.StringVar(value=TEXT_PRESETS[0][0])
        self.txt_g_mode_var = tk.StringVar(value="Eksakt Delta^2-integrator")
        self.txt_g_expr_var = tk.StringVar(value=TEXT_PRESETS[0][2])
        self.txt_enc_var = tk.StringVar(value="utf8_bytes")
        self.txt_quant_var = tk.BooleanVar(value=False)
        self.txt_decode_mode_var = tk.StringVar(value="matching")

        # Modus 7: f(x) + bilde -> g(x) = tekst
        self.jm_preset_var = tk.StringVar(value=PRESETS[0].title)
        self.jm_f_var = tk.StringVar(value=PRESETS[0].f_expr)
        self.jm_img_var = tk.StringVar(value=self.bundled_images[0][0] if self.bundled_images else "")
        self.jm_scenario_var = tk.StringVar(value=SCENARIOS[0].label)
        self.jm_blend_var = tk.DoubleVar(value=0.0)
        self.jm_text_preset_var = tk.StringVar(value=TEXT_PRESETS[0][0])

        self.style = ttk.Style(self)
        self._build_layout()
        self._apply_theme()
        self._load_preset(PRESETS[0].title, auto_run=True)
        if self.bundled_images:
            self._load_nature_image_by_title(self.bundled_images[0][0])
        self._load_text_preset(TEXT_PRESETS[0][0])
        self._init_joint_mode_defaults()
        self.after(70, self._relayout_all_wrapbars)

    def _make_scrolled_text(self, parent: tk.Widget, height: int = 8) -> Tuple[tk.Frame, tk.Text]:
        wrap = tk.Frame(parent, highlightthickness=1)
        wrap.columnconfigure(0, weight=1)
        wrap.columnconfigure(1, weight=0)
        wrap.rowconfigure(0, weight=1)
        txt = tk.Text(wrap, height=height, width=20, wrap="word", relief="flat", padx=9, pady=7)
        sb = ttk.Scrollbar(wrap, orient="vertical", command=txt.yview)
        txt.configure(yscrollcommand=sb.set)
        txt.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")
        return wrap, txt

    def _make_wrapbar(self, parent: tk.Widget, bg: str) -> WrapBar:
        bar = WrapBar(parent, bg=bg)
        bar.pack(fill="x")
        self.wrap_bars.append(bar)
        return bar

    def _make_scrollable(self, parent: tk.Widget, horizontal: bool = False) -> ScrollableFrame:
        sf = ScrollableFrame(parent, bg=self.palette.bg, horizontal=horizontal)
        self.scroll_frames.append(sf)
        return sf

    def _relayout_all_wrapbars(self) -> None:
        for bar in self.wrap_bars:
            bar.relayout()
        for sf in self.scroll_frames:
            sf._update_scrollregion()

    # -----------------------------------------------------------------------
    # Hovedlayout
    # -----------------------------------------------------------------------
    def _build_layout(self) -> None:
        self.header_frame = tk.Frame(self, padx=8, pady=5, highlightthickness=1)
        self.header_frame.pack(side="top", fill="x")

        self.hdr_bar = self._make_wrapbar(self.header_frame, bg=self.palette.surface)

        g_t = self.hdr_bar.add_group()
        self.btn_toggle_sidebar = tk.Button(g_t, text="◀ Skjul panel", command=self._toggle_sidebar)
        self.btn_toggle_sidebar.pack(side="left", padx=(0, 8))
        self.lbl_app_title = tk.Label(g_t, text="FFT-Lineæriseringslab: f(x) = (f(x) + g(x)) - g(x)")
        self.lbl_app_title.pack(side="left")

        g_th = self.hdr_bar.add_group()
        self.lbl_theme = tk.Label(g_th, text="Kontrasttema:")
        self.lbl_theme.pack(side="left", padx=(0, 4))
        self.cmb_theme = ttk.Combobox(g_th, textvariable=self.theme_var, state="readonly")
        fit_combobox_width(self.cmb_theme, list(THEMES.keys()), extra=3)
        self.cmb_theme.pack(side="left")
        self.cmb_theme.bind("<<ComboboxSelected>>", lambda _e: self._on_theme_change())

        g_chk = self.hdr_bar.add_group()
        self.chk_large_font = tk.Checkbutton(g_chk, text="Stor tekst", variable=self.large_font_var, command=self._on_theme_change)
        self.chk_large_font.pack(side="left", padx=(0, 6))
        self.chk_thick = tk.Checkbutton(g_chk, text="Tykke linjer", variable=self.thick_lines_var, command=self._on_theme_change)
        self.chk_thick.pack(side="left")

        g_badge = self.hdr_bar.add_group()
        self.lbl_wcag_badge = tk.Label(g_badge, text="", padx=7, pady=2, relief="solid", bd=1)
        self.lbl_wcag_badge.pack(side="left")

        self.body_paned = tk.PanedWindow(self, orient="horizontal", sashwidth=6, sashrelief="flat", bd=0)
        self.body_paned.pack(side="top", fill="both", expand=True, padx=6, pady=(5, 6))

        # Venstre kontrollpanel — bred nok til full preset-tekst + 16px synlig vertikal rullegardin!
        self.sidebar_wrap = tk.Frame(self.body_paned, width=348)
        self.sidebar = self._make_scrollable(self.sidebar_wrap, horizontal=False)
        self.sidebar.pack(fill="both", expand=True)
        self.sidebar.canvas.bind("<Configure>", self._on_sidebar_resize, add="+")
        self._build_sidebar(self.sidebar.inner)
        self.body_paned.add(self.sidebar_wrap, minsize=260, width=348)

        self.main_area = tk.Frame(self.body_paned)
        self.body_paned.add(self.main_area, minsize=480)

        self._build_kpi_bar(self.main_area)
        self._build_notebook(self.main_area)

    def _toggle_sidebar(self) -> None:
        if self.sidebar_visible:
            self.body_paned.forget(self.sidebar_wrap)
            self.sidebar_visible = False
            self.btn_toggle_sidebar.configure(text="▶ Vis panel")
        else:
            self.body_paned.add(self.sidebar_wrap, before=self.main_area, minsize=260, width=348)
            self.sidebar_visible = True
            self.btn_toggle_sidebar.configure(text="◀ Skjul panel")
        self.after(40, self._relayout_all_wrapbars)

    def _on_sidebar_resize(self, event: tk.Event) -> None:
        wrap_w = max(170, event.width - 34)
        for lbl in self.side_muted_labels:
            if int(lbl.cget("wraplength") or 0) > 0:
                lbl.configure(wraplength=wrap_w)

    def _build_sidebar(self, parent: tk.Frame) -> None:
        self.side_cards: List[tk.Frame] = []
        self.side_labels: List[tk.Label] = []
        self.side_muted_labels: List[tk.Label] = []
        self.side_entries: List[tk.Entry] = []
        self.side_buttons: List[tk.Button] = []
        self.accent_buttons: List[tk.Button] = []
        self.side_radios: List[tk.Radiobutton] = []

        def make_card(title: str) -> tk.Frame:
            card = tk.Frame(parent, padx=8, pady=7, highlightthickness=1)
            card.pack(fill="x", padx=4, pady=4)
            lbl = tk.Label(card, text=title, anchor="w")
            lbl.pack(fill="x", pady=(0, 4))
            self.side_cards.append(card)
            self.side_labels.append(lbl)
            return card

        c1 = make_card("1. Par av (f(x), g(x))")
        self.cmb_preset = ttk.Combobox(c1, textvariable=self.preset_var, state="readonly")
        fit_combobox_width(self.cmb_preset, [p.title for p in PRESETS], extra=2)
        self.cmb_preset.pack(fill="x", pady=(0, 4))
        self.cmb_preset.bind("<<ComboboxSelected>>", lambda _e: self._load_preset(self.preset_var.get(), auto_run=True))
        self.lbl_preset_desc = tk.Label(c1, text="", justify="left", wraplength=290, anchor="w")
        self.lbl_preset_desc.pack(fill="x")
        self.side_muted_labels.append(self.lbl_preset_desc)

        c2 = make_card("2. Formler & domene")
        l_f = tk.Label(c2, text="Ikke-lineær formel f(x):", anchor="w")
        l_f.pack(fill="x")
        self.side_muted_labels.append(l_f)
        self.ent_f = tk.Entry(c2, textvariable=self.f_var)
        self.ent_f.pack(fill="x", pady=(2, 5))
        self.side_entries.append(self.ent_f)

        l_g = tk.Label(c2, text="Kompenserende g(x) (f + g lineær):", anchor="w")
        l_g.pack(fill="x")
        self.side_muted_labels.append(l_g)
        self.ent_g = tk.Entry(c2, textvariable=self.g_var)
        self.ent_g.pack(fill="x", pady=(2, 3))
        self.side_entries.append(self.ent_g)

        self.lbl_override_status = tk.Label(c2, text="", justify="left", wraplength=290, anchor="w")
        self.lbl_override_status.pack(fill="x", pady=(0, 3))
        self.side_muted_labels.append(self.lbl_override_status)

        grid_row = tk.Frame(c2)
        grid_row.pack(fill="x", pady=(2, 4))
        self.side_cards.append(grid_row)
        for lbl_txt, var, col_idx in [("x_min", self.xmin_var, 0), ("x_max", self.xmax_var, 1), ("N (2^k)", self.n_var, 2)]:
            sub = tk.Frame(grid_row)
            sub.grid(row=0, column=col_idx, sticky="ew", padx=2)
            grid_row.columnconfigure(col_idx, weight=1)
            self.side_cards.append(sub)
            lt = tk.Label(sub, text=lbl_txt, anchor="w")
            lt.pack(fill="x")
            self.side_muted_labels.append(lt)
            if lbl_txt.startswith("N"):
                cmb_n = ttk.Combobox(sub, textvariable=var, state="readonly")
                fit_combobox_width(cmb_n, ["64", "128", "256", "512", "1024"], extra=2, min_w=6)
                cmb_n.pack(fill="x")
            else:
                ent = tk.Entry(sub, textvariable=var, width=8)
                ent.pack(fill="x")
                self.side_entries.append(ent)

        btn_run = tk.Button(c2, text="Beregn +g(x)-g(x) og FFT", command=self._run_from_entries)
        btn_run.pack(fill="x", pady=(5, 3))
        self.accent_buttons.append(btn_run)

        btn_zero = tk.Button(c2, text="Sett g(x) = 0 (rå ikke-linearitet)", command=self._clear_g_and_run)
        btn_zero.pack(fill="x")
        self.side_buttons.append(btn_zero)

        c3 = make_card("3. Lineariseringsfaktor alpha")
        self.lbl_alpha_val = tk.Label(c3, text="alpha = 1.00", anchor="w")
        self.lbl_alpha_val.pack(fill="x")
        self.side_muted_labels.append(self.lbl_alpha_val)
        self.scl_alpha = tk.Scale(
            c3, from_=0.0, to=1.5, resolution=0.05, orient="horizontal",
            variable=self.alpha_var, command=lambda _v: self._on_alpha_change(),
            showvalue=False, sliderrelief="raised", bd=1, width=14, sliderlength=24,
        )
        self.scl_alpha.pack(fill="x", pady=(3, 2))
        hint_a = tk.Label(c3, text="Dra 0 -> 1 for å rette ut kurven med 0 FFT-feil.", justify="left", wraplength=290, anchor="w")
        hint_a.pack(fill="x")
        self.side_muted_labels.append(hint_a)

        c4 = make_card("4. Linearitetsgap-definisjon")
        for text_lbl, val in [
            ("Minste kvadraters linje", "least_squares"),
            ("Sekantlinje (endepunkter)", "secant"),
            ("Proporsjonalitet L(x) = a*x", "origin"),
        ]:
            rb = tk.Radiobutton(c4, text=text_lbl, variable=self.ref_mode_var, value=val, anchor="w", command=self._run_analysis)
            rb.pack(fill="x", pady=1)
            self.side_radios.append(rb)

        c5 = make_card("5. Snarveier til alle moduser")
        btn_guess = tk.Button(c5, text="Fane 3: Gjett g(x) fra gapet", command=self._run_guesser_and_switch)
        btn_guess.pack(fill="x", pady=(2, 3))
        self.accent_buttons.append(btn_guess)

        btn_apply = tk.Button(c5, text="Bruk beste g_hat(x) i FFT", command=self._apply_selected_guess)
        btn_apply.pack(fill="x", pady=(1, 3))
        self.side_buttons.append(btn_apply)

        btn_img_tab = tk.Button(c5, text="Fane 5: Naturbilder", command=lambda: self.notebook.select(self.tab_nature))
        btn_img_tab.pack(fill="x", pady=(1, 3))
        self.side_buttons.append(btn_img_tab)

        btn_txt_tab = tk.Button(c5, text="Fane 6: Tekst-rekonstruksjon", command=lambda: self.notebook.select(self.tab_text))
        btn_txt_tab.pack(fill="x", pady=(1, 3))
        self.side_buttons.append(btn_txt_tab)

        btn_joint_tab = tk.Button(c5, text="Modus 7: f(x)+Bilde -> g(x)=Tekst", command=lambda: self.notebook.select(self.tab_joint))
        btn_joint_tab.pack(fill="x", pady=(1, 2))
        self.accent_buttons.append(btn_joint_tab)

    def _build_kpi_bar(self, parent: tk.Frame) -> None:
        self.kpi_frame = tk.Frame(parent)
        self.kpi_frame.pack(side="top", fill="x", pady=(0, 5))
        self.kpi_cards: List[tk.Frame] = []
        self.kpi_titles: List[tk.Label] = []
        self.kpi_values: Dict[str, tk.Label] = {}
        specs = [
            ("r2", "Lineæritet R²"),
            ("gap", "Gap RMS"),
            ("fft_err", "Maks FFT-feil"),
            ("ifft_err", "Maks IFFT-feil"),
            ("crt", "NTT/CRT-feil"),
        ]
        for idx, (key, title) in enumerate(specs):
            card = tk.Frame(self.kpi_frame, padx=6, pady=4, highlightthickness=1)
            card.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 4, 0))
            self.kpi_frame.columnconfigure(idx, weight=1, uniform="kpi")
            t_lbl = tk.Label(card, text=title, anchor="w")
            t_lbl.pack(fill="x")
            v_lbl = tk.Label(card, text="—", anchor="w")
            v_lbl.pack(fill="x", pady=(1, 0))
            self.kpi_cards.append(card)
            self.kpi_titles.append(t_lbl)
            self.kpi_values[key] = v_lbl

    def _build_notebook(self, parent: tk.Frame) -> None:
        self.notebook = ttk.Notebook(parent)
        self.notebook.pack(side="top", fill="both", expand=True)
        self.text_wraps: List[tk.Frame] = []

        # Fane 1: Tidsdomene (med egen vertikal rullegardin!)
        self.tab_time = tk.Frame(self.notebook)
        self.notebook.add(self.tab_time, text=" 1. Tid ")
        self.time_scroll = self._make_scrollable(self.tab_time)
        self.time_scroll.pack(fill="both", expand=True, padx=4, pady=4)
        self.plot_time_main = MultiCurvePlot(self.time_scroll.inner, self.palette, height=310)
        self.plot_time_main.pack(fill="x", padx=4, pady=(4, 4))
        self.plot_time_gap = MultiCurvePlot(self.time_scroll.inner, self.palette, height=250)
        self.plot_time_gap.pack(fill="x", padx=4, pady=(4, 8))

        # Fane 2: FFT & CRT (med WrapBar + vertikal rullegardin!)
        self.tab_fft = tk.Frame(self.notebook)
        self.notebook.add(self.tab_fft, text=" 2. FFT/CRT ")
        self.fft_bar = self._make_wrapbar(self.tab_fft, bg=self.palette.bg)
        gf1 = self.fft_bar.add_group()
        self.chk_fft_log = tk.Checkbutton(gf1, text="Logaritmisk skala (dB)", variable=self.fft_log_var, command=self._update_fft_plots)
        self.chk_fft_log.pack(side="left")
        gf2 = self.fft_bar.add_group()
        self.lbl_fft_info = tk.Label(gf2, text="")
        self.lbl_fft_info.pack(side="left")

        self.fft_scroll = self._make_scrollable(self.tab_fft)
        self.fft_scroll.pack(fill="both", expand=True, padx=4, pady=(2, 4))
        self.plot_fft_mag = MultiCurvePlot(self.fft_scroll.inner, self.palette, height=290)
        self.plot_fft_mag.pack(fill="x", padx=4, pady=(4, 4))
        self.plot_fft_err = MultiCurvePlot(self.fft_scroll.inner, self.palette, height=195)
        self.plot_fft_err.pack(fill="x", padx=4, pady=(4, 4))
        crt_wrap, self.crt_box = self._make_scrolled_text(self.fft_scroll.inner, height=5)
        crt_wrap.pack(fill="x", padx=4, pady=(4, 8))
        self.text_wraps.append(crt_wrap)

        # Fane 3: Gjett g(x) (WrapBar + vertikal rullegardin!)
        self.tab_guess = tk.Frame(self.notebook)
        self.notebook.add(self.tab_guess, text=" 3. Gjett g ")
        self.guess_bar = self._make_wrapbar(self.tab_guess, bg=self.palette.bg)
        gg1 = self.guess_bar.add_group()
        self.lbl_g_sel = tk.Label(gg1, text="Metode:")
        self.lbl_g_sel.pack(side="left", padx=(0, 4))
        self.cmb_guess_method = ttk.Combobox(gg1, textvariable=self.selected_method_var, state="readonly")
        fit_combobox_width(
            self.cmb_guess_method,
            [
                "Auto (beste metode)",
                "OMP Symbolsk Ordbok (mod L)",
                "Spektral FFT-topp-gjetter",
                "Polynom- & krumningsgjetter",
                "Eksakt Delta^2-integrator",
            ],
            extra=3,
        )
        self.cmb_guess_method.pack(side="left")
        self.cmb_guess_method.bind("<<ComboboxSelected>>", lambda _e: self._update_guess_views())
        gg2 = self.guess_bar.add_group()
        self.btn_tab_guess_apply = tk.Button(gg2, text="Bruk valgt g_hat(x) i FFT", command=self._apply_selected_guess)
        self.btn_tab_guess_apply.pack(side="left", padx=(0, 6))
        self.btn_tab_guess_rerun = tk.Button(gg2, text="Kjør på nytt", command=self._run_guesser)
        self.btn_tab_guess_rerun.pack(side="left")

        self.guess_scroll = self._make_scrollable(self.tab_guess)
        self.guess_scroll.pack(fill="both", expand=True, padx=4, pady=(2, 4))
        self.g_mid = tk.Frame(self.guess_scroll.inner)
        self.g_mid.pack(fill="x", padx=4, pady=4)
        self.g_mid.columnconfigure(0, weight=3, uniform="gmid")
        self.g_mid.columnconfigure(1, weight=2, uniform="gmid")
        self.plot_guess_curve = MultiCurvePlot(self.g_mid, self.palette, height=290)
        self.plot_guess_curve.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        self.plot_guess_bars = BarComparisonPlot(self.g_mid, self.palette, height=290)
        self.plot_guess_bars.grid(row=0, column=1, sticky="nsew", padx=(4, 0))
        glog_wrap, self.guess_log = self._make_scrolled_text(self.guess_scroll.inner, height=10)
        glog_wrap.pack(fill="x", padx=4, pady=(4, 8))
        self.text_wraps.append(glog_wrap)

        # Fane 4: 2D Gap & Alle 8 par (vertikal rullegardin + X/Y-rullefelt på tabellen)
        self.tab_matrix = tk.Frame(self.notebook)
        self.notebook.add(self.tab_matrix, text=" 4. 2D & Par ")
        self.matrix_scroll = self._make_scrollable(self.tab_matrix)
        self.matrix_scroll.pack(fill="both", expand=True, padx=4, pady=4)

        self.heat_row = tk.Frame(self.matrix_scroll.inner)
        self.heat_row.pack(fill="x", padx=4, pady=(4, 4))
        self.heat_row.columnconfigure(0, weight=1, uniform="hm")
        self.heat_row.columnconfigure(1, weight=1, uniform="hm")
        self.heat_before = HeatmapCanvas(self.heat_row, self.palette, height=280)
        self.heat_before.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        self.heat_after = HeatmapCanvas(self.heat_row, self.palette, height=280)
        self.heat_after.grid(row=0, column=1, sticky="nsew", padx=(4, 0))

        self.bench_bar = self._make_wrapbar(self.matrix_scroll.inner, bg=self.palette.bg)
        gb1 = self.bench_bar.add_group()
        self.lbl_bench = tk.Label(gb1, text="Alle 8 par (dobbeltklikk rad for å laste):")
        self.lbl_bench.pack(side="left")
        gb2 = self.bench_bar.add_group()
        self.btn_run_bench = tk.Button(gb2, text="Kjør g(x)-gjetting på alle 8 par", command=self._run_all_presets_benchmark)
        self.btn_run_bench.pack(side="left")

        self.tree_frame = tk.Frame(self.matrix_scroll.inner)
        self.tree_frame.pack(fill="x", padx=4, pady=(2, 8))
        cols = ("pair", "f_expr", "g_true", "g_guess", "reduction", "fft_err")
        self.bench_tree = ttk.Treeview(self.tree_frame, columns=cols, show="headings", height=8)
        for c_key, (h_txt, width) in {
            "pair": ("Par", 230),
            "f_expr": ("f(x)", 300),
            "g_true": ("Fasit g(x)", 240),
            "g_guess": ("Beste gjettede g_hat(x)", 260),
            "reduction": ("Gap-reduksjon", 110),
            "fft_err": ("FFT-feil", 95),
        }.items():
            self.bench_tree.heading(c_key, text=h_txt)
            self.bench_tree.column(c_key, width=width, minwidth=90, stretch=False, anchor="w")
        ty_scroll = ttk.Scrollbar(self.tree_frame, orient="vertical", command=self.bench_tree.yview)
        tx_scroll = ttk.Scrollbar(self.tree_frame, orient="horizontal", command=self.bench_tree.xview)
        self.bench_tree.configure(yscrollcommand=ty_scroll.set, xscrollcommand=tx_scroll.set)
        self.bench_tree.grid(row=0, column=0, sticky="nsew")
        ty_scroll.grid(row=0, column=1, sticky="ns")
        tx_scroll.grid(row=1, column=0, sticky="ew")
        self.tree_frame.columnconfigure(0, weight=1)
        self.tree_frame.rowconfigure(0, weight=1)
        self.bench_tree.bind("<Double-1>", self._on_bench_double_click)
        for preset in PRESETS:
            self.bench_tree.insert("", "end", iid=preset.key, values=(preset.title, preset.f_expr, preset.g_expr, "(trykk 'Kjør ...')", "—", "—"))

        # Fane 5: Naturbilder
        self.tab_nature = tk.Frame(self.notebook)
        self.notebook.add(self.tab_nature, text=" 5. Natur ")
        self._build_nature_tab(self.tab_nature)

        # Fane 6: Tekst & g(x)
        self.tab_text = tk.Frame(self.notebook)
        self.notebook.add(self.tab_text, text=" 6. Tekst ")
        self._build_text_tab(self.tab_text)

        # Fane 7: Modus f(x) + Bilde -> g(x) = Tekst
        self.tab_joint = tk.Frame(self.notebook)
        self.notebook.add(self.tab_joint, text=" 7. f+Bilde→T ")
        self._build_joint_tab(self.tab_joint)

        self.notebook.bind("<<NotebookTabChanged>>", lambda _e: self.after(30, self._relayout_all_wrapbars))

    # -----------------------------------------------------------------------
    # Fane 5: Naturbilder
    # -----------------------------------------------------------------------
    def _build_nature_tab(self, parent: tk.Frame) -> None:
        self.nat_bar = self._make_wrapbar(parent, bg=self.palette.bg)

        g1 = self.nat_bar.add_group()
        self.lbl_nat_img = tk.Label(g1, text="Bilde:")
        self.lbl_nat_img.pack(side="left", padx=(0, 4))
        self.cmb_nat_img = ttk.Combobox(g1, textvariable=self.img_choice_var, state="readonly")
        fit_combobox_width(self.cmb_nat_img, [t for t, _p in self.bundled_images], extra=3)
        self.cmb_nat_img.pack(side="left")
        self.cmb_nat_img.bind("<<ComboboxSelected>>", lambda _e: self._load_nature_image_by_title(self.img_choice_var.get()))

        g2 = self.nat_bar.add_group()
        self.btn_load_custom_img = tk.Button(g2, text="Åpne eget bilde...", command=self._browse_custom_image)
        self.btn_load_custom_img.pack(side="left")

        g3 = self.nat_bar.add_group()
        self.lbl_nat_chan = tk.Label(g3, text="Kanal:")
        self.lbl_nat_chan.pack(side="left", padx=(0, 3))
        self.cmb_nat_chan = ttk.Combobox(g3, textvariable=self.img_chan_var, state="readonly")
        fit_combobox_width(self.cmb_nat_chan, ["Y", "R", "G", "B"], extra=2, min_w=4)
        self.cmb_nat_chan.pack(side="left")
        self.cmb_nat_chan.bind("<<ComboboxSelected>>", lambda _e: self._run_nature_analysis())

        g4 = self.nat_bar.add_group()
        self.lbl_nat_met = tk.Label(g4, text="g(x)-metode:")
        self.lbl_nat_met.pack(side="left", padx=(0, 3))
        nat_methods = [
            "Eksakt Delta^2-integrator",
            "OMP Symbolsk Ordbok (mod L)",
            "Spektral FFT-topp-gjetter",
            "Polynom- & krumningsgjetter",
        ]
        self.cmb_nat_method = ttk.Combobox(g4, textvariable=self.img_method_var, state="readonly")
        fit_combobox_width(self.cmb_nat_method, nat_methods, extra=3)
        self.cmb_nat_method.pack(side="left")
        self.cmb_nat_method.bind("<<ComboboxSelected>>", lambda _e: self._run_nature_analysis())

        g5 = self.nat_bar.add_group()
        self.lbl_nat_dir = tk.Label(g5, text="Profil:")
        self.lbl_nat_dir.pack(side="left", padx=(0, 4))
        self.nat_radios: List[tk.Radiobutton] = []
        for lbl_txt, val in [("Horisontal", "horizontal"), ("Vertikal", "vertical"), ("Snitt H", "avg_horizontal"), ("Snitt V", "avg_vertical")]:
            rb = tk.Radiobutton(g5, text=lbl_txt, variable=self.img_orient_var, value=val, command=self._run_nature_analysis)
            rb.pack(side="left", padx=(0, 4))
            self.nat_radios.append(rb)

        g6 = self.nat_bar.add_group()
        self.lbl_nat_pos = tk.Label(g6, text="Skannelinje: 52%")
        self.lbl_nat_pos.pack(side="left", padx=(0, 4))
        self.scl_nat_pos = tk.Scale(
            g6, from_=0, to=100, resolution=2, orient="horizontal",
            variable=self.img_pos_var, length=130, showvalue=False,
            sliderrelief="raised", bd=1, width=14, sliderlength=20,
            command=lambda _v: self._on_nature_slider(),
        )
        self.scl_nat_pos.pack(side="left")

        self.nat_scroll = self._make_scrollable(parent)
        self.nat_scroll.pack(fill="both", expand=True, padx=4, pady=(2, 4))
        grid = self.nat_scroll.inner
        grid.columnconfigure(0, weight=1, uniform="nat2")
        grid.columnconfigure(1, weight=1, uniform="nat2")

        self.nat_preview = NatureImagePreviewCanvas(grid, self.palette, height=265)
        self.nat_preview.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        nat_txt_wrap, self.nat_summary_box = self._make_scrolled_text(grid, height=13)
        nat_txt_wrap.grid(row=0, column=1, sticky="nsew", padx=4, pady=4)
        self.text_wraps.append(nat_txt_wrap)

        self.plot_nat_profile = MultiCurvePlot(grid, self.palette, height=285)
        self.plot_nat_profile.grid(row=1, column=0, sticky="nsew", padx=4, pady=4)
        self.plot_nat_fft = MultiCurvePlot(grid, self.palette, height=285)
        self.plot_nat_fft.grid(row=1, column=1, sticky="nsew", padx=4, pady=4)

        self.nat_2d_lin = HeatmapCanvas(grid, self.palette, height=260)
        self.nat_2d_lin.grid(row=2, column=0, sticky="nsew", padx=4, pady=(4, 8))
        self.nat_2d_g = HeatmapCanvas(grid, self.palette, height=260)
        self.nat_2d_g.grid(row=2, column=1, sticky="nsew", padx=4, pady=(4, 8))

    # -----------------------------------------------------------------------
    # Fane 6: Tekst & g(x)
    # -----------------------------------------------------------------------
    def _build_text_tab(self, parent: tk.Frame) -> None:
        self.txt_bar = self._make_wrapbar(parent, bg=self.palette.bg)

        g1 = self.txt_bar.add_group()
        self.lbl_txt_pre = tk.Label(g1, text="Tekstmal:")
        self.lbl_txt_pre.pack(side="left", padx=(0, 4))
        self.cmb_txt_preset = ttk.Combobox(g1, textvariable=self.txt_preset_var, state="readonly")
        fit_combobox_width(self.cmb_txt_preset, [t[0] for t in TEXT_PRESETS], extra=3)
        self.cmb_txt_preset.pack(side="left")
        self.cmb_txt_preset.bind("<<ComboboxSelected>>", lambda _e: self._load_text_preset(self.txt_preset_var.get()))

        g2 = self.txt_bar.add_group()
        self.lbl_txt_mode = tk.Label(g2, text="g(x)-kilde:")
        self.lbl_txt_mode.pack(side="left", padx=(0, 4))
        txt_modes = [
            "Eksakt Delta^2-integrator",
            "Egen formel g(x) (felt under)",
            "OMP Symbolsk Ordbok (mod L)",
            "Spektral FFT-topp-gjetter",
            "Polynom- & krumningsgjetter",
        ]
        self.cmb_txt_mode = ttk.Combobox(g2, textvariable=self.txt_g_mode_var, state="readonly")
        fit_combobox_width(self.cmb_txt_mode, txt_modes, extra=3)
        self.cmb_txt_mode.pack(side="left")
        self.cmb_txt_mode.bind("<<ComboboxSelected>>", lambda _e: self._run_text_analysis())

        g3 = self.txt_bar.add_group()
        self.lbl_txt_g = tk.Label(g3, text="Formel g(x):")
        self.lbl_txt_g.pack(side="left", padx=(0, 4))
        self.ent_txt_g = tk.Entry(g3, textvariable=self.txt_g_expr_var, width=36)
        self.ent_txt_g.pack(side="left")

        g4 = self.txt_bar.add_group()
        self.lbl_txt_enc = tk.Label(g4, text="Koding:")
        self.lbl_txt_enc.pack(side="left", padx=(0, 3))
        self.txt_radios: List[tk.Radiobutton] = []
        for lbl_txt, val in [("UTF-8", "utf8_bytes"), ("Unicode", "codepoints")]:
            rb = tk.Radiobutton(g4, text=lbl_txt, variable=self.txt_enc_var, value=val, command=self._run_text_analysis)
            rb.pack(side="left", padx=(0, 4))
            self.txt_radios.append(rb)
        self.chk_txt_quant = tk.Checkbutton(g4, text="Heltall-g", variable=self.txt_quant_var, command=self._run_text_analysis)
        self.chk_txt_quant.pack(side="left", padx=(4, 0))

        g5 = self.txt_bar.add_group()
        self.lbl_txt_dec = tk.Label(g5, text="Dekoding:")
        self.lbl_txt_dec.pack(side="left", padx=(0, 3))
        for lbl_txt, val in [("Riktig -g", "matching"), ("Støy -g", "perturbed"), ("Uten -g", "zero_g")]:
            rb = tk.Radiobutton(g5, text=lbl_txt, variable=self.txt_decode_mode_var, value=val, command=self._run_text_analysis)
            rb.pack(side="left", padx=(0, 4))
            self.txt_radios.append(rb)

        g6 = self.txt_bar.add_group()
        self.btn_run_text = tk.Button(g6, text="Kjør +g(x)-g(x) & rekonstruer", command=self._run_text_analysis)
        self.btn_run_text.pack(side="left")

        self.txt_scroll = self._make_scrollable(parent)
        self.txt_scroll.pack(fill="both", expand=True, padx=4, pady=(2, 4))
        tgrid = self.txt_scroll.inner
        tgrid.columnconfigure(0, weight=1, uniform="txt2")
        tgrid.columnconfigure(1, weight=1, uniform="txt2")

        self.txt_card_in = tk.Frame(tgrid, padx=8, pady=6, highlightthickness=1)
        self.txt_card_in.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        self.lbl_txt_in_hdr = tk.Label(self.txt_card_in, text="Original tekst f(x) (rediger fritt):", anchor="w")
        self.lbl_txt_in_hdr.pack(fill="x", pady=(0, 4))
        in_wrap, self.txt_input_box = self._make_scrolled_text(self.txt_card_in, height=6)
        in_wrap.pack(fill="both", expand=True)
        self.text_wraps.append(in_wrap)

        self.txt_card_out = tk.Frame(tgrid, padx=8, pady=6, highlightthickness=1)
        self.txt_card_out.grid(row=0, column=1, sticky="nsew", padx=4, pady=4)
        self.lbl_txt_out_hdr = tk.Label(self.txt_card_out, text="Rekonstruert tekst:", anchor="w")
        self.lbl_txt_out_hdr.pack(fill="x", pady=(0, 4))
        out_wrap, self.txt_output_box = self._make_scrolled_text(self.txt_card_out, height=6)
        out_wrap.pack(fill="both", expand=True)
        self.text_wraps.append(out_wrap)

        stat_wrap, self.txt_report_box = self._make_scrolled_text(tgrid, height=7)
        stat_wrap.grid(row=1, column=0, columnspan=2, sticky="nsew", padx=4, pady=4)
        self.text_wraps.append(stat_wrap)

        self.plot_txt_signal = MultiCurvePlot(tgrid, self.palette, height=280)
        self.plot_txt_signal.grid(row=2, column=0, sticky="nsew", padx=4, pady=(4, 8))
        self.plot_txt_fft = MultiCurvePlot(tgrid, self.palette, height=280)
        self.plot_txt_fft.grid(row=2, column=1, sticky="nsew", padx=4, pady=(4, 8))

    # -----------------------------------------------------------------------
    # Fane 7: Modus f(x) + Bilde -> g(x) = Tekst (inkl. VANSKELIG & UMULIG)
    # -----------------------------------------------------------------------
    def _build_joint_tab(self, parent: tk.Frame) -> None:
        self.jm_bar = self._make_wrapbar(parent, bg=self.palette.bg)

        g1 = self.jm_bar.add_group()
        self.lbl_jm_f = tk.Label(g1, text="f(x)-mal:")
        self.lbl_jm_f.pack(side="left", padx=(0, 4))
        self.cmb_jm_preset = ttk.Combobox(g1, textvariable=self.jm_preset_var, state="readonly")
        fit_combobox_width(self.cmb_jm_preset, [p.title for p in PRESETS], extra=3)
        self.cmb_jm_preset.pack(side="left")
        self.cmb_jm_preset.bind("<<ComboboxSelected>>", lambda _e: self._on_jm_preset_select())

        g1b = self.jm_bar.add_group()
        self.lbl_jm_fexpr = tk.Label(g1b, text="Formel:")
        self.lbl_jm_fexpr.pack(side="left", padx=(0, 4))
        self.ent_jm_f = tk.Entry(g1b, textvariable=self.jm_f_var, width=42)
        self.ent_jm_f.pack(side="left")

        g2 = self.jm_bar.add_group()
        self.lbl_jm_img = tk.Label(g2, text="Bilde:")
        self.lbl_jm_img.pack(side="left", padx=(0, 4))
        self.cmb_jm_img = ttk.Combobox(g2, textvariable=self.jm_img_var, state="readonly")
        fit_combobox_width(self.cmb_jm_img, [t for t, _p in self.bundled_images], extra=3)
        self.cmb_jm_img.pack(side="left", padx=(0, 5))
        self.cmb_jm_img.bind("<<ComboboxSelected>>", lambda _e: self._run_joint_mode())
        self.btn_jm_load_img = tk.Button(g2, text="Eget bilde...", command=self._browse_joint_image)
        self.btn_jm_load_img.pack(side="left")

        g3 = self.jm_bar.add_group()
        self.lbl_jm_sc = tk.Label(g3, text="Scenario:")
        self.lbl_jm_sc.pack(side="left", padx=(0, 4))
        self.cmb_jm_scenario = ttk.Combobox(g3, textvariable=self.jm_scenario_var, state="readonly")
        fit_combobox_width(self.cmb_jm_scenario, [s.label for s in SCENARIOS], extra=3)
        self.cmb_jm_scenario.pack(side="left")
        self.cmb_jm_scenario.bind("<<ComboboxSelected>>", lambda _e: self._run_joint_mode())

        g4 = self.jm_bar.add_group()
        self.lbl_jm_tpre = tk.Label(g4, text="Tekstmal:")
        self.lbl_jm_tpre.pack(side="left", padx=(0, 4))
        self.cmb_jm_tpre = ttk.Combobox(g4, textvariable=self.jm_text_preset_var, state="readonly")
        fit_combobox_width(self.cmb_jm_tpre, [t[0] for t in TEXT_PRESETS], extra=3)
        self.cmb_jm_tpre.pack(side="left")
        self.cmb_jm_tpre.bind("<<ComboboxSelected>>", lambda _e: self._on_jm_text_preset())

        g5 = self.jm_bar.add_group()
        self.lbl_jm_blend = tk.Label(g5, text="Bilde i f(x): 0.0")
        self.lbl_jm_blend.pack(side="left", padx=(0, 4))
        self.scl_jm_blend = tk.Scale(
            g5, from_=0.0, to=2.0, resolution=0.2, orient="horizontal",
            variable=self.jm_blend_var, length=85, showvalue=False,
            sliderrelief="raised", bd=1, width=14, sliderlength=18,
            command=lambda _v: self._on_jm_blend_change(),
        )
        self.scl_jm_blend.pack(side="left")

        g6 = self.jm_bar.add_group()
        self.btn_jm_run = tk.Button(g6, text="Kjør modus", command=self._run_joint_mode)
        self.btn_jm_run.pack(side="left", padx=(0, 6))
        self.lbl_jm_status_pill = tk.Label(g6, text="", padx=8, pady=3, relief="solid", bd=1)
        self.lbl_jm_status_pill.pack(side="left")

        self.jm_scroll = self._make_scrollable(parent)
        self.jm_scroll.pack(fill="both", expand=True, padx=4, pady=(2, 4))
        jg = self.jm_scroll.inner
        jg.columnconfigure(0, weight=1, uniform="jm2")
        jg.columnconfigure(1, weight=1, uniform="jm2")

        self.jm_card_in = tk.Frame(jg, padx=8, pady=6, highlightthickness=1)
        self.jm_card_in.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        self.lbl_jm_in_hdr = tk.Label(self.jm_card_in, text="Input-tekst T (teksten g(x) skal generere):", anchor="w")
        self.lbl_jm_in_hdr.pack(fill="x", pady=(0, 4))
        jm_in_w, self.jm_input_box = self._make_scrolled_text(self.jm_card_in, height=5)
        jm_in_w.pack(fill="both", expand=True)
        self.text_wraps.append(jm_in_w)

        self.jm_card_out = tk.Frame(jg, padx=8, pady=6, highlightthickness=1)
        self.jm_card_out.grid(row=0, column=1, sticky="nsew", padx=4, pady=4)
        self.lbl_jm_out_hdr = tk.Label(self.jm_card_out, text="Tekst generert fra g(x) + bildet I:", anchor="w")
        self.lbl_jm_out_hdr.pack(fill="x", pady=(0, 4))
        jm_out_w, self.jm_output_box = self._make_scrolled_text(self.jm_card_out, height=5)
        jm_out_w.pack(fill="both", expand=True)
        self.text_wraps.append(jm_out_w)

        self.jm_preview = NatureImagePreviewCanvas(jg, self.palette, height=235)
        self.jm_preview.grid(row=1, column=0, sticky="nsew", padx=4, pady=4)
        jm_rep_w, self.jm_report_box = self._make_scrolled_text(jg, height=11)
        jm_rep_w.grid(row=1, column=1, sticky="nsew", padx=4, pady=4)
        self.text_wraps.append(jm_rep_w)

        self.plot_jm_lin = MultiCurvePlot(jg, self.palette, height=275)
        self.plot_jm_lin.grid(row=2, column=0, sticky="nsew", padx=4, pady=4)
        self.plot_jm_fft = MultiCurvePlot(jg, self.palette, height=275)
        self.plot_jm_fft.grid(row=2, column=1, sticky="nsew", padx=4, pady=4)

        self.plot_jm_res = MultiCurvePlot(jg, self.palette, height=220)
        self.plot_jm_res.grid(row=3, column=0, columnspan=2, sticky="nsew", padx=4, pady=(4, 8))

    # -----------------------------------------------------------------------
    # Tema & AAA-kontrast
    # -----------------------------------------------------------------------
    def _on_theme_change(self) -> None:
        self.palette = THEMES[self.theme_var.get()]
        self.font_scale = 2 if self.large_font_var.get() else 0
        self.thick_lines = self.thick_lines_var.get()
        self._apply_theme()

    def _apply_theme(self) -> None:
        p = self.palette
        fs = self.font_scale

        self.configure(bg=p.bg)
        self.header_frame.configure(bg=p.surface, highlightbackground=p.border)
        self.hdr_bar.set_bg(p.surface)
        self.lbl_app_title.configure(bg=p.surface, fg=p.fg, font=("Segoe UI", 11 + fs, "bold"))
        self.btn_toggle_sidebar.configure(
            bg=p.surface_alt, fg=p.fg, activebackground=p.border, activeforeground=p.fg,
            relief="flat", padx=7, pady=3, cursor="hand2", font=("Segoe UI", 8 + fs, "bold"),
        )
        cr_main = p.primary_contrast
        grade = wcag_grade(min(cr_main, p.muted_contrast))
        self.lbl_wcag_badge.configure(
            text=f"WCAG {grade} ({cr_main:.1f}:1)",
            bg=p.surface_alt, fg=p.fg, font=("Consolas", 8 + fs, "bold"),
        )
        self.lbl_theme.configure(bg=p.surface, fg=p.fg, font=("Segoe UI", 8 + fs, "bold"))
        for chk in (self.chk_large_font, self.chk_thick):
            chk.configure(
                bg=p.surface, fg=p.fg, selectcolor=p.surface_alt,
                activebackground=p.surface, activeforeground=p.fg, font=("Segoe UI", 8 + fs),
            )

        for bar in (self.fft_bar, self.guess_bar, self.bench_bar, self.nat_bar, self.txt_bar, self.jm_bar):
            bar.set_bg(p.bg)

        self.body_paned.configure(bg=p.border)
        self.sidebar_wrap.configure(bg=p.bg)
        for sf in self.scroll_frames:
            sf.set_bg(p.bg)
        self.main_area.configure(bg=p.bg)
        self.kpi_frame.configure(bg=p.bg)

        for card in self.side_cards:
            card.configure(bg=p.surface, highlightbackground=p.border)
        for lbl in self.side_labels:
            lbl.configure(bg=p.surface, fg=p.fg, font=("Segoe UI", 9 + fs, "bold"))
        for lbl in self.side_muted_labels:
            lbl.configure(bg=p.surface, fg=p.fg_muted, font=("Segoe UI", 8 + fs))
        for ent in self.side_entries + [self.ent_txt_g, self.ent_jm_f]:
            ent.configure(
                bg=p.plot_bg, fg=p.fg, insertbackground=p.focus_ring,
                relief="solid", bd=1, highlightthickness=2,
                highlightbackground=p.border, highlightcolor=p.focus_ring,
                font=("Consolas", 9 + fs),
            )
        for btn in self.side_buttons:
            btn.configure(
                bg=p.surface_alt, fg=p.fg, activebackground=p.border, activeforeground=p.fg,
                relief="flat", bd=0, padx=7, pady=4, cursor="hand2", font=("Segoe UI", 8 + fs, "bold"),
            )
        for btn in self.accent_buttons:
            btn.configure(
                bg=p.accent, fg=p.accent_fg, activebackground=p.accent_hover, activeforeground=p.accent_fg,
                relief="flat", bd=0, padx=7, pady=5, cursor="hand2", font=("Segoe UI", 8 + fs, "bold"),
            )
        for rb in self.side_radios:
            rb.configure(
                bg=p.surface, fg=p.fg, selectcolor=p.surface_alt,
                activebackground=p.surface, activeforeground=p.fg, font=("Segoe UI", 8 + fs),
            )
        for scl in (self.scl_alpha, self.scl_nat_pos, self.scl_jm_blend):
            scl.configure(
                bg=p.accent, fg=p.accent_fg, troughcolor=p.border,
                activebackground=p.accent_hover, highlightthickness=1, highlightbackground=p.border,
            )

        for card in self.kpi_cards:
            card.configure(bg=p.surface, highlightbackground=p.border)
        for lbl in self.kpi_titles:
            lbl.configure(bg=p.surface, fg=p.fg_muted, font=("Segoe UI", 8 + fs, "bold"))
        for v_lbl in self.kpi_values.values():
            v_lbl.configure(bg=p.surface, fg=p.fg, font=("Consolas", 9 + fs, "bold"))

        self.style.theme_use("clam")
        self.style.configure("TNotebook", background=p.bg, borderwidth=0)
        self.style.configure(
            "TNotebook.Tab", background=p.surface_alt, foreground=p.fg,
            padding=(6, 5), font=("Segoe UI", 8 + fs, "bold"),
        )
        self.style.map("TNotebook.Tab", background=[("selected", p.accent)], foreground=[("selected", p.accent_fg)])

        # Skarp, garantert synlig 16px rullegardin i alle temaer
        self.style.configure(
            "Vertical.TScrollbar",
            background=p.accent,
            troughcolor=p.surface_alt,
            arrowcolor=p.accent_fg,
            bordercolor=p.border,
            width=16,
            arrowsize=14,
        )
        self.style.map(
            "Vertical.TScrollbar",
            background=[("active", p.accent_hover), ("!disabled", p.border)],
            arrowcolor=[("!disabled", p.fg)],
        )
        self.style.configure(
            "Horizontal.TScrollbar",
            background=p.border,
            troughcolor=p.surface_alt,
            arrowcolor=p.fg,
            bordercolor=p.border,
            width=16,
            arrowsize=14,
        )

        # Full AAA-kontrast på alle Comboboxer + skriftstørrelse
        self.style.configure(
            "TCombobox",
            fieldbackground=p.plot_bg,
            background=p.surface_alt,
            foreground=p.fg,
            arrowcolor=p.fg,
            bordercolor=p.border,
            lightcolor=p.border,
            darkcolor=p.border,
            selectbackground=p.plot_bg,
            selectforeground=p.fg,
            font=("Segoe UI", 8 + fs),
        )
        self.style.map(
            "TCombobox",
            fieldbackground=[("readonly", p.plot_bg), ("disabled", p.surface_alt), ("focus", p.plot_bg), ("!disabled", p.plot_bg)],
            foreground=[("readonly", p.fg), ("disabled", p.fg_muted), ("focus", p.fg), ("!disabled", p.fg)],
            background=[("active", p.border), ("pressed", p.accent), ("readonly", p.surface_alt)],
            selectbackground=[("readonly", p.plot_bg), ("focus", p.plot_bg)],
            selectforeground=[("readonly", p.fg), ("focus", p.fg)],
            arrowcolor=[("disabled", p.fg_muted), ("!disabled", p.fg)],
        )
        self.option_add("*TCombobox*Listbox.background", p.plot_bg)
        self.option_add("*TCombobox*Listbox.foreground", p.fg)
        self.option_add("*TCombobox*Listbox.selectBackground", p.accent)
        self.option_add("*TCombobox*Listbox.selectForeground", p.accent_fg)
        self.option_add("*TCombobox*Listbox.font", ("Segoe UI", 9 + fs))

        self.style.configure("Treeview", background=p.plot_bg, fieldbackground=p.plot_bg, foreground=p.fg, rowheight=24 + fs * 3, font=("Consolas", 8 + fs))
        self.style.configure("Treeview.Heading", background=p.surface_alt, foreground=p.fg, font=("Segoe UI", 8 + fs, "bold"))
        self.style.map("Treeview", background=[("selected", p.accent)], foreground=[("selected", p.accent_fg)])

        for frame in (
            self.tab_time, self.tab_fft, self.tab_guess, self.tab_matrix, self.tab_nature, self.tab_text, self.tab_joint,
            self.g_mid, self.heat_row, self.tree_frame,
        ):
            frame.configure(bg=p.bg)

        for card in (self.txt_card_in, self.txt_card_out, self.jm_card_in, self.jm_card_out):
            card.configure(bg=p.surface, highlightbackground=p.border)
        for lbl in (self.lbl_txt_in_hdr, self.lbl_txt_out_hdr, self.lbl_jm_in_hdr, self.lbl_jm_out_hdr):
            lbl.configure(bg=p.surface, fg=p.fg, font=("Segoe UI", 9 + fs, "bold"))

        for chk in (self.chk_fft_log, self.chk_txt_quant):
            chk.configure(
                bg=p.bg, fg=p.fg, selectcolor=p.surface_alt,
                activebackground=p.bg, activeforeground=p.fg, font=("Segoe UI", 8 + fs, "bold"),
            )
        for lbl in (
            self.lbl_fft_info, self.lbl_g_sel, self.lbl_bench, self.lbl_nat_img,
            self.lbl_nat_chan, self.lbl_nat_met, self.lbl_nat_dir, self.lbl_nat_pos,
            self.lbl_txt_pre, self.lbl_txt_mode, self.lbl_txt_g, self.lbl_txt_enc, self.lbl_txt_dec,
            self.lbl_jm_f, self.lbl_jm_fexpr, self.lbl_jm_img, self.lbl_jm_sc, self.lbl_jm_blend, self.lbl_jm_tpre,
        ):
            lbl.configure(bg=p.bg, fg=p.fg, font=("Segoe UI", 8 + fs, "bold"))

        for rb in self.nat_radios + self.txt_radios:
            rb.configure(
                bg=p.bg, fg=p.fg, selectcolor=p.surface_alt,
                activebackground=p.bg, activeforeground=p.fg, font=("Segoe UI", 8 + fs),
            )

        for btn in (self.btn_tab_guess_apply, self.btn_run_bench, self.btn_load_custom_img, self.btn_run_text, self.btn_jm_run):
            btn.configure(
                bg=p.accent, fg=p.accent_fg, activebackground=p.accent_hover, activeforeground=p.accent_fg,
                relief="flat", padx=8, pady=4, cursor="hand2", font=("Segoe UI", 8 + fs, "bold"),
            )
        for sbtn in (self.btn_tab_guess_rerun, self.btn_jm_load_img):
            sbtn.configure(
                bg=p.surface_alt, fg=p.fg, relief="flat", padx=8, pady=4, cursor="hand2", font=("Segoe UI", 8 + fs, "bold")
            )

        self.lbl_jm_status_pill.configure(bg=p.surface_alt, fg=p.fg, font=("Consolas", 8 + fs, "bold"))

        for wrap in self.text_wraps:
            wrap.configure(bg=p.surface, highlightbackground=p.border)
        for txt in (
            self.crt_box, self.guess_log, self.nat_summary_box,
            self.txt_input_box, self.txt_output_box, self.txt_report_box,
            self.jm_input_box, self.jm_output_box, self.jm_report_box,
        ):
            txt.configure(
                bg=p.plot_bg if txt in (self.txt_input_box, self.jm_input_box) else p.surface,
                fg=p.fg, insertbackground=p.focus_ring, font=("Consolas", 9 + fs),
            )

        for plt in (
            self.plot_time_main, self.plot_time_gap, self.plot_fft_mag, self.plot_fft_err,
            self.plot_guess_curve, self.plot_guess_bars, self.heat_before, self.heat_after,
            self.nat_preview, self.plot_nat_profile, self.plot_nat_fft, self.nat_2d_lin, self.nat_2d_g,
            self.plot_txt_signal, self.plot_txt_fft,
            self.jm_preview, self.plot_jm_lin, self.plot_jm_fft, self.plot_jm_res,
        ):
            plt.set_theme(p, fs, self.thick_lines)

        if self.current_result is not None:
            self._render_all_views()
        if self.current_image_result is not None:
            self._render_nature_views()
        if self.current_text_result is not None:
            self._render_text_views()
        if self.current_joint_result is not None:
            self._render_joint_views()
        self.after(30, self._relayout_all_wrapbars)

    # -----------------------------------------------------------------------
    # Formelanalyse (Fane 1–4)
    # -----------------------------------------------------------------------
    def _load_preset(self, title: str, auto_run: bool = True) -> None:
        preset = get_preset_by_title(title)
        self.preset_var.set(preset.title)
        self.f_var.set(preset.f_expr)
        self.g_var.set(preset.g_expr)
        self.xmin_var.set(str(round(preset.x_min, 4)))
        self.xmax_var.set(str(round(preset.x_max, 4)))
        self.n_var.set(str(preset.n_samples))
        self.alpha_var.set(1.0)
        self.active_g_override = None
        self.lbl_override_status.configure(text="")
        self.lbl_preset_desc.configure(text=f"[{preset.category}] {preset.description}\nLineær del: L(x) = {preset.expected_linear}")
        self._update_alpha_label()
        if auto_run:
            self._run_analysis()
            self._run_guesser()

    def _run_from_entries(self) -> None:
        self.active_g_override = None
        self.lbl_override_status.configure(text="")
        self._run_analysis()
        self._run_guesser()

    def _clear_g_and_run(self) -> None:
        self.active_g_override = None
        self.lbl_override_status.configure(text="")
        self.g_var.set("0")
        self._run_analysis()

    def _update_alpha_label(self) -> None:
        a = self.alpha_var.get()
        self.lbl_alpha_val.configure(text=f"alpha = {a:.2f}  (h = f + {a:.2f}*g)")

    def _on_alpha_change(self) -> None:
        self._update_alpha_label()
        self._run_analysis()

    def _parse_domain(self) -> Tuple[float, float, int]:
        try:
            x_min = float(self.xmin_var.get().replace(",", "."))
            x_max = float(self.xmax_var.get().replace(",", "."))
            n_val = int(self.n_var.get())
        except ValueError as exc:
            raise ExpressionError("x_min, x_max og N må være gyldige tall.") from exc
        if x_max <= x_min:
            raise ExpressionError("x_max må være større enn x_min.")
        return x_min, x_max, n_val

    def _run_analysis(self) -> None:
        try:
            x_min, x_max, n_val = self._parse_domain()
            res = analyze_linearization(
                f_expr=self.f_var.get(), g_expr=self.g_var.get(),
                x_min=x_min, x_max=x_max, n_samples=n_val,
                alpha=self.alpha_var.get(), ref_mode=self.ref_mode_var.get(),
                g_override=self.active_g_override,
            )
        except (ExpressionError, ValueError) as exc:
            messagebox.showerror("Formel- eller domenefeil", str(exc))
            return
        self.current_result = res
        self._render_all_views()

    def _run_guesser(self) -> None:
        if self.current_result is None:
            self._run_analysis()
        if self.current_result is None:
            return
        res = self.current_result
        true_g = None
        if self.g_var.get().strip() not in ("", "0", "0.0"):
            try:
                true_g = evaluate_expression(self.g_var.get(), res.xs)
            except ExpressionError:
                true_g = None
        self.current_reports = run_all_guessers(res.xs, res.f_vals, ref_mode=self.ref_mode_var.get(), true_g=true_g)
        names = ["Auto (beste metode)"] + [r.method_name for r in self.current_reports]
        fit_combobox_width(self.cmb_guess_method, names, extra=3)
        if self.selected_method_var.get() not in names:
            self.selected_method_var.set("Auto (beste metode)")
        self._update_guess_views()

    def _run_guesser_and_switch(self) -> None:
        self._run_analysis()
        self._run_guesser()
        self.notebook.select(self.tab_guess)

    def _get_selected_report(self) -> Optional[GuessReport]:
        if not self.current_reports:
            return None
        choice = self.selected_method_var.get()
        if choice == "Auto (beste metode)":
            return self.current_reports[0]
        return next((r for r in self.current_reports if r.method_name == choice), self.current_reports[0])

    def _apply_selected_guess(self) -> None:
        if not self.current_reports:
            self._run_guesser()
        rep = self._get_selected_report()
        if rep is None:
            return
        self.alpha_var.set(1.0)
        self._update_alpha_label()
        if rep.symbolic_expr is not None:
            self.active_g_override = None
            self.g_var.set(rep.symbolic_expr)
            self.lbl_override_status.configure(text=f"Symbolsk: {rep.method_name}.")
        else:
            self.active_g_override = list(rep.guessed_g)
            self.g_var.set("[numerisk Delta^2-integral]")
            self.lbl_override_status.configure(text=f"Numerisk: {rep.method_name}.")
        self._run_analysis()
        self.notebook.select(self.tab_time)

    def _render_all_views(self) -> None:
        res = self.current_result
        if res is None:
            return
        p = self.palette
        r2_f, r2_h = float(res.f_metrics["r2"]), float(res.h_metrics["r2"])
        gap_f, gap_h = float(res.f_metrics["rms_gap"]), float(res.h_metrics["rms_gap"])
        self.kpi_values["r2"].configure(text=f"{r2_f:.3f} -> {r2_h:.4f}", fg=p.c_ok if r2_h > 0.999 else p.c_warn)
        self.kpi_values["gap"].configure(text=f"{gap_f:.2g} -> {gap_h:.1e}", fg=p.c_ok if gap_h < 0.01 * max(gap_f, 1e-9) else p.c_warn)
        self.kpi_values["fft_err"].configure(text=f"{res.fft_identity_max_err:.1e}", fg=p.c_ok if res.fft_identity_max_err < 1e-9 else p.c_gap)
        self.kpi_values["ifft_err"].configure(text=f"{res.ifft_roundtrip_max_err:.1e}", fg=p.c_ok if res.ifft_roundtrip_max_err < 1e-9 else p.c_gap)
        crt_err = max(res.crt_check.ntt_identity_errors[0], res.crt_check.ntt_identity_errors[1], res.crt_check.crt_roundtrip_max_error)
        self.kpi_values["crt"].configure(text=f"eksakt {crt_err}" if crt_err == 0 else str(crt_err), fg=p.c_ok if crt_err == 0 else p.c_gap)

        slope_h, int_h = float(res.h_metrics["slope"]), float(res.h_metrics["intercept"])
        self.plot_time_main.set_data(
            title=f"Tidsdomene: h(x) = f(x) + {res.alpha:.2f}*g(x)   [linje: {slope_h:.3f}x + {int_h:.3f}]",
            series=[
                {"label": "f(x) ikke-lineær", "xs": res.xs, "ys": res.f_vals, "color": p.c_f, "width": 3},
                {"label": f"{res.alpha:.2f}*g(x)", "xs": res.xs, "ys": res.scaled_g, "color": p.c_g, "width": 2, "dash": (7, 4)},
                {"label": "h(x) lineær", "xs": res.xs, "ys": res.h_vals, "color": p.c_l, "width": 3},
                {"label": "f_rek (IFFT)", "xs": res.xs, "ys": res.f_reconstructed, "color": p.c_rec, "width": 2, "dash": (2, 4)},
            ],
        )
        self.plot_time_gap.set_data(
            title="Linearitetsgap Delta(x) = L_ref(x) - y(x)",
            series=[
                {"label": "Gap før: L - f", "xs": res.xs, "ys": res.f_metrics["gap"], "color": p.c_gap, "width": 3},
                {"label": "Gap etter: L_h - h", "xs": res.xs, "ys": res.h_metrics["gap"], "color": p.c_l, "width": 2, "dash": (5, 3)},
            ],
        )
        self._update_fft_plots()
        vmax = max(res.jensen_max_f, res.jensen_max_h, 1e-12)
        self.heat_before.set_data("Før +g(x): 2D Jensen-gap for f(x)", f"maks |J_f| = {res.jensen_max_f:.4g}", res.jensen_f, vmax)
        self.heat_after.set_data("Etter +g(x): 2D Jensen-gap for h(x)", f"maks |J_h| = {res.jensen_max_h:.3e}", res.jensen_h, vmax)
        if self.current_reports:
            self._update_guess_views()

    def _update_fft_plots(self) -> None:
        res = self.current_result
        if res is None:
            return
        p = self.palette
        n = len(res.xs)
        half = n // 2
        bins = [float(k) for k in range(half)]
        use_db = self.fft_log_var.get()

        def mag_t(spec):
            mags = [abs(spec[k]) / n for k in range(half)]
            return [20.0 * math.log10(max(m, 1e-15)) for m in mags] if use_db else mags

        unit_txt = "dB" if use_db else "|X[k]| / N"
        self.lbl_fft_info.configure(text=f"N={n} | k=0..{half - 1} | {unit_txt}")
        self.plot_fft_mag.set_data(
            title=f"FFT-spekter: FFT(f) = FFT(h) - FFT(alpha*g)   [{unit_txt}]",
            series=[
                {"label": "|FFT(f)|", "xs": bins, "ys": mag_t(res.fft_f), "color": p.c_f, "width": 3},
                {"label": "|FFT(h)|", "xs": bins, "ys": mag_t(res.fft_h), "color": p.c_l, "width": 2},
                {"label": "|FFT(g)|", "xs": bins, "ys": mag_t(res.fft_g), "color": p.c_g, "width": 2, "dash": (6, 3)},
                {"label": "|FFT(h)-FFT(g)|", "xs": bins, "ys": mag_t(res.fft_diff), "color": p.c_rec, "width": 2, "dash": (2, 4)},
            ],
            x_label="Frekvensindeks k",
        )
        self.plot_fft_err.set_data(
            title="Spektral identitetsfeil: |FFT(f)[k] - (FFT(h)[k] - FFT(alpha*g)[k])|",
            series=[{"label": "Absolutt feil", "xs": bins, "ys": [abs(res.fft_f[k] - res.fft_diff[k]) for k in range(half)], "color": p.c_gap, "width": 2}],
            x_label="Frekvensindeks k",
        )
        c = res.crt_check
        crt_text = (
            "MODULÆR NTT/CRT-VERIFIKASJON (eksakt heltallsring Z/(p1*p2)Z):\n"
            f"  Primtall: p1={c.primes[0]}, p2={c.primes[1]} (skala S={c.scale})\n"
            f"  NTT-feil: p1={c.ntt_identity_errors[0]} | p2={c.ntt_identity_errors[1]} | CRT-feil={c.crt_roundtrip_max_error}"
        )
        self.crt_box.configure(state="normal")
        self.crt_box.delete("1.0", "end")
        self.crt_box.insert("1.0", crt_text)
        self.crt_box.configure(state="disabled")

    def _update_guess_views(self) -> None:
        res = self.current_result
        rep = self._get_selected_report()
        if res is None or rep is None:
            return
        p = self.palette
        h_hat = [fv + gv for fv, gv in zip(res.f_vals, rep.guessed_g)]
        self.plot_guess_curve.set_data(
            title=f"Gjettet ({rep.method_name}): {rep.display_formula}",
            series=[
                {"label": "Gap L-f", "xs": res.xs, "ys": res.f_metrics["gap"], "color": p.c_gap, "width": 3},
                {"label": "g_hat(x)", "xs": res.xs, "ys": rep.guessed_g, "color": p.c_g, "width": 2, "dash": (6, 3)},
                {"label": "f+g_hat", "xs": res.xs, "ys": h_hat, "color": p.c_l, "width": 3},
            ],
        )
        bar_colors = [p.c_l, p.c_f, p.c_g, p.c_rec]
        bars = [
            (f"{r.method_name}{' [BESTE]' if idx == 0 else ''}", r.gap_reduction_pct, f"{r.gap_reduction_pct:.2f}%", bar_colors[idx % 4])
            for idx, r in enumerate(self.current_reports)
        ]
        self.plot_guess_bars.set_data("Gap-reduksjon per metode (%)", bars)
        lines = [
            f"VALGT METODE : {rep.method_name}",
            f"FORMEL       : {rep.display_formula}",
            f"RESULTAT     : Gap RMS {rep.rms_gap_before:.5g} -> {rep.rms_gap_after:.3e} ({rep.gap_reduction_pct:.4f}%) | R²: {rep.r2_before:.5f} -> {rep.r2_after:.6f}",
        ]
        if rep.truth_rms_mod_linear is not None:
            lines.append(f"AVVIK MOT FASIT (mod lineær del): RMS = {rep.truth_rms_mod_linear:.3e}")
        lines.append("-" * 72)
        for st in rep.steps:
            lines.append(f"  Steg {st.step_index}: {st.description}  (R²={st.r2_after:.6f})")
        self.guess_log.configure(state="normal")
        self.guess_log.delete("1.0", "end")
        self.guess_log.insert("1.0", "\n".join(lines))
        self.guess_log.configure(state="disabled")

    def _run_all_presets_benchmark(self) -> None:
        max_lens = [10, 10, 10, 14, 12, 10]
        for preset in PRESETS:
            res = analyze_linearization(preset.f_expr, preset.g_expr, preset.x_min, preset.x_max, preset.n_samples, 1.0, self.ref_mode_var.get())
            reps = run_all_guessers(res.xs, res.f_vals, ref_mode=self.ref_mode_var.get(), true_g=res.g_vals)
            best = reps[0]
            guess_str = best.symbolic_expr if best.symbolic_expr else "[Delta^2-integral]"
            row_vals = (preset.title, preset.f_expr, preset.g_expr, guess_str, f"{best.gap_reduction_pct:.3f}%", f"{res.fft_identity_max_err:.1e}")
            self.bench_tree.item(preset.key, values=row_vals)
            for idx, v in enumerate(row_vals):
                max_lens[idx] = max(max_lens[idx], len(str(v)))
        cols = ("pair", "f_expr", "g_true", "g_guess", "reduction", "fft_err")
        char_px = 8 + self.font_scale
        for c_key, mlen in zip(cols, max_lens):
            self.bench_tree.column(c_key, width=max(95, mlen * char_px + 22))

    def _on_bench_double_click(self, _event: tk.Event) -> None:
        sel = self.bench_tree.selection()
        if not sel:
            return
        for preset in PRESETS:
            if preset.key == sel[0]:
                self._load_preset(preset.title, auto_run=True)
                self.notebook.select(self.tab_time)
                return

    # -----------------------------------------------------------------------
    # Fane 5: Naturbilder
    # -----------------------------------------------------------------------
    def _load_nature_image_by_title(self, title: str) -> None:
        for t, path in self.bundled_images:
            if t == title:
                self._load_nature_image_from_path(path, label=t)
                return

    def _browse_custom_image(self) -> None:
        ftypes = [("Bilder", "*.png *.jpg *.jpeg *.bmp *.webp")] if HAS_PIL else [("PNG-bilder", "*.png")]
        path = filedialog.askopenfilename(title="Velg et naturbilde", filetypes=ftypes)
        if not path:
            return
        self._load_nature_image_from_path(path, label=os.path.basename(path))

    def _load_nature_image_from_path(self, path: str, label: str) -> None:
        try:
            if path not in self.loaded_image_cache:
                self.loaded_image_cache[path] = load_image(path, max_dim=320)
            self.current_image = self.loaded_image_cache[path]
        except Exception as exc:
            messagebox.showerror("Kunne ikke åpne bilde", str(exc))
            return
        if all(t != label for t, _p in self.bundled_images):
            self.bundled_images.append((label, path))
            fit_combobox_width(self.cmb_nat_img, [t for t, _p in self.bundled_images], extra=3)
            fit_combobox_width(self.cmb_jm_img, [t for t, _p in self.bundled_images], extra=3)
        self.img_choice_var.set(label)
        self._run_nature_analysis()

    def _on_nature_slider(self) -> None:
        self.lbl_nat_pos.configure(text=f"Skannelinje: {int(self.img_pos_var.get())}%")
        self._run_nature_analysis()

    def _run_nature_analysis(self) -> None:
        if self.current_image is None:
            return
        method_map = {
            "Eksakt Delta^2-integrator": "exact_d2_integral",
            "OMP Symbolsk Ordbok (mod L)": "omp_symbolic",
            "Spektral FFT-topp-gjetter": "spectral_fft",
            "Polynom- & krumningsgjetter": "poly_curvature",
        }
        self.current_image_result = analyze_nature_image(
            self.current_image,
            orientation=self.img_orient_var.get(),
            position_pct=self.img_pos_var.get(),
            channel=self.img_chan_var.get(),
            method_key=method_map.get(self.img_method_var.get(), "exact_d2_integral"),
            n_samples=256,
            ref_mode=self.ref_mode_var.get(),
        )
        self._render_nature_views()

    def _render_nature_views(self) -> None:
        ir = self.current_image_result
        img = self.current_image
        if ir is None or img is None:
            return
        p = self.palette
        lin = ir.linearization
        cs = ir.contrast_stats
        d2 = ir.decomp_2d
        badge = f"RMS:{cs.rms_contrast:.3f} | Mich:{cs.michelson_contrast:.2f} | Overlegg:{cs.recommended_overlay_ratio:.1f}:1 ({cs.recommended_overlay_grade})"
        self.nat_preview.set_image(img, ir.orientation, ir.position_pct, badge_text=badge)
        self.plot_nat_profile.set_data(
            title=f"1D bildeprofil ({ir.channel}, {ir.orientation}) + g_hat(x)",
            series=[
                {"label": "f(x) bilde", "xs": lin.xs, "ys": lin.f_vals, "color": p.c_f, "width": 3},
                {"label": "g_hat(x)", "xs": lin.xs, "ys": lin.g_vals, "color": p.c_g, "width": 2, "dash": (6, 3)},
                {"label": "L(x) lineær", "xs": lin.xs, "ys": lin.h_vals, "color": p.c_l, "width": 3},
                {"label": "IFFT-rek.", "xs": lin.xs, "ys": lin.f_reconstructed, "color": p.c_rec, "width": 2, "dash": (2, 4)},
            ],
            x_label="Posisjon x i bildet",
        )
        n = len(lin.xs)
        half = n // 2
        bins = [float(k) for k in range(half)]
        self.plot_nat_fft.set_data(
            title="FFT av bildeprofil: |FFT(f)| = |FFT(L) - FFT(g_hat)|",
            series=[
                {"label": "|FFT(f)|", "xs": bins, "ys": [abs(lin.fft_f[k]) / n for k in range(half)], "color": p.c_f, "width": 3},
                {"label": "|FFT(L)|", "xs": bins, "ys": [abs(lin.fft_h[k]) / n for k in range(half)], "color": p.c_l, "width": 2},
                {"label": "|FFT(g)|", "xs": bins, "ys": [abs(lin.fft_g[k]) / n for k in range(half)], "color": p.c_g, "width": 2, "dash": (6, 3)},
            ],
            x_label="Romlig frekvens k",
        )
        self.nat_2d_lin.set_data("2D Lineær bakgrunn L(x, y)", f"Belysning ({d2.energy_linear_pct:.1f}%)", d2.linear_luma, 1.0, False, True)
        max_g2d = max((abs(v) for row in d2.nonlinear_g for v in row), default=1.0)
        self.nat_2d_g.set_data("2D Ikke-lineær struktur g(x, y)", f"Naturdetaljer ({d2.energy_nonlinear_pct:.1f}%)", d2.nonlinear_g, max_g2d, False, False, True)
        rep_lines = [
            f"NATURBILDE-TEST: {ir.image_name}",
            f"Profil      : {ir.orientation} ({ir.position_pct:.0f}%), kanal {ir.channel}",
            f"Gjetter     : {ir.active_guess.method_name}",
            f"Gap-reduksj.: {ir.active_guess.gap_reduction_pct:.3f}% (R²: {ir.active_guess.r2_before:.4f}->{ir.active_guess.r2_after:.5f})",
            f"1D FFT-feil : {lin.fft_identity_max_err:.2e} | NTT/CRT feil: {lin.crt_check.crt_roundtrip_max_error}",
            "-" * 42,
        ] + [f"  * {r.method_key:17s}: {r.gap_reduction_pct:6.2f}%" for r in ir.guess_reports] + [
            "-" * 42,
            f"2D PSNR     : {d2.psnr_db:.1f} dB (Lineær {d2.energy_linear_pct:.1f}% / Tekstur {d2.energy_nonlinear_pct:.1f}%)",
            f"Kontrast    : RMS={cs.rms_contrast:.3f}, Mich={cs.michelson_contrast:.3f}, Overlegg={cs.recommended_overlay_hex} ({cs.recommended_overlay_ratio:.1f}:1)",
        ]
        self.nat_summary_box.configure(state="normal")
        self.nat_summary_box.delete("1.0", "end")
        self.nat_summary_box.insert("1.0", "\n".join(rep_lines))
        self.nat_summary_box.configure(state="disabled")

    # -----------------------------------------------------------------------
    # Fane 6: Tekst & g(x)
    # -----------------------------------------------------------------------
    def _load_text_preset(self, title: str) -> None:
        for t_title, t_body, t_g in TEXT_PRESETS:
            if t_title == title:
                self.txt_preset_var.set(t_title)
                self.txt_input_box.delete("1.0", "end")
                self.txt_input_box.insert("1.0", t_body)
                self.txt_g_expr_var.set(t_g)
                self._run_text_analysis()
                return

    def _run_text_analysis(self) -> None:
        raw_text = self.txt_input_box.get("1.0", "end-1c")
        if not raw_text:
            messagebox.showwarning("Tom tekst", "Skriv inn minst ett tegn.")
            return
        mode_map = {
            "Eksakt Delta^2-integrator": "exact_d2_integral",
            "Egen formel g(x) (felt under)": "custom_formula",
            "OMP Symbolsk Ordbok (mod L)": "omp_symbolic",
            "Spektral FFT-topp-gjetter": "spectral_fft",
            "Polynom- & krumningsgjetter": "poly_curvature",
        }
        try:
            res = analyze_text_linearization(
                text=raw_text, g_mode=mode_map.get(self.txt_g_mode_var.get(), "exact_d2_integral"),
                custom_g_expr=self.txt_g_expr_var.get(), encoding_mode=self.txt_enc_var.get(),
                alpha=1.0, quantize_g_int=self.txt_quant_var.get(),
                decode_mode=self.txt_decode_mode_var.get(), ref_mode=self.ref_mode_var.get(),
            )
        except (ExpressionError, ValueError) as exc:
            messagebox.showerror("Feil i tekst-analyse", str(exc))
            return
        self.current_text_result = res
        self._render_text_views()

    def _render_text_views(self) -> None:
        tr = self.current_text_result
        if tr is None:
            return
        p = self.palette
        lin = tr.linearization
        self.lbl_txt_out_hdr.configure(
            text=f"Rekonstruert tekst (FFT: {'EKSAKT' if tr.fft_exact_match else f'{tr.fft_error_count} feil'} | CRT: {'EKSAKT' if tr.crt_exact_match else 'FEIL'}):",
            fg=p.c_ok if tr.fft_exact_match else p.c_gap,
        )
        self.txt_output_box.configure(state="normal")
        self.txt_output_box.delete("1.0", "end")
        self.txt_output_box.insert("1.0", tr.fft_reconstructed_text)
        self.txt_output_box.configure(state="disabled")

        lines = [
            f"TEKST-REKONSTRUKSJON | Kilde: {tr.g_source_label}",
            f"  Koding : {tr.encoding_mode} ({tr.orig_len} -> N={tr.padded_len}) | R²: {float(lin.f_metrics['r2']):.4f} -> {float(lin.h_metrics['r2']):.6f}",
            f"  FFT    : {'EKSAKT' if tr.fft_exact_match else 'FEIL'} ({tr.fft_byte_accuracy_pct:.2f}%, {tr.fft_error_count} feil, FFT-id={lin.fft_identity_max_err:.2e})",
            f"  NTT/CRT: {'EKSAKT' if tr.crt_exact_match else 'FEIL'} ({tr.crt_byte_accuracy_pct:.2f}%, {tr.crt_error_count} feil, CRT-feil={lin.crt_check.crt_roundtrip_max_error})",
            f"  SHA-256: orig={tr.sha256_orig} | FFT={tr.sha256_fft} | CRT={tr.sha256_crt}",
            f"  Diff   : {tr.diff_preview}",
        ]
        self.txt_report_box.configure(state="normal")
        self.txt_report_box.delete("1.0", "end")
        self.txt_report_box.insert("1.0", "\n".join(lines))
        self.txt_report_box.configure(state="disabled")

        idx_xs = [float(i) for i in range(tr.orig_len)]
        self.plot_txt_signal.set_data(
            title="Tekstsignal f[k] + g[k] -> h[k] og IFFT-rekonstruksjon",
            series=[
                {"label": "f[k]", "xs": idx_xs, "ys": tr.f_vals[:tr.orig_len], "color": p.c_f, "width": 3},
                {"label": "g[k]", "xs": idx_xs, "ys": tr.g_vals[:tr.orig_len], "color": p.c_g, "width": 2, "dash": (6, 3)},
                {"label": "h[k]", "xs": idx_xs, "ys": lin.h_vals[:tr.orig_len], "color": p.c_l, "width": 3},
                {"label": "f_rek", "xs": idx_xs, "ys": lin.f_reconstructed[:tr.orig_len], "color": p.c_rec, "width": 2, "dash": (2, 4)},
            ],
            x_label="Symbolindeks k",
        )
        n = len(lin.xs)
        half = n // 2
        bins = [float(k) for k in range(half)]
        self.plot_txt_fft.set_data(
            title="FFT av tekstsignalet: |FFT(f)| = |FFT(h) - FFT(g)|",
            series=[
                {"label": "|FFT(f)|", "xs": bins, "ys": [abs(lin.fft_f[k]) / n for k in range(half)], "color": p.c_f, "width": 3},
                {"label": "|FFT(h)|", "xs": bins, "ys": [abs(lin.fft_h[k]) / n for k in range(half)], "color": p.c_l, "width": 2},
                {"label": "|FFT(g)|", "xs": bins, "ys": [abs(lin.fft_g[k]) / n for k in range(half)], "color": p.c_g, "width": 2, "dash": (6, 3)},
            ],
            x_label="Frekvensindeks k",
        )

    # -----------------------------------------------------------------------
    # Fane 7: Modus f(x) + Bilde -> g(x) = Tekst
    # -----------------------------------------------------------------------
    def _init_joint_mode_defaults(self) -> None:
        self.jm_input_box.delete("1.0", "end")
        self.jm_input_box.insert("1.0", TEXT_PRESETS[0][1])
        self._run_joint_mode()

    def _on_jm_preset_select(self) -> None:
        p = get_preset_by_title(self.jm_preset_var.get())
        self.jm_f_var.set(p.f_expr)
        self._run_joint_mode()

    def _on_jm_text_preset(self) -> None:
        for title, body, _g in TEXT_PRESETS:
            if title == self.jm_text_preset_var.get():
                self.jm_input_box.delete("1.0", "end")
                self.jm_input_box.insert("1.0", body)
                self._run_joint_mode()
                return

    def _on_jm_blend_change(self) -> None:
        self.lbl_jm_blend.configure(text=f"Bilde i f(x): {self.jm_blend_var.get():.1f}")
        self._run_joint_mode()

    def _browse_joint_image(self) -> None:
        ftypes = [("Bilder", "*.png *.jpg *.jpeg *.bmp *.webp")] if HAS_PIL else [("PNG-bilder", "*.png")]
        path = filedialog.askopenfilename(title="Velg bilde", filetypes=ftypes)
        if not path:
            return
        try:
            img = load_image(path, max_dim=320)
            self.loaded_image_cache[path] = img
            label = os.path.basename(path)
            if all(t != label for t, _p in self.bundled_images):
                self.bundled_images.append((label, path))
                fit_combobox_width(self.cmb_jm_img, [t for t, _p in self.bundled_images], extra=3)
                fit_combobox_width(self.cmb_nat_img, [t for t, _p in self.bundled_images], extra=3)
            self.jm_img_var.set(label)
            self._run_joint_mode()
        except Exception as exc:
            messagebox.showerror("Kunne ikke laste bilde", str(exc))

    def _get_image_for_title(self, title: str) -> Optional[LoadedImage]:
        for t, path in self.bundled_images:
            if t == title:
                if path not in self.loaded_image_cache:
                    self.loaded_image_cache[path] = load_image(path, max_dim=320)
                return self.loaded_image_cache[path]
        return self.current_image

    def _run_joint_mode(self) -> None:
        img = self._get_image_for_title(self.jm_img_var.get())
        if img is None:
            return
        raw_text = self.jm_input_box.get("1.0", "end-1c")
        if not raw_text:
            messagebox.showwarning("Tom tekst", "Skriv inn minst ett tegn.")
            return
        alt_img = None
        for t, _path in self.bundled_images:
            if t != self.jm_img_var.get():
                alt_img = self._get_image_for_title(t)
                break
        sc = get_scenario_by_label(self.jm_scenario_var.get())
        try:
            res = run_joint_scenario(
                f_expr=self.jm_f_var.get(),
                image=img,
                text=raw_text,
                scenario_key=sc.key,
                x_min=-3.5,
                x_max=3.5,
                image_orientation="horizontal",
                image_pos_pct=52.0,
                image_channel="Y",
                blend_image_in_f=self.jm_blend_var.get(),
                alt_image=alt_img,
            )
        except (ExpressionError, ValueError) as exc:
            messagebox.showerror("Feil i Modus 7", str(exc))
            return
        self.current_joint_result = res
        self._render_joint_views()

    def _render_joint_views(self) -> None:
        jr = self.current_joint_result
        if jr is None:
            return
        p = self.palette
        img = self._get_image_for_title(self.jm_img_var.get())

        pill_fg = p.c_ok if jr.difficulty_class == "EKSAKT" else (p.c_warn if jr.difficulty_class == "VANSKELIG" else p.c_gap)
        self.lbl_jm_status_pill.configure(
            text=f" {jr.difficulty_class} | Treff: {jr.text_accuracy_pct:.1f}% ",
            fg=pill_fg,
        )
        self.jm_bar.relayout()

        ok = jr.text_exact_after_fft
        tag = "100 % EKSAKT" if ok else f"{jr.difficulty_class} ({jr.text_error_count}/{jr.text_byte_len} byte-feil)"
        self.lbl_jm_out_hdr.configure(
            text=f"Generert av g(x) + {jr.decode_image_name}: [{tag}]",
            fg=p.c_ok if ok else pill_fg,
        )
        self.jm_output_box.configure(state="normal")
        self.jm_output_box.delete("1.0", "end")
        self.jm_output_box.insert("1.0", jr.generated_text_after_fft)
        self.jm_output_box.configure(state="disabled")

        if img is not None:
            self.jm_preview.set_image(
                img, "horizontal", 52.0,
                badge_text=f"Koding: {jr.image_name} | Dekoding: {jr.decode_image_name} | N={jr.n_samples}",
            )

        rep_lines = [
            f"SCENARIO    : {jr.scenario_label}",
            f"KLASSE      : {jr.difficulty_class}   |   Motor: {jr.engine_mode}",
            f"Formel f(x) : {jr.f_expr}  (bildeblanding={self.jm_blend_var.get():.1f})",
            f"Lineæriser. : R² {jr.r2_before:.4f} -> {jr.r2_after:.7f}  |  Gap RMS: {jr.rms_gap_before:.4g} -> {jr.rms_gap_after:.2e}",
            f"+g - g FFT  : identitetsfeil={jr.fft_identity_max_err:.2e}  |  f-feil={jr.f_roundtrip_max_err:.2e}",
            f"Tekst fra g : {jr.text_accuracy_pct:.2f}% treff ({jr.text_error_count}/{jr.text_byte_len} feil)",
        ]
        if jr.impossible_equations_count > 0:
            rep_lines.append(f"ULØSELIGE   : {jr.impossible_equations_count} av {jr.text_byte_len} posisjoner er matematisk umulige å rekonstruere!")
        rep_lines.extend([
            f"SHA-256 (16): orig={jr.sha256_orig}  |  generert={jr.sha256_generated}",
            f"Diff        : {jr.diff_preview}",
            "-" * 58,
            jr.explanation,
        ])
        self.jm_report_box.configure(state="normal")
        self.jm_report_box.delete("1.0", "end")
        self.jm_report_box.insert("1.0", "\n".join(rep_lines))
        self.jm_report_box.configure(state="disabled")

        self.plot_jm_lin.set_data(
            title="Lineærisering: f(x) + g(x) = h(x) og f_rek = IFFT(FFT(h)-FFT(g))",
            series=[
                {"label": "f(x)", "xs": jr.xs, "ys": jr.f_eff_vals, "color": p.c_f, "width": 3},
                {"label": "g(x)", "xs": jr.xs, "ys": jr.g_vals, "color": p.c_g, "width": 2, "dash": (6, 3)},
                {"label": "h(x) lineær", "xs": jr.xs, "ys": jr.h_vals, "color": p.c_l, "width": 3},
                {"label": "f_rek", "xs": jr.xs, "ys": jr.f_reconstructed, "color": p.c_rec, "width": 2, "dash": (2, 4)},
            ],
            x_label="x",
        )
        n = jr.n_samples
        half = n // 2
        bins = [float(k) for k in range(half)]
        self.plot_jm_fft.set_data(
            title="FFT-spekter: |FFT(f)| vs. |FFT(h)| og |FFT(g_rx)|",
            series=[
                {"label": "|FFT(f)|", "xs": bins, "ys": [abs(jr.fft_f[k]) / n for k in range(half)], "color": p.c_f, "width": 3},
                {"label": "|FFT(h)|", "xs": bins, "ys": [abs(jr.fft_h[k]) / n for k in range(half)], "color": p.c_l, "width": 2},
                {"label": "|FFT(g_rx)|", "xs": bins, "ys": [abs(jr.fft_g[k]) / n for k in range(half)], "color": p.c_g, "width": 2, "dash": (6, 3)},
            ],
            x_label="Frekvensindeks k",
        )
        res_len = min(len(jr.g_text_residual), jr.text_byte_len)
        self.plot_jm_res.set_data(
            title=f"Tekstbærer / feilprofil inni g(x)  [{jr.scenario_label}]",
            series=[{"label": "Tekstbærer / avvik", "xs": [float(i) for i in range(res_len)], "ys": jr.g_text_residual[:res_len], "color": p.c_gap, "width": 2}],
            x_label="Tekst-byte-indeks k",
        )


def launch_app() -> None:
    app = FFTLinearizationApp()
    app.mainloop()
