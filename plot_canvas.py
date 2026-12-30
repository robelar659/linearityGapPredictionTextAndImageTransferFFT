"""Høykontrast, klippingsfrie og responsive Tkinter Canvas-visualiseringer."""

import tkinter as tk
from typing import Dict, List, Optional, Tuple

from contrast import ThemePalette
from image_engine import LoadedImage


def _fmt_num(val: float) -> str:
    if abs(val) < 1e-12:
        return "0"
    if abs(val) >= 1e4 or (abs(val) < 1e-2 and abs(val) > 0):
        return f"{val:.1e}"
    if abs(val) >= 100:
        return f"{val:.1f}".rstrip("0").rstrip(".")
    return f"{val:.2f}".rstrip("0").rstrip(".")


def _lerp_color(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> str:
    t = max(0.0, min(1.0, t))
    r = int(round(c1[0] + (c2[0] - c1[0]) * t))
    g = int(round(c1[1] + (c2[1] - c1[1]) * t))
    b = int(round(c1[2] + (c2[2] - c1[2]) * t))
    return f"#{r:02x}{g:02x}{b:02x}"


def _truncate(text: str, max_chars: int) -> str:
    if max_chars <= 3:
        return text[:max_chars]
    return text if len(text) <= max_chars else text[: max_chars - 1] + "…"


class MultiCurvePlot(tk.Canvas):
    """Responsivt høykontrast-linjediagram uten tekstklipping eller akse-overlapp."""

    def __init__(self, master: tk.Widget, palette: ThemePalette, font_scale: int = 0, **kwargs):
        super().__init__(
            master,
            bg=palette.plot_bg,
            highlightthickness=1,
            highlightbackground=palette.border,
            **kwargs,
        )
        self.palette = palette
        self.font_scale = font_scale
        self.thick_lines = False
        self.title = ""
        self.x_label = "x"
        self.series: List[Dict[str, object]] = []
        self._last_bounds: Optional[Tuple[float, float, float, float, float, float, float, float]] = None
        self._hover_items: List[int] = []

        self.bind("<Configure>", lambda _e: self.redraw())
        self.bind("<Motion>", self._on_motion)
        self.bind("<Leave>", self._clear_hover)

    def set_theme(self, palette: ThemePalette, font_scale: int = 0, thick_lines: bool = False) -> None:
        self.palette = palette
        self.font_scale = font_scale
        self.thick_lines = thick_lines
        self.configure(bg=palette.plot_bg, highlightbackground=palette.border)
        self.redraw()

    def set_data(self, title: str, series: List[Dict[str, object]], x_label: str = "x") -> None:
        self.title = title
        self.series = series
        self.x_label = x_label
        self.redraw()

    def redraw(self) -> None:
        self.delete("all")
        self._hover_items.clear()
        w = max(self.winfo_width(), 220)
        h = max(self.winfo_height(), 160)
        p = self.palette
        fs = self.font_scale

        # 1) Tittel med automatisk linjebryting slik at den aldri klippes utenfor høyre kant
        title_id = self.create_text(
            12,
            10,
            text=self.title,
            anchor="nw",
            width=max(160, w - 24),
            fill=p.fg,
            font=("Segoe UI", 9 + fs, "bold"),
        )
        tb = self.bbox(title_id)
        cur_y = (tb[3] if tb else 26) + 8

        # 2) Responsiv tegnforklaring som bryter pent til neste linje før kanten
        if self.series:
            lx = 12
            ly = cur_y + 4
            row_h = 16 + fs * 2
            max_x = w - 12
            line_w = 3 + (1 if self.thick_lines else 0)
            for item in self.series:
                lbl = str(item["label"])
                col = str(item["color"])
                dash = item.get("dash")
                # Estimer og mål faktisk tekstbredde
                probe = self.create_text(0, -100, text=lbl, anchor="nw", font=("Segoe UI", 8 + fs, "bold"))
                pb = self.bbox(probe)
                self.delete(probe)
                item_w = 22 + ((pb[2] - pb[0]) if pb else len(lbl) * 7) + 14
                if lx > 12 and lx + item_w > max_x:
                    lx = 12
                    ly += row_h
                self.create_line(lx, ly, lx + 16, ly, fill=col, width=line_w, dash=dash or ())
                self.create_text(
                    lx + 21,
                    ly,
                    text=lbl,
                    anchor="w",
                    fill=p.fg,
                    font=("Segoe UI", 8 + fs, "bold"),
                )
                lx += item_w
            cur_y = ly + row_h // 2 + 6

        if not self.series or all(len(s["xs"]) == 0 for s in self.series):
            self.create_text(w / 2, h / 2, text="Ingen data å vise", fill=p.fg_muted, font=("Segoe UI", 10 + fs))
            self._last_bounds = None
            return

        all_x = [x for s in self.series for x in s["xs"]]
        all_y = [y for s in self.series for y in s["ys"]]
        x_min, x_max = min(all_x), max(all_x)
        y_min, y_max = min(all_y), max(all_y)
        if abs(x_max - x_min) < 1e-12:
            x_min, x_max = x_min - 1.0, x_max + 1.0
        if abs(y_max - y_min) < 1e-12:
            pad = max(abs(y_min) * 0.2, 1.0)
            y_min, y_max = y_min - pad, y_max + pad
        else:
            y_pad = 0.1 * (y_max - y_min)
            y_min, y_max = y_min - y_pad, y_max + y_pad

        left_pad = 58 + fs * 4
        right_pad = 16
        bottom_pad = 40 + fs * 3
        x0, y0 = float(left_pad), float(cur_y)
        x1, y1 = float(w - right_pad), float(h - bottom_pad)
        if x1 <= x0 + 30 or y1 <= y0 + 30:
            self._last_bounds = None
            return
        self._last_bounds = (x_min, x_max, y_min, y_max, x0, y0, x1, y1)

        def to_px(xv: float, yv: float) -> Tuple[float, float]:
            px = x0 + (xv - x_min) / (x_max - x_min) * (x1 - x0)
            py = y1 - (yv - y_min) / (y_max - y_min) * (y1 - y0)
            return px, py

        # 3) Dynamisk antall ticks etter tilgjengelig pikselplass -> null akse-kollisjon!
        n_yticks = max(2, min(5, int((y1 - y0) // (34 + fs * 4))))
        for i in range(n_yticks + 1):
            frac = i / n_yticks
            yv = y_min + frac * (y_max - y_min)
            py = y1 - frac * (y1 - y0)
            self.create_line(x0, py, x1, py, fill=p.grid, width=1)
            self.create_text(x0 - 6, py, text=_fmt_num(yv), anchor="e", fill=p.fg_muted, font=("Consolas", 8 + fs))

        min_tick_spacing = 68 + fs * 10
        n_xticks = max(2, min(6, int((x1 - x0) // min_tick_spacing)))
        for i in range(n_xticks + 1):
            frac = i / n_xticks
            xv = x_min + frac * (x_max - x_min)
            px = x0 + frac * (x1 - x0)
            self.create_line(px, y0, px, y1, fill=p.grid, width=1)
            anchor_x = "nw" if i == 0 else ("ne" if i == n_xticks else "n")
            self.create_text(px, y1 + 5, text=_fmt_num(xv), anchor=anchor_x, fill=p.fg_muted, font=("Consolas", 8 + fs))

        if y_min <= 0.0 <= y_max:
            _, py0 = to_px(x_min, 0.0)
            self.create_line(x0, py0, x1, py0, fill=p.axis, width=1, dash=(4, 3))
        if x_min <= 0.0 <= x_max:
            px0, _ = to_px(0.0, y_min)
            self.create_line(px0, y0, px0, y1, fill=p.axis, width=1, dash=(4, 3))

        self.create_rectangle(x0, y0, x1, y1, outline=p.border, width=1)
        self.create_text(
            (x0 + x1) / 2,
            h - 4,
            text=self.x_label,
            anchor="s",
            fill=p.fg_muted,
            font=("Segoe UI", 8 + fs, "bold"),
        )

        extra_w = 1 if self.thick_lines else 0
        for item in self.series:
            xs_s, ys_s = item["xs"], item["ys"]
            if len(xs_s) < 2:
                continue
            coords: List[float] = []
            for xv, yv in zip(xs_s, ys_s):
                px, py = to_px(xv, yv)
                coords.extend([px, py])
            self.create_line(
                *coords,
                fill=str(item["color"]),
                width=int(item.get("width", 2)) + extra_w,
                dash=item.get("dash") or (),
                smooth=False,
            )

    def _clear_hover(self, _event=None) -> None:
        for item_id in self._hover_items:
            self.delete(item_id)
        self._hover_items.clear()

    def _on_motion(self, event: tk.Event) -> None:
        self._clear_hover()
        if not self._last_bounds or not self.series:
            return
        x_min, x_max, _y_min, _y_max, x0, y0, x1, y1 = self._last_bounds
        if not (x0 <= event.x <= x1 and y0 <= event.y <= y1):
            return

        p = self.palette
        xv = x_min + (event.x - x0) / (x1 - x0) * (x_max - x_min)
        self._hover_items.append(self.create_line(event.x, y0, event.x, y1, fill=p.accent, width=1, dash=(3, 3)))

        lines = [f"x = {xv:.3f}"]
        for item in self.series:
            xs_s, ys_s = item["xs"], item["ys"]
            if not xs_s:
                continue
            idx = min(range(len(xs_s)), key=lambda i: abs(xs_s[i] - xv))
            lines.append(f"{item['label']}: {ys_s[idx]:.4g}")

        on_left = event.x < (x0 + x1) * 0.55
        tx = event.x + 10 if on_left else event.x - 10
        anchor = "nw" if on_left else "ne"
        txt_id = self.create_text(
            tx, y0 + 8, text="\n".join(lines), anchor=anchor, fill=p.fg, font=("Consolas", 8 + self.font_scale)
        )
        bbox = self.bbox(txt_id)
        if bbox:
            # Sørg for at verktøytipset aldri stikker utenfor grafens venstre/høyre kant
            dx = 0.0
            if bbox[2] > x1 - 4:
                dx = (x1 - 4) - bbox[2]
            elif bbox[0] < x0 + 4:
                dx = (x0 + 4) - bbox[0]
            if dx != 0.0:
                self.move(txt_id, dx, 0)
                bbox = self.bbox(txt_id)
            if bbox:
                bg_id = self.create_rectangle(
                    bbox[0] - 6, bbox[1] - 5, bbox[2] + 6, bbox[3] + 5,
                    fill=p.surface, outline=p.accent, width=2,
                )
                self.tag_raise(txt_id, bg_id)
                self._hover_items.extend([bg_id, txt_id])
        else:
            self._hover_items.append(txt_id)


class HeatmapCanvas(tk.Canvas):
    """2D høykontrast-varmekart med linjebrytende titler og proporsjonal skalering."""

    def __init__(self, master: tk.Widget, palette: ThemePalette, font_scale: int = 0, **kwargs):
        super().__init__(master, bg=palette.plot_bg, highlightthickness=1, highlightbackground=palette.border, **kwargs)
        self.palette = palette
        self.font_scale = font_scale
        self.title = ""
        self.subtitle = ""
        self.matrix: List[List[float]] = []
        self.vmax: float = 1.0
        self.invert_y = True
        self.grayscale = False
        self.signed_mode = False
        self.bind("<Configure>", lambda _e: self.redraw())

    def set_theme(self, palette: ThemePalette, font_scale: int = 0, _thick: bool = False) -> None:
        self.palette = palette
        self.font_scale = font_scale
        self.configure(bg=palette.plot_bg, highlightbackground=palette.border)
        self.redraw()

    def set_data(
        self,
        title: str,
        subtitle: str,
        matrix: List[List[float]],
        vmax: float,
        invert_y: bool = True,
        grayscale: bool = False,
        signed_mode: bool = False,
    ) -> None:
        self.title = title
        self.subtitle = subtitle
        self.matrix = matrix
        self.vmax = max(vmax, 1e-12)
        self.invert_y = invert_y
        self.grayscale = grayscale
        self.signed_mode = signed_mode
        self.redraw()

    def redraw(self) -> None:
        self.delete("all")
        w = max(self.winfo_width(), 200)
        h = max(self.winfo_height(), 160)
        p = self.palette
        fs = self.font_scale

        t_id = self.create_text(
            10, 8, text=self.title, anchor="nw", width=max(140, w - 20), fill=p.fg, font=("Segoe UI", 9 + fs, "bold")
        )
        tb = self.bbox(t_id)
        sub_y = (tb[3] if tb else 24) + 3
        s_id = self.create_text(
            10, sub_y, text=self.subtitle, anchor="nw", width=max(140, w - 20), fill=p.fg_muted, font=("Segoe UI", 8 + fs)
        )
        sb = self.bbox(s_id)
        top = (sb[3] if sb else sub_y + 16) + 8

        if not self.matrix:
            return

        rows = len(self.matrix)
        cols = len(self.matrix[0])
        bottom = h - 14
        left = 12
        right = w - (12 if self.grayscale else 62)
        avail_w = max(30, right - left)
        avail_h = max(30, bottom - top)

        aspect = cols / max(1, rows)
        if avail_w / avail_h > aspect:
            draw_h = avail_h
            draw_w = draw_h * aspect
        else:
            draw_w = avail_w
            draw_h = draw_w / aspect

        x0 = left + (avail_w - draw_w) / 2
        y0 = top + (avail_h - draw_h) / 2
        cell_w = draw_w / cols
        cell_h = draw_h / rows

        for r in range(rows):
            for c in range(cols):
                raw_v = self.matrix[r][c]
                if self.grayscale:
                    g = int(round(max(0.0, min(1.0, raw_v / self.vmax)) * 255))
                    col = f"#{g:02x}{g:02x}{g:02x}"
                elif self.signed_mode:
                    t = 0.5 + 0.5 * max(-1.0, min(1.0, raw_v / self.vmax))
                    col = _lerp_color((16, 82, 168), (245, 245, 245), t * 2.0) if t < 0.5 else _lerp_color((245, 245, 245), (205, 58, 32), (t - 0.5) * 2.0)
                else:
                    val = max(0.0, min(1.0, abs(raw_v) / self.vmax))
                    col = _lerp_color(p.heat_low, p.heat_mid, val * 2.0) if val < 0.5 else _lerp_color(p.heat_mid, p.heat_high, (val - 0.5) * 2.0)
                cx0 = x0 + c * cell_w
                cy0 = y0 + ((rows - 1 - r) if self.invert_y else r) * cell_h
                self.create_rectangle(cx0, cy0, cx0 + cell_w + 0.6, cy0 + cell_h + 0.6, fill=col, outline="")

        self.create_rectangle(x0, y0, x0 + draw_w, y0 + draw_h, outline=p.border, width=1)
        if not self.grayscale:
            bar_x = x0 + draw_w + 8
            bar_w = 12
            steps = 20
            for i in range(steps):
                t = i / (steps - 1)
                if self.signed_mode:
                    col = _lerp_color((16, 82, 168), (245, 245, 245), t * 2.0) if t < 0.5 else _lerp_color((245, 245, 245), (205, 58, 32), (t - 0.5) * 2.0)
                else:
                    col = _lerp_color(p.heat_low, p.heat_mid, t * 2.0) if t < 0.5 else _lerp_color(p.heat_mid, p.heat_high, (t - 0.5) * 2.0)
                by1 = y0 + draw_h - (i / steps) * draw_h
                by0 = y0 + draw_h - ((i + 1) / steps) * draw_h
                self.create_rectangle(bar_x, by0, bar_x + bar_w, by1, fill=col, outline="")
            self.create_rectangle(bar_x, y0, bar_x + bar_w, y0 + draw_h, outline=p.border)
            self.create_text(bar_x + bar_w + 4, y0, text=_fmt_num(self.vmax), anchor="nw", fill=p.fg_muted, font=("Consolas", 7 + fs))
            low_lbl = f"-{_fmt_num(self.vmax)}" if self.signed_mode else "0"
            self.create_text(bar_x + bar_w + 4, y0 + draw_h, text=low_lbl, anchor="sw", fill=p.fg_muted, font=("Consolas", 7 + fs))


class BarComparisonPlot(tk.Canvas):
    """Horisontalt søylediagram med trygg plassfordeling mellom navn og verdier."""

    def __init__(self, master: tk.Widget, palette: ThemePalette, font_scale: int = 0, **kwargs):
        super().__init__(master, bg=palette.plot_bg, highlightthickness=1, highlightbackground=palette.border, **kwargs)
        self.palette = palette
        self.font_scale = font_scale
        self.title = ""
        self.bars: List[Tuple[str, float, str, str]] = []
        self.bind("<Configure>", lambda _e: self.redraw())

    def set_theme(self, palette: ThemePalette, font_scale: int = 0, _thick: bool = False) -> None:
        self.palette = palette
        self.font_scale = font_scale
        self.configure(bg=palette.plot_bg, highlightbackground=palette.border)
        self.redraw()

    def set_data(self, title: str, bars: List[Tuple[str, float, str, str]]) -> None:
        self.title = title
        self.bars = bars
        self.redraw()

    def redraw(self) -> None:
        self.delete("all")
        w = max(self.winfo_width(), 220)
        h = max(self.winfo_height(), 140)
        p = self.palette
        fs = self.font_scale

        t_id = self.create_text(
            12, 10, text=self.title, anchor="nw", width=max(160, w - 24), fill=p.fg, font=("Segoe UI", 9 + fs, "bold")
        )
        tb = self.bbox(t_id)
        top = (tb[3] if tb else 28) + 10
        if not self.bars:
            return

        bottom = h - 10
        left = 14
        right = w - 14
        avail_w = max(140, right - left)
        cur_y = float(top)

        for label, pct, val_txt, color in self.bars:
            full_line = f"{label}  —  {val_txt}"
            lbl_id = self.create_text(
                left,
                cur_y,
                text=full_line,
                anchor="nw",
                width=avail_w,
                fill=p.fg,
                font=("Segoe UI", 8 + fs, "bold"),
            )
            bb = self.bbox(lbl_id)
            bar_y0 = (bb[3] if bb else cur_y + 16) + 4
            bar_y1 = bar_y0 + 11 + fs
            self.create_rectangle(left, bar_y0, right, bar_y1, fill=p.surface_alt, outline=p.border)
            fill_w = max(2.0, avail_w * max(0.0, min(100.0, pct)) / 100.0)
            self.create_rectangle(left, bar_y0, left + fill_w, bar_y1, fill=color, outline="")
            cur_y = bar_y1 + 10
            if cur_y > bottom - 10:
                break


class NatureImagePreviewCanvas(tk.Canvas):
    """Viser naturbildet med høykontrast-skannelinje og klippingsfri nedskalering."""

    def __init__(self, master: tk.Widget, palette: ThemePalette, font_scale: int = 0, **kwargs):
        super().__init__(master, bg=palette.plot_bg, highlightthickness=1, highlightbackground=palette.border, **kwargs)
        self.palette = palette
        self.font_scale = font_scale
        self.loaded_img: Optional[LoadedImage] = None
        self.orientation = "horizontal"
        self.position_pct = 50.0
        self.badge_text = ""
        self._photo: Optional[tk.PhotoImage] = None
        self._disp_ref: Optional[tk.PhotoImage] = None
        self.bind("<Configure>", lambda _e: self.redraw())

    def set_theme(self, palette: ThemePalette, font_scale: int = 0, _thick: bool = False) -> None:
        self.palette = palette
        self.font_scale = font_scale
        self.configure(bg=palette.plot_bg, highlightbackground=palette.border)
        self.redraw()

    def set_image(self, img: LoadedImage, orientation: str, position_pct: float, badge_text: str = "") -> None:
        self.loaded_img = img
        self.orientation = orientation
        self.position_pct = position_pct
        self.badge_text = badge_text
        self._photo = None
        self.redraw()

    def _build_scaled_photo(self, target_w: int, target_h: int) -> Optional[tk.PhotoImage]:
        if self.loaded_img is None:
            return None
        img = self.loaded_img
        iw, ih = img.width, img.height
        scale = min(target_w / max(1, iw), target_h / max(1, ih), 1.0)
        nw = max(24, int(round(iw * scale)))
        nh = max(24, int(round(ih * scale)))

        header = f"P6 {nw} {nh} 255\n".encode("ascii")
        buf = bytearray(header)
        for y in range(nh):
            sy = min(ih - 1, int(y * ih / nh))
            src_row = img.pixels[sy]
            for x in range(nw):
                sx = min(iw - 1, int(x * iw / nw))
                r, g, b = src_row[sx]
                buf.append(r)
                buf.append(g)
                buf.append(b)
        return tk.PhotoImage(data=bytes(buf))

    def redraw(self) -> None:
        self.delete("all")
        w = max(self.winfo_width(), 220)
        h = max(self.winfo_height(), 180)
        p = self.palette
        fs = self.font_scale

        title = f"Naturbilde: {self.loaded_img.name}" if self.loaded_img else "Ingen bilde lastet"
        t_id = self.create_text(
            10, 8, text=title, anchor="nw", width=max(160, w - 20), fill=p.fg, font=("Segoe UI", 9 + fs, "bold")
        )
        tb = self.bbox(t_id)
        cur_y = (tb[3] if tb else 24) + 3
        if self.badge_text:
            b_id = self.create_text(
                10, cur_y, text=self.badge_text, anchor="nw", width=max(160, w - 20), fill=p.fg_muted, font=("Consolas", 8 + fs)
            )
            bb = self.bbox(b_id)
            cur_y = (bb[3] if bb else cur_y + 14) + 6

        if self.loaded_img is None:
            return

        avail_w = max(40, w - 24)
        avail_h = max(40, h - cur_y - 12)
        disp = self._build_scaled_photo(int(avail_w), int(avail_h))
        if disp is None:
            return
        self._disp_ref = disp

        dw, dh = disp.width(), disp.height()
        cx = w / 2
        cy = cur_y + avail_h / 2
        x0, y0 = cx - dw / 2, cy - dh / 2
        x1, y1 = cx + dw / 2, cy + dh / 2

        self.create_image(cx, cy, image=disp, anchor="center")
        self.create_rectangle(x0, y0, x1, y1, outline=p.border, width=2)

        frac = max(0.0, min(1.0, self.position_pct / 100.0))
        if self.orientation == "horizontal":
            ly = y0 + frac * dh
            self.create_line(x0, ly, x1, ly, fill="#000000", width=5)
            self.create_line(x0, ly, x1, ly, fill="#FFE600", width=2)
        elif self.orientation == "vertical":
            lx = x0 + frac * dw
            self.create_line(lx, y0, lx, y1, fill="#000000", width=5)
            self.create_line(lx, y0, lx, y1, fill="#FFE600", width=2)
        else:
            txt = "Gjennomsnitt over hele bildet"
            tid = self.create_text(
                x0 + 8, y1 - 8, text=txt, anchor="sw", fill="#FFFFFF", font=("Segoe UI", 8 + fs, "bold")
            )
            bb = self.bbox(tid)
            if bb:
                bid = self.create_rectangle(bb[0] - 5, bb[1] - 3, bb[2] + 5, bb[3] + 3, fill="#0F172A", outline="#FFE600")
                self.tag_raise(tid, bid)
