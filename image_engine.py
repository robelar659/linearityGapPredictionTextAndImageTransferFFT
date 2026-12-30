"""Naturbilde-motor: laster PNG/JPG, tester +g(x)-g(x) & FFT på bilder og måler WCAG-kontrast."""

import math
import os
import struct
import zlib
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from contrast import best_overlay_color, contrast_ratio, wcag_grade
from gap_guesser import GuessReport, guess_exact_curvature_integral, run_all_guessers
from math_engine import LinearizationResult, analyze_vectors, fft, ifft, make_grid


try:
    from PIL import Image as _PILImage  # type: ignore
    HAS_PIL = True
except Exception:
    _PILImage = None
    HAS_PIL = False


@dataclass
class LoadedImage:
    name: str
    path: str
    width: int
    height: int
    # Rad-for-rad RGB-piksler: pixels[y][x] = (r, g, b) i 0..255
    pixels: List[List[Tuple[int, int, int]]]


@dataclass
class ImageContrastStats:
    mean_rgb: Tuple[int, int, int]
    mean_luma: float
    min_luma: float
    max_luma: float
    rms_contrast: float
    michelson_contrast: float
    recommended_overlay_hex: str
    recommended_overlay_ratio: float
    recommended_overlay_grade: str


@dataclass
class Image2DDecomposition:
    grid_w: int
    grid_h: int
    orig_luma: List[List[float]]       # 0..1
    linear_luma: List[List[float]]     # L(x, y) lineær rad-bakgrunn
    nonlinear_g: List[List[float]]     # g(x, y) ikke-lineær naturstruktur
    max_fft_err: float
    max_ifft_err: float
    psnr_db: float
    energy_linear_pct: float
    energy_nonlinear_pct: float


@dataclass
class ImageTestResult:
    image_name: str
    orientation: str                   # 'horizontal', 'vertical', 'avg_horizontal', 'avg_vertical'
    position_pct: float
    channel: str                       # 'Y', 'R', 'G', 'B'
    linearization: LinearizationResult
    guess_reports: List[GuessReport]
    active_guess: GuessReport
    contrast_stats: ImageContrastStats
    decomp_2d: Image2DDecomposition


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def _read_png_pure_python(filepath: str) -> Tuple[int, int, List[List[Tuple[int, int, int]]]]:
    """Ren Python 8-bit RGB/RGBA/Gråtone PNG-dekoder (null eksterne avhengigheter)."""
    with open(filepath, "rb") as fh:
        data = fh.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Filen er ikke en gyldig PNG-fil.")

    pos = 8
    width = height = bit_depth = color_type = 0
    idat_parts: List[bytes] = []
    palette: List[Tuple[int, int, int]] = []

    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        chunk = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _comp, _filt, interlace = struct.unpack(">IIBBBBB", chunk)
            if bit_depth != 8 or interlace != 0:
                raise ValueError("Ren-Python PNG-leser støtter 8-bit ikke-interlaced PNG (installer Pillow for andre).")
        elif ctype == b"PLTE":
            palette = [(chunk[i], chunk[i + 1], chunk[i + 2]) for i in range(0, len(chunk), 3)]
        elif ctype == b"IDAT":
            idat_parts.append(chunk)
        elif ctype == b"IEND":
            break

    raw = zlib.decompress(b"".join(idat_parts))
    bpp_map = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    if color_type not in bpp_map:
        raise ValueError(f"Ustøttet PNG fargetype: {color_type}")
    bpp = bpp_map[color_type]
    stride = width * bpp

    pixels: List[List[Tuple[int, int, int]]] = []
    prev_row = bytearray(stride)
    idx = 0
    for _y in range(height):
        filt = raw[idx]
        idx += 1
        scan = bytearray(raw[idx : idx + stride])
        idx += stride
        if filt == 1:
            for i in range(bpp, stride):
                scan[i] = (scan[i] + scan[i - bpp]) & 0xFF
        elif filt == 2:
            for i in range(stride):
                scan[i] = (scan[i] + prev_row[i]) & 0xFF
        elif filt == 3:
            for i in range(stride):
                left = scan[i - bpp] if i >= bpp else 0
                scan[i] = (scan[i] + ((left + prev_row[i]) >> 1)) & 0xFF
        elif filt == 4:
            for i in range(stride):
                left = scan[i - bpp] if i >= bpp else 0
                up = prev_row[i]
                up_left = prev_row[i - bpp] if i >= bpp else 0
                scan[i] = (scan[i] + _paeth(left, up, up_left)) & 0xFF
        prev_row = scan

        row_rgb: List[Tuple[int, int, int]] = []
        if color_type == 2:
            for x in range(0, stride, 3):
                row_rgb.append((scan[x], scan[x + 1], scan[x + 2]))
        elif color_type == 6:
            for x in range(0, stride, 4):
                row_rgb.append((scan[x], scan[x + 1], scan[x + 2]))
        elif color_type == 0:
            for x in range(stride):
                v = scan[x]
                row_rgb.append((v, v, v))
        elif color_type == 4:
            for x in range(0, stride, 2):
                v = scan[x]
                row_rgb.append((v, v, v))
        elif color_type == 3:
            for x in range(stride):
                row_rgb.append(palette[scan[x]])
        pixels.append(row_rgb)

    return width, height, pixels


def load_image(filepath: str, max_dim: int = 320) -> LoadedImage:
    """Laster naturbilde (JPG/PNG/BMP/WEBP med Pillow, eller PNG i ren Python uten Pillow)."""
    name = os.path.basename(filepath)
    if HAS_PIL and _PILImage is not None:
        img = _PILImage.open(filepath).convert("RGB")
        w, h = img.size
        if max(w, h) > max_dim:
            scale = max_dim / max(w, h)
            w, h = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
            img = img.resize((w, h))
        flat = list(img.getdata())
        pixels = [flat[r * w : (r + 1) * w] for r in range(h)]
        return LoadedImage(name=name, path=filepath, width=w, height=h, pixels=pixels)

    # Ren Python fallback for PNG (med enkel nedskalering)
    w, h, full_px = _read_png_pure_python(filepath)
    if max(w, h) > max_dim:
        scale = max_dim / max(w, h)
        nw, nh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
        pixels = []
        for y in range(nh):
            sy = min(h - 1, int(y * h / nh))
            row = [full_px[sy][min(w - 1, int(x * w / nw))] for x in range(nw)]
            pixels.append(row)
        w, h = nw, nh
    else:
        pixels = full_px
    return LoadedImage(name=name, path=filepath, width=w, height=h, pixels=pixels)


def discover_bundled_nature_images(base_dir: Optional[str] = None) -> List[Tuple[str, str]]:
    """Finner medfølgende naturbilder i assets/-mappen."""
    if base_dir is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
    assets_dir = os.path.join(base_dir, "assets")
    labels = {
        "01_norsk_fjord.png": "1. Norsk fjord & fjellspeiling",
        "02_furuskog_sollys.png": "2. Nordisk furuskog & solstråler",
        "03_havbolger_kyst.png": "3. Havbølger mot kystklipper",
    }
    found: List[Tuple[str, str]] = []
    if os.path.isdir(assets_dir):
        for fname in sorted(os.listdir(assets_dir)):
            if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                title = labels.get(fname, fname)
                found.append((title, os.path.join(assets_dir, fname)))
    return found


def _channel_value(rgb: Tuple[int, int, int], channel: str) -> float:
    r, g, b = rgb
    if channel == "R":
        return r / 255.0
    if channel == "G":
        return g / 255.0
    if channel == "B":
        return b / 255.0
    # Rec.709 luminans
    return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0


def _resample_1d(values: Sequence[float], target_len: int) -> List[float]:
    m = len(values)
    if m == target_len:
        return [float(v) for v in values]
    out: List[float] = []
    for i in range(target_len):
        pos = i * (m - 1) / (target_len - 1)
        i0 = int(math.floor(pos))
        i1 = min(m - 1, i0 + 1)
        frac = pos - i0
        out.append((1.0 - frac) * values[i0] + frac * values[i1])
    return out


def extract_image_profile(
    img: LoadedImage,
    orientation: str = "horizontal",
    position_pct: float = 50.0,
    channel: str = "Y",
    n_samples: int = 256,
) -> Tuple[List[float], List[float]]:
    """Henter et 1D-signal f(x) fra bildet i intervallet x in [-3, 3] for FFT og g(x)-gjetting."""
    pos_frac = max(0.0, min(1.0, position_pct / 100.0))
    if orientation == "horizontal":
        row_idx = min(img.height - 1, int(round(pos_frac * (img.height - 1))))
        raw = [_channel_value(px, channel) for px in img.pixels[row_idx]]
    elif orientation == "vertical":
        col_idx = min(img.width - 1, int(round(pos_frac * (img.width - 1))))
        raw = [_channel_value(img.pixels[r][col_idx], channel) for r in range(img.height)]
    elif orientation == "avg_horizontal":
        raw = [
            sum(_channel_value(img.pixels[r][c], channel) for r in range(img.height)) / img.height
            for c in range(img.width)
        ]
    else:  # avg_vertical
        raw = [
            sum(_channel_value(img.pixels[r][c], channel) for c in range(img.width)) / img.width
            for r in range(img.height)
        ]

    xs = make_grid(-3.0, 3.0, n_samples)
    f_vals = _resample_1d(raw, n_samples)
    return xs, f_vals


def compute_image_contrast_stats(img: LoadedImage) -> ImageContrastStats:
    """Beregner bildets RMS-, Michelson- og WCAG-overleggskontrast."""
    lumas: List[float] = []
    sr = sg = sb = 0
    total = img.width * img.height
    for row in img.pixels:
        for r, g, b in row:
            sr += r
            sg += g
            sb += b
            lumas.append((0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0)

    mean_l = sum(lumas) / max(1, total)
    min_l = min(lumas)
    max_l = max(lumas)
    rms_c = math.sqrt(sum((v - mean_l) ** 2 for v in lumas) / max(1, total))
    mich_c = (max_l - min_l) / (max_l + min_l + 1e-9)
    mean_rgb = (int(round(sr / total)), int(round(sg / total)), int(round(sb / total)))
    ov_hex, ov_ratio = best_overlay_color(mean_rgb)
    return ImageContrastStats(
        mean_rgb=mean_rgb,
        mean_luma=mean_l,
        min_luma=min_l,
        max_luma=max_l,
        rms_contrast=rms_c,
        michelson_contrast=mich_c,
        recommended_overlay_hex=ov_hex,
        recommended_overlay_ratio=ov_ratio,
        recommended_overlay_grade=wcag_grade(ov_ratio),
    )


def decompose_image_2d_linear_plus_g(
    img: LoadedImage, grid_w: int = 64, grid_h: int = 40, channel: str = "Y"
) -> Image2DDecomposition:
    """
    Tester +g(x)-g(x) + FFT på hele 2D-naturbildet rad for rad:
      I(x, y) = L(x, y) - g(x, y),  der L er lineær pr. rad og
      FFT(I_y) = FFT(L_y) - FFT(g_y) med eksakt IFFT-rekonstruksjon.
    """
    xs = make_grid(-3.0, 3.0, grid_w)
    orig_luma: List[List[float]] = []
    linear_luma: List[List[float]] = []
    nonlinear_g: List[List[float]] = []

    max_fft_err = 0.0
    max_ifft_err = 0.0
    mse_acc = 0.0
    e_lin = 0.0
    e_nonlin = 0.0

    for ry in range(grid_h):
        sy = min(img.height - 1, int(round(ry * (img.height - 1) / max(1, grid_h - 1))))
        raw_row = [_channel_value(px, channel) for px in img.pixels[sy]]
        f_row = _resample_1d(raw_row, grid_w)

        rep = guess_exact_curvature_integral(xs, f_row, ref_mode="least_squares")
        g_row = rep.guessed_g
        l_row = [fv + gv for fv, gv in zip(f_row, g_row)]

        fft_f = fft(f_row)
        fft_l = fft(l_row)
        fft_g = fft(g_row)
        fft_diff = [a - b for a, b in zip(fft_l, fft_g)]
        f_rec = [v.real for v in ifft(fft_diff)]

        row_fft_err = max(abs(a - b) for a, b in zip(fft_f, fft_diff))
        row_ifft_err = max(abs(a - b) for a, b in zip(f_row, f_rec))
        max_fft_err = max(max_fft_err, row_fft_err)
        max_ifft_err = max(max_ifft_err, row_ifft_err)
        mse_acc += sum((a - b) ** 2 for a, b in zip(f_row, f_rec))

        # Varians-energi i lineær trend vs. ikke-lineær naturstruktur
        mean_f = sum(f_row) / grid_w
        e_lin += sum((lv - mean_f) ** 2 for lv in l_row)
        e_nonlin += sum(gv * gv for gv in g_row)

        orig_luma.append(f_row)
        linear_luma.append(l_row)
        nonlinear_g.append(g_row)

    mse = mse_acc / (grid_w * grid_h)
    psnr = 300.0 if mse < 1e-30 else 10.0 * math.log10(1.0 / mse)
    e_tot = e_lin + e_nonlin + 1e-15
    return Image2DDecomposition(
        grid_w=grid_w,
        grid_h=grid_h,
        orig_luma=orig_luma,
        linear_luma=linear_luma,
        nonlinear_g=nonlinear_g,
        max_fft_err=max_fft_err,
        max_ifft_err=max_ifft_err,
        psnr_db=psnr,
        energy_linear_pct=100.0 * e_lin / e_tot,
        energy_nonlinear_pct=100.0 * e_nonlin / e_tot,
    )


def analyze_nature_image(
    img: LoadedImage,
    orientation: str = "horizontal",
    position_pct: float = 50.0,
    channel: str = "Y",
    method_key: str = "auto",
    n_samples: int = 256,
    ref_mode: str = "least_squares",
) -> ImageTestResult:
    """Full pipeline for et naturbilde: profil -> g(x)-gjetting -> +g(x)-g(x) -> FFT/CRT -> 2D-dekomponering."""
    xs, f_vals = extract_image_profile(
        img, orientation=orientation, position_pct=position_pct, channel=channel, n_samples=n_samples
    )
    reports = run_all_guessers(xs, f_vals, ref_mode=ref_mode)
    if method_key == "auto":
        active = reports[0]
    else:
        active = next((r for r in reports if r.method_key == method_key), reports[0])

    lin_res = analyze_vectors(xs, f_vals, active.guessed_g, alpha=1.0, ref_mode=ref_mode)
    c_stats = compute_image_contrast_stats(img)
    decomp = decompose_image_2d_linear_plus_g(img, grid_w=64, grid_h=40, channel=channel)

    return ImageTestResult(
        image_name=img.name,
        orientation=orientation,
        position_pct=position_pct,
        channel=channel,
        linearization=lin_res,
        guess_reports=reports,
        active_guess=active,
        contrast_stats=c_stats,
        decomp_2d=decomp,
    )
