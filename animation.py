import copy
import os
import re
import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

try:
  import matplotlib.pyplot as plt
  from matplotlib.animation import FuncAnimation

  HAS_MATPLOTLIB = True
except ImportError:
  plt = None
  FuncAnimation = None
  HAS_MATPLOTLIB = False

try:
  import arabic_reshaper

  HAS_ARABIC_SHAPER = True
except ImportError:
  HAS_ARABIC_SHAPER = False

try:
  from bidi.algorithm import get_display

  HAS_BIDI = True
except ImportError:
  HAS_BIDI = False

import background11 as bg
import characters as ch
import objects as obj
import main as scene_mod

WIDTH, HEIGHT = 1000, 700
MODE = "day"
TOTAL_FRAMES = 120
FPS = 20

# حدود مسار العجلة داخل الكادر حتى لا تخرج خارج الشاشة
BICYCLE_MIN_X = 760.0
BICYCLE_MAX_X = 955.0
BICYCLE_SPEED = 2.0


def _rotate_pts(pts, cx, cy, angle_rad):
  c, s = np.cos(angle_rad), np.sin(angle_rad)
  return [
      (cx + (x - cx) * c - (y - cy) * s, cy + (x - cx) * s + (y - cy) * c)
      for x, y in pts
  ]


def _bounded_bicycle_x(frame, speed=BICYCLE_SPEED, min_x=BICYCLE_MIN_X, max_x=BICYCLE_MAX_X):
  span = max(1.0, max_x - min_x)
  tri = (2.0 / np.pi) * np.arcsin(np.sin(0.03 * frame * speed))
  t = 0.5 * (tri + 1.0)
  return min_x + t * span


def _kite_offset(frame, cx=92, cy=261):
  kx = cx + 18.0 * np.sin(0.08 * frame)
  ky = cy + 10.0 * np.cos(0.10 * frame)
  return kx, ky, kx - cx, ky - cy


def animate_clouds(canvas, frame, speed=1.1):
  clouds_config = [
      (155.0, 115.0, 0.95),
      (310.0, 85.0, 0.70),
      (470.0, 145.0, 0.80),
      (810.0, 110.0, 0.85),
      (562.0, 234.0, 0.86),
  ]
  margin = 120.0
  span = WIDTH + 2.0 * margin
  for idx, (x0, y0, sc) in enumerate(clouds_config):
    x_pos = ((x0 + frame * speed * (0.65 + 0.25 * sc) + margin) % span) - margin
    y_pos = y0 + 1.5 * np.sin(0.06 * frame + idx)
    bg.draw_single_cloud(canvas, x_pos, y_pos, scale=sc)


def animate_water_ripples(canvas, frame):
  left_bank = bg.cubic_bezier_curve(
      (581, 420), (470, 465), (405, 535), (535, HEIGHT - 1), steps=160
  )
  right_bank = bg.cubic_bezier_curve(
      (589, 420), (515, 470), (495, 540), (725, HEIGHT - 1), steps=160
  )
  ripple_specs = [
      (0.28, -0.35, 0.25, 4.0),
      (0.42, -0.15, 0.45, 6.0),
      (0.56, -0.45, 0.15, 9.0),
      (0.70, -0.20, 0.48, 12.0),
      (0.83, -0.50, 0.10, 14.0),
      (0.92, -0.10, 0.52, 16.0),
  ]
  for idx, (frac, start_off, end_off, wave_h) in enumerate(ripple_specs):
    moving_frac = (frac + 0.002 * frame) % 0.72 + 0.24
    pos_idx = min(int(moving_frac * 160), 159)
    lx, ly = left_bank[pos_idx]
    rx, ry = right_bank[pos_idx]
    cx = 0.5 * (lx + rx)
    half_w = 0.5 * (rx - lx)
    cy = 0.5 * (ly + ry) + 1.4 * np.sin(0.09 * frame + idx)
    phase = 0.08 * frame + idx * 0.9
    x0 = cx + start_off * half_w
    x3 = cx + end_off * half_w
    x1 = x0 + 0.33 * (x3 - x0)
    x2 = x0 + 0.66 * (x3 - x0)
    ripple = bg.cubic_bezier_curve(
        (x0, cy),
        (x1, cy - wave_h * 0.35 * np.sin(phase)),
        (x2, cy + wave_h * 0.35 * np.sin(phase)),
        (x3, cy),
        steps=35,
    )
    bg.draw_polyline(canvas, ripple, [0.80, 0.94, 1.0])


def draw_hunter_reflection_in_water(
    canvas, frame, ox=295.0, oy=455.0, scale=0.30, water_y=515.0
):
  bg_ref = bg.create_canvas(WIDTH, HEIGHT)
  bg.draw_sky(bg_ref)
  bg.draw_sun(bg_ref)
  bg.draw_ground(bg_ref)
  bg.draw_river(bg_ref)

  hunter_layer = bg_ref.copy()
  ch.draw_hunter(hunter_layer, ox=ox, oy=oy, scale=scale)

  diff = np.linalg.norm(hunter_layer - bg_ref, axis=2) > 0.04
  ys, xs = np.where(diff)
  if len(ys) == 0:
    return

  y_top, y_bot = ys.min(), ys.max()
  x_left, x_right = max(0, xs.min() - 2), min(WIDTH, xs.max() + 3)

  patch = hunter_layer[y_top : y_bot + 1, x_left:x_right]
  patch_mask = diff[y_top : y_bot + 1, x_left:x_right]
  flipped = patch[::-1, :, :]
  flipped_mask = patch_mask[::-1, :]

  river_mask = np.zeros((HEIGHT, WIDTH, 1), dtype=float)
  lb = bg.cubic_bezier_curve(
      (581, 420), (470, 465), (405, 535), (535, HEIGHT - 1), steps=160
  )
  rb = bg.cubic_bezier_curve(
      (589, 420), (515, 470), (495, 540), (725, HEIGHT - 1), steps=160
  )
  bg.fill_polygon_scanline(river_mask, lb + list(reversed(rb)), 1.0)
  in_river = river_mask[:, :, 0] > 0.5

  water_tint = np.array([0.20, 0.56, 0.86])
  h_p, w_p, _ = flipped.shape

  for r in range(h_p):
    wave_shift = int(round(3.0 * np.sin(0.14 * frame + r * 0.25)))
    dst_y = int(round(water_y + r * 0.72))
    if not (0 <= dst_y < HEIGHT):
      continue
    fade = max(0.10, 0.42 * (1.0 - r / max(h_p, 1)))
    for c in range(w_p):
      if not flipped_mask[r, c]:
        continue
      dst_x = x_left + c + wave_shift
      if 0 <= dst_x < WIDTH and in_river[dst_y, dst_x]:
        ref_col = 0.65 * flipped[r, c] + 0.35 * water_tint
        canvas[dst_y, dst_x] = (1.0 - fade) * canvas[dst_y, dst_x] + fade * ref_col


def _draw_animated_rod_mirrored(canvas, grip_x, grip_y, scale, frame):
  sway_grip_x = grip_x + 2.5 * np.sin(0.10 * frame)
  sway_grip_y = grip_y + 1.8 * np.cos(0.10 * frame)

  gx = int(round(sway_grip_x))
  gy = int(round(sway_grip_y))

  layer = np.zeros_like(canvas)
  obj.draw_fishing_rod(
      layer,
      base_x=gx,
      base_y=gy,
      scale=scale,
      mode=MODE,
  )

  ys, xs = np.where(np.any(layer > 0, axis=2))
  if len(xs) == 0:
    return

  x0, x1 = int(xs.min()), int(xs.max()) + 1
  y0, y1 = int(ys.min()), int(ys.max()) + 1

  crop = layer[y0:y1, x0:x1][:, ::-1, :]
  mask = np.any(crop > 0, axis=2)

  dest_x0 = 2 * gx - x1
  dest_x1 = dest_x0 + crop.shape[1]

  cx0 = max(dest_x0, 0)
  cx1 = min(dest_x1, canvas.shape[1])
  if cx1 <= cx0:
    return

  crop = crop[:, cx0 - dest_x0 : cx1 - dest_x0]
  mask = mask[:, cx0 - dest_x0 : cx1 - dest_x0]

  h_c, w_c, _ = crop.shape
  for r in range(h_c):
    dst_y = y0 + r
    if not (0 <= dst_y < canvas.shape[0]):
      continue
    tip_factor = abs(dst_y - gy) / max(h_c, 1)
    tip_shift = int(round(3.5 * np.sin(0.12 * frame) * tip_factor))
    for c in range(w_c):
      if not mask[r, c]:
        continue
      dst_x = cx0 + c + tip_shift
      if 0 <= dst_x < canvas.shape[1]:
        canvas[dst_y, dst_x] = crop[r, c]


def animate_swing(canvas, frame, base_x=345, base_y=415, scale=0.82, mode=MODE):
  obj.draw_swing(canvas, base_x=base_x, base_y=base_y, scale=scale, mode=mode)
  top_y = base_y - 86.0 * scale
  beam_h = max(4.2, 6.2 * scale)
  pivot_x = base_x
  pivot_y = top_y + beam_h * 0.35
  angle = 0.11 * np.sin(0.08 * frame)

  rope_col = [0.34, 0.14, 0.22] if mode == "day" else [0.18, 0.08, 0.12]
  seat_col = [0.66, 0.22, 0.36] if mode == "day" else [0.36, 0.12, 0.20]
  slat_col = [0.98, 0.77, 0.62] if mode == "day" else [0.56, 0.42, 0.34]

  for rx_off in (-18.0 * scale, 18.0 * scale):
    rope = _rotate_pts(
        [(base_x + rx_off, pivot_y), (base_x + rx_off, base_y - 25.0 * scale)],
        pivot_x,
        pivot_y,
        angle,
    )
    obj._fill_thick_segment(
        canvas,
        rope[0][0],
        rope[0][1],
        rope[1][0],
        rope[1][1],
        max(1.6, 2.0 * scale),
        rope_col,
    )

  seat_poly = _rotate_pts(
      [
          (base_x - 22.0 * scale, base_y - 27.0 * scale),
          (base_x + 22.0 * scale, base_y - 27.0 * scale),
          (base_x + 20.0 * scale, base_y - 21.0 * scale),
          (base_x - 20.0 * scale, base_y - 21.0 * scale),
      ],
      pivot_x,
      pivot_y,
      angle,
  )
  obj.fill_polygon_scanline(canvas, seat_poly, seat_col)
  obj._fill_thick_segment(
      canvas,
      seat_poly[0][0],
      seat_poly[0][1],
      seat_poly[1][0],
      seat_poly[1][1],
      max(2.0, 2.8 * scale),
      slat_col,
  )


def animate_kite(canvas, frame, cx=92, cy=261, scale=0.62, mode=MODE):
  kx, ky, dx_f, dy_f = _kite_offset(frame, cx=cx, cy=cy)

  layer = np.zeros_like(canvas)
  obj.draw_kite(layer, cx=int(round(cx)), cy=int(round(cy)), scale=scale, mode=mode)

  ys, xs = np.where(np.any(layer > 0, axis=2))
  if len(xs) == 0:
    obj.draw_kite(canvas, cx=kx, cy=ky, scale=scale, mode=mode)
    return

  x0, x1 = int(xs.min()), int(xs.max()) + 1
  y0, y1 = int(ys.min()), int(ys.max()) + 1
  patch = layer[y0:y1, x0:x1]
  mask = np.any(patch > 0, axis=2)

  dx = int(round(dx_f))
  dy = int(round(dy_f))

  for r in range(patch.shape[0]):
    dst_y = y0 + r + dy
    if not (0 <= dst_y < canvas.shape[0]):
      continue
    for c in range(patch.shape[1]):
      if not mask[r, c]:
        continue
      dst_x = x0 + c + dx
      if 0 <= dst_x < canvas.shape[1]:
        canvas[dst_y, dst_x] = patch[r, c]


def _draw_shifted_character(
    canvas, draw_fn, base_kwargs, dx=0.0, dy=0.0, sway_rad=0.0, pad_x=140, pad_y=180
):
  x_key = "cx" if "cx" in base_kwargs else "ox"
  y_key = "cy" if "cy" in base_kwargs else "oy"
  bx = float(base_kwargs[x_key])
  by = float(base_kwargs[y_key])

  left = max(0, int(np.floor(bx - pad_x)))
  right = min(WIDTH, int(np.ceil(bx + pad_x)))
  top = max(0, int(np.floor(by - pad_y)))
  bot = min(HEIGHT, int(np.ceil(by + 170)))
  if right <= left or bot <= top:
    draw_fn(canvas, **base_kwargs)
    return

  bg_crop = canvas[top:bot, left:right].copy()
  shifted_kwargs = dict(base_kwargs)
  shifted_kwargs[x_key] = bx - left
  shifted_kwargs[y_key] = by - top

  temp_full = bg_crop.copy()
  draw_fn(temp_full, **shifted_kwargs)

  diff = np.linalg.norm(temp_full - bg_crop, axis=2) > 0.015
  ys, xs = np.where(diff)
  if len(ys) == 0:
    return

  # تثبيت نقطة الارتكاز أسفل القدمين حتى تظل الرجلان كاملتين ومثبتتين على الأرض
  pivot_x = float(np.mean(xs))
  pivot_y = float(np.max(ys))

  c, s = np.cos(sway_rad), np.sin(sway_rad)

  # رسم من الأعلى للأسفل ثم تحديد أسفل القدمين بدقة ليظهرا بالكامل دون قص
  order = np.argsort(ys)
  for idx in order:
    r, col = int(ys[idx]), int(xs[idx])
    rx = col - pivot_x
    ry = r - pivot_y
    rot_x = pivot_x + rx * c - ry * s
    rot_y = pivot_y + rx * s + ry * c

    dst_x = int(round(left + rot_x + dx))
    dst_y = int(round(top + rot_y + dy))
    if 0 <= dst_x < WIDTH and 0 <= dst_y < HEIGHT:
      canvas[dst_y, dst_x] = temp_full[r, col]


def _draw_bicycle_with_spokes(canvas, base_x, base_y, scale, mode, frame):
  obj.draw_bicycle(canvas, base_x=base_x, base_y=base_y, scale=scale, mode=mode)

  wheel_r = int(round(20 * scale))
  wheel_y = int(round(base_y - wheel_r))
  back_wx = int(round(base_x - 28 * scale))
  front_wx = int(round(base_x + 28 * scale))
  inner_r = max(3, int(round(wheel_r - 4.2 * scale)))
  spin_angle = (frame * BICYCLE_SPEED / max(wheel_r * scale, 1.0)) * 2.0

  rim_col = [0.78, 0.81, 0.85] if mode == "day" else [0.45, 0.48, 0.52]
  hub_col = [0.12, 0.14, 0.17] if mode == "day" else [0.06, 0.07, 0.09]

  for wx in [back_wx, front_wx]:
    for k in range(6):
      ang = k * (np.pi / 6.0) + spin_angle
      ex = wx + inner_r * np.cos(ang)
      ey = wheel_y + inner_r * np.sin(ang)
      obj._fill_thick_segment(
          canvas, wx, wheel_y, ex, ey, max(1.6, 1.8 * scale), rim_col
      )
    obj.fill_circle(canvas, wx, wheel_y, max(2, int(round(3.2 * scale))), hub_col)


def _load_arabic_capable_font(size=17):
  candidates = [
      "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
      "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
      "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Bold.ttf",
      "/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf",
      "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
  ]
  for path in candidates:
    if os.path.exists(path):
      try:
        return ImageFont.truetype(path, size=size)
      except OSError:
        continue

  font_root = "/usr/share/fonts"
  if os.path.isdir(font_root):
    for root, _, files in os.walk(font_root):
      for fname in sorted(files):
        low = fname.lower()
        if low.endswith((".ttf", ".otf")) and ("arabic" in low or "noto" in low):
          full_path = os.path.join(root, fname)
          try:
            return ImageFont.truetype(full_path, size=size)
          except OSError:
            continue

  return ImageFont.load_default()


def _contains_arabic(s):
  return bool(re.search(r"[؀-ۿ]", s))


def _fallback_shape_and_rtl(text):
  # جدول أشكال الحروف العربية (منعزل، بداية، وسط، نهاية) كبديل احتياطي إذا لم تتوفر المكتبات
  forms = {
      'ء': ('\ufe80', None, None, None),
      'آ': ('\ufe81', None, None, '\ufe82'),
      'أ': ('\ufe83', None, None, '\ufe84'),
      'ؤ': ('\ufe85', None, None, '\ufe86'),
      'إ': ('\ufe87', None, None, '\ufe88'),
      'ئ': ('\ufe89', '\ufe8b', '\ufe8c', '\ufe8a'),
      'ا': ('\ufe8d', None, None, '\ufe8e'),
      'ب': ('\ufe8f', '\ufe91', '\ufe92', '\ufe90'),
      'ة': ('\ufe93', None, None, '\ufe94'),
      'ت': ('\ufe95', '\ufe97', '\ufe98', '\ufe96'),
      'ث': ('\ufe99', '\ufe9b', '\ufe9c', '\ufe9a'),
      'ج': ('\ufe9d', '\ufe9f', '\ufea0', '\ufe9e'),
      'ح': ('\ufea1', '\ufea3', '\ufea4', '\ufea2'),
      'خ': ('\ufea5', '\ufea7', '\ufea8', '\ufea6'),
      'د': ('\ufea9', None, None, '\ufeaa'),
      'ذ': ('\ufeab', None, None, '\ufeac'),
      'ر': ('\ufead', None, None, '\ufeae'),
      'ز': ('\ufeaf', None, None, '\ufeb0'),
      'س': ('\ufeb1', '\ufeb3', '\ufeb4', '\ufeb2'),
      'ش': ('\ufeb5', '\ufeb7', '\ufeb8', '\ufeb6'),
      'ص': ('\ufeb9', '\ufebb', '\ufebc', '\ufeba'),
      'ض': ('\ufebd', '\ufebf', '\ufec0', '\ufebe'),
      'ط': ('\ufec1', '\ufec3', '\ufec4', '\ufec2'),
      'ظ': ('\ufec5', '\ufec7', '\ufec8', '\ufec6'),
      'ع': ('\ufec9', '\ufecb', '\ufecc', '\ufeca'),
      'غ': ('\ufecd', '\ufecf', '\ufed0', '\ufece'),
      'ف': ('\ufed1', '\ufed3', '\ufed4', '\ufed2'),
      'ق': ('\ufed5', '\ufed7', '\ufed8', '\ufed6'),
      'ك': ('\ufed9', '\ufedb', '\ufedc', '\ufeda'),
      'ل': ('\ufedd', '\ufedf', '\ufee0', '\ufede'),
      'م': ('\ufee1', '\ufee3', '\ufee4', '\ufee2'),
      'ن': ('\ufee5', '\ufee7', '\ufee8', '\ufee6'),
      'ه': ('\ufee9', '\ufeeb', '\ufeec', '\ufeea'),
      'و': ('\ufeed', None, None, '\ufeee'),
      'ى': ('\ufeef', None, None, '\ufef0'),
      'ي': ('\ufef1', '\ufef3', '\ufef4', '\ufef2'),
      'لا': ('\fefb', None, None, '\fefc'),
      'لآ': ('\fef5', None, None, '\fef6'),
      'لأ': ('\fef7', None, None, '\fef8'),
      'لإ': ('\fef9', None, None, '\fefa'),
  }
  non_joining_after = set('ءآأؤإاةدذرزوى\ufef5\ufef7\ufef9\fefb')
  joining_chars = set(forms.keys()) - {'لا', 'لآ', 'لأ', 'لإ'}

  # دمج اللام مع الألف إذا أتت بعدها
  tokens = []
  i = 0
  lam_alef_map = {'ا': 'لا', 'آ': 'لآ', 'أ': 'لأ', 'إ': 'لإ'}
  while i < len(text):
    if text[i] == 'ل' and i + 1 < len(text) and text[i + 1] in lam_alef_map:
      tokens.append(lam_alef_map[text[i + 1]])
      i += 2
    else:
      tokens.append(text[i])
      i += 1

  out = []
  n = len(tokens)
  for idx, ch_tok in enumerate(tokens):
    if ch_tok not in forms:
      out.append(ch_tok)
      continue
    prev_tok = tokens[idx - 1] if idx > 0 else None
    next_tok = tokens[idx + 1] if idx + 1 < n else None

    prev_connects = (
        prev_tok in joining_chars and prev_tok not in non_joining_after
    )
    next_connects = (
        next_tok in joining_chars or next_tok in {'لا', 'لآ', 'لأ', 'لإ'}
    ) and (ch_tok not in non_joining_after)

    iso, init, med, fin = forms[ch_tok]
    if prev_connects and next_connects and med:
      out.append(med)
    elif prev_connects and fin:
      out.append(fin)
    elif next_connects and init:
      out.append(init)
    else:
      out.append(iso)

  # عكس ترتيب الرموز لتظهر من اليمين إلى اليسار عند رسمها من اليسار لليمين في PIL
  return "".join(reversed(out))


def _format_arabic_text(text):
  if not text:
    return text
  if features.check("raqm"):
    return text
  if _contains_arabic(text):
    if HAS_ARABIC_SHAPER:
      try:
        shaped = arabic_reshaper.reshape(text)
        if HAS_BIDI:
          return get_display(shaped)
        return "".join(reversed(shaped))
      except Exception:
        pass
    return _fallback_shape_and_rtl(text)
  return text


def _default_bubble_positions(L):
  bx = float(L["bicycle"]["base_x"])
  by = float(L["bicycle"]["base_y"])
  return [
      (float(L["playing_boy"]["cx"]), float(L["playing_boy"]["cy"]) - 95.0),
      (float(L["red_boy"]["cx"]), float(L["red_boy"]["cy"]) - 95.0),
      (float(L["fisherman"]["ox"]), float(L["fisherman"]["oy"]) - 90.0),
      (float(L["boy"]["cx"]), float(L["boy"]["cy"]) - 105.0),
      (min(bx, WIDTH - 95.0), by - 125.0),
  ]


def _extract_bubble_entries(L):
  bubbles = getattr(scene_mod, "SPEECH_BUBBLES", None)
  fallback_pos = _default_bubble_positions(L)
  entries = []

  if bubbles:
    for idx, item in enumerate(bubbles):
      if isinstance(item, dict):
        text = str(item.get("text") or item.get("msg") or "").strip()
        if not text:
          continue
        if "x" in item and "y" in item:
          x, y = float(item["x"]), float(item["y"])
        else:
          x, y = fallback_pos[min(idx, len(fallback_pos) - 1)]
        entries.append((x, y, text))
      elif isinstance(item, (list, tuple)):
        arabic_strs = [
            str(v).strip()
            for v in item
            if isinstance(v, str) and _contains_arabic(v)
        ]
        other_strs = [
            str(v).strip()
            for v in item
            if isinstance(v, str) and not _contains_arabic(v)
        ]
        text = (
            arabic_strs[0]
            if arabic_strs
            else (other_strs[-1] if other_strs else "")
        )
        if not text:
          continue

        nums = [
            float(v)
            for v in item
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        ]
        if len(nums) >= 2:
          x, y = nums[0], nums[1]
        else:
          x, y = fallback_pos[min(idx, len(fallback_pos) - 1)]
        entries.append((x, y, text))

  if not entries:
    defaults = [
        "هاهاها",
        "هاهاها",
        "السمك كتير النهارده",
        "الجو جميل اوي",
        "يلا نفطر هنا",
    ]
    for (x, y), txt in zip(fallback_pos, defaults):
      entries.append((x, y, txt))

  return entries


def _draw_bubbles_arabic_safe(pil_img, L):
  entries = _extract_bubble_entries(L)
  if not entries:
    return

  draw = ImageDraw.Draw(pil_img)
  font = _load_arabic_capable_font(size=17)

  for x, y, raw_text in entries:
    text = _format_arabic_text(raw_text)
    if not text:
      continue

    pad_x, pad_y, radius = 12.0, 6.0, 14.0
    bg_color = (255, 255, 255)
    border_color = (35, 35, 35)
    text_color = (15, 15, 15)

    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]

    half_box_w = tw / 2.0 + pad_x
    clamped_x = min(max(x, half_box_w + 6.0), WIDTH - half_box_w - 6.0)

    left = clamped_x - tw / 2.0 - pad_x
    top = y - th / 2.0 - pad_y
    right = clamped_x + tw / 2.0 + pad_x
    bottom = y + th / 2.0 + pad_y

    if hasattr(draw, "rounded_rectangle"):
      draw.rounded_rectangle(
          [left, top, right, bottom],
          radius=radius,
          fill=bg_color,
          outline=border_color,
          width=2,
      )
    else:
      draw.rectangle(
          [left, top, right, bottom],
          fill=bg_color,
          outline=border_color,
          width=2,
      )

    tail_x = min(max(x, left + 12.0), right - 12.0)
    tail_tip = (tail_x, min(HEIGHT - 5, bottom + 10))
    tail_poly = [
        (tail_x - 6, bottom - 1),
        (tail_x + 6, bottom - 1),
        tail_tip,
    ]
    draw.polygon(tail_poly, fill=bg_color, outline=border_color)

    tx = clamped_x - (bbox[0] + bbox[2]) / 2.0
    ty = y - (bbox[1] + bbox[3]) / 2.0
    draw.text((tx, ty), text, font=font, fill=text_color)


def build_animated_layout(frame):
  L = copy.deepcopy(scene_mod.LAYOUT)

  # حركة العجلة كما هي بدون تغيير
  L["bicycle"]["base_x"] = _bounded_bicycle_x(
      frame, speed=BICYCLE_SPEED, min_x=BICYCLE_MIN_X, max_x=BICYCLE_MAX_X
  )
  L["bicycle"]["base_y"] = scene_mod.LAYOUT["bicycle"]["base_y"] - 1.5 * abs(
      np.sin(0.12 * frame)
  )

  # الولدين اللي لابسين أحمر وأخضر يجروا
  L["red_boy"]["cx"] = scene_mod.LAYOUT["red_boy"]["cx"] + 16.0 * np.sin(
      0.08 * frame
  )
  L["red_boy"]["cy"] = scene_mod.LAYOUT["red_boy"]["cy"] - 6.0 * abs(
      np.sin(0.18 * frame)
  )

  L["playing_boy"]["cx"] = scene_mod.LAYOUT["playing_boy"]["cx"] + 15.0 * np.sin(
      0.08 * frame + 0.7
  )
  L["playing_boy"]["cy"] = scene_mod.LAYOUT["playing_boy"]["cy"] - 5.5 * abs(
      np.sin(0.18 * frame + 0.7)
  )

  # اللي ماسك الطيارة يتحرك مع حركة الطيارة
  _, _, kite_dx, kite_dy = _kite_offset(
      frame,
      cx=scene_mod.LAYOUT["kite"]["cx"],
      cy=scene_mod.LAYOUT["kite"]["cy"],
  )
  L["camera_boy"]["ox"] = scene_mod.LAYOUT["camera_boy"]["ox"] + 0.35 * kite_dx
  L["camera_boy"]["oy"] = (
      scene_mod.LAYOUT["camera_boy"]["oy"]
      + 0.25 * kite_dy
      - 2.2 * abs(np.sin(0.12 * frame))
  )

  # الولد والبنت يتحركوا
  L["boy"]["cx"] = scene_mod.LAYOUT["boy"]["cx"] + 5.5 * np.sin(0.07 * frame)
  L["boy"]["cy"] = scene_mod.LAYOUT["boy"]["cy"] - 2.5 * abs(
      np.sin(0.14 * frame)
  )

  L["girl"]["cx"] = scene_mod.LAYOUT["girl"]["cx"] + 5.0 * np.sin(
      0.07 * frame + 1.1
  )
  L["girl"]["cy"] = scene_mod.LAYOUT["girl"]["cy"] - 2.5 * abs(
      np.sin(0.14 * frame + 1.1)
  )

  return L


def render_frame(frame):
  L = build_animated_layout(frame)
  canvas = bg.create_canvas(WIDTH, HEIGHT)

  bg.draw_sky(canvas)
  bg.draw_sun(canvas)
  animate_clouds(canvas, frame)
  bg.draw_ground(canvas)
  bg.draw_river(canvas)
  animate_water_ripples(canvas, frame)
  bg.draw_trees(canvas)
  draw_hunter_reflection_in_water(
      canvas,
      frame,
      ox=L["fisherman"]["ox"],
      oy=L["fisherman"]["oy"],
      scale=L["fisherman"]["scale"],
      water_y=515.0,
  )

  obj.draw_bridge(canvas, mode=MODE, **L["bridge"])
  obj.draw_picnic_blanket(canvas, mode=MODE, **L["blanket"])
  animate_kite(canvas, frame, mode=MODE, **L["kite"])

  fx = L["fisherman"]["ox"]
  fy = L["fisherman"]["oy"]
  seat = dict(
      base_x=fx + scene_mod.SEAT_OFFSET[0],
      base_y=fy + scene_mod.SEAT_OFFSET[1],
      scale=scene_mod.SEAT_SCALE,
  )
  grip = (
      fx + scene_mod.ROD_GRIP_OFFSET[0],
      fy + scene_mod.ROD_GRIP_OFFSET[1],
  )

  bx = L["bicycle"]["base_x"]
  by = L["bicycle"]["base_y"]
  rider = dict(
      ox=bx + scene_mod.RIDER_OFFSET[0],
      oy=by + scene_mod.RIDER_OFFSET[1],
      scale=scene_mod.RIDER_SCALE,
      facing=1.0,
  )

  def fisherman_group():
    obj.draw_bench(canvas, mode=MODE, facing="right", **seat)
    ch.draw_hunter(canvas, **L["fisherman"])
    _draw_animated_rod_mirrored(
        canvas, grip[0], grip[1], scene_mod.ROD_SCALE, frame
    )

  def cyclist_group():
    _draw_bicycle_with_spokes(canvas, frame=frame, mode=MODE, **L["bicycle"])
    ch.draw_rider(canvas, **rider)

  red_sway = 0.08 * np.cos(0.18 * frame)
  green_sway = 0.08 * np.cos(0.18 * frame + 0.7)
  kite_holder_sway = 0.05 * np.sin(0.10 * frame)
  boy_sway = 0.05 * np.sin(0.14 * frame)
  girl_sway = 0.05 * np.cos(0.14 * frame + 1.1)

  items = [
      (
          L["bench_back"]["base_y"],
          lambda: obj.draw_bench(canvas, mode=MODE, **L["bench_back"]),
      ),
      (
          L["camera_boy"]["oy"] + scene_mod.FEET_OFFSET["camera_boy"],
          lambda: _draw_shifted_character(
              canvas,
              ch.draw_boy_cap_camera_pose,
              L["camera_boy"],
              sway_rad=kite_holder_sway,
          ),
      ),
      (
          L["swing"]["base_y"],
          lambda: animate_swing(canvas, frame, mode=MODE, **L["swing"]),
      ),
      (by, cyclist_group),
      (seat["base_y"], fisherman_group),
      (
          L["boy"]["cy"] + scene_mod.FEET_OFFSET["boy"],
          lambda: _draw_shifted_character(
              canvas, ch.draw_boy, L["boy"], sway_rad=boy_sway
          ),
      ),
      (
          L["girl"]["cy"] + scene_mod.FEET_OFFSET["girl"],
          lambda: _draw_shifted_character(
              canvas, ch.draw_girl, L["girl"], sway_rad=girl_sway
          ),
      ),
      (
          L["bench_front"]["base_y"],
          lambda: obj.draw_bench(canvas, mode=MODE, **L["bench_front"]),
      ),
      (
          L["red_boy"]["cy"] + scene_mod.FEET_OFFSET["red_boy"],
          lambda: _draw_shifted_character(
              canvas,
              ch.draw_redshirt_character,
              L["red_boy"],
              sway_rad=red_sway,
          ),
      ),
      (
          L["playing_boy"]["cy"] + scene_mod.FEET_OFFSET["playing_boy"],
          lambda: _draw_shifted_character(
              canvas,
              ch.draw_playing_boy,
              L["playing_boy"],
              sway_rad=green_sway,
          ),
      ),
  ]

  for _, draw in sorted(items, key=lambda it: it[0]):
    draw()

  frame_rgb = np.clip(canvas, 0.0, 1.0)
  if getattr(scene_mod, "SHOW_BUBBLES", False):
    pil_img = Image.fromarray(np.round(frame_rgb * 255.0).astype(np.uint8))
    _draw_bubbles_arabic_safe(pil_img, L)
    frame_rgb = np.asarray(pil_img, dtype=float) / 255.0

  return frame_rgb


def save_animation(
    output_path="scene_animation.gif", total_frames=TOTAL_FRAMES, fps=FPS
):
  frames = []
  for f in range(total_frames):
    rgb = render_frame(f)
    frames.append(Image.fromarray(np.round(rgb * 255.0).astype(np.uint8)))

  if frames:
    duration_ms = int(round(1000.0 / max(fps, 1)))
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
    )
  return output_path


if __name__ == "__main__":
  save_animation()