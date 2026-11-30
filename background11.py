try:
  import matplotlib.pyplot as plt
  HAS_MATPLOTLIB = True
except ImportError:
  plt = None
  HAS_MATPLOTLIB = False

import numpy as np

WIDTH = 1000
HEIGHT = 700


def create_canvas(width=WIDTH, height=HEIGHT):
  """إنشاء لوحة الرسم بأبعاد 1000x700"""
  return np.ones((height, width, 3), dtype=float)


# ==========================================
# خوارزميات الرسم والتلوين الأساسية
# ==========================================
def draw_line_dda(canvas, x0, y0, x1, y1, color):
  """Line Drawing Algorithm (DDA) لرسم الخطوط"""
  height, width, _ = canvas.shape
  dx = x1 - x0
  dy = y1 - y0
  steps = int(max(abs(dx), abs(dy)))

  if steps == 0:
    sx, sy = int(round(x0)), int(round(y0))
    if 0 <= sx < width and 0 <= sy < height:
      canvas[sy, sx] = color
    return

  x_inc = dx / steps
  y_inc = dy / steps
  x, y = float(x0), float(y0)

  for _ in range(steps + 1):
    sx, sy = int(round(x)), int(round(y))
    if 0 <= sx < width and 0 <= sy < height:
      canvas[sy, sx] = color
    x += x_inc
    y += y_inc


def draw_circle_midpoint(canvas, cx, cy, r, color):
  """Circle Drawing Algorithm (Midpoint) لرسم محيط الدائرة"""
  height, width, _ = canvas.shape
  x = 0
  y = r
  d = 1 - r

  def put_8_way(px, py):
    points = [
        (cx + px, cy + py),
        (cx - px, cy + py),
        (cx + px, cy - py),
        (cx - px, cy - py),
        (cx + py, cy + px),
        (cx - py, cy + px),
        (cx + py, cy - px),
        (cx - py, cy - px),
    ]
    for sx, sy in points:
      if 0 <= sx < width and 0 <= sy < height:
        canvas[sy, sx] = color

  while x <= y:
    put_8_way(x, y)
    if d < 0:
      d += 2 * x + 3
    else:
      d += 2 * (x - y) + 5
      y -= 1
    x += 1


def fill_circle(canvas, cx, cy, r, color):
  """Filling لتلوين المساحة الداخلية للدائرة"""
  height, width, _ = canvas.shape
  r2 = r * r
  for dy in range(-r, r + 1):
    for dx in range(-r, r + 1):
      if dx * dx + dy * dy <= r2:
        sx, sy = cx + dx, cy + dy
        if 0 <= sx < width and 0 <= sy < height:
          canvas[sy, sx] = color


def cubic_bezier_curve(p0, p1, p2, p3, steps=200):
  """Curves حساب نقاط منحنى بيزيه التكعيبي"""
  pts = []
  for i in range(steps + 1):
    t = i / steps
    u = 1.0 - t
    x = (
        (u**3) * p0[0]
        + 3 * (u**2) * t * p1[0]
        + 3 * u * (t**2) * p2[0]
        + (t**3) * p3[0]
    )
    y = (
        (u**3) * p0[1]
        + 3 * (u**2) * t * p1[1]
        + 3 * u * (t**2) * p2[1]
        + (t**3) * p3[1]
    )
    pts.append((x, y))
  return pts


def draw_polyline(canvas, points, color, closed=False):
  """رسم مسار متصل من النقاط باستخدام خوارزمية الخطوط"""
  if len(points) < 2:
    return
  for i in range(len(points) - 1):
    x0, y0 = points[i]
    x1, y1 = points[i + 1]
    draw_line_dda(canvas, x0, y0, x1, y1, color)
  if closed:
    x0, y0 = points[-1]
    x1, y1 = points[0]
    draw_line_dda(canvas, x0, y0, x1, y1, color)


def fill_polygon_scanline(canvas, polygon_pts, color):
  """Filling لتلوين المضلعات والمنحنيات المغلقة بطريقة Scanline"""
  height, width, _ = canvas.shape
  if len(polygon_pts) < 3:
    return

  ys = [p[1] for p in polygon_pts]
  y_min = max(0, int(np.floor(min(ys))))
  y_max = min(height - 1, int(np.ceil(max(ys))))

  n = len(polygon_pts)
  for y in range(y_min, y_max + 1):
    intersections = []
    for i in range(n):
      x1, y1 = polygon_pts[i]
      x2, y2 = polygon_pts[(i + 1) % n]

      if y1 == y2:
        continue
      if min(y1, y2) <= y < max(y1, y2):
        x_int = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        intersections.append(x_int)

    intersections.sort()
    for i in range(0, len(intersections) - 1, 2):
      x_start = max(0, int(np.ceil(intersections[i])))
      x_end = min(width - 1, int(np.floor(intersections[i + 1])))
      if x_start <= x_end:
        canvas[y, x_start : x_end + 1] = color


# ==========================================
# دوال عناصر الخلفية (Background Functions)
# ==========================================
def draw_sky(canvas):
  """رسم السماء بتدرج ناعم وهادئ نحو الأفق"""
  height, width, _ = canvas.shape
  horizon_y = 470.0
  top_color = np.array([0.34, 0.67, 0.95])
  horizon_color = np.array([0.78, 0.91, 0.99])

  for y in range(height):
    t = min(y / max(horizon_y, 1.0), 1.0)
    # تنعيم الانتقال (Smoothstep + linear blend) لتقليل حدة اللون
    smooth_t = 0.45 * t + 0.55 * (t * t * (3.0 - 2.0 * t))
    canvas[y, :] = (1.0 - smooth_t) * top_color + smooth_t * horizon_color


def draw_sun(canvas, cx=645, cy=210, r=52):
  """رسم الشمس مع هالة ضوئية ناعمة باستخدام Circle Algorithm + Filling"""
  height, width, _ = canvas.shape
  glow_r = int(r * 2.3)
  y0 = max(0, cy - glow_r)
  y1 = min(height, cy + glow_r + 1)
  x0 = max(0, cx - glow_r)
  x1 = min(width, cx + glow_r + 1)

  yy, xx = np.ogrid[y0:y1, x0:x1]
  dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
  glow_alpha = np.clip(1.0 - dist / glow_r, 0.0, 1.0) ** 2.1 * 0.42
  glow_color = np.array([1.0, 0.95, 0.72])
  region = canvas[y0:y1, x0:x1]
  canvas[y0:y1, x0:x1] = region * (1.0 - glow_alpha[..., None]) + glow_color * glow_alpha[..., None]

  sun_fill = np.array([0.99, 0.89, 0.44])
  sun_soft_edge = np.array([0.98, 0.85, 0.36])
  fill_circle(canvas, cx, cy, r, sun_fill)

  # تنعيم حافة الشمس بدلاً من إطار حاد
  rim_mask = (dist >= r - 1.5) & (dist <= r + 1.5)
  rim_alpha = np.clip(1.0 - np.abs(dist - r) / 1.5, 0.0, 1.0) * 0.45
  region = canvas[y0:y1, x0:x1]
  canvas[y0:y1, x0:x1] = np.where(
      rim_mask[..., None],
      region * (1.0 - rim_alpha[..., None]) + sun_soft_edge * rim_alpha[..., None],
      region,
  )


def draw_single_cloud(canvas, x_start, y_base, scale=1.0):
  """رسم سحابة ناعمة باستخدام Curves + Filling بدون خطوط داخلية متقاطعة"""
  lobes = [
      (0, 0, int(24 * scale)),
      (22 * scale, -10 * scale, int(30 * scale)),
      (50 * scale, -4 * scale, int(26 * scale)),
      (70 * scale, 4 * scale, int(20 * scale)),
  ]
  cloud_color = [0.98, 0.99, 1.0]
  cloud_shadow = [0.91, 0.95, 0.99]
  cloud_edge = [0.86, 0.93, 0.98]

  base_curve = cubic_bezier_curve(
      (x_start - 15 * scale, y_base + 14 * scale),
      (x_start + 15 * scale, y_base + 22 * scale),
      (x_start + 55 * scale, y_base + 22 * scale),
      (x_start + 82 * scale, y_base + 14 * scale),
      steps=80,
  )
  poly = (
      [(x_start - 15 * scale, y_base)]
      + base_curve
      + [(x_start + 82 * scale, y_base)]
  )

  # رسم الحدود الخارجية أولاً حتى لا تظهر خطوط متقاطعة داخل السحابة
  for dx, dy, rad in lobes:
    cx = int(round(x_start + dx))
    cy = int(round(y_base + dy))
    fill_circle(canvas, cx, cy, max(rad, 5) + 1, cloud_edge)
  draw_polyline(canvas, base_curve, cloud_edge, closed=False)

  # ظل خفيف أسفل السحابة لزيادة النعومة والعمق
  fill_polygon_scanline(canvas, poly, cloud_shadow)
  for dx, dy, rad in lobes:
    cx = int(round(x_start + dx))
    cy = int(round(y_base + dy + 2 * scale))
    fill_circle(canvas, cx, cy, max(rad, 5), cloud_shadow)

  # تعبئة جسم السحابة الأبيض النقي فوق الظل
  inner_poly = (
      [(x_start - 14 * scale, y_base - 1 * scale)]
      + [(px, py - 2 * scale) for px, py in base_curve]
      + [(x_start + 81 * scale, y_base - 1 * scale)]
  )
  fill_polygon_scanline(canvas, inner_poly, cloud_color)
  for dx, dy, rad in lobes:
    cx = int(round(x_start + dx))
    cy = int(round(y_base + dy - 1 * scale))
    fill_circle(canvas, cx, cy, max(rad - 1, 4), cloud_color)


def draw_clouds(canvas):
  """رسم مجموعة السحب في السماء"""
  clouds_config = [
      (155, 115, 0.95),
      (310, 85, 0.70),
      (470, 145, 0.80),
      (810, 110, 0.85),
      (562, 234, 0.86),
  ]
  for x, y, sc in clouds_config:
    draw_single_cloud(canvas, x, y, scale=sc)


def draw_ground(canvas):
  """رسم التلال والأرض باستخدام Curves + Line + Filling"""
  height, width, _ = canvas.shape

  # التل الخلفي الأيسر (أخضر متوسط)
  back_hill = cubic_bezier_curve(
      (0, 440),
      (220, 310),
      (470, 350),
      (720, 480),
      steps=250,
  )
  back_hill_poly = back_hill + [(width - 1, height - 1), (0, height - 1)]
  fill_polygon_scanline(canvas, back_hill_poly, [0.18, 0.66, 0.08])
  draw_polyline(canvas, back_hill, [0.12, 0.52, 0.05])

  # التل الأمامي الأيمن (أخضر أفتح)
  front_hill = cubic_bezier_curve(
      (260, 560),
      (540, 395),
      (800, 360),
      (width - 1, 410),
      steps=250,
  )
  front_hill_poly = front_hill + [(width - 1, height - 1), (260, height - 1)]
  fill_polygon_scanline(canvas, front_hill_poly, [0.34, 0.80, 0.14])
  draw_polyline(canvas, front_hill, [0.22, 0.65, 0.08])

  # التل السفلي الأمامي على اليسار (أخضر داكن)
  left_hill = cubic_bezier_curve(
      (0, 490),
      (240, 470),
      (440, 560),
      (680, height - 1),
      steps=250,
  )
  left_hill_poly = left_hill + [(0, height - 1)]
  fill_polygon_scanline(canvas, left_hill_poly, [0.06, 0.50, 0.04])
  draw_polyline(canvas, left_hill, [0.03, 0.36, 0.02])

  # خط أفقي خفيف يربط قاعدة التلال
  draw_line_dda(canvas, 0, height - 1, width - 1, height - 1, [0.03, 0.36, 0.02])


def draw_river(canvas):
  """رسم نهر متعرج بمنظور طبيعي باستخدام Curves + Scanline Filling + DDA"""
  height, width, _ = canvas.shape

  left_bank = cubic_bezier_curve(
      (581, 420),
      (470, 465),
      (405, 535),
      (535, height - 1),
      steps=250,
  )
  right_bank = cubic_bezier_curve(
      (589, 420),
      (515, 470),
      (495, 540),
      (725, height - 1),
      steps=250,
  )

  # ضفة ناعمة حول النهر لدمج الماء مع العشب (تبدأ رفيعة جداً عند الأفق وتتسع مع المنظور)
  bank_left = [(lx - (11.0 * ((i / 250) ** 1.15)), ly) for i, (lx, ly) in enumerate(left_bank)]
  bank_right = [(rx + (11.0 * ((i / 250) ** 1.15)), ry) for i, (rx, ry) in enumerate(right_bank)]
  bank_poly = bank_left + list(reversed(bank_right))
  fill_polygon_scanline(canvas, bank_poly, [0.45, 0.56, 0.28])

  # تحديد قناع النهر باستخدام Scanline لتلوينه بتدرج مائي ناعم
  water_poly = left_bank + list(reversed(right_bank))
  river_mask = np.zeros((height, width, 1), dtype=float)
  fill_polygon_scanline(river_mask, water_poly, 1.0)
  mask = river_mask[:, :, 0] > 0.5

  y_top = 420.0
  y_bot = float(height - 1)
  far_water = np.array([0.50, 0.79, 0.96])
  near_water = np.array([0.13, 0.52, 0.84])
  shimmer_tint = np.array([0.66, 0.88, 0.99])

  # حساب مركز النهر لكل صف لعمل لمعة خفيفة في المنتصف
  left_xs = np.array([p[0] for p in left_bank])
  left_ys = np.array([p[1] for p in left_bank])
  right_xs = np.array([p[0] for p in right_bank])
  right_ys = np.array([p[1] for p in right_bank])

  for y in range(int(y_top), height):
    row_mask = mask[y]
    if not np.any(row_mask):
      continue
    t = np.clip((y - y_top) / max(y_bot - y_top, 1.0), 0.0, 1.0)
    base_col = (1.0 - t) * far_water + t * near_water

    lx = np.interp(y, left_ys, left_xs)
    rx = np.interp(y, right_ys, right_xs)
    cx = 0.5 * (lx + rx)
    half_w = max(0.5 * (rx - lx), 1.0)

    xs = np.where(row_mask)[0]
    center_factor = np.clip(1.0 - np.abs(xs - cx) / half_w, 0.0, 1.0) ** 1.8 * 0.28
    canvas[y, xs] = base_col * (1.0 - center_factor[:, None]) + shimmer_tint * center_factor[:, None]

  # حدود الضفتين بخطوط DDA
  draw_polyline(canvas, left_bank, [0.16, 0.44, 0.68])
  draw_polyline(canvas, right_bank, [0.16, 0.44, 0.68])

  # تموجات ولمعان خفيف على سطح النهر باستخدام منحنيات بيزيه
  ripple_specs = [
      (0.28, -0.35, 0.25, 4),
      (0.42, -0.15, 0.45, 6),
      (0.56, -0.45, 0.15, 9),
      (0.70, -0.20, 0.48, 12),
      (0.83, -0.50, 0.10, 14),
      (0.92, -0.10, 0.52, 16),
  ]
  for frac, start_off, end_off, wave_h in ripple_specs:
    idx = int(frac * 250)
    lx, ly = left_bank[idx]
    rx, ry = right_bank[idx]
    cx = 0.5 * (lx + rx)
    half_w = 0.5 * (rx - lx)
    cy = 0.5 * (ly + ry)
    x0 = cx + start_off * half_w
    x3 = cx + end_off * half_w
    x1 = x0 + 0.33 * (x3 - x0)
    x2 = x0 + 0.66 * (x3 - x0)
    ripple = cubic_bezier_curve(
        (x0, cy),
        (x1, cy - wave_h * 0.35),
        (x2, cy + wave_h * 0.35),
        (x3, cy),
        steps=45,
    )
    draw_polyline(canvas, ripple, [0.76, 0.92, 1.0])


def draw_single_tree(canvas, base_x, base_y, scale=1.0):
  """رسم شجرة واحدة (ظل أرضي + جذع + طبقات أوراق بتدرج لوني)"""
  trunk_color = [0.24, 0.14, 0.06]

  # ظل ناعم أسفل الشجرة لربطها بالأرض
  shadow_tint = np.array([0.14, 0.44, 0.06])
  for dy in range(-3, 4):
    for dx in range(-int(14 * scale), int(14 * scale) + 1):
      dist2 = (dx / (14 * scale)) ** 2 + (dy / 3.5) ** 2
      if dist2 <= 1.0:
        sx, sy = int(round(base_x + dx)), int(round(base_y + dy))
        if 0 <= sx < canvas.shape[1] and 0 <= sy < canvas.shape[0]:
          alpha = (1.0 - dist2) * 0.42
          canvas[sy, sx] = canvas[sy, sx] * (1.0 - alpha) + shadow_tint * alpha

  tw = 8 * scale
  th = 34 * scale
  trunk_poly = [
      (base_x - tw / 2, base_y),
      (base_x + tw / 2, base_y),
      (base_x + tw / 2, base_y - th),
      (base_x - tw / 2, base_y - th),
  ]
  fill_polygon_scanline(canvas, trunk_poly, trunk_color)
  draw_polyline(canvas, trunk_poly, trunk_color, closed=True)

  tiers = [
      (0, -th, 28 * scale, 38 * scale, [0.04, 0.42, 0.04], [0.02, 0.28, 0.02]),
      (0, -th - 24 * scale, 22 * scale, 34 * scale, [0.06, 0.48, 0.05], [0.03, 0.33, 0.03]),
      (0, -th - 46 * scale, 15 * scale, 28 * scale, [0.09, 0.54, 0.07], [0.04, 0.38, 0.04]),
  ]
  for dx, dy, half_w, h, foliage_color, foliage_edge in tiers:
    cx = base_x + dx
    top_y = base_y + dy - h
    bot_y = base_y + dy + 6 * scale
    leaf_poly = [
        (cx, top_y),
        (cx - half_w, bot_y),
        (cx + half_w, bot_y),
    ]
    fill_polygon_scanline(canvas, leaf_poly, foliage_color)
    draw_polyline(canvas, leaf_poly, foliage_edge, closed=True)


def draw_trees(canvas):
  """رسم الأشجار الثابتة"""
  draw_single_tree(canvas, base_x=765, base_y=397, scale=1.05)
  draw_single_tree(canvas, base_x=820, base_y=398, scale=0.95)


def save_layout_guide(canvas, filename="background_layout_guide.png"):
  """حفظ صورة مرجعية للمجموعات الأخرى توضح الإحداثيات والمساحات المتاحة"""
  if not HAS_MATPLOTLIB:
    try:
      from PIL import Image
    except ImportError:
      return
    img = Image.fromarray((np.clip(canvas, 0.0, 1.0) * 255).astype(np.uint8))
    img.save(filename)
    return

  fig, ax = plt.subplots(figsize=(10, 7))
  ax.imshow(canvas)

  ax.set_xticks(np.arange(0, WIDTH + 1, 100))
  ax.set_yticks(np.arange(0, HEIGHT + 1, 100))
  ax.grid(color="white", linestyle="--", linewidth=0.6, alpha=0.55)
  ax.tick_params(colors="black", labelsize=8)
  ax.set_xlim(0, WIDTH)
  ax.set_ylim(HEIGHT, 0)

  zones = [
      (
          50,
          260,
          "Sky / Floating Elements\nx: 0..1000, y: 0..320",
          "#0b3c5d",
      ),
      (
          690,
          310,
          "Static Trees Area\nx: ~730..850, y: ~290..400",
          "#1b4332",
      ),
      (
          110,
          580,
          "Left Foreground / Props\nx: 40..420, y: 500..680",
          "#2b2d42",
      ),
      (
          500,
          545,
          "Winding River\nx: 430..725, y: 420..700",
          "#1d5c8c",
      ),
  ]
  for zx, zy, label, box_color in zones:
    ax.text(
        zx,
        zy,
        label,
        fontsize=8.5,
        color="white",
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor=box_color,
            alpha=0.78,
            edgecolor="none",
        ),
    )

  ax.set_title(
      "Background Reference Guide (1000 x 700) - Group 1", fontsize=11, pad=10
  )
  plt.tight_layout()
  plt.savefig(filename, dpi=150)
  plt.close(fig)


def show_and_save(canvas, filename="background_result.png"):
  """عرض النتيجة وحفظها كصورة"""
  if not HAS_MATPLOTLIB:
    try:
      from PIL import Image
    except ImportError:
      return
    img = Image.fromarray((np.clip(canvas, 0.0, 1.0) * 255).astype(np.uint8))
    img.save(filename)
    return

  plt.figure(figsize=(10, 7))
  plt.imshow(canvas)
  plt.axis("off")
  plt.tight_layout(pad=0)
  plt.savefig(filename, dpi=150)
  plt.show()


if __name__ == "__main__":
  canvas = create_canvas()
  draw_sky(canvas)
  draw_sun(canvas)
  draw_clouds(canvas)
  draw_ground(canvas)
  draw_river(canvas)
  draw_trees(canvas)
  save_layout_guide(canvas)
  show_and_save(canvas)