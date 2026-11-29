import matplotlib.pyplot as plt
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
  """رسم السماء"""
  height, width, _ = canvas.shape
  for y in range(height):
    t = y / max(height - 1, 1)
    r = (1 - t) * 0.14 + t * 0.36
    g = (1 - t) * 0.52 + t * 0.78
    b = (1 - t) * 0.96 + t * 1.00
    canvas[y, :] = [r, g, b]


def draw_sun(canvas, cx=645, cy=210, r=52):
  """رسم الشمس باستخدام Circle Algorithm + Filling"""
  sun_fill = [0.98, 0.87, 0.38]
  sun_border = [0.95, 0.80, 0.25]
  fill_circle(canvas, cx, cy, r, sun_fill)
  draw_circle_midpoint(canvas, cx, cy, r, sun_border)


def draw_single_cloud(canvas, x_start, y_base, scale=1.0):
  """رسم سحابة واحدة باستخدام Curves + Filling بدون خطوط داخلية متقاطعة"""
  lobes = [
      (0, 0, int(24 * scale)),
      (22 * scale, -10 * scale, int(30 * scale)),
      (50 * scale, -4 * scale, int(26 * scale)),
      (70 * scale, 4 * scale, int(20 * scale)),
  ]
  cloud_color = [0.97, 0.99, 1.0]
  cloud_edge = [0.85, 0.92, 0.98]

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
  fill_polygon_scanline(canvas, poly, cloud_color)

  for dx, dy, rad in lobes:
    cx = int(round(x_start + dx))
    cy = int(round(y_base + dy))
    fill_circle(canvas, cx, cy, max(rad, 5), cloud_color)

  for dx, dy, rad in lobes:
    cx = int(round(x_start + dx))
    cy = int(round(y_base + dy))
    draw_circle_midpoint(canvas, cx, cy, max(rad, 5), cloud_edge)
  draw_polyline(canvas, base_curve, cloud_edge, closed=False)


def draw_clouds(canvas):
  """رسم مجموعة السحب في السماء"""
  clouds_config = [
      (155, 115, 0.95),
      (310, 85, 0.70),
      (470, 145, 0.80),
      (810, 110, 0.85),
      (585, 225, 0.90),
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


def draw_single_tree(canvas, base_x, base_y, scale=1.0):
  """رسم شجرة واحدة (جذع بالخطوط/المضلع + طبقات الأشجار)"""
  trunk_color = [0.22, 0.14, 0.06]
  foliage_color = [0.04, 0.44, 0.03]
  foliage_edge = [0.02, 0.30, 0.02]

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
      (0, -th, 28 * scale, 38 * scale),
      (0, -th - 24 * scale, 22 * scale, 34 * scale),
      (0, -th - 46 * scale, 15 * scale, 28 * scale),
  ]
  for dx, dy, half_w, h in tiers:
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
  draw_single_tree(canvas, base_x=765, base_y=392, scale=1.05)
  draw_single_tree(canvas, base_x=820, base_y=396, scale=0.95)


def save_layout_guide(canvas, filename="background_layout_guide.png"):
  """حفظ صورة مرجعية للمجموعات الأخرى توضح الإحداثيات والمساحات المتاحة"""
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
          320,
          560,
          "Main Foreground / Characters & Props Zone\nx: 150..850, y: 450..680",
          "#2b2d42",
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
  draw_trees(canvas)
  save_layout_guide(canvas)
  show_and_save(canvas)