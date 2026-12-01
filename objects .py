import numpy as np

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    plt = None
    HAS_MATPLOTLIB = False

WIDTH = 1000
HEIGHT = 700


def create_canvas(width=WIDTH, height=HEIGHT):
    return np.ones((height, width, 3), dtype=float)


def draw_line_dda(canvas, x0, y0, x1, y1, color):
    height, width, _ = canvas.shape
    dx = x1 - x0
    dy = y1 - y0
    steps = int(max(abs(dx), abs(dy)))

    if steps == 0:
        sx = int(round(x0))
        sy = int(round(y0))
        if 0 <= sx < width and 0 <= sy < height:
            canvas[sy, sx] = color
        return

    x_inc = dx / steps
    y_inc = dy / steps
    x = float(x0)
    y = float(y0)

    for _ in range(steps + 1):
        sx = int(round(x))
        sy = int(round(y))
        if 0 <= sx < width and 0 <= sy < height:
            canvas[sy, sx] = color
        x += x_inc
        y += y_inc


def draw_circle_midpoint(canvas, cx, cy, r, color):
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
            d = d + 2 * x + 3
        else:
            d = d + 2 * (x - y) + 5
            y = y - 1
        x = x + 1


def fill_circle(canvas, cx, cy, r, color):
    height, width, _ = canvas.shape
    r2 = r * r
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r2:
                sx = int(round(cx + dx))
                sy = int(round(cy + dy))
                if 0 <= sx < width and 0 <= sy < height:
                    canvas[sy, sx] = color


def cubic_bezier_curve(p0, p1, p2, p3, steps=120):
    pts = []
    x0, y0 = p0
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        mt2 = mt * mt
        t2 = t * t
        a = mt2 * mt
        b = 3.0 * mt2 * t
        c = 3.0 * mt * t2
        d = t2 * t
        x = a * x0 + b * x1 + c * x2 + d * x3
        y = a * y0 + b * y1 + c * y2 + d * y3
        pts.append((x, y))
    return pts


def draw_polyline(canvas, points, color, closed=False):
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
    height, width, _ = canvas.shape
    if len(polygon_pts) < 3:
        return

    ys = []
    for item in polygon_pts:
        ys.append(item[1])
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


def _fill_thick_band(canvas, pts, thickness, color):
    if len(pts) < 2:
        return
    half_t = thickness * 0.5
    upper = [(px, py - half_t) for px, py in pts]
    lower = [(px, py + half_t) for px, py in reversed(pts)]
    fill_polygon_scanline(canvas, upper + lower, color)


def _fill_thick_segment(canvas, x0, y0, x1, y1, thickness, color):
    dx = x1 - x0
    dy = y1 - y0
    length = np.hypot(dx, dy)
    if length < 1e-6:
        return
    nx = -dy / length * (thickness * 0.5)
    ny = dx / length * (thickness * 0.5)
    poly = [
        (x0 + nx, y0 + ny),
        (x1 + nx, y1 + ny),
        (x1 - nx, y1 - ny),
        (x0 - nx, y0 - ny),
    ]
    fill_polygon_scanline(canvas, poly, color)


def draw_sky(canvas):
    height, width, _ = canvas.shape
    horizon_y = 470.0
    top_color = np.array([0.34, 0.67, 0.95])
    horizon_color = np.array([0.78, 0.91, 0.99])

    for y in range(height):
        t = min(y / max(horizon_y, 1.0), 1.0)
        smooth_t = 0.45 * t + 0.55 * (t * t * (3.0 - 2.0 * t))
        canvas[y, :] = (1.0 - smooth_t) * top_color + smooth_t * horizon_color


def draw_sun(canvas, cx=645, cy=210, r=52):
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

    rim_mask = (dist >= r - 1.5) & (dist <= r + 1.5)
    rim_alpha = np.clip(1.0 - np.abs(dist - r) / 1.5, 0.0, 1.0) * 0.45
    region = canvas[y0:y1, x0:x1]
    canvas[y0:y1, x0:x1] = np.where(
        rim_mask[..., None],
        region * (1.0 - rim_alpha[..., None]) + sun_soft_edge * rim_alpha[..., None],
        region,
    )


def draw_single_cloud(canvas, x_start, y_base, scale=1.0):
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
        steps=60,
    )
    poly = (
        [(x_start - 15 * scale, y_base)]
        + base_curve
        + [(x_start + 82 * scale, y_base)]
    )

    for dx, dy, rad in lobes:
        cx = int(round(x_start + dx))
        cy = int(round(y_base + dy))
        fill_circle(canvas, cx, cy, max(rad, 5) + 1, cloud_edge)
    draw_polyline(canvas, base_curve, cloud_edge, closed=False)

    fill_polygon_scanline(canvas, poly, cloud_shadow)
    for dx, dy, rad in lobes:
        cx = int(round(x_start + dx))
        cy = int(round(y_base + dy + 2 * scale))
        fill_circle(canvas, cx, cy, max(rad, 5), cloud_shadow)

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
    height, width, _ = canvas.shape

    back_hill = cubic_bezier_curve(
        (0, 440),
        (220, 310),
        (470, 350),
        (720, 480),
        steps=160,
    )
    back_hill_poly = back_hill + [(width - 1, height - 1), (0, height - 1)]
    fill_polygon_scanline(canvas, back_hill_poly, [0.18, 0.66, 0.08])
    draw_polyline(canvas, back_hill, [0.12, 0.52, 0.05])

    front_hill = cubic_bezier_curve(
        (260, 560),
        (540, 395),
        (800, 360),
        (width - 1, 410),
        steps=160,
    )
    front_hill_poly = front_hill + [(width - 1, height - 1), (260, height - 1)]
    fill_polygon_scanline(canvas, front_hill_poly, [0.34, 0.80, 0.14])
    draw_polyline(canvas, front_hill, [0.22, 0.65, 0.08])

    left_hill = cubic_bezier_curve(
        (0, 490),
        (240, 470),
        (440, 560),
        (680, height - 1),
        steps=160,
    )
    left_hill_poly = left_hill + [(0, height - 1)]
    fill_polygon_scanline(canvas, left_hill_poly, [0.06, 0.50, 0.04])
    draw_polyline(canvas, left_hill, [0.03, 0.36, 0.02])

    draw_line_dda(canvas, 0, height - 1, width - 1, height - 1, [0.03, 0.36, 0.02])


def draw_river(canvas):
    height, width, _ = canvas.shape

    left_bank = cubic_bezier_curve(
        (581, 420),
        (470, 465),
        (405, 535),
        (535, height - 1),
        steps=160,
    )
    right_bank = cubic_bezier_curve(
        (589, 420),
        (515, 470),
        (495, 540),
        (725, height - 1),
        steps=160,
    )

    bank_left = [(lx - (11.0 * ((i / 160) ** 1.15)), ly) for i, (lx, ly) in enumerate(left_bank)]
    bank_right = [(rx + (11.0 * ((i / 160) ** 1.15)), ry) for i, (rx, ry) in enumerate(right_bank)]
    bank_poly = bank_left + list(reversed(bank_right))
    fill_polygon_scanline(canvas, bank_poly, [0.45, 0.56, 0.28])

    water_poly = left_bank + list(reversed(right_bank))
    river_mask = np.zeros((height, width, 1), dtype=float)
    fill_polygon_scanline(river_mask, water_poly, 1.0)
    mask = river_mask[:, :, 0] > 0.5

    y_top = 420.0
    y_bot = float(height - 1)
    far_water = np.array([0.50, 0.79, 0.96])
    near_water = np.array([0.13, 0.52, 0.84])
    shimmer_tint = np.array([0.66, 0.88, 0.99])

    l_xs = []
    l_ys = []
    for item in left_bank:
        l_xs.append(item[0])
        l_ys.append(item[1])
    left_xs = np.array(l_xs)
    left_ys = np.array(l_ys)

    r_xs = []
    r_ys = []
    for item in right_bank:
        r_xs.append(item[0])
        r_ys.append(item[1])
    right_xs = np.array(r_xs)
    right_ys = np.array(r_ys)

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

    draw_polyline(canvas, left_bank, [0.16, 0.44, 0.68])
    draw_polyline(canvas, right_bank, [0.16, 0.44, 0.68])

    ripple_specs = [
        (0.28, -0.35, 0.25, 4),
        (0.42, -0.15, 0.45, 6),
        (0.56, -0.45, 0.15, 9),
        (0.70, -0.20, 0.48, 12),
        (0.83, -0.50, 0.10, 14),
        (0.92, -0.10, 0.52, 16),
    ]
    for frac, start_off, end_off, wave_h in ripple_specs:
        idx = int(frac * 160)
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
            steps=35,
        )
        draw_polyline(canvas, ripple, [0.76, 0.92, 1.0])


def draw_bridge(canvas, center_x=518, center_y=542, scale=1.06, mode="day"):
    if mode == "day":
        wood_light = [0.76, 0.49, 0.24]
        wood_mid = [0.64, 0.39, 0.17]
        wood_dark = [0.48, 0.28, 0.11]
        wood_highlight = [0.86, 0.62, 0.36]
        iron_dark = [0.12, 0.14, 0.17]
    else:
        wood_light = [0.42, 0.26, 0.13]
        wood_mid = [0.34, 0.20, 0.10]
        wood_dark = [0.24, 0.14, 0.06]
        wood_highlight = [0.50, 0.33, 0.18]
        iron_dark = [0.08, 0.09, 0.12]

    def map_bridge_pt(u, v, z):
        px = center_x + u * 60 * scale
        py = center_y + v * 5.0 * scale - z * scale
        return (px, py)

    arch_u = np.linspace(-1.0, 1.0, 20)

    outer_deck_edge = []
    under_arch_edge = []
    for u in arch_u:
        arch_lift = 14.0 * (1.0 - u * u)
        outer_deck_edge.append(map_bridge_pt(u, 1.0, arch_lift))
        under_arch_edge.append(map_bridge_pt(u, 1.0, arch_lift - 9.0))

    side_wall_poly = outer_deck_edge + list(reversed(under_arch_edge))
    fill_polygon_scanline(canvas, side_wall_poly, wood_mid)
    _fill_thick_band(canvas, outer_deck_edge, 2.6 * scale, wood_dark)
    _fill_thick_band(canvas, under_arch_edge, 2.6 * scale, wood_dark)

    top_front = []
    top_back = []
    for u in arch_u:
        arch_lift = 14.0 * (1.0 - u * u)
        top_back.append(map_bridge_pt(u, -1.0, arch_lift))
        top_front.append(map_bridge_pt(u, 1.0, arch_lift))

    deck_poly = top_back + list(reversed(top_front))
    fill_polygon_scanline(canvas, deck_poly, wood_light)

    hi_edge = []
    for u in arch_u:
        arch_lift = 14.0 * (1.0 - u * u)
        hi_edge.append(map_bridge_pt(u, -0.65, arch_lift))
    _fill_thick_band(canvas, hi_edge, 3.0 * scale, wood_highlight)

    for k in range(1, 6):
        u_sep = -1.0 + 2.0 * (k / 6.0)
        lift_sep = 14.0 * (1.0 - u_sep * u_sep)
        p_a = map_bridge_pt(u_sep, -1.0, lift_sep)
        p_b = map_bridge_pt(u_sep, 1.0, lift_sep)
        _fill_thick_segment(canvas, p_a[0], p_a[1], p_b[0], p_b[1], 2.2 * scale, wood_dark)

    for v_side in [-1.0, 1.0]:
        rail_top_pts = []
        rail_mid_pts = []
        for u in arch_u:
            arch_lift = 14.0 * (1.0 - u * u)
            rail_top_pts.append(map_bridge_pt(u, v_side, arch_lift + 22.0))
            rail_mid_pts.append(map_bridge_pt(u, v_side, arch_lift + 12.0))

        for p_idx in [5, 14]:
            u_val = arch_u[p_idx]
            arch_lift = 14.0 * (1.0 - u_val * u_val)
            b_pt = map_bridge_pt(u_val, v_side, arch_lift)
            t_pt = rail_top_pts[p_idx]
            _fill_thick_segment(canvas, b_pt[0], b_pt[1], t_pt[0], t_pt[1], 3.0 * scale, wood_dark)

        _fill_thick_band(canvas, rail_mid_pts, 3.0 * scale, wood_mid)
        _fill_thick_band(canvas, rail_top_pts, 3.4 * scale, wood_dark)

        for end_u in [-1.0, 0.0, 1.0]:
            arch_lift = 14.0 * (1.0 - end_u * end_u)
            post_h = 26.0 if abs(end_u) > 0.5 else 24.0
            c_bot = map_bridge_pt(end_u, v_side, arch_lift - 2.0)
            c_top = map_bridge_pt(end_u, v_side, arch_lift + post_h)
            pw = 4.2 * scale
            post_poly = [
                (c_bot[0] - pw, c_bot[1]),
                (c_bot[0] + pw, c_bot[1]),
                (c_top[0] + pw, c_top[1]),
                (c_top[0] - pw, c_top[1]),
            ]
            fill_polygon_scanline(canvas, post_poly, wood_light)
            draw_polyline(canvas, post_poly, wood_dark, closed=True)
            cap_r = max(3, int(round(4.0 * scale)))
            cap_cx = int(round(c_top[0]))
            cap_cy = int(round(c_top[1] - cap_r))
            fill_circle(canvas, cap_cx, cap_cy, cap_r + 1, iron_dark)
            fill_circle(canvas, cap_cx, cap_cy, cap_r, wood_highlight)


def draw_kite(canvas, cx=795, cy=245, scale=0.95, mode="day"):
    if mode == "day":
        kite_main = [0.93, 0.28, 0.32]
        kite_accent = [0.99, 0.78, 0.24]
        frame_col = [0.64, 0.16, 0.20]
        tail_col = [0.85, 0.22, 0.28]
        ribbon_a = [0.99, 0.78, 0.24]
        ribbon_b = [0.22, 0.62, 0.94]
        string_col = [0.96, 0.98, 1.0]
    else:
        kite_main = [0.58, 0.16, 0.20]
        kite_accent = [0.68, 0.52, 0.15]
        frame_col = [0.36, 0.09, 0.12]
        tail_col = [0.50, 0.12, 0.16]
        ribbon_a = [0.68, 0.52, 0.15]
        ribbon_b = [0.14, 0.38, 0.58]
        string_col = [0.68, 0.74, 0.82]

    top_pt = (cx + 6 * scale, cy - 26 * scale)
    right_pt = (cx + 26 * scale, cy - 2 * scale)
    bot_pt = (cx - 6 * scale, cy + 24 * scale)
    left_pt = (cx - 24 * scale, cy - 4 * scale)

    diamond_poly = [top_pt, right_pt, bot_pt, left_pt]
    fill_polygon_scanline(canvas, diamond_poly, kite_main)

    accent_poly = [top_pt, right_pt, (cx + 1 * scale, cy - 1 * scale)]
    fill_polygon_scanline(canvas, accent_poly, kite_accent)

    _fill_thick_segment(canvas, top_pt[0], top_pt[1], bot_pt[0], bot_pt[1], max(1.4, 1.8 * scale), frame_col)
    _fill_thick_segment(canvas, left_pt[0], left_pt[1], right_pt[0], right_pt[1], max(1.4, 1.8 * scale), frame_col)
    draw_polyline(canvas, diamond_poly, frame_col, closed=True)

    tail_pts = cubic_bezier_curve(
        bot_pt,
        (bot_pt[0] - 12 * scale, bot_pt[1] + 16 * scale),
        (bot_pt[0] - 2 * scale, bot_pt[1] + 30 * scale),
        (bot_pt[0] - 18 * scale, bot_pt[1] + 44 * scale),
        steps=35,
    )
    _fill_thick_band(canvas, tail_pts, max(1.4, 1.8 * scale), tail_col)

    ribbon_specs = [
        (11, -1, 1, ribbon_a),
        (22, 1, 1, ribbon_b),
        (33, -1, 1, ribbon_a),
    ]
    for idx_t, dx_sign, dy_sign, r_col in ribbon_specs:
        tx, ty = tail_pts[idx_t]
        r_poly = [
            (tx, ty),
            (tx + dx_sign * 9 * scale, ty + dy_sign * 3 * scale),
            (tx + dx_sign * 7 * scale, ty + dy_sign * 7 * scale),
            (tx, ty + dy_sign * 4 * scale),
        ]
        fill_polygon_scanline(canvas, r_poly, r_col)

    string_pts = cubic_bezier_curve(
        bot_pt,
        (bot_pt[0] + 24 * scale, bot_pt[1] + 22 * scale),
        (bot_pt[0] + 58 * scale, bot_pt[1] + 48 * scale),
        (bot_pt[0] + 92 * scale, bot_pt[1] + 78 * scale),
        steps=40,
    )
    draw_polyline(canvas, string_pts, string_col)


def draw_picnic_blanket(canvas, base_x=820, base_y=515, scale=1.05, mode="day"):
    if mode == "day":
        sq_dark = [0.36, 0.21, 0.10]
        sq_mid = [0.54, 0.34, 0.17]
        sq_light = [0.86, 0.74, 0.56]
        edge_col = [0.24, 0.13, 0.06]
        basket_col = [0.74, 0.46, 0.20]
        basket_dark = [0.42, 0.24, 0.09]
        plate_col = [0.96, 0.97, 0.98]
        pie_col = [0.68, 0.38, 0.16]
        green_food = [0.18, 0.64, 0.14]
        bottle_col = [0.22, 0.58, 0.88]
        shadow_tint = np.array([0.20, 0.56, 0.09])
    else:
        sq_dark = [0.20, 0.12, 0.06]
        sq_mid = [0.32, 0.20, 0.10]
        sq_light = [0.54, 0.46, 0.35]
        edge_col = [0.14, 0.08, 0.04]
        basket_col = [0.42, 0.26, 0.12]
        basket_dark = [0.24, 0.13, 0.06]
        plate_col = [0.64, 0.66, 0.70]
        pie_col = [0.40, 0.22, 0.10]
        green_food = [0.10, 0.38, 0.08]
        bottle_col = [0.14, 0.36, 0.54]
        shadow_tint = np.array([0.12, 0.36, 0.06])

    shadow_poly = [
        (base_x - 24 * scale, base_y - 28 * scale),
        (base_x + 76 * scale, base_y - 16 * scale),
        (base_x + 126 * scale, base_y + 26 * scale),
        (base_x - 76 * scale, base_y + 14 * scale),
    ]
    fill_polygon_scanline(canvas, shadow_poly, shadow_tint)

    p_tl = (base_x - 26 * scale, base_y - 30 * scale)
    p_tr = (base_x + 74 * scale, base_y - 18 * scale)
    p_br = (base_x + 122 * scale, base_y + 22 * scale)
    p_bl = (base_x - 78 * scale, base_y + 10 * scale)

    def bilerp(u, v):
        top_x = p_tl[0] + u * (p_tr[0] - p_tl[0])
        top_y = p_tl[1] + u * (p_tr[1] - p_tl[1])
        bot_x = p_bl[0] + u * (p_br[0] - p_bl[0])
        bot_y = p_bl[1] + u * (p_br[1] - p_bl[1])
        return (top_x + v * (bot_x - top_x), top_y + v * (bot_y - top_y))

    rows = 6
    cols = 8
    for r in range(rows):
        v0 = r / rows
        v1 = (r + 1) / rows
        for c in range(cols):
            u0 = c / cols
            u1 = (c + 1) / cols
            cell_poly = [
                bilerp(u0, v0),
                bilerp(u1, v0),
                bilerp(u1, v1),
                bilerp(u0, v1),
            ]
            if (r + c) % 2 == 0:
                col = sq_dark
            else:
                col = sq_light
            fill_polygon_scanline(canvas, cell_poly, col)

    blanket_outline = [p_tl, p_tr, p_br, p_bl]
    draw_polyline(canvas, blanket_outline, edge_col, closed=True)

    b_cx = base_x + 28 * scale
    b_cy = base_y - 14 * scale
    handle_pts = cubic_bezier_curve(
        (b_cx - 14 * scale, b_cy - 6 * scale),
        (b_cx - 12 * scale, b_cy - 26 * scale),
        (b_cx + 12 * scale, b_cy - 26 * scale),
        (b_cx + 14 * scale, b_cy - 6 * scale),
        steps=24,
    )
    _fill_thick_band(canvas, handle_pts, max(2.0, 2.8 * scale), basket_dark)

    basket_poly = [
        (b_cx - 18 * scale, b_cy - 8 * scale),
        (b_cx + 18 * scale, b_cy - 8 * scale),
        (b_cx + 14 * scale, b_cy + 5 * scale),
        (b_cx - 14 * scale, b_cy + 5 * scale),
    ]
    fill_polygon_scanline(canvas, basket_poly, basket_col)
    draw_polyline(canvas, basket_poly, basket_dark, closed=True)
    _fill_thick_segment(
        canvas,
        b_cx - 19 * scale,
        b_cy - 8 * scale,
        b_cx + 19 * scale,
        b_cy - 8 * scale,
        max(2.2, 3.0 * scale),
        sq_mid,
    )

    pie_cx = int(round(base_x - 16 * scale))
    pie_cy = int(round(base_y + 2 * scale))
    pie_r = max(4, int(round(9.5 * scale)))
    fill_circle(canvas, pie_cx, pie_cy, pie_r + max(1, int(round(2.5 * scale))), plate_col)
    fill_circle(canvas, pie_cx, pie_cy, pie_r, pie_col)

    salad_cx = int(round(base_x + 54 * scale))
    salad_cy = int(round(base_y + 6 * scale))
    salad_r = max(3, int(round(7.5 * scale)))
    fill_circle(canvas, salad_cx, salad_cy, salad_r + max(1, int(round(2.0 * scale))), plate_col)
    fill_circle(canvas, salad_cx, salad_cy, salad_r, green_food)

    bot_x = base_x + 76 * scale
    bot_y = base_y - 2 * scale
    bottle_body = [
        (bot_x - 4 * scale, bot_y - 9 * scale),
        (bot_x + 4 * scale, bot_y - 9 * scale),
        (bot_x + 4 * scale, bot_y + 3 * scale),
        (bot_x - 4 * scale, bot_y + 3 * scale),
    ]
    fill_polygon_scanline(canvas, bottle_body, bottle_col)
    draw_polyline(canvas, bottle_body, basket_dark, closed=True)
    neck_poly = [
        (bot_x - 2 * scale, bot_y - 14 * scale),
        (bot_x + 2 * scale, bot_y - 14 * scale),
        (bot_x + 2 * scale, bot_y - 9 * scale),
        (bot_x - 2 * scale, bot_y - 9 * scale),
    ]
    fill_polygon_scanline(canvas, neck_poly, sq_light)


def draw_fishing_rod(canvas, base_x=595, base_y=605, scale=0.76, mode="day"):
    if mode == "day":
        grip_col = [0.24, 0.14, 0.06]
        rod_base = [0.58, 0.36, 0.16]
        rod_tip = [0.76, 0.52, 0.26]
        reel_col = [0.22, 0.25, 0.29]
        line_col = [0.92, 0.96, 1.0]
        float_top = [0.92, 0.24, 0.22]
        float_bot = [0.98, 0.98, 0.98]
        ripple_col = [0.76, 0.92, 1.0]
        shadow_tint = np.array([0.20, 0.56, 0.09])
    else:
        grip_col = [0.14, 0.08, 0.04]
        rod_base = [0.32, 0.20, 0.10]
        rod_tip = [0.44, 0.30, 0.16]
        reel_col = [0.14, 0.16, 0.20]
        line_col = [0.65, 0.72, 0.80]
        float_top = [0.65, 0.16, 0.16]
        float_bot = [0.72, 0.72, 0.75]
        ripple_col = [0.45, 0.62, 0.78]
        shadow_tint = np.array([0.12, 0.36, 0.06])

    rx = int(round(20 * scale))
    ry = max(2, int(round(3.5 * scale)))
    for dy in range(-ry, ry + 1):
        for dx in range(-rx, rx + 1):
            dist2 = (dx / max(rx, 1)) ** 2 + (dy / max(ry, 1)) ** 2
            if dist2 <= 1.0:
                sx = int(round(base_x + dx))
                sy = int(round(base_y + dy))
                if 0 <= sx < canvas.shape[1] and 0 <= sy < canvas.shape[0]:
                    alpha = (1.0 - dist2) * 0.34
                    canvas[sy, sx] = canvas[sy, sx] * (1.0 - alpha) + shadow_tint * alpha

    p0 = (base_x + 8 * scale, base_y + 2 * scale)
    p1 = (base_x - 20 * scale, base_y - 32 * scale)
    p2 = (base_x - 52 * scale, base_y - 56 * scale)
    p3 = (base_x - 84 * scale, base_y - 60 * scale)
    rod_pts = cubic_bezier_curve(p0, p1, p2, p3, steps=45)

    n_pts = len(rod_pts)
    for i in range(n_pts - 1):
        frac = i / max(n_pts - 1, 1)
        x0, y0 = rod_pts[i]
        x1, y1 = rod_pts[i + 1]
        if frac < 0.22:
            thick = max(2.6, 4.0 * scale)
            col = grip_col
        else:
            thick = max(1.3, (3.6 * (1.0 - 0.68 * frac)) * scale)
            col = [
                rod_base[0] * (1.0 - frac) + rod_tip[0] * frac,
                rod_base[1] * (1.0 - frac) + rod_tip[1] * frac,
                rod_base[2] * (1.0 - frac) + rod_tip[2] * frac,
            ]
        _fill_thick_segment(canvas, x0, y0, x1, y1, thick, col)

    for joint_idx in [11, 22, 33]:
        jx, jy = rod_pts[joint_idx]
        fill_circle(canvas, int(round(jx)), int(round(jy)), max(2, int(round(2.1 * scale))), grip_col)

    reel_idx = 9
    rx_reel, ry_reel = rod_pts[reel_idx]
    reel_cx = int(round(rx_reel + 2 * scale))
    reel_cy = int(round(ry_reel + 5 * scale))
    reel_r = max(3, int(round(5.0 * scale)))
    fill_circle(canvas, reel_cx, reel_cy, reel_r, reel_col)
    fill_circle(canvas, reel_cx, reel_cy, max(2, reel_r - 2), rod_tip)

    tip_x, tip_y = rod_pts[-1]
    float_x = tip_x - 6 * scale
    float_y = base_y + 24 * scale

    line_pts = cubic_bezier_curve(
        (tip_x, tip_y),
        (tip_x - 4 * scale, tip_y + 24 * scale),
        (float_x + 2 * scale, float_y - 22 * scale),
        (float_x, float_y - 4 * scale),
        steps=35,
    )
    draw_polyline(canvas, line_pts, line_col)

    ripple = cubic_bezier_curve(
        (float_x - 9 * scale, float_y + 2 * scale),
        (float_x - 3 * scale, float_y + 4.5 * scale),
        (float_x + 3 * scale, float_y + 4.5 * scale),
        (float_x + 9 * scale, float_y + 2 * scale),
        steps=18,
    )
    draw_polyline(canvas, ripple, ripple_col)

    fr = max(2, int(round(3.8 * scale)))
    f_cx = int(round(float_x))
    f_cy = int(round(float_y))
    fill_circle(canvas, f_cx, f_cy - max(1, int(round(1.5 * scale))), fr, float_top)
    fill_circle(canvas, f_cx, f_cy + max(1, int(round(2.0 * scale))), max(2, fr - 1), float_bot)


def draw_bicycle(canvas, base_x=785, base_y=470, scale=1.02, mode="day"):
    if mode == "day":
        tire_col = [0.13, 0.15, 0.18]
        rim_col = [0.78, 0.81, 0.85]
        frame_main = [0.64, 0.39, 0.17]
        frame_hi = [0.86, 0.62, 0.36]
        seat_col = [0.48, 0.28, 0.11]
        handle_col = [0.12, 0.14, 0.17]
        ground_inner_col = [0.34, 0.80, 0.14]
        shadow_tint = np.array([0.20, 0.56, 0.09])
    else:
        tire_col = [0.08, 0.09, 0.12]
        rim_col = [0.45, 0.48, 0.52]
        frame_main = [0.34, 0.20, 0.10]
        frame_hi = [0.50, 0.33, 0.18]
        seat_col = [0.24, 0.14, 0.06]
        handle_col = [0.06, 0.07, 0.09]
        ground_inner_col = [0.34, 0.80, 0.14]
        shadow_tint = np.array([0.12, 0.36, 0.06])

    wheel_r = int(round(20 * scale))
    wheel_y = int(round(base_y - wheel_r))
    back_wx = int(round(base_x - 28 * scale))
    front_wx = int(round(base_x + 28 * scale))

    rx = int(round(46 * scale))
    ry = max(2, int(round(4 * scale)))
    for dy in range(-ry, ry + 1):
        for dx in range(-rx, rx + 1):
            dist2 = (dx / max(rx, 1)) ** 2 + (dy / max(ry, 1)) ** 2
            if dist2 <= 1.0:
                sx = int(round(base_x + dx))
                sy = int(round(base_y + dy))
                if 0 <= sx < canvas.shape[1] and 0 <= sy < canvas.shape[0]:
                    alpha = (1.0 - dist2) * 0.38
                    canvas[sy, sx] = canvas[sy, sx] * (1.0 - alpha) + shadow_tint * alpha

    for wx in [back_wx, front_wx]:
        fill_circle(canvas, wx, wheel_y, wheel_r, tire_col)
        inner_r = max(3, int(round(wheel_r - 4.2 * scale)))
        fill_circle(canvas, wx, wheel_y, inner_r, ground_inner_col)

        num_spokes = 6
        for k in range(num_spokes):
            ang = k * (np.pi / num_spokes)
            ex = wx + inner_r * np.cos(ang)
            ey = wheel_y + inner_r * np.sin(ang)
            _fill_thick_segment(canvas, wx, wheel_y, ex, ey, max(1.6, 1.8 * scale), rim_col)

        hub_r = max(2, int(round(3.2 * scale)))
        fill_circle(canvas, wx, wheel_y, hub_r, handle_col)

    bb_x = base_x - 3 * scale
    bb_y = wheel_y + 1 * scale

    seat_post_top_x = base_x - 13 * scale
    seat_post_top_y = wheel_y - 24 * scale

    head_top_x = base_x + 17 * scale
    head_top_y = wheel_y - 22 * scale

    pipe_w = max(2.6, 3.4 * scale)
    _fill_thick_segment(canvas, back_wx, wheel_y, bb_x, bb_y, pipe_w, frame_main)
    _fill_thick_segment(canvas, back_wx, wheel_y, seat_post_top_x, seat_post_top_y, pipe_w, frame_main)
    _fill_thick_segment(canvas, bb_x, bb_y, seat_post_top_x, seat_post_top_y, pipe_w * 1.1, frame_hi)
    _fill_thick_segment(canvas, bb_x, bb_y, head_top_x, head_top_y, pipe_w * 1.1, frame_main)
    _fill_thick_segment(canvas, seat_post_top_x, seat_post_top_y, head_top_x, head_top_y, pipe_w * 1.1, frame_hi)
    _fill_thick_segment(canvas, head_top_x, head_top_y, front_wx, wheel_y, pipe_w, frame_main)

    _fill_thick_segment(canvas, seat_post_top_x, seat_post_top_y, seat_post_top_x - 2 * scale, seat_post_top_y - 6 * scale, max(2.0, 2.4 * scale), handle_col)
    seat_poly = [
        (seat_post_top_x - 10 * scale, seat_post_top_y - 9 * scale),
        (seat_post_top_x + 7 * scale, seat_post_top_y - 9 * scale),
        (seat_post_top_x + 5 * scale, seat_post_top_y - 5 * scale),
        (seat_post_top_x - 8 * scale, seat_post_top_y - 5 * scale),
    ]
    fill_polygon_scanline(canvas, seat_poly, seat_col)
    draw_polyline(canvas, seat_poly, handle_col, closed=True)

    bar_top_x = head_top_x - 2 * scale
    bar_top_y = head_top_y - 9 * scale
    _fill_thick_segment(canvas, head_top_x, head_top_y, bar_top_x, bar_top_y, max(2.0, 2.4 * scale), handle_col)
    bar_curve = cubic_bezier_curve(
        (bar_top_x - 4 * scale, bar_top_y - 2 * scale),
        (bar_top_x + 4 * scale, bar_top_y - 4 * scale),
        (bar_top_x + 10 * scale, bar_top_y),
        (bar_top_x + 8 * scale, bar_top_y + 5 * scale),
        steps=20,
    )
    _fill_thick_band(canvas, bar_curve, max(2.2, 2.6 * scale), handle_col)

    fill_circle(canvas, int(round(bb_x)), int(round(bb_y)), max(3, int(round(4.2 * scale))), rim_col)
    _fill_thick_segment(canvas, bb_x, bb_y, bb_x + 5 * scale, bb_y + 6 * scale, max(1.8, 2.0 * scale), handle_col)
    _fill_thick_segment(canvas, bb_x + 2 * scale, bb_y + 6 * scale, bb_x + 8 * scale, bb_y + 6 * scale, max(2.0, 2.4 * scale), seat_col)


def draw_swing(canvas, base_x=365, base_y=414, scale=0.86, mode="day"):
    if mode == "day":
        post_hi = [0.82, 0.36, 0.50]
        post_mid = [0.64, 0.24, 0.37]
        post_base = [0.46, 0.16, 0.24]
        beam_main = [0.85, 0.39, 0.43]
        beam_dark = [0.58, 0.22, 0.28]
        seat_shell = [0.66, 0.22, 0.36]
        seat_slat_hi = [0.98, 0.77, 0.62]
        seat_slat_mid = [0.92, 0.64, 0.49]
        rope_col = [0.34, 0.14, 0.22]
        shadow_tint = np.array([0.08, 0.34, 0.04])
    else:
        post_hi = [0.45, 0.18, 0.28]
        post_mid = [0.34, 0.12, 0.20]
        post_base = [0.24, 0.08, 0.14]
        beam_main = [0.46, 0.20, 0.24]
        beam_dark = [0.30, 0.11, 0.15]
        seat_shell = [0.36, 0.12, 0.20]
        seat_slat_hi = [0.56, 0.42, 0.34]
        seat_slat_mid = [0.48, 0.34, 0.27]
        rope_col = [0.18, 0.08, 0.12]
        shadow_tint = np.array([0.04, 0.18, 0.02])

    rx = int(round(62 * scale))
    ry = max(3, int(round(7 * scale)))
    for dy in range(-ry, ry + 1):
        for dx in range(-rx, rx + 1):
            dist2 = (dx / max(rx, 1)) ** 2 + (dy / max(ry, 1)) ** 2
            if dist2 <= 1.0:
                sx = int(round(base_x + dx))
                sy = int(round(base_y + 2 * scale + dy))
                if 0 <= sx < canvas.shape[1] and 0 <= sy < canvas.shape[0]:
                    alpha = (1.0 - dist2) * 0.35
                    canvas[sy, sx] = canvas[sy, sx] * (1.0 - alpha) + shadow_tint * alpha

    top_y = base_y - 86 * scale
    leg_w = max(3.6, 5.2 * scale)
    beam_h = max(4.2, 6.2 * scale)

    groups = [
        (base_x - 42 * scale, base_x - 56 * scale, base_x - 28 * scale),
        (base_x + 42 * scale, base_x + 28 * scale, base_x + 56 * scale),
    ]

    for top_x, foot_l, foot_r in groups:
        _fill_thick_segment(canvas, top_x, top_y, foot_r, base_y - 2 * scale, leg_w * 0.9, post_base)
        _fill_thick_segment(canvas, top_x, top_y, foot_l, base_y, leg_w, post_mid)
        _fill_thick_segment(
            canvas,
            top_x - 1.2 * scale,
            top_y,
            foot_l - 1.2 * scale,
            base_y - 1 * scale,
            max(1.5, leg_w * 0.35),
            post_hi,
        )
        mid_y = base_y - 14 * scale
        base_foot_x = foot_l + (top_x - foot_l) * (14.0 / max(base_y - top_y, 1.0))
        _fill_thick_segment(canvas, base_foot_x, mid_y, foot_l, base_y, leg_w * 1.05, post_base)

        cap_poly = [
            (top_x - 10 * scale, top_y - 7 * scale),
            (top_x + 10 * scale, top_y - 4 * scale),
            (top_x + 8 * scale, top_y + 2 * scale),
            (top_x - 12 * scale, top_y - 1 * scale),
        ]
        fill_polygon_scanline(canvas, cap_poly, post_hi)
        draw_polyline(canvas, cap_poly, beam_dark, closed=True)

    beam_l = base_x - 48 * scale
    beam_r = base_x + 48 * scale
    beam_poly = [
        (beam_l, top_y - beam_h * 0.5),
        (beam_r, top_y - beam_h * 0.5),
        (beam_r, top_y + beam_h * 0.5),
        (beam_l, top_y + beam_h * 0.5),
    ]
    fill_polygon_scanline(canvas, beam_poly, beam_main)
    _fill_thick_segment(canvas, beam_l, top_y + beam_h * 0.35, beam_r, top_y + beam_h * 0.35, max(1.5, 2.0 * scale), beam_dark)

    rope_l_x = base_x - 18 * scale
    rope_r_x = base_x + 18 * scale
    seat_y = base_y - 27 * scale
    rope_w = max(1.6, 2.0 * scale)

    _fill_thick_segment(canvas, rope_l_x, top_y + beam_h * 0.3, rope_l_x, seat_y + 2 * scale, rope_w, rope_col)
    _fill_thick_segment(canvas, rope_r_x, top_y + beam_h * 0.3, rope_r_x, seat_y + 2 * scale, rope_w, rope_col)

    seat_l = base_x - 24 * scale
    seat_r = base_x + 24 * scale
    back_top_y = seat_y - 24 * scale

    back_body = [
        (rope_l_x - 3 * scale, back_top_y),
        (rope_r_x + 3 * scale, back_top_y),
        (seat_r - 2 * scale, seat_y + 3 * scale),
        (seat_l + 2 * scale, seat_y + 3 * scale),
    ]
    fill_polygon_scanline(canvas, back_body, seat_shell)
    draw_polyline(canvas, back_body, rope_col, closed=True)

    for idx_s in range(3):
        sy = back_top_y + 3 * scale + idx_s * (5.2 * scale)
        slat_poly = [
            (rope_l_x - 1 * scale, sy),
            (rope_r_x + 1 * scale, sy),
            (rope_r_x + 1 * scale, sy + 3.4 * scale),
            (rope_l_x - 1 * scale, sy + 3.4 * scale),
        ]
        fill_polygon_scanline(canvas, slat_poly, seat_slat_hi if idx_s < 2 else seat_slat_mid)

    seat_curve_top = cubic_bezier_curve(
        (seat_l - 4 * scale, seat_y - 2 * scale),
        (base_x - 10 * scale, seat_y + 2 * scale),
        (base_x + 10 * scale, seat_y + 2 * scale),
        (seat_r + 4 * scale, seat_y - 2 * scale),
        steps=24,
    )
    seat_curve_bot = cubic_bezier_curve(
        (seat_l - 2 * scale, seat_y + 6 * scale),
        (base_x - 8 * scale, seat_y + 9 * scale),
        (base_x + 8 * scale, seat_y + 9 * scale),
        (seat_r + 2 * scale, seat_y + 6 * scale),
        steps=24,
    )
    seat_base_poly = seat_curve_top + list(reversed(seat_curve_bot))
    fill_polygon_scanline(canvas, seat_base_poly, seat_shell)
    draw_polyline(canvas, seat_base_poly, rope_col, closed=True)

    front_slat = cubic_bezier_curve(
        (seat_l - 1 * scale, seat_y + 0.5 * scale),
        (base_x - 8 * scale, seat_y + 3.5 * scale),
        (base_x + 8 * scale, seat_y + 3.5 * scale),
        (seat_r + 1 * scale, seat_y + 0.5 * scale),
        steps=20,
    )
    _fill_thick_band(canvas, front_slat, max(2.2, 3.0 * scale), seat_slat_hi)

    for hx, hy in [
        (rope_l_x, top_y + beam_h * 0.4),
        (rope_r_x, top_y + beam_h * 0.4),
        (rope_l_x, seat_y + 2 * scale),
        (rope_r_x, seat_y + 2 * scale),
    ]:
        fill_circle(canvas, int(round(hx)), int(round(hy)), max(2, int(round(2.5 * scale))), rope_col)


def draw_single_tree(canvas, base_x, base_y, scale=1.0):
    trunk_color = [0.24, 0.14, 0.06]

    shadow_tint = np.array([0.14, 0.44, 0.06])
    for dy in range(-3, 4):
        for dx in range(-int(14 * scale), int(14 * scale) + 1):
            dist2 = (dx / (14 * scale)) ** 2 + (dy / 3.5) ** 2
            if dist2 <= 1.0:
                sx = int(round(base_x + dx))
                sy = int(round(base_y + dy))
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
    draw_single_tree(canvas, base_x=765, base_y=397, scale=1.05)
    draw_single_tree(canvas, base_x=820, base_y=398, scale=0.95)


def _draw_rounded_slat(canvas, x, y, w, h, fill_col, edge_col, highlight_col=None):
    r = min(h * 0.35, 4.0)
    top_curve = cubic_bezier_curve((x, y + r), (x, y), (x + r, y), (x + r, y), steps=10)
    tr_curve = cubic_bezier_curve((x + w - r, y), (x + w, y), (x + w, y + r), (x + w, y + r), steps=10)
    br_curve = cubic_bezier_curve((x + w, y + h - r), (x + w, y + h), (x + w - r, y + h), (x + w - r, y + h), steps=10)
    bl_curve = cubic_bezier_curve((x + r, y + h), (x, y + h), (x, y + h - r), (x, y + h - r), steps=10)

    poly = top_curve + tr_curve + br_curve + bl_curve
    fill_polygon_scanline(canvas, poly, fill_col)
    if highlight_col is not None:
        draw_line_dda(canvas, x + r, y + 1.5, x + w - r, y + 1.5, highlight_col)
    draw_polyline(canvas, poly, edge_col, closed=True)


def draw_bench(canvas, base_x=225, base_y=595, scale=1.45, mode="day", facing="right"):
    if mode == "day":
        wood_light = [0.76, 0.49, 0.24]
        wood_mid = [0.64, 0.39, 0.17]
        wood_dark = [0.48, 0.28, 0.11]
        wood_highlight = [0.86, 0.62, 0.36]
        iron_main = [0.22, 0.25, 0.29]
        iron_dark = [0.12, 0.14, 0.17]
        shadow_tint = np.array([0.03, 0.26, 0.02])
    else:
        wood_light = [0.42, 0.26, 0.13]
        wood_mid = [0.34, 0.20, 0.10]
        wood_dark = [0.24, 0.14, 0.06]
        wood_highlight = [0.50, 0.33, 0.18]
        iron_main = [0.14, 0.16, 0.20]
        iron_dark = [0.08, 0.09, 0.12]
        shadow_tint = np.array([0.02, 0.12, 0.03])

    flip = (facing == "right")

    def fx(x_val):
        if flip:
            return 2.0 * base_x - x_val
        return x_val

    def flip_poly(pts):
        if not flip:
            return pts
        out = []
        for px, py in pts:
            out.append((fx(px), py))
        return out

    rx = int(76 * scale)
    ry = max(3, int(6 * scale))
    for dy in range(-ry, ry + 1):
        for dx in range(-rx, rx + 1):
            dist2 = (dx / max(rx, 1)) ** 2 + (dy / max(ry, 1)) ** 2
            if dist2 <= 1.0:
                sx = int(round(base_x + dx))
                sy = int(round(base_y + dy))
                if 0 <= sx < canvas.shape[1] and 0 <= sy < canvas.shape[0]:
                    alpha = (1.0 - dist2) * 0.42
                    canvas[sy, sx] = canvas[sy, sx] * (1.0 - alpha) + shadow_tint * alpha

    w = 136 * scale
    left = base_x - w / 2.0
    right = base_x + w / 2.0
    seat_y = base_y - 26 * scale
    top_y = base_y - 68 * scale

    leg_offsets = [18 * scale, w - 18 * scale]
    for off in leg_offsets:
        lx = left + off
        back_post = flip_poly([
            (lx - 4 * scale, top_y),
            (lx + 2 * scale, top_y),
            (lx + 5 * scale, seat_y + 4 * scale),
            (lx - 1 * scale, seat_y + 4 * scale),
        ])
        fill_polygon_scanline(canvas, back_post, iron_main)
        draw_polyline(canvas, back_post, iron_dark, closed=True)

        front_leg = flip_poly([
            (lx - 3 * scale, seat_y + 4 * scale),
            (lx + 4 * scale, seat_y + 4 * scale),
            (lx + 5 * scale, base_y),
            (lx - 2 * scale, base_y),
        ])
        fill_polygon_scanline(canvas, front_leg, iron_main)
        draw_polyline(canvas, front_leg, iron_dark, closed=True)

    slat_w = w - 10 * scale
    slat_x = left + 5 * scale
    slat_h = 8.5 * scale
    gap = 4.0 * scale
    slat_styles = [wood_light, wood_mid, wood_light]

    for i in range(3):
        sy = top_y + 3 * scale + i * (slat_h + gap) - i * 0.8 * scale
        draw_x = fx(slat_x + slat_w) if flip else slat_x
        _draw_rounded_slat(
            canvas, draw_x, sy, slat_w, slat_h,
            slat_styles[i], wood_dark, wood_highlight
        )

    seat_back_x = fx(left + 2 * scale + (w - 4 * scale)) if flip else (left + 2 * scale)
    _draw_rounded_slat(
        canvas, seat_back_x, seat_y - 6 * scale, w - 4 * scale, 7 * scale,
        wood_mid, wood_dark, wood_highlight
    )

    seat_front_x = fx(left + w) if flip else left
    _draw_rounded_slat(
        canvas, seat_front_x, seat_y + 1 * scale, w, 8 * scale,
        wood_light, wood_dark, wood_highlight
    )

    arm_half_w = 2.6 * scale
    for side, lx in [("L", left + 16 * scale), ("R", right - 16 * scale)]:
        dir_sign = -1 if side == "L" else 1
        arm_curve = cubic_bezier_curve(
            (lx, top_y + 22 * scale),
            (lx + dir_sign * 14 * scale, top_y + 20 * scale),
            (lx + dir_sign * 16 * scale, seat_y - 4 * scale),
            (lx + dir_sign * 4 * scale, seat_y + 2 * scale),
            steps=40,
        )
        upper_edge = []
        for px, py in arm_curve:
            upper_edge.append((fx(px), py - arm_half_w))

        lower_edge = []
        for px, py in reversed(arm_curve):
            lower_edge.append((fx(px), py + arm_half_w))

        arm_poly = upper_edge + lower_edge
        fill_polygon_scanline(canvas, arm_poly, iron_main)
        draw_polyline(canvas, arm_poly, iron_dark, closed=True)
        fill_circle(canvas, fx(lx + 2 * scale), seat_y + 5 * scale, max(1, int(2 * scale)), wood_highlight)


def show_and_save(canvas, filename="scene_with_bench.png"):
    saved = False
    if HAS_MATPLOTLIB:
        try:
            plt.figure(figsize=(10, 7))
            plt.imshow(np.clip(canvas, 0.0, 1.0))
            plt.axis("off")
            plt.tight_layout(pad=0)
            plt.savefig(filename, dpi=120)
            saved = True
            plt.show()
        except Exception as exc:
            print("Matplotlib info:", exc)

    if not saved:
        try:
            from PIL import Image
            img = Image.fromarray((np.clip(canvas, 0.0, 1.0) * 255).astype(np.uint8))
            img.save(filename)
            saved = True
            print("Saved:", filename)
        except Exception as exc:
            print("Save info:", exc)


if __name__ == "__main__":
    canvas = create_canvas()
    draw_sky(canvas)
    draw_sun(canvas)
    draw_clouds(canvas)
    draw_ground(canvas)
    draw_river(canvas)
    draw_bridge(canvas, center_x=518, center_y=542, scale=1.06, mode="day")
    draw_trees(canvas)
    draw_swing(canvas, base_x=365, base_y=414, scale=0.86, mode="day")
    draw_bench(canvas, base_x=215, base_y=386, scale=0.80, mode="day", facing="right")
    draw_bench(canvas, base_x=225, base_y=595, scale=1.45, mode="day", facing="right")
    draw_bicycle(canvas, base_x=785, base_y=470, scale=1.02, mode="day")

    # تم تحريك السنارة ناحية اليمين وفوق قليلاً
    draw_fishing_rod(canvas, base_x=630, base_y=595, scale=0.76, mode="day")

    draw_kite(canvas, cx=795, cy=245, scale=0.95, mode="day")

    # تم تحريك المفرش ناحية اليمين وتحت قليلاً
    draw_picnic_blanket(canvas, base_x=830, base_y=535, scale=1.05, mode="day")

    show_and_save(canvas)
    print("HAS_MATPLOTLIB:", HAS_MATPLOTLIB)
    print("Canvas shape:", canvas.shape)