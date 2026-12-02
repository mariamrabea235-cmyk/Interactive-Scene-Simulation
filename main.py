"""
main.py - scene assembly ONLY.

The background, characters and objects modules are NOT touched.
All coordinates live in LAYOUT below, so the animation team can change
a position (or call draw_scene() with a modified copy of LAYOUT every frame)
without touching any drawing code.

Canvas: 1000 x 700, (0, 0) is the top-left corner, y grows downward.
"""

import copy
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import background11 as bg
import characters as ch
import objects as obj

WIDTH, HEIGHT = 1000, 700
MODE = "day"
DEBUG_GRID = False
SHOW_BUBBLES = True


# ---------------------------------------------------------------------------
# LAYOUT: all positions and scales are controlled from here.
# ---------------------------------------------------------------------------

LAYOUT = {

    # Ground-level objects
    "bridge": dict(center_x=518, center_y=542, scale=1.00),
    "blanket": dict(base_x=885, base_y=585, scale=0.80),

    # Park furniture
    "bench_back": dict(
        base_x=195, base_y=395, scale=0.65, facing="right"
    ),
    "bench_front": dict(
        base_x=205, base_y=620, scale=1.05, facing="right"
    ),
    "swing": dict(
        base_x=345, base_y=415, scale=0.82
    ),

    # Characters
    "camera_boy": dict(
        ox=130, oy=355, scale=0.46, facing=1
    ),
    "red_boy": dict(
        cx=340, cy=485, body_scale=0.36, head_ratio=0.76
    ),
    "playing_boy": dict(
        cx=95, cy=525, scale=0.36, facing=1.0
    ),
    "boy": dict(
        cx=675, cy=470, scale=0.55, facing=1
    ),
    "girl": dict(
        cx=760, cy=470, scale=0.58, facing=-1
    ),

    # Fisherman (positioned on the lower-left bank so the rod drops in the river)
    "fisherman": dict(
        ox=295, oy=455, scale=0.30
    ),

    # Bicycle
    "bicycle": dict(
        base_x=840, base_y=505, scale=0.88
    ),

    # Sky (string tip lands right on the yellow-cap boy's raised hand)
    "kite": dict(
        cx=92, cy=261, scale=0.62
    ),
}


# ---------------------------------------------------------------------------
# Linked object offsets
# ---------------------------------------------------------------------------

# Bench aligned under the fisherman's seat
SEAT_OFFSET = (118, 178)
SEAT_SCALE = 0.56

ROD_GRIP_OFFSET = (154, 135)
ROD_SCALE = 1.20

RIDER_OFFSET = (-10, -62)
RIDER_SCALE = 0.44


# ---------------------------------------------------------------------------
# Compact oval speech bubbles close to each character's head:
# (center_x, center_y, rx, ry, target_x, target_y, text)
# ---------------------------------------------------------------------------

SPEECH_BUBBLES = [
    (80, 442, 34, 17, 94, 472, "هاهاها"),
    (284, 412, 34, 17, 322, 436, "هاهاها"),
    (426, 490, 56, 17, 422, 515, "السمك كتير النهارده"),
    (664, 382, 44, 17, 674, 408, "الجو جميل اوي"),
    (814, 392, 40, 17, 772, 415, "يلا نفطر هنا"),
]


# ---------------------------------------------------------------------------
# Character feet positions for drawing order
# ---------------------------------------------------------------------------

FEET_OFFSET = {
    "camera_boy": 68,
    "red_boy": 92,
    "playing_boy": 105,
    "boy": 122,
    "girl": 128,
}


# ---------------------------------------------------------------------------
# Fishing rod helper
# ---------------------------------------------------------------------------

def _draw_rod_mirrored(canvas, grip_x, grip_y, scale):

    grip_x = int(round(grip_x))
    grip_y = int(round(grip_y))

    layer = np.zeros_like(canvas)

    obj.draw_fishing_rod(
        layer,
        base_x=grip_x,
        base_y=grip_y,
        scale=scale,
        mode=MODE
    )

    ys, xs = np.where(np.any(layer > 0, axis=2))

    if len(xs) == 0:
        return

    x0 = int(xs.min())
    x1 = int(xs.max()) + 1
    y0 = int(ys.min())
    y1 = int(ys.max()) + 1

    crop = layer[y0:y1, x0:x1][:, ::-1, :]
    mask = np.any(crop > 0, axis=2)

    dest_x0 = 2 * grip_x - x1
    dest_x1 = dest_x0 + crop.shape[1]

    cx0 = max(dest_x0, 0)
    cx1 = min(dest_x1, canvas.shape[1])

    if cx1 <= cx0:
        return

    crop = crop[:, cx0 - dest_x0:cx1 - dest_x0]
    mask = mask[:, cx0 - dest_x0:cx1 - dest_x0]

    canvas[y0:y1, cx0:cx1][mask] = crop[mask]


# ---------------------------------------------------------------------------
# Arabic text & oval speech bubbles helpers
# ---------------------------------------------------------------------------

_ARABIC_FORMS = {
    "ا": ("\uFE8D", "\uFE8E", "\uFE8D", "\uFE8E"),
    "أ": ("\uFE83", "\uFE84", "\uFE83", "\uFE84"),
    "إ": ("\uFE87", "\uFE88", "\uFE87", "\uFE88"),
    "آ": ("\uFE81", "\uFE82", "\uFE81", "\uFE82"),
    "ب": ("\uFE8F", "\uFE90", "\uFE91", "\uFE92"),
    "ت": ("\uFE95", "\uFE96", "\uFE97", "\uFE98"),
    "ث": ("\uFE99", "\uFE9A", "\uFE9B", "\uFE9C"),
    "ج": ("\uFE9D", "\uFE9E", "\uFE9F", "\uFEA0"),
    "ح": ("\uFEA1", "\uFEA2", "\uFEA3", "\uFEA4"),
    "خ": ("\uFEA5", "\uFEA6", "\uFEA7", "\uFEA8"),
    "د": ("\uFEA9", "\uFEAA", "\uFEA9", "\uFEAA"),
    "ذ": ("\uFEAB", "\uFEAC", "\uFEAB", "\uFEAC"),
    "ر": ("\uFEAD", "\uFEAE", "\uFEAD", "\uFEAE"),
    "ز": ("\uFEAF", "\uFEB0", "\uFEAF", "\uFEB0"),
    "س": ("\uFEB1", "\uFEB2", "\uFEB3", "\uFEB4"),
    "ش": ("\uFEB5", "\uFEB6", "\uFEB7", "\uFEB8"),
    "ص": ("\uFEB9", "\uFEBA", "\uFEBB", "\uFEBC"),
    "ض": ("\uFEBD", "\uFEBE", "\uFEBF", "\uFEC0"),
    "ط": ("\uFEC1", "\uFEC2", "\uFEC3", "\uFEC4"),
    "ظ": ("\uFEC5", "\uFEC6", "\uFEC7", "\uFEC8"),
    "ع": ("\uFEC9", "\uFECA", "\uFECB", "\uFECC"),
    "غ": ("\uFECD", "\uFECE", "\uFECF", "\uFED0"),
    "ف": ("\uFED1", "\uFED2", "\uFED3", "\uFED4"),
    "ق": ("\uFED5", "\uFED6", "\uFED7", "\uFED8"),
    "ك": ("\uFED9", "\uFEDA", "\uFEDB", "\uFEDC"),
    "ل": ("\uFEDD", "\uFEDE", "\uFEDF", "\uFEE0"),
    "م": ("\uFEE1", "\uFEE2", "\uFEE3", "\uFEE4"),
    "ن": ("\uFEE5", "\uFEE6", "\uFEE7", "\uFEE8"),
    "ه": ("\uFEE9", "\uFEEA", "\uFEEB", "\uFEEC"),
    "ة": ("\uFE93", "\uFE94", "\uFE93", "\uFE94"),
    "و": ("\uFEED", "\uFEEE", "\uFEED", "\uFEEE"),
    "ؤ": ("\uFE85", "\uFE86", "\uFE85", "\uFE86"),
    "ى": ("\uFEEF", "\uFEF0", "\uFEEF", "\uFEF0"),
    "ي": ("\uFEF1", "\uFEF2", "\uFEF3", "\uFEF4"),
    "ئ": ("\uFE89", "\uFE8A", "\uFE8B", "\uFE8C"),
    "ء": ("\uFE80", "\uFE80", "\uFE80", "\uFE80"),
}
_NON_CONNECTING_AFTER = set("اأإآدذرزووؤىةء")
_LAM_ALEF = {
    "ا": ("\uFEF5", "\uFEF6"),
    "أ": ("\uFEF7", "\uFEF8"),
    "إ": ("\uFEF9", "\uFEFA"),
    "آ": ("\uFEF5", "\uFEF6"),
}


def _load_arabic_font(size=12):
    candidates = [
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\tahomabd.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
        r"C:\Windows\Fonts\seguisb.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _format_arabic_text(text):
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        return get_display(arabic_reshaper.reshape(text))
    except Exception:
        pass

    merged = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "ل" and (i + 1) < n and text[i + 1] in _LAM_ALEF:
            prev_ch = text[i - 1] if i > 0 else ""
            conn_prev = (prev_ch in _ARABIC_FORMS) and (prev_ch not in _NON_CONNECTING_AFTER)
            lig_isolated, lig_final = _LAM_ALEF[text[i + 1]]
            merged.append((lig_final if conn_prev else lig_isolated, False, False))
            i += 2
        else:
            merged.append((text[i], True, True))
            i += 1

    shaped = []
    m = len(merged)
    for idx, (token, can_conn_prev, can_conn_next) in enumerate(merged):
        if token not in _ARABIC_FORMS:
            shaped.append(token)
            continue

        prev_tok = merged[idx - 1][0] if idx > 0 else ""
        prev_can_next = merged[idx - 1][2] if idx > 0 else False
        next_tok = merged[idx + 1][0] if idx + 1 < m else ""
        next_can_prev = merged[idx + 1][1] if idx + 1 < m else False

        conn_prev = (
            can_conn_prev
            and prev_can_next
            and (prev_tok in _ARABIC_FORMS)
            and (prev_tok not in _NON_CONNECTING_AFTER)
        )
        conn_next = (
            can_conn_next
            and next_can_prev
            and (next_tok in _ARABIC_FORMS)
            and (token not in _NON_CONNECTING_AFTER)
        )

        form_idx = (1 if conn_prev else 0) + (2 if conn_next else 0)
        shaped.append(_ARABIC_FORMS[token][form_idx])

    return "".join(reversed(shaped))


def _draw_speech_bubbles(img):

    d = ImageDraw.Draw(img)
    font = _load_arabic_font(size=12)

    for bx, by, rx, ry, tx, ty, text in SPEECH_BUBBLES:
        rendered = _format_arabic_text(text)
        bbox = d.textbbox((0, 0), rendered, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]

        rx = max(rx, tw // 2 + 10)
        ry = max(ry, th // 2 + 8)

        angle = np.arctan2(ty - by, tx - bx)
        spread = 0.20
        p1 = (
            bx + (rx - 2) * np.cos(angle - spread),
            by + (ry - 2) * np.sin(angle - spread),
        )
        p2 = (
            bx + (rx - 2) * np.cos(angle + spread),
            by + (ry - 2) * np.sin(angle + spread),
        )
        tip = (tx, ty)

        # 1. Draw pointer outline + fill
        d.polygon([p1, p2, tip], fill=(255, 255, 255), outline=(25, 25, 30))

        # 2. Draw compact white oval with crisp dark border
        d.ellipse(
            [(bx - rx, by - ry), (bx + rx, by + ry)],
            fill=(255, 255, 255),
            outline=(25, 25, 30),
            width=2
        )

        # 3. Re-fill inner triangle without outline to seamlessly merge tail into oval
        inner_p1 = (
            bx + (rx - 4) * np.cos(angle - spread * 0.85),
            by + (ry - 4) * np.sin(angle - spread * 0.85),
        )
        inner_p2 = (
            bx + (rx - 4) * np.cos(angle + spread * 0.85),
            by + (ry - 4) * np.sin(angle + spread * 0.85),
        )
        d.polygon([inner_p1, inner_p2, tip], fill=(255, 255, 255))

        # 4. Draw centered Arabic text inside the oval
        text_x = bx - (bbox[0] + bbox[2]) / 2.0
        text_y = by - (bbox[1] + bbox[3]) / 2.0
        d.text((text_x, text_y), rendered, fill=(20, 20, 25), font=font)


# ---------------------------------------------------------------------------
# Debug grid
# ---------------------------------------------------------------------------

def _draw_grid(img):

    d = ImageDraw.Draw(img)

    for x in range(0, WIDTH, 50):
        d.line(
            [(x, 0), (x, HEIGHT)],
            fill=(255, 255, 255),
            width=1
        )
        d.text((x + 2, 2), str(x), fill=(0, 0, 0))

    for y in range(0, HEIGHT, 50):
        d.line(
            [(0, y), (WIDTH, y)],
            fill=(255, 255, 255),
            width=1
        )
        d.text((2, y + 2), str(y), fill=(0, 0, 0))


# ---------------------------------------------------------------------------
# Main scene assembly
# ---------------------------------------------------------------------------

def draw_scene(layout=LAYOUT):

    L = layout

    canvas = bg.create_canvas(WIDTH, HEIGHT)

    # Background
    bg.draw_sky(canvas)
    bg.draw_sun(canvas)
    bg.draw_clouds(canvas)
    bg.draw_ground(canvas)
    bg.draw_river(canvas)
    bg.draw_trees(canvas)

    # Ground-level objects
    obj.draw_bridge(canvas, mode=MODE, **L["bridge"])
    obj.draw_picnic_blanket(canvas, mode=MODE, **L["blanket"])

    # Sky objects (kite placed with yellow-cap boy)
    obj.draw_kite(canvas, mode=MODE, **L["kite"])

    # Derived fisherman positions
    fx = L["fisherman"]["ox"]
    fy = L["fisherman"]["oy"]

    seat = dict(
        base_x=fx + SEAT_OFFSET[0],
        base_y=fy + SEAT_OFFSET[1],
        scale=SEAT_SCALE
    )

    grip = (
        fx + ROD_GRIP_OFFSET[0],
        fy + ROD_GRIP_OFFSET[1]
    )

    # Derived cyclist positions
    bx = L["bicycle"]["base_x"]
    by = L["bicycle"]["base_y"]

    rider = dict(
        ox=bx + RIDER_OFFSET[0],
        oy=by + RIDER_OFFSET[1],
        scale=RIDER_SCALE,
        facing=1.0
    )

    # Fisherman group
    def fisherman_group():

        obj.draw_bench(
            canvas,
            mode=MODE,
            facing="right",
            **seat
        )

        ch.draw_hunter(
            canvas,
            **L["fisherman"]
        )

        _draw_rod_mirrored(
            canvas,
            grip[0],
            grip[1],
            ROD_SCALE
        )

    # Cyclist group
    def cyclist_group():

        obj.draw_bicycle(
            canvas,
            mode=MODE,
            **L["bicycle"]
        )

        ch.draw_rider(
            canvas,
            **rider
        )

    # Painter's algorithm
    items = [

        (
            L["bench_back"]["base_y"],
            lambda: obj.draw_bench(
                canvas,
                mode=MODE,
                **L["bench_back"]
            )
        ),

        (
            L["camera_boy"]["oy"] + FEET_OFFSET["camera_boy"],
            lambda: ch.draw_boy_cap_camera_pose(
                canvas,
                **L["camera_boy"]
            )
        ),

        (
            L["swing"]["base_y"],
            lambda: obj.draw_swing(
                canvas,
                mode=MODE,
                **L["swing"]
            )
        ),

        (
            by,
            cyclist_group
        ),

        (
            seat["base_y"],
            fisherman_group
        ),

        (
            L["boy"]["cy"] + FEET_OFFSET["boy"],
            lambda: ch.draw_boy(
                canvas,
                **L["boy"]
            )
        ),

        (
            L["girl"]["cy"] + FEET_OFFSET["girl"],
            lambda: ch.draw_girl(
                canvas,
                **L["girl"]
            )
        ),

        (
            L["bench_front"]["base_y"],
            lambda: obj.draw_bench(
                canvas,
                mode=MODE,
                **L["bench_front"]
            )
        ),

        (
            L["red_boy"]["cy"] + FEET_OFFSET["red_boy"],
            lambda: ch.draw_redshirt_character(
                canvas,
                **L["red_boy"]
            )
        ),

        (
            L["playing_boy"]["cy"] + FEET_OFFSET["playing_boy"],
            lambda: ch.draw_playing_boy(
                canvas,
                **L["playing_boy"]
            )
        ),
    ]

    for _, draw in sorted(items, key=lambda it: it[0]):
        draw()

    return canvas


# ---------------------------------------------------------------------------
# Convert canvas to image
# ---------------------------------------------------------------------------

def to_image(canvas):

    return Image.fromarray(
        (np.clip(canvas, 0.0, 1.0) * 255).astype(np.uint8)
    )


# ---------------------------------------------------------------------------
# Run program
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    scene = draw_scene(copy.deepcopy(LAYOUT))

    img = to_image(scene)

    if SHOW_BUBBLES:
        _draw_speech_bubbles(img)

    img.save("final_scene.png")

    print("Saved final_scene.png")

    if DEBUG_GRID:

        _draw_grid(img)

        img.save("final_scene_grid.png")

        print("Saved final_scene_grid.png")