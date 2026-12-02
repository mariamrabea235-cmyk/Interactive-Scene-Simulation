import background11 as bg
import characters as ch
import objects as obj

WIDTH, HEIGHT = 1000, 700
MODE = "day"

# One shared canvas for the whole scene
canvas = bg.create_canvas(WIDTH, HEIGHT)

# 1) Background
bg.draw_sky(canvas)
bg.draw_sun(canvas)          # defaults from Background module
bg.draw_clouds(canvas)
bg.draw_ground(canvas)
bg.draw_river(canvas)
bg.draw_trees(canvas)

# 2) Objects (coordinates tuned for the current 1000x700 background)
# Keep the bridge centered on the river.
obj.draw_bridge(canvas, center_x=518, center_y=542, scale=1.06, mode=MODE)

# Move the swing farther left to reduce overlap with the seated character.
obj.draw_swing(canvas, base_x=285, base_y=414, scale=0.82, mode=MODE)

# Two benches: one on the upper-left hill and one in the left foreground.
obj.draw_bench(canvas, base_x=215, base_y=386, scale=0.80, mode=MODE, facing="right")
obj.draw_bench(canvas, base_x=225, base_y=595, scale=1.45, mode=MODE, facing="right")

# Keep the bicycle near the rider on the right side.
obj.draw_bicycle(canvas, base_x=785, base_y=470, scale=1.02, mode=MODE)

# Fishing line and float remain directed toward the river.
obj.draw_fishing_rod(canvas, base_x=630, base_y=595, scale=0.76, mode=MODE)

# Kite in the open sky, clear of the trees.
obj.draw_kite(canvas, cx=795, cy=245, scale=0.95, mode=MODE)

# Picnic area on the right foreground.
obj.draw_picnic_blanket(canvas, base_x=830, base_y=535, scale=1.05, mode=MODE)

# 3) Characters
# Character positions are currently defined inside draw_characters().
ch.draw_characters(canvas)

# 4) Save final image
bg.show_and_save(canvas, "final_scene.png")
