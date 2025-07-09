import numpy as np  
from skimage.transform import resize
from skimage import measure
from skimage.measure import regionprops
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import CCA2

# Invert the license plate region to make characters white on black
license_plate = np.invert(CCA2.plate_like_objects[0])

# 🔧 Add a 3-pixel black border to disconnect edge characters from the frame
border_thickness = 3
license_plate[:border_thickness, :] = 0                    # top
license_plate[-border_thickness*2:, :] = 0                   # bottom
license_plate[:, :border_thickness] = 0                    # left
license_plate[:, -border_thickness:] = 0                   # right

# 🔧 Hardcoded blackout box to remove center crown/emblem
h, w = license_plate.shape
crown_top = int(0.2 * h)
crown_bottom = int(0.8 * h)
crown_left = int(0.5 * w)
crown_right = int(0.58 * w)
license_plate[crown_top:crown_bottom, crown_left:crown_right] = 0

# Label connected components
labelled_plate = measure.label(license_plate)

# Setup plot
fig, ax1 = plt.subplots(1)
ax1.imshow(license_plate, cmap="gray")

# Character dimension thresholds
character_dimensions = (
    0.30 * license_plate.shape[0],  # min height
    0.90 * license_plate.shape[0],  # max height
    0.02 * license_plate.shape[1],  # min width
    0.20 * license_plate.shape[1]   # max width
)
min_height, max_height, min_width, max_width = character_dimensions

characters = []
column_list = []

# Character segmentation
for region in regionprops(labelled_plate):
    y0, x0, y1, x1 = region.bbox
    region_height = y1 - y0
    region_width = x1 - x0

    if (
        min_height < region_height < max_height and
        min_width < region_width < max_width and
        region.area > 50
    ):
        roi = license_plate[y0:y1, x0:x1]

        # Draw red rectangle
        rect_border = patches.Rectangle(
            (x0, y0), x1 - x0, y1 - y0,
            edgecolor="red", linewidth=2, fill=False
        )
        ax1.add_patch(rect_border)

        # Resize to 20x20
        resized_char = resize(roi, (20, 20))
        characters.append(resized_char)
        column_list.append(x0)

# Sort characters left to right
characters = [char for _, char in sorted(zip(column_list, characters), key=lambda pair: pair[0])]

plt.show()
