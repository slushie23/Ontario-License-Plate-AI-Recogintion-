from skimage import measure
from skimage.measure import regionprops
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import Plate_localization

label_image = measure.label(Plate_localization.binary_car_image)
height, width = label_image.shape

# Looser constraints
min_height = 0.05 * height     # was 0.08
max_height = 0.3 * height      # was 0.2
min_width = 0.10 * width       # was 0.15
max_width = 0.6 * width        # was 0.4

plate_like_objects = []
plate_objects_coordinates = []

fig, ax = plt.subplots(1)
ax.imshow(Plate_localization.gray_car_image, cmap="gray")

for region in regionprops(label_image):
    if region.area < 80:
        continue

    min_row, min_col, max_row, max_col = region.bbox
    region_height = max_row - min_row
    region_width = max_col - min_col
    aspect_ratio = region_width / region_height if region_height != 0 else 0

    print(f"Region: height={region_height}, width={region_width}, ratio={aspect_ratio:.2f}")

    # iltering plate candidates
    if (min_height <= region_height <= max_height and
        min_width <= region_width <= max_width and
        1.5 < aspect_ratio < 7):  # plate width is usually much greater than height
        plate_img = Plate_localization.binary_car_image[min_row:max_row, min_col:max_col]
        plate_like_objects.append(plate_img)
        plate_objects_coordinates.append((min_row, min_col, max_row, max_col))

        rect = patches.Rectangle((min_col, min_row), region_width, region_height,
                                 edgecolor='red', linewidth=2, fill=False)
        ax.add_patch(rect)

print(f"\nDetected {len(plate_like_objects)} plate-like region(s).")
plt.title("Filtered Plate Candidates")
plt.show()

