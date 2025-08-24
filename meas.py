from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load FastSAM model
sam = sam_model_registry["vit_b"](checkpoint="FastSAM-x.pth")  # Replace with your checkpoint
mask_generator = SamAutomaticMaskGenerator(sam)

# Load your X-ray image
image_path = 'D:/Major project/Project/project/real_xrays/9003175R.png'
image = cv2.imread(image_path)
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Generate masks
masks = mask_generator.generate(image_rgb)

# Visualize masks (optional)
for mask in masks:
    plt.imshow(mask['segmentation'], alpha=0.5)
plt.imshow(image_rgb)
plt.axis('off')
plt.show()

