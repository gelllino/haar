import matplotlib.pyplot as plt
from skimage.io import imread
from skimage.color import rgb2gray
from skimage.transform import resize
from skimage.feature import haar_like_feature, haar_like_feature_coord, draw_haar_like_feature
import numpy as np
import os

image_path = 'imagem.jpg'

if not os.path.exists(image_path):
    raise FileNotFoundError(f"Imagem não encontrada: {image_path}")

image = imread(image_path)
gray_image = rgb2gray(image)
gray_image = resize(gray_image, (64, 64), anti_aliasing=True)
window = gray_image[0:32, 0:32]

feature_types = ['type-2-x', 'type-2-y', 'type-3-x', 'type-3-y', 'type-4']
features = haar_like_feature(window, 0, 0, window.shape[0], window.shape[1], feature_type=feature_types)

feature_coords, feature_types_found = haar_like_feature_coord(
    width=window.shape[0],
    height=window.shape[1],
    feature_type=feature_types
)

N = 9
start_index = 100

fig, axes = plt.subplots(3, 3, figsize=(10, 10))
axes = axes.ravel()

for i in range(N):
    ax = axes[i]
    idx = start_index + i
    feature_img = draw_haar_like_feature(window, 0, 0, window.shape[0], window.shape[1], [feature_coords[idx]])
    
    ax.imshow(feature_img, cmap='gray')
    ax.set_title(f"Feature {idx}\n{feature_types_found[idx]}")
    ax.axis('off')

plt.suptitle("Exemplos de Features HAAR extraídas de uma região da imagem", fontsize=14)
plt.tight_layout()
plt.show()

print("Valores das primeiras 10 features extraídas:")
print(np.round(features[:10], 4))
