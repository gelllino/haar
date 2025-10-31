import matplotlib.pyplot as plt
from skimage.io import imread
from skimage.color import rgb2gray
from skimage.transform import resize
from skimage.feature import haar_like_feature, haar_like_feature_coord, draw_haar_like_feature
import numpy as np
import os

# ======== CONFIGURAÇÃO ===========
# Caminho da imagem (coloque sua imagem .jpg ou .png na mesma pasta)
image_path = 'imagem.jpg'

# Verifica se o arquivo existe
if not os.path.exists(image_path):
    raise FileNotFoundError(f"Imagem não encontrada: {image_path}")

# ======== PRÉ-PROCESSAMENTO ===========
# Carrega a imagem
image = imread(image_path)

# Converte para escala de cinza
gray_image = rgb2gray(image)

# Redimensiona para 64x64 para simplificar o processamento
gray_image = resize(gray_image, (64, 64), anti_aliasing=True)

# Define uma janela de análise (32x32 no canto superior esquerdo)
window = gray_image[0:32, 0:32]

# ======== EXTRAÇÃO DE FEATURES HAAR ===========
# Tipos de features HAAR a serem utilizados
feature_types = ['type-2-x', 'type-2-y', 'type-3-x', 'type-3-y', 'type-4']

# Extrai os valores das features
features = haar_like_feature(window, 0, 0, window.shape[0], window.shape[1], feature_type=feature_types)

# Extrai as coordenadas e os tipos reais das features calculadas
feature_coords, feature_types_found = haar_like_feature_coord(
    width=window.shape[0],
    height=window.shape[1],
    feature_type=feature_types
)

# ======== VISUALIZAÇÃO DAS FEATURES ===========
# Número de features para exibir
N = 9
start_index = 100  # Começa a exibir a partir da feature 100 para mostrar padrões mais variados

# Gera a visualização
fig, axes = plt.subplots(3, 3, figsize=(10, 10))
axes = axes.ravel()

for i in range(N):
    ax = axes[i]
    idx = start_index + i  # Índice da feature
    feature_img = draw_haar_like_feature(window, 0, 0, window.shape[0], window.shape[1], [feature_coords[idx]])
    
    ax.imshow(feature_img, cmap='gray')
    ax.set_title(f"Feature {idx}\n{feature_types_found[idx]}")
    ax.axis('off')

plt.suptitle("Exemplos de Features HAAR extraídas de uma região da imagem", fontsize=14)
plt.tight_layout()
plt.show()

# ======== PRINTA VALORES NUMÉRICOS ===========
print("Valores das primeiras 10 features extraídas:")
print(np.round(features[:10], 4))
