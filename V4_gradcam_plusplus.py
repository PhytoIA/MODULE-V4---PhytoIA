# Copyright 2020 Samson Woof
# Modifications copyright 2026 Yanis Ait-Ali
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Notice: Modified from the original Grad-CAM++ implementation by Samson Woof
# to adapt it for plant disease classification (classification de maladies végétales).
# ==============================================================================
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras import layers
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications import (
    ResNet50V2,
)

raw_test_set = tf.keras.utils.image_dataset_from_directory(
   'valid',
   labels="inferred",
   label_mode="categorical",
   class_names=None,
   color_mode="rgb",
   batch_size=32, #Taille des batchs (number of samples - rows of data)
   image_size=(224, 224),
   shuffle=True, 
   seed=42, # Séparation étanche (de même ordre) validation-test subsets(take/skip) - Même mélange identique
   validation_split = 0.5,
   subset = "validation", 
   interpolation="bilinear",
   follow_links=False,
   crop_to_aspect_ratio=False,
)

test_set = raw_test_set.cache().prefetch(buffer_size=tf.data.AUTOTUNE) # Figer le mélange pour ordre de classification report: mémore RAM données
class_name = raw_test_set.class_names
# Extraction des images (uint8 demandées) 
X_test = np.concatenate([x.numpy() for x,_ in test_set], axis=0).astype(np.uint8) # Ressortir l'image (x) de (img, labels): (x,y)
np.random.seed(42) 
N_SAMPLES = 6
indices = np.random.choice(len(X_test), size=min(N_SAMPLES, len(X_test)), replace = False)
X_test = X_test[indices]

MODELS = {
    "resnet50v2" : ResNet50V2,
}

def grad_cam_plus(model, img,
                  layer_name="post_relu", label_name=None,
                  category_id=None):
    """
    Args:
        model: A model object, build from tf.keras 2.X.
        img: An image ndarray.
        layer_name: A string, layer name in model.
        label_name: A list or None,
            show the label name by assign this argument,
            it should be a list of all label names.
        category_id: An integer, index of the class.
            Default is the category with the highest score in the prediction.
    Return:
        A heatmap ndarray(without color).
    """
    img_tensor = np.expand_dims(img.astype(np.float32), axis=0) #Inserts a new axis (0): batch of image (1)

    try: 
        conv_layer = model.get_layer(layer_name) #Penultimate convolution layer 
        # Création d'un mini-modèle: cube de grilles (1,7,7,1280) et prédictions (scores sorties) pour une entrée (img_tensor)
        heatmap_model = tf.keras.Model([model.inputs], [conv_layer.output, model.output])

    except ValueError: #Si ResNet50V2 est imbriqué (sous-couche du modèle) et ne peut ressortir l'avant dernière couche de convolution
        #Trouver l'index de resnet50v2 (sous-couche)
        backbone_idx = next(i for i,l in enumerate(model.layers) if l.name == "resnet50v2") #Index i (position) and layer l
        base_model = model.layers[backbone_idx]
        conv_layer = base_model.get_layer(layer_name)

        # Appliquer rescaling sur l'image tensor
        rescaling = layers.Rescaling(scale=1./127.5, offset=-1.0)
        img_tensor = rescaling(img_tensor)

        # Reconstruire la suite du réseau sequential après resnet50v2
        x = base_model.output
        for layer in model.layers[backbone_idx + 1:]: #For layers after the backbone layer
                x = layer(x) # Reprise de x (forme) jusqu'à la forme finale (1, 38) --> prédictions (output)
        heatmap_model = tf.keras.Model([base_model.inputs], [conv_layer.output, x])

    with tf.GradientTape() as gtape1:
        with tf.GradientTape() as gtape2:
            with tf.GradientTape() as gtape3:
                conv_output, predictions = heatmap_model(img_tensor) #Ressortir outputs of conv. layer (A: l'ensemble des activation, soit 1280 mini-grilles de 7x7) and predictions
                if category_id is None:
                    category_id = np.argmax(predictions[0]) # Classe cible c (catégorie) du score maximum (index) --> [0] opens photo (predictions list)
                if label_name is not None:
                    print(label_name[category_id])
                output = tf.math.log(tf.clip_by_value(predictions[:, category_id], 1e-12, 1.0)) #Score de la classe cible (category_id): Y for c (score brut, logit) --> (: line (1 img), select index with max score)
                conv_first_grad = gtape3.gradient(output, conv_output) #Dérivée première calculée par la bande la plus intérieur (gtape3)
            conv_second_grad = gtape2.gradient(conv_first_grad, conv_output) #Dérivée secondaire calculée par (gtape2)
        conv_third_grad = gtape1.gradient(conv_second_grad, conv_output) #Dérivée troisième calculée par (gtape1)

    global_sum = np.sum(conv_output, axis=(0, 1, 2)) #Somme de toutes les cases (49) à l'intérieur d'un seul filtre, pour chaque filtre (liste de 1280 nombres totaux d'activation)

    #Calcul d'alpha (première formule)
    alpha_num = conv_second_grad[0] #Numérateur (dérivée secondaire) --> Ouvrir la boîte (index 0) --> Première dimension disparaît
    alpha_denom = conv_second_grad[0]*2.0 + conv_third_grad[0]*global_sum # Dénominateur (multiplier le dernier axe et chaque filtre par son total)
    alpha_denom = np.where(alpha_denom != 0.0, alpha_denom, 1e-10) # Condition (if True: alpha_denom / if False: 1e-10 to avoid error)

    alphas = alpha_num/alpha_denom #Tableau è 3 dimensions (7,7,1280) Obtenir alphas (multiplicateurs, coefficients d'importance) par position (i,j)
    alpha_normalization_constant = np.sum(alphas, axis=(0,1)) #Transformation en poiurcentages (normalization) par somme des 49 cases
    alpha_normalization_constant = np.where(alpha_normalization_constant != 0, alpha_normalization_constant, 1e-10)
    alphas /= alpha_normalization_constant #Division des alphas par le nombre total brut du filtre (0-1)
    

    #Calcul poids global de chaque filtre (deuxième formule)
    positive_gradients = np.maximum(conv_first_grad[0], 0.0) #ReLU function (0 for negative gradients)
    deep_linearization_weights = np.sum(positive_gradients*alphas, axis=(0,1)) # Multiplication des alphas par les gradients positifs, et somme de toutes les cases de chaque filtres (1 poids global par filtre)
    
    #Carte thermique finale produite (L)
    grad_cam_map = np.sum(deep_linearization_weights*conv_output[0], axis=2) # Multiplier chaque grille A (conv_output) par son poids global, appliquer la somme (emipler) des 1280 grilles (former une seule grille 7x7)

    heatmap = np.maximum(grad_cam_map, 0) #ReLU function (0 aux valeurs négatives)
    max_heat = np.max(heatmap) #Normalisation (mise à l'échelle visuelle): diviser la grille par sa valeur maximale (pixels de 0 à 1)
    if max_heat == 0:
        max_heat = 1e-10 # Avoid error with 0
    heatmap /= max_heat #Entre 1 et 0

    return heatmap

model = tf.keras.models.load_model(f"trained_model_resnet50v2_finetuned.keras") 

for i in range(len(X_test)):
    heatmap = grad_cam_plus(model, X_test[i], layer_name="post_relu", label_name=class_name)
    print(f"Heatmap générée pour resnet50v2 - forme : {heatmap.shape}, max: {heatmap.max()}")

    #1. Représentation plot (plt) - Agrandir d'abord la grille 7x7 à 224x224
    heatmap_resized = tf.image.resize(
        heatmap[..., np.newaxis], #Nouvel axe requis pour resize
        (224,224)
    ).numpy().squeeze() #Retirer l'axe du canal créé : (224,224)

    # 2. Afficher côte à côte l'image originale et la superposition Grad-CAM++
    fig, axes = plt.subplots(1,2, figsize=(10,5)) # 1 rangée (ligne) de deux colonnes (cadres)

    # Image originale
    axes[0].imshow(X_test[i])
    axes[0].set_title(f"Image #{i} originale")
    axes[0].axis("off") # Aucune graduation

    # Image originale + heatmap coloréée au-dessus
    axes[1].imshow(X_test[i])
    im = axes[1].imshow(heatmap_resized, cmap="jet", alpha=0.45) #Alpha: transparence du heatmap / cmap: "jet" (bleu à rouge) / poser la carte thermique
    axes[1].set_title(f"Grad-CAM++ (ResNet50V2) #{i}")
    axes[1].axis("off") 

    #Barre d'échelle (couleur) - (0: froide (aucun intérêt) 1: chaude (décisif))
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(f"GradCam_plus_resnet50v2_{i}.png", dpi= 200, bbox_inches = "tight")
    plt.show()
    plt.close()