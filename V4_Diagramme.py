#Importations (libraries)
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import json
import gc
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense,Conv2D,MaxPool2D,Flatten,Dropout
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
print(tf.config.list_physical_devices())

from tensorflow.keras.applications import (
    EfficientNetB0,
    MobileNetV2,
    ResNet50V2,
    DenseNet121,
)

MODELS = {
    "efficientnetB0" : EfficientNetB0,
    "mobilenetv2" : MobileNetV2,
    "resnet50v2" : ResNet50V2,
    "densenet121" : DenseNet121,
}

#1. Chargement et répartition des datasets ----------------------------------

#Chargement du bloc complet de test (10% du total global) 
#- Ensemble test pour l'ECE et l'évaluation de la robustesse (selon le protocole benchmark ImageNet-C appliqué au plantvillage dataset)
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

AUTOTUNE = tf.data.AUTOTUNE
test_set = raw_test_set.cache().prefetch(buffer_size=AUTOTUNE) # Figer le mélange pour ordre de classification report: mémore RAM données

#Récupération des noms des classes 
class_name = raw_test_set.class_names
# Extraction des étiquettes réelles (exemple y: [1,0,0,0, ... 38 fois]) du testset
true_categories = tf.concat([y for x,y in test_set], axis=0) # Matrice empilée haut-bas (colonnes)
Y_true = tf.argmax(true_categories, axis=1) # Returns the index with the largest value across axes of a tensor (gauche-droite vecteurs)

# --------------------------------------------------------------

# # Prédictions sur le testset 
# y_pred = model.predict(test_set)
# y_pred,y_pred.shape
# predicted_categories = tf.argmax(y_pred,axis=1)

# from sklearn.metrics import classification_report, confusion_matrix
# print("\n=== CLASSIFICATION REPORT FINE-TUNED (SUR LE TEST SET - 10%) ===")
# print(classification_report(Y_true, predicted_categories, target_names=class_name)) # Catégories et métriques


#DIAGRAMME À BANDES (PERFORMANCES RAPPEL, F1-SCORE, EXACTITUDE, PRÉCISION)

metrics_data = {
    "Exactitude (Accuracy)": [],
    "Précision (Macro)":[],
    "Rappel (Macro)": [],
    "F1-Score (Macro)": [],
}

for name in MODELS:
    print(f"- Évaluation de {name} -")
    tf.keras.backend.clear_session()
    model = tf.keras.models.load_model(f"trained_model_{name}_finetuned.keras")
    
    y_pred = model.predict(test_set)
    y_pred_classes = tf.argmax(y_pred, axis=1)

    from sklearn.metrics import classification_report, confusion_matrix
    print("\n=== CLASSIFICATION REPORT FINE-TUNED (SUR LE TEST SET - 10%) ===")
    print(classification_report(Y_true, y_pred_classes, target_names=class_name)) # Catégories et métriques

    metrics_data["Exactitude (Accuracy)"].append(accuracy_score(Y_true, y_pred_classes) * 100)
    metrics_data["Précision (Macro)"].append(precision_score(Y_true, y_pred_classes, average='macro', zero_division=0) * 100)
    metrics_data["Rappel (Macro)"].append(recall_score(Y_true, y_pred_classes, average='macro', zero_division=0) * 100)
    metrics_data["F1-Score (Macro)"].append(f1_score(Y_true, y_pred_classes, average='macro', zero_division=0) * 100)

#Création de la grille de diagrammes à bande (performances)
colors = ["#2b5c8f", "#e07a3f", "#3a8f5c", "#c94040"]
model_names = list(MODELS.keys())

#Position des 4 bars (bandes)
barWidth = 0.18 #Largeur de chaque barre de performance
br1 = np.arange(len(model_names)) # [0, 1, 2, 3]
br2 = [x + barWidth for x in br1] # Coordonnées des barres de performances (ajout d'un espace) - [0.18,1.18,2.18,3.18]
br3 = [x + barWidth for x in br2] # [0.18,1.18,2.18,3.18]
br4 = [x + barWidth for x in br3]

fig, ax = plt.subplots(figsize=(10,6))

ax.bar(br1, metrics_data["Exactitude (Accuracy)"], color=colors[0], width=barWidth, label="Exactitude", zorder=3)
ax.bar(br2, metrics_data["Précision (Macro)"], color=colors[1], width=barWidth, label="Précision", zorder=3)
ax.bar(br3, metrics_data["Rappel (Macro)"], color=colors[2], width=barWidth, label="Rappel", zorder=3)
ax.bar(br4, metrics_data["F1-Score (Macro)"], color=colors[3], width=barWidth, label="F1-Score", zorder=3)

ax.set_xticks([r + 1.5 * barWidth for r in range(len(model_names))]) # Centrer le repère au milieu de l'axe X (groupe 4 barres)
ax.set_xticklabels(model_names, fontsize=11) #Noms des modèles

ax.set_xlabel("Classificateurs (modèles CNN)", fontsize=12, fontstyle="italic",labelpad=12) #Titres des axes horizontale et verticale
ax.set_ylabel("Niveaux d'évaluation métriques (%)", fontsize = 12, fontstyle="italic", labelpad=10)
ax.set_ylim(90, 100.5) #Fixer hauteur minimale et maximale de l'axe verticale
ax.set_yticks(range(90,101,2)) #Graduation avec pas de 2 (points)
ax.set_yticklabels(["0 // 90", "92", "94", "96", "98", "100"]) #Pas de graduation (axe y)

for container in ax.containers:
    ax.bar_label(container, fmt="%.1f", padding=3, fontsize=8.5, fontweight = "bold") #Arrondissement à 1 décimale (haut de la barre représentant % et ajout du nombre)

ax.grid(axis="y", color="#dcdcdc", linestyle="-", linewidth=1, zorder=0) # Grille (lignes horizontales grises)
ax.spines["top"].set_visible(False) # Supprimer les bordures du cadre
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0) #Cacher les tirets sur l'axe verticale (apparence)

ax.legend(
        loc="upper center", #Localisation
        bbox_to_anchor = (0.5, 1.10), #Localisation
        ncol = 4, #4 colonnes horizontales
        frameon = False, #Aucun cadre (frame off)
        fontsize = 11,
)

plt.tight_layout()
plt.savefig("comparaison_barres_metriques_finetuned.png", dpi=150, bbox_inches="tight")
plt.show()

# 3. CRÉATION D'UN TROISIÈME FICHIER (EXPORTER, robustesse + ECE + T scaling)
