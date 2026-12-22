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

#Chargement du bloc complet de training (80% du total global) 
training_set = tf.keras.utils.image_dataset_from_directory(
   'train',
   labels="inferred",
   label_mode="categorical", #Classes (38)
   class_names=None,
   color_mode="rgb",
   batch_size=32,
   image_size=(224, 224),
   shuffle=True,
   seed=None,
   validation_split=None,
   subset=None,
   interpolation="bilinear",
   follow_links=False,
   crop_to_aspect_ratio=False,
)

#Chargement du bloc complet de validation (10% du total global) 
#- Ensemble validation pendant model.fit et optimisation du temperature scaling (T)
validation_set = tf.keras.utils.image_dataset_from_directory(
   'valid',
   labels="inferred",
   label_mode="categorical",
   class_names=None,
   color_mode="rgb",
   batch_size=32, #Taille des batchs (number of samples - rows of data)
   image_size=(224, 224),
   shuffle=True, # Mélanger les 38 classes dans une séquence
   seed=42, # Séparation étanche (de même ordre) validation-test subsets
   validation_split = 0.5,
   subset = "training", 
   interpolation="bilinear",
   follow_links=False,
   crop_to_aspect_ratio=False,
)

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

# Random erasing sur CPU (GPU en parallèle) - Obstructions (Effet des feuilles cachées) - 5% de l'image est masquée (Force le modèle)
random_erasing = layers.RandomErasing(factor=1.0, scale=(0.01, 0.05))

def apply_random_erasing(images, labels):
    return random_erasing(images, training=True), labels

AUTOTUNE = tf.data.AUTOTUNE
training_set = (
    training_set
    .map(apply_random_erasing, num_parallel_calls=AUTOTUNE) # Checkpoint for batches (préparer pendant travail GPU)
    .prefetch(buffer_size=AUTOTUNE)
)
validation_set = validation_set.prefetch(buffer_size=AUTOTUNE)
test_set = raw_test_set.cache().prefetch(buffer_size=AUTOTUNE) # Figer le mélange pour ordre de classification report: mémore RAM données

#Récupération des noms des classes 
class_name = raw_test_set.class_names
# Extraction des étiquettes réelles (exemple y: [1,0,0,0, ... 38 fois]) du testset
true_categories = tf.concat([y for x,y in test_set], axis=0) # Matrice empilée haut-bas (colonnes)
Y_true = tf.argmax(true_categories, axis=1) # Returns the index with the largest value across axes of a tensor (gauche-droite vecteurs)

# --------------------------------------------------------------

def load_unfreeze_model(name):
    #Apprentissage par transfert (Transfer learning)
    model = tf.keras.models.load_model(f"trained_model_{name}.keras") #Changer nom si rerun
    base_model = [l for l in model.layers if isinstance(l, tf.keras.Model)][-1]#Base model layer - Index structure sequential

    model.summary()

    # 2 FINE-TUNING: technique d'apprentissage par transfert consistant à prendre un modèle pré-entraîné sur un jeu de données géant (base_model), 
    # puis à réentraîner une partie de ses couches sur un nouveau jeu de données plus spécifique.

    base_model.trainable = True

    # Geler toutes les couches
    for layer in base_model.layers:
        layer.trainable = False

    # Dégeler les 20 dernières couches (sortie)
    for layer in base_model.layers[-20:]:
        if not isinstance(layer, tf.keras.layers.BatchNormalization): # Si il ne s'agit pas d'une couche de BatchNormalization,
            layer.trainable = True # Entraîner (dégeler) la couche.
        else:
            layer.trainable = False # Aussi non, aucun entraînement des couches en question (pour éviter la baisse d'accuracy).
        print(layer.name, layer.trainable)

    print(f"Total des couches entraînables {name}:", sum([layer.trainable for layer in base_model.layers]))

    # Re-compilation avec un Learning Rate très faible pour le fine-tuning (micro-ajustements modèle)
    model.compile(optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00001),loss='categorical_crossentropy',metrics=['accuracy'])
    
    return model


def train_and_evaluate(name):
    print(f"\n{'=' * 60}\n {name.upper()}\n{'=' * 60}")
    tf.keras.backend.clear_session() # Libérer mémoire entre deux modèles
    gc.collect()

    model = load_unfreeze_model(name)

    # Model Training - Adaptation 
    training_history = model.fit(x=training_set,validation_data=validation_set,epochs=5)

    # Model Evaluation on Training set
    train_loss, train_acc = model.evaluate(training_set)

    print(train_loss, train_acc)

    #Model on Validation set
    val_loss, val_acc = model.evaluate(validation_set)

    print(val_loss, val_acc)

    #Saving model
    model.save(f"trained_model_{name}_finetuned.keras") # Change name if retraining
    training_history.history

    #Recording History in json
    import json
    with open(f"trained_model_{name}_finetuned.json", "w") as f:
        json.dump(training_history.history, f)

    training_history.history['val_accuracy']

    # 3. Evaluation of final metrics for model evaluation (Test set virtuel 10%) 

    # Prédictions sur le testset 
    y_pred = model.predict(test_set)
    y_pred,y_pred.shape
    predicted_categories = tf.argmax(y_pred,axis=1)

    from sklearn.metrics import classification_report, confusion_matrix

    print("\n=== CLASSIFICATION REPORT FINE-TUNED (SUR LE TEST SET - 10%) ===")
    print(classification_report(Y_true, predicted_categories, target_names=class_name)) # Catégories et métriques

    cm = confusion_matrix(Y_true, predicted_categories) # Confusion matrix
    cm.shape

    # Confusion Matrix Visualization
    plt.figure(figsize=(40,40))
    sns.heatmap(cm, annot=True, annot_kws={'size': 10})
    plt.xlabel("Predicted Class", fontsize=20)
    plt.ylabel("Actual Class", fontsize=20)
    plt.title(f"Plant Disease Prediction Confusion Matrix Fine-Tuned (Final) - {name}", fontsize=25)
    plt.savefig(f"confusion_matrix_finetuned_{name}.png", dpi=100, bbox_inches="tight")
    plt.close()

    return training_history.history, y_pred

results = {}
for name in MODELS:
    results[name] = train_and_evaluate(name) #Entraînement des 4 modèles

print(results)

#GRAPHIQUE DE PERFORMANCES (COURBES DE TENDANCES)

curves = [
    ("accuracy", "Training Accuracy"),
    ("val_accuracy", "Validation Accuracy"),
    ("loss", "Training Loss"),
    ("val_loss", "Validation Loss")
]

fig, axes = plt.subplots(2,2,figsize=(14,10)) # Blank canvas 14x10 inches (2x2 grid)
for ax, (key, title) in zip(axes.flat, curves): # 4 chart boxes (top-left, etc.) for each metric of curves list (key, title)
    for name, (hist, _) in results.items():
        ax.plot(range(1, len(hist[key]) + 1), hist[key], label=name) # Key: list
    ax.set_title(f'{title} - Fine-tuned')
    ax.set_xlabel("No. of Epochs")
    ax.set_ylabel(title)
    ax.legend()
plt.tight_layout()
plt.savefig("comparaison_finedtuned_curves.png", dpi=120) # 120 dots per inch: PNG image
plt.show()

#DIAGRAMME À BANDES (PERFORMANCES RAPPEL, F1-SCORE, EXACTITUDE, PRÉCISION)

metrics_data = {
    "Exactitude (Accuracy)": [],
    "Précision (Macro)":[],
    "Rappel (Macro)": [],
    "F1-Score (Macro)": [],
}

for name in MODELS:
    _, y_pred = results[name]
    y_pred_classes = tf.argmax(y_pred, axis=1)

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

ax.set_xlabel("Classifiers", fontsize=12, fontstyle="italic",labelpad=12) #Titres des axes horizontale et verticale
ax.set_ylabel("Evaluation metrics levels (%)", fontsize = 12, fontstyle="italic", labelpad=10)
ax.set_ylim(0, 105) #Fixer hauteur minimale et maximale de l'axe verticale
ax.set_yticks(range(0,101,20)) #Gradation avec pas de 20 (points)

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