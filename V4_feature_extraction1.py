#Importations (libraries)
import tensorflow as tf
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import json
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix 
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
#-----------------------------------------

# Augmentation des données (8 transformations) - Impliqué dans framework d'entraînement - Éviter altérations sévères (HUE)

data_augmentation = tf.keras.Sequential([
    # 1. Géométrie de la prise de vue sur le terrain
    layers.RandomFlip("horizontal_and_vertical"), # Les feuilles peuvent être prises dans tous les sens
    layers.RandomRotation(0.2),                   # Rotation légèrement accentuée
    layers.RandomZoom(0.2),                       # Simule la distance variable de l'opérateur (Zoom)
    layers.RandomTranslation(0.1, 0.1),           # Translations aléatoires durant l'entraînement (height et width)

    # 2. Conditions lumineuses changeantes (Nuages, ensoleillement, ombres)
    layers.RandomBrightness(factor=0.2),          # Variation de luminosité sur terrain (sur/sous-expositions)      
    layers.RandomContrast(factor=0.2),            # Ajustement aléatoire du contraste 

    # 3. Recadrage (rognage + décentrage) aléatoire des images pendant l'entraînement (extraction sous-région aléatoire)
    layers.RandomCrop(height=224, width=224),     # Habituer le modèle aux photos mal cadrées 
])

true_categories = tf.concat([y for x,y in test_set], axis=0) # Matrice empilée haut-bas (colonnes) - Tableau (32,38 catégories)
Y_true = tf.argmax(true_categories, axis=1) # Returns the index with the largest value across axes of a tensor (gauche-droite vecteurs) - Index maladie par image
class_name = raw_test_set.class_names

# Fonction de preprocessing (normalization of the pixel inputs)
def get_preprocess_layers(name): #Passed in sequential
    if name == "efficientnetB0":
        return []  # Already built into EfficientNetB0
    if name in ("mobilenetv2", "resnet50v2"):
        return [layers.Rescaling(scale=1./127.5, offset=-1.0)] # Found on keras [-1, 1]
    if name == "densenet121":
        return [
            layers.Rescaling(1./255), # [0 , 1]
            layers.Normalization(
                mean=[0.485, 0.456, 0.406], # Average pixel brightness
                variance=[0.229**2, 0.224**2, 0.225**2], # Standard deviation squared
            ) # Each channel normalized with respect
        ]
    
# Fonction d'entraînement (construction) de la tête de classification 
    
def build_model(name):
    backbone_fn = MODELS[name]

    base_model = backbone_fn(
        include_top=False, # Enlever classificateur final
        weights="imagenet", # Pre-training on ImageNet
        input_shape=(224,224,3) # Image layout and color (RGB)
    )

    base_model.trainable = False

    model = tf.keras.Sequential([
        tf.keras.Input(shape=(224, 224, 3)),

        data_augmentation,

        *get_preprocess_layers(name), #Replaces Lambda

        base_model, # Couches de convolution et de pooling

        #Flatten spatial dimensions - Average pooling - Vecteur de (ex.) 1280 valeurs (grille de détections) - Flatten
        layers.GlobalAveragePooling2D(),

        layers.Dense(256, activation="relu"), # Neurones présents dans une couche (combinaisons de caractéristiques complexes) - f(x) = max(0, x) ignoring irrelevant features (0)

        #To avoid overfitting (reduce)
        layers.Dropout(0.4),
        
        #Dense with number of classes 
        layers.Dense(38, activation="softmax") # Probabilités (plus grande - exponentielle)
    ], name=name)

    model.compile(optimizer=tf.keras.optimizers.Adam(
    learning_rate=0.0001),loss='categorical_crossentropy',metrics=['accuracy'])

    return model

def train_and_evaluate(name):
    print(f"\n{'=' * 60}\n {name.upper()}\n{'=' * 60}")
    tf.keras.backend.clear_session() # Libérer mémoire entre deux modèles

    model = build_model(name)
    model.summary()

    # Model Training - Nouvelles couches
    training_history = model.fit(x=training_set,validation_data=validation_set,epochs=10)

    # Model Evaluation on Training set
    train_loss, train_acc = model.evaluate(training_set)

    # Model Evaluation on Validation set
    val_loss, val_acc = model.evaluate(validation_set)

    print(f"[{name}] train_loss: {train_loss}, acc: {train_acc} | "
          f"[{name}] val_loss: {val_loss}, acc: {val_acc}")

    model.save(f'trained_model_{name}.keras')
    with open(f"training_hist_{name}.json", "w") as f:
        json.dump(training_history.history, f)

    y_pred = model.predict(test_set)
    y_pred,y_pred.shape
    predicted_categories = tf.argmax(y_pred,axis=1)

    print(f"\n=== CLASSIFICATION REPORT : {name} (SUR LE TEST SET - 10%) ===")
    print(classification_report(Y_true, predicted_categories, target_names=class_name)) # Metrics

    cm = confusion_matrix(Y_true, predicted_categories) # Matrice de confusion
    cm.shape

    # Confusion Matrix Visualization
    plt.figure(figsize=(40,40))
    sns.heatmap(cm, annot=True, annot_kws={'size': 10})
    plt.xlabel("Predicted Class", fontsize=20)
    plt.ylabel("Actual Class", fontsize=20)
    plt.title(f"Plant Disease Prediction Confusion Matrix - {name}", fontsize=25)
    plt.savefig(f"confusion_matrix{name}.png", dpi=100, bbox_inches="tight")
    plt.close()

    return training_history.history, y_pred

#Résultats et graphiques des 4 modèles
results = {}
for name in MODELS:
    results[name] = train_and_evaluate(name) #Entraînement des 4 modèles

print(results)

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
    ax.set_title(title)
    ax.set_xlabel("No. of Epochs")
    ax.set_ylabel(title)
    ax.legend()
plt.tight_layout()
plt.savefig("comparaison_curves.png", dpi=120) # 120 dots per inch: PNG image
plt.show()
