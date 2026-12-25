import tensorflow as tf
import tensorflow_probability as tfp
import numpy as np

import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve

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

# Figer le mélange pour ordre de classification (.cache(): ordre)
test_set = raw_test_set.cache().prefetch(buffer_size=tf.data.AUTOTUNE) 
# Extraction des étiquettes réelles (exemple y: [1,0,0,0, ... 38 fois]) du testset
true_categories = tf.concat([y for x,y in test_set], axis=0) # Matrice empilée haut-bas (colonnes, vecteurs one-hot) (ex: [0,0,1,0], [1,0,0,0])
Y_true = tf.cast(tf.argmax(true_categories, axis=1), dtype=tf.int32) # Returns the index with the largest value across axes of a tensor (gauche-droite vecteurs) 1D - Data type needed: int32 / Ex: [2, 0, 3, 35] (position = index)

for name in MODELS:
    tf.keras.backend.clear_session()
    model = tf.keras.models.load_model(f"trained_model_{name}_finetuned.keras")

    # Need: get raw logits for the predictions
    probs = model.predict(test_set) #Probabilities for each image of test set (matrice)
    # (ex: 0.80% confident, 0.20% confident, 0.00% confident)
    logits = tf.math.log(tf.clip_by_value(probs, 1e-12, 1.0)) #No probability above 1 (max), minimum 0.000000000001: 
    # to avoid log(0) -infinity / Euler's number: e = 2.718 / Negative exponents (to get a decimal) / Ex: ln(0.80) = -0,223 --> logit brut, ln(0.20) = -1,609

    ece = tfp.stats.expected_calibration_error(
        num_bins = 10,
        logits = logits, # Applique softmax function (retransformer en 0.80: -0,223 --> 80% et -1,609 --> 20% --> confiances maximale)
        labels_true = Y_true, 
    )

    print(f"Exemple probs (image 0): {probs[0][:5]}") # Probabilités (%) des 5 premières classes (exemple)
    print(f"Exemple logits (image 0): {logits[0][:5].numpy()}") # Logits (bruts) des 5 premières classes

    print("--------------------------------------------\n")
    print(f"ECE: {ece.numpy()} - Confirmé modèle {name}")
    print("--------------------------------------------\n")
    print(f"Graphique de fiabilité du modèle {name}:\n")
    
    # Tendance (ligne avec points reliés) - Graphique de fiabilité (représentation de l'ECE initial)

    # 1. Extraire les classes prédites par le modèle (index de 0 à 37)
    predicted_categories = np.argmax(probs, axis=1)

    # 2. Créer le vecteur binaire de la bonne prédiction: 1 si bonne prédiction, 0 si erreur
    # Booliéens (vrai/faux utilisé) - .numpy() converti un tensor en un tableau
    y_correct = (predicted_categories == Y_true.numpy()).astype(int) #Transformer en vrai (1) ou faux (2): integer (liste de [0, 1, 0, 1])
   
    # 3. Extraire la confiance maximale des prédictions 
    y_conf = np.max(probs, axis=1)

    # 4. Calcul automatique des moyennes par bin (x = prob_pred (confiance), y = prob_true)
    prob_true, prob_pred = calibration_curve(y_correct, y_conf, n_bins=10, strategy="uniform")

    plt.figure(figsize=(6,6))
    plt.plot([0, 1], [0, 1], linestyle='--', color="gray", label="Calibration parfaite") #Taux de variation: a=1
    plt.plot(prob_pred, prob_true, marker="o", linestyle="-", linewidth=2, label = f"{name} (ECE = {ece.numpy():.4f})") # Marker: point

    plt.xlim([0,1]) # Limites axe des x
    plt.ylim([0,1]) # Limites axe des y
    plt.xlabel("Probabilité prédite moyenne (confiance)")
    plt.ylabel("Précision réelle (observée)")
    plt.title(f"Diagramme de fiabilité - {name}")
    plt.legend(loc="lower right") # Position de la légende
    plt.grid(True, alpha=0.3) #Niveau transparence grille (lignes)
    plt.savefig(f"diagramme_ECE_{name}.png", dpi=150, bbox_inches="tight")
    plt.close()

