import os
import pdb
import argparse
import numpy as np
import tensorflow as tf
from scipy.optimize import minimize
import tensorflow_probability as tfp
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

# 1. Getting validation probabilities & recovering logits (on validation set)
# - Ensemble test et validation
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

# - Fixer mélange (avec .cache())
test_set = raw_test_set.cache().prefetch(buffer_size=tf.data.AUTOTUNE) 
validation_set = validation_set.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
# Extraction des étiquettes réelles du test set et du val set
true_categories = np.concatenate([y.numpy() for x,y in test_set], axis=0) # Matrice empilée haut-bas (colonnes, vecteurs one-hot) (ex: [0,0,1,0], [1,0,0,0])
Y_test_true = np.argmax(true_categories, axis=1).astype(np.int32) # Returns the index with the largest value across axes of a tensor (gauche-droite vecteurs) 1D - Data type needed: int32 / Ex: [2, 0, 3, 35] (position = index)
Y_val_true = np.argmax(np.concatenate([y.numpy() for x, y in validation_set], axis=0), axis=1).astype(np.int32)

# A) OPTIMISER LA TEMPÉRATURE -----------------------------

def find_temperature(logits, Y_val_true, name):
    #Calculate the loss (original NLL and accuracy before scaling)
    def nll_loss(T):
        scaled_logits = logits / T[0]
        return tf.reduce_mean( # Scalar number: NLL correspond à la moyenne (somme des -log(p) divisée par nombre d'images) 
            tf.nn.sparse_softmax_cross_entropy_with_logits( 
                labels=Y_val_true, # Sert à prendre la probabilité de la vraie classe
                logits=scaled_logits
            ).numpy() # Loss evaluated for each image (between predictions and real categories)
        ) # Plus NLL est proche de 0, plus le modèle est précis et bien calibré

    orig_nll = nll_loss([1.0]) #NLL original (T = 1)
    val_acc = np.mean(np.argmax(logits, axis=1) == Y_val_true) * 100 # Mesure accuracy (False: 0 / True: 1)

    #Optimize T (T > 0 to prevent negative temperature) - Minimizing NLL function 
    res = minimize(
        nll_loss, x0=[1.5], bounds=[(0.05, 10.0)], method="L-BFGS-B" #x0 = T de départ testé par l'algorithme
    )

    optimal_T = res.x[0] # Ressortir le T (x index 0)
    calibrated_nll = res.fun #Ressortir la fonction 

    print(f"RESULTS (T) FOR {name} : ---------------------------------")
              
    print(f" Original NLL: {orig_nll:.3f}, validation accuracy: {val_acc:.3f}%")

    print(f"After temperature scaling, NLL: {calibrated_nll:.3f} | Temperature: {optimal_T:.3f}")

    return optimal_T

# B) Appliquer la température sur validation set -----------------------------

for name in MODELS:
    tf.keras.backend.clear_session()
    model = tf.keras.models.load_model(f"trained_model_{name}_finetuned.keras")

    # A) OPTIMISER LA TEMPÉRATURE SUR LA VALIDAITON

    val_probs = model.predict(validation_set, verbose=0)
    val_logits = np.log(np.clip(val_probs, 1e-12, 1.0)) #Logits bruts 

    optimal_T = find_temperature(val_logits, Y_val_true, name)

    #B) APPLIQUER optimal_T SUR LE TEST SET
    test_probs = model.predict(test_set, verbose = 0) #Probabilities for each image of test set (matrice)
    test_logits = tf.math.log(tf.clip_by_value(test_probs, 1e-12, 1.0)) 

    calibrated_test_logits = test_logits / optimal_T
    calibrated_test_probs = tf.nn.softmax(calibrated_test_logits).numpy() #Appliquer softmax sur nouveaux logits

    ece = tfp.stats.expected_calibration_error(
        num_bins = 10,
        logits = calibrated_test_logits, # Applique softmax function (retransformer en 0.80: -0,223 --> 80% et -1,609 --> 20% --> confiances maximale)
        labels_true = Y_test_true, 
    )

    print("--------------------------------------------\n")
    print(f"ECE: {ece.numpy()} - Confirmé modèle {name}")
    print("--------------------------------------------\n")
    print(f"Graphique de fiabilité du modèle calibré {name}:\n")
    
    predicted_categories = np.argmax(calibrated_test_probs, axis=1)
    y_correct = (predicted_categories == Y_test_true).astype(int) #Transformer en vrai (1) ou faux (2): integer (liste de [0, 1, 0, 1])
    y_conf = np.max(calibrated_test_probs, axis=1)

    # 4. Calcul automatique des moyennes par bin (x = prob_pred (confiance), y = prob_true)
    prob_true, prob_pred = calibration_curve(y_correct, y_conf, n_bins=10, strategy="uniform")

    plt.figure(figsize=(6,6))
    plt.plot([0, 1], [0, 1], linestyle='--', color="gray", label="Calibration parfaite") #Taux de variation: a=1
    plt.plot(prob_pred, prob_true, marker="o", linestyle="-", linewidth=2, label = f"{name} (ECE = {ece.numpy():.4f})") # Marker: point

    plt.xlim([0,1]) # Limites axe des x
    plt.ylim([0,1]) # Limites axe des y
    plt.xlabel("Probabilité prédite moyenne (confiance)")
    plt.ylabel("Précision réelle (observée)")
    plt.title(f"Diagramme de fiabilité - {name} calibré (T={optimal_T:.2f})")
    plt.legend(loc="lower right") # Position de la légende
    plt.grid(True, alpha=0.3) #Niveau transparence grille (lignes)
    plt.savefig(f"diagramme_ECE_calibréT_{name}.png", dpi=150, bbox_inches="tight")
    plt.close()
