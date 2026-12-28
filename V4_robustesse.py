import os
import pdb
import argparse
import numpy as np
np.float_ = np.float64
import tensorflow as tf
from scipy.optimize import minimize
import tensorflow_probability as tfp
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
import json
from imagecorruptions import corrupt, get_corruption_names
import imagecorruptions.corruptions as _ic_corr

_orig_gaussian = _ic_corr.gaussian
def _patched_gaussian(image, *args, **kwargs):
    if kwargs.pop("multichannel", False):
        kwargs.setdefault("channel_axis", -1)
    return _orig_gaussian(image, *args, **kwargs)
_ic_corr.gaussian = _patched_gaussian

from tensorflow.keras.applications import (
    EfficientNetB0,
    MobileNetV2,
    ResNet50V2,
    DenseNet121,
)

MODELS = {
    "efficientnetB0" : EfficientNetB0,
    "resnet50v2" : ResNet50V2,
}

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

# Extraction des images (uint8 demandées) et des vraies étiquettes
X_test = np.concatenate([x.numpy() for x,_ in test_set], axis=0).astype(np.uint8) # Ressortir l'image (x) de (img, labels): (x,y)
true_categories = tf.concat([y for x,y in test_set], axis=0) # Matrice empilée haut-bas (colonnes, vecteurs one-hot) (ex: [0,0,1,0], [1,0,0,0])
Y_true = tf.cast(tf.argmax(true_categories, axis=1), dtype=tf.int32).numpy() # Returns the index with the largest value across axes of a tensor (gauche-droite vecteurs) 1D - Data type needed: int32 / Ex: [2, 0, 3, 35] (position = index)

# Sous-échantillonage fixe (accélérer la procédure et passer à 1000 images environ)
np.random.seed(42) 
N_SAMPLES = 1200 #Images aléatoires à prendre (stratifié)
indices = np.random.choice(len(X_test), size=min(N_SAMPLES, len(X_test)), replace = False)

X_test = X_test[indices]
Y_true = Y_true[indices]
print(f"Sous-ensemble prêt: {len(X_test)} images")

# Température optimale par modèle
with open("trained_model_temperatureT.json", "r") as f:
    temperatures = json.load(f)

all_results = {} # Dictionnaire

# Application des corruptions par modèle

for name in MODELS:
    tf.keras.backend.clear_session() 
    model = tf.keras.models.load_model(f"trained_model_{name}_finetuned.keras") 

    details = []

    # 1. Prédictions sur l'ensemble d'images propres (normales)
    clean_logits = model.predict(X_test, verbose=0)
    clean_pred = np.argmax(clean_logits, axis=1) #Classes prédites (set propre)
    clean_acc = float(np.mean(clean_pred == Y_true)) #Accuracy (exactitude) de départ

    for corruption in get_corruption_names()[:15]:
        for severity in range(1,6):
            np.random.seed(42) # Reproductibilité assurée entre les 4 modèles (génération structurée des corruptions)
            # Conversion uint8 en fonction de fonction corrupt() définie dans code source (Github)
            x_corr = np.array([corrupt(img.astype(np.uint8), corruption_name=corruption, severity=severity) for img in X_test])

            # Prédiction directe sur les images corrompues
            corr_logits = model.predict(x_corr, batch_size = 64, verbose = 0)
            corr_pred = np.argmax(corr_logits, axis=1) #Classes prédites (set corrompu)

            # Métriques de base (acc) et ECE avant/après ajustement T
            acc = np.mean(corr_pred == Y_true) # Exactitude mesurée (moyenne): retourne un vrai/faux --> 1 / 0 (bonnes prédictions/nombre d'images)
            flip_rate = np.mean(corr_pred != clean_pred) # Fonction indicatrice des prédictions de classe: 1 si inégale (!=) et moyenne sur le nombre d'échantillons (de prédictions effectuées) 

            T_opt = temperatures[name]
            ece_avant = tfp.stats.expected_calibration_error(num_bins = 10, logits = tf.math.log(tf.clip_by_value(corr_logits, 1e-12, 1.0)), labels_true = Y_true)
            ece_après = tfp.stats.expected_calibration_error(num_bins = 10, logits = (tf.math.log(tf.clip_by_value(corr_logits, 1e-12, 1.0))) / T_opt, labels_true = Y_true)

            print(f"RÉSULTATS {name} -  CORRUPTION: #{corruption} / SÉVÉRITÉ: #{severity}--------------------------------------------\n")
            print(f"ECE avant T: {ece_avant.numpy()}")
            print(f"ECE après T: {ece_après.numpy()}")
            print(f"Accuracy (exactitude): {acc*100:.2f}%")
            print(f"Flip rate: {flip_rate*100:.2f}%") # Faible flip rate recherché 
            print(f"-------------------------------------------------------------\n")
            
            # 75 détails (corruptions sous différentes sévérités)
            details.append({
                "Corruption": corruption,
                "Severity": severity, 
                "Accuracy": round(float(acc),4),
                "Flip rate": round(float(flip_rate),4),
                "ECE avant T": round(float(ece_avant.numpy()),4),
                "ECE après T": round(float(ece_après.numpy()),4),
            })

    # -- CALCUL DES MOYENNES GLOBALES (75 scénarios, corruptions) -- Prendre résultat par détail
    mean_acc = float(np.mean([d["Accuracy"] for d in details]))
    mean_flip = float(np.mean([d["Flip rate"] for d in details])) 
    mean_ece_avant = float(np.mean([d["ECE avant T"] for d in details])) 
    mean_ece_après = float(np.mean([d["ECE après T"] for d in details])) 
    
    # -- CALCUL DES MOYENNES PAR NIVEAU DE SÉVÉRITÉ
    par_sev = {}

    for s in range(1,6):
        par_sev[f"sévérité {s}"] = {
            "mean_acc_sev": round(float(np.mean([d["Accuracy"] for d in details if d["Severity"] == s])),4),
            "mean_flip_sev": round(float(np.mean([d["Flip rate"] for d in details if d["Severity"] == s])),4),
            "mean_ece_avant_sev": round(float(np.mean([d["ECE avant T"] for d in details if d["Severity"] == s])),4),
            "mean_ece_après_sev": round(float(np.mean([d["ECE après T"] for d in details if d["Severity"] == s])),4),
        }
        
    # -- RÉSULTATS TOTAUX (FINAUX) --

    all_results[name] = {  #Dictionnaire à l'intérieur par modèle
        "Temperature": round(T_opt,4),
        "Clean accuracy (exa.)": round(clean_acc,4),
        "resume_global_75": {
            "mean_accuracy": round(mean_acc,4), 
            "chute_accuracy": round(clean_acc - mean_acc, 4),
            "mean_flip_rate": round(mean_flip,4), 
            "mean_ece_av": round(mean_ece_avant,4), 
            "mean_ece_ap": round(mean_ece_après,4), 
        },
        "par_severité": par_sev,
        "details_75": details
    }

    with open("resultats_robustesse.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=4)
    print(f"Résumé {name} --> ")
    print(f"FINI: Résultats du modèle {name} sauvegardés dans resultats_robustesse.json!")
