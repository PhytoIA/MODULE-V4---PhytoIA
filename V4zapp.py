import json
import tensorflow as tf
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image
from numpy.random import default_rng as rng
from tensorflow.keras import layers
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image


from tensorflow.keras.applications import (
    ResNet50V2,
)

MODEL = {
    "resnet50v2" : ResNet50V2,
}

@st.cache_resource
def load_cnn_model():
  return tf.keras.models.load_model("trained_model_resnet50v2_finetuned.keras")

#1. Page configuration & sidebar
potato_late_confirmed = False

img = Image.open("logo-icon.png")
st.set_page_config(page_title="PhyoIA Système", layout="wide", page_icon=img)

st.sidebar.title("Système multimodal 👨‍🌾​")
app_mode = st.sidebar.selectbox("Navigation", ["Gestion - Reconnaissance Maladies"])
st.logo("logo-nav.png", size='large')
st.sidebar.link_button(url = "https://phytoia.github.io/PhytoIA---Systeme-multimodal-agricole-environnemental-/", label="🏠 Retourner à l'accueil", width="stretch")
# - Define Class and model
class_name = ['Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy', 'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy', 'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy', 'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 'Tomato___healthy']
model = load_cnn_model() 

#2. Tensorflow Model Prediction
def model_prediction(test_image):
    test_image.seek(0)
    img = Image.open(test_image).convert("RGB").resize((224, 224))
    input_arr = np.array(img, dtype=np.float32)
    input_arr = np.expand_dims(input_arr, axis=0)
    prediction = model.predict(input_arr, verbose=0)
    top3 = np.argsort(prediction[0])[-3:][::-1]
    result_index = np.argmax(prediction)
    return result_index, top3, prediction


#3. Calibration des scores - RAMENER TEMPÉRATURE AVANT PRÉDICTIONS
with open("trained_model_temperatureT.json", "r") as f:
    temperatures = json.load(f)
T = temperatures["resnet50v2"]


#4. Carte thermique (représentation de l'analyse visuelle Grad-CAM++)
def grad_cam_plus(model, img, layer_name="post_relu", label_name=None,category_id=None):
 
    #Si img est ni un tableau NumPy/tenseur TF: ouverture de l'image
    if not isinstance(img, (np.ndarray, tf.Tensor)):
        img = Image.open(img).convert("RGB").resize((224,224))
    
    img_array = np.array(img, dtype=np.float32)
    img_tensor = np.reshape(img_array, (1,224,224,3))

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

#4. STREAMLIT
if(app_mode=="Gestion - Reconnaissance Maladies"):
    st.header("Reconnaissance Maladies 🔍")
    test_image = st.file_uploader("Choisissez une image (**claire** et **cadrée**):")

    #Affichage button
    if(st.button("Afficher image  ​📷​", width="stretch")):
        col1_1, col2_1, col3_1 = st.columns(3)
        with col2_1:
            st.image(test_image, width=1000)

    #Filtre
    potato_confirmed= False
    tomato_confirmed= False
    filtreculture_mode = st.selectbox("Spécifier culture en cas d'ambiguïté (symptômes d'une maladie semblable touchant plusieurs cultures):", ["Aucune", "Pomme de terre", "Tomate"], width="stretch")
    if (filtreculture_mode=="Pomme de terre"):             
        potato_confirmed = True

    if (filtreculture_mode=="Tomate"):             
        tomato_confirmed = True

    #Predict button
    if(st.button("Analyse (Prédire)  🌱", width="stretch")):
        with st.spinner("Génération de la prédiction en cours..."):
            if test_image is not None: 
                test_image.seek(0)
                st.write("Résultats interprétés:")
                result_index, top3, prediction = model_prediction(test_image)

                #Appliquer T aux prédictions (calculer les logits sur les 38 classes)
                logits = np.log(np.clip(prediction[0], 1e-12, 1.0))
                calibrated_probs = tf.nn.softmax(logits / T).numpy() 
                calibrated_list = calibrated_probs.tolist() #Liste

                class_name_result = class_name[result_index]

                # Description de prédiction personnalisée (mildiou)
                if class_name_result == 'Tomato___Late_blight' and potato_confirmed:
                    for i in top3[:1]:
                        prediction_pourcentage = int(calibrated_list[i] * 100)
                        st.success("✅​ Le modèle prédit que c'est: Potato___Late_blight" + f" à {calibrated_list[i] * 100:.2f} %")
                        st.progress(prediction_pourcentage, 'Pourcentage niveau de confiance:', width="stretch")
                    st.info("ℹ️​Notez que le mildiou de la tomate et mildiou de la pomme de terre sont similaires. Il s'agit du même problème: une maladie fongique se développant par un microbe de type Phytophthora infestans. Le modèle a identifié un mildiou avec une forte confiance. Comme la culture sélectionnée correspond à la pomme de terre, le diagnostic est adapté à cette culture.")
                    potato_late_confirmed = True
                
                elif class_name == 'Potato___Late_blight' and tomato_confirmed:
                    for i in top3[:1]:
                        prediction_pourcentage = int(calibrated_list[i] * 100)
                        st.success("✅​ Le modèle prédit que c'est: Tomato___Late_blight" + f" à {calibrated_list[i] * 100:.2f} %")
                        st.progress(prediction_pourcentage, 'Pourcentage niveau de confiance:', width="stretch")
                    st.info("ℹ️​Notez que le mildiou de la tomate et mildiou de la pomme de terre sont similaires. Il s'agit du même problème: une maladie fongique se développant par un microbe de type Phytophthora infestans. Le modèle a identifié un mildiou avec une forte confiance. Comme la culture sélectionnée correspond à la tomate, le diagnostic est adapté à cette culture.")
                    #  \n\n --> Space lines

                # Autres prédictions de bases (top3)
                else:
                    counter = 1
                    for i in top3[:1]: #Premier (plus grand)
                        prediction_pourcentage = int(calibrated_list[i] * 100)
                        st.success("✅ Le modèle prédit que c'est: {}".format(class_name[result_index]) + f" à {calibrated_list[i] * 100:.2f} %")
                        st.progress(prediction_pourcentage, 'Pourcentage niveau de confiance:', width="stretch")
                    for i in top3[1:]: #Deux autres prédictions
                        st.warning(f'{counter + 1}. {class_name[i]} à {calibrated_list[i] * 100:.2f} %') # Nom et niveau de confiance en fonction de la classe
                        prediction_pourcentage = int(calibrated_list[i] * 100)
                        st.progress(prediction_pourcentage, 'Pourcentage niveau de confiance:', width="stretch")
                        counter += 1
                
                # Description et information personnalisée
                st.markdown("---")

                if class_name_result == 'Potato___Late_blight' or potato_late_confirmed:
                    col1_3, col2_3 = st.columns([0.7,0.3], gap="small")
                    with col1_3:
                        with st.container(border=True, height=215):
                            st.markdown("### 🍃​ Description")
                            st.write("Le mildiou de la pomme de terre est une maladie cryptogamique (causée par un micro-organisme de type oomycète) dévastatrice qui s’attaque aux parties aériennes et aux tubercules. Des impacts économiques négatifs sur des récoltes entières peuvent rapidement être engendrés (en 7 à 10 jours). L’affection se manifeste par des taches décolorées ou huileuses sur la surface foliaire, un duvet blanc (mycélium) sur la face inférieure, ainsi que par le pourrissement acceléré des tiges et de feuilles entières.")
                    with col2_3:
                        with st.container(border=True, height=215):
                            st.image("Late_blight_img_desc.png", width='content')
                    col1_2, col2_2 = st.columns(2)
                    with col1_2:
                        with st.container(border=True, height=300):
                            st.markdown("### 🌤️​​ Causes")
                            st.write("La phytopathologie est causée à une plante par l’oomycète, un micro-organisme (semblable à un champignon) appartenant au genre ***Phytophthora infestans***. Le mildiou peut survenir après avoir passé l’hiver à l’intérieur et à l’extérieur de la serre, dans le sol, sur les résidus de culture de pommes de terre, sur les équipements ou sur les mauvaises herbes. \n\n En début de culture, les températures fraîches et la présence d’eau libre sont nécessaires pour déclencher la germination de ses spores. Des conditions environnementales optimales au développement du microbe favorisent l’apparition du mildiou. ")
                    with col2_2:   
                        with st.container(border=True, height=300):
                            st.markdown("### ​🔍​​ Symptômes")
                            st.write("Apparissant quelques jours après l'infection primaire (période d'incubation de 3 à 5 jours), les premiers symptômes sont l'apparition de **taches noires et humides (vertes foncées) devenant brun foncé sur les tissus par temps sec**, à l'extrémité des feuilles dépérissant et sur les tiges fragiles, pouvant avoir une **bordure jaunâtre et verte pâle**. \n\n  Une **moisissure blanche** (mycélium) peut apparaître du côté inférieur des feuilles par temps humide. Les tubercules infectés près de la surface développent des lésions, des taches noires et grisâtres s’élargissant en virant au **brun-rougeâtre** sur les tissus, près des bourgeons. Sous la peau, des **zones marbrées rouille à texture granuleuse** s'associent à une pourriture sèche.")
                    with st.container(border=True):
                        st.markdown("### 🦠​​ Méthodes Propagations")
                        st.write("Dans des conditions humides et pluvieuses, les **éclaboussures d’eau** facilite le lessivage vers le sol et la propagation des micro-organismes du mildiou sur le feuillage et les tubercules en se diffusant dans la culture quand la température dépasse 10 °C et le taux d'humidité 75 % pendant au moins deux jours. L'agent pathogène peut également survivre entre les saisons en produisant des millions de spores (cellules reproductrices de la maladie) hivernant sur des tubercules de semences (soutteraines) ou sur des plants infectés. La dispersion des spores peut ainsi se faire grâce à tout matériel végétal infecté après la récolte (comme les décharges de déchets de pommes de terre) en fonction des **manipulations** effectuées par les travailleurs. Leur conservation sur de tels débris ou tubercules malades donne naissance à des pousses contaminées et peut causer des **infections secondaires**, affaiblissant les plantes. ***Les courants des vents*** correspondent à un facteur clé au transport des sporanges contenant les spores libérés sur des longues distances, en atteignant les dizaines de kilomètres, pour voler pendant plusieurs heures ou jours.")
                    st.markdown("---")

                st.session_state["last_class_name"] = class_name_result #Sauvegarde le résultat en mémoire

    if(st.button("Afficher image analysée (carte thermique) ​📷🌱​", width="stretch")):
        with st.spinner("Génération de la carte thermique en cours..."):
            if test_image is not None and "last_class_name" in st.session_state:
                #Carte thermique Grad-CAM++
                heatmap = grad_cam_plus(model, test_image, layer_name="post_relu", label_name=class_name)
                heatmap_resized = tf.image.resize(heatmap[..., np.newaxis],(224,224)).numpy().squeeze()     

                col1_2, col2_2, col3_2 = st.columns(3)
                with col2_2:
                    #Conversion propre du fichier en tableau NumPy avant .max()
                    test_image.seek(0) #Relecture 
                    pil_img = Image.open(test_image).convert("RGB").resize((224,224))
                    img_display = np.array(pil_img)
                    # img_display = np.squeeze(test_image) #Enlever un axe (batch)

                    if img_display.max() > 1.0: #Pixels (0,255 ou 0-1)
                        img_display = img_display.astype("uint8")

                    # Création de l'image (graphique) avec superposition plt
                    fig, ax = plt.subplots(figsize=(6,6))
                    ax.imshow(img_display)
                    ax.imshow(heatmap_resized, cmap="jet", alpha=0.45)
                    ax.axis("off") #Cacher les graduations

                    # Affichage dans Streamlit (convertion)
                    st.pyplot(fig, width="stretch")
                    plt.close(fig)
                    st.write("Rouge: forte détection | Bleu: aucun intérêt")
            else: 
                st.warning("Veuillez d'abord téléverser ou sélectionner une image.")
