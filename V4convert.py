import tensorflow as tf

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

for name in MODELS:

    model = tf.keras.models.load_model(f"trained_model_{name}_finetuned.keras")

    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    # Optimisation pour réduire la taille
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    tflite_model = converter.convert()

    with open(f"model.{name}_finedtuned_tflite", "wb") as f:
        f.write(tflite_model)

    print(f"Conversion du modèle: {name.upper()} terminée")