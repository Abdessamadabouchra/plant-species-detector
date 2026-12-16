# Lab : detection d especes de plantes (tf_flowers) - script d entrainement
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from sklearn.metrics import classification_report, confusion_matrix

IMG_SIZE = 160
BATCH_SIZE = 32
FAST_LAB_MODE = False  # True pour le developpement rapide
BASE_EPOCHS = 5
HEAD_EPOCHS = 4
FINETUNE_EPOCHS = 3

# 1. Charger les splits train / val / test de tf_flowers
if FAST_LAB_MODE:
    splits = ["train[:40%]", "train[40%:55%]", "train[55%:70%]"]
else:
    splits = ["train[:65%]", "train[65%:82%]", "train[82%:]"]

(ds_train, ds_val, ds_test), ds_info = tfds.load(
    "tf_flowers",
    split=splits,
    with_info=True,
    as_supervised=True,
)

class_names = ds_info.features["label"].names
num_classes = len(class_names)
print("Species:", class_names)

# TODO 1 : compter les images par classe dans ds_train
from collections import Counter

counts = Counter(int(label) for _, label in ds_train)
print("Nombre total d'images (train) :", sum(counts.values()))
for i, name in enumerate(class_names):
    n = counts[i]
    print(f"{i} - {name:<12} : {n:4d}  ({n / sum(counts.values()):.1%})")

def prep_base(image, label):
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    return tf.cast(image, tf.float32), label


# TODO 2 : pipeline d'augmentation
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.15),
    tf.keras.layers.RandomZoom(0.15),
], name="augmentation")


def prep_train(image, label):
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = tf.cast(image, tf.float32)
    # TODO 3 : appliquer l'augmentation (training=True) et retourner (aug_img, label)
    aug_img = data_augmentation(image, training=True)
    return aug_img, label


train_ds = (
    ds_train.map(prep_train, num_parallel_calls=tf.data.AUTOTUNE)
    .shuffle(500)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)
val_ds = (
    ds_val.map(prep_base, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)
test_ds = (
    ds_test.map(prep_base, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

# Vérification rapide des formes
for x, y in train_ds.take(1):
    print("Batch images :", x.shape, x.dtype, "| labels :", y.shape)

def build_baseline_cnn(input_shape, n_classes):
    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.Rescaling(1.0 / 255.0)(inputs)

    # TODO 4 : 3 blocs Conv2D -> BatchNormalization -> MaxPooling2D
    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, kernel_size=3, activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.MaxPooling2D()(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(n_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="baseline_cnn")


build_baseline_cnn((IMG_SIZE, IMG_SIZE, 3), num_classes).summary()

def build_mobilenet_model(input_shape, n_classes):
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1.0)(inputs)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(n_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="mobilenet_v2")
    return model, base_model

eval_cache = {}


def evaluate_on_test(model, dataset, labels):
    y_true, y_pred = [], []
    for x_batch, y_batch in dataset:
        probs = model.predict(x_batch, verbose=0)
        y_true.extend(y_batch.numpy().tolist())
        y_pred.extend(np.argmax(probs, axis=1).tolist())

    # TODO 5 : matrice de confusion et rapport de classification
    ids = list(range(len(labels)))
    print("Matrice de confusion (lignes = vrai, colonnes = prédit) :")
    print(confusion_matrix(y_true, y_pred, labels=ids))
    print()
    print(classification_report(y_true, y_pred, labels=ids,
                                target_names=labels, digits=3, zero_division=0))
    eval_cache[model.name] = (y_true, y_pred)
    acc = float(np.mean(np.array(y_true) == np.array(y_pred)))
    return acc

t0 = time.time()
baseline_model = build_baseline_cnn((IMG_SIZE, IMG_SIZE, 3), num_classes)
baseline_model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
baseline_model.fit(train_ds, validation_data=val_ds,
                   epochs=BASE_EPOCHS, verbose=1)
baseline_time = time.time() - t0
baseline_val_acc = baseline_model.evaluate(val_ds, verbose=0)[1]
print(f"Baseline : {baseline_time:.1f} s, validation = {baseline_val_acc:.2%}")

t1 = time.time()
mobilenet_model, base_model = build_mobilenet_model(
    (IMG_SIZE, IMG_SIZE, 3), num_classes)
mobilenet_model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
print("--- Phase 1 : entraînement de la tête ---")
mobilenet_model.fit(train_ds, validation_data=val_ds,
                    epochs=HEAD_EPOCHS, verbose=1)

# TODO 6 : dégeler la base, ne garder entraînables que les 25 dernières couches
base_model.trainable = True
for layer in base_model.layers[:-25]:
    layer.trainable = False
print("Couches entraînables dans la base :",
      sum(l.trainable for l in base_model.layers), "/", len(base_model.layers))

mobilenet_model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
print("--- Phase 2 : fine-tuning ---")
mobilenet_model.fit(train_ds, validation_data=val_ds,
                    epochs=FINETUNE_EPOCHS, verbose=1)

mobilenet_time = time.time() - t1
mobilenet_val_acc = mobilenet_model.evaluate(val_ds, verbose=0)[1]
print(f"MobileNetV2 : {mobilenet_time:.1f} s, validation = {mobilenet_val_acc:.2%}")

best_model = (mobilenet_model if mobilenet_val_acc >= baseline_val_acc
              else baseline_model)
best_model.save("best_plant_species_model.keras")
with open("species_labels.json", "w", encoding="utf-8") as f:
    json.dump(class_names, f, indent=2)
print(f"Modèle sauvegardé : {best_model.name}")
print("Fichiers :", [p.name for p in Path('.').glob('best_plant_species_model.keras')],
      [p.name for p in Path('.').glob('species_labels.json')])

print(f"\n--- Baseline CNN ({baseline_time:.1f} s) ---")
baseline_test_acc = evaluate_on_test(baseline_model, test_ds, class_names)
print(f"Validation: {baseline_val_acc:.2%}; Test: {baseline_test_acc:.2%}")

print(f"\n--- MobileNetV2 ({mobilenet_time:.1f} s) ---")
mobilenet_test_acc = evaluate_on_test(mobilenet_model, test_ds, class_names)
print(f"Validation: {mobilenet_val_acc:.2%}; Test: {mobilenet_test_acc:.2%}")
print(f"Saved best model ({best_model.name})")

def most_confused_pair(name):
    y_true, y_pred = eval_cache[name]
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    np.fill_diagonal(cm, 0)
    i, j = np.unravel_index(np.argmax(cm), cm.shape)
    return f"{class_names[i]} -> {class_names[j]} ({cm[i, j]} erreurs)"


print(f"{'Métrique':<26}{'Baseline CNN':<30}{'MobileNetV2 (fine-tuned)':<30}")
print(f"{'Temps d entraînement (s)':<26}{baseline_time:<30.1f}{mobilenet_time:<30.1f}")
print(f"{'Validation accuracy (%)':<26}{baseline_val_acc*100:<30.2f}{mobilenet_val_acc*100:<30.2f}")
print(f"{'Test accuracy (%)':<26}{baseline_test_acc*100:<30.2f}{mobilenet_test_acc*100:<30.2f}")
print(f"{'Paire la plus confondue':<26}{most_confused_pair('baseline_cnn'):<30}{most_confused_pair('mobilenet_v2'):<30}")
print("Paramètres :", f"baseline = {baseline_model.count_params():,}",
      f"| MobileNetV2 = {mobilenet_model.count_params():,}")
