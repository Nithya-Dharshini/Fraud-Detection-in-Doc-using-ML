import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, backend as K
import numpy as np
import cv2
import os
import random
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# Path to your CEDAR dataset
CEDAR_PATH = "signatures"
ORG_PATH = os.path.join(CEDAR_PATH, "full_org")
FORG_PATH = os.path.join(CEDAR_PATH, "full_forg")

# Function to process image and create False Colour Composite (FCC)
def process_image(file_path):
    image = cv2.imread(file_path)
    if image is None:
        return None
    
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply contrast enhancement (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # Create False Color Composite (FCC)
    false_color = cv2.applyColorMap(enhanced, cv2.COLORMAP_JET)
    return cv2.resize(false_color, (128, 128)) / 255.0  # Normalize image

# Function to load images and preprocess using FCC
def load_and_preprocess_images(org_path, forg_path):
    images = []
    labels = []

    for img_file in os.listdir(org_path):
        img_path = os.path.join(org_path, img_file)
        fcc_image = process_image(img_path)
        if fcc_image is None:
            print(f"Warning: Could not read image {img_path}")
            continue
        images.append(fcc_image)
        labels.append(1)  # Label for original signatures

    for img_file in os.listdir(forg_path):
        img_path = os.path.join(forg_path, img_file)
        fcc_image = process_image(img_path)
        if fcc_image is None:
            print(f"Warning: Could not read image {img_path}")
            continue
        images.append(fcc_image)
        labels.append(0)  # Label for forged signatures

    return np.array(images), np.array(labels)

# Load dataset
images, labels = load_and_preprocess_images(ORG_PATH, FORG_PATH)

# Split dataset into train, validation, and test
train_images, test_images, train_labels, test_labels = train_test_split(images, labels, test_size=0.2, random_state=42)
train_images, val_images, train_labels, val_labels = train_test_split(train_images, train_labels, test_size=0.2, random_state=42)

# Function to create positive and negative pairs
def create_pairs(images, labels):
    pairs, pair_labels = [], []
    org_indices = np.where(labels == 1)[0]
    forg_indices = np.where(labels == 0)[0]

    for _ in range(len(images) // 2):
        # Positive pair (two original signatures)
        idx1, idx2 = np.random.choice(org_indices, 2, replace=False)
        pairs.append((images[idx1], images[idx2]))
        pair_labels.append(1)

        # Negative pair (one original, one forged)
        idx1 = np.random.choice(org_indices)
        idx2 = np.random.choice(forg_indices)
        pairs.append((images[idx1], images[idx2]))
        pair_labels.append(0)

    return np.array(pairs), np.array(pair_labels)

# Create train, validation, and test pairs
train_pairs, train_pair_labels = create_pairs(train_images, train_labels)
val_pairs, val_pair_labels = create_pairs(val_images, val_labels)
test_pairs, test_pair_labels = create_pairs(test_images, test_labels)

# Siamese Network Architecture
def build_siamese_model(input_shape):
    base_model = models.Sequential([
        layers.Conv2D(64, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dense(128, activation='relu')
    ])

    input_a = layers.Input(shape=input_shape)
    input_b = layers.Input(shape=input_shape)

    encoded_a = base_model(input_a)
    encoded_b = base_model(input_b)

    # Euclidean Distance
    euclidean_distance = layers.Lambda(lambda tensors: K.sqrt(K.sum(K.square(tensors[0] - tensors[1]), axis=-1, keepdims=True)))([encoded_a, encoded_b])
    output = layers.Dense(1, activation='sigmoid')(euclidean_distance)

    siamese_model = models.Model(inputs=[input_a, input_b], outputs=output)

    return siamese_model

# Contrastive Loss Function
def contrastive_loss(y_true, y_pred, margin=1.0):
    square_pred = K.square(y_pred)
    margin_square = K.square(K.maximum(margin - y_pred, 0))
    return K.mean(y_true * square_pred + (1 - y_true) * margin_square)

# Model Initialization
input_shape = train_pairs[0][0].shape
siamese_model = build_siamese_model(input_shape)
siamese_model.compile(loss=contrastive_loss, optimizer=optimizers.Adam(learning_rate=0.0001), metrics=['accuracy'])

# Prepare Input for Model
def prepare_input(pairs):
    return [pairs[:, 0], pairs[:, 1]]

# Train the Model
history = siamese_model.fit(
    prepare_input(train_pairs), train_pair_labels,
    validation_data=(prepare_input(val_pairs), val_pair_labels),
    batch_size=32,
    epochs=20
)

# Evaluate on Test Set
test_loss, test_acc = siamese_model.evaluate(prepare_input(test_pairs), test_pair_labels)
print(f"Test Accuracy: {test_acc:.4f}")

# Plot training and validation loss
plt.figure(figsize=(8, 5))
plt.plot(history.history['loss'], label='Train Loss', color='blue')
plt.plot(history.history['val_loss'], label='Validation Loss', color='red')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.title('Training & Validation Loss')
plt.grid()
plt.show()

# Predict distances
test_preds = siamese_model.predict(prepare_input(test_pairs))

# Separate predictions for genuine and forged pairs
genuine_distances = test_preds[test_pair_labels == 1]
forged_distances = test_preds[test_pair_labels == 0]

# Plot histogram of Euclidean distances
plt.figure(figsize=(8, 5))
plt.hist(genuine_distances, bins=50, alpha=0.7, label='Genuine Pairs', color='blue')
plt.hist(forged_distances, bins=50, alpha=0.7, label='Forged Pairs', color='red')
plt.xlabel('Euclidean Distance')
plt.ylabel('Frequency')
plt.legend()
plt.title('Euclidean Distance Distribution')
plt.grid()
plt.show()
