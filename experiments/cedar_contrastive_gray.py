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

# Function to process image without FCC
def process_image(file_path):
    image = cv2.imread(file_path)
    if image is None:
        return None
    
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    return cv2.resize(gray, (128, 128)) / 255.0  # Normalize image

# Function to load images and preprocess
def load_and_preprocess_images(org_path, forg_path):
    images = []
    labels = []

    for img_file in os.listdir(org_path):
        img_path = os.path.join(org_path, img_file)
        image = process_image(img_path)
        if image is None:
            print(f"Warning: Could not read image {img_path}")
            continue  # Skip this image
        images.append(image)
        labels.append(1)  # Label for original signatures

    for img_file in os.listdir(forg_path):
        img_path = os.path.join(forg_path, img_file)
        image = process_image(img_path)
        if image is None:
            print(f"Warning: Could not read image {img_path}")
            continue  # Skip this image
        images.append(image)
        labels.append(0)  # Label for forged signatures

    return np.array(images), np.array(labels)

# Load dataset
images, labels = load_and_preprocess_images(ORG_PATH, FORG_PATH)

# Expand dimensions for CNN input
images = np.expand_dims(images, axis=-1)

# Split dataset into train, validation, and test
train_images, test_images, train_labels, test_labels = train_test_split(images, labels, test_size=0.2, random_state=42)
train_images, val_images, train_labels, val_labels = train_test_split(train_images, train_labels, test_size=0.2, random_state=42)

# Pair generator for Siamese Network
def create_pairs(images, labels):
    pairs, pair_labels = [], []
    org_indices = np.where(labels == 1)[0]
    forg_indices = np.where(labels == 0)[0]

    for _ in range(len(images) // 2):
        # Positive pair (two similar images)
        idx1, idx2 = np.random.choice(org_indices, 2, replace=False)
        pairs.append((images[idx1], images[idx2]))
        pair_labels.append(1)

        # Negative pair (one original, one forged image)
        idx1 = np.random.choice(org_indices)
        idx2 = np.random.choice(forg_indices)
        pairs.append((images[idx1], images[idx2]))
        pair_labels.append(0)

    return np.array(pairs), np.array(pair_labels)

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

# Plot Test Accuracy vs Validation Accuracy
plt.plot(history.history['accuracy'], label='Validation Accuracy')
plt.plot(history.history['val_accuracy'], label='Test Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Test Accuracy vs Validation Accuracy')
plt.show()
