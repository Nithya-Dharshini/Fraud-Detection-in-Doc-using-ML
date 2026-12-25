import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
import cv2
import os

# Define dataset paths
train_original_path = "dataset/train/original"
train_forged_path = "dataset/train/forged"
test_original_path = "dataset/test/original"
test_forged_path = "dataset/test/forged"

# Function to derive FCC from input images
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

# Function to process all images in a folder
def load_fcc_images(folder):
    images = []
    for filename in os.listdir(folder):
        img_path = os.path.join(folder, filename)
        fcc_image = process_image(img_path)
        if fcc_image is not None:
            images.append(fcc_image)
    return np.array(images)

# Extract FCC images
print("Processing train original images...")
train_original_images = load_fcc_images(train_original_path)

print("Processing train forged images...")
train_forged_images = load_fcc_images(train_forged_path)

print("Processing test original images...")
test_original_images = load_fcc_images(test_original_path)

print("Processing test forged images...")
test_forged_images = load_fcc_images(test_forged_path)

# Create labels: 0 for original, 1 for forged
train_labels = np.concatenate((np.zeros(len(train_original_images)), np.ones(len(train_forged_images))))
test_labels = np.concatenate((np.zeros(len(test_original_images)), np.ones(len(test_forged_images))))

# Combine original and forged FCC images
train_images = np.concatenate((train_original_images, train_forged_images))
test_images = np.concatenate((test_original_images, test_forged_images))

# Function to create similar and dissimilar image pairs
def create_pairs(images, labels):
    pairs, pair_labels = [], []
    num_images = len(images)
    
    for i in range(num_images):
        for j in range(num_images):
            if i != j:
                pairs.append([images[i], images[j]])
                pair_labels.append(1 if labels[i] != labels[j] else 0)  # 1 = different (forged), 0 = same (genuine)
    
    return np.array(pairs), np.array(pair_labels)

# Create training and testing pairs
train_pairs, train_pair_labels = create_pairs(train_images, train_labels)
test_pairs, test_pair_labels = create_pairs(test_images, test_labels)

# Contrastive Loss Function
def contrastive_loss(y_true, y_pred, margin=1.0):
    squared_pred = tf.square(y_pred)
    margin_squared = tf.square(tf.maximum(margin - y_pred, 0))
    return tf.reduce_mean((1 - y_true) * squared_pred + y_true * margin_squared)

# Euclidean Distance Function
def euclidean_distance(vectors):
    x, y = vectors
    return tf.sqrt(tf.reduce_sum(tf.square(x - y), axis=1, keepdims=True) + 1e-8)

# Define Siamese Network
def build_siamese_model(input_shape):
    base_model = keras.Sequential([
        layers.Conv2D(64, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(256, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Flatten(),
        layers.Dense(128, activation='relu')
    ])
    
    input_a = keras.Input(shape=input_shape)
    input_b = keras.Input(shape=input_shape)

    processed_a = base_model(input_a)
    processed_b = base_model(input_b)

    distance = layers.Lambda(euclidean_distance)([processed_a, processed_b])

    model = keras.Model(inputs=[input_a, input_b], outputs=distance)
    model.compile(optimizer='adam', loss=contrastive_loss)
    
    return model

# Build and Train Siamese Model
model = build_siamese_model((128, 128, 3))
model.summary()

print("Training the model...")
history = model.fit(
    [train_pairs[:, 0], train_pairs[:, 1]],
    train_pair_labels,
    batch_size=32,
    epochs=10,
    validation_split=0.2
)

# Save model
model.save("signature_siamese_model.h5")

# Evaluate Model
print("Testing the model...")
test_loss = model.evaluate([test_pairs[:, 0], test_pairs[:, 1]], test_pair_labels)
print(f"Test Contrastive Loss: {test_loss:.4f}")

# Plot Training & Validation Loss
plt.figure(figsize=(8, 6))
plt.plot(history.history['loss'], label='Train Loss', marker='o')
plt.plot(history.history['val_loss'], label='Validation Loss', marker='o')
plt.xlabel('Epoch')
plt.ylabel('Contrastive Loss')
plt.title('Training vs Validation Loss')
plt.legend()
plt.show()
