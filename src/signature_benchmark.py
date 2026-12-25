import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Lambda, GlobalAveragePooling2D
from tensorflow.keras.applications import VGG16, DenseNet121, EfficientNetB0
import time
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
import pandas as pd

# Path
CEDAR_PATH = os.environ.get("CEDAR_PATH", "data/cedar")
ORG_PATH = os.path.join(CEDAR_PATH, "full_org")
FORG_PATH = os.path.join(CEDAR_PATH, "full_forg")

# Constants - Updated as requested
IMG_SIZE = (128, 128)
IMG_SHAPE = (128, 128, 3)
BATCH_SIZE = 32
EPOCHS = 250  # Increased to 300 as per requirements
LEARNING_RATE = 1e-4  # Added to make learning more controlled

# Image preprocessing function - Enhanced for better results
def process_image(file_path, img_size=(128, 128)):
    image = cv2.imread(file_path)
    if image is None:
        return None
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply advanced contrast enhancement (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # Apply bilateral filter for edge-preserving denoising
    denoised = cv2.bilateralFilter(enhanced, 9, 75, 75)
    
    # Apply Canny edge detection to highlight signature edges
    edges = cv2.Canny(denoised, 100, 200)
    
    # Create enhanced False Color Composite using COLORMAP_JET for better feature differentiation
    false_color = cv2.applyColorMap(denoised, cv2.COLORMAP_JET)
    
    # Resize and normalize
    processed = cv2.resize(false_color, img_size) / 255.0
    
    return processed

# Function to load images with writer ID tracking
def load_and_preprocess_images(org_path, forg_path):
    images = []
    labels = []
    writer_ids = []  # Track writer ID for better pair creation
    
    # Process original signatures
    for img_file in os.listdir(org_path):
        img_path = os.path.join(org_path, img_file)
        fcc_image = process_image(img_path)
        if fcc_image is None:
            print(f"Warning: Could not read image {img_path}")
            continue
        
        # Extract writer ID from filename (assuming format like "original_021_1.png")
        try:
            writer_id = int(img_file.split('_')[1])
        except:
            writer_id = hash(img_file) % 1000  # Fallback if naming convention is different
            
        images.append(fcc_image)
        labels.append(1)  # Label 1 for original signatures
        writer_ids.append(writer_id)
    
    # Process forged signatures
    for img_file in os.listdir(forg_path):
        img_path = os.path.join(forg_path, img_file)
        fcc_image = process_image(img_path)
        if fcc_image is None:
            print(f"Warning: Could not read image {img_path}")
            continue
            
        try:
            writer_id = int(img_file.split('_')[1])
        except:
            writer_id = hash(img_file) % 1000
            
        images.append(fcc_image)
        labels.append(0)  # Label 0 for forged signatures
        writer_ids.append(writer_id)

    return np.array(images), np.array(labels), np.array(writer_ids)

# Function to run all benchmarks with subset of models
def benchmark_architectures(train_pairs, train_pair_labels, val_pairs, val_pair_labels, test_pairs, test_pair_labels):
    # List of model creation functions to benchmark - reduced to 3 as requested
    model_functions = [
        create_vgg_siamese_model,
        create_densenet_siamese_model,
        create_efficientnet_siamese_model
    ]
    
    results = []
    
    for create_model_fn in model_functions:
        try:
            # Clear session to free memory
            tf.keras.backend.clear_session()
            
            # Create model
            model, model_name = create_model_fn()
            print(f"\nBenchmarking {model_name}...")
            
            # Evaluate model
            result = evaluate_model(
                model, model_name,
                train_pairs, train_pair_labels,
                val_pairs, val_pair_labels,
                test_pairs, test_pair_labels
            )
            
            results.append(result)
            print(f"Completed benchmarking {model_name}.")
            
        except Exception as e:
            print(f"Error benchmarking {create_model_fn.__name__}: {e}")
    
    return results

# Enhanced data augmentation function
def augment_image(image):
    # Make a copy of the image to ensure we don't modify the original
    image = image.copy()
    
    # Random rotation (limited to preserve signature characteristics)
    angle = np.random.uniform(-15, 15)  # Increased range slightly
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    
    # Random brightness and contrast adjustment
    brightness = np.random.uniform(0.8, 1.2)
    contrast = np.random.uniform(0.8, 1.2)
    adjusted = np.clip(rotated * brightness, 0, 1)
    
    # Apply contrast adjustment
    mean = np.mean(adjusted)
    adjusted = np.clip((adjusted - mean) * contrast + mean, 0, 1)
    
    # Random elastic deformation (slight warping to simulate natural variation)
    rows, cols = adjusted.shape[:2]
    dx = np.random.uniform(-6, 6, (rows, cols)).astype(np.float32)  # Increased range
    dy = np.random.uniform(-6, 6, (rows, cols)).astype(np.float32)  # Increased range
    
    x, y = np.meshgrid(np.arange(cols), np.arange(rows))
    indices_x = np.clip(x + dx, 0, cols - 1).astype(np.float32)
    indices_y = np.clip(y + dy, 0, rows - 1).astype(np.float32)
    
    warped = cv2.remap(adjusted, indices_x, indices_y, 
                       interpolation=cv2.INTER_LINEAR, 
                       borderMode=cv2.BORDER_REFLECT)
    
    return warped

# Function to create pairs with improved balancing
def create_enhanced_pairs(images, labels, writer_ids, augment=False):
    pairs = []
    pair_labels = []
    
    # Group images by writer ID
    writer_to_images = {}
    for i, writer_id in enumerate(writer_ids):
        if writer_id not in writer_to_images:
            writer_to_images[writer_id] = {'original': [], 'forged': []}
        
        if labels[i] == 1:  # Original
            writer_to_images[writer_id]['original'].append(i)
        else:  # Forged
            writer_to_images[writer_id]['forged'].append(i)
    
    # Balance positive and negative pairs
    for writer_id, image_groups in writer_to_images.items():
        orig_indices = image_groups['original']
        forg_indices = image_groups['forged']
        
        if not orig_indices or not forg_indices:
            continue
            
        # Positive pairs (same writer, both original)
        for i in range(len(orig_indices)):
            for j in range(i+1, min(i+4, len(orig_indices))):  # Increased from 3 to 4
                idx1, idx2 = orig_indices[i], orig_indices[j]
                img1, img2 = images[idx1].copy(), images[idx2].copy()
                
                if augment:
                    if np.random.random() < 0.65:  # Increased augmentation probability
                        img1 = augment_image(img1)
                    if np.random.random() < 0.65:
                        img2 = augment_image(img2)
                
                pairs.append([img1, img2])
                pair_labels.append(1)  # Similar pair
        
        # Negative pairs (same writer, original vs forged)
        for orig_idx in orig_indices[:min(len(orig_indices), 4)]:  # Increased from 3 to 4
            for forg_idx in forg_indices[:min(len(forg_indices), 4)]:  # Increased from 3 to 4
                img1, img2 = images[orig_idx].copy(), images[forg_idx].copy()
                
                if augment:
                    if np.random.random() < 0.65:
                        img1 = augment_image(img1)
                    if np.random.random() < 0.65:
                        img2 = augment_image(img2)
                
                pairs.append([img1, img2])
                pair_labels.append(0)  # Dissimilar pair
    
    # Create additional negative pairs (different writers)
    writer_ids_list = list(writer_to_images.keys())
    max_cross_pairs = min(len(pairs) // 3, 1500)  # Increased from 1000 to 1500
    
    for _ in range(max_cross_pairs):
        if len(writer_ids_list) < 2:
            break
            
        idx1, idx2 = np.random.choice(len(writer_ids_list), 2, replace=False)
        writer1, writer2 = writer_ids_list[idx1], writer_ids_list[idx2]
        
        # Get original signatures from different writers
        if (writer_to_images[writer1]['original'] and writer_to_images[writer2]['original']):
            img1_idx = np.random.choice(writer_to_images[writer1]['original'])
            img2_idx = np.random.choice(writer_to_images[writer2]['original'])
            
            img1, img2 = images[img1_idx].copy(), images[img2_idx].copy()
            
            if augment:
                if np.random.random() < 0.65:
                    img1 = augment_image(img1)
                if np.random.random() < 0.65:
                    img2 = augment_image(img2)
            
            pairs.append([img1, img2])
            pair_labels.append(0)  # Different writers = negative pair
    
    # Convert to numpy arrays and ensure consistent types
    pairs_x1 = np.array([pair[0] for pair in pairs])
    pairs_x2 = np.array([pair[1] for pair in pairs])
    pairs_np = [pairs_x1, pairs_x2]
    pair_labels = np.array(pair_labels, dtype='float32')  # Ensure float32 type for labels
    
    # Shuffle data
    indices = np.arange(len(pair_labels))
    np.random.shuffle(indices)
    
    pairs_np[0] = pairs_np[0][indices]
    pairs_np[1] = pairs_np[1][indices]
    pair_labels = pair_labels[indices]
    
    print(f"Created {len(pair_labels)} pairs with {np.sum(pair_labels)} positive and {len(pair_labels) - np.sum(pair_labels)} negative examples")
    
    return pairs_np, pair_labels

# Function to create a base CNN Siamese model
def create_base_siamese_model():
    input_shape = IMG_SHAPE
    
    # Base network - Enhanced architecture
    base_input = Input(shape=input_shape)
    x = Conv2D(64, (3, 3), activation='relu', padding='same')(base_input)
    x = MaxPooling2D()(x)
    x = Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = MaxPooling2D()(x)
    x = Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = MaxPooling2D()(x)
    x = Conv2D(256, (3, 3), activation='relu', padding='same')(x)
    x = MaxPooling2D()(x)
    # Added another layer
    x = Conv2D(256, (3, 3), activation='relu', padding='same')(x)
    x = MaxPooling2D()(x)
    x = Flatten()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.3)(x)  # Increased dropout for better generalization
    x = Dense(128, activation='relu')(x)
    
    base_model = Model(base_input, x, name='base_network')
    
    # Siamese network
    input_a = Input(shape=input_shape)
    input_b = Input(shape=input_shape)
    
    processed_a = base_model(input_a)
    processed_b = base_model(input_b)
    
    # Compute L1 distance between embeddings
    L1_layer = Lambda(lambda tensors: tf.abs(tensors[0] - tensors[1]))
    L1_distance = L1_layer([processed_a, processed_b])
    
    # Final classification layer
    prediction = Dense(1, activation='sigmoid')(L1_distance)
    
    # Final model
    model = Model(inputs=[input_a, input_b], outputs=prediction)
    
    # Use Adam optimizer with custom learning rate
    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    model.compile(loss='binary_crossentropy', optimizer=optimizer, metrics=['accuracy'])
    
    return model, "Base CNN Siamese"

# Function to create a VGG16 based Siamese model
def create_vgg_siamese_model():
    base_model = VGG16(weights='imagenet', include_top=False, input_shape=IMG_SHAPE)
    
    # Fine-tuning approach - freeze early layers
    for layer in base_model.layers[:15]:
        layer.trainable = False
    # Make the rest trainable for fine-tuning
    for layer in base_model.layers[15:]:
        layer.trainable = True
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.4)(x)  # Increased dropout for better generalization
    x = Dense(128, activation='relu')(x)
    
    embedding_model = Model(base_model.input, x, name='vgg_embedding')
    
    # Siamese structure
    input_a = Input(shape=IMG_SHAPE)
    input_b = Input(shape=IMG_SHAPE)
    
    processed_a = embedding_model(input_a)
    processed_b = embedding_model(input_b)
    
    L1_layer = Lambda(lambda tensors: tf.abs(tensors[0] - tensors[1]))
    L1_distance = L1_layer([processed_a, processed_b])
    
    # Added an extra layer before prediction
    x = Dense(64, activation='relu')(L1_distance)
    prediction = Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs=[input_a, input_b], outputs=prediction)
    
    # Use Adam optimizer with custom learning rate
    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    model.compile(loss='binary_crossentropy', optimizer=optimizer, metrics=['accuracy'])
    
    return model, "VGG16 Siamese"

# Function to create a DenseNet121 based Siamese model
def create_densenet_siamese_model():
    base_model = DenseNet121(weights='imagenet', include_top=False, input_shape=IMG_SHAPE)
    
    # Freeze early layers - reduced from 300 to 250 for better fine-tuning
    for layer in base_model.layers[:250]:
        layer.trainable = False
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    # Added extra layer
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)
    x = Dense(128, activation='relu')(x)
    
    embedding_model = Model(base_model.input, x, name='densenet_embedding')
    
    # Siamese structure
    input_a = Input(shape=IMG_SHAPE)
    input_b = Input(shape=IMG_SHAPE)
    
    processed_a = embedding_model(input_a)
    processed_b = embedding_model(input_b)
    
    L1_layer = Lambda(lambda tensors: tf.abs(tensors[0] - tensors[1]))
    L1_distance = L1_layer([processed_a, processed_b])
    
    # Added an extra layer before prediction
    x = Dense(64, activation='relu')(L1_distance)
    prediction = Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs=[input_a, input_b], outputs=prediction)
    
    # Use Adam optimizer with custom learning rate and clipnorm
    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE, clipnorm=1.0)
    model.compile(loss='binary_crossentropy', optimizer=optimizer, metrics=['accuracy'])
    
    return model, "DenseNet121 Siamese"

# Function to create an EfficientNetB0 based Siamese model
def create_efficientnet_siamese_model():
    base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=IMG_SHAPE)
    
    # Freeze fewer early layers for better fine-tuning
    for layer in base_model.layers[:130]:
        layer.trainable = False
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    # Added extra layers
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)
    x = Dense(128, activation='relu')(x)
    
    embedding_model = Model(base_model.input, x, name='efficientnet_embedding')
    
    # Siamese structure
    input_a = Input(shape=IMG_SHAPE)
    input_b = Input(shape=IMG_SHAPE)
    
    processed_a = embedding_model(input_a)
    processed_b = embedding_model(input_b)
    
    L1_layer = Lambda(lambda tensors: tf.abs(tensors[0] - tensors[1]))
    L1_distance = L1_layer([processed_a, processed_b])
    
    # Added an extra layer before prediction
    x = Dense(64, activation='relu')(L1_distance)
    prediction = Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs=[input_a, input_b], outputs=prediction)
    
    # Use Adam optimizer with custom learning rate and clipnorm
    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE, clipnorm=1.0)
    model.compile(loss='binary_crossentropy', optimizer=optimizer, metrics=['accuracy'], )
    
    return model, "EfficientNetB0 Siamese"


# Enhanced function to evaluate a model and return metrics
def evaluate_model(model, model_name, train_pairs, train_pair_labels, val_pairs, val_pair_labels, test_pairs, test_pair_labels):
    print(f"\nTraining {model_name}...")
    start_time = time.time()
    
    # Early stopping with more patience
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=10,  # Increased from 5 to 10
        restore_best_weights=True
    )
    
    # Added learning rate scheduler
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,
        patience=5,
        min_lr=1e-6
    )
    
    # Train the model
    history = model.fit(
        train_pairs, train_pair_labels,
        validation_data=(val_pairs, val_pair_labels),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )
    
    training_time = time.time() - start_time
    
    # Evaluate on test set
    start_time = time.time()
    test_loss, test_acc = model.evaluate(test_pairs, test_pair_labels, verbose=0)
    inference_time = (time.time() - start_time) / len(test_pair_labels)  # Average inference time per sample
    
    # Get predictions for ROC and PR curves
    y_pred_prob = model.predict(test_pairs)
    
    # Convert probabilities to binary predictions using 0.5 threshold
    y_pred_binary = (y_pred_prob > 0.5).astype(int)
    
    # Calculate F1 score
    f1 = f1_score(test_pair_labels, y_pred_binary)
    
    # Calculate confusion matrix
    tn, fp, fn, tp = confusion_matrix(test_pair_labels, y_pred_binary).ravel()
    
    # Calculate ROC curve and AUC
    fpr, tpr, _ = roc_curve(test_pair_labels, y_pred_prob)
    roc_auc = auc(fpr, tpr)
    
    # Calculate Precision-Recall curve and Average Precision
    precision, recall, _ = precision_recall_curve(test_pair_labels, y_pred_prob)
    ap = average_precision_score(test_pair_labels, y_pred_prob)
    
    # Get model size (in MB)
    model_size = model.count_params() * 4 / (1024 * 1024)  # Each parameter is 4 bytes
    
    # Plot training and validation loss
    plt.figure(figsize=(10, 6))
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title(f'{model_name} - Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'{model_name.replace(" ", "_")}_loss_plot.png')
    
    # Plot training and validation accuracy
    plt.figure(figsize=(10, 6))
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title(f'{model_name} - Training and Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'{model_name.replace(" ", "_")}_accuracy_plot.png')
    
    return {
        'Model': model_name,
        'Test Accuracy': test_acc,
        'Test Loss': test_loss,
        'F1 Score': f1,  # Added F1 score
        'ROC AUC': roc_auc,
        'Average Precision': ap,
        'Training Time (s)': training_time,
        'Inference Time (ms)': inference_time * 1000,
        'Model Size (MB)': model_size,
        'True Positives': tp,  # Added confusion matrix values
        'False Positives': fp,
        'True Negatives': tn,
        'False Negatives': fn,
        'History': history,
        'FPR': fpr,
        'TPR': tpr,
        'Precision': precision,
        'Recall': recall}

# Main function to run the entire benchmarking pipeline
def main():
    print("Starting signature verification benchmarking pipeline...")
    
    # Step 1: Load and preprocess images
    print("\nStep 1: Loading and preprocessing images...")
    try:
        images, labels, writer_ids = load_and_preprocess_images(ORG_PATH, FORG_PATH)
        print(f"Loaded {len(images)} images: {np.sum(labels)} original and {len(labels) - np.sum(labels)} forged")
        
        # Step 2: Split data - modified to 70/20/10 split as requested
        print("\nStep 2: Splitting data into train (70%), validation (20%), and test (10%) sets...")
        # First, split off 10% for testing
        train_val_images, test_images, train_val_labels, test_labels, train_val_writer_ids, test_writer_ids = train_test_split(
            images, labels, writer_ids, test_size=0.10, random_state=42, stratify=labels
        )
        
        # Then split the remaining 90% into 70% training (77.8% of 90%) and 20% validation (22.2% of 90%)
        train_images, val_images, train_labels, val_labels, train_writer_ids, val_writer_ids = train_test_split(
            train_val_images, train_val_labels, train_val_writer_ids, test_size=0.222, random_state=42, stratify=train_val_labels
        )
        
        print(f"Train set: {len(train_images)} images ({len(train_images)/len(images)*100:.1f}%)")
        print(f"Validation set: {len(val_images)} images ({len(val_images)/len(images)*100:.1f}%)")
        print(f"Test set: {len(test_images)} images ({len(test_images)/len(images)*100:.1f}%)")
        
        # Step 3: Create pairs
        print("\nStep 3: Creating pairs for training, validation, and testing...")
        print("Creating training pairs with augmentation...")
        train_pairs, train_pair_labels = create_enhanced_pairs(
            train_images, train_labels, train_writer_ids, augment=True
        )
        
        print("Creating validation pairs...")
        val_pairs, val_pair_labels = create_enhanced_pairs(
            val_images, val_labels, val_writer_ids, augment=False
        )
        
        print("Creating test pairs...")
        test_pairs, test_pair_labels = create_enhanced_pairs(
            test_images, test_labels, test_writer_ids, augment=False
        )
        
        # Create a summary table of the data splits with percentages
        split_summary = pd.DataFrame({
            'Split': ['Train', 'Validation', 'Test', 'Total'],
            'Number of Images': [
                len(train_images), 
                len(val_images), 
                len(test_images),
                len(train_images) + len(val_images) + len(test_images)
            ],
            'Split %': [
                f"{len(train_images) / len(images) * 100:.1f}%",
                f"{len(val_images) / len(images) * 100:.1f}%",
                f"{len(test_images) / len(images) * 100:.1f}%",
                "100.0%"
            ],
            'Original Images': [
                np.sum(train_labels), 
                np.sum(val_labels), 
                np.sum(test_labels),
                np.sum(train_labels) + np.sum(val_labels) + np.sum(test_labels)
            ],
            'Forged Images': [
                len(train_labels) - np.sum(train_labels), 
                len(val_labels) - np.sum(val_labels), 
                len(test_labels) - np.sum(test_labels),
                (len(train_labels) - np.sum(train_labels)) + 
                (len(val_labels) - np.sum(val_labels)) + 
                (len(test_labels) - np.sum(test_labels))
            ],
            'Pairs Created': [
                len(train_pair_labels), 
                len(val_pair_labels), 
                len(test_pair_labels),
                len(train_pair_labels) + len(val_pair_labels) + len(test_pair_labels)
            ],
            'Positive Pairs': [
                np.sum(train_pair_labels), 
                np.sum(val_pair_labels), 
                np.sum(test_pair_labels),
                np.sum(train_pair_labels) + np.sum(val_pair_labels) + np.sum(test_pair_labels)
            ],
            'Negative Pairs': [
                len(train_pair_labels) - np.sum(train_pair_labels),
                len(val_pair_labels) - np.sum(val_pair_labels),
                len(test_pair_labels) - np.sum(test_pair_labels),
                (len(train_pair_labels) - np.sum(train_pair_labels)) +
                (len(val_pair_labels) - np.sum(val_pair_labels)) +
                (len(test_pair_labels) - np.sum(test_pair_labels))
            ]
        })
        
        print("\nData Split Summary:")
        print(split_summary.to_string(index=False))

        print("\nStep 4: Running architecture benchmarks...")
        results = benchmark_architectures(
                    train_pairs, train_pair_labels,
                    val_pairs, val_pair_labels,
                    test_pairs, test_pair_labels
        )
        
        for r in results:
            print(f"{r['Model']}: test accuracy {r['Test Accuracy']:.4f}, F1 {r['F1 Score']:.4f}, ROC AUC {r['ROC AUC']:.4f}")

    except Exception as e:
        print(f"Error during benchmarking pipeline: {e}")
        import traceback
        traceback.print_exc()

# Run the main function if script is executed directly
if __name__ == "__main__":
    main()
