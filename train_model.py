import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import DenseNet201
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, TensorBoard
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import os
import datetime

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

# Paths to your data
base_dir = "D:/Major project/Project/project/data"
train_path = os.path.join(base_dir, 'train')
valid_path = os.path.join(base_dir, 'val')
test_path = os.path.join(base_dir, 'test')

# Ensure models folder exists
model_dir = "D:/Major project/Project/project/models"
os.makedirs(model_dir, exist_ok=True)

# Checkpoint path
checkpoint_dir = os.path.join(model_dir, "checkpoints")
os.makedirs(checkpoint_dir, exist_ok=True)
checkpoint_path = os.path.join(checkpoint_dir, 'model_checkpoint.keras')

# TensorBoard logs
log_dir = os.path.join(model_dir, "logs", datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
tensorboard_callback = TensorBoard(log_dir=log_dir, histogram_freq=1)

# Image Data Generators
batch_size = 16
train_datagen = ImageDataGenerator(
    horizontal_flip=True,
    vertical_flip=True,
    shear_range=0.3,
    rotation_range=40,
    width_shift_range=0.25,
    height_shift_range=0.15,
    zoom_range=0.2,
    rescale=1./255
)

valid_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

train_batches = train_datagen.flow_from_directory(
    train_path, 
    target_size=(224, 224),
    classes=['0', '1', '2', '3', '4'],
    batch_size=batch_size
)

valid_batches = valid_datagen.flow_from_directory(
    valid_path, 
    target_size=(224, 224),
    classes=['0', '1', '2', '3', '4'],
    batch_size=batch_size
)

test_batches = test_datagen.flow_from_directory(
    test_path, 
    target_size=(224, 224),
    classes=['0', '1', '2', '3', '4'],
    batch_size=batch_size,
    shuffle=False
)

# Build the model
base_model = DenseNet201(
    include_top=False,
    input_shape=(224, 224, 3),
    weights='imagenet'
)

x = layers.GlobalAveragePooling2D()(base_model.output)
x = layers.Dropout(0.4)(x)
predictions = layers.Dense(5, activation='softmax', kernel_regularizer=regularizers.l1_l2(l1=0.02, l2=0.02))(x)

model = models.Model(inputs=base_model.input, outputs=predictions)
model.compile(optimizer=Adam(learning_rate=0.00001), loss='categorical_crossentropy', metrics=['accuracy'])

# Load the last checkpointed model if available
if os.path.exists(checkpoint_path):
    print("Loading model from checkpoint...")
    model = tf.keras.models.load_model(checkpoint_path)

# Callbacks
checkpoint = ModelCheckpoint(
    filepath=checkpoint_path,
    save_best_only=True,
    monitor='val_accuracy',
    verbose=1
)
early_stopping = EarlyStopping(
    monitor='val_accuracy',
    patience=20,
    verbose=1,
    restore_best_weights=True
)

callbacks = [checkpoint, early_stopping, tensorboard_callback]

# Train
history = model.fit(
    train_batches,
    steps_per_epoch=train_batches.samples // batch_size,
    validation_data=valid_batches,
    validation_steps=valid_batches.samples // batch_size,
    epochs=120,
    callbacks=callbacks
)

# Save final model
model.save(os.path.join(model_dir, "densenet201_osteoarthritis.h5"))

# Evaluate
test_loss, test_acc = model.evaluate(test_batches, verbose=2)
print(f'Test accuracy: {test_acc}')

# Classification Report
y_true = test_batches.classes
y_pred_probs = model.predict(test_batches, verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=['0', '1', '2', '3', '4']))
