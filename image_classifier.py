import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import numpy as np
import os
import pickle

MODEL_PATH = 'image_classifier_model.keras'
HISTORY_PATH = 'training_history.pkl'

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

# Normalize pixel values
x_train, x_test = x_train / 255.0, x_test / 255.0

# Class names
class_names = ['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']

# Check if model exists
if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ Loaded model from file.")

    # Try loading training history (optional)
    if os.path.exists(HISTORY_PATH):
        with open(HISTORY_PATH, 'rb') as f:
            history = pickle.load(f)
    else:
        history = {'accuracy': [], 'val_accuracy': []}

else:
    # Build and train the model
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.Flatten(),

        layers.Dense(64, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    history_obj = model.fit(x_train, y_train, epochs=5,
                            validation_data=(x_test, y_test))
    history = history_obj.history

    # Save model and history
    model.save(MODEL_PATH)
    with open(HISTORY_PATH, 'wb') as f:
        pickle.dump(history, f)
    
    print("✅ Model trained and saved.")

# Evaluate the model
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print("\n🧪 Test accuracy:", test_acc)

# Plot accuracy
if 'accuracy' in history and 'val_accuracy' in history:
    plt.plot(history['accuracy'], label='Train Accuracy')
    plt.plot(history['val_accuracy'], label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.show()

# Make a prediction
predictions = model.predict(x_test)
predicted_label = np.argmax(predictions[0])
print("🧠 Predicted:", class_names[predicted_label])
