import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.utils import normalize
import os

def train_model():
    print("Loading MNIST data...")
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    print("Normalizing data...")
    x_train = normalize(x_train, axis=1)
    x_test = normalize(x_test, axis=1)

    print("Building model...")
    model = Sequential()
    model.add(Flatten(input_shape=(28, 28)))
    model.add(Dense(128, activation='relu'))
    model.add(Dense(128, activation='relu'))
    model.add(Dense(10, activation='softmax'))

    print("Compiling model...")
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    print("Training model...")
    # Reduced epochs for quicker demonstration, increase if needed
    model.fit(x_train, y_train, epochs=5, batch_size=500, validation_data=(x_test, y_test))

    print("Saving model to model.h5...")
    model.save('model.h5')
    print("Model saved successfully.")

if __name__ == '__main__':
    train_model()
