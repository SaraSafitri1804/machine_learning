# Deep Q-Learning (DQN) dengan TensorFlow
import tensorflow as tf
from tensorflow.keras import layers

# bangun deep Q-learning (DQN)
model = tf.keras.Sequential([
    tf.keras.Input(shape=(4,)),
    layers.Dense(24, activation='relu'),
    layers.Dense(24, activation='relu'),
    layers.Dense(2, activation='linear') # Output: Q-values untuk 2 actions
])

# loss function (Huber loss) dan optimizer
model.compile(optimizer='adam', loss=tf.keras.losses.Huber())

print("Model berhasil dibuat!")
