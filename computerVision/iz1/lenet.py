import tensorflow as tf
import matplotlib.pyplot as plt


def load_data():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train.astype("float32") / 255
    x_test = x_test.astype("float32") / 255
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)
    y_train = tf.keras.utils.to_categorical(y_train, 10)
    y_test = tf.keras.utils.to_categorical(y_test, 10)
    return x_train, y_train, x_test, y_test


def create_model(activation="relu", learning_rate=0.01,
                 filters=(6, 16), optimizer="sgd"):
    tf.keras.utils.set_random_seed(42)
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(28, 28, 1)),
        tf.keras.layers.Conv2D(filters[0], 5, padding="same", activation=activation),
        tf.keras.layers.MaxPooling2D(2),
        tf.keras.layers.Conv2D(filters[1], 5, activation=activation),
        tf.keras.layers.MaxPooling2D(2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(120, activation=activation),
        tf.keras.layers.Dense(84, activation=activation),
        tf.keras.layers.Dense(10, activation="softmax")
    ])
    if optimizer == "adam":
        optimizer = tf.keras.optimizers.Adam()
    else:
        optimizer = tf.keras.optimizers.SGD(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss="categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def plot_histories(histories, file_name):
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    metrics = ["loss", "val_loss", "accuracy", "val_accuracy"]
    titles = ["Потери на обучении", "Потери на валидации",
              "Точность на обучении", "Точность на валидации"]
    for axis, metric, title in zip(axes.flat, metrics, titles):
        for name, history in histories.items():
            epochs = range(1, len(history[metric]) + 1)
            axis.plot(epochs, history[metric], label=name)
        axis.set_title(title)
        axis.set_xlabel("Эпоха")
        axis.legend()
        axis.grid()
    figure.tight_layout()
    figure.savefig(file_name)
    plt.close(figure)
