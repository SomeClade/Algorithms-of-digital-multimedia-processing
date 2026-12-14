from pathlib import Path
import csv
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from lenet import load_data, create_model, plot_histories

EPOCHS = 10
BATCH_SIZE = 64
folder = Path(__file__).parent / "results_general"
folder.mkdir(exist_ok=True)
x_train, y_train, x_test, y_test = load_data()

# модели
names = ["Исходная tanh", "Новая tanh", "ReLU"]
activations = ["tanh", "tanh", "relu"]
models = []
histories = {}

for name, activation in zip(names, activations):
    print("Обучение:", name, flush=True)
    model = create_model(activation=activation)
    history = model.fit(x_train, y_train, epochs=EPOCHS,
                        batch_size=BATCH_SIZE, validation_split=0.1, verbose=0)
    models.append(model)
    histories[name] = history.history

plot_histories({names[0]: histories[names[0]]}, folder / "base_training.png")
plot_histories(histories, folder / "activations.png")

# 2. Сравнение лучшей активации с оптимизатором Adam.
scores = [histories[name]["val_accuracy"][-1] for name in names]
best_sgd_index = int(np.argmax(scores))
best_activation = activations[best_sgd_index]
print("Обучение: Adam", best_activation, flush=True)
adam_model = create_model(activation=best_activation, optimizer="adam")
adam_history = adam_model.fit(
    x_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE,
    validation_split=0.1, verbose=0
)
names.append("Adam " + best_activation)
models.append(adam_model)
histories[names[-1]] = adam_history.history
plot_histories(histories, folder / "optimizers.png")

# 3. Оценка моделей. При выборе лучшей используются только данные валидации.
scores = [histories[name]["val_accuracy"][-1] for name in names]
best_index = int(np.argmax(scores))
best_model = models[best_index]
summary = ["Общая часть. Все модели обучались на MNIST.",
           f"Эпох: {EPOCHS}, batch size: {BATCH_SIZE}, валидация: 10%.",
           "Исходная и новая tanh повторяют одну конфигурацию по условию.",
           "Их начальные веса и порядок перемешивания заданы одинаково.",
           f"Лучшая активация с SGD: {best_activation}.",
           f"Лучшая модель по валидации: {names[best_index]}."]

with open(folder / "models.csv", "w", newline="", encoding="utf-8-sig") as file:
    writer = csv.writer(file)
    writer.writerow(["model", "val_accuracy", "test_loss", "test_accuracy"])
    for name, model in zip(names, models):
        loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
        print(f"{name}: loss={loss:.4f}, accuracy={accuracy:.2%}")
        writer.writerow([name, histories[name]["val_accuracy"][-1], loss, accuracy])
        reached = [i + 1 for i, value in enumerate(histories[name]["val_accuracy"])
                   if value >= 0.95]
        epoch_95 = reached[0] if reached else "не достигнута"
        summary.append(f"{name}: test loss={loss:.4f}, accuracy={accuracy:.4f}, "
                       f"первая эпоха с val_accuracy >= 95%: {epoch_95}.")
best_model.save(folder / "best_model.keras")

# 4. Матрица ошибок исходной модели.
real_digits = np.argmax(y_test, axis=1)
predictions = models[0].predict(x_test, verbose=0)
predicted_digits = np.argmax(predictions, axis=1)
matrix = np.zeros((10, 10), dtype=int)
for real, predicted in zip(real_digits, predicted_digits):
    matrix[real, predicted] += 1

plt.figure(figsize=(9, 7))
sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Предсказанная цифра")
plt.ylabel("Настоящая цифра")
plt.title("Матрица ошибок исходной LeNet-5")
plt.tight_layout()
plt.savefig(folder / "confusion_matrix.png")
plt.close()

mistakes = []
for real in range(10):
    for predicted in range(10):
        if real != predicted:
            mistakes.append((matrix[real, predicted], real, predicted))
mistakes.sort(reverse=True)
summary.append("\nНаиболее частые ошибки исходной модели:")
for count, real, predicted in mistakes[:5]:
    summary.append(f"Цифра {real} распознана как {predicted}: {count} раз.")

# 5. Первый свёрточный слой лучшей модели: все 6 карт признаков.
feature_model = tf.keras.Model(
    inputs=best_model.inputs, outputs=best_model.layers[0].output
)
for digit in [0, 1, 7]:
    index = np.where(real_digits == digit)[0][0]
    image = x_test[index:index + 1]
    maps = feature_model.predict(image, verbose=0)[0]
    figure, axes = plt.subplots(1, 7, figsize=(14, 3))
    axes[0].imshow(image[0, :, :, 0], cmap="gray")
    axes[0].set_title(f"Цифра {digit}")
    axes[0].axis("off")
    for number in range(6):
        axes[number + 1].imshow(maps[:, :, number], cmap="viridis")
        axes[number + 1].set_title(f"Фильтр {number + 1}")
        axes[number + 1].axis("off")
    figure.tight_layout()
    figure.savefig(folder / f"features_{digit}.png")
    plt.close(figure)
    strongest = int(np.argmax(maps.mean(axis=(0, 1)))) + 1
    summary.append(f"Цифра {digit}: наибольшая средняя активация у фильтра {strongest}.")
summary.append("На картах признаков яркие области показывают большую активацию. "
               "Сравните их со штрихами и границами исходных цифр.")

# 6. Устойчивость лучшей модели к гауссову шуму.
np.random.seed(42)
noise = np.random.normal(0, 0.3, x_test.shape)
noisy_images = np.clip(x_test + noise, 0, 1).astype("float32")
figure, axes = plt.subplots(2, 5, figsize=(10, 4))
for number in range(5):
    axes[0, number].imshow(x_test[number, :, :, 0], cmap="gray")
    axes[0, number].set_title("Исходное")
    axes[1, number].imshow(noisy_images[number, :, :, 0], cmap="gray")
    axes[1, number].set_title("С шумом")
    axes[0, number].axis("off")
    axes[1, number].axis("off")
figure.tight_layout()
figure.savefig(folder / "noise_examples.png")
plt.close(figure)

clean_loss, clean_accuracy = best_model.evaluate(x_test, y_test, verbose=0)
noisy_loss, noisy_accuracy = best_model.evaluate(noisy_images, y_test, verbose=0)
summary.append(f"\nТочность лучшей модели без шума: {clean_accuracy:.4f}.")
summary.append(f"Точность с шумом (sigma=0.3): {noisy_accuracy:.4f}.")
summary.append(f"Изменение точности: {(noisy_accuracy - clean_accuracy) * 100:.2f} п.п.")
summary.append("Чем больше падение точности, тем хуже устойчивость к выбранному шуму.")
text = "\n".join(summary)
(folder / "summary.txt").write_text(text, encoding="utf-8")
print(f"{names[best_index]} — без шума: {clean_accuracy:.2%}, с шумом: {noisy_accuracy:.2%}")
