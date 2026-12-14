from pathlib import Path
import csv
import sys
import tensorflow as tf
import matplotlib.pyplot as plt
from lenet import load_data, create_model, plot_histories

EPOCHS = 10
LEARNING_RATES = [0.001, 0.01, 0.1]
BATCH_SIZES = [32, 64, 128]
FILTERS = [(6, 16), (12, 32), (24, 64)]
use_cuda = "--cuda" in sys.argv
if use_cuda:
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        raise RuntimeError("TensorFlow не видит видеокарту.")
    gpu_name = tf.config.experimental.get_device_details(gpus[0]).get("device_name", "GPU")
    print("CUDA:", gpu_name, flush=True)

folder_name = "results_variant2_cuda" if use_cuda else "results_variant2"
folder = Path(__file__).parent / folder_name
folder.mkdir(exist_ok=True)
x_train, y_train, x_test, y_test = load_data()
results = []
best_score = -1
best_history = None
best_parameters = None
total_combinations = len(LEARNING_RATES) * len(BATCH_SIZES) * len(FILTERS)

# Grid Search: перебираем все 27 комбинаций параметров.
with open(folder / "grid_search.csv", "w", newline="", encoding="utf-8-sig") as file:
    writer = csv.writer(file)
    writer.writerow(["learning_rate", "batch_size", "filters_1", "filters_2",
                     "val_loss", "val_accuracy"])
    for learning_rate in LEARNING_RATES:
        for batch_size in BATCH_SIZES:
            for filters in FILTERS:
                tf.keras.backend.clear_session()
                model = create_model(learning_rate=learning_rate, filters=filters)
                history = model.fit(
                    x_train, y_train, epochs=EPOCHS, batch_size=batch_size,
                    validation_split=0.1, verbose=0
                )
                score = history.history["val_accuracy"][-1]
                loss = history.history["val_loss"][-1]
                row = [learning_rate, batch_size, filters[0], filters[1], loss, score]
                results.append(row)
                writer.writerow(row)
                file.flush()
                if score > best_score:
                    best_score = score
                    best_parameters = (learning_rate, batch_size, filters)
                    best_history = history.history
                    model.save(folder / "best_model.keras")
        print(f"{len(results)}/{total_combinations} — lr={learning_rate}", flush=True)

# Лучшие параметры выбирались по валидации. Теперь проверяем их на тесте.
best_model = tf.keras.models.load_model(folder / "best_model.keras")
test_loss, test_accuracy = best_model.evaluate(x_test, y_test, verbose=0)
plot_histories({"Лучшая модель": best_history}, folder / "best_training.png")

# Для отдельных графиков меняем один параметр, остальные фиксируем.
lr_rows = [row for row in results if row[1] == 64 and row[2:4] == [6, 16]]
batch_rows = [row for row in results if row[0] == 0.01 and row[2:4] == [6, 16]]
filter_rows = [row for row in results if row[0] == 0.01 and row[1] == 64]
figure, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot([row[0] for row in lr_rows], [row[5] for row in lr_rows], marker="o")
axes[0].set_xscale("log")
axes[0].set_xlabel("Learning rate")
axes[0].set_title("Batch=64, фильтры=(6, 16)")
axes[1].plot([row[1] for row in batch_rows], [row[5] for row in batch_rows], marker="o")
axes[1].set_xlabel("Batch size")
axes[1].set_title("LR=0.01, фильтры=(6, 16)")
axes[2].bar([f"{row[2]}, {row[3]}" for row in filter_rows],
            [row[5] for row in filter_rows])
axes[2].set_xlabel("Число фильтров")
axes[2].set_title("LR=0.01, batch=64")
for axis in axes:
    axis.set_ylabel("Точность на валидации")
    axis.grid(axis="y")
figure.tight_layout()
figure.savefig(folder / "parameters.png")
plt.close(figure)

# Все результаты перебора на одном графике.
labels = [f"{row[0]} / {row[1]} / {row[2]},{row[3]}" for row in results]
plt.figure(figsize=(12, 9))
plt.barh(labels, [row[5] for row in results])
plt.xlabel("Точность на валидации")
plt.ylabel("Learning rate / batch size / фильтры")
plt.title("Сравнение всех комбинаций Grid Search")
plt.tight_layout()
plt.savefig(folder / "grid_search.png")
plt.close()

best_lr_row = max(lr_rows, key=lambda row: row[5])
best_batch_row = max(batch_rows, key=lambda row: row[5])
best_filter_row = max(filter_rows, key=lambda row: row[5])
summary = [
    "Вариант 2. Оптимизация гиперпараметров LeNet-5.",
    f"Проверено комбинаций: {len(results)}, эпох для каждой: {EPOCHS}.",
    "Активация: ReLU, оптимизатор: SGD, валидация: 10% обучающих данных.",
    "Во всех запусках одинаковый seed=42 и одна валидационная выборка.",
    f"Лучшая комбинация: learning rate={best_parameters[0]}, "
    f"batch size={best_parameters[1]}, фильтры={best_parameters[2]}.",
    f"Точность лучшей модели на валидации: {best_score:.4f}.",
    f"Потери на тесте: {test_loss:.4f}.",
    f"Точность на тесте: {test_accuracy:.4f}.",
    "\nПри изменении только одного параметра:",
    f"Лучший learning rate при batch=64 и фильтрах (6, 16): {best_lr_row[0]}.",
    f"Лучший batch size при lr=0.01 и фильтрах (6, 16): {best_batch_row[1]}.",
    f"Лучшие фильтры при lr=0.01 и batch=64: {best_filter_row[2:4]}.",
    "\nДля дальнейшей работы рекомендуется лучшая комбинация Grid Search.",
    "Вывод относится к этой сетке параметров и выбранным 10 эпохам.",
    "Одновременный подбор важен: параметры влияют на результат совместно."
]
text = "\n".join(summary)
(folder / "summary.txt").write_text(text, encoding="utf-8")
print(f"Лучшие параметры — lr={best_parameters[0]}, batch={best_parameters[1]}, "
      f"фильтры={best_parameters[2]}")
print(f"Val accuracy={best_score:.4f}, test accuracy={test_accuracy:.4f}, "
      f"test loss={test_loss:.4f}")
