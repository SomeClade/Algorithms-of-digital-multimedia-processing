import cv2
import numpy as np
import matplotlib.pyplot as plt

if __package__:
    from .core import (fill_holes, finish_plots, load_image, otsu_threshold,
                       prepare_environment, save_comparison, save_images)
else:
    from core import (fill_holes, finish_plots, load_image, otsu_threshold,
                      prepare_environment, save_comparison, save_images)


def main():
    prepare_environment(__file__)

    original = load_image("images/ponchik.jpg", cv2.IMREAD_GRAYSCALE)

    # Тёмные детали рисунка должны быть белым передним планом маски.
    threshold, binary = otsu_threshold(original, inverse=True)
    kernel_size = 13
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    eroded = cv2.erode(binary, kernel)
    dilated = cv2.dilate(binary, kernel)
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    filled = fill_holes(closed)
    holes = cv2.subtract(filled, closed)
    removed = cv2.subtract(binary, opened)
    added = cv2.subtract(closed, opened)

    print("Порог Оцу:", threshold)
    print("Удалено пикселей при открытии:", np.count_nonzero(removed))
    print("Добавлено пикселей при закрытии:", np.count_nonzero(added))
    print("Дополнительно заполнено пикселей отверстий:", np.count_nonzero(holes))

    images = [original, binary, eroded, dilated, opened, closed, filled, holes]
    names = ["original", "binary", "eroded", "dilated", "opened", "closed", "filled", "holes"]
    titles = ["Исходный рисунок пончика", "Инвертированная бинаризация по Оцу",
              f"Эрозия: эллипс {kernel_size} × {kernel_size}",
              f"Дилатация: эллипс {kernel_size} × {kernel_size}", "Открытие: удаление выступов",
              "Закрытие после открытия", "Закрытие + заполнение всех отверстий",
              "Дополнительно заполненные отверстия"]

    save_images("task1", dict(zip(names, images)))
    save_comparison(images, titles, "results/task1_comparison.png",
                    layout=(2, 4), figsize=(16, 9), vmin=0, vmax=255)

    changes = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)
    changes[cv2.subtract(binary, filled) > 0] = [255, 0, 0]
    changes[cv2.subtract(filled, binary) > 0] = [0, 180, 255]
    plt.figure(figsize=(12, 5))
    for index, image in enumerate([binary, filled, changes]):
        plt.subplot(1, 3, index + 1)
        plt.imshow(image, cmap="gray", vmin=0, vmax=255,
                   interpolation="nearest")
        plt.title(["До обработки", "Все отверстия заполнены",
                   "Красный: удалено; голубой: добавлено"][index])
        plt.axis("off")
    plt.tight_layout()
    plt.savefig("results/task1_details.png", dpi=180)
    save_images("task1", {"removed": removed, "added": added})

    finish_plots()


if __name__ == "__main__":
    main()
