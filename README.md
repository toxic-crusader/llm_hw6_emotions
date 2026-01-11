## Д.З. №6. Распознавание эмоций

Проект подготовлен с использованием [uv](https://github.com/astral-sh/uv) — быстрого менеджера зависимостей и виртуальных окружений от Astral.

## Быстрый старт

```bash
# Установка uv
curl -Ls https://astral.sh/uv/install.sh | bash

# Клонирование проекта
git clone git clone git@github.com:toxic-crusader/llm_hw6_emotions.git
cd llm_hw6_emotions

# Создание виртуального окружения и установка зависимостей
uv venv
uv sync
```

> Если используешь ноутбук: открой `hw6_emotions.ipynb` в Google Colab или локально.


**Цель:** дообучение нейросетевой архитектуры для задачи распознавания эмоций на основе датасета:  
[Face Expression Recognition Dataset (Kaggle)](https://www.kaggle.com/datasets/jonathanoheix/face-expression-recognition-dataset)

**Требования:**

- Использовать одну из стандартных архитектур (можно из `torchvision.models`, HuggingFace Hub или открытые реализации с GitHub).
- Обязательно реализовать собственный загрузчик данных. Допустимые библиотеки: `cv2`, `PIL`, `skimage` и другие.

---

### Задачи "на отлично" (выполнение не обязательно, но увеличивает оценку):

1. **Динамическая квантизация модели**  
   Пример: [Dynamic Quantization (PyTorch)](https://pytorch.org/tutorials/recipes/recipes/dynamic_quantization.html)  
   Сравнить: скорость и потребление памяти до/после.

2. **Дистилляция модели в компактную архитектуру (например, MobileNetV3)**  
   Репозиторий-пример: [Knowledge Distillation (GitHub)](https://github.com/haitongli/knowledge-distillation-pytorch)  
   Сравнить производительность, размер и скорость с оригинальной и квантизованной версией.

3. **Конвертация в ONNX**  
   Пример: [ONNX Conversion (PyTorch Tutorial)](https://pytorch.org/tutorials/advanced/super_resolution_with_onnxruntime.html)  
   Сравнить производительность и потребление ресурсов со всеми предыдущими версиями моделей.
