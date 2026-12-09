# Эксперименты обучения

Обучение использует Hydra-конфиги из `configs/`, PyTorch Lightning и MLflow.
CNN и EfficientNet-B0 запускаются с одним и тем же стратифицированным
разбиением train/validation. При первом запуске создаётся `splits/seed42_val0.2.csv`;
последующие модели читают этот файл и проверяют, что он соответствует `train.csv`.
Чтобы менять split, задайте новый `seed` или `data.val_fraction`.

```powershell
uv sync --frozen
uv run python -m paddy_doctor.experiments model=cnn
uv run python -m paddy_doctor.experiments model=efficientnet_b0
```

Для запуска обеих моделей с одинаковым split одной командой:

```powershell
uv run python -m paddy_doctor.experiments --multirun model=cnn,efficientnet_b0
```

Параметры можно переопределять Hydra CLI, например:

```powershell
uv run python -m paddy_doctor.experiments model=cnn seed=123 data.batch_size=64 trainer.max_epochs=20
```

Каждый запуск логирует параметры, git commit ID, accuracy, macro F1,
balanced accuracy, precision/recall/F1 по каждому классу, checkpoint,
classification report и графики в локальный MLflow. Метаданные хранятся в
`mlflow.db`, файлы артефактов — в `mlruns/`.
Три PNG-графика также сохраняются в `plots/<split_id>/<model>/`:
матрица ошибок, метрики по классам и сравнение запусков в experiment.
Интерфейс MLflow запускается командой `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.

Результаты измеряются на одном фиксированном holdout split; это не five-fold
cross-validation. Для нового эксперимента на том же split используйте прежние
`seed` и `data.val_fraction`. Для чистого сравнения не меняйте validation
preprocessing и параметры split между моделями.
