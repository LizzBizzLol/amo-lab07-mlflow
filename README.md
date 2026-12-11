# Лабораторная № 7 — MLflow Model Registry, вариант B

В `baseline/` сохранён сценарий v3.0 из шестой лабораторной. В `app/` — v4.0 без файла модели в образе. API принимает тот же объект Passenger; `POST /infer` — маршрут по методичке, `POST /predict` сохранён для совместимости.

## Локальная проверка

Скачайте `train.csv` из [Titanic на Kaggle](https://www.kaggle.com/competitions/titanic/data) и сохраните как `training/data/titanic_train.csv` (создайте каталог `training/data/`). Исходный CSV не входит в репозиторий. Команды из каталога проекта в PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r training/requirements.txt -r app/requirements.txt httpx
.\.venv\Scripts\python.exe local-check.py D:/AMO-Lab07-runtime/local
```

Тест поднимает локальный HTTP-сервер MLflow с SQLite, регистрирует обе модели, проверяет `champion` 1 → 2 → 1 и ответы FastAPI при повторной загрузке модели. Это не кластерный прогон.

Для исходного образа v3.0: `python baseline/train.py training/data/titanic_train.csv`, затем `docker build -t inference-api:v3.0 baseline`.

## Кластерный прогон

Нужен готовый кластер и класс хранилища по умолчанию. Пример ниже использует контекст `minikube`. Начинать следует с нового учебного namespace, чтобы номера версий были 1 и 2; не удаляйте чужие ресурсы или существующий PVC.

```powershell
kubectl --context minikube apply -f k8s/namespace.yaml
kubectl --context minikube apply -f k8s/mlflow
kubectl --context minikube -n ml-registry-student01 rollout status deploy/mlflow
kubectl --context minikube -n ml-registry-student01 port-forward --address 127.0.0.1 svc/mlflow 5000:5000
```

Оставьте port-forward запущенным и выполняйте дальнейшие команды из второго окна:

```powershell
$env:MLFLOW_TRACKING_URI = 'http://127.0.0.1:5000'
.\.venv\Scripts\python.exe training/train.py linear
.\.venv\Scripts\python.exe training/alias.py 1
docker build -t inference-api:v4.0 app
minikube image load inference-api:v4.0 --overwrite=true
kubectl --context minikube apply -f k8s/inference
kubectl --context minikube -n ml-registry-student01 rollout status deploy/inference-api
```

Для каждого замера поднимайте `kubectl --context minikube -n ml-registry-student01 port-forward --address 127.0.0.1 svc/inference-api 18087:80` и отправляйте один и тот же запрос из каталога lab07:

```powershell
curl.exe --fail-with-body -H 'Content-Type: application/json' --data-binary '@sample.json' http://127.0.0.1:18087/infer
```

Обучите Ridge командой `.\.venv\Scripts\python.exe training/train.py ridge`, назначьте `training/alias.py 2`, выполните `kubectl --context minikube -n ml-registry-student01 rollout restart deploy/inference-api` и дождитесь `rollout status`. Откройте port-forward заново и сохраните ответ. Затем аналогично верните `training/alias.py 1` и сохраните третий ответ. Не пересобирайте образ: должны меняться версия модели и прогноз, а идентификатор образа — оставаться прежним.

MLflow UI доступен на http://127.0.0.1:5000. Список скриншотов для сдачи — в [отчёте](REPORT.md).

Если официальный образ MLflow медленно скачивается, можно сначала собрать и загрузить `inference-api:v4.0` в Minikube, затем применить `kubectl --context minikube apply -k k8s/local-mlflow` вместо `apply -f k8s/mlflow`. Контейнер сервера использует тот же локальный образ с установленным MLflow 3.14.0, но запускает команду `mlflow server`. PVC, SQLite, сервис и доступ к UI остаются прежними.
