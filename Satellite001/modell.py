import cv2
from ultralytics import YOLO

# Загрузка модели
model = YOLO(r"C:\Users\Админ\OneDrive\Рабочий стол\Amina\ultralytics\runs\detect\train\weights\best.pt")

# Открытие видеопотока с камеры или файла
cap = cv2.VideoCapture(r"C:\Users\Админ\OneDrive\Рабочий стол\study\YOLOv8\satellite1.v1i.yolov8\train\video\vidd.mp4")
# Проверка, удалось ли открыть видеопоток
if not cap.isOpened():
    print("Не удалось открыть видеопоток")
    exit()

# Цикл для обработки каждого кадра в реальном времени
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Обработка кадра с YOLOv8 и уменьшенным порогом уверенности
    results = model(frame, conf=0.30)

    # Отрисовка результатов (если есть детекции)
    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confidence = box.conf[0]
            label = result.names[int(box.cls[0])]

            # Отрисовываем границы и метку объекта
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f'{label} {confidence:.2f}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Отображение результата
    cv2.imshow('Real-time Detection', frame)

    # Выход по нажатию 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Освобождение ресурсов
cap.release()
cv2.destroyAllWindows()