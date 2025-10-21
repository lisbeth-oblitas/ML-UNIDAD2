from ultralytics import YOLO
import cv2, os, time
from pathlib import Path

MODEL = "runs/facturas_scratch/weights/best.pt"
OUT = "crops"

def detect_and_crop(image_path):
    Path(OUT).mkdir(parents=True, exist_ok=True)
    model = YOLO(MODEL)
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(image_path)

    results = model(image_path, conf=0.25)
    ts = int(time.time())
    crops = []

    for r in results:
        for b in r.boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            cls = int(b.cls[0])
            name = model.names[cls]
            crop = img[y1:y2, x1:x2]
            fname = f"{ts}_{name}.jpg"
            fpath = os.path.join(OUT, fname)
            cv2.imwrite(fpath, crop)
            crops.append((name, fpath))

    annotated = results[0].plot()
    cv2.imwrite(os.path.join(OUT, f"{ts}_annotated.jpg"), annotated)
    return crops

if __name__ == "__main__":
    # Pon una factura de prueba en ML\examen\Factura.jpg
    recs = detect_and_crop("Factura.jpg")
    print("Recortes guardados:", recs)
