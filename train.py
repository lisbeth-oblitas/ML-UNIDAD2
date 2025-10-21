from ultralytics import YOLO
from pathlib import Path

def main():
    ROOT = Path(__file__).resolve().parent
    data_path = str(ROOT / "data.yaml")  # ruta ABSOLUTA

    # ENTRENAR DESDE CERO: arquitectura .yaml (NO .pt)
    model = YOLO("yolov8n.yaml")  # o "yolo11n.yaml" si lo tienes

    model.train(
        data=data_path,
        epochs=50,
        imgsz=640,
        batch=8,             # baja a 4 o 2 si falta RAM
        optimizer="AdamW",
        lr0=0.002,
        patience=50,
        cos_lr=True,
        device="cpu",        # CPU (tu Torch es +cpu)
        project="runs",
        name="facturas_scratch2",
        verbose=True,
        pretrained=False      # 👈 fuerza RANDOM INIT (scratch)
    )

if __name__ == "__main__":
    main()
