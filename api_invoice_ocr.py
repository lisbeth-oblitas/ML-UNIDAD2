from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import cv2
import numpy as np
import easyocr
from datetime import datetime
import os

# Inicializar FastAPI
app = FastAPI(
    title="API de OCR para Facturas",
    description="API que detecta campos en facturas y extrae texto con OCR",
    version="1.0.0"
)

# Configurar CORS para permitir peticiones desde cualquier origen
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Variables globales para los modelos
model = None
reader = None

def load_models():
    """Cargar modelos YOLO y EasyOCR"""
    global model, reader
    
    print("🤖 Cargando modelo YOLO...")
    model_path = "runs/facturas_scratch23/weights/best.pt"
    
    if not os.path.exists(model_path):
        raise Exception(f"No se encontró el modelo: {model_path}")
    
    model = YOLO(model_path)
    print(f"✅ Modelo YOLO cargado")
    
    print("📖 Inicializando EasyOCR...")
    try:
        reader = easyocr.Reader(['es', 'en'], gpu=True)
        print("✅ EasyOCR listo (GPU)")
    except:
        reader = easyocr.Reader(['es', 'en'], gpu=False)
        print("✅ EasyOCR listo (CPU)")

# Cargar modelos al inicio
@app.on_event("startup")
async def startup_event():
    load_models()

def process_detections(image, detections, model, reader):
    """Procesar detecciones y extraer texto con OCR"""
    if detections is None or len(detections) == 0:
        return []
    
    results = []
    
    # Procesar cada detección
    for i, box in enumerate(detections, 1):
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        class_name = model.names[class_id]
        
        # Obtener coordenadas del bounding box
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        
        # Añadir un pequeño margen
        margin = 5
        x1 = max(0, x1 - margin)
        y1 = max(0, y1 - margin)
        x2 = min(image.shape[1], x2 + margin)
        y2 = min(image.shape[0], y2 + margin)
        
        # Recortar la detección de la imagen original
        crop = image[y1:y2, x1:x2]
        
        # Realizar OCR en el recorte
        extracted_text = ""
        ocr_confidence = 0.0
        
        try:
            ocr_result = reader.readtext(crop, detail=1, paragraph=False)
            
            if ocr_result:
                # Combinar todo el texto extraído
                texts = [text for (bbox, text, conf) in ocr_result]
                extracted_text = ' '.join(texts).strip()
                
                # Calcular confianza promedio
                confidences = [conf for (bbox, text, conf) in ocr_result]
                ocr_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        except Exception as e:
            extracted_text = f"Error en OCR: {str(e)}"
            ocr_confidence = 0.0
        
        # Agregar resultado
        detection_result = {
            "deteccion_id": i,
            "clase": class_name,
            "confianza_deteccion": round(confidence, 4),
            "texto_extraido": extracted_text,
            "confianza_ocr": round(ocr_confidence, 4),
            "coordenadas": {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2
            }
        }
        
        results.append(detection_result)
    
    return results

@app.get("/")
async def root():
    """Endpoint raíz con información de la API"""
    return {
        "mensaje": "API de OCR para Facturas",
        "version": "1.0.0",
        "endpoints": {
            "POST /extract": "Subir imagen y extraer texto",
            "GET /health": "Verificar estado de la API",
            "GET /classes": "Obtener clases detectables"
        }
    }

@app.get("/health")
async def health_check():
    """Verificar el estado de la API"""
    return {
        "status": "ok",
        "yolo_cargado": model is not None,
        "easyocr_cargado": reader is not None
    }

@app.get("/classes")
async def get_classes():
    """Obtener las clases que el modelo puede detectar"""
    if model is None:
        raise HTTPException(status_code=503, detail="Modelo no cargado")
    
    return {
        "clases": list(model.names.values())
    }

@app.post("/extract")
async def extract_text(file: UploadFile = File(...)):
    """
    Endpoint principal: subir imagen y extraer texto de cada detección
    
    Parámetros:
    - file: Imagen de factura (JPG, PNG, etc.)
    
    Retorna:
    - JSON con todas las detecciones y texto extraído
    """
    
    # Verificar que los modelos estén cargados
    if model is None or reader is None:
        raise HTTPException(status_code=503, detail="Modelos no cargados")
    
    # Verificar tipo de archivo
    if not file.content_type.startswith('image/'):
        raise HTTPException(
            status_code=400, 
            detail="El archivo debe ser una imagen (JPG, PNG, etc.)"
        )
    
    try:
        # Leer la imagen
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise HTTPException(status_code=400, detail="No se pudo decodificar la imagen")
        
        # Obtener información de la imagen
        height, width = image.shape[:2]
        
        # Realizar detección con YOLO
        results = model(image, conf=0.25, verbose=False)
        detections = results[0].boxes
        
        # Procesar detecciones y extraer texto
        detection_results = process_detections(image, detections, model, reader)
        
        # Preparar respuesta
        response = {
            "status": "success",
            "timestamp": datetime.now().isoformat(),
            "imagen": {
                "nombre": file.filename,
                "ancho": width,
                "alto": height,
                "tamaño_bytes": len(contents)
            },
            "total_detecciones": len(detection_results),
            "detecciones": detection_results
        }
        
        return JSONResponse(content=response)
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al procesar la imagen: {str(e)}")

@app.post("/extract-simple")
async def extract_text_simple(file: UploadFile = File(...)):
    """
    Endpoint simplificado: retorna solo clase y texto de cada detección
    
    Parámetros:
    - file: Imagen de factura
    
    Retorna:
    - Lista simple con clase y texto extraído
    """
    
    if model is None or reader is None:
        raise HTTPException(status_code=503, detail="Modelos no cargados")
    
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen")
    
    try:
        # Leer la imagen
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise HTTPException(status_code=400, detail="No se pudo decodificar la imagen")
        
        # Realizar detección
        results = model(image, conf=0.25, verbose=False)
        detections = results[0].boxes
        
        # Procesar detecciones
        detection_results = process_detections(image, detections, model, reader)
        
        # Formato simplificado
        simple_results = [
            {
                "clase": det["clase"],
                "texto": det["texto_extraido"]
            }
            for det in detection_results
        ]
        
        return {
            "total": len(simple_results),
            "resultados": simple_results
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    print("=" * 60)
    print("   🚀 Iniciando API de OCR para Facturas")
    print("=" * 60)
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
