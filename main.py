from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image
from ultralytics import YOLO

app= FastAPI(title="Bird API")
model = YOLO("yolov8n.pt")

@app.post("/api/v1/detect")

def detect(file: UploadFile = File(...)):
    if file.content_type not in ("image/png", "image/jpeg"):
        raise HTTPException(status_code=400, detail="The image format is not valid")

    try:
        image = Image.open(file.file).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400,detail="The image is not valid")

    result = model(image)
    detections = []

    for box in result[0].boxes:
        x1,y1,x2,y2 = box.xyxy[0].tolist()
        detections.append({
            "class_name": model.names[int(box.cls[0])],
            "confidence": round(float(box.conf[0]), 3),
            "bbox": {
                "x1": round(x1), "y1": round(y1),
                "x2": round(x2), "y2": round(y2),
            },
        })

    return {
        "filename": file.filename,
        "count": len(detections),
        "detections": detections,
    }
