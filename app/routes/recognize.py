# app/routes/detect.py
from fastapi import APIRouter, UploadFile, File
from app.utils.preprocess import read_imagefile
from app.models.detector import mtcnn
from app.models.facenet import resnet
from app.utils.embeddings import load_all_embeddings
from app.utils.match import match_embedding

import torch
from torchvision import transforms as T
from PIL import Image
import numpy as np
import cv2
import uuid
import os

router = APIRouter(prefix="/detect", tags=["detect"])

tf = T.Compose([
    T.ToTensor(),
    T.Resize((160, 160))
])

@router.post("")
async def detect_face(file: UploadFile = File(...)):
    content = await file.read()

    # read_imagefile returns a PIL Image (RGB). Convert to numpy (RGB) for cv2 usage.
    img_pil = read_imagefile(content)
    img = np.array(img_pil).copy()   # numpy RGB (writable for cv2)

    # --- Detect boxes ---
    boxes, _ = mtcnn.detect(img)
    if boxes is None or len(boxes) == 0:
        return {
            "faces": 0,
            "boxes": [],
            "names": [],
            "result_image": "/static/no_face.png"
        }

    # --- Extract face crops ---
    faces = mtcnn.extract(img, boxes, save_path=None)

    # --- Load DB embeddings ---
    db_embs, db_names, _ = load_all_embeddings()

    names = []

    for face in faces:
        # face may be torch.Tensor, numpy array, or PIL
        if isinstance(face, torch.Tensor):
            face = face.permute(1, 2, 0).cpu().numpy()
        if isinstance(face, Image.Image):
            face = np.array(face)

        # convert to uint8 in range [0..255]
        face = (face * 255).astype("uint8") if face.max() <= 1.0 else face.astype("uint8")

        face_pil = Image.fromarray(face)
        tensor = tf(face_pil).unsqueeze(0).to(getattr(resnet, "device", "cpu"))

        with torch.no_grad():
            emb = resnet(tensor).cpu().numpy().squeeze(0)

        name, score, idx = match_embedding(emb, db_embs, db_names)
        names.append(name or "Unknown")

    # ------------------------
    # DRAW BOXES ON IMAGE (img currently RGB numpy)
    # ------------------------
    annotated = img.copy()  # RGB numpy
    for (box, name) in zip(boxes, names):
        x1, y1, x2, y2 = map(int, box)
        # OpenCV expects BGR for colors but we draw on RGB then convert when saving
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(annotated, name, (x1, max(y1 - 10, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

    # Convert RGB → BGR for OpenCV saving
    annotated_bgr = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)

    # Ensure folder exists
    os.makedirs("static/results", exist_ok=True)

    # Unique file name
    filename = f"{uuid.uuid4().hex}.jpg"
    out_path = os.path.join("static", "results", filename)

    cv2.imwrite(out_path, annotated_bgr)

    # URL to send to browser
    result_url = f"/static/results/{filename}"

    return {
        "faces": len(names),
        "boxes": boxes.tolist(),
        "names": names,
        "result_image": result_url
    }
