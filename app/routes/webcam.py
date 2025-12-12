import base64
import torch
import cv2
from fastapi import APIRouter, Form
from PIL import Image
from torchvision import transforms as T

from app.utils.preprocess import read_imagefile
from app.models.detector import mtcnn
from app.models.facenet import resnet
from app.utils.embeddings import load_all_embeddings
from app.utils.match import match_embedding

router = APIRouter(prefix="/webcam", tags=["webcam"])

tf = T.Compose([
    T.ToTensor(),
    T.Resize((160, 160))
])

@router.post("")
async def process_webcam(frame_base64: str = Form(...)):

    if "," in frame_base64:
        frame_base64 = frame_base64.split(",", 1)[1]

    img_bytes = base64.b64decode(frame_base64)
    img = read_imagefile(img_bytes)

    boxes, _ = mtcnn.detect(img)
    if boxes is None:
        return {"faces": 0, "boxes": [], "names": []}

    faces = mtcnn.extract(img, boxes, save_path=None)

    db_embs, db_names, _ = load_all_embeddings()
    names = []

    for face in faces:
        if isinstance(face, torch.Tensor):
            face = face.permute(1, 2, 0).cpu().numpy()

        face = (face * 255).astype("uint8") if face.max() <= 1 else face.astype("uint8")

        face_pil = Image.fromarray(face)
        tensor = tf(face_pil).unsqueeze(0)

        with torch.no_grad():
            emb = resnet(tensor).cpu().numpy().squeeze(0)

        name, score, idx = match_embedding(emb, db_embs, db_names)
        names.append(name or "Unknown")

    return {
        "faces": len(names),
        "boxes": boxes.tolist(),
        "names": names
    }
