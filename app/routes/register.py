from fastapi import APIRouter, UploadFile, File, Form, HTTPException
import base64
import torch
from torchvision import transforms as T
from PIL import Image

from app.models.detector import mtcnn
from app.models.facenet import resnet
from app.utils.preprocess import read_imagefile
from app.utils.embeddings import save_embedding

router = APIRouter(prefix="/register", tags=["register"])

tf = T.Compose([
    T.ToTensor(),
    T.Resize((160, 160))
])

@router.post("")
async def register_upload(name: str = Form(...), file: UploadFile = File(...)):
    content = await file.read()
    img = read_imagefile(content)

    boxes, _ = mtcnn.detect(img)
    if boxes is None:
        raise HTTPException(400, "No face detected")

    face = mtcnn.extract(img, boxes, save_path=None)[0]

    if isinstance(face, torch.Tensor):
        face = face.permute(1, 2, 0).cpu().numpy()

    face = (face * 255).astype("uint8") if face.max() <= 1 else face.astype("uint8")

    face_pil = Image.fromarray(face)
    tensor = tf(face_pil).unsqueeze(0)

    with torch.no_grad():
        emb = resnet(tensor).cpu().numpy().squeeze(0)

    save_embedding(name, emb)

    return {"ok": True, "message": f"{name} registered"}


@router.post("/webcam")
async def register_webcam(name: str = Form(...), frame_base64: str = Form(...)):
    if "," in frame_base64:
        frame_base64 = frame_base64.split(",", 1)[1]

    img_bytes = base64.b64decode(frame_base64)
    img = read_imagefile(img_bytes)

    boxes, _ = mtcnn.detect(img)
    if boxes is None:
        raise HTTPException(400, "No face detected")

    face = mtcnn.extract(img, boxes, save_path=None)[0]

    if isinstance(face, torch.Tensor):
        face = face.permute(1, 2, 0).cpu().numpy()

    face = (face * 255).astype("uint8") if face.max() <= 1 else face.astype("uint8")

    face_pil = Image.fromarray(face)
    tensor = tf(face_pil).unsqueeze(0)

    with torch.no_grad():
        emb = resnet(tensor).cpu().numpy().squeeze(0)

    save_embedding(name, emb)

    return {"ok": True, "message": f"{name} registered from webcam"}
