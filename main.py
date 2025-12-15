from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import base64
import cv2
import numpy as np
import pickle
import os
from insightface.app import FaceAnalysis
from typing import Dict

app = FastAPI()

# -------------------------------------------------
# CONFIG
# -------------------------------------------------
DB_FILE = "face_db.pkl"
SIMILARITY_THRESHOLD = 0.6

# -------------------------------------------------
# LOAD INSIGHTFACE MODEL
# -------------------------------------------------
face_app = FaceAnalysis(name="buffalo_l")
face_app.prepare(ctx_id=0, det_size=(640, 640))

# -------------------------------------------------
# LOAD / INIT FACE DATABASE
# -------------------------------------------------
def load_db() -> Dict[str, list]:
    if os.path.exists(DB_FILE):
        try:
            with open(DB_FILE, "rb") as f:
                return pickle.load(f)
        except Exception:
            return {}
    return {}

def save_db(db: Dict[str, list]):
    with open(DB_FILE, "wb") as f:
        pickle.dump(db, f)

face_db: Dict[str, list] = load_db()

# -------------------------------------------------
# REQUEST MODELS
# -------------------------------------------------
class ImageRequest(BaseModel):
    image_base64: str

# -------------------------------------------------
# HELPERS
# -------------------------------------------------
def decode_image(base64_str: str):
    try:
        img_bytes = base64.b64decode(base64_str)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError()
        return img
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image data")

def get_single_face(img):
    faces = face_app.get(img)
    if len(faces) == 0:
        raise HTTPException(status_code=400, detail="No face detected")
    return faces[0]

# -------------------------------------------------
# REGISTER FACE (CREATE)
# -------------------------------------------------
@app.post("/register")
def register_face(reg_no: str, data: ImageRequest):
    img = decode_image(data.image_base64)
    face = get_single_face(img)

    face_db[reg_no] = face.embedding.tolist()
    save_db(face_db)

    return {"success": True, "registration": reg_no}

# -------------------------------------------------
# UPDATE FACE (OVERRIDE)
# -------------------------------------------------
@app.post("/update_face")
def update_face(reg_no: str, data: ImageRequest):
    img = decode_image(data.image_base64)
    face = get_single_face(img)

    face_db[reg_no] = face.embedding.tolist()
    save_db(face_db)

    return {"success": True, "registration": reg_no}

# -------------------------------------------------
# DELETE FACE (CRITICAL FIX)
# -------------------------------------------------
@app.post("/delete")
def delete_face(reg_no: str):
    if reg_no in face_db:
        del face_db[reg_no]
        save_db(face_db)
        return {"success": True}

    return {"success": False, "message": "Registration not found"}

# -------------------------------------------------
# RESET FACE DB (ADMIN / DEBUG)
# -------------------------------------------------
@app.post("/reset")
def reset_db():
    face_db.clear()
    save_db(face_db)
    return {"success": True, "message": "Face DB reset"}

# -------------------------------------------------
# RECOGNIZE FACE
# -------------------------------------------------
@app.post("/recognize")
def recognize_face(data: ImageRequest):
    img = decode_image(data.image_base64)
    face = get_single_face(img)

    emb = face.embedding
    bbox = face.bbox.astype(int).tolist()  # [x1,y1,x2,y2]

    best_score = 0.0
    best_reg = None

    for reg_no, db_emb in face_db.items():
        db_emb = np.array(db_emb)
        sim = np.dot(emb, db_emb) / (np.linalg.norm(emb) * np.linalg.norm(db_emb))
        if sim > best_score:
            best_score = sim
            best_reg = reg_no

    if best_reg and best_score >= SIMILARITY_THRESHOLD:
        return {
            "match": True,
            "registration": best_reg,
            "score": float(best_score),
            "bbox": bbox
        }

    return {
        "match": False,
        "bbox": bbox
    }
