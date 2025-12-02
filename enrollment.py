# enrollment.py - InsightFace versione macOS
import cv2
import json, os, numpy as np
from datetime import datetime
import insightface

DB_FILE = "users.json"
CAPTURE_FRAMES = 15  # numero di frame da catturare

# inizializza modello InsightFace
model = insightface.app.FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
model.prepare(ctx_id=0, det_size=(640, 640))

def capture_frames(n=CAPTURE_FRAMES):
    cam = cv2.VideoCapture(0)
    frames = []
    print("Posizionati davanti alla camera. Premi 'q' per interrompere.")
    while len(frames) < n:
        ret, frame = cam.read()
        if not ret:
            print("Errore: impossibile leggere dalla webcam.")
            break
        cv2.imshow("Enrollment", frame)
        key = cv2.waitKey(700)
        frames.append(frame.copy())
        if key & 0xFF == ord('q'):
            break
    cam.release()
    cv2.destroyAllWindows()
    return frames

def get_embeddings_from_frames(frames):
    embeddings = []
    for f in frames:
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        faces = model.get(rgb)
        if faces:
            embeddings.append(faces[0].embedding)
    return embeddings

def load_db():
    if os.path.exists(DB_FILE):
        try:
            return json.load(open(DB_FILE, "r"))
        except:
            return []
    return []

def save_db(db):
    json.dump(db, open(DB_FILE, "w"), indent=2)

def enroll(name, level="beginner"):
    frames = capture_frames()
    if not frames:
        print("Nessun frame acquisito.")
        return
    embeddings = get_embeddings_from_frames(frames)
    if not embeddings:
        print("Nessun volto rilevato nei frame. Riprova.")
        return
    # media embedding
    avg_embedding = np.mean(np.stack(embeddings), axis=0)
    db = load_db()
    profile = {
        "id": (max([p.get("id",0) for p in db]) + 1) if db else 1,
        "name": name,
        "level": level,
        "embedding": avg_embedding.tolist(),
        "created": str(datetime.now()),
        "meta": {"n_frames": len(frames), "n_embeddings": len(embeddings)}
    }
    db.append(profile)
    save_db(db)
    print(f"Utente '{name}' registrato con {len(embeddings)} embeddings.")

if __name__ == "__main__":
    nome = input("Nome utente da registrare: ").strip()
    livello = input("Livello (beginner/intermediate/advanced) [beginner]: ").strip() or "beginner"
    enroll(nome, livello)
