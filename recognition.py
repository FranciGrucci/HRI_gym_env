# recognition.py - riconoscimento live InsightFace
import cv2
import json, os
import numpy as np
import insightface

DB_FILE = "users.json"
THRESHOLD = 0.4  # distanza massima per considerare un match

# inizializza modello InsightFace
model = insightface.app.FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
model.prepare(ctx_id=0, det_size=(640, 640))

def load_db():
    if os.path.exists(DB_FILE):
        return json.load(open(DB_FILE))
    return []

def match_embedding(embedding, db):
    best = None
    best_dist = float("inf")
    for p in db:
        dist = np.linalg.norm(np.array(p["embedding"]) - embedding)
        if dist < best_dist:
            best_dist = dist
            best = p
    if best_dist < THRESHOLD:
        return best, best_dist
    return None, best_dist

def main():
    cam = cv2.VideoCapture(0)
    db = load_db()
    print("Premi 'q' per uscire.")
    while True:
        ret, frame = cam.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = model.get(rgb)
        print("Numero volti rilevati:", len(faces))
        if faces:
            embedding = faces[0].embedding
            profile, dist = match_embedding(embedding, db)
            if profile:
                text = f"Ciao, {profile['name']} (dist={dist:.2f})"
                color = (0,255,0)
            else:
                text = "Utente non riconosciuto"
                color = (0,0,255)
            cv2.putText(frame, text, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.imshow("Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
