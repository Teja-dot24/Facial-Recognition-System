import os
import face_recognition

def load_known_faces(directory='known_faces'):
    encodings = []
    names = []
    for filename in os.listdir(directory):
        if filename.lower().endswith((".jpg", ".png")):
            path = os.path.join(directory, filename)
            image = face_recognition.load_image_file(path)
            encoding = face_recognition.face_encodings(image)
            if encoding:
                encodings.append(encoding[0])
                names.append(os.path.splitext(filename)[0])
    return encodings, names
