import face_recognition

def load_face_encoding(image_path):
    image = face_recognition.load_image_file(image_path)
    face_locations = face_recognition.face_locations(image)
    if not face_locations:
        print(f"No face found in {image_path}")
        return None
    return face_recognition.face_encodings(image)[0]

def compare_faces(known_encoding, unknown_encoding):
    results = face_recognition.compare_faces([known_encoding], unknown_encoding)
    return results[0]
