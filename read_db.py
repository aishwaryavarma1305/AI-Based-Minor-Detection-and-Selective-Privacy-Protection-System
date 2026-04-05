import sqlite3
import json

conn = sqlite3.connect('instance/site.db')
cursor = conn.cursor()

# Find the image ID first
cursor.execute("SELECT id, filename FROM image WHERE filename LIKE '%depositphotos_51818167%'")
img = cursor.fetchone()
if img:
    img_id, filename = img
    print(f"Image ID: {img_id}, Filename: {filename}")
    
    # Get faces
    cursor.execute("SELECT id, age_class, confidence, bounding_box FROM face WHERE image_id = ?", (img_id,))
    faces = cursor.fetchall()
    print(f"Detected {len(faces)} faces:")
    for f in faces:
        print(f"  Face {f[0]}: {f[1]} (Confidence: {f[2]:.4f}) Box: {f[3]}")
else:
    print("Image not found in DB")

conn.close()
