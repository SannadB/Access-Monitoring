import os
import pickle
import cv2
import numpy as np
from tqdm import tqdm
from insightface.app import FaceAnalysis  # type: ignore

# Initialize the FaceAnalysis app
app = FaceAnalysis(providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))

def preprocess_image(image_path):
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image

def get_faces_and_embeddings(image):
    faces = app.get(image)
    embeddings = [face.embedding for face in faces]
    return faces, embeddings

def save_embeddings_from_dataset(dataset_path):
    embeddings_dict = {}
    
    # Count total number of files to display progress
    total_files = sum([len(files) for r, d, files in os.walk(dataset_path)])
    
    # tqdm for progress bar
    with tqdm(total=total_files, desc="Processing Images") as pbar:
        # Iterate over each person's folder
        for person_folder in os.listdir(dataset_path):
            person_folder_path = os.path.join(dataset_path, person_folder)
            
            if os.path.isdir(person_folder_path):
                # Initialize an empty list for storing embeddings for this person
                embeddings_list = []
                
                # Iterate over each image inside the person's folder
                for filename in os.listdir(person_folder_path):
                    if filename.endswith('.jpg') or filename.endswith('.png'):
                        image_path = os.path.join(person_folder_path, filename)
                        image = preprocess_image(image_path)
                        faces, embs = get_faces_and_embeddings(image)
                        
                        # Ensure embeddings are present
                        if embs:
                            embeddings_list.extend(embs)
                        
                        # Update progress bar
                        pbar.update(1)
                
                # Use folder name (person's folder) as the person's identifier (e.g., '12303 Shehzad')
                if embeddings_list:
                    embeddings_dict[person_folder] = embeddings_list
    
    # Save embeddings to a file
    with open('embed.pkl', 'wb') as f:
        pickle.dump(embeddings_dict, f)

    print(f"Embeddings saved successfully to '.pkl'. Total images processed: {total_files}")

# Path to your Dataset folder
dataset_folder = "./Database/Images"
save_embeddings_from_dataset(dataset_folder)
