import os
import torch
import pandas as pd
from PIL import Image
import torch.nn.functional as F
import torchvision.transforms as T

# Import your trained model architecture
from model import VPRModel

def run_vpr_inference(query_image_path, csv_file="dataset.csv", img_dir="processed_images"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running evaluation on: {device}")

    # 1. Initialize and load your custom trained model weights
    model = VPRModel(descriptor_dim=1024).to(device)
    model.load_state_dict(torch.load("custom_gsv_model.pth", map_location=device))
    model.eval() # Set to evaluation mode (turns off dropout/batchnorm updates)

    # 2. Standard image pre-processing (must match training dimensions)
    preprocess = T.Compose([
        T.Resize((320, 320)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Load and transform your unknown query image
    if not os.path.exists(query_image_path):
        print(f"Error: Query image not found at {query_image_path}")
        return
        
    query_img = Image.open(query_image_path).convert('RGB')
    query_tensor = preprocess(query_img).unsqueeze(0).to(device) # Add batch dimension

    # 3. Extract the feature descriptor for the query image
    with torch.no_grad():
        query_descriptor = model(query_tensor) # Shape: [1, 1024]

    # 4. Build a reference database descriptor map from your known training images
    print("Building reference descriptor database...")
    df = pd.read_csv(csv_file)
    # Focus on using the reference frames available from your processed dataset split
    ref_df = df[df['split'] == 'train'].reset_index(drop=True)

    ref_descriptors = []
    ref_labels = []
    
    # Map back numerical IDs to the actual class names (class1, class2, etc.)
    # We figure this out directly from the image paths in your csv
    class_name_mapping = {}

    for _, row in ref_df.iterrows():
        img_path = os.path.join(img_dir, row['image_path'])
        label_id = int(row['place_id'])
        
        # Extract folder name (e.g., 'class1') from path structure
        path_parts = row['image_path'].split('/')
        class_name = path_parts[1] if len(path_parts) > 1 else f"Location {label_id}"
        class_name_mapping[label_id] = class_name

        if os.path.exists(img_path):
            img = Image.open(img_path).convert('RGB')
            tensor = preprocess(img).unsqueeze(0).to(device)
            with torch.no_grad():
                desc = model(tensor)
            ref_descriptors.append(desc)
            ref_labels.append(label_id)

    if len(ref_descriptors) == 0:
        print("Error: Reference database could not be built. Check processed_images path.")
        return

    # Stack references into matrix: [Num_References, 1024]
    ref_descriptors = torch.cat(ref_descriptors, dim=0)
    ref_labels = torch.tensor(ref_labels, dtype=torch.long).to(device)

    # 5. Calculate similarities using matrix multiplication (Cosine Similarity)
    # Formulated as: Query [1, 1024] x Transposed Reference Matrix [1024, Num_References]
    similarities = torch.matmul(query_descriptor, ref_descriptors.t()).squeeze(0)

    # Find the single highest match index
    max_sim_idx = torch.argmax(similarities).item()
    best_match_label_id = ref_labels[max_sim_idx].item()
    best_match_class = class_name_mapping.get(best_match_label_id, f"ID: {best_match_label_id}")
    confidence = similarities[max_sim_idx].item()

    print("\n" + "="*40)
    print(f"🎯 VPR MATCH RESULT")
    print(f"Query Image: {os.path.basename(query_image_path)}")
    print(f"Predicted Location: {best_match_class}")
    print(f"Match Confidence Score: {confidence:.4f} (Max possible: 1.000)")
    print("="*40)

if __name__ == "__main__":
    # Put an image path here to test it out!
    # For testing, you can pass one of the images sitting inside 'processed_images/val/'
    sample_query = "processed_images/val/class3/IMG_20260513_151109.jpg"
    
    # Adjust this path below to whatever image file you want to feed your network
    run_vpr_inference(query_image_path=sample_query)