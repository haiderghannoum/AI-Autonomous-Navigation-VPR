
import os
import torch
import numpy as np
import pandas as pd
from PIL import Image
import torchvision.transforms as T

# Import your trained model architecture
from model import VPRFeatureExtractor



def evaluate_vpr_system(csv_file="dataset.csv", img_dir="processed_images", model_path="vpr_triplet_gradacc.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running formal evaluation metrics on: {device}")
    #fixing name mismatch
    
    # 1. Initialize and load model weights
    if not os.path.exists(model_path):
        print(f"Error: checkpoint not found at {model_path}")
        return
    model = VPRFeatureExtractor(embedding_dim=128).to(device)
    # Load raw state dict
    state_dict = torch.load("vpr_triplet_gradacc.pth", map_location=device)

    # Clean key names if loaded from VPRHybridModel
    new_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith("feature_extractor."):
            # Strip 'feature_extractor.' prefix
            new_key = key.replace("feature_extractor.", "")
            new_state_dict[new_key] = value
        elif key.startswith("classifier."):
            # Skip classification head weights during place feature evaluation
            continue
        else:
            new_state_dict[key] = value

    # Load cleaned dictionary
    model.load_state_dict(new_state_dict)
    model.eval()

    # 2. Match standard training preprocessing
    preprocess = T.Compose([
        T.Resize((320, 320)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Read tracking dataframe
    df = pd.read_csv(csv_file)
    
    # Standardize slash symbols to match the host OS run
    df['image_path'] = df['image_path'].apply(lambda x: x.replace('/', os.sep).replace('\\', os.sep))
    
    train_df = df[df['split'] == 'train'].reset_index(drop=True)
    val_df = df[df['split'] == 'val'].reset_index(drop=True)

    print(f"DEBUG: Found {len(train_df)} training rows and {len(val_df)} validation rows in CSV.")

    if len(train_df) == 0 or len(val_df) == 0:
        print("Error: Train or Val split missing from dataset.csv.")
        return

    # Build Class Index Mapping to track physical names
    unique_labels = sorted(df['place_id'].unique())
    num_classes = len(unique_labels)
    
    # Map to pull folder names dynamically using cross-platform parsing
    class_name_mapping = {}
    for _, row in df.iterrows():
        parts = row['image_path'].split(os.sep)
        if len(parts) >= 2:
            class_name_mapping[int(row['place_id'])] = parts[1] # Extracts 'class1', 'class2', etc.

    # 3. Step A: Build Stored Reference Database Vectors
    print(f"--> Extracting descriptors for Reference Database ({len(train_df)} images)...")
    ref_descriptors = []
    ref_labels = []

    with torch.no_grad():
        for _, row in train_df.iterrows():
            img_path = os.path.join(img_dir, row['image_path'])
            if os.path.exists(img_path):
                img = Image.open(img_path).convert('RGB')
                tensor = preprocess(img).unsqueeze(0).to(device)
                desc = model(tensor)
                ref_descriptors.append(desc)
                ref_labels.append(int(row['place_id']))

    if len(ref_descriptors) == 0:
        print(f"Error: No actual image files found in {img_dir}/train/.")
        return

    ref_descriptors = torch.cat(ref_descriptors, dim=0)
    ref_labels = torch.tensor(ref_labels, dtype=torch.long).to(device)

    # 4. Step B: Process Validation Queries
    print(f"--> Extracting descriptors for Validation Queries ({len(val_df)} images)...")
    val_descriptors = []
    val_true_labels = []

    with torch.no_grad():
        for _, row in val_df.iterrows():
            img_path = os.path.join(img_dir, row['image_path'])
            if os.path.exists(img_path):
                img = Image.open(img_path).convert('RGB')
                tensor = preprocess(img).unsqueeze(0).to(device)
                desc = model(tensor)
                val_descriptors.append(desc)
                val_true_labels.append(int(row['place_id']))

    val_descriptors = torch.cat(val_descriptors, dim=0)

    # 5. Step C: Math Calculations (All-to-All Similarity Matrix)
    similarity_matrix = torch.matmul(val_descriptors, ref_descriptors.t())

    # 6. Step D: Calculate Recall@1 and Confusion Matrix
    correct_predictions = 0
    total_queries = len(val_true_labels)
    
    confusion_matrix = np.zeros((num_classes, num_classes), dtype=int)

    print("\nProcessing search matrix classifications...")
    for i in range(total_queries):
        true_class_id = val_true_labels[i]
        
        best_match_ref_idx = torch.argmax(similarity_matrix[i]).item()
        predicted_class_id = ref_labels[best_match_ref_idx].item()

        confusion_matrix[true_class_id][predicted_class_id] += 1

        if predicted_class_id == true_class_id:
            correct_predictions += 1

    # Final Metric Calculations
    recall_at_1 = (correct_predictions / total_queries) * 100

    # --- Print Performance Readout ---
    print("\n" + "="*50)
    print("🏆 VISUAL PLACE RECOGNITION GLOBAL PERFORMANCE")
    print("="*50)
    print(f"Total Validation Queries Processed : {total_queries}")
    print(f"Successful System Determinations   : {correct_predictions}")
    print(f"⭐ FINAL RECALL@1 ACCURACY         : {recall_at_1:.2f}%")
    print("="*50)

    # Display Text-Based Confusion Matrix
    print("\n%s" % "📊 CONFUSION MATRIX READOUT (Rows = True Class | Columns = Predicted Class)")
    header = "          " + "".join([f"{class_name_mapping.get(c, f'C{c}'):>10}" for c in unique_labels])
    print(header)
    print("-" * len(header))
    
    for r_idx in unique_labels:
        row_str = f"{class_name_mapping.get(r_idx, f'C{r_idx}'):<10}"
        for c_idx in unique_labels:
            row_str += f"{confusion_matrix[r_idx][c_idx]:>10}"
        print(row_str)
    print("="*50)

if __name__ == "__main__":
    evaluate_vpr_system()