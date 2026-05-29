import os
import shutil

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
base_path = os.path.join(BASE_DIR, 'data')
output_path = os.path.join(BASE_DIR, 'bone_tumor_fused_data')

# Create directories for fused classes (benign, healthy, malignant)
fused_classes = ['benign', 'healthy', 'malignant']
for class_name in fused_classes:
    os.makedirs(os.path.join(output_path, 'train', class_name), exist_ok=True)
    os.makedirs(os.path.join(output_path, 'test', class_name), exist_ok=True)
    os.makedirs(os.path.join(output_path, 'valid', class_name), exist_ok=True)

# Map original classes to fused classes
class_mapping = {
    'BENIGN-aneurysmalbonecyst': 'benign',
    'BENIGN-chondroblastoma': 'benign',
    'BENIGN-enchondroma': 'benign',
    'BENIGN-fibrousdysplasia': 'benign',
    'BENIGN-giantcelltumor': 'benign',
    'BENIGN-hemangioma': 'benign',
    'BENIGN-nonossifyingfibroma': 'benign',
    'BENIGN-pagetsdisease': 'benign',
    'BENIGN-unicameralbonecyst': 'benign',
    'HEALTHY-bonecompact': 'healthy',
    'MALIGNANT-adamantinoma': 'malignant',
    'MALIGNANT-chondrosarcoma': 'malignant',
    'MALIGNANT-chordoma': 'malignant',
    'MALIGNANT-ewingsarcoma': 'malignant',
    'MALIGNANT-multiplemyeloma': 'malignant',
    'MALIGNANT-osteosarcoma': 'malignant'
}

# Copy files to new directories based on mapping
for split in ['train', 'test', 'valid']:
    for original_class, fused_class in class_mapping.items():
        source_dir = os.path.join(base_path, split, original_class)
        destination_dir = os.path.join(output_path, split, fused_class)
        for file_name in os.listdir(source_dir):
            shutil.copy(os.path.join(source_dir, file_name), os.path.join(destination_dir, file_name))

print("Dataset creation completed.")

