import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Define data directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
test_dir = os.path.join(BASE_DIR, 'bone_tumor_fused_data', 'test')

# Set parameters
batch_size = 32
img_size = (150, 150)

# Rescaling for the random set
test_datagen = ImageDataGenerator(rescale=1./255)

# Load the random data
test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False  # To keep track of filenames and true labels
)

# Load the trained DenseNet121 model
model = load_model('3_densenet.h5')

# Evaluate the model on the random set
predictions = model.predict(test_generator)
predicted_classes = np.argmax(predictions, axis=1)
true_classes = test_generator.classes
class_labels = list(test_generator.class_indices.keys())

# Generate confusion matrix
conf_matrix = confusion_matrix(true_classes, predicted_classes)

# Display confusion matrix as a blue heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=class_labels, yticklabels=class_labels)
plt.title('DenseNet121 Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.savefig('3_densenet_confusion_matrix.png', bbox_inches='tight')
plt.show()

# Display classification report
print("DenseNet121 Classification Report:\n", classification_report(true_classes, predicted_classes, target_names=class_labels))



