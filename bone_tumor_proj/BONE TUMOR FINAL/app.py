import os
from functools import lru_cache

from flask import *
from werkzeug.utils import secure_filename


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, 'static', 'uploads')
CLASS_LABELS = {0: 'benign', 1: 'healthy', 2: 'malignant', 3: 'random scan'}
app = Flask(__name__)


@lru_cache(maxsize=1)
def load_prediction_models():
    from tensorflow.keras.applications import DenseNet121, VGG16
    from tensorflow.keras.layers import Dense, Dropout, Flatten, GlobalAveragePooling2D
    from tensorflow.keras.models import Sequential, load_model

    model_cnn = load_model(os.path.join(BASE_DIR, '1_cnn.h5'), compile=False)

    model_vgg = Sequential([
        VGG16(weights=None, include_top=False, input_shape=(150, 150, 3)),
        Flatten(),
        Dense(256, activation='relu'),
        Dropout(0.5),
        Dense(len(CLASS_LABELS), activation='softmax'),
    ])
    model_vgg.load_weights(os.path.join(BASE_DIR, '2_vgg.h5'))

    model_densenet = Sequential([
        DenseNet121(weights=None, include_top=False, input_shape=(150, 150, 3)),
        GlobalAveragePooling2D(),
        Dense(256, activation='tanh'),
        Dense(len(CLASS_LABELS), activation='softmax'),
    ])
    model_densenet.load_weights(os.path.join(BASE_DIR, '3_densenet.h5'))

    return model_cnn, model_vgg, model_densenet


def prediction_result(prediction):
    import numpy as np

    class_index = int(np.argmax(prediction))
    confidence = float(np.max(prediction)) * 100
    return CLASS_LABELS[class_index], round(confidence, 2)


def reliability_message(final_confidence, model_outputs):
    agreement_count = model_outputs.count(max(set(model_outputs), key=model_outputs.count))
    if final_confidence >= 95 and agreement_count == 3:
        return 'High reliability', agreement_count
    if final_confidence >= 85 and agreement_count >= 2:
        return 'Moderate reliability', agreement_count
    return 'Needs review', agreement_count


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/eda')
def eda():
    return render_template('eda.html')

@app.route('/detector')
def detector():
    return render_template('detector.html')

@app.route('/model_parameter')
def model_parameter():
    return render_template('model_parameter.html')


@app.route('/display/<filename>')
def display_image(filename):
    # print('display_image filename: ' + filename)
    return redirect(url_for('static', filename='uploads/' + filename))

@app.route('/submit_detector', methods=['POST'])
def choose_file():
    if request.method == 'POST':
        f = request.files['file']
        filename = secure_filename(f.filename)
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        file_path = os.path.join(UPLOAD_DIR, filename)
        f.save(file_path)

        import numpy as np
        from tensorflow.keras.preprocessing import image

        model_cnn, model_vgg, model_densenet = load_prediction_models()

        # Define the target image size
        img_size = (150, 150)

        def preprocess_image_batch(img_path):
            img = image.load_img(img_path, target_size=img_size)
            img_array = image.img_to_array(img)
            flipped_array = np.fliplr(img_array)
            batch = np.stack([img_array, flipped_array], axis=0)
            return batch / 255.0

        def average_prediction(model, image_batch):
            return np.mean(model.predict(image_batch, verbose=0), axis=0, keepdims=True)

        # Get the image path from the user
        image_path = file_path  # image input

        # Check if the file exists
        if not os.path.exists(image_path):
            print("Error: The specified file does not exist.")
        else:
            # Preprocess the image
            processed_image = preprocess_image_batch(image_path)

            # Make predictions with each model
            prediction_cnn = average_prediction(model_cnn, processed_image)
            prediction_vgg = average_prediction(model_vgg, processed_image)
            prediction_densenet = average_prediction(model_densenet, processed_image)
            ensemble_prediction = (prediction_cnn + prediction_vgg + prediction_densenet) / 3

            # Get the predicted class labels for each model
            predicted_class_cnn, confidence_cnn = prediction_result(prediction_cnn)
            predicted_class_vgg, confidence_vgg = prediction_result(prediction_vgg)
            predicted_class_densenet, confidence_densenet = prediction_result(prediction_densenet)
            final_class, final_confidence = prediction_result(ensemble_prediction)
            reliability, agreement_count = reliability_message(
                final_confidence,
                [predicted_class_cnn, predicted_class_vgg, predicted_class_densenet],
            )

            # Display the results
            print(f"Predicted class (CNN): {predicted_class_cnn}")  # output
            print(f"Predicted class (VGG): {predicted_class_vgg}")  # output
            print(f"Predicted class (DenseNet): {predicted_class_densenet}")  # output

            return render_template(
                'detector.html',
                filename=filename,
                output1=predicted_class_cnn,
                output2=predicted_class_vgg,
                output3=predicted_class_densenet,
                confidence1=confidence_cnn,
                confidence2=confidence_vgg,
                confidence3=confidence_densenet,
                final_output=final_class,
                final_confidence=final_confidence,
                reliability=reliability,
                agreement_count=agreement_count,
            )

if __name__=='__main__':
    app.run(debug=False)
