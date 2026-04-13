import tkinter as tk
from tkinter import filedialog, messagebox
from keras.preprocessing import image
import numpy as np
from keras.models import load_model
import matplotlib.pyplot as plt

# Load the model from the .h5 file
model = load_model('mnist_cnn_model.h5')

def predict_digit(img_path):
    # Load the image
    img = image.load_img(img_path, target_size=(28, 28), color_mode='grayscale')
    img_array = image.img_to_array(img)
    img_array = img_array.reshape(1, 28, 28, 1)
    img_array = img_array.astype('float32') / 255
    
    # Predict the class
    predicted_class = np.argmax(model.predict(img_array), axis=-1)[0]

    # Display the image
    plt.imshow(img_array.reshape(28, 28), cmap='gray')
    plt.title(f'Predicted Class: {predicted_class}')
    plt.axis('off')
    plt.show()

    # Print the predicted class label
    messagebox.showinfo("Prediction", f'Predicted Class: {predicted_class}')

def upload_image():
    file_path = filedialog.askopenfilename()
    if file_path:
        predict_digit(file_path)

# Create the tkinter window
root = tk.Tk()
root.title("Digit Predictor")
root.geometry('400x300')  # Set the window size

# Create a heading label
heading_label = tk.Label(root, text="Digit Recognition Model", font=("Helvetica", 16, "bold"))
heading_label.pack(pady=20)  # Add some padding for better spacing

# Create a button to upload the image
upload_button = tk.Button(root, text="Upload Image", command=upload_image, font=("Helvetica", 12))
upload_button.pack(pady=20)  # Add some padding for better spacing

# Create a footer label
footer_label = tk.Label(root, text="Developed by Sakina Chhapiwala from MSC Sem4", font=("Helvetica", 10))
footer_label.pack(side="bottom", pady=10)  # Add some padding for better spacing

# Run the tkinter loop
root.mainloop()
