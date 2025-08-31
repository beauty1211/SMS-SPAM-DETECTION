# ================================
# Import Required Libraries
# ================================

from tkinter import Tk, Text, Label, Button, END
import joblib
import re
import tkinter as tk
from preprocess import preprocess_text  # Custom function to clean text

# ================================
# Load the Trained Spam Detection Model
# ================================

model = joblib.load('spam_model.pkl')  # Load the saved model from file

# ================================
# GUI Class for Spam Detection App
# ================================

class SpamDetector:
    def __init__(self, root):
        self.root = root
        self.root.title("SMS Spam Detector")         # Window title
        self.root.geometry("650x400")                # Window size
        self.root.configure(bg='white')              # Background color

        # ================================
        # App Title Label
        # ================================
        self.title_label = Label(
            self.root,
            text="SMS SPAM DETECTOR ",
            font=('Times New Roman', 25, 'bold'),
            bg='white',
            fg='black'
        )
        self.title_label.pack(pady=22)

        # ================================
        # Message Input Area
        # ================================
        self.input_frame = tk.Frame(self.root, bg='white', padx=2, pady=2)
        self.input_frame.pack(pady=10)

        self.input_box = Text(
            self.input_frame,
            height=5,
            width=50,
            font=('Times New Roman', 15),
            bg='white',
            bd=0,
            fg='grey',
            relief='flat',
            highlightthickness=1,
            highlightbackground="#ccc"
        )
        self.input_box.pack(padx=5, pady=5)

        # Add placeholder text
        self.input_box.insert(END, "Enter message here...")
        self.input_box.bind("<FocusIn>", self.clear_placeholder)
        self.input_box.bind("<FocusOut>", self.add_placeholder)

        # ================================
        # Check Message Button
        # ================================
        self.check_button = Button(
            self.root,
            text="Check Message",
            font=('Times New Roman', 20, 'bold'),
            command=self.predict,
            width=13,
            height=1,
            relief='flat',
            bg='blue',
            fg='white',
            activebackground='darkblue',
            activeforeground="white"
        )
        self.check_button.pack(pady=10)
        self.check_button.bind("<Enter>", self.on_enter)  # Hover in
        self.check_button.bind("<Leave>", self.on_leave)  # Hover out

        # ================================
        # Result Label (Spam or Not Spam)
        # ================================
        self.result_label = Label(
            self.root,
            text='',
            font=('Times New Roman', 24, 'bold'),
            bg='white'
        )
        self.result_label.pack(pady=15)

    # ================================
    # Hover Effect for Button
    # ================================
    def on_enter(self, e):
        self.check_button.config(bg='darkblue')  # Darken button on hover

    def on_leave(self, e):
        self.check_button.config(bg='blue')      # Reset button color

    # ================================
    # Placeholder Logic for Input Box
    # ================================
    def clear_placeholder(self, event):
        current_text = self.input_box.get("1.0", END).strip()
        if current_text == "Enter message here...":
            self.input_box.delete("1.0", END)
            self.input_box.config(fg='black')

    def add_placeholder(self, event):
        current_text = self.input_box.get("1.0", END).strip()
        if not current_text:
            self.input_box.insert(END, "Enter message here...")
            self.input_box.config(fg='grey')

    # ================================
    # Predict Function - Spam Detection
    # ================================
    def predict(self):
        # Get user input
        text = self.input_box.get("1.0", END).strip()

        # If input is empty or still placeholder
        if text == "Enter message here..." or not text:
            self.result_label.config(text='Please enter a message.', fg='black')
            return

        # Preprocess the input message
        text = preprocess_text(text)
        print("Preprocessed input:", text)  # For debugging in console

        # Predict using the trained model
        prediction = model.predict([text])[0]

        # Display result based on prediction
        if prediction == 1:
            self.result_label.config(text='SPAM ❌', fg='red')
        else:
            self.result_label.config(text='NOT SPAM ✅', fg='green')

# ================================
# Run the Application
# ================================
if __name__ == '__main__':
    root = Tk()
    app = SpamDetector(root)
    root.mainloop()
