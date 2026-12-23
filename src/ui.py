
import os
import threading
import subprocess
import tkinter as tk
from tkinter import filedialog, messagebox

from main import process_image, process_video


# Project paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "dataset", "output")

# Ensure relative paths in main.py work correctly
os.chdir(PROJECT_ROOT)
os.makedirs(OUTPUT_DIR, exist_ok=True)


class PotholeDetectionApp:

    def __init__(self, root):
        self.root = root
        self.root.title("Pothole Detection System")
        self.root.geometry("700x500")
        self.root.resizable(False, False)
        self.root.configure(bg="#101820")

        self.selected_file = None
        self.file_type = None
        self.result_path = None

        self.create_interface()

    def create_interface(self):
        title = tk.Label(
            self.root,
            text="POTHOLE DETECTION",
            font=("Arial", 25, "bold"),
            fg="#00D1B2",
            bg="#101820"
        )
        title.pack(pady=(35, 8))

        subtitle = tk.Label(
            self.root,
            text="Road Surface Analysis System",
            font=("Arial", 12),
            fg="#C5D0D9",
            bg="#101820"
        )
        subtitle.pack(pady=(0, 30))

        self.file_label = tk.Label(
            self.root,
            text="No file selected",
            font=("Arial", 11),
            fg="#FFFFFF",
            bg="#253746",
            width=65,
            height=2
        )
        self.file_label.pack(pady=10)

        button_frame = tk.Frame(self.root, bg="#101820")
        button_frame.pack(pady=15)

        self.create_button(
            button_frame, "Choose Image",
            self.choose_image, 0
        )

        self.create_button(
            button_frame, "Choose Video",
            self.choose_video, 1
        )

        self.run_button = tk.Button(
            self.root,
            text="RUN DETECTION",
            command=self.run_detection,
            font=("Arial", 12, "bold"),
            bg="#00A88F",
            fg="#101820",
            activeforeground="#101820",
            activebackground="#00D1B2",
            width=25,
            height=2,
            relief="flat",
            cursor="hand2"
        )
        self.run_button.pack(pady=15)

        self.status_label = tk.Label(
            self.root,
            text="Status: Waiting for file selection",
            font=("Arial", 10),
            fg="#FFD166",
            bg="#101820"
        )
        self.status_label.pack(pady=10)

        self.open_button = tk.Button(
            self.root,
            text="OPEN RESULT",
            command=self.open_result,
            font=("Arial", 10, "bold"),
            bg="#34495E",
            fg="#101820",
            activeforeground="#101820",
            width=20,
            state="disabled",
            relief="flat",
            cursor="hand2"
        )
        self.open_button.pack(pady=10)

        footer = tk.Label(
            self.root,
            text="Computer Vision | OpenCV",
            font=("Arial", 9),
            fg="#8295A5",
            bg="#101820"
        )
        footer.pack(side="bottom", pady=15)

    def create_button(self, parent, text, command, column):
        button = tk.Button(
            parent,
            text=text,
            command=command,
            font=("Arial", 10, "bold"),
            bg="#253746",
            fg="#101820",
            activeforeground="#101820",
            width=18,
            height=2,
            relief="flat",
            cursor="hand2"
        )
        button.grid(row=0, column=column, padx=10)

    def choose_image(self):
        path = filedialog.askopenfilename(
            title="Select an Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp")
            ]
        )

        if path:
            self.selected_file = path
            self.file_type = "image"
            self.result_path = None
            self.file_label.config(text=os.path.basename(path))
            self.status_label.config(text="Status: Image selected")
            self.open_button.config(state="disabled")

    def choose_video(self):
        path = filedialog.askopenfilename(
            title="Select a Video",
            filetypes=[
                ("Video files", "*.mp4 *.mov *.avi *.mkv")
            ]
        )

        if path:
            self.selected_file = path
            self.file_type = "video"
            self.result_path = None
            self.file_label.config(text=os.path.basename(path))
            self.status_label.config(text="Status: Video selected")
            self.open_button.config(state="disabled")

    def run_detection(self):
        if not self.selected_file:
            messagebox.showwarning(
                "No File",
                "Please select an image or video first."
            )
            return

        self.run_button.config(state="disabled")
        self.open_button.config(state="disabled")
        self.status_label.config(text="Status: Processing... Please wait")

        thread = threading.Thread(
            target=self.process_selected_file,
            daemon=True
        )
        thread.start()

    def process_selected_file(self):
        try:
            if self.file_type == "image":
                process_image(self.selected_file)
                result = os.path.join(
                    OUTPUT_DIR, "detections.jpg"
                )

            else:
                result = os.path.join(
                    OUTPUT_DIR, "detected_potholes.mp4"
                )
                process_video(self.selected_file, result)

            if not os.path.exists(result):
                raise FileNotFoundError(
                    f"Expected output was not created: {result}"
                )

            self.root.after(0, self.processing_finished, result)

        except Exception as error:
            self.root.after(0, self.processing_failed, str(error))

    def processing_finished(self, result):
        self.result_path = result
        self.status_label.config(
            text="Status: Detection completed successfully!"
        )
        self.run_button.config(state="normal")
        self.open_button.config(state="normal")

        messagebox.showinfo(
            "Completed",
            "Processing finished!\n\nResult saved in dataset/output."
        )

    def processing_failed(self, error):
        self.status_label.config(text="Status: Processing failed")
        self.run_button.config(state="normal")

        messagebox.showerror(
            "Error",
            f"Something went wrong:\n\n{error}"
        )

    def open_result(self):
        if self.result_path and os.path.exists(self.result_path):
            subprocess.run(["open", self.result_path])
        else:
            messagebox.showwarning(
                "Result Not Found",
                "Please run detection first."
            )


if __name__ == "__main__":
    root = tk.Tk()
    app = PotholeDetectionApp(root)
    root.mainloop()
