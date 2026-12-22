"""Tk review interface adapted from the original scoring application."""
import argparse
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from coali.counting import ACTIONS, DIFFICULTY, CounterByTrack
from coali.video import frames


class RopeSkippingScoringSystem:
    def __init__(self, root, weights, device):
        self.root = root
        self.root.title("CoAli | Freestyle rope skipping")
        self.root.geometry("1300x750")
        self.root.configure(bg="#2b2b2b")
        self.weights, self.device = weights, device
        self.action_classes = ACTIONS
        self.difficulty_scores = DIFFICULTY
        self.current_video_path = None
        self.stream = None
        self.counter = CounterByTrack()
        self.action_counts = self.counter.counts
        self.setup_ui()
        self.penalty_var.trace_add("write", self.update_total_score)

    def setup_ui(self):
        main_panel = tk.Frame(self.root, bg='#2b2b2b')
        main_panel.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)


        left_frame = tk.LabelFrame(main_panel, text="Action Recognition View",
                                   bg='#3c3f41', fg='white',
                                   font=('Segoe UI', 12, 'bold'))
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))

        self.image_canvas = tk.Canvas(left_frame, bg='#1e1e1e', highlightthickness=0)
        self.image_canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.canvas_text = self.image_canvas.create_text(
            400, 300, text="Click button below to load video",
            fill='gray', font=('Segoe UI', 14)
        )

        ctrl_frame = tk.Frame(left_frame, bg='#3c3f41')
        ctrl_frame.pack(fill=tk.X, pady=5)

        btn_load = tk.Button(ctrl_frame, text="Load Video", command=self.load_video,
                             bg='#4a6ea9', fg='white', font=('Segoe UI', 10), width=12)
        btn_load.pack(side=tk.LEFT, padx=5)

        self.btn_start = tk.Button(ctrl_frame, text="Start Scoring", command=self.start_scoring,
                                   bg='#5a8c5a', fg='white', font=('Segoe UI', 10), width=12)
        self.btn_start.pack(side=tk.LEFT, padx=5)

        self.btn_stop = tk.Button(ctrl_frame, text="Stop", command=self.stop_scoring,
                                  bg='#a94a4a', fg='white', font=('Segoe UI', 10),
                                  width=12, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=5)

        self.btn_reset = tk.Button(ctrl_frame, text="Reset Count", command=self.reset_counts,
                                   bg='#6a6a6a', fg='white', font=('Segoe UI', 10), width=12)
        self.btn_reset.pack(side=tk.LEFT, padx=5)

        self.action_label = tk.Label(ctrl_frame, text="Current Action: None",
                                     bg='#3c3f41', fg='#cccccc',
                                     font=('Segoe UI', 10))
        self.action_label.pack(side=tk.RIGHT, padx=20)
        right_frame = tk.Frame(main_panel, bg='#2b2b2b', width=430)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=False)
        right_frame.pack_propagate(False)
        count_frame = tk.LabelFrame(right_frame, text="Action Count Statistics",
                                    bg='#3c3f41', fg='white',
                                    font=('Segoe UI', 11, 'bold'))
        count_frame.pack(fill=tk.BOTH, pady=(0, 5))

        columns = ('Action', 'Count', 'Difficulty', 'Subtotal')
        self.count_tree = ttk.Treeview(count_frame, columns=columns, show='headings', height=8)
        self.count_tree.heading('Action', text='Action')
        self.count_tree.heading('Count', text='Count')
        self.count_tree.heading('Difficulty', text='Difficulty')
        self.count_tree.heading('Subtotal', text='Subtotal')
        self.count_tree.column('Action', width=172)
        self.count_tree.column('Count', width=50)
        self.count_tree.column('Difficulty', width=50)
        self.count_tree.column('Subtotal', width=60)
        self.count_tree.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        total_count_frame = tk.Frame(count_frame, bg='#3c3f41')
        total_count_frame.pack(fill=tk.X, padx=5, pady=5)
        tk.Label(total_count_frame, text="Base Score:", bg='#3c3f41', fg='#cccccc',
                 font=('Segoe UI', 10)).pack(side=tk.LEFT)
        self.base_total_var = tk.StringVar(value="0.00")
        tk.Label(total_count_frame, textvariable=self.base_total_var, bg='#3c3f41',
                 fg='#e5c07b', font=('Segoe UI', 14, 'bold')).pack(side=tk.RIGHT)
        accuracy_frame = tk.LabelFrame(right_frame, text="Current Action Confidence",
                                       bg='#3c3f41', fg='white',
                                       font=('Segoe UI', 11, 'bold'))
        accuracy_frame.pack(fill=tk.BOTH, pady=(0, 5))

        self.accuracy_var = tk.StringVar(value="0.00%")
        acc_label = tk.Label(accuracy_frame, textvariable=self.accuracy_var,
                             bg='#3c3f41', fg='#6abf69', font=('Segoe UI', 28, 'bold'))
        acc_label.pack(pady=10)

        self.accuracy_bar = ttk.Progressbar(accuracy_frame, length=250, mode='determinate')
        self.accuracy_bar.pack(pady=5)

        score_frame = tk.LabelFrame(right_frame, text="Technical Score Assessment",
                                    bg='#3c3f41', fg='white',
                                    font=('Segoe UI', 11, 'bold'))
        score_frame.pack(fill=tk.BOTH, expand=True)

        exec_frame = tk.Frame(score_frame, bg='#3c3f41')
        exec_frame.pack(fill=tk.X, pady=10, padx=10)
        tk.Label(exec_frame, text="Execution Quality (0-1):", bg='#3c3f41', fg='#cccccc',
                 font=('Segoe UI', 10)).pack(side=tk.LEFT)
        self.execution_var = tk.DoubleVar(value=0.85)
        exec_scale = tk.Scale(exec_frame, from_=0, to=1, resolution=0.05,
                              orient=tk.HORIZONTAL, variable=self.execution_var,
                              command=self.update_total_score, bg='#3c3f41', fg='white',
                              highlightbackground='#3c3f41', length=150)
        exec_scale.pack(side=tk.RIGHT)

        penalty_frame = tk.Frame(score_frame, bg='#3c3f41')
        penalty_frame.pack(fill=tk.X, pady=5, padx=10)
        tk.Label(penalty_frame, text="Fault Deduction:", bg='#3c3f41', fg='#cccccc',
                 font=('Segoe UI', 10)).pack(side=tk.LEFT)
        self.penalty_var = tk.DoubleVar(value=0.0)
        penalty_spin = tk.Spinbox(penalty_frame, from_=0, to=10, increment=0.5,
                                  textvariable=self.penalty_var, width=5,
                                  command=self.update_total_score, bg='#4a4a4a', fg='white')
        penalty_spin.pack(side=tk.RIGHT)

        total_frame = tk.Frame(score_frame, bg='#3c3f41')
        total_frame.pack(fill=tk.X, pady=15, padx=10)
        tk.Label(total_frame, text="Final Score:", bg='#3c3f41', fg='#cccccc',
                 font=('Segoe UI', 11)).pack(side=tk.LEFT)
        self.final_total_var = tk.StringVar(value="0.00")
        tk.Label(total_frame, textvariable=self.final_total_var, bg='#3c3f41',
                 fg='#e06c75', font=('Segoe UI', 20, 'bold')).pack(side=tk.RIGHT)

        self.reset_counts()

    def load_video(self):
        self.stop_scoring()
        file_path = filedialog.askopenfilename(
            title="Select Video",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv")]
        )
        if not file_path:
            return
        self.reset_counts()
        self.current_video_path = file_path
        cap = cv2.VideoCapture(file_path)
        ret, frame = cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            self.display_image(img)
        cap.release()
        self.btn_start.config(state=tk.NORMAL)

    def display_image(self, img):
        canvas_width = self.image_canvas.winfo_width()
        canvas_height = self.image_canvas.winfo_height()
        if canvas_width <= 1:
            canvas_width, canvas_height = 700, 500
        img.thumbnail((canvas_width - 20, canvas_height - 20), Image.Resampling.LANCZOS)
        self.current_image = ImageTk.PhotoImage(img)
        self.image_canvas.delete("all")
        self.image_canvas.create_image(canvas_width // 2, canvas_height // 2,
                                       image=self.current_image, anchor=tk.CENTER)

    def start_scoring(self):
        if not self.current_video_path or self.stream is not None:
            return
        self.reset_counts()
        self.btn_start.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.NORMAL)
        self.stream = frames(self.weights, self.current_video_path, self.counter, device=self.device)
        self.step()

    def step(self):
        if self.stream is None:
            return
        try:
            result = next(self.stream)
            self.display_image(Image.fromarray(cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)))
            boxes = result.boxes
            confidence, action = 0.0, "None"
            if boxes is not None and len(boxes):
                idx = int(boxes.conf.argmax())
                confidence = float(boxes.conf[idx])
                action = ACTIONS[int(boxes.cls[idx])]
            self.action_label.config(text="Current Action: " + action)
            self.accuracy_var.set(f"{100 * confidence:.2f}%")
            self.accuracy_bar["value"] = 100 * confidence
            self.update_count_table()
            self.pending = self.root.after(1, self.step)
        except StopIteration:
            self.stop_scoring()
            self.action_label.config(text="Scoring complete")
        except Exception as exc:
            self.stop_scoring()
            messagebox.showerror("Video processing", str(exc))

    def stop_scoring(self):
        if self.stream is not None:
            if getattr(self, "pending", None) is not None:
                self.root.after_cancel(self.pending)
                self.pending = None
            self.stream.close()
            self.stream = None
            self.update_count_table()
        self.btn_start.config(state=tk.NORMAL)
        self.btn_stop.config(state=tk.DISABLED)

    def reset_counts(self):
        self.stop_scoring()
        self.counter = CounterByTrack()
        self.action_counts = self.counter.counts
        self.update_count_table()
        self.action_label.config(text="Current Action: None")
        self.accuracy_var.set("0.00%")
        self.accuracy_bar["value"] = 0

    def update_count_table(self):
        for item in self.count_tree.get_children():
            self.count_tree.delete(item)

        base_total = 0.0
        for action in self.action_classes:
            count = self.action_counts[action]
            if count > 0:
                diff = self.difficulty_scores.get(action, 1.0)
                subtotal = count * diff
                base_total += subtotal
                self.count_tree.insert('', tk.END, values=(
                    action, count, f"{diff:.1f}", f"{subtotal:.1f}"
                ))

        self.base_total_var.set(f"{base_total:.2f}")
        self.update_total_score()

    def update_total_score(self, *args):
        try:
            deduction = self.penalty_var.get()
            if not 0 <= deduction < float("inf"):
                raise ValueError
        except (tk.TclError, ValueError):
            self.final_total_var.set("--")
            return
        total = float(self.base_total_var.get()) * self.execution_var.get() - deduction
        self.final_total_var.set(f"{max(0, total):.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    root = tk.Tk()
    app = RopeSkippingScoringSystem(root, args.weights, args.device)
    root.mainloop()
