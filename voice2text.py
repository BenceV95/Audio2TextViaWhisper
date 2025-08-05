import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import whisper
import sounddevice as sd
import numpy as np
import wave
import os
import tempfile
import threading
import torch
from pathlib import Path

# Load Whisper with GPU if available
# Large is needed to minimise errors for hungarian
model = whisper.load_model("small").to("cuda" if torch.cuda.is_available() else "cpu")

# Global state
is_recording = False
recording_data = []
samplerate = 16000
desktop_path = Path.home() / "Desktop"
temp_audio_path = str(desktop_path / "temp_recording.wav")
selected_language = None  # Will be initialized after root

def toggle_record():
    global is_recording, recording_data

    if not is_recording:
        # Start recording
        is_recording = True
        recording_data = []
        record_btn.config(text="⏹️ Stop & Transcribe")
        output_text.delete("1.0", tk.END)

        def callback(indata, frames, time, status):
            if is_recording:
                recording_data.append(indata.copy())

        def record_thread():
            with sd.InputStream(samplerate=samplerate, channels=1, dtype='float32', callback=callback):
                while is_recording:
                    sd.sleep(100)

        threading.Thread(target=record_thread, daemon=True).start()

    else:
        # Stop and transcribe
        is_recording = False
        record_btn.config(state=tk.DISABLED)
        record_btn.config(text="🎙️ Transcribing...")

        def process_audio():
            audio_np = np.concatenate(recording_data, axis=0).squeeze()

            # Save temp WAV
            save_wav(audio_np, temp_audio_path, samplerate)

            # Transcribe
            result = model.transcribe(temp_audio_path, language=selected_language.get())
            output_text.insert(tk.END, result["text"])

            # Auto-create SRT
            srt_content = ""
            for i, segment in enumerate(result["segments"]):
                start = format_timestamp(segment["start"])
                end = format_timestamp(segment["end"])
                srt_content += f"{i+1}\n{start} --> {end}\n{segment['text'].strip()}\n\n"

            srt_path = temp_audio_path.replace(".wav", ".srt")
            with open(srt_path, "w", encoding="utf-8") as f:
                f.write(srt_content)

            messagebox.showinfo("Done", f"Transcription complete.\nSRT saved to:\n{srt_path}")

            record_btn.config(text="🎙️ Record and Transcribe")
            record_btn.config(state=tk.NORMAL)
        threading.Thread(target=process_audio, daemon=True).start()


def save_wav(audio_np, filename, samplerate):    
        audio_int16 = (audio_np * 32767).astype(np.int16)
        with wave.open(filename, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(samplerate)
            wf.writeframes(audio_int16.tobytes())


def play_audio():
    if os.path.exists(temp_audio_path):
        threading.Thread(target=lambda: sd.play(sd.read(temp_audio_path)[0], samplerate), daemon=True).start()
    else:
        messagebox.showerror("Error", "No recorded audio found.")


def save_audio_as():
    if not os.path.exists(temp_audio_path):
        messagebox.showerror("Error", "No recorded audio to save.")
        return

    path = filedialog.asksaveasfilename(defaultextension=".wav", filetypes=[("WAV files", "*.wav")])
    if path:
        with open(temp_audio_path, "rb") as src, open(path, "wb") as dst:
            dst.write(src.read())
        messagebox.showinfo("Saved", f"Audio saved to:\n{path}")


def upload_and_generate_srt():
    file_path = filedialog.askopenfilename(filetypes=[("Audio Files", "*.wav *.mp3 *.m4a")])
    if not file_path:
        return

    try:
        result = model.transcribe(file_path, language=selected_language.get(), verbose=False)

        srt_content = ""
        for i, segment in enumerate(result["segments"]):
            start = format_timestamp(segment["start"])
            end = format_timestamp(segment["end"])
            srt_content += f"{i+1}\n{start} --> {end}\n{segment['text'].strip()}\n\n"

        srt_path = filedialog.asksaveasfilename(defaultextension=".srt", filetypes=[("SRT files", "*.srt")])
        if srt_path:
            with open(srt_path, "w", encoding="utf-8") as f:
                f.write(srt_content)
            messagebox.showinfo("Done", f"SRT file saved:\n{srt_path}")

    except Exception as e:
        messagebox.showerror("Error", str(e))


def format_timestamp(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"

# --- GUI ---
root = tk.Tk()
root.title("Voice Transcriber (Whisper)")

selected_language = tk.StringVar(value="hu")  # Initialize after root

frame = tk.Frame(root, padx=10, pady=10)
frame.pack()

# Language selector
lang_label = tk.Label(frame, text="Transcription Language:")
lang_label.grid(row=0, column=0, sticky="w")

lang_dropdown = ttk.Combobox(frame, textvariable=selected_language, values=["hu", "en"], state="readonly", width=5)
lang_dropdown.grid(row=0, column=1, sticky="w")

record_btn = tk.Button(frame, text="🎙️ Record and Transcribe", command=toggle_record, width=30)
record_btn.grid(row=1, column=0, columnspan=2, pady=5)

upload_btn = tk.Button(frame, text="📁 Audio File → SRT", command=upload_and_generate_srt, width=30)
upload_btn.grid(row=2, column=0, columnspan=2, pady=5)

play_btn = tk.Button(frame, text="▶️ Play Last Recording", command=play_audio, width=30)
play_btn.grid(row=3, column=0, columnspan=2, pady=5)

save_btn = tk.Button(frame, text="💾 Save Last Recording", command=save_audio_as, width=30)
save_btn.grid(row=4, column=0, columnspan=2, pady=5)

output_text = tk.Text(frame, height=10, width=60)
output_text.grid(row=5, column=0, columnspan=2, pady=10)

root.mainloop()
