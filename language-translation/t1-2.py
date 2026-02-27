import whisper

# Load Whisper model
model = whisper.load_model("base")  # or "small", "medium", "large"

# Transcribe with timestamps
result = model.transcribe("welcome.mp3", language="en", verbose=True)

# Each segment has start, end, and text
for segment in result["segments"]:
    start = segment["start"]
    end = segment["end"]
    text = segment["text"].strip()
    print(f"[{start:.2f} --> {end:.2f}] {text}")
