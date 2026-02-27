import os
import json
from flask import Flask, request, render_template, redirect, url_for, jsonify
import google.generativeai as genai
from deep_translator import GoogleTranslator
from gtts import gTTS
import speech_recognition as sr

app = Flask(__name__)

# Gemini setup
# You can either set GEMINI_API_KEY as an environment variable,
# or replace the placeholder below with your actual key.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyARzopMdUhJtOUjMhZ39KmpHKECHgWKlo8")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

if GEMINI_API_KEY == "PASTE_YOUR_GEMINI_API_KEY_HERE":
    raise ValueError("Set a valid Gemini API key in GEMINI_API_KEY.")

genai.configure(api_key=GEMINI_API_KEY)
generator = genai.GenerativeModel(GEMINI_MODEL)

DATA_FILE = os.path.join(app.root_path, "data.json")


def load_chats():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def save_chats(chats):
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(chats, f, indent=4, ensure_ascii=False)


def generative_model(question):
    response = generator.generate_content(question)
    return response.text if response.text else "I could not generate a response right now."


def translatee(text, dest, source):
    return GoogleTranslator(source=source, target=dest).translate(text)


def text2speech2(text, lang, filename):
    tts = gTTS(text=text, lang=lang, slow=False)
    tts.save(filename)
    return filename


def normalize_audio_filename(audio_value):
    """Normalize stored audio path to a static filename."""
    if not audio_value:
        return ""
    normalized = audio_value.replace("\\", "/").lstrip("/")
    if normalized.startswith("static/"):
        normalized = normalized[len("static/"):]
    return normalized


@app.route("/start_recording", methods=["POST"])
def start_recording():
    source_language = request.args.get('source', 'en')  # Get source language from query
    recognizer = sr.Recognizer()
    microphone = sr.Microphone()

    try:
        with microphone as source:
            recognizer.adjust_for_ambient_noise(source)
            print("Recording...")
            audio = recognizer.listen(source)
            print("Transcribing...")

            transcription = recognizer.recognize_google(audio, language=source_language)
            print(f"Transcription: {transcription}")

            # Return the transcription back to the frontend
            return jsonify(status="success", transcription=transcription)

    except Exception as e:
        print(f"Error: {e}")
        return jsonify(status="error", message="Failed to record or transcribe speech")


@app.route("/", methods=["GET", "POST"])
def index():
    chats = load_chats()
    if request.method == "POST":
        question = request.form["question"]
        source = request.form.get("source", "en")
        dest = request.form.get("dest", "en")

        question_en = translatee(question, 'en', source)

        # Generate answer
        ans = generative_model(question_en)

        # Translate
        translated = translatee(ans, dest, 'en')

        # Save audio file inside Flask static folder and store filename only
        audio_filename = f"audio_{len(chats)}.mp3"
        audio_file = os.path.join(app.static_folder, audio_filename)
        text2speech2(translated, dest, audio_file)

        # Append to chat history
        chats.append({
            "question": question,
            "answer": translated,
            "audio": audio_filename
        })
        save_chats(chats)

        return redirect(url_for("index"))

    for chat in chats:
        filename = normalize_audio_filename(chat.get("audio", ""))
        chat["audio_url"] = url_for("static", filename=filename) if filename else ""

    return render_template("chat.html", chats=chats)


@app.route("/clear")
def clear_chat():
    save_chats([])
    return redirect(url_for("index"))


if __name__ == "__main__":
    if not os.path.exists(app.static_folder):
        os.makedirs(app.static_folder)
    app.run(debug=True)
