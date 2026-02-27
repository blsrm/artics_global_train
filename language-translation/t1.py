from pydub import AudioSegment
import speech_recognition as sr
from deep_translator import GoogleTranslator
import pyttsx3
from transformers import pipeline
from gtts import gTTS
import os



def translatee(text,ch,srr):
    choice=['en','es','fr','hi','ar','nl','zh-CN','ta']
    count=0
    for c in choice :
        if c == ch:
            tran = GoogleTranslator(source=srr,target=c).translate(text)
            print("_________Translating to choosed language_______")
            print(tran)
            break
        else:
            count+=1
    if(count ==8):
        print("choice not found")

    return tran


def generative_model(question):
    # Load a generative model
    generator = pipeline("text2text-generation", model="google/flan-t5-base")

        # Ask a question directly (no context required)
     
    result = generator(question)

    print(result[0]["generated_text"])
    return result[0]["generated_text"]

def text2speech2(tran,ch):
    myobj= gTTS(text=tran,lang=ch,slow=False)
    myobj.save("welcome.mp3")
    os.system("start welcome.mp3")
    
import speech_recognition as sr

def speech_to_text(lang="en-US"):
    # Initialize recognizer
    recognizer = sr.Recognizer()

    # Use microphone as source
    with sr.Microphone() as source:
        print("🎤 Speak now...")
        recognizer.adjust_for_ambient_noise(source)  # reduce background noise
        audio = recognizer.listen(source)

    try:
        # Recognize speech using Google Web Speech API
        text = recognizer.recognize_google(audio, language=lang)
        print("✅ You said:", text)
        return text
    except sr.UnknownValueError:
        print("❌ Could not understand audio")
        return ""
    except sr.RequestError as e:
        print("⚠️ API error:", e)
        return ""


# srr = input(" english-en\n spanish-es\n hindi-hi\n arabic-ar\n deutch-nl\n chinese-zh-CN\n choose your source language code : ")
# text = input("enter your question : ")
# ch = input(" english-en\n spanish-es\n hindi-hi\n arabic-ar\n deutch-nl\n chinese-zh-CN\n choose your destination language code : ")
# ans=generative_model(text)
# tra = translatee(ans,ch,srr)
# print(tra)
# text2speech2(tra,ch)
# text1=speech2text("welcome.mp3",ch)
# translatee(ans,ch='en',srr=ch)


speech_to_text(lang="en-US")






    



