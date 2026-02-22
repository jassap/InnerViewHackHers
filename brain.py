import os
from google import genai
from google.genai import errors
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def save_to_file(filename, text):
    with open(filename, "w", encoding="utf-8") as f:
        f.write(text)

def generate_interview_question(job_role="Data Scientist"):
    try:
        prompt = f"Generate one challenging behavioral interview question for a {job_role} position. Output ONLY the question."
        # Updated to a stable model to avoid 404 errors
        response = client.models.generate_content(model="gemini-1.5-flash", contents=prompt)
        save_to_file("current_question.txt", response.text)
        return response.text
    except errors.ClientError as e:
        return f"API Error: {e}"

def get_improved_answer(audio_path, focus_time): 
    try:
        if not os.path.exists(audio_path):
            return f"Error: File {audio_path} not found."

        uploaded_audio = client.files.upload(file=audio_path)
        
        prompt = f"""
        Transcribe this audio and rewrite it using the STAR method. 
        Also, the user maintained eye contact for {focus_time:.1f} seconds. 
        Briefly critique their eye contact and provide one tip for improvement.
        Output ONLY the improved answer followed by the eye contact feedback.
        """
        # Updated to a stable model to avoid 404 errors
        response = client.models.generate_content(model="gemini-1.5-flash", contents=[prompt, uploaded_audio])
        save_to_file("improved_answer.txt", response.text)
        client.files.delete(name=uploaded_audio.name)
        return response.text
    except errors.ClientError as e:
        print(f"Gemini API Error: {e}")
        return None