import brain
import voice
import TrackerLogic 
import os

def run_interview_session():
    role = "Data Scientist"
    session_running = True

    print(f"\n--- Pulse-Check Interview Coach: {role} Mode ---")

    while session_running:
        print("\n--- Phase 1: AI Coach is thinking... ---")
        question = brain.generate_interview_question(role)
        voice.speak_from_file("current_question.txt")

        print("\n--- Camera Active: Start your answer! ---")
        # TrackerLogic returns (path, score)
        audio_file, focus_score = TrackerLogic.run_tracker_session()

        if os.path.exists(audio_file):
            print(f"\n--- Phase 2: Analyzing performance (Focus Score: {focus_score:.1f}s) ---")
            # Correctly passing focus_score
            improved_text = brain.get_improved_answer(audio_file, focus_score)
    
            if os.path.exists("improved_answer.txt"):
                print(">>> SUCCESS: Feedback generated.")
                voice.speak_from_file("improved_answer.txt")
            else:
                print(">>> ERROR: improved_answer.txt was not created. Check API.")
        else:
            print("Error: Recording failed.")

        choice = input("\nWould you like another question? (y/n): ").lower()
        if choice != 'y':
            session_running = False
            print("\n--- Session Finished ---")

if __name__ == "__main__":
    run_interview_session()