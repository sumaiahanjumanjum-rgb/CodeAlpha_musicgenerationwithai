AI Music Generation with LSTM 🎵🤖

An AI-powered Music Generation project that learns patterns from MIDI music files and generates new musical compositions using Deep Learning (LSTM Neural Networks).

📌 Project Overview

This project uses:

Python
TensorFlow / Keras
Music21
NumPy

The model is trained on MIDI files and predicts the next musical note sequence to create original AI-generated music.

🚀 Features

✅ Reads MIDI music files
✅ Converts music into notes/chords
✅ Trains LSTM neural network
✅ Generates new music automatically
✅ Saves generated music as .mid file
✅ Beginner-friendly project structure

🛠 Technologies Used
Python 3.11
TensorFlow / Keras
Music21
NumPy
Pickle
📂 Project Structure
AI-Music-Generation/
│
├── dataset/
│   └── Beethoven-Moonlight-Sonata.mid
│
├── model/
│   └── music_model.h5
│
├── generated/
│   └── generated_music.mid
│
├── music_ai.py
├── requirements.txt
└── README.md
⚙️ Installation
1️⃣ Clone Repository
git clone https://github.com/your-username/AI-Music-Generation.git
cd AI-Music-Generation
2️⃣ Install Dependencies
pip install -r requirements.txt

Or install manually:

pip install tensorflow music21 numpy
▶️ How To Run

Run the Python file:

python music_ai.py
🎹 Output

After execution:

AI generates a new music composition
Output file is saved as:
generated/generated_music.mid

You can open the MIDI file using:

VLC Media Player
Windows Media Player
FL Studio
MuseScore
🧠 How It Works
Step 1: Read MIDI Files

The program extracts musical notes and chords from MIDI files using the Music21 library.

Step 2: Prepare Sequences

The notes are converted into numerical sequences for training.

Step 3: Train LSTM Model

The LSTM neural network learns music patterns and relationships between notes.

Step 4: Generate Music

The trained model predicts the next notes and creates a new melody.

📸 Sample Console Output
🔥 PROGRAM STARTED

Reading MIDI files...
Total notes extracted: 4500

Training model...

Generating music...

✅ Music generated successfully!
Saved as generated_music.mid
