# ==========================================
# 🎵 AI Music Generation using LSTM
# Error-Free Version
# ==========================================
# Install:
# pip install tensorflow==2.15.0 music21 numpy
# ==========================================
print("🔥 PROGRAM STARTED")
import os
print("Checking MIDI folder:", os.listdir("midi_songs"))
import numpy as np

from music21 import converter
from music21 import instrument
from music21 import note
from music21 import chord
from music21 import stream

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout
from tensorflow.keras.layers import LSTM
from tensorflow.keras.utils import to_categorical

# ==========================================
# STEP 1: LOAD MIDI FILES
# ==========================================

notes = []

print("Loading MIDI files...")

midi_folder = "midi_songs"

# Check folder exists
if not os.path.exists(midi_folder):
    print("❌ Folder 'midi_songs' not found!")
    exit()

files = os.listdir(midi_folder)

if len(files) == 0:
    print("❌ No MIDI files found inside 'midi_songs'")
    exit()

for file in files:

    if file.endswith(".mid"):

        print("Parsing:", file)

        try:
            midi = converter.parse(os.path.join(midi_folder, file))

            parts = instrument.partitionByInstrument(midi)

            if parts:
                notes_to_parse = parts.parts[0].recurse()
            else:
                notes_to_parse = midi.flatten().notes

            for element in notes_to_parse:

                if isinstance(element, note.Note):
                    notes.append(str(element.pitch))

                elif isinstance(element, chord.Chord):
                    notes.append('.'.join(
                        str(n) for n in element.normalOrder
                    ))

        except Exception as e:
            print("Error reading file:", file)
            print(e)

# Check notes loaded
if len(notes) == 0:
    print("❌ No notes extracted from MIDI files!")
    exit()

print("✅ Total Notes:", len(notes))

# ==========================================
# STEP 2: PREPARE DATASET
# ==========================================

sequence_length = 100

pitchnames = sorted(set(notes))

note_to_int = dict(
    (note_name, number)
    for number, note_name in enumerate(pitchnames)
)

network_input = []
network_output = []

for i in range(len(notes) - sequence_length):

    sequence_in = notes[i:i + sequence_length]
    sequence_out = notes[i + sequence_length]

    network_input.append(
        [note_to_int[n] for n in sequence_in]
    )

    network_output.append(
        note_to_int[sequence_out]
    )

n_patterns = len(network_input)

print("✅ Total Patterns:", n_patterns)

# Reshape
network_input = np.reshape(
    network_input,
    (n_patterns, sequence_length, 1)
)

# Normalize
network_input = network_input / float(len(pitchnames))

# One-hot encode output
network_output = to_categorical(network_output)

# ==========================================
# STEP 3: BUILD MODEL
# ==========================================

print("Building Model...")

model = Sequential()

model.add(
    LSTM(
        128,
        input_shape=(
            network_input.shape[1],
            network_input.shape[2]
        ),
        return_sequences=True
    )
)

model.add(Dropout(0.2))

model.add(LSTM(128))

model.add(Dense(128, activation='relu'))

model.add(Dropout(0.2))

model.add(Dense(
    len(pitchnames),
    activation='softmax'
))

model.compile(
    loss='categorical_crossentropy',
    optimizer='adam'
)

print(model.summary())

# ==========================================
# STEP 4: TRAIN MODEL
# ==========================================

print("Training Model...")
print("Network input shape:", network_input.shape)
print("Number of unique notes:", len(pitchnames))

model.fit(
    network_input,
    network_output,
    epochs=50,
    batch_size=64
)

print("✅ Training Completed!")

# Save model
model.save("music_model.h5")

# ==========================================
# STEP 5: GENERATE MUSIC
# ==========================================

print("Generating Music...")

start = np.random.randint(0, len(network_input) - 1)
pattern = network_input[start]

prediction_output = []

for i in range(200):

    prediction_input = np.reshape(pattern, (1, len(pattern), 1))

    prediction = model.predict(prediction_input, verbose=0)

    index = np.random.choice(len(prediction[0]), p=prediction[0])

    result = pitchnames[index]
    prediction_output.append(result)

    # ✅ FIXED pattern update (VERY IMPORTANT)
    new_note = np.array([[index / float(len(pitchnames))]])
    pattern = np.append(pattern[1:], new_note, axis=0)

print("Generated notes:", len(prediction_output))
print("Sample notes:", prediction_output[:10])
# ==========================================
# STEP 6: CREATE MIDI FILE
# ==========================================

print("Creating MIDI File...")

offset = 0
output_notes = []

for pattern in prediction_output:

    try:
        # CHORD
        if '.' in pattern:
            notes_in_chord = pattern.split('.')
            notes_list = []

            for n in notes_in_chord:
                notes_list.append(note.Note(int(n)))

            new_chord = chord.Chord(notes_list)
            new_chord.offset = offset
            output_notes.append(new_chord)

        # SINGLE NOTE
        else:
            new_note = note.Note(pattern)
            new_note.offset = offset
            output_notes.append(new_note)

    except:
        pass  # skip bad values safely

    offset += 0.5

midi_stream = stream.Stream(output_notes)

print("Total MIDI notes created:", len(output_notes))

midi_stream.write('midi', fp='generated_music.mid')

print("🎵 Music generated successfully!")
print("Saved as: generated_music.mid")