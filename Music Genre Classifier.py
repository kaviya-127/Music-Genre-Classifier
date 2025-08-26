import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from sklearn.model_selection import train_test_split

# 1. Load a sample audio file
audio_file = 'path_to_audio_file.mp3'  # Replace with your audio file path
y, sr = librosa.load(audio_file, duration=30)  # Load first 30 seconds

# 2. Extract MFCC features from the audio
mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
mfcc = np.mean(mfcc.T, axis=0)  # Average MFCCs across time

# 3. Visualize the MFCC (optional, just for understanding)
plt.figure(figsize=(10, 6))
librosa.display.specshow(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13), x_axis='time')
plt.colorbar()
plt.title('MFCC')
plt.show()

# 4. Prepare Data for the Model (Here we are assuming a dataset of audio files and corresponding labels)
# You would extract MFCC features for all audio files in your dataset

# Example dataset (Replace this with your own dataset)
X = []  # List to store MFCC features
y = []  # List to store genre labels (e.g., [0, 1, 2] for rock, pop, jazz)

# Assume `audio_files` is a list of paths to audio files and `labels` is a list of genre labels
# for audio_file in audio_files:
#     y, sr = librosa.load(audio_file, duration=30)
#     mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
#     mfcc = np.mean(mfcc.T, axis=0)
#     X.append(mfcc)
#     y.append(label)  # Replace `label` with actual genre labels

X = np.array(X)
y = np.array(y)

# 5. Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6. Build a CNN model for music genre classification
model = Sequential()
model.add(Reshape((X_train.shape[1], 1), input_shape=(X_train.shape[1],)))
model.add(Conv2D(32, (3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(10, activation='softmax'))  # Assuming 10 genres

# 7. Compile the model
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# 8. Train the model
model.fit(X_train, y_train, epochs=10, batch_size=32, validation_data=(X_test, y_test))

# 9. Evaluate the model
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {accuracy*100:.2f}%")
