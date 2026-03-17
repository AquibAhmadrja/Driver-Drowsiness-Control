# 🚗 Driver Drowsiness Detection System

A real-time **driver monitoring system** that detects drowsiness using **MediaPipe Face Mesh**, OpenCV, and Python.  
The system analyzes **eye closure, yawning, and head movement** to trigger alerts and prevent accidents.

---

## ✨ Features

- 👁️ Eye Aspect Ratio (EAR) for blink detection  
- 😮 Mouth Aspect Ratio (MAR) for yawning detection  
- 🧠 Head pose estimation (detects head down/up)  
- ⚡ Fast and efficient using MediaPipe  
- 👓 Works with glasses  
- 📏 Scale-invariant detection  
- 🔊 Alarm system for alerts  
- 🎯 Automatic calibration for different users  

---

## 🧠 How It Works

This system uses **MediaPipe Face Mesh (478 facial landmarks)** to track facial features in real-time.

### 🔍 Detection Logic

- **Drowsiness Detection**
  - Eyes closed (EAR below threshold)
  - Head tilted downward

- **Yawning Detection**
  - Mouth open (MAR above threshold)

- **Face Lost Detection**
  - No face detected for a certain number of frames

---

## 🛠️ Tech Stack

- Python  
- OpenCV  
- MediaPipe  
- NumPy  
- SciPy  
- Pygame  

---

## 📁 Project Structure


Driver-Drowsiness-Control/
┣ main.py
┣ alarm.mp3 (optional)
┗ README.md


---

## ⚙️ Installation

### 1️⃣ Clone the repository

```bash
git clone https://github.com/AquibAhmadrja/Driver-Drowsiness-Control.git
cd Driver-Drowsiness-Control
2️⃣ Install dependencies
pip install opencv-python mediapipe scipy pygame numpy
▶️ Usage

Run the project:

python main.py
🎮 Controls
Key	Action
Q	Quit
R	Recalibrate
⚙️ Calibration

Keep your eyes open for ~1.5 seconds at the start

The system automatically calculates:

EAR baseline

MAR baseline

Detection thresholds adjust dynamically

🚨 Alerts

🔴 Drowsiness Alert → Eyes closed + head down

🟠 Yawning Alert → Mouth open

🔵 Face Lost Alert → Face not detected

🔊 Alarm Setup

Place an alarm.mp3 file in the project directory

If not provided, system runs without sound

🚀 Future Improvements

📱 Mobile app integration

🌙 Night vision support

🧠 AI-based fatigue prediction

🚗 Vehicle integration

🤝 Contributing

Contributions are welcome!

Fork the repository

Create a new branch

Commit your changes

Open a pull request

📜 License

This project is licensed under the MIT License.

👨‍💻 Author

Aquib Ahmad
GitHub: https://github.com/AquibAhmadrja

⭐ Support

If you like this project:

⭐ Star the repository

🔁 Share it with others

💡 Tip

For best results:

Use in good lighting

Keep camera at eye level

Avoid extreme angles


---

## ✅ What to do now

1. Create a file:
```bash
README.md

Paste this code

Save

Run:

git add README.md
git commit -m "Added README"
git push