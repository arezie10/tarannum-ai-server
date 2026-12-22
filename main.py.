
import io
import numpy as np
import librosa

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Tarannum AI Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {
        "message": "Tarannum AI Server is running",
        "status": "online"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


def extract_pitch(audio_bytes):
    try:
        audio, sr = librosa.load(
            io.BytesIO(audio_bytes),
            sr=22050,
            mono=True
        )

        if len(audio) < sr:
            raise ValueError("Audio mesti sekurang-kurangnya 1 saat.")

        pitches, voiced_flag, voiced_probs = librosa.pyin(
            audio,
            fmin=65,
            fmax=1000,
            sr=sr,
            frame_length=2048,
            hop_length=256
        )

        valid = (
            np.isfinite(pitches)
            & voiced_flag
            & (voiced_probs > 0.5)
        )

        pitches = pitches[valid]

        if len(pitches) < 10:
            raise ValueError("Suara tidak mencukupi untuk analisis.")

        # Tukar frekuensi kepada skala semitone.
        pitch = 12 * np.log2(pitches / 440.0)

        # Normalisasi pola nada.
        pitch = (pitch - np.mean(pitch)) / (
            np.std(pitch) + 1e-8
        )

        return pitch

    except Exception as error:
        raise ValueError(str(error))


@app.post("/analyze")
async def analyze_voice(
    reference_audio: UploadFile = File(...),
    student_audio: UploadFile = File(...)
):
    reference_bytes = await reference_audio.read()
    student_bytes = await student_audio.read()

    if not reference_bytes or not student_bytes:
        raise HTTPException(
            status_code=400,
            detail="Audio Qari dan audio pelajar diperlukan."
        )

    try:
        reference_pitch = extract_pitch(reference_bytes)
        student_pitch = extract_pitch(student_bytes)

        # Selaraskan pola nada menggunakan DTW.
        cost_matrix, path = librosa.sequence.dtw(
            X=reference_pitch.reshape(1, -1),
            Y=student_pitch.reshape(1, -1),
            metric="euclidean"
        )

        average_cost = float(
            cost_matrix[-1, -1] / len(path)
        )

        # Anggaran persamaan pola nada.
        score = 100 * np.exp(-average_cost / 2.0)
        score = round(float(np.clip(score, 0, 100)), 2)

        return {
            "status": "success",
            "pitch_similarity_percent": score,
            "reference_frames": int(len(reference_pitch)),
            "student_frames": int(len(student_pitch)),
            "analysis": "Pitch contour similarity",
            "tajwid_status": "Perlu semakan guru",
            "notice": (
                "Skor ialah anggaran persamaan pola nada sahaja. "
                "Bukan markah ketepatan Tarannum atau Tajwid."
            )
        }

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Analisis gagal: {str(error)}"
        )
