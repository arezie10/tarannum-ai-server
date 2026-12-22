import io
import json
import asyncio
import time
import uuid
from collections import defaultdict
from typing import Dict, Any

import numpy as np
import librosa
from fastapi import FastAPI, UploadFile, File, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Tarannum AI Server + Multiplayer")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=False,
    allow_methods=["*"], allow_headers=["*"],
)

MAX_PLAYERS_PER_ROOM = 10
rooms: Dict[str, Dict[str, Any]] = {}


def room_state(room_id: str):
    room = rooms.setdefault(room_id, {"players": {}, "started": False, "updated_at": time.time()})
    return room


async def broadcast(room_id: str, payload: dict):
    room = room_state(room_id)
    dead = []
    message = json.dumps(payload, ensure_ascii=False)
    for pid, player in list(room["players"].items()):
        ws = player.get("ws")
        if ws:
            try:
                await ws.send_text(message)
            except Exception:
                dead.append(pid)
    for pid in dead:
        room["players"].pop(pid, None)


def public_players(room):
    return [
        {k: v for k, v in p.items() if k != "ws"}
        for p in room["players"].values()
    ]


@app.get("/")
def home():
    return {"message": "Tarannum AI Multiplayer Server is running", "status": "online"}


@app.get("/health")
def health():
    return {"status": "healthy", "multiplayer": "enabled", "max_players_per_room": MAX_PLAYERS_PER_ROOM}


@app.get("/rooms/{room_id}")
def get_room(room_id: str):
    room = room_state(room_id)
    return {"room": room_id, "started": room["started"], "players": public_players(room), "count": len(room["players"])}


@app.websocket("/ws/{room_id}/{player_id}")
async def multiplayer_socket(websocket: WebSocket, room_id: str, player_id: str):
    await websocket.accept()
    room_id = room_id.strip().upper()[:24]
    player_id = player_id[:64]
    room = room_state(room_id)
    joined = False
    try:
        while True:
            raw = await websocket.receive_text()
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send_text(json.dumps({"type": "error", "message": "Mesej tidak sah."}))
                continue

            action = data.get("type")
            if action == "join":
                role = "teacher" if data.get("role") == "teacher" else "student"
                existing = room["players"].get(player_id)
                if not existing and role == "student":
                    student_count = sum(1 for p in room["players"].values() if p.get("role") == "student")
                    if student_count >= MAX_PLAYERS_PER_ROOM:
                        await websocket.send_text(json.dumps({"type": "error", "message": "Bilik sudah penuh (maksimum 10 murid)."}))
                        await websocket.close(code=1008)
                        return
                room["players"][player_id] = {
                    "id": player_id,
                    "name": str(data.get("name", "Pemain"))[:32],
                    "avatar": str(data.get("avatar", "🙂"))[:8],
                    "role": role,
                    "x": 140, "y": 470,
                    "score": 0, "progress": 0,
                    "completed": [], "finished": False,
                    "ws": websocket,
                }
                joined = True
                await websocket.send_text(json.dumps({"type": "joined", "room": room_id, "started": room["started"], "players": public_players(room)}))
                await broadcast(room_id, {"type": "room_update", "room": room_id, "started": room["started"], "players": public_players(room)})

            elif not joined:
                await websocket.send_text(json.dumps({"type": "error", "message": "Sertai bilik dahulu."}))

            elif action == "move":
                player = room["players"].get(player_id)
                if player and player["role"] == "student":
                    player["x"] = max(40, min(960, float(data.get("x", player["x"]))))
                    player["y"] = max(45, min(555, float(data.get("y", player["y"]))))
                    player["score"] = max(0, min(6, int(data.get("score", player["score"]))))
                    player["progress"] = max(0, min(4, int(data.get("progress", player["progress"]))))
                    player["completed"] = data.get("completed", player["completed"])
                    player["finished"] = bool(data.get("finished", player["finished"]))
                    await broadcast(room_id, {"type": "room_update", "room": room_id, "started": room["started"], "players": public_players(room)})

            elif action == "start" and room["players"].get(player_id, {}).get("role") == "teacher":
                room["started"] = True
                await broadcast(room_id, {"type": "game_started", "players": public_players(room)})

            elif action == "reset" and room["players"].get(player_id, {}).get("role") == "teacher":
                room["started"] = False
                for p in room["players"].values():
                    p.update({"x": 140, "y": 470, "score": 0, "progress": 0, "completed": [], "finished": False})
                await broadcast(room_id, {"type": "game_reset", "players": public_players(room)})

            elif action == "leave":
                break
    except WebSocketDisconnect:
        pass
    finally:
        if joined:
            current = room["players"].get(player_id)
            if current and current.get("ws") is websocket:
                room["players"].pop(player_id, None)
                await broadcast(room_id, {"type": "room_update", "room": room_id, "started": room["started"], "players": public_players(room)})


def extract_pitch(audio_bytes):
    try:
        audio, sr = librosa.load(io.BytesIO(audio_bytes), sr=22050, mono=True)
        if len(audio) < sr:
            raise ValueError("Audio mesti sekurang-kurangnya 1 saat.")
        pitches, voiced_flag, voiced_probs = librosa.pyin(
            audio, fmin=65, fmax=1000, sr=sr,
            frame_length=2048, hop_length=256
        )
        valid = np.isfinite(pitches) & voiced_flag & (voiced_probs > 0.5)
        pitches = pitches[valid]
        if len(pitches) < 10:
            raise ValueError("Suara tidak mencukupi untuk analisis.")
        pitch = 12 * np.log2(pitches / 440.0)
        return (pitch - np.mean(pitch)) / (np.std(pitch) + 1e-8)
    except Exception as error:
        raise ValueError(str(error))


@app.post("/analyze")
async def analyze_voice(reference_audio: UploadFile = File(...), student_audio: UploadFile = File(...)):
    reference_bytes = await reference_audio.read()
    student_bytes = await student_audio.read()
    if not reference_bytes or not student_bytes:
        raise HTTPException(status_code=400, detail="Audio Qari dan audio pelajar diperlukan.")
    try:
        reference_pitch = extract_pitch(reference_bytes)
        student_pitch = extract_pitch(student_bytes)
        cost_matrix, path = librosa.sequence.dtw(
            X=reference_pitch.reshape(1, -1),
            Y=student_pitch.reshape(1, -1), metric="euclidean"
        )
        average_cost = float(cost_matrix[-1, -1] / len(path))
        score = round(float(np.clip(100 * np.exp(-average_cost / 2.0), 0, 100)), 2)
        return {
            "status": "success", "pitch_similarity_percent": score,
            "reference_frames": int(len(reference_pitch)),
            "student_frames": int(len(student_pitch)),
            "analysis": "Pitch contour similarity",
            "tajwid_status": "Perlu semakan guru",
            "notice": "Skor ialah anggaran persamaan pola nada sahaja. Bukan markah ketepatan Tarannum atau Tajwid."
        }
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Analisis gagal: {str(error)}")
