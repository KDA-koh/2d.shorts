"""Time-aligned video frames and native audio input for local Gemma analysis."""
import base64
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import urllib.request
import urllib.error
import wave

import cv2
import numpy as np

from highlight_selector import _ask_for_clips
from selection_review import write_json

SAMPLE_FPS = 2
WINDOW_SECONDS = 30


def ollama_json(base_url, endpoint, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        base_url + endpoint, data=data,
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=1200) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(error.read().decode("utf-8", errors="replace")) from error


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def media_bundle(source, start, end, folder):
    """Preserve chronological samples, motion measurements and the full window audio."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg", "-v", "error", "-ss", str(start), "-i", str(source),
        "-t", str(end - start), "-map", "0:v:0",
        "-vf", "fps=2,scale=320:180:force_original_aspect_ratio=decrease,pad=320:180:(ow-iw)/2:(oh-ih)/2",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.check_output(command)
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 180, 320, 3)
    if not len(frames):
        raise ValueError(f"No video frames at {start}–{end}")
    gray = frames.astype(np.float32).mean(axis=3)
    motion = np.abs(np.diff(gray, axis=0)).mean(axis=(1, 2)) / 255
    uniform = set(np.linspace(0, len(frames) - 1, min(8, len(frames)), dtype=int))
    peaks = np.argsort(motion)[-4:] + 1 if len(motion) else []
    indices = sorted(uniform | set(map(int, peaks)))
    sheet = np.zeros((math.ceil(len(indices) / 4) * 204, 1280, 3), dtype=np.uint8)
    timestamps = []
    for position, index in enumerate(indices):
        timestamp = round(start + index / SAMPLE_FPS, 2)
        timestamps.append(timestamp)
        image = cv2.cvtColor(frames[index], cv2.COLOR_RGB2BGR)
        filename = folder / f"frame_{index:04d}.jpg"
        if not cv2.imwrite(str(filename), image):
            raise OSError(f"Cannot save {filename}")
        row, column = divmod(position, 4)
        y, x = row * 204, column * 320
        sheet[y:y + 180, x:x + 320] = image
        cv2.putText(sheet, f"{timestamp:.2f} s", (x + 8, y + 197),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
    sheet_path = folder / "frames.jpg"
    if not cv2.imwrite(str(sheet_path), sheet):
        raise OSError(f"Cannot save {sheet_path}")
    audio_path = folder / "audio.wav"
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-ss", str(start), "-i", str(source),
        "-t", str(end - start), "-map", "0:a:0", "-vn",
        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(audio_path),
    ], check=True)
    with wave.open(str(audio_path), "rb") as audio:
        samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
    normalized = samples.astype(np.float64) / 32768
    rms = float(np.sqrt(np.mean(normalized ** 2))) if len(samples) else 0
    return {
        "start": start, "end": end, "sample_fps": SAMPLE_FPS,
        "frame_times": timestamps, "sheet": str(sheet_path),
        "audio": str(audio_path), "audio_sample_rate": 16000,
        "motion_mean": float(motion.mean()) if len(motion) else 0,
        "motion_peak": float(motion.max()) if len(motion) else 0,
        "audio_rms_dbfs": round(20 * math.log10(max(rms, 1e-8)), 2),
    }


def validate_observation(analysis, start, end):
    if (not isinstance(analysis.get("visual"), str) or not analysis["visual"].strip()
            or not isinstance(analysis.get("sound"), str) or not analysis["sound"].strip()):
        raise ValueError("Gemma must describe both visual and sound context")
    score = analysis.get("action_score")
    if type(score) not in (int, float) or not 0 <= score <= 10:
        raise ValueError("Invalid audiovisual action score")
    for event in analysis.get("events", []):
        event_start, event_end = event["start"], event["end"]
        if (type(event_start) not in (int, float) or type(event_end) not in (int, float)
                or not math.isfinite(event_start) or not math.isfinite(event_end)
                or event_start >= event_end or not isinstance(event["description"], str)):
            raise ValueError("Invalid audiovisual event timestamps")
        observed_start, observed_end = max(start, event_start), min(end, event_end)
        if observed_start >= observed_end:
            raise ValueError("Event is outside the observed window")
        if (observed_start, observed_end) != (event_start, event_end):
            analysis.setdefault("temporal_adjustments", []).append({
                "reported": [event_start, event_end],
                "observed": [observed_start, observed_end],
            })
            event["start"], event["end"] = observed_start, observed_end
    if len(analysis["visual"]) > 400 or len(analysis["sound"]) > 400:
        raise ValueError("Descriptions must be concise")
    if len(analysis.get("events", [])) > 3:
        raise ValueError("At most three events per window")
    if any(len(event["description"]) > 200 for event in analysis.get("events", [])):
        raise ValueError("Event descriptions must be concise")
    return analysis


def observe_bundle(bundle, speech, model, base_url):
    folder = Path(bundle["sheet"]).parent
    start, end = bundle["start"], bundle["end"]
    prompt = (
        f"Синхронно проанализируй кадры и ПОЛНЫЙ звук окна {start}–{end} секунд. "
        "Кадры на листе идут слева направо, сверху вниз с абсолютными таймкодами. "
        "Аудио начинается в начале этого окна. Опиши видимое действие и слышимые "
        "события: драки, погони, взрывы, выстрелы, крики, напряжение, смены планов. "
        "Отмечай завершённость действия и интересные события без речи. "
        "Не приравнивай громкость или движение камеры к экшену. "
        "Верни JSON с visual, sound (краткие описания), action_score (0–10), "
        "events (массив объектов start, end, description). События только внутри "
        "окна. Максимум три события. Кратко, по одному предложению. Не повторяй инструкции. Пиши только наблюдения, без хода рассуждений. "
        "Дополнительная расшифровка: " + json.dumps(speech, ensure_ascii=False)
    )
    (folder / "prompt.txt").write_text(prompt, encoding="utf-8")
    schema = {
        "type": "object", "additionalProperties": False,
        "required": ["visual", "sound", "action_score", "events"],
        "properties": {
            "visual": {"type": "string", "maxLength": 320}, "sound": {"type": "string", "maxLength": 320},
            "action_score": {"type": "number", "minimum": 0, "maximum": 10},
            "events": {"type": "array", "maxItems": 3, "items": {
                "type": "object", "required": ["start", "end", "description"],
                "properties": {
                    "start": {"type": "number", "minimum": start, "maximum": end},
                    "end": {"type": "number", "minimum": start, "maximum": end},
                    "description": {"type": "string", "maxLength": 160},
                },
            }},
        },
    }
    payload = {
        "model": model, "messages": [{
            "role": "user", "content": prompt,
            "images": [
                base64.b64encode(Path(bundle["audio"]).read_bytes()).decode(),
                base64.b64encode(Path(bundle["sheet"]).read_bytes()).decode(),
            ],
        }],
        "stream": False, "think": False, "format": schema,
        "options": {"num_ctx": 8192, "num_predict": 600, "temperature": .1},
    }
    previous_attempts = [
        int(p.stem.rsplit("_", 1)[1]) for p in folder.glob("gemma_raw_[0-9]*.txt")]
    offset = max(previous_attempts, default=0)
    for attempt in range(offset + 1, offset + 3):
        (folder / f"prompt_{attempt}.txt").write_text(
            payload["messages"][0]["content"], encoding="utf-8")
        response = ollama_json(base_url, "/api/chat", payload)
        raw = response["message"]["content"]
        (folder / f"gemma_raw_{attempt}.txt").write_text(raw, encoding="utf-8")
        try:
            analysis = validate_observation(json.loads(raw), start, end)
        except (ValueError, TypeError, KeyError) as error:
            if attempt == offset + 2:
                raise
            payload["messages"][0]["content"] = prompt + f"\nCorrect this error: {error}. Return concise JSON."
            (folder / "retry_prompt.txt").write_text(payload["messages"][0]["content"], encoding="utf-8")
            continue
        (folder / "gemma_raw.txt").write_text(raw, encoding="utf-8")
        return analysis


def analyze_video(source, duration, segments, trace_dir, model, base_url):
    details = ollama_json(base_url, "/api/show", {"model": model})
    capabilities = details.get("capabilities", [])
    if "vision" not in capabilities or "audio" not in capabilities:
        raise RuntimeError(
            f"{model} lacks native vision/audio support: {capabilities}. "
            "Select a complete multimodal Gemma build.")
    tags = ollama_json(base_url, "/api/tags")["models"]
    digest = next((m["digest"] for m in tags if m["name"] == model), model)
    identity = {
        "source_sha256": file_hash(source), "model": model, "model_digest": digest,
        "transcript_sha256": hashlib.sha256(
            json.dumps(segments, sort_keys=True).encode()).hexdigest(),
        "window_seconds": WINDOW_SECONDS, "sample_fps": SAMPLE_FPS,
        "version": 1,
    }
    cache_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache = Path(__file__).parent / "shorts_output" / "av_cache" / cache_key
    cache.mkdir(parents=True, exist_ok=True)
    windows = []
    total = math.ceil(duration / WINDOW_SECONDS)
    for index in range(total):
        start = index * WINDOW_SECONDS
        end = min(duration, start + WINDOW_SECONDS)
        folder = cache / f"window_{index:04d}"
        result_path = folder / "analysis.json"
        print(f"AV window {index + 1}/{total}: {start:.1f}–{end:.1f}s", flush=True)
        if result_path.exists():
            windows.append(json.loads(result_path.read_text(encoding="utf-8")))
            continue
        bundle = media_bundle(source, start, end, folder)
        speech = [s for s in segments if s["start"] < end and s["end"] > start]
        analysis = observe_bundle(bundle, speech, model, base_url)
        relative_bundle = {
            **bundle, "sheet": f"window_{index:04d}/frames.jpg",
            "audio": f"window_{index:04d}/audio.wav",
        }
        entry = {"bundle": relative_bundle, "analysis": analysis}
        write_json(result_path, entry)
        windows.append(entry)
    destination = Path(trace_dir) / "media" / "scan"
    shutil.copytree(cache, destination, dirs_exist_ok=True)
    manifest = {
        **identity, "duration": duration, "coverage_start": 0, "coverage_end": duration,
        "windows": windows, "scan_assets": "media/scan",
        "modalities": ["frames", "native_audio", "transcript"],
        "ollama_details": details.get("details"),
        "observation_options": {"num_ctx": 8192, "num_predict": 600, "temperature": .1},
    }
    write_json(Path(trace_dir) / "av_context.json", manifest)
    return manifest


def select_av_highlights(segments, context, model, count, duration, trace_dir, base_url,
                         description=""):
    compact = []
    for window in context["windows"]:
        observation = window["analysis"]
        compact.append({
            "start": window["bundle"]["start"], "end": window["bundle"]["end"],
            "visual": observation["visual"][:140],
            "sound": observation["sound"][:140],
            "action_score": observation["action_score"],
            "events": [{
                "start": event["start"], "end": event["end"],
                "description": event["description"][:90],
            } for event in observation.get("events", [])[:2]],
        })
    prompt = (
        "Ты выбираешь интересные короткие видео. На основе синхронного просмотра "
        "кадров и прослушивания аудио уже получена временная карта ниже. "
        f"Предложи ровно {count} разных непересекающихся клипов по "
        f"{duration * .75}–{duration} секунд. Отдавай приоритет яркому действию: "
        "дракам, погоням, взрывам, неожиданным визуальным событиям и их развязке. "
        "Включай интересные экшен-сцены без диалогов. Учитывай звук и речь совместно. "
        "Можно объединять соседние окна. Начало и конец можно выбирать по времени "
        "видео, включая паузы между словами; границы реплик не обязательны. "
        "У каждого момента укажи start, end, reason с визуальным и звуковым обоснованием. "
        "Верни только JSON-массив. "
        f"Пожелание пользователя: {description!r}.\nAV_CONTEXT\n"
        + json.dumps(compact, ensure_ascii=False)
        + "\nTRANSCRIPT\n"
        + "\n".join(f"[{s['start']:.2f}–{s['end']:.2f}] {s['text']}" for s in segments)
    )
    return _ask_for_clips(prompt, model, base_url, False, 1200, trace_dir=trace_dir)[:count]


def candidate_media(source, clips, trace_dir, source_duration):
    bundles = []
    for index, clip in enumerate(clips, start=1):
        try:
            start, end = float(clip["start"]), float(clip["end"])
        except (KeyError, TypeError, ValueError):
            bundles.append({"candidate_id": index, "error": "Malformed candidate timestamps"})
            continue
        if not math.isfinite(start) or not math.isfinite(end) or end <= start or start >= source_duration or end <= 0:
            bundles.append({"candidate_id": index, "error": "Candidate is outside source video"})
            continue
        start, end = max(0, start), min(end, source_duration, max(0, start) + 60)
        folder = Path(trace_dir) / "media" / "candidates" / f"{index:02d}"
        bundle = media_bundle(source, start, end, folder)
        bundle["candidate_id"] = index
        bundles.append(bundle)
    write_json(Path(trace_dir) / "candidate_media.json", bundles)
    return bundles
