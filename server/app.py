import asyncio
import json
import logging
import os
import re
import struct
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("voxcpm2-server")

WORKER_BIN = os.environ.get("VOXCPM_WORKER_BIN", "/opt/voxcpm/voxcpm2-worker")
BASE_LM_PATH = os.environ.get("VOXCPM_BASE_LM", "/models/VoxCPM2-BaseLM-Q8_0.gguf")
ACOUSTIC_PATH = os.environ.get("VOXCPM_ACOUSTIC", "/models/VoxCPM2-Acoustic-F16.gguf")
VOICES_DIR = Path(os.environ.get("VOXCPM_VOICES_DIR", "/voices"))
DEFAULT_VOICE = os.environ.get("VOXCPM_DEFAULT_VOICE", "narrator")
N_GPU_LAYERS = os.environ.get("VOXCPM_N_GPU_LAYERS", "-1")
MAX_STEPS = int(os.environ.get("VOXCPM_MAX_STEPS", "600"))
TIMESTEPS = int(os.environ.get("VOXCPM_TIMESTEPS", "10"))
CFG_VALUE = float(os.environ.get("VOXCPM_CFG", "2.0"))
TEMPERATURE = float(os.environ.get("VOXCPM_TEMPERATURE", "1.0"))
SEED = int(os.environ.get("VOXCPM_SEED", "42"))
MAX_CHUNK_CHARS = int(os.environ.get("VOXCPM_MAX_CHUNK_CHARS", "600"))

MEDIA_TYPES = {
    "mp3": "audio/mpeg",
    "wav": "audio/wav",
    "pcm": "audio/pcm",
    "opus": "audio/opus",
    "flac": "audio/flac",
    "aac": "audio/aac",
}


class SpeechRequest(BaseModel):
    model: str = "voxcpm2"
    input: str = Field(..., min_length=1)
    voice: Optional[str] = None
    response_format: str = "mp3"
    speed: float = Field(1.0, ge=0.5, le=2.0)


class VoxCPMWorker:
    def __init__(self) -> None:
        self.proc: Optional[asyncio.subprocess.Process] = None
        self.lock = asyncio.Lock()
        self.sample_rate = 48000
        self.ready = False

    async def start(self) -> None:
        if self.proc and self.proc.returncode is None:
            return
        self.ready = False
        cmd = [WORKER_BIN, BASE_LM_PATH, ACOUSTIC_PATH, "--n-gpu-layers", N_GPU_LAYERS]
        log.info("Starting worker: %s", " ".join(cmd))
        self.proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=None,
            limit=4 * 1024 * 1024,
        )
        assert self.proc.stdout is not None
        hdr = await self.proc.stdout.readexactly(5)
        frame_type = hdr[0]
        length = struct.unpack("<I", hdr[1:5])[0]
        payload = await self.proc.stdout.readexactly(length)
        if frame_type != 3:
            raise RuntimeError(f"Unexpected startup frame {frame_type}: {payload!r}")
        info = json.loads(payload.decode("utf-8"))
        self.sample_rate = int(info.get("sample_rate", 48000))
        self.ready = True
        log.info("Worker ready (sample_rate=%d)", self.sample_rate)

    async def stop(self) -> None:
        self.ready = False
        if self.proc and self.proc.returncode is None:
            self.proc.terminate()
            try:
                await asyncio.wait_for(self.proc.wait(), timeout=5)
            except asyncio.TimeoutError:
                self.proc.kill()
        self.proc = None

    async def _ensure_running(self) -> None:
        if not self.proc or self.proc.returncode is not None:
            await self.start()

    async def synthesize_segment(
        self, text: str, reference_wav: str
    ) -> AsyncIterator[bytes]:
        await self._ensure_running()
        assert self.proc and self.proc.stdin and self.proc.stdout
        req = {
            "text": text,
            "reference_wav": reference_wav,
            "max_steps": MAX_STEPS,
            "timesteps": TIMESTEPS,
            "cfg": CFG_VALUE,
            "temperature": TEMPERATURE,
            "seed": SEED,
        }
        self.proc.stdin.write((json.dumps(req) + "\n").encode("utf-8"))
        await self.proc.stdin.drain()

        while True:
            hdr = await self.proc.stdout.readexactly(5)
            frame_type = hdr[0]
            length = struct.unpack("<I", hdr[1:5])[0]
            payload = await self.proc.stdout.readexactly(length) if length else b""
            if frame_type == 1:
                yield payload
            elif frame_type == 0:
                break
            elif frame_type == 2:
                raise RuntimeError(payload.decode("utf-8", errors="replace"))
            else:
                raise RuntimeError(f"Unknown worker frame type: {frame_type}")


worker = VoxCPMWorker()


def list_voices() -> dict[str, str]:
    voices: dict[str, str] = {"default": ""}
    if VOICES_DIR.is_dir():
        for p in sorted(VOICES_DIR.glob("*.wav")):
            voices[p.stem] = str(p)
    return voices


def resolve_voice(requested: Optional[str]) -> tuple[str, str]:
    voices = list_voices()
    if requested and requested in voices:
        return requested, voices[requested]
    if DEFAULT_VOICE in voices:
        return DEFAULT_VOICE, voices[DEFAULT_VOICE]
    return "default", ""


def split_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return [text] if text else []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    buf = ""
    for s in sentences:
        if len(s) > max_chars:
            if buf:
                chunks.append(buf)
                buf = ""
            for i in range(0, len(s), max_chars):
                chunks.append(s[i : i + max_chars].strip())
        elif not buf:
            buf = s
        elif len(buf) + 1 + len(s) <= max_chars:
            buf = f"{buf} {s}"
        else:
            chunks.append(buf)
            buf = s
    if buf:
        chunks.append(buf)
    return [c for c in chunks if c]


def make_wav_header(data_len: int, sample_rate: int) -> bytes:
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_len,
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        sample_rate,
        sample_rate * 2,
        2,
        16,
        b"data",
        data_len,
    )


async def encode_stream(
    pcm_iter: AsyncIterator[bytes], fmt: str, sample_rate: int, speed: float
) -> AsyncIterator[bytes]:
    args = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-i",
        "pipe:0",
    ]
    if abs(speed - 1.0) > 1e-3:
        args += ["-filter:a", f"atempo={speed:.3f}"]

    if fmt == "mp3":
        args += ["-c:a", "libmp3lame", "-b:a", "192k", "-f", "mp3", "pipe:1"]
    elif fmt == "opus":
        args += ["-c:a", "libopus", "-b:a", "128k", "-f", "opus", "pipe:1"]
    elif fmt == "flac":
        args += ["-c:a", "flac", "-f", "flac", "pipe:1"]
    elif fmt == "aac":
        args += ["-c:a", "aac", "-b:a", "192k", "-f", "adts", "pipe:1"]
    else:
        raise ValueError(f"Unsupported format: {fmt}")

    ff = await asyncio.create_subprocess_exec(
        *args,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert ff.stdin and ff.stdout

    async def feed() -> None:
        try:
            async for chunk in pcm_iter:
                ff.stdin.write(chunk)
                await ff.stdin.drain()
        finally:
            try:
                ff.stdin.close()
            except Exception:
                pass

    feeder = asyncio.create_task(feed())
    try:
        while True:
            out = await ff.stdout.read(8192)
            if not out:
                break
            yield out
    finally:
        await feeder
        await ff.wait()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await worker.start()
    try:
        yield
    finally:
        await worker.stop()


app = FastAPI(title="VoxCPM2 OpenAI TTS Server", lifespan=lifespan)


@app.get("/health")
async def health():
    if not worker.ready:
        return JSONResponse({"status": "loading"}, status_code=503)
    return {
        "status": "ok",
        "sample_rate": worker.sample_rate,
        "default_voice": resolve_voice(None)[0],
        "voices": list(list_voices().keys()),
    }


@app.get("/v1/models")
async def models():
    return {
        "object": "list",
        "data": [
            {"id": "voxcpm2", "object": "model", "owned_by": "openbmb"},
            {"id": "openbmb/VoxCPM2", "object": "model", "owned_by": "openbmb"},
        ],
    }


@app.get("/v1/audio/voices")
async def voices():
    return {"voices": list(list_voices().keys())}


@app.post("/v1/audio/speech")
async def speech(req: SpeechRequest):
    fmt = req.response_format.lower()
    if fmt not in MEDIA_TYPES:
        raise HTTPException(status_code=400, detail=f"Unsupported response_format: {fmt}")

    segments = split_text(req.input)
    if not segments:
        raise HTTPException(status_code=400, detail="Input text is empty")

    voice_name, ref_wav = resolve_voice(req.voice)
    log.info("TTS request: voice=%s fmt=%s chars=%d segments=%d", voice_name, fmt, len(req.input), len(segments))

    if fmt == "wav":
        buf = bytearray()
        async with worker.lock:
            for seg in segments:
                async for chunk in worker.synthesize_segment(seg, ref_wav):
                    buf.extend(chunk)
        if abs(req.speed - 1.0) > 1e-3:
            ff = await asyncio.create_subprocess_exec(
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-f", "s16le", "-ar", str(worker.sample_rate), "-ac", "1", "-i", "pipe:0",
                "-filter:a", f"atempo={req.speed:.3f}",
                "-f", "wav", "pipe:1",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
            )
            wav_bytes, _ = await ff.communicate(bytes(buf))
            return Response(content=wav_bytes, media_type=MEDIA_TYPES["wav"])
        return Response(
            content=make_wav_header(len(buf), worker.sample_rate) + bytes(buf),
            media_type=MEDIA_TYPES["wav"],
        )

    async def pcm_stream() -> AsyncIterator[bytes]:
        async with worker.lock:
            for seg in segments:
                async for chunk in worker.synthesize_segment(seg, ref_wav):
                    yield chunk

    if fmt == "pcm" and abs(req.speed - 1.0) <= 1e-3:
        return StreamingResponse(pcm_stream(), media_type=MEDIA_TYPES["pcm"])

    return StreamingResponse(
        encode_stream(pcm_stream(), fmt, worker.sample_rate, req.speed),
        media_type=MEDIA_TYPES[fmt],
    )
