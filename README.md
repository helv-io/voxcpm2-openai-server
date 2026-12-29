# voxcpm2-openai-server

OpenAI-compatible `/v1/audio/speech` server for VoxCPM2 backed by `llama.cpp-omni`. Keeps the GGUF models warm in VRAM and streams 48 kHz mono audio chunks as they are generated.

## Run from GHCR

Download the GGUF weights from [DennisHuang648/VoxCPM2-GGUF](https://huggingface.co/DennisHuang648/VoxCPM2-GGUF) (`VoxCPM2-BaseLM-Q8_0.gguf` and `VoxCPM2-Acoustic-F16.gguf`) into `./models`. Optionally place 8 to 12 second mono 16-bit WAV reference clips in `./voices` (for example `./voices/narrator.wav`).

```yaml
services:
  voxcpm2:
    image: ghcr.io/helv-io/voxcpm2-openai-server:latest
    restart: unless-stopped
    ports:
      - "8000:8000"
    environment:
      VOXCPM_DEFAULT_VOICE: narrator
    volumes:
      - ./models:/models:ro
      - ./voices:/voices:ro
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `VOXCPM_BASE_LM` | `/models/VoxCPM2-BaseLM-Q8_0.gguf` | BaseLM GGUF path |
| `VOXCPM_ACOUSTIC` | `/models/VoxCPM2-Acoustic-F16.gguf` | Acoustic GGUF path |
| `VOXCPM_VOICES_DIR` | `/voices` | Directory of `<name>.wav` reference clips |
| `VOXCPM_DEFAULT_VOICE` | `narrator` | Fallback voice when none or an unknown name is requested |
| `VOXCPM_N_GPU_LAYERS` | `-1` | GPU layers to offload (`-1` = all) |
| `VOXCPM_MAX_STEPS` | `600` | Max decode steps per segment |
| `VOXCPM_TIMESTEPS` | `10` | CFM inference timesteps |
| `VOXCPM_CFG` | `2.0` | Classifier-free guidance scale |
| `VOXCPM_TEMPERATURE` | `1.0` | Sampling temperature |
| `VOXCPM_SEED` | `42` | Random seed |
| `VOXCPM_MAX_CHUNK_CHARS` | `600` | Sentence split threshold for long inputs |

## API

- `GET /health` returns readiness, sample rate, and discovered voices.
- `GET /v1/models` lists `voxcpm2` and `openbmb/VoxCPM2`.
- `GET /v1/audio/voices` lists available voices (`default` plus every `.wav` in `/voices`).
- `POST /v1/audio/speech` accepts `model`, `input`, `voice`, `response_format` (`mp3`, `wav`, `pcm`, `opus`, `flac`, `aac`), and `speed` (`0.5` to `2.0`).

```bash
curl http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"voxcpm2","input":"Hello from VoxCPM2.","voice":"narrator","response_format":"mp3"}' \
  --output speech.mp3
```

## How it works

A persistent C++ worker (`voxcpm2-worker`) linked against `llama.cpp-omni`'s `voxcpm2_runtime` loads the BaseLM and Acoustic GGUF files once at startup and streams 48 kHz 16-bit mono PCM frames over a length-prefixed pipe. A FastAPI front end serializes requests, splits long text on sentence boundaries, and streams PCM directly or pipes it through `ffmpeg` for compressed formats.
