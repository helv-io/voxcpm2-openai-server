#include "common.h"
#include "log.h"
#include "voxcpm2_runtime.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

using json = nlohmann::json;

namespace {

int g_proto_fd = -1;

bool write_all(int fd, const void * buf, size_t len) {
    const uint8_t * p = static_cast<const uint8_t *>(buf);
    while (len > 0) {
        ssize_t n = ::write(fd, p, len);
        if (n <= 0) {
            return false;
        }
        p += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

bool send_frame(uint8_t type, const void * data, uint32_t len) {
    uint8_t hdr[5];
    hdr[0] = type;
    hdr[1] = static_cast<uint8_t>(len & 0xFF);
    hdr[2] = static_cast<uint8_t>((len >> 8) & 0xFF);
    hdr[3] = static_cast<uint8_t>((len >> 16) & 0xFF);
    hdr[4] = static_cast<uint8_t>((len >> 24) & 0xFF);
    if (!write_all(g_proto_fd, hdr, sizeof(hdr))) {
        return false;
    }
    if (len > 0 && !write_all(g_proto_fd, data, len)) {
        return false;
    }
    return true;
}

bool send_error(const std::string & msg) {
    return send_frame(2, msg.data(), static_cast<uint32_t>(msg.size()));
}

bool send_done() {
    return send_frame(0, nullptr, 0);
}

bool load_wav_mono(const std::string & path, std::vector<float> & out_pcm, int & out_sr) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    char riff[4];
    int32_t chunk_size = 0;
    char wave[4];
    f.read(riff, 4);
    f.read(reinterpret_cast<char *>(&chunk_size), 4);
    f.read(wave, 4);
    if (!f || std::strncmp(riff, "RIFF", 4) != 0 || std::strncmp(wave, "WAVE", 4) != 0) {
        return false;
    }

    int16_t audio_format = 0, num_channels = 0, bits_per_sample = 0;
    int32_t sample_rate = 0, data_size = 0;
    while (f) {
        char id[4];
        int32_t size = 0;
        f.read(id, 4);
        f.read(reinterpret_cast<char *>(&size), 4);
        if (!f) break;
        if (std::strncmp(id, "fmt ", 4) == 0) {
            f.read(reinterpret_cast<char *>(&audio_format), 2);
            f.read(reinterpret_cast<char *>(&num_channels), 2);
            f.read(reinterpret_cast<char *>(&sample_rate), 4);
            int32_t byte_rate = 0;
            int16_t block_align = 0;
            f.read(reinterpret_cast<char *>(&byte_rate), 4);
            f.read(reinterpret_cast<char *>(&block_align), 2);
            f.read(reinterpret_cast<char *>(&bits_per_sample), 2);
            if (size > 16) f.seekg(size - 16, std::ios::cur);
        } else if (std::strncmp(id, "data", 4) == 0) {
            data_size = size;
            break;
        } else {
            f.seekg(size, std::ios::cur);
        }
    }
    if (audio_format != 1 || bits_per_sample != 16 || num_channels <= 0 || data_size <= 0) {
        return false;
    }

    const int n_samples = data_size / 2;
    std::vector<int16_t> raw(static_cast<size_t>(n_samples));
    f.read(reinterpret_cast<char *>(raw.data()), data_size);
    if (!f) {
        return false;
    }

    const int frames = n_samples / num_channels;
    out_pcm.resize(static_cast<size_t>(frames));
    for (int i = 0; i < frames; ++i) {
        float sum = 0.0f;
        for (int ch = 0; ch < num_channels; ++ch) {
            sum += static_cast<float>(raw[static_cast<size_t>(i * num_channels + ch)]) / 32768.0f;
        }
        out_pcm[static_cast<size_t>(i)] = sum / static_cast<float>(num_channels);
    }
    out_sr = sample_rate;
    return true;
}

struct CachedWav {
    time_t mtime = 0;
    int sr = 0;
    std::vector<float> pcm;
};

} // namespace

int main(int argc, char ** argv) {
    // Isolate binary protocol on original stdout; send all library logs to stderr.
    g_proto_fd = ::dup(STDOUT_FILENO);
    ::dup2(STDERR_FILENO, STDOUT_FILENO);

    ggml_time_init();

    std::string base_lm_path;
    std::string acoustic_path;
    int n_gpu_layers = -1;
    bool use_gpu = true;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--cpu") {
            use_gpu = false;
        } else if (arg == "--n-gpu-layers" && i + 1 < argc) {
            n_gpu_layers = std::atoi(argv[++i]);
        } else if (base_lm_path.empty()) {
            base_lm_path = arg;
        } else if (acoustic_path.empty()) {
            acoustic_path = arg;
        }
    }

    if (base_lm_path.empty() || acoustic_path.empty()) {
        std::fprintf(stderr, "Usage: %s <BaseLM.gguf> <Acoustic.gguf> [--n-gpu-layers N] [--cpu]\n", argv[0]);
        return 1;
    }

    VoxCPM2Runtime runtime;
    if (!runtime.init(base_lm_path, acoustic_path, n_gpu_layers, use_gpu)) {
        std::fprintf(stderr, "Failed to initialize VoxCPM2Runtime: %s\n", runtime.last_error().c_str());
        return 1;
    }

    json ready = {
        {"ready", true},
        {"sample_rate", runtime.sample_rate()}
    };
    const std::string ready_str = ready.dump();
    if (!send_frame(3, ready_str.data(), static_cast<uint32_t>(ready_str.size()))) {
        return 1;
    }

    std::unordered_map<std::string, CachedWav> wav_cache;
    std::string line;
    std::vector<int16_t> pcm16;

    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;

        json req;
        try {
            req = json::parse(line);
        } catch (const std::exception & e) {
            send_error(std::string("Invalid JSON: ") + e.what());
            continue;
        }

        const std::string text = req.value("text", "");
        if (text.empty()) {
            send_error("Empty text");
            continue;
        }

        VoxCPM2GenerateParams params;
        params.max_steps           = req.value("max_steps", 600);
        params.inference_timesteps = req.value("timesteps", 10);
        params.cfg_value           = req.value("cfg", 2.0f);
        params.temperature         = req.value("temperature", 1.0f);
        params.seed                = req.value("seed", static_cast<uint32_t>(42));

        const std::string ref_path = req.value("reference_wav", "");
        bool write_failed = false;

        auto on_chunk = [&](const std::vector<float> & chunk, bool /*is_final*/) -> bool {
            if (chunk.empty()) return true;
            pcm16.resize(chunk.size());
            for (size_t i = 0; i < chunk.size(); ++i) {
                float s = std::max(-1.0f, std::min(1.0f, chunk[i]));
                pcm16[i] = static_cast<int16_t>(std::lrintf(s * 32767.0f));
            }
            if (!send_frame(1, pcm16.data(), static_cast<uint32_t>(pcm16.size() * sizeof(int16_t)))) {
                write_failed = true;
                return false;
            }
            return true;
        };

        bool ok = false;
        if (!ref_path.empty()) {
            struct stat st{};
            if (::stat(ref_path.c_str(), &st) != 0) {
                send_error("Reference WAV not found: " + ref_path);
                continue;
            }
            auto it = wav_cache.find(ref_path);
            if (it == wav_cache.end() || it->second.mtime != st.st_mtime) {
                CachedWav entry;
                entry.mtime = st.st_mtime;
                if (!load_wav_mono(ref_path, entry.pcm, entry.sr)) {
                    send_error("Failed to load reference WAV: " + ref_path);
                    continue;
                }
                it = wav_cache.insert_or_assign(ref_path, std::move(entry)).first;
            }
            params.reference_sample_rate = it->second.sr;
            ok = runtime.generate_with_clone_streaming(text, it->second.pcm, on_chunk, params);
        } else {
            ok = runtime.generate_streaming(text, on_chunk, params);
        }

        if (write_failed) {
            break;
        }
        if (!ok) {
            send_error("Synthesis failed: " + runtime.last_error());
            continue;
        }
        if (!send_done()) {
            break;
        }
    }

    std::_Exit(0);
}
