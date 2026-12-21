## Headline findings

1. **Every `neuphonic/*` HF repo is gated (`gated: "auto"`)**, including the GGUFs and the ONNX decoder. Unauthenticated download returns `401 GatedRepo`; you need an HF token plus a click-through (auto-approved).
2. **llama.cpp master no longer has the OuteTTS/WavTokenizer path.** `--model-vocoder` is gone. TTS is now done through `libmtmd` with `llama-server` endpoints `/tts` and `/v1/audio/speech`, and the supported list includes Soprano, Pocket TTS, Phonon, Kokoro and tiny-voca, but not OuteTTS, NeuTTS, Orpheus or Kani. (https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal/tts.md, https://github.com/ggml-org/llama.cpp/blob/master/tools/tts/README.md)
3. **Soprano-1.1-80M has a ready GGUF plus decoder mmproj at `ggml-org/Soprano-1.1-80M-GGUF`** (Apache-2.0, not gated). It needs only about 15.6 tokens per second of audio. Two catches: its decoder consumes LLM hidden states, not token ids, and llama-server does not stream it incrementally.

Everything below was read from HF API metadata, model cards, or source on the default branch today. Items I could not verify are marked.

---

## NeuTTS (Air / Nano / 2E)

Sources: https://github.com/neuphonic/neutts (README, `neutts/neutts.py`, `samples/`), HF API `https://huggingface.co/api/models/neuphonic/<repo>?blobs=true`.

**1. Backbone, params, GGUF**

| Model | GGUF arch | Params (HF metadata) | README "active / emb+active" | Official GGUF files |
|---|---|---|---|---|
| Air | `qwen2` | 747,930,496 | ~360M / ~552M | `neuphonic/neutts-air-q4-gguf`: `neutts-air-Q4_0.gguf` 527,054,304 B; `neuphonic/neutts-air-q8-gguf`: `neutts-air-Q8_0.gguf` 802,658,528 B |
| Nano (en) | `llama` | 228,704,832 | ~120M / ~229M (card: 116.8M / 228.7M) | `neuphonic/neutts-nano-q4-gguf`: `neutts-nano-Q4_0.gguf` 194,600,640 B; `neuphonic/neutts-nano-q8-gguf`: `neutts-nano-Q8_0.gguf` 252,744,384 B |
| 2E (July 2026, emotional, 4 fixed speakers) | `qwen3` | 236,039,680 | ~125M / ~236M | `neuphonic/neutts-2e-q4-gguf`: `neutts-2e-Q4_0.gguf` 300,693,920 B; `neuphonic/neutts-2e-q8-gguf`: `neutts-2e-Q8_0.gguf` 362,936,736 B |

- Nano also has French, German and Spanish variants with the same architecture and their own q4/q8 GGUF repos.
- The Air card says "0.5B LLM backbone". The exact base model name for Nano and 2E is not found; cards say only "compact LM backbone" and `config.json` is gated.
- No NeuTTS variant smaller than Nano/2E exists.

**2. Licence and gating**

- Air: `apache-2.0` (HF tag).
- Nano: HF tag `other`, with a `LICENCE` file; GitHub README calls it "NeuTTS Open License 1.0". That licence allows research and limited commercial use, with a paid licence required at annual revenue of $5M or more (https://github.com/neuphonic/neutts/blob/main/LICENSE).
- 2E: **conflict**. HF tag says `apache-2.0` and the repo has no LICENCE file, but the GitHub README table says "NeuTTS Open License 1.0". Unresolved.
- Gating: `auto` on all repos, as above.

**3. Token rate**

- 50 tokens per second of audio (NeuCodec, 50 Hz, single codebook, one token per frame).
- Output 24 kHz; `hop_length = 480`. Codec input is 16 kHz.

**4. Codec and streaming**

- NeuCodec (`neuphonic/neucodec`), Apache-2.0, FSQ, 0.8 kbps. Full model: `model.safetensors` 2.52 GB, `pytorch_model.bin` 1.16 GB.
- Decoder-only ONNX, CPU-only ("The onnx decoder currently only supports CPU runtimes"):
  - `neuphonic/neucodec-onnx-decoder`: `model.onnx` 782,565,930 B
  - `neuphonic/neucodec-onnx-decoder-int8`: `model.onnx` 312,292,102 B
- The export uses `dynamic_shapes`, so variable-length input should work; I did not run it.
- Streaming is official for GGUF only ("Streaming is not implemented for the torch backend"). Constants from `neutts/neutts.py`, `NeuTTS.__init__`:
  ```
  self.sample_rate = 24_000
  self.max_context = 2048
  self.hop_length = 480
  self.streaming_overlap_frames = 1
  self.streaming_frames_per_chunk = 25
  self.streaming_lookforward = 5
  self.streaming_lookback = 50
  self.streaming_stride_samples = self.streaming_frames_per_chunk * self.hop_length
  ```
- Trigger, in `_infer_stream_ggml`: `len(token_cache[n_decoded_tokens:]) >= self.streaming_frames_per_chunk + self.streaming_lookforward`.
  - First audio needs 30 generated tokens (0.6 s of audio).
  - Each chunk yields 25 frames, which is 12,000 samples or 0.5 s.
  - Each decode re-runs the codec over up to 50 + 1 + 25 + 5 + 1 = 82 tokens.
  - Chunks are joined by `_linear_overlap_add` (triangular cross-fade, 1 frame overlap each side).
  - `token_cache` is seeded with the reference codes, so the first chunk's lookback is the reference audio.
  - The remainder is decoded once at the end.
- A Perth watermark is applied per chunk by default.

**5. Prompt**

- Air and Nano (phoneme input), from `_ggml_prompt`:
  ```
  user: Convert the text to speech:<|TEXT_PROMPT_START|>{ref_phones} {input_phones}<|TEXT_PROMPT_END|>\nassistant:<|SPEECH_GENERATION_START|>{<|speech_N|>... ref codes}
  ```
- 2E (plain text): `<|TEXT_PROMPT_START|>{ref_text}{<|EMOTION|>}{input_text}<|TEXT_PROMPT_END|><|SPEECH_GENERATION_START|>{ref codes}`; without an emotion it is `{ref_text} {input_text}`.
- Stop: the string `<|SPEECH_GENERATION_END|>`. It is the GGUF `eos_token` for Nano and 2E; for Air the GGUF eos is `<|im_end|>`, so pass the stop string explicitly.
- Sampling: temperature 1.0, top_k 50. `n_ctx` 2048, about 30 s including the reference.
- The official code sends this as a plain text completion via llama-cpp-python, so llama-server `/completion` should work the same way. That is my inference, not tested.
- Reference voice is required (2E uses its bundled speakers). The codes go in the prompt after the input text, so `cache_prompt` cannot reuse them across different inputs; every request re-prefills them.
- Precomputed codes ship in the repo as `samples/{dave,jo,emily,paul,sophie,steven,greta,juliette,mateo}.pt` with matching `.txt`. Code counts, which I measured from tensor byte sizes (int32):

  | Sample | Codes | Seconds |
  |---|---|---|
  | sophie | 175 | 3.5 |
  | steven | 258 | 5.2 |
  | paul | 286 | 5.7 |
  | dave | 372 | 7.4 |
  | emily | 402 | 8.0 |
  | jo | 653 | 13.1 |

  Typical prompt is therefore roughly 200–700 code tokens plus text.
- Phonemization: espeak-ng is required for Air and Nano (`phonemizer` EspeakBackend; the pip wheel bundles libespeak-ng). 2E needs none ("Input Format: text — no phonemizer or system dependencies required").

**6. CPU numbers** (GitHub README, llama-bench, Q4_0, 500 prefill + 250 generated, backbone only, codec excluded)

| Device | Air | Nano |
|---|---|---|
| Ryzen 9 HX 370, 16 threads | 119 tok/s | 221 tok/s |
| iMac M4 | 111 tok/s | 195 tok/s |
| Galaxy A25, 6 threads | 20 tok/s | 45 tok/s |

- No RTF is published for a 2-core machine. Nano needs 50 tok/s per stream, so several concurrent real-time streams on 2 Zen cores is doubtful (my inference).
- No 2E benchmark found.

---

## OuteTTS

Sources: HF cards `OuteAI/*`, https://github.com/edwko/OuteTTS (Apache-2.0 code), llama.cpp tag b4800 `examples/tts/`.

| Model | Base / arch | Params | Licence | Q4_0 / Q4_K_M / Q8_0 (bytes) |
|---|---|---|---|---|
| OuteTTS-0.1-350M | "Oute3-350M-DEV", `llama` arch | 361,992,064 | CC-BY-4.0 | 236,347,424 / 275,778,592 / 387,047,456 |
| OuteTTS-0.2-500M | Qwen2.5-0.5B | 499,193,728 | CC-BY-NC-4.0 | 357,753,472 / 403,406,464 / 536,666,752 |
| OuteTTS-0.3-500M | Qwen2.5-0.5B | 499,193,728 | CC-BY-SA-4.0 | 357,753,600 / 403,406,592 / 536,666,880 |
| Llama-OuteTTS-1.0-1B | `llama` arch | 1,248,397,312 | CC-BY-NC-SA-4.0 | 781,403,104 / 818,168,800 / 1,334,604,768 |
| OuteTTS-1.0-0.6B | Qwen3-0.6B | 602,013,696 | Apache-2.0 | 386,603,136 / 401,741,952 / 645,928,576 |

- GGUF repos are `OuteAI/<name>-GGUF`, files named `<name>-<quant>.gguf`. None are gated.
- **Token rate, 0.1–0.3:** WavTokenizer at 75 tokens per second of audio, 24 kHz. Each word also emits text, a `<|t_x.xx|>` duration token, `<|code_start|>`, `<|code_end|>` and a newline, so the LLM generates roughly 85–90 tok/s (the overhead figure is my estimate).
- **Token rate, 1.0:** DAC (`ibm-research/DAC.speech.v1.0`), two codebooks `<|c1_N|><|c2_N|>` at 75 fps, so 150 tok/s plus per-word features. The card says "around 42 seconds ... approximately 8,192 tokens", which is about 195 tok/s. This is far too slow for your CPU.
- **Codecs:**
  - WavTokenizer: MIT. `ggml-org/WavTokenizer` has `WavTokenizer-Large-75-F16.gguf` (130,186,688 B) and `Q5_1` (73,319,616 B), but these are usable only with older llama.cpp. `OuteAI/wavtokenizer-large-75token-interface` has `decoder/decoder_model.pt` at 260 MB.
  - DAC ONNX: `OuteAI/DAC-speech-v1.0-ONNX` `onnx/decoder_model.onnx` 209.6 MB, licence CDLA-Permissive-2.0.
- **Streaming decode:** not found in official code. The old llama.cpp script `tts-outetts.py` generates everything (`n_predict: 1024`, `top_k: 16`), then calls the vocoder server `/embeddings` once. Its constants are `n_fft = 1280`, `n_hop = 320`, `n_win = 1280`, sample rate 24000. Codes are extracted with `t - 151672 for t in codes if t >= 151672 and t <= 155772`.
- **Old llama-server setup (b4800 README):** two servers, one for the LLM and one for `wavtokenizer --embeddings --pooling none`. This requires pinning an old tag.
- **Prompt, v0.2:**
  ```
  <|im_start|>\n<|text_start|>word<|text_sep|>word...<|text_end|>\n<|audio_start|>\n
  ```
  followed by speaker lines `word<|t_0.08|><|code_start|><|257|>...<|code_end|>`.
- **Prompt, v1.0:** `{bos}\n<|text_start|>{text}<|text_end|>\n<|audio_start|>\n` plus global features and per-word blocks.
- The speaker reference is optional but recommended. Default speakers ship in the pip package (for example `en_male_1`, `EN-FEMALE-1-NEUTRAL`); exact file paths not checked.
- No espeak. End token is `<|audio_end|>` / `<|im_end|>`.
- v1.0 requires a repetition penalty of 1.1 over a 64-token window.
- **CPU RTF:** none found. The card has only an image, `rtf.png`, of batched benchmarks.

---

## Orpheus (`canopylabs/orpheus-3b-0.1-ft`)

Sources: HF API, https://github.com/canopyai/Orpheus-TTS/blob/main/orpheus_tts_pypi/orpheus_tts/decoder.py and `engine_class.py`.

- **Backbone:** Llama-3.2-3B-Instruct. Safetensors total is 3,782,986,752 params, about 3.78B rather than 3.3B.
- **Licence / gating:** Apache-2.0 tag; gated `auto` (the README returns 401 unauthenticated).
- **GGUF:** no official one in the canopylabs org. The GitHub README points to `additional_inference_options/no_gpu/README.md` for llama.cpp.
- **Token rate:** 7 tokens per SNAC frame. A frame is 2048 samples at 24 kHz (11.72 Hz), so about 82 tok/s.
- **Codec:** `hubertsiuzdak/snac_24khz`, MIT, 79.5 MB, runs on CPU. A community ONNX exists at `onnx-community/snac_24khz-ONNX` (`decoder_model.onnx` 52.6 MB).
- **Streaming (your recollection is correct)**, from `decoder.py`:
  ```
  if count % 7 == 0 and count > 27:
      buffer_to_proc = buffer[-28:]
      audio_samples = convert_to_audio(buffer_to_proc, count)
  ...
  audio_slice = audio_hat[:, :, 2048:4096]
  ```
  - First audio after 28 tokens (4 frames).
  - Then every 7 tokens it re-decodes the last 28 and emits one 2048-sample slice (85 ms).
  - Token id mapping: `int(number_str) - 10 - ((index % 7) * 4096)` from `<custom_token_N>`.
- **Prompt:** token 128259, then the tokens of `"{voice}: {prompt}"`, then 128009, 128260, 128261, 128257. `stop_token_ids = [49158]`, temperature 0.6, top_p 0.8, repetition_penalty 1.3, max_tokens 1200.
- No reference audio and no espeak. Voice list in code: zoe, zac, jess, leo, mia, julia, leah (default argument "tara").
- **CPU RTF:** none found. It is not viable on your VM (3.8B at 82 tok/s).

---

## Kani-TTS (nineninesix)

Sources: HF cards, https://github.com/nineninesix-ai/kani-tts/blob/main/examples/basic/config.py.

- **Models:** `kani-tts-370m`, `kani-tts-400m-en` (369,847,040 params) and `kani-tts-2-en` (369,977,088). Backbone is LiquidAI LFM2-350M.
- **GGUF:** none official (only MLX variants).
- **Licence:** metadata says `other` / `lfm1.0` (LFM licence), but the card body says "Apache 2.0". Conflict. Not gated.
- **Codec:** `nvidia/nemo-nano-codec-22khz-0.6kbps-12.5fps`, NVIDIA Open Model License, a 421 MB `.nemo` file that needs the NeMo toolkit. No official ONNX found.
- **Token rate:** 12.5 fps × 4 codebooks = 50 tok/s, 22,050 Hz.
- **Streaming constants** (`config.py`):
  ```
  CHUNK_SIZE = 25  # Number of new frames to output per iteration
  LOOKBACK_FRAMES = 15  # Number of frames to include from previous context
  ```
  First audio after 100 tokens (2.0 s of audio).
- **Prompt:** `[START_OF_HUMAN] + text ids + [END_OF_TEXT, END_OF_HUMAN]`, eos `END_OF_AI`, with `TOKENIZER_LENGTH = 64400`. Speaker is selected by name; kani-tts-2 uses a speaker embedding, which is not a plain token prompt.
- No espeak.
- **CPU RTF:** none. Only GPU figures ("~1 second to generate 15 seconds" on an RTX 5080; kani-2 "RTF ~0.2").
- Newer `gepard-1.0/1.1` is about 555.7M (Qwen3.5), samples 32 FSQ channels per step through custom heads, has no GGUF, and is vLLM-oriented. Not suitable.

---

## Soprano (`ekwek/Soprano-1.1-80M`, `ekwek/Soprano-80M`)

Sources: HF card and config, https://github.com/ekwek1/soprano/blob/main/soprano/tts.py, llama.cpp `tools/mtmd/mtmd-helper-gen.cpp`.

- **Backbone:** `Qwen3ForCausalLM`, 17 layers, hidden 512, 4 heads, vocab 8192, `max_position_embeddings` 1024; 79,714,048 params.
- **Licence / gating:** Apache-2.0, not gated.
- **GGUF:** none from the author. `ggml-org/Soprano-1.1-80M-GGUF` (the llama.cpp org, auto-converted; Apache-2.0, not gated) has:
  - `Soprano-1.1-80M-Q8_0.gguf` 84,921,216 B
  - `Soprano-1.1-80M-F32.gguf` 319,015,808 B
  - `mmproj-Soprano-1.1-80M-F16.gguf` 60,821,216 B (the Vocos decoder)
  - No Q4.
- **Run:** `llama serve -hf ggml-org/Soprano-1.1-80M-GGUF`, then POST `/tts` or `/v1/audio/speech`.
- **Token rate:** `self.TOKEN_SIZE = 2048 # Number of samples per audio token` at 32 kHz gives 15.625 tokens per second of audio.
- **Decoder:** Vocos, `decoder.pth` 121 MB (57.9 MB for v1.0), runs on CPU. It takes the LLM's 512-dimensional last hidden states, not token ids, so you cannot use `/completion` plus an external decoder.
- **Official streaming** (`tts.py`):
  ```
  self.RECEPTIVE_FIELD = 4 # Decoder receptive field
  self.TOKEN_SIZE = 2048 # Number of samples per audio token
  ...
  hidden_states_buffer = hidden_states_buffer[-(2*self.RECEPTIVE_FIELD+chunk_size):]
  if finished or len(hidden_states_buffer) >= self.RECEPTIVE_FIELD + chunk_size:
  ```
  With the default `chunk_size=1`, first audio comes after 5 tokens and each chunk is 2048 samples (64 ms).
- **llama.cpp does not stream it:** the code comment reads "the decoder needs the whole utterance, so the audio comes out in one chunk after flush()".
- **Prompt:** `[STOP][TEXT]{text}[START]`, eos `[STOP]`. Official defaults are temperature 0.0, top_p 0.95, repetition_penalty 1.2.
- Single fixed voice, no reference audio, no espeak. English only. It needs normalized text; the official package splits sentences and merges those under 30 characters.
- **CPU claims** (card): "Up to 20x real-time on CPU", "<250 ms" streaming latency on CPU. Hardware is unspecified.

---

## Others seen (not token-LM, but in llama-server with ggml-org GGUFs, Apache-2.0, not gated)

- **`ggml-org/phonon-31m-en-GGUF`** (Gradium Phonon, built on Pocket TTS): `phonon-31m-en-Q8_0.gguf` 22.4 MB plus `mmproj-phonon-31m-en-F32.gguf` 71.6 MB.
  - A flow-matching transformer predicts one 80 ms latent frame per step (12.5 steps/s); Mimi decoder; 24 kHz; preset voices.
  - llama.cpp streams it incrementally ("streaming: only return audio produced since the previous call").
  - Its card says it needs a build including PR #34439.
- **`ggml-org/Kokoro-82M-GGUF` and `ggml-org/tiny-voca-GGUF`:** non-autoregressive, so not relevant to a token-rate experiment.
- I found no other sub-300M token-emitting LLM TTS with an author-official GGUF.

---

## Comparison

| Model | Backbone params | Tok/s of audio | Official GGUF | Licence | Gated | CPU decoder from official weights | First audio after |
|---|---|---|---|---|---|---|---|
| Soprano-1.1-80M | 80M | 15.6 | ggml-org (Q8, F32 + mmproj), not author | Apache-2.0 | No | Yes, in mmproj (hidden-state input) | 5 tokens officially; whole utterance in llama-server |
| NeuTTS Nano | 229M (117M active) | 50 | Author Q4_0 195 MB / Q8_0 253 MB | NeuTTS Open License 1.0 | Yes (auto) | ONNX 783 MB / int8 312 MB | 30 tokens; 25-frame chunks |
| NeuTTS 2E | 236M (125M active) | 50 | Author Q4_0 301 MB / Q8_0 363 MB | Conflict: Apache-2.0 tag vs NeuTTS Open License | Yes (auto) | Same | Same |
| NeuTTS Air | 748M (552M; 360M active) | 50 | Author Q4_0 527 MB / Q8_0 803 MB | Apache-2.0 | Yes (auto) | Same | Same |
| OuteTTS-0.1-350M | 362M | ~85–90 | Author, Q4_K_M 276 MB | CC-BY-4.0 | No | WavTokenizer GGUF (old llama.cpp) or .pt | No official streaming |
| OuteTTS-0.2 / 0.3-500M | 499M | ~85–90 | Author | CC-BY-NC / CC-BY-SA | No | Same | None |
| OuteTTS-1.0-0.6B | 602M | ~195 | Author | Apache-2.0 | No | DAC ONNX 210 MB | None |
| Kani-TTS 370M | 370M | 50 | None | lfm1.0 vs "Apache" conflict | No | NeMo `.nemo` only | 100 tokens |
| Orpheus 3B | 3.78B | ~82 | None | Apache-2.0 | Yes (auto) | SNAC PyTorch 79 MB | 28 tokens |

## Recommendation

**Soprano-1.1-80M via `ggml-org/Soprano-1.1-80M-GGUF`** is the only candidate that meets all five of your criteria: it runs in llama-server from a ready GGUF, is Apache-2.0, is not gated, has the smallest backbone, and its decoder is converted from the official `decoder.pth` and runs on CPU. At 15.6 tok/s per stream it has by far the most headroom; given your 35 tok/s for a 0.5B model, an 80M model should manage many real-time streams (my inference).

It has four catches:
- The GGUF is from the llama.cpp org, not from the model author.
- llama-server returns Soprano audio only at the end of an utterance. For chunk-level deadlines you would send one sentence per request.
- There is no token-level client-side decode, because the decoder needs hidden states.
- It needs a recent llama.cpp build with `/tts`. The repo's latest release tag is `v1.2.0` (2026-12-16); I did not confirm which build first included Soprano.

**If the experiment needs raw codec tokens from `/completion` with client-side chunked decoding, use NeuTTS Nano Q4_0** with `neucodec-onnx-decoder-int8`. The cost is the HF auto-gate, a non-OSI licence, espeak-ng, a 175–650 token reference prefill on every request, and a 50 tok/s requirement that is marginal for more than one or two streams on two cores. NeuTTS 2E avoids espeak, but its licence is unclear.

**Not verified:**
- Whether `/tts` requests run concurrently across `-np` slots.
- Actual tok/s on your VM for any model.
- The ONNX decoder with variable-length chunks.
- The NeuTTS 2E licence.
- Base-model identity for Nano and 2E.