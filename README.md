# open-dict

Lightweight, reusable, **fully local** speech-to-text. Audio never leaves your machine.


## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[whisper,live,dev]'
```

The Whisper model is downloaded once on first use, then runs offline.

## CLI reference

```text
open-dict [-v] <command> [options]
```

Commands: [`live`](#open-dict-live) · [`transcribe`](#open-dict-transcribe) · [`models`](#open-dict-models) · [`devices`](#open-dict-devices)

| Global option | Meaning |
|---|---|
| `-v`, `--verbose` | Show logs (model loading, refinement decisions, warnings). Goes **before** the command: `open-dict -v live`. |
| `-h`, `--help` | Help. Works on every command, e.g. `open-dict live --help`. |

### First-time setup

```bash
open-dict models download          # one-time ~310 MB download, then fully offline
open-dict live                     # start dictating
```

### `open-dict live`

Live dictation from the microphone. Partial text updates in place as you speak; a
pause commits the sentence. **Ctrl-C** stops and flushes pending text. macOS asks
for microphone permission for your terminal the first time.

| Option | Default | Meaning |
|---|---|---|
| `-p`, `--provider NAME` | `sherpa` | Streaming engine. Only `sherpa` supports live audio. |
| `-m`, `--model NAME_OR_PATH` | `zipformer-en` | Streaming model: a name from `open-dict models list`, or a path to a model folder. |
| `--device INDEX_OR_NAME` | system default mic | Input device. List them with `open-dict devices`. |
| `--refine [MODEL]` | off | Re-transcribe each finished sentence with local Whisper for better accuracy (accents, punctuation, casing). Bare `--refine` uses `small` (~460 MB one-time download). Other sizes: `tiny`, `base`, `medium`, `large-v3`. |
| `-l`, `--language CODE` | `en` | Language Whisper assumes when refining. |
| `--pause SECONDS` | `0.6` | Silence that ends a sentence. Lower = snappier but may split a sentence at thinking pauses; higher = fewer splits but slower finals. |
| `--raw` | off | Skip the casing/period clean-up and print the engine's text as is. |
| `--json` | off | Print one JSON event per line (`kind`, `text`, `start`, `end`) instead of formatted text. |
| `--from-file WAV` | – | Testing aid: feed a 16-bit WAV file through the live pipeline instead of the mic. |
| `--realtime` | off | With `--from-file`, play at real speed. |

```bash
open-dict live                                  # fast, local, instant partials
open-dict live --refine                         # best accuracy (Whisper small), finals arrive a moment later
open-dict live --refine base                    # lighter/faster refinement
open-dict live --refine --pause 0.4             # snappier sentence commits
open-dict live --device 2                       # pick a specific microphone
open-dict live --raw                            # unformatted engine output
open-dict live --json > events.jsonl            # machine-readable events
open-dict -v live --refine                      # debug: see why refinements were accepted/rejected
open-dict live --from-file speech.wav           # try it without a mic
```

### `open-dict transcribe`

Transcribe a recorded audio file (wav, mp3, m4a, flac, ogg, opus, aac, webm, mp4).

| Option | Default | Meaning |
|---|---|---|
| `file` | required | Path to the audio file. |
| `-p`, `--provider NAME` | `whisper` | Engine. Only `whisper` supports files. |
| `-m`, `--model NAME` | `base` | Whisper model: `tiny`, `base`, `small`, `medium`, `large-v3`, … (downloaded on first use). |
| `-l`, `--language CODE` | auto-detect | Language code such as `en`, `hi`, `es`. |
| `--json` | off | Print the text plus timestamped segments as JSON. |

```bash
open-dict transcribe meeting.mp3
open-dict transcribe meeting.mp3 -m small -l en
open-dict transcribe interview.m4a --json > interview.json
```

### `open-dict models`

Manage the local streaming models used by `live`.

| Subcommand | Meaning |
|---|---|
| `models list` | Show known models, size, and whether each is installed. |
| `models download [NAME]` | Download a model (default `zipformer-en`). One-time, then offline. |

| Model | Size | Notes |
|---|---|---|
| `zipformer-en` (default) | ~310 MB | Best English accuracy of the small models. |
| `zipformer-en-20m` | ~128 MB | Smaller and faster, less accurate. |

```bash
open-dict models list
open-dict models download
open-dict models download zipformer-en-20m
open-dict live -m zipformer-en-20m
```

Models are stored in `~/.cache/open-dict/models`; set `OPEN_DICT_MODELS=/some/dir` to change it.
Whisper models (used by `--refine` and `transcribe`) are cached by `faster-whisper` on first use.

### `open-dict devices`

List audio input devices (the numbers to use with `live --device`).

```bash
open-dict devices
# 0: MacBook Pro Microphone
```

### Tips

- **Words missing or invented?** Run `open-dict -v live --refine` and watch the warnings.
- **Lag after you stop talking?** Lower `--pause`, or use `--refine base`, or drop `--refine`.
- **Sentences getting split?** Raise `--pause` (try `0.8`).

## Library

```python
from open_dict import Transcriber, TranscriptionOptions

t = Transcriber("whisper", TranscriptionOptions(language="en"))
print(t.transcribe_file("audio.wav").text)

for event in t.stream_file("audio.wav"):   # same event shape live dictation will use
    print(event.kind, event.text, event.start, event.end)
```

```python
from open_dict import LiveTranscriber, EventKind

for event in LiveTranscriber("sherpa", refiner="whisper").stream():   # default microphone
    print(event.kind.value, event.text)               # partial ... partial ... final
```

## Adding a provider

Subclass `open_dict.Provider`, implement `transcribe_file` and/or `transcribe_stream`, and call
`register_provider("name", factory)`. Providers must run on-device.

## Tests

```bash
pytest
```
