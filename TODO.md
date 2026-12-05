# TODO (local notes)

## Known issues (live dictation)

1. **Unwanted text during live speech**
   - Invented text (e.g. "Thank you for watching") and/or stray words on noise.
   - Already added: refine-vs-streaming agreement check, Whisper no-speech filter. Not confirmed fixed.
   - Next: gate audio with Silero VAD before the engines; add a noise/energy threshold.
2. **Sometimes stuck, no output**
   - Suspects: Whisper refinement blocks the loop; endpoint never fires on constant noise; slow first load.
   - Next: run refinement in a background thread; add a "no audio / no result" watchdog; log timings with `-v`.
3. **Skips 1–2 words after a pause**
   - 300 ms pre-roll re-feed added; not confirmed to fix it.
   - Next: try `reset_encoder`, longer pre-roll, or avoid reset (keep one continuous stream); compare other streaming models.

## Enhancements

- `--save-audio` to record a session to WAV, so bugs can be replayed with `--from-file`.
- Show fast final immediately, swap in refined text after (no freeze, no lag).
- Better models: try sherpa-onnx NeMo streaming fast-conformer, Moonshine; Whisper int8/beam 1 for speed.
- Real punctuation/casing model (replace the simple postprocess).
- Hotkey / push-to-talk and typing text into the focused app (Phase 4).
- Custom words/hotwords (names, Indian terms) and a config file for defaults.
- Tests with real recorded audio fixtures (noise, pauses, accents).
