"""Minimal usage: python examples/transcribe_file.py audio.wav"""
import sys

from open_dict import Transcriber

result = Transcriber("whisper").transcribe_file(sys.argv[1])
print(result.text)
