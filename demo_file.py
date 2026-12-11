"""Run the turn detector on any wav file, as if it were a live call.

At every pause it prints what the bot would do.
Usage:  python demo_file.py path/to/file.wav [threshold, default 0.5]
Needs only numpy + scipy + onnxruntime (no PyTorch) -> this is the deployable path.
"""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

from features import SR, last_window, load_audio, log_mel
from vad import speech_segments

ROOT = Path(__file__).parent
LISTEN_AFTER_S = 0.1   # same as training: the model hears 100 ms after the speech stops


def main():
    path = sys.argv[1]
    threshold = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
    sess = ort.InferenceSession(str(ROOT / "models" / "turn_detector.onnx"), providers=["CPUExecutionProvider"])
    audio = load_audio(path)
    segs = speech_segments(audio)
    print(f"{Path(path).name}: {len(audio) / SR:.1f} s, {len(segs)} speech parts, threshold {threshold}")

    for i in range(len(segs)):
        end = segs[i][1]
        if i + 1 < len(segs):
            gap = f"pause {(segs[i + 1][0] - end) * 1000:.0f} ms"
        else:
            gap = "final silence"
        cut = min(len(audio), int(round((end + LISTEN_AFTER_S) * SR)))
        logit = sess.run(None, {"logmel": log_mel(last_window(audio, cut))[None]})[0][0]
        p_done = 1 / (1 + np.exp(-logit))
        action = "DONE -> reply now" if p_done >= threshold else "still talking -> keep listening"
        print(f"  {end:5.2f} s  {gap:>16}  P(done) = {p_done:.2f}  {action}")


if __name__ == "__main__":
    main()
