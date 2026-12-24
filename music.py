"""
Composes the piano piece for the love letter and saves it as music.mp3.
Every sound is made here from sine waves, so there is nothing to license.

    python music.py
"""
import subprocess

import numpy as np

import rose

RATE = 44100
FIRST_BAR = rose.T_SPLIT - 0.05          # the heart splits on the first chord
TOTAL = rose.DURATION - rose.HOLD_TIME
rng = np.random.default_rng(7)

# Fit whole bars between the heart and the moment the letter turns into a rose.
OPENING_BARS = max(1, round((rose.T_DISSOLVE - FIRST_BAR) / 3.2))
BAR = (rose.T_DISSOLVE - FIRST_BAR) / OPENING_BARS
EIGHTH = BAR / 8

dry = np.zeros((int((TOTAL + 4) * RATE), 2))


def hz(note):
    return 440 * 2 ** ((note - 69) / 12)


def add(sound, start, pan):
    i = int(start * RATE)
    sound = sound[:max(len(dry) - i, 0)]
    dry[i:i + len(sound), 0] += sound * np.cos(pan * np.pi / 2)
    dry[i:i + len(sound), 1] += sound * np.sin(pan * np.pi / 2)


def piano(note, start, loud, length=3.5):
    """A soft felt piano: harmonics that die away, high ones first."""
    start += rng.uniform(0, 0.012)                   # tiny human timing
    f = hz(note)
    t = np.arange(int(length * RATE)) / RATE
    sound = np.zeros_like(t)
    for h in range(1, 9):
        fh = f * h * np.sqrt(1 + 0.0004 * h * h)
        if fh > 9000:
            break
        level = np.exp(-0.75 * (h - 1)) * (1.0 if h != 2 else 0.8)
        decay = np.exp(-t * (0.7 + 0.45 * h) * (f / 262) ** 0.45)
        for detune in (-0.35, 0.35):                 # two strings per key
            sound += 0.5 * level * decay * np.sin(2 * np.pi * (fh + detune) * t + rng.uniform(0, 6.28))
    knock = rng.normal(0, 1, len(t)) * np.exp(-t * 90)
    sound += 0.02 * np.convolve(knock, np.ones(40) / 40, "same")
    sound *= np.minimum(t / 0.006, 1) * np.minimum((length - t) / 0.3, 1)
    add(sound * loud, start, 0.35 + 0.30 * (note - 40) / 50)


def strings(notes, start, length, loud):
    """A warm pad that swells in and out under the piano."""
    t = np.arange(int((length + 1.2) * RATE)) / RATE
    shape = np.minimum(t / 1.3, 1) * np.clip((length + 1.2 - t) / 1.6, 0, 1)
    shape = shape ** 1.5
    for k, note in enumerate(notes):
        for detune, pan in ((-0.004, 0.2), (0.0, 0.5), (0.004, 0.8)):
            f = hz(note) * (1 + detune)
            wobble = 0.004 * f / 5 * np.sin(2 * np.pi * 5 * t + k)
            phase = rng.uniform(0, 6.28)
            s = sum(np.sin(h * (2 * np.pi * f * t + wobble) + phase * h) / h ** 1.9 for h in range(1, 6))
            add(s * shape * loud, start, pan)


# name: bass, broken chord, pad
D = (38, [50, 57, 62, 66, 69, 66, 62, 57], [50, 57, 62, 66])
Bm = (35, [47, 54, 59, 62, 66, 62, 59, 54], [47, 54, 59, 62])
G = (31, [43, 50, 55, 59, 62, 66, 62, 59], [43, 50, 59, 62])
DF = (42, [54, 57, 62, 66, 69, 66, 62, 57], [54, 57, 62, 69])
A = (33, [45, 52, 57, 59, 64, 61, 57, 52], [45, 52, 57, 61])

# melody notes as (eighth within the bar, note)
opening = [(D, [(0, 78), (3, 76), (4, 74)]), (Bm, [(0, 73), (2, 74), (5, 78)])]
bloom = [(G, [(0, 83), (3, 81), (4, 78), (6, 81)]),
         (DF, [(0, 81), (3, 78), (4, 76), (6, 74)]),
         (A, [(0, 76), (2, 78), (4, 73), (6, 76)])]

piano(69, FIRST_BAR - 2 * EIGHTH * 0.55, 0.16)       # one quiet note while the letter waits
bars = [opening[i % 2] + (0.62,) for i in range(OPENING_BARS)]
bars += [b + (1.0,) for b in bloom]
start = FIRST_BAR
for (bass, chord, pad), melody, power in bars:
    piano(bass, start, 0.30 * power, 5)
    for k, note in enumerate(chord):
        piano(note, start + k * EIGHTH, (0.15 if k % 2 else 0.18) * power)
    for k, note in melody:
        piano(note, start + k * EIGHTH, 0.30 * power, 4)
    strings(pad, start, BAR, 0.020 if power < 1 else 0.042)
    start += BAR

# The letter breaks into sparkles.
for k, note in enumerate([74, 78, 81, 85, 86, 90, 93, 98]):
    piano(note, rose.T_DISSOLVE + 0.12 * k, 0.07, 2.5)

# Last chord, rolled upward, left to ring.
strings([50, 57, 62, 66], start, 3, 0.040)
for k, note in enumerate([26, 38, 45, 54, 62, 69, 74, 78, 86]):
    piano(note, start + 0.09 * k, 0.24 if k < 8 else 0.14, 5)

# Room reverb: the sound echoed through two seconds of fading noise.
n = int(2.4 * RATE)
room_t = np.arange(n) / RATE
wet = np.zeros_like(dry)
size = 2 ** int(np.ceil(np.log2(len(dry) + n)))
for c in (0, 1):
    noise = np.convolve(rng.normal(0, 1, n), np.ones(12) / 12, "same")
    room = noise * np.exp(-room_t * 2.6) * np.minimum(room_t / 0.02, 1)
    room /= np.sqrt(np.sum(room ** 2))
    wet[:, c] = np.fft.irfft(np.fft.rfft(dry[:, c], size) * np.fft.rfft(room, size), size)[:len(dry)]
mix = (dry + 0.38 * wet)[:int(TOTAL * RATE)]
mix *= 0.80 / np.abs(mix).max()

if __name__ == "__main__":
    cmd = [rose.find_ffmpeg(), "-y", "-loglevel", "error", "-f", "s16le", "-ar", str(RATE), "-ac", "2",
           "-i", "-", "-b:a", "192k", "music.mp3"]
    subprocess.run(cmd, input=(mix * 32767).astype("<i2").tobytes(), check=True)
    print(f"Saved music.mp3 ({TOTAL:.1f}s)")
