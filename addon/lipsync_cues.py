# SPDX-License-Identifier: GPL-3.0-or-later
"""Lip sync curves without Blender: Rhubarb's mouth cues (or cues made from text alone) and the loudness of the
audio turned into ARKit slider keys, plus the blinks and brow lifts that go with talking."""
import random
import re

import numpy as np


def both(name, v):
    return {name + 'Left': v, name + 'Right': v}


# Rhubarb's mouth shapes (A-F basic, G H X extended) as ARKit slider weights
SHAPES = {
    'X': {},
    'A': {**both('mouthPress', 0.6), 'mouthRollUpper': 0.3, 'mouthRollLower': 0.3, 'mouthClose': 0.1},
    'B': {'jawOpen': 0.08, **both('mouthStretch', 0.3), **both('mouthUpperUp', 0.15), **both('mouthLowerDown', 0.15)},
    'C': {'jawOpen': 0.3, **both('mouthStretch', 0.2), **both('mouthLowerDown', 0.25), **both('mouthUpperUp', 0.1)},
    'D': {'jawOpen': 0.55, **both('mouthLowerDown', 0.25)},
    'E': {'jawOpen': 0.3, 'mouthFunnel': 0.5},
    'F': {'jawOpen': 0.1, 'mouthPucker': 0.85},
    'G': {'mouthRollLower': 0.7, **both('mouthUpperUp', 0.3), 'jawOpen': 0.05},
    'H': {'jawOpen': 0.25, **both('mouthUpperUp', 0.15), 'tongueOut': 0.25},
}
MOUTH = sorted({k for w in SHAPES.values() for k in w})
BLINK = ['eyeBlinkLeft', 'eyeBlinkRight']
BROWS = ['browInnerUp', 'browOuterUpLeft', 'browOuterUpRight']
JAW_OPEN = 0.55
# seconds a mouth shape takes to blend into the next
EASE = 0.06
# the mouth moves a little before the sound is heard; on the beat it reads late
LEAD = 0.035
# cues shorter than this never reach their full shape in real speech
SHORT = 0.07
RATE = 16000

# ARPAbet (CMU dictionary) to Rhubarb shapes, after Rhubarb's own phone rules
PHONES = {
    'AA': 'D', 'AE': 'C', 'AH': 'C', 'AO': 'E', 'AW': 'D', 'AY': 'D', 'EH': 'C', 'ER': 'E', 'EY': 'C', 'IH': 'B',
    'IY': 'B', 'OW': 'E', 'OY': 'E', 'UH': 'F', 'UW': 'F',
    'B': 'A', 'M': 'A', 'P': 'A', 'F': 'G', 'V': 'G', 'L': 'H', 'W': 'F', 'R': 'E', 'Y': 'B',
    'CH': 'B', 'JH': 'B', 'SH': 'B', 'ZH': 'B', 'S': 'B', 'Z': 'B', 'T': 'B', 'D': 'B', 'N': 'B', 'K': 'B', 'G': 'B',
    'NG': 'B', 'HH': 'C', 'TH': 'H', 'DH': 'H',
}
VOWELS = {'AA', 'AE', 'AH', 'AO', 'AW', 'AY', 'EH', 'ER', 'EY', 'IH', 'IY', 'OW', 'OY', 'UH', 'UW'}
# diphthongs end in a second shape
GLIDE = {'AW': 'F', 'AY': 'B', 'OW': 'F', 'OY': 'B', 'EY': 'B'}
LETTERS = {'a': 'C', 'e': 'C', 'i': 'B', 'o': 'E', 'u': 'F', 'y': 'B', 'b': 'A', 'm': 'A', 'p': 'A', 'f': 'G',
           'v': 'G', 'l': 'H', 'w': 'F', 'r': 'E', 'h': 'C'}


def load_dictionary(path):
    words = {}
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            parts = line.split()
            if len(parts) > 1 and '(' not in parts[0]:
                words[parts[0]] = parts[1:]
    return words


def word_shapes(word, words):
    """[(shape, seconds)] for one word at normal speed."""
    phones = words.get(word.lower())
    if phones is None:
        # not in the dictionary (names, made-up words): one shape per letter group
        out = []
        for ch in re.sub(r'(.)\1+', r'\1', word.lower()):
            if ch.isalpha():
                vowel = ch in 'aeiouy'
                out.append((LETTERS.get(ch, 'B'), 0.1 if vowel else 0.06))
        return out
    out = []
    for p in phones:
        p = re.sub(r'\d', '', p)
        if p in VOWELS:
            if p in GLIDE:
                out += [(PHONES[p], 0.09), (GLIDE[p], 0.06)]
            else:
                out.append((PHONES[p], 0.11))
        else:
            out.append((PHONES.get(p, 'B'), 0.06 if PHONES.get(p) != 'A' else 0.07))
    return out


def text_cues(text, words, speed=1.0):
    """Mouth cues [(start, end, shape)] for text with no audio: dictionary phones at an even speaking pace, rests at
    commas and full stops. Returns (cues, sentence starts)."""
    cues, t, starts = [(0.0, 0.15, 'X')], 0.15, [0.15]
    for token in re.findall(r"[A-Za-z']+|[.!?;:,]", text):
        if token in '.!?;:,':
            rest = 0.22 if token == ',' else 0.45
            cues.append((t, t + rest / speed, 'X'))
            t += rest / speed
            if token in '.!?':
                starts.append(t)
            continue
        for shape, dur in word_shapes(token, words):
            dur /= speed
            if cues and cues[-1][2] == shape:
                s, _, _ = cues[-1]
                cues[-1] = (s, t + dur, shape)
            else:
                cues.append((t, t + dur, shape))
            t += dur
        t += 0.02 / speed
    cues.append((t, t + 0.3, 'X'))
    return cues, starts


def levels(samples, fps):
    """Loudness per frame, 0..1 against the line's loud parts, breath and room noise cut."""
    step = RATE / fps
    n = max(1, int(len(samples) / step) + 1)
    rms = np.zeros(n)
    for i in range(n):
        chunk = samples[int(i * step):int((i + 1) * step)]
        if len(chunk):
            rms[i] = np.sqrt(np.mean(chunk.astype(np.float64) ** 2))
    peak = np.percentile(rms[rms > 0], 95) if np.any(rms > 0) else 1.0
    level = np.clip(rms / max(peak, 1e-6), 0, 1)
    level = np.clip((level - 0.1) / 0.9, 0, 1)
    return np.convolve(level, [0.25, 0.5, 0.25], mode='same')


def jaw_keys(level):
    return {'jawOpen': [(float(i), float(v) * JAW_OPEN) for i, v in enumerate(level)] + [(float(len(level)), 0.0)]}


def mouth_keys(cues, fps, level=None):
    """Each shape reached at its cue's start (LEAD early) and held until EASE before the next. With the audio's
    loudness the open shapes open wider on loud syllables and less on quiet ones; closed lips (A) stay closed."""
    keys = {ch: [] for ch in MOUTH}
    for start, end, shape in cues:
        start, end = max(0.0, start - LEAD), max(0.0, end - LEAD)
        f0, f1 = start * fps, end * fps
        ease = min(EASE * fps, (f1 - f0) / 2)
        frames = [f0] + ([f1 - ease] if f1 - ease > f0 + 0.5 else [])
        gain = 1.0
        if level is not None and shape not in ('A', 'X'):
            a, b = int(start * fps), max(int(start * fps) + 1, int(round(end * fps)))
            gain = 0.65 + 0.6 * float(np.mean(level[a:b])) if a < len(level) else 0.65
        if end - start < SHORT and shape != 'A':
            gain *= 0.7
        weights = SHAPES.get(shape, {})
        for ch in MOUTH:
            keys[ch].extend((f, weights.get(ch, 0.0) * gain) for f in frames)
    return keys


def extra_keys(length, fps, seed, level=None, accents=()):
    """Blinks every few seconds and small brow lifts on loud onsets (or at the given accent times, in seconds)."""
    rnd = random.Random(seed)
    keys = {ch: [] for ch in BLINK + BROWS}
    t = rnd.uniform(0.6, 1.6)
    while t < length - 0.3:
        for ch in BLINK:
            keys[ch] += [(t * fps, 0.0), ((t + 0.08) * fps, 1.0), ((t + 0.13) * fps, 1.0), ((t + 0.3) * fps, 0.0)]
        t += rnd.uniform(2.2, 4.8)
    if level is not None:
        accents = []
        last = -10.0
        for i in range(2, len(level)):
            if level[i] > 0.75 and level[i - 2] < 0.45 and i / fps - last > 1.2:
                accents.append(i / fps)
                last = i / fps
    for a in accents:
        up = rnd.uniform(0.18, 0.3)
        for ch in BROWS:
            v = up * (1.0 if ch == 'browInnerUp' else 0.6)
            keys[ch] += [((a - 0.1) * fps, 0.0), ((a + 0.08) * fps, v), ((a + 0.35) * fps, v * 0.8),
                         ((a + 0.75) * fps, 0.0)]
    for ch in keys:
        if keys[ch]:
            keys[ch] = [(0.0, 0.0)] + sorted((max(0.0, f), v) for f, v in keys[ch])
    return {ch: pts for ch, pts in keys.items() if pts}
