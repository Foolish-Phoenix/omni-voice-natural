"""A take's ends tapered (balaur/listening.tapered): it fades in over 10 ms and out over 80 ms instead of stopping
with a click (the user, 2026-12-26). -Stage velvet-pick uses it, so her sample file itself has no sudden stop.

    python -m balaur.taper in.wav out.wav [--dehum]

--dehum: also her low undertone turned down (listening.DEHUM_FILTER), as the reader then does with her readings
"""

import sys

from balaur import listening


def main(argv=None) -> None:
    import soundfile as sf

    args = list(argv if argv is not None else sys.argv[1:])
    dehum = "--dehum" in args
    src, dst = [a for a in args if a != "--dehum"][:2]
    audio, rate = sf.read(src, dtype="float32")
    audio = audio if audio.ndim == 1 else audio.mean(axis=1)
    if dehum:
        audio = listening.dehummed(audio, rate)
    sf.write(dst, listening.tapered(audio, rate), rate, subtype="PCM_16")


if __name__ == "__main__":
    main()
