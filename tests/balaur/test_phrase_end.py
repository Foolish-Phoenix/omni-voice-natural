import numpy as np

from balaur import phrase_end

RATE = 16000


def tone(start_hz, end_hz, seconds):
    t = np.arange(int(RATE * seconds)) / RATE
    hz = np.linspace(start_hz, end_hz, len(t))
    return 0.5 * np.sin(2 * np.pi * np.cumsum(hz) / RATE)


def phrases(ending_hz):
    gap = np.zeros(int(RATE * 0.3))
    flat = tone(200, 200, 1.2)
    return np.concatenate([flat, tone(200, ending_hz, 0.3), gap] * 3 + [flat])


def test_a_lifted_phrase_end_reads_as_a_rise_and_a_falling_one_as_a_fall():
    lifted = phrase_end.phrase_ends(phrases(260), RATE)
    falling = phrase_end.phrase_ends(phrases(160), RATE)
    assert len(lifted) == 3 and all(e > 1 for e in lifted)
    assert len(falling) == 3 and all(e < -1 for e in falling)
