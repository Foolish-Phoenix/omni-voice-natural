import numpy as np

from balaur import qwen_server as qs

RATE = qs.RATE


def tone(seconds, amp=0.3, hz=180):
    t = np.arange(int(RATE * seconds)) / RATE
    return (amp * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def test_quotes_tags_and_long_pieces_become_units():
    got = qs.units('She smiled. "Stay," he murmured. "Just until the rain stops."')
    assert got == [("She smiled.", qs.PIECE_GAP_S), ('"Stay," he murmured. "Just until the rain stops."', 0.0)]
    long = " ".join(["This is one quite ordinary sentence of the story."] * 8)
    parts = qs.units(long, limit=120)
    assert len(parts) > 1 and all(len(p) <= 120 for p, _ in parts)
    assert [g for _, g in parts][:-1] == [qs.SENTENCE_GAP_S] * (len(parts) - 1) and parts[-1][1] == 0.0
    assert qs.units("   ") == []


def test_long_pauses_are_shortened_short_ones_kept():
    audio = np.concatenate([tone(1), np.zeros(int(RATE * 1.2), np.float32), tone(1),
                            np.zeros(int(RATE * 0.3), np.float32), tone(1)])
    out = qs.cap_pauses(audio)
    assert abs((len(audio) - len(out)) / RATE - (1.2 - qs.MAX_PAUSE_S)) < 0.05


def test_a_shouted_or_stumbling_take_is_at_fault():
    text = "one two three four five six seven eight nine ten eleven twelve"
    calm = tone(4)
    voice_db = qs.loudness(calm)
    assert qs.fault(text, calm, voice_db) == 0
    assert qs.fault(text, tone(4, amp=0.95), voice_db) > 0          # about 10 dB louder: shouted
    gap = np.concatenate([tone(2), np.zeros(int(RATE * 2.5), np.float32), tone(2)])
    assert qs.fault(text, gap, voice_db) > 0                         # a 2.5 s stumble
    assert qs.fault(text, tone(12), voice_db) > 0                    # 60 wpm: far too slow


def test_the_narrator_stands_in_for_lyra():
    assert qs.wanted("lyra-ov") == qs.NARRATOR
    assert qs.wanted("bank-f12") == "bank-f12"


def test_pieces_are_read_together_and_only_faulty_ones_again():
    calls = []

    class Fake:
        def generate_voice_clone(self, text, language, voice_clone_prompt, **sampling):
            calls.append(list(text))
            # the second piece is shouted the first time only
            loud = [0.95 if (t == "two" and len(calls) == 1) else 0.3 for t in text]
            return [tone(2, amp=a) for a in loud], RATE

    qs.state["model"] = Fake()
    out = qs.read_pieces(["one", "two", "three"], ["prompt"], qs.loudness(tone(2)))
    assert calls == [["one", "two", "three"], ["two"]]
    assert len(out) == 3
    qs.state["model"] = None


def test_one_by_one_when_asked():
    calls = []

    class Fake:
        def generate_voice_clone(self, text, language, voice_clone_prompt, **sampling):
            calls.append(list(text))
            return [tone(2) for _ in text], RATE

    qs.state["model"], before = Fake(), qs.BATCH
    qs.BATCH = 1
    qs.read_pieces(["one", "two", "three"], ["prompt"], qs.loudness(tone(2)))
    assert calls == [["one"], ["two"], ["three"]]
    qs.BATCH, qs.state["model"] = before, None


def test_words_she_says_wrong_are_respelled():
    assert qs.said("Agatha smiled at agatha's cat.") == "Aggatha smiled at aggatha's cat."
    assert qs.said("Close the door, then she would close it again.") == "Cloze the door, then she would cloze it again."
    assert qs.said("She was so close to him, close enough, and came close behind.") == \
        "She was so cloase to him, cloase enough, and came cloase behind."
    assert qs.said("He tried to close the gap.") == "He tried to cloze the gap."
    assert qs.said("He stood close by. Close, now.") == "He stood cloase by. Cloase, now."


def test_a_shortened_pause_dips_to_silence_at_its_cut():
    rate = qs.RATE
    t = np.arange(int(rate * 3)) / rate
    voice = (t < 0.75) | (t > 2.25)
    audio = np.where(voice, 0.5 * np.sin(2 * np.pi * 220 * t), 0.002 * np.sin(2 * np.pi * 3000 * t)).astype(np.float32)
    out = qs.cap_pauses(audio, rate, 0.3)
    assert len(out) < len(audio) - rate
    quiet = out[int(0.8 * rate):int(0.95 * rate)]
    assert np.abs(np.diff(quiet)).max() < 0.004


def test_lean_reads_a_request_in_one_go_quotes_and_all():
    text = "\u201cStay,\u201d she said softly. He did not move,  and the room went quiet."
    assert qs.lean_units(text) == [("\u201cStay,\u201d she said softly. He did not move, and the room went quiet.", 0.0)]
    long = " ".join(["The road wound down through the dark pines, narrow and slow."] * 20)
    parts = qs.lean_units(long)
    assert len(parts) > 1 and all(len(p) <= qs.LEAN_MAX_CHARS for p, _ in parts)
    assert parts[-1][1] == 0.0 and all(g == qs.LEAN_GAP_S for _, g in parts[:-1])


def test_lean_reads_once_unless_broken_and_keeps_her_ending():
    calls = []
    rate = qs.RATE

    class Fake:
        def generate_voice_clone(self, text, language, voice_clone_prompt, **sampling):
            calls.append(list(text))
            t = np.arange(int(rate * 3)) / rate
            # three seconds of voice, a soft tail, then silence
            wav = np.where(t < 2.5, 0.3 * np.sin(2 * np.pi * 200 * t), 0.0).astype(np.float32)
            wav[int(2.5 * rate):int(2.6 * rate)] = 0.01
            return [wav for _ in text], rate

    qs.state["model"] = Fake()
    text = "She walked slowly down the long road toward the quiet house."  # 11 words in 2.6 s: a normal pace
    out = qs.read_pieces([text], ["prompt"], qs.loudness(np.full(rate, 0.3)), lean=True)
    assert calls == [[text]]                                     # one take: nothing plainly wrong
    assert len(out[0]) / rate >= 2.6 + qs.EDGE_END_S - 0.05     # her ending and a little after it kept
    assert abs(out[0][-1]) < 1e-3                                # faded out
    qs.state["model"] = None


def test_lean_is_the_default_mode():
    assert qs.MODE == "lean"


def test_a_word_before_a_pause_trails_off_instead_of_stopping():
    rate = qs.RATE
    t = np.arange(int(rate * 2.5)) / rate
    # a word that stops dead at 1.0 s, a pause, a word from 1.6 s
    audio = np.where((t < 1.0) | (t > 1.6), 0.5 * np.sin(2 * np.pi * 220 * t), 0.0).astype(np.float32)
    out = qs.fade_into_pauses(audio, rate)
    level = lambda x, a, b: float(np.sqrt(np.mean(x[int(a * rate):int(b * rate)] ** 2)))
    assert level(out, 0.5, 0.8) == level(audio, 0.5, 0.8)           # the phrase itself is untouched
    assert level(out, 0.985, 1.0) < 0.5 * level(audio, 0.985, 1.0)  # its last moment eases down
    assert level(out, 2.0, 2.3) == level(audio, 2.0, 2.3)


def test_flow_parts_are_two_sentences():
    assert qs.flow_units("One. Two? Three! Four. Five.") == ["One. Two?", "Three! Four.", "Five."]


def test_flow_judge_flags_a_swing_only_against_enough_history():
    calm = {"pitch": 10.0, "spread": 2.0, "wpm": 165.0, "loud": -20.0}
    history = [dict(calm, pitch=10.0 + d) for d in (-0.2, 0.0, 0.2, 0.1)]
    assert qs.deviation(calm, history[:2]) == 0.0                  # too little history yet
    assert qs.deviation(calm, history) == 0.0
    assert qs.deviation(dict(calm, pitch=14.0), history) > 0       # four semitones up: a swing
    assert qs.deviation(dict(calm, wpm=230.0), history) > 0        # rushed


def test_flow_reads_each_part_with_the_last_one_as_context():
    rate = qs.RATE
    prompts, texts = [], []

    class Item:
        ref_spk_embedding = "her"

    class Fake:
        def create_voice_clone_prompt(self, ref_audio, ref_text):
            prompts.append(ref_text)
            return [Item()]

        def generate_voice_clone(self, text, language, voice_clone_prompt, **sampling):
            texts.append(text[0])
            t = np.arange(int(rate * 0.4 * len(text[0].split()))) / rate
            return [(0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)], rate

    qs.state["model"] = Fake()
    qs.voices["test-voice"] = ([Item()], qs.loudness(np.full(rate, 0.3)))
    qs.samples["test-voice"] = (np.zeros(rate, dtype=np.float32), "Her sample words.")
    qs.flows.pop("test-voice", None)
    out = qs.read_flow("She walked down the road. It was late. The house was dark. She went in.", "test-voice")
    # plain flow: each part read once
    assert texts == ["She walked down the road. It was late.", "The house was dark. She went in."]
    # flow-altered: the first part read twice (no context yet), the second once; both first takes start the judge
    texts.clear(), prompts.clear()
    qs.flows.pop("test-voice", None)
    qs.read_flow("She walked down the road. It was late. The house was dark. She went in.", "test-voice", altered=True)
    assert texts == ["She walked down the road. It was late."] * 2 + ["The house was dark. She went in."]
    assert len(qs.flows["test-voice"].history) == 3
    assert prompts == ["Her sample words. She walked down the road. It was late."]   # the second part's context
    assert len(out) > 0
    # the server asking for the same paragraph again reads it from the same place, not after itself
    texts.clear(), prompts.clear()
    qs.read_flow("She walked down the road. It was late. The house was dark. She went in.", "test-voice")
    assert texts[0] == "She walked down the road. It was late." and prompts[0] == "Her sample words. She walked down the road. It was late."
    qs.sample_measures.pop("test-voice", None)
    for d in (qs.voices, qs.samples, qs.flows):
        d.pop("test-voice", None)
    qs.state["model"] = None


def test_lean_reads_a_rushed_take_again_and_slows_the_best_one():
    rate = qs.RATE
    calls = []
    text = " ".join(["word"] * 30)
    ref = {"pitch": 5.0, "spread": 0.0, "wpm": 168.0, "loud": -20.0}

    class Fake:
        def generate_voice_clone(self, text, language, voice_clone_prompt, **sampling):
            calls.append(1)
            t = np.arange(int(rate * 8.0)) / rate      # 30 words in 8 s: 225 wpm, rushed
            return [(0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32) for _ in text], rate

    qs.state["model"] = Fake()
    out = qs.read_pieces([text], ["prompt"], qs.loudness(np.full(rate, 0.3)), lean=True, ref=ref)
    assert len(calls) == qs.LEAN_TAKES                  # read again each time: always rushed
    seconds = len(out[0]) / rate
    assert seconds > 8.0 / qs.LEAN_SLOWEST - 0.4        # slowed, by 10% at most
    qs.state["model"] = None


def test_a_long_word_held_on_one_pitch_counts_as_flat_and_a_gliding_one_does_not():
    rate = qs.RATE
    t = np.arange(int(rate * 0.7)) / rate
    gap = np.zeros(int(rate * 0.3), dtype=np.float32)
    held = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    glide = (0.3 * np.sin(2 * np.pi * 240 * t - 2 * np.pi * 60 * t * t / 0.7)).astype(np.float32)   # 240 Hz down to 180
    assert qs.flat_stretches(np.concatenate([gap, held, gap])) == 1
    assert qs.flat_stretches(np.concatenate([gap, glide, gap])) == 0


def test_a_click_in_a_pause_is_quietened_but_a_hard_consonant_before_a_word_is_kept():
    rate = qs.RATE
    rng = np.random.default_rng(1)
    hush = (0.0002 * rng.standard_normal(rate)).astype(np.float32)
    click = hush.copy()
    click[12000:12010] = 0.05                                    # a 0.4 ms spike in the silence
    out = qs.quiet_clicks(click)
    assert np.abs(out[12000:12010]).max() < 0.01
    word = hush.copy()
    word[12000:12010] = 0.05                                     # the same burst, then a vowel
    t = np.arange(4800) / rate
    word[12480:12480 + 4800] += (0.2 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    assert np.abs(qs.quiet_clicks(word)[12000:12010]).max() > 0.04


def test_a_crackle_in_a_pause_is_hushed_but_a_breath_is_kept():
    rate = qs.RATE
    rng = np.random.default_rng(2)
    audio = (0.0002 * rng.standard_normal(rate)).astype(np.float32)
    crackle = np.zeros(int(rate * 0.15), dtype=np.float32)
    crackle[100::160] = 0.02                                    # spikes: a crackle
    audio[2400:2400 + len(crackle)] += crackle
    t = np.arange(int(rate * 0.3)) / rate
    breath = (0.003 * np.sin(np.pi * t / 0.3) * rng.standard_normal(len(t))).astype(np.float32)    # a smooth swell
    audio[12000:12000 + len(breath)] += breath
    out = qs.quiet_clicks(audio)
    assert np.abs(out[2400:2400 + len(crackle)]).max() < 0.005
    assert np.allclose(out[12500:15500], audio[12500:15500])


def test_a_bank_of_velvet_doing_the_voices_names_her_as_its_speaker(tmp_path):
    (tmp_path / "voicebank.json").write_text('{"speaker": "velvet", "voices": []}')
    assert qs.bank_speaker(str(tmp_path)) == "velvet"
    (tmp_path / "voicebank.json").write_text('{"speaker": "../etc", "voices": []}')
    assert qs.bank_speaker(str(tmp_path)) == ""
    (tmp_path / "voicebank.json").write_text('{"voices": []}')
    assert qs.bank_speaker(str(tmp_path)) == ""


def test_she_reads_at_the_warmer_setting_the_user_chose():
    assert qs.SAMPLING == {"temperature": qs.TEMPERATURE} and qs.TEMPERATURE == 1.2


def test_a_bank_voice_picked_as_its_own_designed_voice_is_not_read_as_velvet(tmp_path):
    (tmp_path / "voicebank.json").write_text(
        '{"speaker": "velvet", "picked": true, "voices": [{"id": "m23", "own": true}, {"id": "m22"}]}')
    assert qs.bank_own("m23", str(tmp_path)) and not qs.bank_own("m22", str(tmp_path))


def test_a_bank_written_by_powershell_with_a_byte_order_mark_is_read(tmp_path):
    (tmp_path / "voicebank.json").write_bytes(b"\xef\xbb\xbf" + b'{"speaker": "velvet", "voices": [{"id": "m23", "own": true}]}')
    assert qs.bank_speaker(str(tmp_path)) == "velvet" and qs.bank_own("m23", str(tmp_path))


def test_without_an_installed_lora_the_reader_reads_as_before(tmp_path):
    assert qs.load_lora(object(), str(tmp_path)) is False
    qs.use_lora(True)       # no-op without one


def test_a_word_cut_off_at_a_quotes_end_trails_off():
    assert qs.said("“An attack will—” he said.") == "“An attack will…” he said."
    assert qs.said("She waited—then went.") == "She waited—then went."


def test_a_voice_marked_dehum_has_its_readings_filtered(monkeypatch):
    import numpy as np
    calls = []
    monkeypatch.setattr(qs.listening, "dehummed", lambda a, r: calls.append(len(a)) or a * 0.5)

    class Model:
        def generate_voice_clone(self, text, language, voice_clone_prompt, **kw):
            return [np.full(qs.RATE, 0.2, dtype=np.float32) for _ in text], qs.RATE

    monkeypatch.setattr(qs, "state", {"model": Model()})
    monkeypatch.setattr(qs, "use_lora", lambda on: None)
    items = ["prompt"]
    qs.dehum_items.add(id(items))
    try:
        qs.read_pieces(["One line."], items, -20.0)
    finally:
        qs.dehum_items.discard(id(items))
    assert calls


def test_confidante_is_said_without_its_final_e():
    assert qs.said("Her Confidante and confidantes.") == "Her Confidant and confidants."


def test_a_take_breathier_than_her_sample_is_read_again(monkeypatch):
    import numpy as np
    rate = qs.RATE
    t = np.arange(rate * 2) / rate
    clean = (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    airy = clean + (0.12 * np.random.default_rng(5).standard_normal(len(t))).astype(np.float32)
    text = "one two three four five six"
    ref = qs.measures(text, clean)
    monkeypatch.setattr(qs, "LEAN_PACE_SHARE", 99.0)
    monkeypatch.setattr(qs, "LEAN_EVEN_MIN", 999)
    monkeypatch.setattr(qs, "LEAN_FLAT_SHARE", 99.0)
    monkeypatch.setattr(qs, "LEAN_SPREAD_SHARE", 0.0)
    assert qs.liveliness(text, clean, ref) == 0.0
    assert qs.liveliness(text, airy, ref) > 0.0


def test_cast_voices_read_at_the_steadier_temperature(monkeypatch):
    import numpy as np
    seen = []

    class Model:
        def generate_voice_clone(self, text, language, voice_clone_prompt, **kw):
            seen.append(kw.get("temperature"))
            return [np.full(qs.RATE, 0.2, dtype=np.float32) for _ in text], qs.RATE

    monkeypatch.setattr(qs, "state", {"model": Model()})
    monkeypatch.setattr(qs, "use_lora", lambda on: None)
    monkeypatch.setattr(qs, "voice", lambda name: (["p"], -20.0))
    monkeypatch.setattr(qs, "sample_measure", lambda name: None)
    qs.read("A line.", qs.BANK_PREFIX + "m22")
    qs.read("A line.", "velvet")
    assert seen[0] == qs.CAST_TEMPERATURE and seen[-1] == qs.SAMPLING["temperature"]
