import json

from balaur import velvet_data as vd
from balaur import velvet_train as vt


def test_a_readable_line_is_a_whole_plain_sentence_of_twelve_to_forty_five_words():
    assert vd.readable("The rain had stopped by the time they reached the river, and the town was quiet again.")
    assert not vd.readable("Too short to learn from.")
    assert not vd.readable("In 1842 the rain had stopped by the time they reached the river, and the town was quiet.")
    assert not vd.readable("the rain had stopped by the time they reached the river, and the town was quiet again.")
    assert not vd.readable("The rain had stopped by the time they reached the river, and the town was quiet again")


def test_lines_come_from_the_sets_once_each_in_a_fixed_order_and_never_the_held_out_passages(tmp_path):
    line = "The rain had stopped by the time they reached the river, and the town was quiet again."
    held = "The lantern had nearly burned out, and she sat a while longer anyway, listening to the rain."
    other = "\u201cWe should go back,\u201d she said, though neither of them moved from the warm stones of the bridge."
    path = tmp_path / "train.jsonl"
    path.write_text("\n".join(json.dumps({"text": t}) for t in (line, line, held, other, "bad json")) + "\n")
    got = vd.pick_lines([str(path), str(tmp_path / "missing.jsonl")], count=10)
    assert sorted(got) == sorted([line, other]) and vd.pick_lines([str(path)], count=10) == got


def test_only_clean_readings_are_kept_and_the_livelier_share_of_them():
    cands = [{"n": n, "fault": 0, "score": s} for n, s in enumerate((3.0, 1.0, 2.0, 0.5))]
    cands.append({"n": 9, "fault": 1.5, "score": 0.0})
    assert [c["n"] for c in vd.keep(cands, share=0.5)] == [3, 1]
    assert vd.keep([{"n": 1, "fault": 2, "score": 0}]) == []


def test_the_checkpoints_read_only_passages_the_training_never_saw():
    for text in vt.PASSAGES.values():
        assert not vd.readable(text) or any(h in text.lower() for h in vd.HELD_OUT)
        assert any(h in text.lower() for h in vd.HELD_OUT)
    assert vt.adapter_meta() == {"rank": vt.LORA_RANK, "alpha": vt.LORA_ALPHA, "targets": list(vt.TARGETS),
                                 "language": "Auto"}
