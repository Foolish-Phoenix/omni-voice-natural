"""StyleTTS 2 route (sellable data, main training without the SLM stage, the separate polishing sweep)."""

import os
import subprocess

import pytest

from balaur import styletts, styletts_data, styletts_polish, styletts_test, styletts_train

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "..", "balaur", "styletts.sh")


def test_curly_quotes_open_after_space_and_close_otherwise():
    assert styletts.curly_quotes('He said, "Go now." "Fine," she said.') == "He said, “Go now.” “Fine,” she said."


def test_curly_quotes_drop_libriheavys_reopening_mark():
    assert styletts.curly_quotes('yours?" \'"She offered it," said Frankie.') == \
        "yours?” “She offered it,” said Frankie."


def test_sentence_split_keeps_a_closing_quote_with_its_sentence():
    assert styletts.SENTENCE_END.split("One. “Two?” Three!") == ["One.", "“Two?”", "Three!"]


def test_punctuation_stands_alone_in_phonemes():
    assert " ".join(styletts.PUNCTUATION.sub(r" \1 ", "hˈiː sˈɛd, “ɡˈoʊ.”").split()) == "hˈiː sˈɛd , “ ɡˈoʊ . ”"


def test_speaker_from_libritts_and_libriheavy_names():
    assert styletts_data.speaker_of("4236_8927_000004_000003") == "4236"
    assert styletts_data.speaker_of("medium__3483__niels_klim__nielsklim_01_14") == "3483"
    assert styletts_data.speaker_of("ex02_default_0001") == ""


def test_expresso_is_never_a_source():
    assert "expresso" not in styletts_data.SOURCES


def test_lines_come_only_from_the_allowed_folders(tmp_path):
    for folder in ("data", "expresso", "fantasy"):
        wav = tmp_path / folder / "wav"
        wav.mkdir(parents=True)
        (wav / f"1_{folder}.wav").write_bytes(b"x")
        (wav / f"1_{folder}.txt").write_text("words")
    names = [n for n, _, _ in styletts_data.lines_in(str(tmp_path))]
    assert names == ["1_data", "1_fantasy"]


def test_keep_drops_too_long_too_short_and_readerless():
    assert styletts_data.keep(5.0, 120, "100")
    assert not styletts_data.keep(0.5, 120, "100")
    assert not styletts_data.keep(25.0, 120, "100")
    assert not styletts_data.keep(5.0, 450, "100")
    assert not styletts_data.keep(5.0, 120, "")


def test_split_holds_out_every_hundredth_line():
    rows = [f"r{i:04d}" for i in range(250)]
    train, val = styletts_data.split(rows)
    assert val == ["r0000", "r0100", "r0200"]
    assert len(train) == 247 and not set(val) & set(train)


SCRIPT_SOURCE = """
@click.command()
def main(config_path):
    save_freq = config.get('save_freq', 2)
    device = 'cuda'
    wl = MyDataParallel(wl)
    loss_test_record = list([])
    iters = 0
        for i, batch in enumerate(train_dataloader):
            iters = iters + 1
"""


def test_patch_adds_step_checkpoints_trial_and_frozen_wavlm():
    out = styletts_train.patched_script(SCRIPT_SOURCE)
    assert "save_steps = config.get('save_steps', 0)" in out
    assert "trial_steps = config.get('trial_steps', 0)" in out
    assert "for p in wl.wavlm.parameters():" in out
    assert "os.environ.get('BALAUR_DEVICE', 'cuda')" in out
    assert out.index("iters = iters + 1") < out.index("torch.save(state, osp.join(log_dir, 'step_latest.pth.tmp'))")


def test_listening_check_runs_beside_the_training():
    out = styletts_train.patched_script(SCRIPT_SOURCE)
    assert "listen_every = config.get('listen_every', 0)" in out
    assert out.index("def listening_check(") < out.index("@click.command()\ndef main(config_path):")
    assert out.index("torch.save(state") < out.index("                listening_check(model, iters, config)")
    assert "'--device', 'cpu', '--only', 'passage-1'" in out and "CUDA_VISIBLE_DEVICES=''" in out


def test_resume_carries_on_instead_of_starting_the_epoch_again():
    out = styletts_train.patched_script(SCRIPT_SOURCE)
    assert "    iters = 0\n" not in out.split("loss_test_record")[1]
    assert "resume_skip = min(max(resumed_iters - start_epoch * len(train_dataloader), 0), len(train_dataloader))" in out
    assert "osp.basename(config['pretrained_model']) == 'step_latest.pth'" in out
    assert "            start_epoch += 1\n" in out
    loop = out.index("for i, batch in enumerate(train_dataloader):")
    assert out.index("if epoch == start_epoch and i < resume_skip:") > loop
    assert out.index("continue", loop) < out.index("iters = iters + 1")


def _resume(saved_file: str, start_epoch: int, iters: int, batches: int) -> tuple:
    """Runs the patched resume block with a stand-in for the authors' state."""
    block = styletts_train.RESUME
    scope = {"osp": __import__("os.path").path, "load_pretrained": True, "start_epoch": start_epoch, "iters": iters,
             "config": {"load_only_params": False, "pretrained_model": f"/r/{saved_file}"},
             "train_dataloader": range(batches)}
    exec(compile("if True:\n" + block, "resume", "exec"), scope)
    return scope["start_epoch"], scope["iters"], scope["resume_skip"]


def test_resume_from_a_step_skips_what_its_epoch_already_trained():
    assert _resume("step_latest.pth", 0, 1000, 6771) == (0, 1000, 1000)
    assert _resume("step_latest.pth", 1, 7271, 6771) == (1, 7271, 500)


def test_resume_from_an_epoch_starts_the_next_one():
    assert _resume("epoch_2nd_00000.pth", 0, 6771, 6771) == (1, 6771, 0)


def test_patch_refuses_a_changed_script():
    with pytest.raises(SystemExit):
        styletts_train.patched_script(SCRIPT_SOURCE.replace("iters = iters + 1", "iters += 1"))


def test_config_skips_the_slm_stage_and_resumes_with_optimizer():
    base = {"loss_params": {"diff_epoch": 10, "joint_epoch": 30, "lambda_mel": 5.0}, "model_params": {"x": 1}}
    fresh = styletts_train.config_for(base, "/d", "/r", 2, "", "/base.pth")
    assert fresh["loss_params"]["joint_epoch"] > fresh["epochs"]
    assert fresh["loss_params"]["diff_epoch"] == 0
    assert fresh["pretrained_model"] == "/base.pth" and fresh["load_only_params"] is True
    resumed = styletts_train.config_for(base, "/d", "/r", 2, "/r/step_latest.pth", "/base.pth")
    assert resumed["pretrained_model"] == "/r/step_latest.pth" and resumed["load_only_params"] is False
    assert base["loss_params"]["joint_epoch"] == 30


def test_newest_checkpoint_by_time(tmp_path):
    older, newer = tmp_path / "epoch_2nd_00000.pth", tmp_path / "step_latest.pth"
    older.write_bytes(b"x")
    newer.write_bytes(b"x")
    os.utime(older, (1, 1))
    assert styletts_train.newest_checkpoint(str(tmp_path)) == str(newer)
    assert styletts_train.newest_checkpoint(str(tmp_path / "none")) == ""


def test_trial_takes_the_longest_lines(tmp_path):
    src, dst = tmp_path / "train.txt", tmp_path / "trial.txt"
    src.write_text("a.wav|ab|1\nb.wav|abcdef|1\nc.wav|abc|2\n")
    styletts_train.longest_lines(str(src), str(dst), count=2)
    assert dst.read_text().splitlines() == ["b.wav|abcdef|1", "c.wav|abc|2"]


def test_polish_picks_mostly_quoted_lines():
    rows = [f"{i}.wav|“ q|1" for i in range(10)] + [f"p{i}.wav|plain|1" for i in range(10)]
    chosen = styletts_polish.pick_lines(rows, count=10, quoted_share=0.6)
    assert len(chosen) == 10
    assert sum("“" in r for r in chosen) == 6


def test_polish_fills_up_with_quotes_when_plain_lines_run_out():
    rows = [f"{i}.wav|“ q|1" for i in range(10)] + ["p.wav|plain|1"]
    assert len(styletts_polish.pick_lines(rows, count=8, quoted_share=0.5)) == 8


def test_alignment_from_durations():
    attn = styletts_polish.durations_to_attention([2, 1, 3])
    assert attn.shape == (3, 6)
    assert attn.sum(dim=1).tolist() == [2, 1, 3]
    assert attn[1].tolist() == [0, 0, 1, 0, 0, 0]


def test_slm_gradients_shrink_only_past_the_threshold():
    assert styletts_polish.scaled_gradients(2.0) == 1.0
    assert styletts_polish.scaled_gradients(10.0) == pytest.approx(0.1)


def test_listening_folders_name_the_model(tmp_path):
    clips = tmp_path / "voicebank" / "clips"
    clips.mkdir(parents=True)
    (clips / "f12.wav").write_bytes(b"x")
    out = tmp_path / "out"
    out.mkdir()
    (out / "designed-voice.wav").write_bytes(b"x")
    label = styletts_test.label_of("/w/styletts/polish/polish_02000.pth")
    assert [f for f, _ in styletts_test.variants(str(out), str(tmp_path), label)] == \
        ["4-styletts-polish_02000-f12", "5-styletts-polish_02000-designed"]
    assert styletts_test.label_of("") == "base"
    assert styletts_test.label_of("/w/styletts/run/step_latest.pth", 1500) == "step-01500"
    assert styletts_test.saved_step("/w/styletts/run/epoch_2nd_00000.pth") == 0


def test_listening_folders_include_every_narrator_candidate(tmp_path):
    for candidate in ("sultry-velvet", "sultry-honey", "half-made"):
        (tmp_path / "narrators" / candidate).mkdir(parents=True)
    for candidate in ("sultry-velvet", "sultry-honey"):
        (tmp_path / "narrators" / candidate / "voice.wav").write_bytes(b"x")
    assert [f for f, _ in styletts_test.variants(str(tmp_path / "out"), str(tmp_path))] == \
        ["6-styletts-base-sultry-honey", "6-styletts-base-sultry-velvet"]


def _model_file(name: str, run: str, polish: str) -> subprocess.CompletedProcess:
    cmd = (f'RUN="{run}"; POLISH="{polish}"; source <(sed -n "/^trained()/,/^}}/p;/^model_file()/,/^}}/p" '
           f'"{SCRIPT}"); model_file "{name}"')
    return subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)


def test_model_names_in_the_shell_script(tmp_path):
    run, polish = tmp_path / "run", tmp_path / "polish"
    run.mkdir()
    polish.mkdir()
    (run / "epoch_2nd_00001.pth").write_bytes(b"x")
    (polish / "polish_00500.pth").write_bytes(b"x")
    assert _model_file("base", str(run), str(polish)).stdout.strip() == ""
    assert _model_file("epoch-2", str(run), str(polish)).stdout.strip() == f"{run}/epoch_2nd_00001.pth"
    assert _model_file("polish-500", str(run), str(polish)).stdout.strip() == f"{polish}/polish_00500.pth"
    assert _model_file("trained", str(run), str(polish)).stdout.strip() == f"{run}/epoch_2nd_00001.pth"
    assert _model_file("polished", str(run), str(polish)).stdout.strip() == f"{polish}/polish_00500.pth"
    assert _model_file("nonsense", str(run), str(polish)).returncode != 0


def test_clean_edges_drops_the_last_frame_and_fades_both_ends():
    import numpy as np

    loud = np.ones(styletts.RATE, dtype=np.float32)
    out = styletts.clean_edges(loud)
    assert len(out) == styletts.RATE - styletts.END_FRAME
    assert out[0] == 0.0 and abs(out[-1]) < 0.01
    middle = len(out) // 2
    assert out[middle] == 1.0
    # a reading shorter than its fades still comes back whole (no error, no growth)
    assert len(styletts.clean_edges(np.ones(400, dtype=np.float32))) == 100


def test_only_pause_punctuation_is_stretched():
    marks = {7, 9}
    assert styletts.stretch_pauses([4, 10, 3, 1], [1, 7, 2, 9], marks, 1.4) == [4, 14, 3, 1]
    assert styletts.stretch_pauses([4, 10], [7, 7], marks, 1.0) == [4, 10]


def test_m07_is_also_read_with_longer_pauses(tmp_path):
    clips = tmp_path / "voicebank" / "clips"
    clips.mkdir(parents=True)
    for v in ("f12", "m07"):
        (clips / f"{v}.wav").write_bytes(b"x")
    names = [name for name, _ in styletts_test.variants(str(tmp_path / "out"), str(tmp_path), "trained")]
    assert "4-styletts-trained-m07-pauses140" in names and "4-styletts-trained-m07" in names
    assert styletts_test.pause_of("4-styletts-trained-m07-pauses140") == 1.4
    assert styletts_test.pause_of("4-styletts-trained-m07") == 1.0


def test_the_long_run_has_its_own_labels():
    assert styletts.run_prefix("/w/styletts/run") == ""
    assert styletts.run_prefix("/w/styletts/run-long/") == "long-"
    assert styletts_test.label_of("/w/styletts/run-long/step_latest.pth", 750) == "long-step-00750"
    assert styletts_test.label_of("/w/styletts/run-long/epoch_2nd_00002.pth") == "long-epoch_2nd_00002"
    assert styletts_test.label_of("/w/qwen-test/listen/long-step-00250.pth") == "long-step-00250"
    assert styletts_test.label_of("/w/styletts/run/epoch_2nd_00001.pth") == "epoch_2nd_00001"


def test_fewer_lines_are_spread_over_all_of_them():
    from balaur import styletts_data

    rows = [f"r{i:03d}" for i in range(100)]
    picked = styletts_data.thin(rows, 10)
    assert len(picked) == 10 and picked[0] == "r000" and picked[-1] == "r090"
    assert styletts_data.thin(rows, 0) == rows and styletts_data.thin(rows[:5], 10) == rows[:5]
