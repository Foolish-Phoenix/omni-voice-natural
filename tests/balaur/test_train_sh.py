"""train.sh resumes only from a fully saved checkpoint (Balaur fork)."""

import os
import subprocess

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "..", "balaur", "train.sh")


def latest(folder: str) -> str:
    cmd = f'source <(sed -n "/^latest()/,/^}}/p" "{SCRIPT}"); latest "{folder}"'
    return subprocess.run(["bash", "-c", cmd], capture_output=True, text=True).stdout.strip()


def _checkpoint(root, step, complete=True):
    d = root / f"checkpoint-{step}"
    d.mkdir()
    (d / "adapter_model.safetensors").write_bytes(b"x")
    if complete:
        (d / "optimizer.bin").write_bytes(b"x")


def test_latest_skips_half_written(tmp_path):
    _checkpoint(tmp_path, 500)
    _checkpoint(tmp_path, 1000)
    _checkpoint(tmp_path, 1500, complete=False)
    assert latest(str(tmp_path)) == str(tmp_path / "checkpoint-1000")


def test_latest_orders_by_step(tmp_path):
    _checkpoint(tmp_path, 500)
    _checkpoint(tmp_path, 3000)
    assert latest(str(tmp_path)) == str(tmp_path / "checkpoint-3000")


def test_latest_empty(tmp_path):
    assert latest(str(tmp_path)) == ""


def test_hub_kernels_are_off():
    """transformers kernelizes on model.eval(); kernels-community/rotary is refused as untrusted."""
    with open(SCRIPT) as fh:
        text = fh.read()
    assert "export USE_HUB_KERNELS=NO" in text
    assert text.index("export USE_HUB_KERNELS=NO") < text.index('case "${1:-help}"')


def test_round_two_stages_are_wired():
    with open(SCRIPT) as fh:
        text = fh.read()
    for stage in ("round2) round2", "judge2)", "merge2)"):
        assert stage in text
    assert '--base-model "$ROUND1"' in text and "--out \"$WORK/judge2\"" in text


def test_round_two_config_starts_from_round_one():
    import json

    here = os.path.join(os.path.dirname(__file__), "..", "..", "balaur", "config")
    c = json.load(open(os.path.join(here, "train_config_lyra2.json")))
    d = json.load(open(os.path.join(here, "data_config_lyra2.json")))
    assert c["init_from_checkpoint"] == "/work/merged/round1" and c["use_lora"] and c["steps"] == 1500
    assert d["train"][0]["manifest_path"] == ["/work/data2/tokens/train/data.lst"]


def test_usage_lists_round_two():
    out = subprocess.run(["bash", "-c", f'sed -n "/^case/,/^esac/p" "{SCRIPT}" | grep -c "round2 | judge2 | blend2 STEP|BLEND STEP|BLEND \[PCT\] | guide2 STEP|BLEND \\[G,G\\] | merge2"'],
                         capture_output=True, text=True).stdout.strip()
    assert out == "1"


def _wait_for_card(free_mib: str, tries: str = "2") -> subprocess.CompletedProcess:
    """Runs wait_for_card with a stand-in nvidia-smi that reports free_mib."""
    cmd = (f'nvidia-smi() {{ echo {free_mib}; }}; sleep() {{ :; }}; '
           f'source <(sed -n "/^wait_for_card()/,/^}}/p" "{SCRIPT}"); '
           f'CARD_TRIES={tries} wait_for_card 6500')
    return subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)


def test_training_waits_for_a_free_card():
    """Round 2 ran out of card memory at step 0: something opened during the hours of preparation."""
    assert _wait_for_card("7200").returncode == 0
    busy = _wait_for_card("3100")
    assert busy.returncode != 0
    assert "3100 MiB" in busy.stdout and "close" in busy.stdout


def test_training_checks_the_card_and_eases_fragmentation():
    with open(SCRIPT) as fh:
        text = fh.read()
    assert "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" in text
    body = text[text.index("train_run() {"):]
    body = body[:body.index("\n}")]
    assert "wait_for_card" in body


def test_round_two_batches_fit_the_8gb_card():
    """Round 2 ran out of card memory at step 0 with round 1's 2048-token batches; same tokens per step."""
    import json

    here = os.path.join(os.path.dirname(__file__), "..", "..", "balaur", "config")
    one = json.load(open(os.path.join(here, "train_config_lyra_lora.json")))
    two = json.load(open(os.path.join(here, "train_config_lyra2.json")))
    assert two["batch_tokens"] == 1024 and two["max_batch_size"] == 8
    # one sample alone may fill a batch (the bucketer yields it anyway): 1000 tokens is about 35 s with its text
    assert two["max_sample_tokens"] <= two["batch_tokens"]
    assert two["batch_tokens"] * two["gradient_accumulation_steps"] == \
        one["batch_tokens"] * one["gradient_accumulation_steps"]


def test_blend_stage_blends_then_judges():
    with open(SCRIPT) as fh:
        text = fh.read()
    stage = text[text.index("  blend2)"):]
    stage = stage[:stage.index(";;")]
    assert "balaur.blend" in stage and "judge2" in stage


def test_merge2_takes_a_blend():
    cmd = (f'source <(sed -n "/^adapter_in()/,/^}}/p;/^adapter2()/p" "{SCRIPT}"); RUN2=/r; '
           'adapter2 1500; adapter2 blend-1000-1500')
    out = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True).stdout.split()
    assert out == ["/r/checkpoint-1500", "/r/blend-1000-1500"]


def _blend_name(*args: str) -> str:
    cmd = f'source <(sed -n "/^blend_name()/,/^}}/p" "{SCRIPT}"); blend_name {" ".join(args)}'
    return subprocess.run(["bash", "-c", cmd], capture_output=True, text=True).stdout.strip()


def test_blend_names_say_what_went_in():
    assert _blend_name("1000", "1500", "50") == "blend-1000-1500"
    assert _blend_name("1000", "1500", "10") == "blend-1000-1500-10"
    # a blend blended again: 15 % step 1250, 85 % the 10 % blend
    assert _blend_name("1250", "blend-1000-1500-10", "15") == "blend-1250-b1000-1500-10-15"


def test_blend_stage_takes_steps_or_blends_and_a_share():
    with open(SCRIPT) as fh:
        text = fh.read()
    stage = text[text.index("  blend2)"):]
    stage = stage[:stage.index(";;")]
    assert '--weight' in stage and '"$(adapter2 "$a")"' in stage and '"$(adapter2 "$b")"' in stage
    assert 'blend_name "$a" "$b" "$pct"' in stage


def test_guidance_stage_is_wired():
    with open(SCRIPT) as fh:
        text = fh.read()
    stage = text[text.index("  guide2)"):]
    stage = stage[:stage.index(";;")]
    assert '--variants' in stage and 'guidances="${3:-1.0,1.25}"' in stage and '--guidances "$guidances"' in stage and '--variants "$step"' in stage


def test_round_three_starts_from_step_1500_and_judges_at_1_4():
    import json

    with open(SCRIPT) as fh:
        text = fh.read()
    for stage in ("round3) round3", "judge3) judge3", "blend3)", "guide3)", "merge3)"):
        assert stage in text
    body = text[text.index("round3() {"):]
    body = body[:body.index("\n}")]
    assert '"$RUN2/checkpoint-$ROUND2_STEP"' in body and "balaur.round3" in body and 'tokenize "$DATA3"' in body
    assert "ROUND2_STEP=1500" in text and "GUIDANCE3=1.4" in text
    judge = text[text.index("judge3() {"):]
    judge = judge[:judge.index("\n}")]
    assert '--guidance "$GUIDANCE3"' in judge and '--base-model "$ROUND2"' in judge
    here = os.path.join(os.path.dirname(__file__), "..", "..", "balaur", "config")
    c = json.load(open(os.path.join(here, "train_config_lyra3.json")))
    assert c["init_from_checkpoint"] == "/work/merged/round2" and c["steps"] == 500 and c["batch_tokens"] == 1024


def test_adapters_are_found_in_either_round():
    cmd = (f'source <(sed -n "/^adapter_in()/,/^}}/p" "{SCRIPT}"); '
           'adapter_in /r3 300; adapter_in /r3 blend-200-300')
    out = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True).stdout.split()
    assert out == ["/r3/checkpoint-300", "/r3/blend-200-300"]


def test_voices_stage_reads_the_scene_with_a_merged_model():
    with open(SCRIPT) as fh:
        text = fh.read()
    stage = text[text.index("  voices)"):]
    stage = stage[:stage.index(";;")]
    assert 'name="${2:-lyra-r3}"' in stage and "balaur.voices_test" in stage and 'cast="${3:-}"' in stage
    assert '${cast:+--cast "$cast"}' in stage
    assert '--model "$WORK/merged/$name"' in stage and '--bank "$WORK/voicebank"' in stage and '--out "$WORK/voices-test"' in stage
    usage = text[text.index("Usage:"):]
    assert "voices [NAME [CAST]]" in usage


def test_pc_script_offers_the_voices_stage():
    ps1 = os.path.join(os.path.dirname(SCRIPT), "..", "setup-training.ps1")
    with open(ps1, encoding="utf-8") as fh:
        text = fh.read()
    assert "'voices'" in text[text.index("[ValidateSet("):text.index("[string]$Stage")]
    assert "$Stage -in 'voices', 'voicebank', 'qwen' -and -not $PSBoundParameters.ContainsKey('Name')" in text
    assert "elseif ($Stage -in 'voices', 'voicebank') { $Stage, $Name }" in text


def test_voicebank_stage_builds_from_round_one_readers():
    with open(SCRIPT) as fh:
        text = fh.read()
    stage = text[text.index("  voicebank)"):]
    stage = stage[:stage.index(";;")]
    assert 'name="${2:-lyra-r3}"' in stage and "balaur.voicebank" in stage
    assert '--model "$WORK/merged/$name"' in stage and '--data "$DATA"' in stage and '--out "$WORK/voicebank"' in stage
    assert "voicebank [NAME]" in text[text.index("Usage:"):]


def test_pc_script_offers_the_voicebank_stage():
    ps1 = os.path.join(os.path.dirname(SCRIPT), "..", "setup-training.ps1")
    with open(ps1, encoding="utf-8") as fh:
        text = fh.read()
    assert "'voicebank'" in text[text.index("[ValidateSet("):text.index("[string]$Stage")]
    assert "$Stage -in 'voices', 'voicebank', 'qwen' -and -not $PSBoundParameters.ContainsKey('Name')" in text
    assert "elseif ($Stage -in 'voices', 'voicebank') { $Stage, $Name }" in text


def test_pc_script_passes_the_chosen_cast():
    ps1 = os.path.join(os.path.dirname(SCRIPT), "..", "setup-training.ps1")
    with open(ps1, encoding="utf-8") as fh:
        text = fh.read()
    assert "[ValidatePattern('^[a-z0-9=, ]*$')][string]$Cast = ''" in text
    assert "elseif ($Stage -eq 'voices' -and $Cast) { $Stage, $Name, ($Cast -replace ' ', '') }" in text


def test_reading_only_stages_need_less_card_memory():
    ps1 = os.path.join(os.path.dirname(SCRIPT), "..", "setup-training.ps1")
    with open(ps1, encoding="utf-8") as fh:
        text = fh.read()
    assert ("$NeedMiB = if ($Stage -in 'qwen', 'narrator', 'velvet-clips', 'velvet-lively', 'velvet-compare', 'velvet-samples', 'velvet-cast', 'velvet-say', 'velvet-data') { 5000 } elseif ($Stage -in 'velvet-train-trial', 'velvet-train') { 6500 } elseif ($Stage -in 'voices', 'voicebank') { 4000 } "
            "elseif ($Stage -eq 'styletts-test') { 3000 } elseif ($Stage -in $StyleStages) { 6000 } else { 6500 }") in text
    assert "this stage needs about $NeedMiB MiB" in text


def test_qwen_lyra_stage_writes_lyras_side_of_the_listening_test():
    with open(SCRIPT) as fh:
        text = fh.read()
    stage = text[text.index("  qwen-lyra)"):]
    stage = stage[:stage.index(";;")]
    assert 'name="${2:-lyra-r3}"' in stage and "balaur.qwen_lyra" in stage
    assert '--model "$WORK/merged/$name"' in stage and '--out "$WORK/qwen-test"' in stage
    assert "qwen-lyra [NAME]" in text[text.index("Usage:"):]


def test_pc_script_runs_lyra_then_qwen_in_its_own_image():
    ps1 = os.path.join(os.path.dirname(SCRIPT), "..", "setup-training.ps1")
    with open(ps1, encoding="utf-8") as fh:
        text = fh.read()
    assert "'qwen'" in text[text.index("[ValidateSet("):text.index("[string]$Stage")]
    assert "elseif ($Stage -eq 'qwen') { 'qwen-lyra', $Name }" in text
    assert "docker build -f (Join-Path $src 'balaur\\qwen.Dockerfile') -t $QwenImage $src" in text
    lyra = text.index("bash balaur/train.sh $runArgs")
    qwen = text.index("$QwenImage python -m balaur.qwen_test --out /work/qwen-test")
    assert lyra < qwen
    assert "if ($Stage -eq 'qwen' -and $code -eq 0)" in text


def test_narrator_stage_runs_in_the_qwen_image_only():
    ps1 = os.path.join(os.path.dirname(SCRIPT), "..", "setup-training.ps1")
    with open(ps1, encoding="utf-8") as fh:
        text = fh.read()
    assert "'narrator'" in text[text.index("[ValidateSet("):text.index("[string]$Stage")]
    assert "} elseif ($Stage -notin 'narrator', 'qwen-server', 'velvet-clips', 'velvet-lively', 'velvet-compare', 'velvet-samples', 'velvet-cast', 'velvet-say', 'velvet-data', 'velvet-train-trial', 'velvet-train') {\n  Step 'Building the training image" in text
    assert "if ($Stage -in 'qwen', 'narrator', 'qwen-server', 'velvet-clips', 'velvet-lively', 'velvet-compare', 'velvet-samples', 'velvet-cast', 'velvet-say', 'velvet-data', 'velvet-train-trial', 'velvet-train') {\n  Step 'Building the Qwen3-TTS image" in text
    assert '$QwenImage python -m balaur.narrator --out /work/narrators' in text


def test_previews_go_to_drive_from_e():
    ps1 = os.path.join(os.path.dirname(SCRIPT), "..", "setup-training.ps1")
    with open(ps1, encoding="utf-8") as fh:
        text = fh.read()
    assert "'previews-setup'" in text
    # only the files it uploads itself, and everything on E: next to the training folder
    assert "scope=drive.file" in text
    assert "$Tools = Join-Path (Split-Path $Dir -Parent) 'tools'" in text
    assert "$env:TEMP = Join-Path $Tools 'tmp'" in text
    assert "/[456]-styletts-*/*.wav" in text
    assert "Stop-Job $previewJob" in text
    assert "-Pattern '^token = '" in text
    assert "client_id=$env:BALAUR_DRIVE_CLIENT_ID" in text
    assert "--config $RcloneConf | Out-Null" in text


def test_narrator_clips_on_the_cpu_leave_the_training_alone():
    ps1 = os.path.join(os.path.dirname(SCRIPT), "..", "setup-training.ps1")
    with open(ps1, encoding="utf-8") as fh:
        text = fh.read()
    assert "--device cpu --clips-only" in text
    # its own container name: the training's (balaur-lyra-run) is never stopped by it
    assert "if ($cpuOnly) { docker stop balaur-narrator-cpu *> $null }" in text
    cpu_run = text[text.index("} elseif ($cpuOnly) {"):text.index("} elseif ($Stage -eq 'velvet-samples') {")]
    assert "--gpus" not in cpu_run
    assert "$Remote/narrators" in text


def test_the_qwen_reader_takes_omnivoices_place_and_steps_aside_for_training():
    with open(os.path.join(os.path.dirname(SCRIPT), "..", "setup-training.ps1"), encoding="utf-8") as fh:
        ps1 = fh.read()
    assert "'qwen-server'" in ps1 and "-p 4124:4124" in ps1 and "balaur.qwen_server:app" in ps1
    assert "docker stop balaur-omnivoice balaur-qwen" in ps1      # a training frees the card of either reader
    stage = ps1.split("if ($Stage -eq 'qwen-server')")[1].split("exit 0")[0]
    assert "C:" not in stage and "balaur-lyra-run" in stage        # nothing on C:, never beside a training


def test_velvet_base_clip_candidates_and_pick():
    with open(os.path.join(os.path.dirname(SCRIPT), "..", "setup-training.ps1"), encoding="utf-8") as fh:
        ps1 = fh.read()
    assert "python -m balaur.velvet_clip --set $set --voice /voice --out /work/velvet-clips/$set" in ps1
    pick = ps1.split("if ($Stage -eq 'velvet-pick')")[1].split("exit 0")[0]
    assert "extra" in pick and "docker restart balaur-qwen" in pick and "C:" not in pick
    assert '"$Remote/velvet-clips"' in ps1
    # picks are found in the calm and lively subfolders (and the old flat folder)
    assert "@('velvet-samples', 'velvet-clips\\calm', 'velvet-clips\\lively', 'velvet-clips', 'velvet-compare\\samples\\designs')" in ps1
