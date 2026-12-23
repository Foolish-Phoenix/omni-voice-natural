"""StyleTTS 2's main training on the sellable lists (balaur.styletts_data), sized for an 8 GB card: the authors'
fine-tuning script, started from the LibriTTS model, with its SLM adversarial stage left out (that is the separate
polishing sweep, balaur.styletts_polish) and a checkpoint every few hundred steps so a stop costs little.

    python -m balaur.styletts_train --data /work/styletts/data --run /work/styletts/run [--epochs 2]

Run it again after a stop: it carries on from the newest checkpoint in the run folder (the epoch it was in starts
over, with the weights and optimizer as saved). BALAUR_STYLETTS_BATCH and BALAUR_STYLETTS_MAX_LEN shrink a step if
the card runs out of memory.
"""

import argparse
import glob
import os
import runpy
import sys

import yaml

from balaur import styletts

EPOCHS = 2
BATCH = int(os.environ.get("BALAUR_STYLETTS_BATCH", "2"))
# Mel frames of the decoder's crop (12.5 ms each): 2.5 s. The text and its timing are always seen whole.
MAX_LEN = int(os.environ.get("BALAUR_STYLETTS_MAX_LEN", "200"))
SAVE_STEPS = 500
# Every this many steps a listening check reads passage-1 with the weights of that moment, on the CPU beside the
# training (qwen-test\4-styletts-step-NNNNN-f12 …); 0 turns it off
LISTEN_EVERY = int(os.environ.get("BALAUR_STYLETTS_LISTEN_EVERY", "1000"))
# CPU threads the check may use, so the training's data loading keeps its share
LISTEN_THREADS = "4"
# A trial: the longest lines first (the worst case for memory), a few steps, then the card's peak is printed
TRIAL_STEPS = int(os.environ.get("BALAUR_STYLETTS_TRIAL_STEPS", "30"))
TRIAL_LINES = 120
STEP_CHECKPOINT = "step_latest.pth"
# The authors' fine-tuning learning rates (Configs/config_ft.yml)
LR, BERT_LR, FT_LR = 1e-4, 1e-5, 1e-5

# Their script at the pinned commit: these lines must each be there exactly once, or the patch refuses to run
SAVE_FREQ_LINE = "    save_freq = config.get('save_freq', 2)\n"
DEVICE_LINE = "    device = 'cuda'\n"
WAVLM_LINE = "    wl = MyDataParallel(wl)\n"
# WavLM only judges how close a reconstruction sounds to the recording here; it is never trained, so it keeps no
# gradients of its own (about 0.4 GB on the card) – the gradient still flows through it to the voice
WAVLM_FREEZE = "    for p in wl.wavlm.parameters():\n        p.requires_grad_(False)\n"
STEP_LINE = "            iters = iters + 1\n"
# After loading a checkpoint the authors' script sets iters to 0 and starts the saved epoch again from its first batch
# (an epoch's checkpoint holds the epoch it finished, so that whole epoch would run twice). The patch carries on
# instead: after a step checkpoint, the rest of its epoch; after an epoch's, the next epoch.
RESET_LINE = "    loss_test_record = list([])\n    iters = 0\n"
RESUME = """    loss_test_record = list([])
    resumed_iters = iters if load_pretrained and not config.get('load_only_params', True) else 0
    iters = resumed_iters
    resume_skip = 0
    if resumed_iters:
        if osp.basename(config['pretrained_model']) == 'STEP_FILE':
            resume_skip = min(max(resumed_iters - start_epoch * len(train_dataloader), 0), len(train_dataloader))
        else:
            start_epoch += 1
        print('Resuming at epoch %d, step %d (skipping %d batches already trained)' % (start_epoch + 1, iters, resume_skip),
              flush=True)
""".replace("STEP_FILE", "step_latest.pth")
LOOP_LINE = "        for i, batch in enumerate(train_dataloader):\n"
LOOP_SKIP = "            if epoch == start_epoch and i < resume_skip:\n                continue\n"
STEP_SAVE = """            if iters % log_interval == 0 and torch.cuda.is_available():
                print('Step %d: card memory peak %.2f GB' % (iters, torch.cuda.max_memory_allocated() / 2**30), flush=True)
            if trial_steps and iters >= trial_steps:
                print('Trial done: %d steps, card memory peak %.2f GB' % (iters, torch.cuda.max_memory_allocated() / 2**30
                      if torch.cuda.is_available() else 0), flush=True)
                return
            if save_steps and iters % save_steps == 0:
                state = {'net': {key: model[key].state_dict() for key in model}, 'optimizer': optimizer.state_dict(),
                         'iters': iters, 'val_loss': 0, 'epoch': epoch}
                torch.save(state, osp.join(log_dir, 'STEP_FILE.tmp'))
                os.replace(osp.join(log_dir, 'STEP_FILE.tmp'), osp.join(log_dir, 'STEP_FILE'))
                print('Saved step %d (epoch %d)' % (iters, epoch + 1), flush=True)
            if listen_every and iters % listen_every == 0:
                listening_check(model, iters, config)
""".replace("STEP_FILE", STEP_CHECKPOINT)
# Put in front of the authors' train(): the check runs as its own process on the CPU and the training does not wait;
# while one is still reading, the next is skipped
LISTEN_HELPER = """
_listen_job = None


def listening_check(model, iters, config):
    global _listen_job
    import os
    import os.path as osp
    import subprocess
    import sys
    if _listen_job is not None and _listen_job.poll() is None:
        print('Listening check for step %d skipped: the last one is still reading' % iters, flush=True)
        return
    folder = osp.join(config['listen_out'], 'listen')
    os.makedirs(folder, exist_ok=True)
    weights = osp.join(folder, '%sstep-%05d.pth' % (config['listen_prefix'], iters))
    torch.save({'net': {key: model[key].state_dict() for key in model}, 'iters': iters}, weights)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS=config['listen_threads'],
               MKL_NUM_THREADS=config['listen_threads'])
    log = open(osp.join(folder, '%sstep-%05d.log' % (config['listen_prefix'], iters)), 'w')
    _listen_job = subprocess.Popen(
        [sys.executable, '-m', 'balaur.styletts_test', '--device', 'cpu', '--only', 'passage-1', '--out',
         config['listen_out'], '--checkpoint', weights, '--remove-checkpoint'],
        cwd=config['listen_root'], env=env, stdout=log, stderr=subprocess.STDOUT)
    print('Listening check for step %d started on the CPU (qwen-test, step-%05d folders)' % (iters, iters), flush=True)

"""
# (before the click decorator of their main)
TRAIN_DEF = "@click.command()\n"


def patched_script(source: str) -> str:
    """The fine-tuning script with a checkpoint every save_steps steps, the card's memory peak in the log, a stop
    after trial_steps (a trial), WavLM without gradients, its device from BALAUR_DEVICE, and a resume that carries on
    where the saved run stopped."""
    for anchor in (SAVE_FREQ_LINE, STEP_LINE, DEVICE_LINE, WAVLM_LINE, RESET_LINE, LOOP_LINE, TRAIN_DEF):
        if source.count(anchor) != 1:
            raise SystemExit(f"StyleTTS 2's train_finetune.py has changed – cannot find: {anchor.strip()}")
    source = source.replace(SAVE_FREQ_LINE, SAVE_FREQ_LINE + "    save_steps = config.get('save_steps', 0)\n"
                            "    trial_steps = config.get('trial_steps', 0)\n"
                            "    listen_every = config.get('listen_every', 0)\n")
    source = source.replace(TRAIN_DEF, LISTEN_HELPER + TRAIN_DEF)
    source = source.replace(WAVLM_LINE, WAVLM_LINE + WAVLM_FREEZE)
    source = source.replace(RESET_LINE, RESUME)
    source = source.replace(LOOP_LINE, LOOP_LINE + LOOP_SKIP)
    # BALAUR_DEVICE=cpu: a few slow steps without a graphics card, to check the run starts
    source = source.replace(DEVICE_LINE, "    device = os.environ.get('BALAUR_DEVICE', 'cuda')\n")
    return source.replace(STEP_LINE, STEP_LINE + STEP_SAVE)


def newest_checkpoint(run: str) -> str:
    """The newest saved checkpoint of a run (epoch or step), or '' when there is none."""
    found = glob.glob(os.path.join(run, "epoch_2nd_*.pth")) + glob.glob(os.path.join(run, STEP_CHECKPOINT))
    return max(found, key=os.path.getmtime) if found else ""


def longest_lines(train_list: str, out_list: str, count: int = TRIAL_LINES) -> None:
    """The count lines with the most phonemes (a stand-in for length) – a trial meets the worst case early."""
    with open(train_list, encoding="utf-8") as fh:
        rows = [r for r in fh.read().splitlines() if r]
    rows.sort(key=lambda r: len(r.split("|")[1]), reverse=True)
    with open(out_list, "w", encoding="utf-8") as fh:
        fh.write("\n".join(rows[:count]) + "\n")


def config_for(base: dict, data: str, run: str, epochs: int, resume: str, base_checkpoint: str) -> dict:
    """The run's config: the LibriTTS model's own settings, our lists, no SLM stage."""
    c = {k: v for k, v in base.items()}
    c.update(
        log_dir=run, save_freq=1, save_steps=SAVE_STEPS, log_interval=10, device="cuda", epochs=epochs,
        batch_size=BATCH, max_len=MAX_LEN, second_stage_load_pretrained=True,
        pretrained_model=resume or base_checkpoint, load_only_params=not resume,
    )
    c["data_params"] = {"train_data": os.path.join(data, "train_list.txt"), "val_data": os.path.join(data, "val_list.txt"),
                        "root_path": "", "OOD_data": "Data/OOD_texts.txt", "min_length": 50}
    c["optimizer_params"] = {"lr": LR, "bert_lr": BERT_LR, "ft_lr": FT_LR}
    loss = dict(base["loss_params"])
    # style diffusion trains from the start (the base model has it); the SLM stage never starts in this run
    loss.update(diff_epoch=0, joint_epoch=epochs + 1)
    c["loss_params"] = loss
    return c


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="/work/styletts/data")
    ap.add_argument("--run", default="/work/styletts/run")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--listen-out", default="/work/qwen-test", help="where the listening checks write")
    ap.add_argument("--trial", action="store_true", help="a few steps on the longest lines; prints the memory peak")
    args = ap.parse_args()
    if args.trial:
        # each run its own trial folders (styletts/trial for the main run, styletts/trial-long for run-long)
        suffix = styletts.run_prefix(args.run).rstrip("-")
        suffix = "-" + suffix if suffix else ""
        trial_data = os.path.join(os.path.dirname(os.path.abspath(args.run)), "trial-data" + suffix)
        os.makedirs(trial_data, exist_ok=True)
        longest_lines(os.path.join(args.data, "train_list.txt"), os.path.join(trial_data, "train_list.txt"))
        longest_lines(os.path.join(args.data, "val_list.txt"), os.path.join(trial_data, "val_list.txt"))
        args.data, args.epochs = trial_data, 1
        args.run = os.path.join(os.path.dirname(os.path.abspath(args.run)), "trial" + suffix)

    base_config, base_checkpoint = styletts.base_files()
    with open(base_config) as fh:
        base = yaml.safe_load(fh)
    os.makedirs(args.run, exist_ok=True)
    resume = newest_checkpoint(args.run)
    print(f"Starting from {resume or 'the LibriTTS model'}", flush=True)
    # beside the run folder: the script copies its config into the run folder itself
    config_path = os.path.join(os.path.dirname(os.path.abspath(args.run)), "config_balaur.yml")
    config = config_for(base, args.data, args.run, args.epochs, resume, base_checkpoint)
    config["trial_steps"] = TRIAL_STEPS if args.trial else 0
    config.update(listen_every=0 if args.trial else LISTEN_EVERY, listen_out=args.listen_out,
                  listen_root=os.path.dirname(os.path.dirname(os.path.abspath(styletts.__file__))),
                  listen_threads=LISTEN_THREADS, listen_prefix=styletts.run_prefix(args.run))
    with open(config_path, "w") as fh:
        yaml.safe_dump(config, fh)

    repo = styletts.REPO
    with open(os.path.join(repo, "train_finetune.py")) as fh:
        script = patched_script(fh.read())
    patched = os.path.join(os.path.dirname(os.path.abspath(args.run)), "train_finetune_balaur.py")
    with open(patched, "w") as fh:
        fh.write(script)
    import torch

    torch.serialization.add_safe_globals(styletts.SAFE_GLOBALS())
    os.chdir(repo)
    sys.path.insert(0, repo)
    sys.argv = [patched, "--config_path", config_path]
    runpy.run_path(patched, run_name="__main__")


if __name__ == "__main__":
    main()
