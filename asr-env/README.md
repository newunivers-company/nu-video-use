# Reproducible local ASR environments

Local ASR is intentionally isolated from the small project environment. The
two lock files record the top-level package versions validated on the reference
CUDA host. Model and aligner commits are pinned separately in
`helpers/asr_models.json`; workers resolve those immutable snapshots before
loading a default model.

```bash
uv venv --python 3.12 ~/asr-lab/envs/whisperx
uv pip install --python ~/asr-lab/envs/whisperx/bin/python \
  -r asr-env/whisperx.lock.txt

uv venv --python 3.13 ~/asr-lab/envs/qwen
uv pip install --python ~/asr-lab/envs/qwen/bin/python \
  'torch==2.11.0' 'torchaudio==2.11.0' --torch-backend cu128
uv pip install --python ~/asr-lab/envs/qwen/bin/python \
  -r asr-env/qwen.lock.txt
```

Run `video-use doctor --deep` after installation. Package versions and model
revisions should be changed only together with an ASR regression report.
