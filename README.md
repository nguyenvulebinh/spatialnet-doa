# SpatialNet-DOA

SpatialNet-DOA enhances one direction from a multi-microphone mixture. The input is the mixture and a target azimuth. The output is one waveform. The mixture has one channel per microphone: M is the length of `mics_m` in the array geometry. Direction is applied with FiLM: an embedding of `(cos θ, sin θ)` scales and shifts the encoder and every SpatialNet layer.

The bundled example is a 4-microphone square, 66 mm on a side. A different array is a different geometry file and a device-floor recording with that same channel count.

Training uses negative SI-SDR on rows where someone is speaking at the queried angle, and a silence loss on null-direction rows (an angle where nobody is speaking).

The data pipeline is audio-only. It places mono speech in a simulated room, on a microphone array you choose, and mixes noise. It does not read video.

## Layout

- `samples/` — a few synthetic clips so the data steps run with no download
- `scripts/` — the three data steps, plus optional checks
- `synth/` — the data library:
  - `corpus.py` speech manifest, `lrs.py` LRS2/LRS3 adapter
  - `noise_bank.py` step 1 screening, `room_noise.py` noise mix
  - `planner.py` step 2, `render.py` and `metadata.py` step 3
- `spatialnet_doa/` — the model and the manifest loader
- `train.py` — Hugging Face Trainer
- `infer.py` — enhance a recording at chosen azimuths
- `checkpoints/spatialnet_doa_xvf3800/` — a trained checkpoint (6.6 MB) for the bundled 4-mic square
- `estimator_doa/` — classical NormMUSIC direction estimate, used by `infer.py --visualize-doa`
- `samples/XVF3800_sample.wav` — a real 6-channel XVF3800 recording for `infer.py`

Generated audio and manifests go to `data-bin/doa_synthetic/`, which is gitignored.

```bash
pip install -r requirements.txt -r requirements-data.txt
```

## 1. Make data

No external corpus is required. From this directory:

```bash
python scripts/1_prepare_noise.py              # noise banks
python scripts/2_plan_sessions.py --seed 1234  # session_plan.jsonl, no audio yet
python scripts/3_render_sessions.py --all      # mixtures and train/dev/test.jsonl
```

| Step | Reads | Writes |
| --- | --- | --- |
| 1 | device-floor recording, mono noise clips | `data-bin/doa_synthetic/noise/` |
| 2 | speech manifest, array geometry, step 1 noise index | `manifests/session_plan.jsonl` |
| 3 | session plan | `sessions/.../mixture.wav`, `manifests/{train,dev,test}.jsonl` |

Run them in order. Step 2 stores noise-clip paths on each session, so it needs step 1. All three default to `samples/`. This renders one train, one dev, and one test session: enough to see the pipeline and to overfit a tiny run, not a training set. `scripts/make_sample_corpus.py` regenerates `samples/` if you need to.

Optional after step 3: `scripts/check_dataset.py` checks files, SNR, and angle labels. `scripts/resample_null_rows.py` keeps only a fraction of null-direction rows in train and dev.

### Swap the speech, the array, or the noise

The contracts (manifest fields, angle convention, noise folders) are in [samples/README.md](samples/README.md). Short version:

- Speech (step 2): a JSONL file of mono clips. Sessions never mix two clips with the same `speaker`. Pass `--corpus path/to/manifest.jsonl`.
- LRS2 and LRS3 (step 2): one adapter, `--corpus lrs`, with the CSV and media layout described in `samples/README.md`. Place them at `data-bin/lrs2` and `data-bin/lrs3`.
- Array (step 2): a JSON file of `[x, y, z]` positions in meters, one row per microphone. Pass `--geo path/to/array.json`. Azimuth 0° is +x and 90° is +y, in the array frame. The model does not see the coordinates. Training sizes the encoder from `mics_m`, so a checkpoint does not transfer to a different microphone count.
- Noise (step 1): a device-floor recording with one channel per microphone, plus mono clips. `--device-floor` and `--clips-dir` point at them. `--channels` picks which channels of a wider recording to keep, in geometry order; `--channels 2,3,4,5` is the XVF3800 example (four raw mics; channel 0 is the device beam and channel 1 is the device ASR stream). Clips under `train/`, `dev/`, or `test/` keep that split. Optional `common_tilt` on the geometry is a shared high-frequency rolloff. The bundled square sets `-0.45` (fit to that XVF3800). Omit it for no rolloff.

A new array means rerunning all three steps, then training.

## 2. Train

```bash
python train.py --manifests-dir data-bin/doa_synthetic/manifests --output-dir runs/spatialnet_doa
```

More than one GPU:

```bash
CUDA_VISIBLE_DEVICES=0,1 bash train.sh
```

`CUDA_VISIBLE_DEVICES`, `MANIFESTS_DIR`, `OUTPUT_DIR`, and `INIT_FROM` are optional. Metrics go to WandB only if you pass `--report-to wandb`.

A model trained only on `samples/` is a smoke run.

## 3. Enhance a recording

```bash
python infer.py                                   # bundled XVF3800 sample, 45 and 315 degrees
python infer.py --wav rec.wav --mic-channels 2,3,4,5 --theta-range 0-315 --theta-step 45
pip install -r requirements-viz.txt
python infer.py --visualize-doa                   # also doa_estimated.json and .png
```

Outputs go to `runs/infer/`: `mic0_ref.wav` and one `enhanced_theta{deg}.wav` per azimuth, each normalized to -23 dBFS unless you pass `--no-normalize`.

The bundled checkpoint was trained on the 66 mm square in `samples/geo/square_66mm.json`, with the XVF3800 high-frequency rolloff. `--mic-channels` lists recording channels in that file's `mics_m` row order; for the XVF3800 sample that is `2,3,4,5`. Angles are in the same frame: 0° is +x and 90° is +y. The channel count must match the checkpoint, and `infer.py` stops with a message if it does not.

`--visualize-doa` runs NormMUSIC on the same channels, using the positions in `--geo` (default: the bundled square). Use it to check which angles to pass to `--theta-deg`. On the sample it finds peaks at 57° and 301°, near the two talkers.

A model you trained on another array loads with `--checkpoint runs/<run>/final`, plus that array's `--mic-channels` and `--geo`.

## License

Code, the checkpoint, and the bundled samples are released under the [MIT License](LICENSE).