# Mistral 5 Nano: faster decoding on several NVIDIA GPUs

*Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya*

An unofficial branch of Project Maya: v1.2.45 plus the last NemoChonk Nano options ButterMeWaffle runs every day. The
engine is Project Maya's, and most of this work is already in it. What this branch adds is small:

- in open pull requests: `MAYA_NC_ROUTER_BF16` (#2274), `MAYA_NC_RP_PINNED` and `MAYA_NC_FOLLOWUP_BATCH` (#2275),
  `MAYA_NC_MTP_LAZY` and `MAYA_NC_MTP_HEAD_ROWS` (#2276), `MAYA_NC_IDX_STRIPE_GATHER` (#2316), and a fix that saves every
  open conversation at a stop, not only the first slot's (#2354);
- not sent yet: `MAYA_NC_BATCH_DRAFTS` (a fixed number of drafts while several conversations write),
  `MAYA_NC_SLOT_CUT_MIN` (no second copy of a conversation when only its end changes) and a repair of tool calls whose
  JSON leaves a list open;
- not sent, because they showed little or no gain on their own: `MAYA_NC_BATCH_GREEDY` (helps at temperature 0 only),
  `MAYA_NC_AR_PUSH1_ROWS` and `MAYA_NC_IDX_SPREAD`.

**Use upstream if it already has what you need.** The other settings in the file here exist in v1.2.45 too, though
I have not run them on it without the options above. Once they are upstream, this branch stays up but is no longer maintained.

Nothing in the code is tied to one card or to three of them; most of the changes are for tensor parallel (one model split
over several NVIDIA GPUs). **It has only been run on one machine**: 3x RTX 3090 24 GB, Linux, driver 615.78.08, CUDA 13.0,
256 GB RAM. The settings file here is that machine's; other cards and counts need their own.

## What you need

- **NVIDIA GPUs with PCIe peer-to-peer.** The example settings are for three 24 GB cards. `nvidia-smi topo -p2p r` must say `OK` between all of them. Many driver
  installs do not offer P2P on GeForce cards. Without it, these settings and speeds are untested.
- **Docker with the NVIDIA container toolkit**, or build it yourself with the CMake line in `docker/nemochonk/Dockerfile`.
- **RAM.** The settings below pin about 36 GiB for four 1M-token conversations and use up to 24 GiB more for
  conversations that are set aside. For less, lower `NC_CTX`, `--parallel` and `MAYA_NC_SLOT_MIB`.
- **Disk.** About 180 GB while converting the model, 58 GB after.

## 1. Build

```sh
git clone -b nemochonk-fast https://github.com/ButterMeWaffle/project-maya && cd project-maya
docker build -f docker/nemochonk/Dockerfile -t maya-nemochonk .      # other cards: --build-arg ARCHS=<cuda arch>
```

## 2. Convert the model

Both steps need Python 3 with numpy and only read their input. Run them on every file of the model and keep the names.

**[Maya-L](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF/tree/main/Maya-L)** (two files,
60 GB, drafter included):

```sh
mkdir -p step1 models
for f in NemoChonk-Nano-95B-A7B-Preview-Maya-L-MXFP4-0000{1,2}-of-00002.gguf; do
  python3 tools/nemochonk/gguf_fp8_round.py "$f" "step1/$f"
  python3 tools/nemochonk/gguf_q8_dense.py  "step1/$f" "models/$f"
done
```

**[Unsloth's UD-Q8_K_XL](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF)** (two files, 58 GB): the
same loop with its names, and its drafter `mtp/mtp-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` through the first script
only, into `models/`. Then set `NC_MODEL` to the first file and add `--mtp /models/<drafter file>` to `NC_ARGS`.

Unsloth's UD-Q4_K_XL cannot be converted: its dense weights are already Q8_0, made without Mistral's scales, and the
scripts need BF16. It has not been tried with this branch.

1. **FP8 rounding (closer to the original).** Mistral's release comes with scales, and its loader rounds the attention,
   shared-expert and dense weights to FP8 with them. Maya-L holds the scales, but the engine does not
   use them; Unsloth's files do not hold them, so the script reads them from Mistral's repository (about 27 MB).
2. **Q8_0 output head and DeltaProduct projections (a small loss, for speed and VRAM).** Skip this step to avoid it: use
   the files in `step1`, remove `MAYA_NC_Q8_FLOAT=1` and lower `--kv-resident` to 8192. With Q8_0, one conversation was
   about 15% faster and four about 5%, and each card had about 870 MB more room.

Both downloads were converted with these scripts and run with this branch's older version (v1.2.35) and its settings (text, a tool call, a
picture). Every converted weight matrix is bit-identical to the model the numbers below were measured on; with Unsloth's
files a few small helper tensors differ in the last digit. Maya-L is the simpler choice: with Unsloth's separate drafter
the engine kept 8,192 recent rows of K/V a conversation in VRAM instead of 24,576.

| Top-1 agreement with Mistral's reference run, 70 conversations | |
|---|---|
| the MXFP4 weights as they come | 97.29% |
| after step 1 | 98.76% |
| after steps 1 and 2 | 98.65% |

All three were measured with `MAYA_NC_PREFILL_AR_I8=0`, on this branch's older version (v1.2.35). It was not measured again
after the moves to v1.2.43 and v1.2.45.

## 3. Run

```sh
docker run -d --name maya-nemochonk --gpus all --ulimit memlock=-1 --shm-size 2g -p 127.0.0.1:8080:8080 \
  -v "$PWD/models:/models:ro" -v "$PWD/data:/data" --env-file docker/nemochonk/3x3090.env maya-nemochonk
```

The OpenAI-compatible API is at `http://localhost:8080/v1`. It has no API key, so keep it on localhost or a network you
trust. For pictures, add Maya's vision projector with `-e NC_MMPROJ=/models/<file>.gguf`. Saved conversations are
kept in `data/nc.ncslots`.

**Set these for your own cards**, in `docker/nemochonk/3x3090.env`:

- `--reserve-gb 0.3,0.9,1.8` in `NC_ARGS`: VRAM left free on each GPU. The 1.8 is for a video transcoder on the third
  card. With 0.3 on the first card about 500 MiB stayed free in use.
- `MAYA_NC_RESERVE_COVERS_EXTERNAL=0,0,1`: what other programs already use on the third card counts inside its reserve.
- `MAYA_NC_VISION_GPU=1`: the card that reads pictures.

## What the settings do

Project Maya ships nearly all of these off, so they have to be set; [SETTINGS.md](SETTINGS.md) has the details for most of them.

| Setting | What it does |
|---|---|
| `MAYA_NC_TP=1` | every layer is split over the three cards |
| `MAYA_NC_BATCH`, `TP_IDX0`, `IDX_POOL`, `WS_ALIAS`, `KV_STAGE` | the base the settings below need |
| `MAYA_NC_UPLOAD_THREADS`, `PREFAULT=16`, `UNMAP_BG`, `SEQ_PREALLOC` | faster start: about 10 s instead of 30 s with the model file in the page cache |
| `MAYA_NC_BATCH_MERGE`, `BATCH_GRAPH`, `BATCH_GRAPH_WIN`, `GDP_MERGE`, `MTP_LAZY` | conversations that write at the same time share one step, replayed as a CUDA graph |
| `MAYA_NC_BATCH_DRAFT=mtp`, `PAR_DRAFT_MAX=1`, `MTP_HEAD_ROWS`, `BATCH_FIT_CONVS`, `LOOKUP_JSON` | all of them draft in that step |
| `MAYA_NC_BATCH_DRAFTS=1` | each of them offers exactly one draft a round: 5 to 17% faster with four conversations than by confidence |
| `MAYA_NC_PREFILL_INTERLEAVE=0,1,25` | the others keep writing while a long prompt is read |
| `MAYA_NC_BF16_TC_ROWS`, `MOE_FAST=2`, `ROUTER_BF16`, `AR_PUSH1_ROWS=8` | faster steps of up to 8 tokens; the last bits can change |
| `MAYA_NC_MTP_DRAFT_VOCAB=65536` | drafts are picked from 65,536 likely tokens; the full model still checks every one |
| `MAYA_NC_Q8_FLOAT=1` | needed for the Q8_0 matrices of step 2: activations stay FP32 |
| `MAYA_NC_PREFILL_AR_I8=0` | prompt data is not rounded to 8 bits between the cards (slower, closer to the original) |
| `MAYA_NC_KV_HOST_SHARED`, `KV_STAGE_ROWS`, `--kv-resident 24576` | streamed K/V: one copy in RAM, the recent part in VRAM |
| `MAYA_NC_IDX_FAST`, `IDX_STRIPE`, `IDX_STRIPE_GATHER`, `IDX_SPREAD` | the sparse index of long conversations is spread over the cards |
| `MAYA_NC_PREFIX_SHARE`, `SLOT_KEEP`, `SLOT_FILE`, `SLOT_CUT_MIN` | shared system prompts are read once; idle conversations are set aside and survive a restart |
| `MAYA_ENGINE_QUIT_S=300` | a stop waits this long for the conversations to be saved; give `docker stop -t` more than that |
| `MAYA_NC_HOST_ALLOC=nostall`, `RP_PINNED`, `FOLLOWUP_BATCH=8` | shorter pauses after a load and on short follow-ups |

## Known limits

- NVIDIA only in practice: the AMD (HIP) and Intel (SYCL) builds of this branch have not been tried.
- Very long prompts that cannot reuse a saved start take time: 670K tokens took about 6.5 minutes, and other
  conversations slow down meanwhile.
- The index of all conversations together fits about 930K tokens in VRAM with these reserves. Past that, part of it goes
  to RAM and writing slows down.
