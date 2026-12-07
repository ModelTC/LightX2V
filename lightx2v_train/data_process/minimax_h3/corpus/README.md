# MiniMax H3 video corpus preparation

Prepare video, images, and prompts for T2AV, I2AV, and Ref2AV. The manifests
leave text conditions and video/audio latents empty.

## Four-stage workflow

All four scripts use the same `CORPUS_ROOT`. Stage 3 publishes the full record list in `$CORPUS_ROOT/dataset.json`. Stage 4 adds the scores to that file.

| Stage | Script | Input | Output |
| --- | --- | --- | --- |
| 1. Download | [01_download.sh](scripts/01_download.sh) | FilmBench, GokuScraper, CineDance and MiraData | Source files under `raw/<dataset>/` and a source index in `raw/sources.jsonl` |
| 2. Cut and caption | [02_caption.sh](scripts/02_caption.sh) | Downloaded videos, audio and source annotations | Cropped clips and task inputs, window captions, and `.pipeline/captioned.jsonl` |
| 3. Enhance prompts | [03_rewrite.sh](scripts/03_rewrite.sh) | Every successfully captioned window from stage 2 | Enhanced prompt files and `dataset.json` with one row per task and `quality: null` |
| 4. Score | [04_score.sh](scripts/04_score.sh) | The published `dataset.json`, actual clips, enhanced prompts and conditioning images | The same JSON, in the same order, with `quality.score` and its supporting evidence |

### Download on CPU, then process on two 8-GPU machines

Use the same code revision and absolute corpus path on all three machines. Both GPU workers need read/write access to the shared corpus. GPU stages coordinate through exclusive file creation, atomic rename and visible heartbeat file updates on that mount. Set these variables in each Bash shell. `HF_HUB_CACHE` and `REWRITER_MODELS` point to shared storage so both GPU nodes can reuse the downloaded weights.

```bash
cd /mnt/lm_data_afs/gushiqiao/codes/news/LightX2V
source /mnt/lm_data_afs/gushiqiao/envs/lightx2v_h3/bin/activate
export CORPUS_ROOT=/mnt/miaohua/gushiqiao/datasets/h3_video_corpus
export HF_HUB_CACHE=/mnt/miaohua/gushiqiao/models/hf_hub
export REWRITER_MODELS=/mnt/miaohua/gushiqiao/models/h3_rewriters
STAGES=lightx2v_train/data_process/minimax_h3/corpus/scripts
```

On the CPU machine, use `hf auth login` with an account approved for CineDance, or export its `HF_TOKEN`. The downloader transfers and extracts the video archives, uses FFmpeg for the MiraData source intervals, and builds `raw/sources.jsonl`. If GPU time is billed, prefetch the Omni and both H3 rewriter checkpoints in the same CPU job.

```bash
CUDA_VISIBLE_DEVICES="" bash "$STAGES/01_download.sh" --download-workers 8 --delete-extracted-archives --prefetch-models
```

Omit `--prefetch-models` to download the datasets alone. During dataset ingestion a temporary network failure retries the same pinned file or repository index after 5, 10, 20, 40 and 60 seconds. If the machine has lost its outbound route, restore connectivity and rerun the same command with the same corpus root. Already downloaded files are reused.

`--download-workers` defaults to 8. FilmBench and GokuScraper download separate videos and reference images in worker processes. The parent writes each dataset's manifest rows in source order. MiraData uses the same concurrency setting for its direct downloads and FFmpeg work. During full CineDance ingestion, extraction can overlap the download of the next tar when disk space permits. Use `--download-workers 1` for serial ingestion. To change the worker count during a run, interrupt the foreground downloader with Ctrl+C, wait for the shell prompt, then restart with the same corpus root and the new worker count.

After `01_download completed` appears in `$CORPUS_ROOT/logs/stages/01_download.log`, run the common setup above in each GPU shell, then:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_PYTHON="${VLLM_PYTHON:-$VIRTUAL_ENV/bin/python}"
# The CPU command above has already fetched all three models.
export HF_HUB_OFFLINE=1
unset OMNI_BASE_URL

# First GPU machine
bash "$STAGES/run_gpu_stages.sh" 0
```

On the second machine use the same GPU settings and run `bash "$STAGES/run_gpu_stages.sh" 1`. Start the two commands within 30 minutes of each other. Each node runs stages 2, 3 and 4 in order. Coordination uses the corpus mount. The vLLM endpoints listen on each node's loopback interface.

Stage 2 processes one source per visible GPU by default. To overlap FFmpeg decoding and x264 encoding for two sources per GPU, set `export MEDIA_WORKERS_PER_GPU=2` in both shells before launch. An eight-GPU node then reports `with 16 media workers`. Pick the concurrency by measuring completed clips per minute with the CPU quota and storage available to the job. `OMNI_CONCURRENCY` controls caption inference separately.

At startup, look for `Node 0/2 joined preprocess` and `Node 1/2 joined preprocess` in the two stage logs. Each worker refreshes its own lease every five seconds with the default settings. After an abrupt exit, allow up to two minutes for a replacement worker to detect a stale lease. Run one job per corpus root. When upgrading the coordinator, stop the previous job before restarting both nodes with the same corpus root.

Both nodes process different videos. Stage 2 distributes every prepared window across the nodes for captioning. Stage 3 uses the available GPUs for FL2VA, then for Ref2VA. Stage 4 keeps all task variants of a video on one node, so they share the visual evidence. Each model uses one vLLM replica per local GPU, with 4 concurrent Omni jobs or 16 concurrent H3 rewrite jobs per replica by default. Set `OMNI_CONCURRENCY` and `REWRITER_CONCURRENCY` in the two GPU shells to tune these limits. Throughput also depends on CPU decoding, shared storage and the number of pending samples.

Stage logs are in `logs/stages/node-<rank>/` and engine logs are in `logs/vllm/node-<rank>/`. Stage 4 assigns videos by a stable hash of the asset ID. Every task for a given video goes to the same node. Each node streams its assigned tasks and starts Omni on its first cache miss. Rank 0 publishes the final manifests in their original order after all nodes finish.

### Resume scoring on four nodes

Use the same shared `CORPUS_ROOT` and Omni model identifier as the previous run. After the previous job has stopped, run this in each of the four ZTA shells (`master-0`, `worker-0`, `worker-1`, `worker-2`). The launcher assigns ranks 0, 1, 2 and 3 respectively.

```bash
unset CORPUS_NODE_RANK
bash "$STAGES/04_score.sh" --num-nodes 4
```

For other hostnames, add `--node-rank N` on each host, with a distinct rank from 0 to 3. Changing the node count redistributes the work. A valid per-task score is reused on any rank. When a score file is missing or damaged, a matching published `quality` in the manifest can restore it. New and changed inputs are scored as each rank encounters them.

Once stage 2 has published `.pipeline/prepared.jsonl`, pass `--caption-only` as the first argument to `02_caption.sh` to resume directly from those windows. Each rank uses its existing clip captions and runs Omni for the missing ones. The exit code reports caption errors for this run. Earlier media failures remain in `logs/media_errors.jsonl`. Run the command on both nodes with their original ranks:

```bash
bash "$STAGES/02_caption.sh" --caption-only
```

To resume captioning and continue through prompt rewriting and scoring automatically, use the same shared corpus root and start one command per node:

```bash
# First node
bash "$STAGES/run_gpu_stages.sh" 0 --from-caption
# Second node
bash "$STAGES/run_gpu_stages.sh" 1 --from-caption
```

Each stage advances after both nodes finish successfully. The report includes earlier media failures for auditing. For the Qwen3-Omni vLLM build that fails to merge multimodal embeddings in mixed batches, set `OMNI_CONCURRENCY=1` on both nodes to issue one request per replica at a time.

### Run on eight H100 GPUs

Use CUDA PyTorch, `requests`, `huggingface_hub`, NumPy, Pillow, PyAV, OpenCV, FFmpeg and FFprobe. Install the media dependencies in the preprocessing environment with `python -m pip install transnetv2-pytorch==1.0.5 av opencv-python-headless`. The TransNetV2 wheel includes its weights. An existing OpenCV installation providing `cv2` also works. The serving environment needs the Qwen Omni Thinker for stages 2 and 4, and Qwen3.5 multimodal support for stage 3. The default FP8 rewriter also requires online `fp8_per_block` quantization. The H200 trial used vLLM `0.21.1rc1.dev170+g905b97adf.d20260521`.

To run the prompt rewriters in BF16, set `REWRITER_QUANT=bf16` in both GPU shells. To let vLLM select the Omni MoE kernel, set `OMNI_MOE_BACKEND=auto`; the caption and score launchers then omit `--moe-backend` and keep `TORCH_SDPA` for the multimodal encoder. The default is `triton`. Set `VLLM_PYTHON` separately in each stage shell invocation if the models require different serving environments.

For a shared virtual environment, install TransNetV2 once with `"$VIRTUAL_ENV/bin/python" -m pip install transnetv2-pytorch==1.0.5` and run `export PYTHON="$VIRTUAL_ENV/bin/python"` in both stage shells. To retry an interrupted media stage, launch the same ranks with the same `CORPUS_ROOT`. The workers retry failed sources and reuse completed media caches. Sources logged with `skip_reason: missing_audio_stream` are excluded from this audiovisual corpus.

Set the following in the shell on the preprocessing machine. For gated CineDance downloads, use an approved Hugging Face account through `hf auth login` or `HF_TOKEN`.

```bash
cd /mnt/lm_data_afs/gushiqiao/codes/news/LightX2V
source /mnt/lm_data_afs/gushiqiao/envs/lightx2v_h3/bin/activate

export CORPUS_ROOT=/mnt/miaohua/gushiqiao/datasets/h3_video_corpus
export REWRITER_MODELS=/mnt/miaohua/gushiqiao/models/h3_rewriters
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_PYTHON="${VLLM_PYTHON:-$VIRTUAL_ENV/bin/python}"
STAGES=lightx2v_train/data_process/minimax_h3/corpus/scripts

```

Run any one of the four scripts independently, or paste this block to advance after each successful stage.

```bash
bash "$STAGES/01_download.sh" --delete-extracted-archives &&
bash "$STAGES/02_caption.sh" &&
bash "$STAGES/03_rewrite.sh" &&
bash "$STAGES/04_score.sh"
```

Each script prints progress and appends it to `$CORPUS_ROOT/logs/stages/<script-name>.log`. For example, during the download run `tail -f "$CORPUS_ROOT/logs/stages/01_download.log"` in another shell. Inference engine logs are in `$CORPUS_ROOT/logs/vllm/`. A failed stage returns a nonzero exit code. Rerun the corresponding script with the same root to resume.

- **Download** defaults to CineDance parts 0–12 inclusive and 300 accepted MiraData sources. Change the limits with e.g. `--cinedance-parts 0-2 --miradata-limit 50`. Parts 0–12 contain about 472 GiB of video archives. The log reports accepted source counts and per-shard extraction. For transfers of at least 32 MiB, the Hub client reports bytes and a percentage; older Hub versions report the partial file’s allocated bytes while the transfer is active. The explicit `--delete-extracted-archives` option removes a CineDance video tar after successful full extraction and indexing; extracted videos are retained. Omit the option to keep the archives.
- **Cut and caption** passes every successfully captioned clip to the rewriters. T2AV and I2AV can share one clip and produce two task records. FilmBench, GokuScraper and MiraData use vLLM Omni on the actual audiovisual window. CineDance uses its cropped and retimed shot annotations. For an earlier run that processed only a subset, rerun from stage 2 on the same corpus root to reuse existing clips and captions.
- **Enhance prompts** uses the local H3 FL2VA rewriter on the visible GPUs for T2AV and I2AV, releases it, then runs Ref2VA. Both use FP8 language projections by default. Use `--rewriter-quant bf16` for BF16. The stage also supports `--prompt-mode api` and `--prompt-mode manual --manual-prompts PATH`. The published JSON is usable immediately, before scoring.
- **Score** can run later on its own. Reuse the same root and run `bash "$STAGES/04_score.sh"`. The script can also create the combined JSON from the family manifests of a corpus prepared with an earlier version. A score of zero is valid. An unscored record has `quality: null`.

Set `OMNI_MODEL=/path/to/Omni` to use an existing checkpoint for stages 2 and 4, or `OMNI_BASE_URL=http://127.0.0.1:PORT/v1` to use an existing vLLM endpoint exposing `h3-omni-captioner`. The endpoint must support video, still images, embedded video audio, standalone audio, multimodal cache salts and structured JSON. `PYTHON` can select the preprocessing interpreter; `VLLM_PYTHON` selects the serving interpreter. CLI options may follow any script, for example `bash "$STAGES/04_score.sh" --omni-concurrency 2`.

### Use the scored manifest

Run the score analysis once on a CPU machine with the shared corpus mounted. From the repository root:

```bash
ANALYZE=lightx2v_train/data_process/minimax_h3/analyze_corpus_scores.py
python3 "$ANALYZE" --root "$CORPUS_ROOT" --report "$CORPUS_ROOT/score_distribution.json"
# Example cutoffs for a training manifest. Omit --output to preview the retained counts.
python3 "$ANALYZE" --root "$CORPUS_ROOT" --min-score 8 --min-temporal 7 --min-audio 7 \
  --output "$CORPUS_ROOT/train_selected.json"
```

The report covers every split and includes exact score frequencies, nearest-rank percentiles, and summaries by task, source dataset and split. Selection defaults to scored training rows. Use `--tasks t2av i2av` to select FL2AV tasks, or `--min-conditioning` to require a minimum conditioning score on image-conditioned rows. The output preserves the original rows and media paths. The terminal reports both retained task rows and distinct video assets.

If scoring stopped before the two nodes published their results, add `--from-cache` to either command and give each new file a fresh name. Rows with missing scores are matched to their completed per-task score files. The script verifies the stored fingerprint against the prompt, rubric, clip and conditioning images, which requires reading media for cache hits. The report lists missing, stale and verified files and the evaluator used; `--evaluator` can restrict recovered scores to one model. The distribution describes the scored rows available during the scan.

`dataset.json` is a JSON array. Each record includes its unique sample ID, source, task, split, source frame range, output dimensions, frame rate and count, original and enhanced prompts, absolute media paths, conditioning inputs and provenance. Stage 4 reads the final prompt from each record's `training_prompt`. Keep edits intended for scoring in that field.

To write a filtered JSONL without modifying the full manifest, choose a minimum score for your experiment. For example:

```bash
jq -c --argjson min 8 '.[] | select(.split == "train" and .quality.score != null and .quality.score >= $min)' \
  "$CORPUS_ROOT/dataset.json" > "$CORPUS_ROOT/train_score_ge8.jsonl"
```

The result is `quality.score`, from 0 to 10. The same object stores the visual, temporal, audio and conditioning scores, supporting evidence, evaluator and rubric version. The weights are 4, 2, 3 and 1 respectively. T2AV uses the first three dimensions with their weights renormalized. Scores preserve the original train, validation and review assignments.

- **Clip observations** use the cropped video and a timestamped sheet with the first, middle and last frames of up to four shots before Omni sees any candidate text. A separate request inspects the last frame. OpenCV tracks features within each shot and fits them with RANSAC. Consistent image drift can help identify reversed camera directions in a stationary scene. Strong foreground motion, zoom and occlusion can leave the camera direction uncertain. Concurrent and adjacent tasks reuse these observations in bounded memory. Existing `score_blind_visual.json` files with matching fingerprints are also reused.
- **Once per final task prompt**, Omni reads the actual crop, observations and `training_prompt` together. I2AV includes the first frame and Ref2AV includes the ordered reference images. A second request hears the decoded soundtrack separately to check sounds, music and dialogue. Each task keeps its result beside the prompt in `score_t2av.json`, `score_i2av.json` or `score_ref2av.json`.

On a fresh, asset-ordered manifest, scoring issues two observation requests per clip and two judging requests per task prompt, before retries. Editing a prompt invalidates that task's final score. A later run regenerates the observations if it needs them and finds no matching legacy observation file. Replacing the clip or changing its shot timeline invalidates both the observations and final scores. A fully cached run verifies media fingerprints and publishes the scores without starting vLLM. The `scoring` object in `report.json` gives scored and unscored task counts, the mean score and elapsed time.

If the blind clip observation runs out of output tokens, the client discards the incomplete JSON and retries with concise instructions. A final attempt can use a larger token budget. A failed sample stays in the manifest with `quality: null`. Its ID and error appear in `logs/score_errors.jsonl`. Rerun `--stage score` to retry. Local server logs are under `logs/vllm/score-*.log`.

### MiraData selection

The `miradata` source uses the official v1 9K CSV. It samples direct
Pexels and Videvo URLs, cuts the CSV interval without losing the audio, and
keeps up to `--miradata-limit` accepted source videos. Missing streams,
unavailable URLs and audio below the peak gate are recorded in
`raw/miradata/download_audit.jsonl`. Each final MiraData segment is checked
again after cutting. The CSV supplies visual captions. Omni listens to the actual cropped soundtrack to describe audio. The source text is retained for provenance.
[MiraData dataset card](https://huggingface.co/datasets/TencentARC/MiraData)

## Outputs

```text
$CORPUS_ROOT/
  raw/
    filmbench/  goku/  cinedance/  miradata/
    sources.jsonl
  .pipeline/captioned.jsonl
  fl2av_dataset/data/         # T2AV and I2AV clips, first frames and prompts
  ref2av_dataset/data/        # Ref2AV clips, numbered reference images and prompts
  dataset.json               # all task records; stage 4 fills quality
  report.json
  logs/stages/               # one append-only log per Bash entry point
```

- `dataset.json` at the corpus root is the complete manifest across sources, task families and splits. The files inside each family below are compatible training and evaluation views.
- `fl2av_dataset/dataset.json` holds T2AV and I2AV. The two task records
  share one video asset. I2AV uses the prepared video's first frame and keeps
  the source image separately when supplied. A stable hash of the source group reserves about 1% of groups for `validation.json` in each family. Sibling windows and T2AV/I2AV views share the split. FilmBench groups by prompt UID when available, MiraData by source URL.
- `ref2av_dataset/dataset.json` holds sources with supplied references.
  References, videos, images, and prompts are stored under each dataset's
  `data/le_6s/` directory. Asset paths in the manifests are absolute.
- `report.json` records counts. `logs/media_skipped.jsonl` lists sources that
  lack a complete audio/video window or a required stream or annotation.
  `logs/errors.jsonl` lists unfinished items from media preparation and prompt rewriting.

FilmBench uses its published T2V/R2V task and Chinese prompt. GokuScraper
selects Seedance 2.0 videos, treats supplied images as references, and records
the original generation task as unknown. CineDance joins the selected video
tars to shot annotations by video ID.

## Video windows and shot timestamps

The training clip is 124 frames at 24 fps, or 5.1667 seconds. Both streams use
the same interval. A complete clip requires source video and source audio
through its end. Coverage is planned on that common interval. The encoder does not extend the
last frame or add trailing silence. `source_start_frame` and
`source_end_frame` use the source's 24 fps timeline, including the start
frame and excluding the end frame. All clips belong to the `le_6s` bucket.

CineDance uses the original shot annotations to choose each start. After one
window, the next window begins on the closest eligible shot start within
half a second of the previous end. If there is no such shot, windows run
back to back. This allows small overlaps and gaps, while keeping the exact
training frame count. Shot starts are rounded to the nearest 24 fps frame
when choosing a cut. The manifest retains the actual source interval.

In the six-shot `night_bokeh` example, source shots 3 and 5 start at
4.67 s and 10.09 s in the annotations. The cuts use the following source frames.

| Clip | Source frames (end exclusive) | Source time, seconds | Source shots in the clip |
| --- | --- | --- | --- |
| 1 | 0–124 | 0.000–5.167 | 1, 2, beginning of 3 |
| 2 | 112–236 | 4.667–9.833 | 3, beginning of 4 |
| 3 | 242–366 | 10.083–15.250 | 5, beginning of 6 |

The first two clips share 12 frames. Six source frames fall between the second
and third clips. Before prompt enhancement the pipeline intersects each shot
and transcript with the clip, subtracts the actual start and restarts shot
numbering at one. For example, source shot 6 starts at 12.51 s and is labeled
`Shot 2 [2.427s-5.167s]` in clip 3. Intersections preserve partial shots.
`annotation_gaps` records spans without source labels.

FilmBench, GokuScraper and MiraData cover both ends when multiple full windows fit, allowing up to 12 frames of overlap at 24 fps. A 360-frame source gives [0,124), [118,242), [236,360). A short source with one window favors complete timed utterances and shots where available. A long source contributes at most 12 windows spread across its duration. For causal training use the original video and the stored frame ranges to sample continuous, disjoint history and target intervals. MiraData
first crops the original URL to the source interval in its CSV. A continuous
27.689-second interval with audio throughout yields five complete clips.
TransNetV2 locates shot boundaries on the source frame timestamps. A short reversible brightness flash with matching composition on either side is suppressed. CineDance uses the published annotations for all descriptions. An independent cut-time check matches detected boundaries to annotated cuts within 0.5 s. Sources with boundary F1 below 0.70 go to `review.json` for inspection. The score measures timing agreement, not caption quality.

Frames are scaled proportionally and center-cropped onto a 32-pixel grid.
The default area cap is 1344 × 768 pixels per frame. The manifest records the
encoded dimensions, frame count, source interval and visual token count.

## Prompt enhancement

Each fresh rewrite uses a random seed and receives the task, output width and
height, frame count, frame rate, and clip duration. The T2AV and I2AV prompt
files are generated separately for the same video. A completed rewrite can be
reused when resuming with the same input and configuration.

CineDance uses only text evidence from the intersecting source annotations for prompt writing. H3 chooses between concise and detailed source-derived visual descriptions for each shot. The renderer inserts the chosen prose, official style where available, and the locally aligned audio. It preserves nearly complete visual shots within one output frame of rounding; speech always uses the exact audio window.
The readable input to the rewriter is saved in `shots.txt`. Each task's
enhanced text is saved beside it as `prompt_t2av.txt` or `prompt_i2av.txt`
for FL2AV clips. Timed dialogue that crosses a cut keeps only words with
alignment inside the window. A missing audio description is marked unspecified.
For the other sources the Omni Thinker reads the actual cropped MP4 with its own audio, then hears the same soundtrack without the image. The client keeps verbatim lines when both passes agree after punctuation/case normalization and their indicated shots overlap. It reconciles the sound descriptions separately and records both original model responses. Each visual request receives a video encoded from exactly one shot plus its last real frame as a separate still. Single-frame shots use the still alone. This prevents a later cut from leaking into that request. It can still miss fast motion between sampled frames. Only after gathering observations does a text-only request try to recover grounded names from the original prompt. The H3 rewriter receives the resulting shot descriptions, grounded terms, first/last observed frames from the local shots and task conditioning images. Original source wording and direct observations remain separate from enhanced text. Audio and quoted dialogue come from the observation, shared across task views. A clip's observations and provenance are saved in `window_caption.json`; the full raw source prompt remains in the manifest. An independent shot or ASR quality check remains useful when a cut or spoken line is ambiguous. The H3 rewriter returns one description for each shot. The
pipeline renders the final numbered shot labels and clip-local start and end
times from the cut metadata, keeping those times consistent between the
media and the enhanced prompt.
[MiniMax H3 guides](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/main/docs)
