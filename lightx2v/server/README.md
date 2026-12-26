# LightX2V Server

## Overview

The LightX2V server is a distributed video/image generation service built with FastAPI that processes image-to-video and text-to-image tasks using a multi-process architecture with GPU support. It implements a sophisticated task queue system with distributed inference capabilities for high-throughput generation workloads.

## Directory Structure

For request defaults, model/task capability checks, and adding fields across CLI,
Python, JSON, forms and OpenAI, see [Adding Request Parameters](../../docs/EN/source/developer_guides/request_parameters.md).

```
server/
├── __init__.py
├── __main__.py              # Entry point
├── main.py                  # Server startup
├── config.py                # Configuration
├── task_manager.py          # Task management
├── schema.py                # Service envelopes and Spec-generated request models
├── api/
│   ├── __init__.py
│   ├── router.py            # Main router aggregation
│   ├── deps.py              # Dependency injection container
│   ├── request_parsing.py   # Schema-driven form decoding and documentation
│   ├── server.py            # ApiServer class
│   ├── files.py             # /v1/files/*
│   ├── service_routes.py    # /v1/service/*
│   └── tasks/
│       ├── __init__.py
│       ├── common.py        # Common task operations
│       ├── generation.py    # Unified task submission and synchronous generation
│       ├── submission.py    # Shared admission and image waiting
│       ├── sync.py          # Shared synchronous image routes
│       ├── video.py         # Compatibility: POST /v1/tasks/video
│       └── image.py         # POST /v1/tasks/image
├── services/
│   ├── __init__.py
│   ├── file_service.py      # File service (unified download)
│   ├── distributed_utils.py # Distributed manager
│   ├── inference/
│   │   ├── __init__.py
│   │   ├── worker.py        # TorchrunInferenceWorker
│   │   └── service.py       # DistributedInferenceService
│   └── generation.py       # Shared GenerationService
├── media/
│   ├── __init__.py
│   ├── base.py              # MediaHandler base class
│   ├── image.py             # ImageHandler
│   └── audio.py             # AudioHandler
└── metrics/                 # Prometheus metrics
```

## NVIDIA quantized inference

Install the standalone Triton package from the repository root with
`python -m pip install ./lightx2v_kernel/nvidia/triton`. For a supported DiT,
enable `dit_quantized`, point `dit_quantized_ckpt` at the matching per-channel
checkpoint and set `dit_quant_scheme` to `fp8-triton` or `int8-triton`. Both use per-token
activation quantization and apply the scales in the matrix multiplication
epilogue. These paths have no build-time dependency on the optional CUDA
extension. The first request can trigger Triton JIT compilation.

MiniMax-H3 uses these scheme names directly. Its `rms_type` option accepts
`rmsnorm-triton`. For models using `rms_norm_type` or `t5_rms_norm_type`, use `rmsnorm-triton`
to select the same RMSNorm implementation on NVIDIA. FP8 requires native
FP8 Tensor Cores (SM89 or newer). On A100, use an INT8 checkpoint and
`int8-triton`. When upgrading a Wan deployment with shared CPU weights, restart
all workers together to use the new FP32 weight scale layout.

## NUMA-local CPU offload weights

On Linux CUDA hosts with known GPU NUMA topology, enable rank-local pinned
weight placement in the model configuration:

```json
{
  "cpu_offload": true,
  "offload_granularity": "block",
  "cpu_offload_numa": true
}
```

The existing inference, server and Python pipeline entry points use the same
loader. GPU topology is resolved through CUDA; no CPU affinity or launcher
environment settings are required. Each rank owns one arena using the existing
SysV/NUMA/CUDA-registration backend. Ordinary checkpoint and adapter loading and
per-GPU H2D transfers are preserved. Compatibility follows the operator's CPU
storage contract, including ordinary floating weights and common per-channel
FP8/INT8 backends such as Q8F and Triton. Operators must declare their
CPU storage through `base_attrs` or `tensor_name` and any final dtype conversion
through `cpu_storage_dtype`. The loader checks that final operator tensors still
reference the registered arena and rejects undeclared CPU state. NVFP4, GGUF,
Marlin and `fp8-pertensor` use specialized loading/storage paths that require
separate adaptations and are rejected before checkpoint loading. Ordinary
backend hardware and checkpoint requirements still apply. The
option defaults to false and requires static CPU block offload. Use `true` to require
NUMA placement. With `"auto"`, the loader falls back to ordinary block offload
when GPU NUMA topology, node binding or System V IPC is unavailable, or when
IPC permissions or segment limits prevent allocation. Out-of-memory, attach,
CUDA registration and cleanup errors propagate. Lazy loading, TP, shared weights
and contiguous offload are unsupported.
For non-layered Qwen Image T2I/I2I with an unquantized DiT, the loader can
merge `lora_configs` into CPU weights at startup before placing them in the
arena. These adapters stay fixed for the lifetime of the runner. Other LoRA
loading modes, including `lora_mode="separate"` and `lora_mode="consumer"`, are unsupported.
Call `runner.close()` after serving stops to retire transfers and release the arena.
For the Python pipeline, call `pipeline.runner.close()` in a `finally` block.
The InfiniteTalk/Wan model constructor and runner factory also release adopted
NUMA weights if later inference-module, encoder or warmup initialization fails.

## Architecture

### System Architecture

```mermaid
flowchart TB
    Client[Client] -->|Send API Request| Router[FastAPI Router]

    subgraph API Layer
        Router --> TaskRoutes[Task APIs]
        Router --> FileRoutes[File APIs]
        Router --> ServiceRoutes[Service Status APIs]

        TaskRoutes --> CreateTask["POST /v1/tasks/ - Create Task"]
        TaskRoutes --> CreateTaskForm["POST /v1/tasks/form - Upload and Create Task"]
        TaskRoutes --> CreateTaskSync["POST /v1/tasks/sync - Generate Image Synchronously"]
        TaskRoutes --> GetTaskResults["GET /v1/tasks/{id}/results - List All Artifacts"]
        TaskRoutes --> CreateVideoTask["POST /v1/tasks/video - Create Video Task"]
        TaskRoutes --> CreateImageTask["POST /v1/tasks/image - Create Image Task"]
        TaskRoutes --> CreateVideoTaskForm["POST /v1/tasks/video/form - Form Create Video"]
        TaskRoutes --> CreateImageTaskForm["POST /v1/tasks/image/form - Form Create Image"]
        TaskRoutes --> ListTasks["GET /v1/tasks/ - List Tasks"]
        TaskRoutes --> GetTaskStatus["GET /v1/tasks/{id}/status - Get Status"]
        TaskRoutes --> GetTaskResult["GET /v1/tasks/{id}/result - Get Result"]
        TaskRoutes --> StopTask["DELETE /v1/tasks/{id} - Stop Task"]

        FileRoutes --> DownloadFile["GET /v1/files/download/{path} - Download File"]

        ServiceRoutes --> GetServiceStatus["GET /v1/service/status - Service Status"]
        ServiceRoutes --> GetServiceMetadata["GET /v1/service/metadata - Metadata"]
    end

    subgraph Task Management
        TaskManager[Task Manager]
        TaskQueue[Task Queue]
        TaskStatus[Task Status]
        TaskResult[Task Result]

        CreateVideoTask --> TaskManager
        CreateImageTask --> TaskManager
        CreateTaskSync --> TaskManager
        TaskManager --> TaskQueue
        TaskManager --> TaskStatus
        TaskManager --> TaskResult
    end

    subgraph File Service
        FileService[File Service]
        DownloadMedia[Download Media]
        SaveFile[Save File]
        GetOutputPath[Get Output Path]

        FileService --> DownloadMedia
        FileService --> SaveFile
        FileService --> GetOutputPath
    end

    subgraph Media Handlers
        MediaHandler[MediaHandler Base]
        ImageHandler[ImageHandler]
        AudioHandler[AudioHandler]

        MediaHandler --> ImageHandler
        MediaHandler --> AudioHandler
    end

    subgraph Processing Thread
        ProcessingThread[Processing Thread]
        NextTask[Get Next Task]
        ProcessTask[Process Single Task]

        ProcessingThread --> NextTask
        ProcessingThread --> ProcessTask
    end

    subgraph GenerationLayer[Generation Service]
        Generation[GenerationService]
    end

    subgraph Distributed Inference Service
        InferenceService[DistributedInferenceService]
        SubmitTask[Submit Task]
        Worker[TorchrunInferenceWorker]
        ProcessRequest[Process Request]
        RunPipeline[Run Inference Pipeline]

        InferenceService --> SubmitTask
        SubmitTask --> Worker
        Worker --> ProcessRequest
        ProcessRequest --> RunPipeline
    end

    TaskQueue --> ProcessingThread
    ProcessTask --> Generation
    Generation --> InferenceService
    GetTaskResult --> FileService
    DownloadFile --> FileService
    Generation --> FileService
    FileService --> MediaHandler
```

## Task Processing Flow

```mermaid
sequenceDiagram
    participant C as Client
    participant API as API Server
    participant TM as TaskManager
    participant PT as Processing Thread
    participant GS as GenerationService
    participant FS as FileService
    participant DIS as DistributedInferenceService
    participant TIW0 as TorchrunInferenceWorker<br/>(Rank 0)
    participant TIW1 as TorchrunInferenceWorker<br/>(Rank 1..N)

    C->>API: POST /v1/tasks/<br/>or a compatibility endpoint
    API->>TM: create_task()
    TM->>TM: Generate task_id
    TM->>TM: Add to queue<br/>(status: PENDING)
    API->>PT: ensure_processing_thread()
    API-->>C: TaskResponse<br/>(task_id, status: pending)

    Note over PT: Processing Loop
    PT->>TM: get_next_pending_task()
    TM-->>PT: task_id

    PT->>TM: acquire_processing_lock()
    PT->>TM: start_task()<br/>(status: PROCESSING)

    PT->>PT: Select service by task type
    PT->>GS: generate_with_stop_event()

    alt Image is URL
        GS->>FS: download_media(url, "image")
        FS->>FS: HTTP download<br/>with retry
        FS-->>GS: image_path
    else Image is Base64
        GS->>GS: resolve_image_path()
        GS-->>GS: image_path
    else Image is local path
        GS->>GS: use existing path
    end

    alt Audio is URL (Video only)
        GS->>FS: download_media(url, "audio")
        FS->>FS: HTTP download<br/>with retry
        FS-->>GS: audio_path
    else Audio is Base64
        GS->>GS: resolve_audio_path()
        GS-->>GS: audio_path
    end

    GS->>DIS: submit_task_async(task_data)
    DIS->>TIW0: process_request(task_data)

    Note over TIW0,TIW1: Torchrun-based Distributed Processing
    TIW0->>TIW0: Check if processing
    TIW0->>TIW0: Set processing = True

    alt Multi-GPU Mode (world_size > 1)
        TIW0->>TIW1: broadcast_task_data()<br/>(via DistributedManager)
        Note over TIW1: worker_loop() listens for broadcasts
        TIW1->>TIW1: Receive task_data
    end

    par Parallel Inference across all ranks
        TIW0->>TIW0: input_info = runner.prepare_request(task_data)
        TIW0->>TIW0: runner.run_request(input_info)
    and
        Note over TIW1: If world_size > 1
        TIW1->>TIW1: input_info = runner.prepare_request(task_data)
        TIW1->>TIW1: runner.run_request(input_info)
    end

    Note over TIW0,TIW1: Synchronization
    alt Multi-GPU Mode
        TIW0->>TIW1: barrier() for sync
        TIW1->>TIW0: barrier() response
    end

    TIW0->>TIW0: Set processing = False
    TIW0->>DIS: Return result (only rank 0)
    TIW1->>TIW1: Return None (non-rank 0)

    DIS-->>GS: TaskResponse
    GS-->>PT: TaskResponse

    PT->>TM: complete_task()<br/>(status: COMPLETED)
    PT->>TM: release_processing_lock()

    Note over C: Client Polling
    C->>API: GET /v1/tasks/{task_id}/status
    API->>TM: get_task_status()
    TM-->>API: status info
    API-->>C: Task Status

    C->>API: GET /v1/tasks/{task_id}/result
    API->>TM: get_task_status()
    API->>FS: stream_file_response()
    FS-->>API: Video/Image Stream
    API-->>C: Output File
```

## Task States

```mermaid
stateDiagram-v2
    [*] --> PENDING: create_task()
    PENDING --> PROCESSING: start_task()
    PROCESSING --> COMPLETED: complete_task()
    PROCESSING --> FAILED: fail_task()
    PENDING --> CANCELLED: cancel_task()
    PROCESSING --> CANCELLED: cancel_task()
    COMPLETED --> [*]
    FAILED --> [*]
    CANCELLED --> [*]
```

## API Endpoints

### Task APIs

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v1/tasks/` | POST | Submit image, video or action tasks |
| `/v1/tasks/form` | POST | Upload files and submit a task |
| `/v1/tasks/sync` | POST | Generate an image and return its encoded bytes or a presigned upload receipt |
| `/v1/tasks/video` | POST | Create video generation task |
| `/v1/tasks/video/form` | POST | Create video task with form data |
| `/v1/tasks/image` | POST | Create image generation task |
| `/v1/tasks/image/form` | POST | Create image task with form data |
| `/v1/tasks/image/sync` | POST | Compatibility endpoint for synchronous image generation |
| `/v1/tasks` | GET | List all tasks |
| `/v1/tasks/queue/status` | GET | Get queue status |
| `/v1/tasks/{task_id}/status` | GET | Get task status |
| `/v1/tasks/{task_id}/results` | GET | List all generated artifacts |
| `/v1/tasks/{task_id}/results/{name}` | GET | Download one artifact |
| `/v1/tasks/{task_id}/result` | GET | Get task result (stream) |
| `/v1/tasks/{task_id}` | DELETE | Cancel task |
| `/v1/tasks/all/running` | DELETE | Cancel all running tasks |

### File APIs

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v1/files/download/{path}` | GET | Download output file |

### Service APIs

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v1/service/status` | GET | Get service status |
| `/v1/service/metadata` | GET | Get service metadata |

## Request Models

Submit image, video and action requests through `POST /v1/tasks/`, or upload files with `POST /v1/tasks/form`. Each task can produce multiple named artifacts. The server uses the runner's actual result records; Specs contain only tasks and input arguments.

Use `POST /v1/tasks/sync` to wait for image generation and receive the encoded bytes. When the request omits `save_result_path`, the server uses `request_defaults.save_result_path`. The effective suffix selects PNG (`.png` or no suffix), JPEG (`.jpg` or `.jpeg`) or WebP (`.webp`). Other suffixes return HTTP 400 before the task is queued. MiniMax-H3-Image accepts `quality` for JPEG and WebP (integer 0–100). When both the request and deployment omit quality, OpenCV uses quality 95 for JPEG and lossless encoding for WebP. Supplying `presigned_url` uploads the encoded image with its media type and returns a JSON receipt.

The synchronous endpoint uses the same Spec-generated request body as the asynchronous endpoint. Multi-task services require `task` in the request. Single-task services omit it. Query parameters `timeout_seconds` and `poll_interval_seconds` default to `600` and `0.5`. The legacy `/v1/tasks/image/sync` uses the same handler.

Legacy `/v1/tasks/image/`, `/v1/tasks/video/`, their form endpoints, `/v1/tasks/image/sync`, and OpenAI image APIs remain compatible. They call the same internal submission and generation services. A legacy image/video request fails after execution if the required artifact was not produced.

Model inference fields are declared once in each model's `request_spec.py` Spec. At startup, the server uses these definitions to generate Pydantic request models and OpenAPI documentation for its supported tasks. The CLI uses the same types, descriptions, choices and numeric constraints.

`TaskRequest` contains service fields such as task IDs, uploads, LoRA controls and reuse settings. They do not maintain a second collection of model input fields. Python-only callbacks and tensor-return controls are excluded through `server=False`.

To add an inference parameter, declare an `Argument` in the model's Spec, add it to the model's `InputInfo` if needed, and implement its use in the runner. JSON and form endpoints pick it up automatically; the OpenAI image adapter also reuses these fields while keeping its own protocol conventions.

Asynchronous tasks receive an output path automatically when no path is configured or supplied. `save_result_path` remains the primary artifact path. Synchronous image APIs keep the encoded image in memory.

`GET /v1/tasks/{task_id}/results` returns a list of `name`, `type`, `media_type` and `url` records. Download one through `GET /v1/tasks/{task_id}/results/{name}`. DreamZero, Cosmos3 joint modes, Motus and LingBot-VA can expose video and action under one task ID. Action files retain the runner's NPY or JSON format. The legacy singular `/result` endpoint keeps its primary-file behavior and output-directory restriction. In-memory result URLs return HTTP 410 after cache eviction.

Single-file image/video runners reuse `BaseRunner.get_outputs()`. Multi-file runners call `record_output(type, path)` after saving each artifact, preserving their existing Python/CLI return values.

Omitted or null `negative_prompt` uses startup/default values. The field must be supported by the selected model/task. When CFG is disabled, explicitly supplied values, including `""`, are ignored with a warning. With CFG enabled, empty text can still use model templates and does not disable CFG.

Single-task services use their startup task and do not expose a `task` request field; including it in JSON or form data is rejected with HTTP 422. For runners that support multiple tasks, every native JSON or form request must specify `task`; unsupported tasks are rejected. The OpenAI image generation and editing endpoints select `t2i` and `i2i`, respectively, and supply the selector internally only for multi-task services.

Multi-task services include BAGEL, Flux2, HiDream-O1-Image, Z-Image, LingBot-Video, HunyuanImage3 (image tasks only), LTX2/LTX2.5, Wan2.2 TI2V-5B and Cosmos3 Omni. They can start without `--task`; CLI inference still selects one task with `--task`. LTX2's specialized `ltx2_s2v` and `v2av` deployments retain their startup task and dedicated configs. Cosmos3 uses an explicit `model_variant` in the startup config; see [Cosmos3 examples](../../scripts/cosmos3/README.md).

Native image and video request schemas accept the inference fields supported by their runners, including animation conditions, action/state paths, LTX reference controls, and image-edit options. The runner validates whether a field is supported by the selected model, task, and startup configuration. Unknown JSON or form fields are rejected with HTTP 422; startup settings such as `infer_steps` and `warmup` belong in the startup configuration.

Only `seko_talk` tasks `s2v` and `rs2v` support `resize_mode` and `fixed_area` requests for image and mask resizing. Omitted or null values use the startup config. A `size` request for these tasks requires the configured or requested `resize_mode` to be `fixed_shape`.

The `/form` endpoints accept the same named request fields as the JSON endpoints, alongside their existing file uploads. Encode structured values such as `size`, `image_frame_indices`, `image_strength` lists, `ref_image_paths`, `talk_objects`, and WorldPlay `pose` objects as JSON strings. For example, use `size='[480,832]'`. Prompts retain their submitted text. `layout_bboxes` accepts JSON arrays/objects or a JSON file path.

Video, pose-video, mask-video, action, and state paths refer to files or directories on the server. Image and audio inputs retain their existing URL, Base64, and local-path handling. Python-only inputs such as callbacks and in-memory policy tensors are not exposed as JSON fields; synchronous image APIs select tensor output internally.

### Presigned sync image client

`scripts/server/post_sync_i2i_presigned.py` reads the running service's `/openapi.json` to select the request schema and image type. `--task` defaults to `i2i`; the client includes it only for multi-task services. Single-image fields receive a string, while multi-image fields receive a list even for one image.

```bash
python scripts/server/post_sync_i2i_presigned.py \
  --url http://localhost:8000 \
  --task i2i \
  --prompt "Change the background to a beach." \
  --image_path input.png \
  --presigned_url "https://storage.example/upload-presigned-url"
```

Replace the image path and presigned upload URL. Use `--task t2i` without image inputs for a multi-task service's text-to-image request. Single-task services keep their startup task.

## Configuration

### Environment Variables

see `lightx2v/server/config.py`

### Command Line Arguments

```bash
# Single GPU
python -m lightx2v.server \
    --model_path /path/to/model \
    --model_cls wan2.1 \
    --task i2v \
    --host 0.0.0.0 \
    --port 8000 \
    --config_json /path/to/xxx_config.json
```

```bash
# Multi-GPU with torchrun
torchrun --nproc_per_node=2 -m lightx2v.server \
    --model_path /path/to/model \
    --model_cls wan2.1 \
    --task i2v \
    --host 0.0.0.0 \
    --port 8000 \
    --config_json /path/to/xxx_dist_config.json
```

## Key Features

### 1. Distributed Processing

- **Multi-process architecture** for GPU parallelization
- **Master-worker pattern** with rank 0 as coordinator
- **PyTorch distributed** backend (NCCL for GPU, Gloo for CPU)
- **Automatic GPU allocation** across processes
- **Task broadcasting** with chunked pickle serialization

### 2. Task Queue Management

- **Thread-safe** task queue with locks
- **Sequential processing** with single processing thread
- **Configurable queue limits** with overflow protection
- **Task prioritization** (FIFO)
- **Automatic cleanup** of old completed tasks
- **Cancellation support** for pending and running tasks

### 3. File Management

- **Multiple input formats**: URL, base64, file upload
- **HTTP downloads** with exponential backoff retry
- **Streaming responses** for large video files
- **Cache management** with automatic cleanup
- **File validation** and format detection
- **Unified media handling** via MediaHandler pattern

### 4. Unified Generation Endpoints

- **One submission API** for image, video and action tasks
- **Model-specific request schemas** generated from Specs
- **One result list** for every task's generated artifacts
- **Compatible image/video and OpenAI image APIs** sharing the same backend

## Performance Considerations

1. **Single Task Processing**: Tasks are processed sequentially to manage GPU memory effectively
2. **Multi-GPU Support**: Distributes inference across available GPUs for parallelization
3. **Connection Pooling**: Reuses HTTP connections to reduce overhead
4. **Streaming Responses**: Large files are streamed to avoid memory issues
5. **Queue Management**: Automatic task cleanup prevents memory leaks
6. **Process Isolation**: Distributed workers run in separate processes for stability

## Monitoring and Debugging

### Logging

The server uses `loguru` for structured logging. Logs include:

- Request/response details
- Task lifecycle events
- Worker process status
- Error traces with context

### Health Checks

- `/v1/service/status` - Overall service health
- `/v1/tasks/queue/status` - Queue status and processing state
- Process monitoring via system tools (htop, nvidia-smi)

### Common Issues

1. **GPU Out of Memory**: Reduce `nproc_per_node` or adjust model batch size
2. **Task Timeout**: Increase `LIGHTX2V_TASK_TIMEOUT` for longer videos
3. **Queue Full**: Increase `LIGHTX2V_MAX_QUEUE_SIZE` or add rate limiting

## Security Considerations

1. **Input Validation**: All inputs validated with Pydantic schemas

## License

See the main project LICENSE file for licensing information.

## Multi-input parameters

List-valued fields use JSON arrays, including for one input: `"image_path": ["a.png", "b.png"]`. Single-image fields still use strings. Check the running service's OpenAPI schema for each model/task's types. Forms submit lists and objects as JSON text. For list-valued upload fields, repeat the same file field (for example `image_file`); uploaded paths stay ordered lists. The OpenAI image edit adapter uses the selected model's single-image or multi-image definition.
