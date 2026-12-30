---
name: remove-ai-code-smell
description: Review and simplify overengineered code, model launch scripts, request interfaces and configuration. Use when asked to remove AI code smell, simplify over-defensive checks, reduce unnecessary changes to shared code, or audit redundant guards, validation, defaults and comments. Preserve public contracts and checks that prevent silent failures.
---

# Remove AI Code Smells

## Core Principles

Trust verified caller contracts. Do not treat internal project configuration as an untrusted public API, and do not enumerate formats that callers never provide.

First distinguish between two kinds of checks:

- **Format defenses**: Handling `None`, capitalization variants, `bool`, arbitrary invalid types, or configuration combinations the project never produces. Remove these checks; when necessary, state the input contract in one sentence.
- **Real boundaries**: Preventing division by zero, out-of-bounds access, duplicate indices, silent selection of the wrong strategy, data corruption, or resource safety issues. Preserve these checks.

Do not keep every guard merely because it appears safer. Determine what happens when it fails. If it only makes an internal error surface earlier and more verbosely, it is usually unnecessary. If execution would continue and silently produce an incorrect result, keep it.

In LightX2V, startup JSON and request data are separate contracts. Inspect argument splitting in `lightx2v/utils/cli.py`, `build_startup_config()` in `lightx2v/models/runners/config.py` and `BaseRunner.prepare_request()` in `lightx2v/models/runners/base_runner.py`. Task/field validation at this public boundary is not redundant internal defense.

## Review Workflow

1. Compare the diff with the closest existing implementation. Inspect call sites, configuration files and defaults to determine who controls each input.
2. Find `isinstance` chains, `None` fallbacks, case normalization, repeated `hasattr` checks, capability-combination guards, and long exception messages.
3. Check that optional configuration reads such as `config.get` provide an explicit, appropriate default consistent with the setting's semantics, caller contract, and existing behavior when omitted. Use `config[key]` for required settings; do not hide missing settings with arbitrary defaults or use `or default` to replace valid `False`, `0`, or other falsy values.
4. Remove branches outside the actual input space so the code directly expresses the normal path.
5. For stable but non-obvious contracts, keep at most one short comment. Do not restate the code in comments.
6. Preserve the minimum boundary checks needed to prevent silent errors.
7. Review the full diff for unrelated edits and changes to shared behavior. Run the relevant syntax checks, lint checks and focused tests.

## Shared Code, Requests and Configuration

- Keep model-specific behavior in the model's runner, request spec or config loader. Follow the existing file names and registration conventions. Remove model-specific branches in shared code when an existing extension point suffices. If a shared change is necessary, explain the gap and check existing callers.
- Before adding a field, trace CLI and HTTP requests to see what the model actually receives. Reuse an existing field when its type and meaning match. Remove duplicate parsing, conversion, and validation from the runner. Rely on the framework’s standard request validation and avoid adding dedicated disable flags, compatibility branches, or custom error handling. Preserve checks at the public API boundary.
- Check where each setting takes effect. Keep deployment options in startup JSON, shared request defaults in `request_defaults`, and example inputs in the CLI script or request client. Remove hardcoded overrides that mask configuration changes and redundant JSON files that only toggle compilation or warmup. Preserve distinct configurations for different execution requirements.

## Model Launch Examples

Apply these conventions to CLI and server launch examples under `scripts/<model>/`.

- Use literal `lightx2v_path=/path/to/LightX2V` and `model_path=/path/to/Model` assignments. Avoid shell fallback expressions such as `${LIGHTX2V_PATH:-/path/to/LightX2V}`. Keep quoted path references such as `"$lightx2v_path/configs/<model>/<model>.json"`.
- Call `python` or `torchrun` directly. Omit `set -e`, `set -euo pipefail`, `"$@"`, launcher arrays such as `"${launcher[@]}"` and custom argument parsers. Keep separate scripts for variants that need different commands.
- Keep automatic GPU selection, dependency installation, weight downloads and machine-specific environment scripts out of the launch path. Put setup instructions in the README.
- When the framework or a shared script provides a default for an environment variable, set it in the launcher only if the example requires an override. For example, omit `export LIGHTX2V_CACHE_DIR=...` so [ServerConfig](../../../lightx2v/server/config.py) can use the caller's setting or default to `save_results/server_cache`.

## Common Simplifications

Replace exhaustive handling of internal configuration formats:

```python
if value is None:
    value = 0
if isinstance(value, str):
    if value.lower() != "all":
        raise ValueError(...)
    count = num_blocks
elif isinstance(value, bool) or not isinstance(value, int):
    raise ValueError(...)
else:
    count = value
```

with a clear contract and the normal path:

```python
# Resident block counts are integers or "all".
count = num_blocks if value == "all" else value
```

An untested configuration combination is not proof that callers cannot select it. Keep explicit unsupported-mode guards when they protect computation or resource lifetimes.

## Checks to Preserve

Keep boundaries required by the algorithm itself. For example, a resident block count greater than the total number of layers can produce duplicate indices or an invalid layout, so the range check is not excessive:

```python
if not 0 <= count <= num_blocks:
    raise ValueError(...)
```

Also preserve:

- Validation at public API boundaries and for user input, network data, and untrusted files.
- Safety boundaries around distributed collectives, VRAM capacity, file overwrites, and data persistence.
- Strategy or enum checks where invalid input would otherwise be accepted and produce incorrect results.

Do not remove defensive checks mechanically. Prove the caller contract first, then simplify the code.
