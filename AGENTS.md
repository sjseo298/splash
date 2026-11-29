# AGENTS.md — Maintaining this fork (`sjseo298/splash`)

> Read [`ARCHITECTURE.md`](ARCHITECTURE.md) before making architectural changes, resolving merge conflicts, or updating this fork.

---

## 1. Fork Identity

| Item | Value |
|---|---|
| Fork (`origin`) | `https://github.com/sjseo298/splash.git` |
| Upstream (`upstream`) | `https://github.com/incoai/splash` |
| Tracking branch | `main` (tracks `origin/main`, syncs from `upstream/main`) |
| Architecture doc | [`ARCHITECTURE.md`](ARCHITECTURE.md) (includes `## Fork extensions (local)`) |
| Orchestrator | `llamacppselector` (`SplashProvider` + `EngineUpdater.Component.splash`) |

---

## 2. Fork Improvements Over Upstream (MUST BE PRESERVED)

Every upstream sync MUST preserve all local fork enhancements (`git diff upstream/main...HEAD` is the source of truth):

1. **Host Memory Pressure Bypass (`--ignore-host-memory-pressure` / `SPLASH_IGNORE_HOST_PRESSURE`)**:
   - **Files**: `server/server.py`, `runtime/engine/MemoryGovernor.hpp`, `runtime/engine/MemoryGovernor.cpp`, `runtime/engine/RuntimeResources.mm`.
   - **Behavior**:
     - `server/server.py` exposes `--ignore-host-memory-pressure` (defaulting to `SPLASH_IGNORE_HOST_PRESSURE` in `("1", "true", "yes", "on")`) and exports `SPLASH_IGNORE_HOST_PRESSURE=1` into the native engine subprocess environment in `_native_command(...)`.
     - `engine::ignoreHostPressure()` in `MemoryGovernor.{hpp,cpp}` waives macOS dynamic host-memory admission (`HostRule`, `heldPages`, `snapshot`, `hostPass` headroom checks, warning hysteresis, and non-critical holds) so the model starts with its full context even when macOS reports recoverable memory pressure.
     - `RuntimeResources.mm` guards `requireStartupHeadroom(...)` inside `admitMetalOperation` with `if (!engine::ignoreHostPressure())`.
2. **Proactive Headroom-Driven Reclaim**:
   - **Files**: `runtime/engine/MemoryLedger.hpp`, `runtime/engine/MemoryLedger.cpp`, `runtime/engine/MemoryGovernor.cpp`.
   - **Behavior**:
     - `MemoryLedger::hasPoolBelowCap() const noexcept` reports whether any elastic pool is below its capacity cap.
     - In `MemoryGovernor::controlPass`, when host pressure is bypassed and `!ledger_.hasPoolBelowCap()`, proactively runs an ordinary `hostPass` whenever Metal engine headroom falls below 1 GiB (on budgets >= 2 GiB), avoiding OOM-style refusals.
3. **Unit Test Coverage for Headroom Reclaim**:
   - **Files**: `dev/tests/engine/memory_headroom_reclaim_test.cpp`, `dev/native.mk`.
   - **Behavior**: Pins the headroom bypass and proactive reclaim logic; wired into `test-engine-cpu` via `TEST_MEMORY_HEADROOM_RECLAIM_TEST` in `dev/native.mk`.
4. **Architecture Documentation**:
   - **File**: `ARCHITECTURE.md` (fork-owned; keep synchronized with upstream changes and `## Fork extensions (local)`).
5. **Recovery Drain Timeout (tracked / pending re-application)**:
   - See `ARCHITECTURE.md` (`## Fork extensions (local)`): if re-applied on the current `Engine.cpp`, document and preserve it here and in `ARCHITECTURE.md`.

---

## 3. Splash 2.0 Model Hygiene Rules

- Splash 2.0 no longer supports legacy Splash 1.0 bundles (directories containing `manifest.json`, `target/`, `draft/` such as `incoai/*-Splash`).
- Splash 2.0 directly serves MLX/HF models (e.g., `mlx-community/Qwen3.6-35B-A3B-4bit`, `mlx-community/Qwen3.8-27B-4bit`, or GGUF variants) and automatically pairs their `DFlash2` draft models (`incoai/*-DFlash2`).
- During upstream updates, inspect `README.md`, `DEVELOPMENT.md`, and `splash serve --help` for flag or model-family changes. Remove obsolete Splash 1.0 bundles if encountered.

---

## 4. Upstream Sync Procedure (Mandatory for Any Agent)

Follow these phases in order when synchronizing with `upstream/main`:

### Step 1 — Fetch & Fast-Exit Check
```sh
git status --short                               # must be clean
git fetch upstream main
git rev-list --count HEAD..upstream/main
```
- **Fast-exit**: If the count is `0` and `./build/splash` + `./build/splash.metallib` are already built for `HEAD` and healthy (`./build/splash device-check`), stop immediately and report that the repo is up to date.

### Step 2 — Inspect Fork Delta Before Merging
```sh
git log --oneline upstream/main..HEAD
git diff --stat upstream/main...HEAD
```
Review every file in §2 before merging so no fork behavior is silently dropped.

### Step 3 — Merge & Resolve Conflicts
```sh
git merge --no-edit upstream/main
```
- **Conflict resolution matrix**:
  - `ARCHITECTURE.md`: **Fork wins** for `## Fork extensions (local)`; update upstream architecture sections to match new model families/modules.
  - `runtime/engine/{MemoryGovernor.hpp,MemoryGovernor.cpp,MemoryLedger.hpp,MemoryLedger.cpp,RuntimeResources.mm}` and `server/server.py`: **Union merge** — adopt upstream engine/API updates while preserving `ignoreHostPressure()`, `hasPoolBelowCap()`, proactive `hostPass` reclaim, `--ignore-host-memory-pressure`, and the `RuntimeResources.mm` guard.
  - `dev/tests/engine/memory_headroom_reclaim_test.cpp` & `dev/native.mk`: **Preserve** the test file and its `TEST_MEMORY_HEADROOM_RECLAIM_TEST` target; adapt call signatures if upstream changed `MemoryGovernor` APIs (e.g., as in commit `cbe47710`).
  - Core Metal kernels, model loaders, ops, ANE, and protocol: **Upstream wins**.
- Ensure zero conflict markers (`<<<<<<<`, `=======`, `>>>>>>>`) remain.

### Step 4 — Mandatory Build (Ready-to-Use Binary & Metallib)
**Never finish a sync with only a git merge.** Always compile the native binary (`build/splash`) and Metal library (`build/splash.metallib`) so they are freshly built and ready to use for the new `HEAD`:
```sh
make -j$(sysctl -n hw.ncpu)
```
If compilation fails due to upstream API changes in `MemoryGovernor` or `MemoryLedger`, adapt the fork extensions and rebuild until exit code `0`.

### Step 5 — Mandatory Verification & Tests
```sh
test -x ./build/splash && test -f ./build/splash.metallib && ./build/splash device-check
make -j$(sysctl -n hw.ncpu) build/engine-tests/memory-headroom-reclaim && ./build/engine-tests/memory-headroom-reclaim
```
Confirm `memory-headroom-reclaim` compiles and passes both fork assertions (host-pressure bypass and proactive headroom reclaim).
- Optional check: `make architecture-check` validates `AwakeClock` policy and layer import boundaries (note: upstream enforces a tight production line-count budget on `runtime/engine` in `dev/tools/check_architecture.py` that the fork's ~66 lines in `MemoryGovernor.cpp`/`MemoryLedger.cpp` may exceed by ~60 lines; verify zero layer/clock violations).

### Step 6 — Git Commit & Push Policy
- Leave the merge/adaptation commit cleanly committed on local `main`.
- **Do NOT run `git push`** when invoked by `llamacppselector`'s `EngineUpdater` (the host pushes to `origin/main` only after its own APFS binary snapshot smoke test passes). Only push manually when explicitly requested by the user after all checks pass.
