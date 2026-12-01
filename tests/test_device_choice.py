"""Where her ears, memory and eyes run: each process picks its device once, cuda, then mps (Apple Silicon), then the
CPU. A stand-in torch says what the machine has, so no torch is needed here. Offline."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(rel):
    spec = importlib.util.spec_from_file_location(rel.replace("/", "_")[:-3], ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SPEECH = load("speech/utils/device.py")
EMBED = load("brain/embed_server.py")
VISION = load("vision/vlm_service.py")
RESOLVERS = {"speech": SPEECH.resolve_device, "embedder": EMBED.resolve_device, "vision": VISION.resolve_device}


def machine(cuda=False, mps=False, has_mps_backend=True):
    backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)) if has_mps_backend else SimpleNamespace()
    return SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: cuda, get_device_name=lambda i: f"NVIDIA #{i}"),
                           backends=backends, device=lambda d: SimpleNamespace(index=int(d.split(":")[1]) if ":" in d else None))


PC_WITH_NVIDIA, APPLE_SILICON, NO_GPU = machine(cuda=True), machine(mps=True), machine()


@pytest.mark.parametrize("process", sorted(RESOLVERS))
@pytest.mark.parametrize("asked, torch, got", [
    ("auto", PC_WITH_NVIDIA, "cuda"),
    ("auto", APPLE_SILICON, "mps"),
    ("auto", NO_GPU, "cpu"),
    ("auto", machine(cuda=True, mps=True), "cuda"),          # cuda first
    ("cuda:0", PC_WITH_NVIDIA, "cuda:0"),                     # what settings.json asks for, as it asks
    ("cuda", PC_WITH_NVIDIA, "cuda"),
    ("MPS", APPLE_SILICON, "mps"),
    ("cpu", APPLE_SILICON, "cpu"),                            # the CPU when asked, even with a GPU
    ("cuda:0", APPLE_SILICON, "mps"),                         # a Windows settings.json on a Mac: the Mac's GPU
    ("mps", PC_WITH_NVIDIA, "cuda"),
    ("mps", NO_GPU, "cpu"),
    ("", NO_GPU, "cpu"),
    ("auto", machine(has_mps_backend=False), "cpu"),         # a torch built without Metal
])
def test_each_process_runs_where_it_is_asked_when_it_can_else_on_the_first_that_works(process, asked, torch, got):
    assert RESOLVERS[process](asked, torch) == got


@pytest.mark.parametrize("process", sorted(RESOLVERS))
@pytest.mark.parametrize("asked", ["gpu", "metal", "mps:0", "cpu:1"])
def test_a_device_it_does_not_know_is_refused(process, asked):
    with pytest.raises(ValueError, match="unknown device .*: use cuda, cuda:N, (mlx, )?mps, cpu or auto"):
        RESOLVERS[process](asked, APPLE_SILICON)


@pytest.mark.parametrize("asked, torch, native, got", [
    ("auto", APPLE_SILICON, True, "mlx"),                     # Apple's own runtime first on a Mac that has it
    ("mlx", APPLE_SILICON, True, "mlx"),
    ("mlx", APPLE_SILICON, False, "mps"),                     # no MLX build of the model, or mlx-vlm missing
    ("mps", APPLE_SILICON, True, "mps"),                      # PyTorch on Metal when asked
    ("auto", machine(cuda=True), True, "cuda"),
    ("mlx", machine(cuda=True), False, "cuda"),               # a Mac's settings.json on a PC
    ("mlx", NO_GPU, False, "cpu"),
])
@pytest.mark.parametrize("resolve", [SPEECH.resolve_device, VISION.resolve_device], ids=["speech", "vision"])
def test_her_ears_and_eyes_run_on_mlx_where_it_can(resolve, asked, torch, native, got):
    assert resolve(asked, torch, native=native) == got


def test_only_models_with_an_mlx_build_run_on_mlx():
    assert set(VISION.MLX_MODELS) <= set(VISION.MODELS)
    assert VISION.mlx_ready("smolvlm2-500m") is False


def test_the_embedder_computes_in_fp32_on_the_cpu_and_keeps_half_precision_on_a_gpu():
    assert EMBED.resolve_dtype("fp16", "cpu") == "fp32" and EMBED.resolve_dtype("bf16", "cpu") == "fp32"
    assert EMBED.resolve_dtype("fp16", "mps") == "fp16" and EMBED.resolve_dtype("fp16", "cuda:0") == "fp16"


def test_speech_health_says_whether_it_runs_on_a_gpu():
    assert SPEECH.describe("mps", APPLE_SILICON) == {"device": "mps", "accelerated": True,
                                                     "gpu_name": "Apple GPU (Metal)", "cuda_available": False}
    assert SPEECH.describe("cuda:1", PC_WITH_NVIDIA)["gpu_name"] == "NVIDIA #1"
    assert SPEECH.describe("mlx", APPLE_SILICON)["accelerated"] is True
    assert SPEECH.describe("cpu", PC_WITH_NVIDIA) == {"device": "cpu", "accelerated": False, "gpu_name": None,
                                                      "cuda_available": True}
