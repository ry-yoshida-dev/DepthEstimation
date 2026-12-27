import subprocess
import sys

LAZY_MODULES: tuple[str, ...] = (
    "torch",
    "cv2",
    "transformers",
    "model_loader",
    "hugging_face_account",
    "onnxruntime",
    "tritonclient",
    "depth_estimation.backends.transformers",
    "depth_estimation.backends.zoedepth",
    "depth_estimation.backends.depth_pro",
    "depth_estimation.backends.prompt_depth_anything",
)


def test_package_import_loads_no_backend_and_no_image_library() -> None:
    script: str = (
        "import sys\n"
        + "import depth_estimation\n"
        + f"print(','.join(name for name in {LAZY_MODULES!r} if name in sys.modules))\n"
    )
    completed: subprocess.CompletedProcess[str] = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert completed.stdout.strip() == ""
