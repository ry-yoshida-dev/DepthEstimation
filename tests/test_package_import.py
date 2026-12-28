import subprocess
import sys


def test_package_import_loads_no_model_and_no_optional_runtime() -> None:
    script: str = """
import sys
import depth_estimation
from transformers.models.auto.modeling_auto import MODEL_FOR_DEPTH_ESTIMATION_MAPPING_NAMES

print([name for name in ("onnxruntime", "tritonclient") if name in sys.modules])
print([name for name in MODEL_FOR_DEPTH_ESTIMATION_MAPPING_NAMES if f"transformers.models.{name}" in sys.modules])
"""
    completed: subprocess.CompletedProcess[str] = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert completed.stdout.split() == ["[]", "[]"]
