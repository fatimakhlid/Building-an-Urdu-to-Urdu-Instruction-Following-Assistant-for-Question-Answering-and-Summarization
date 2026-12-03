"""Tests for urdu_assistant.env (written by the assistant, NOT executed by it). CPU-safe."""

from urdu_assistant.env import describe_environment, package_versions, recommended_compute_dtype


def test_describe_environment_has_expected_keys():
    info = describe_environment(packages=("numpy",))
    assert {"python", "platform", "in_colab", "gpu", "packages"} <= set(info)
    assert "cuda_available" in info["gpu"]


def test_package_versions_reports_missing_packages():
    assert package_versions(["surely-not-a-real-package-xyz"]) == {"surely-not-a-real-package-xyz": "not installed"}


def test_recommended_compute_dtype():
    assert recommended_compute_dtype({"bf16_supported": True}) == "bfloat16"
    assert recommended_compute_dtype({"bf16_supported": False}) == "float16"
    assert recommended_compute_dtype({}) == "float16"
