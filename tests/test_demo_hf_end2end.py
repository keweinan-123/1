import pytest
import os
import tempfile
from rag_fm_he.training.demo_end2end import main as demo_main


def is_transformers_available():
    try:
        import transformers
        return True
    except Exception:
        return False


def is_model_downloadable(model_name: str):
    # Try to fetch a small part of model metadata without downloading whole weights
    try:
        from transformers import AutoConfig
        _ = AutoConfig.from_pretrained(model_name, local_files_only=False)
        return True
    except Exception:
        return False


@pytest.mark.skipif(not is_transformers_available(), reason="Transformers not installed")
def test_demo_hf_end2end_small():
    # Try to run the demo using HF models if they can be downloaded; otherwise skip.
    virchow = "paige-ai/Virchow2"
    scgpt = "nateraw/scGPT"
    if not is_model_downloadable(virchow) or not is_model_downloadable(scgpt):
        pytest.skip("HF models not downloadable in this environment")
    # run demo with those models
    demo_main(["--virchow2_model", virchow, "--scgpt_model", scgpt, "--epochs", "1", "--batch_size", "1"])
    assert True
