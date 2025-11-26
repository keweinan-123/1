import pytest
from rag_fm_he.training.demo_end2end import main as demo_main


def is_transformers_available():
    try:
        import transformers
        return True
    except Exception:
        return False


@pytest.mark.skipif(not is_transformers_available(), reason="Transformers not available")
def test_demo_hf_smoke():
    # Run demo end-to-end using HF models if available; keep it short
    demo_main(['--virchow2_model', 'paige-ai/Virchow2', '--scgpt_model', 'nateraw/scGPT', '--epochs', '1', '--batch_size', '1'])
    assert True
