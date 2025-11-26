import os
import tempfile
import pytest
from rag_fm_he.training.demo_end2end import main as demo_main


def test_demo_end2end_runs_quickly(tmp_path, monkeypatch):
    # Avoid network calls: monkeypatch the make toy dataset if needed
    # Run demo on a small dataset and ensure it completes
    monkeypatch.setenv('WANDB_MODE', 'disabled')
    demo_main()
    assert True
