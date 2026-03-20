"""Tests for DistTrain data utilities."""

import os
import sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.pytorch.disttrain_data_utils import (
    DistTrainDataConfig,
    format_instruction_sample,
    load_disttrain_tokenizer,
)


class TestDistTrainFormatInstructionSample:
    """Tests for instruction formatting."""

    def test_basic_format(self):
        sample = {
            "question": "What is ML?",
            "response": "Machine learning is a subset of AI.",
        }
        result = format_instruction_sample(sample)
        assert "### User:" in result
        assert "### Assistant:" in result
        assert "What is ML?" in result
        assert "Machine learning" in result

    def test_with_system_prompt(self):
        sample = {
            "system_prompt": "You are helpful.",
            "question": "Hello",
            "response": "Hi there!",
        }
        result = format_instruction_sample(sample)
        assert "### System:" in result
        assert "You are helpful." in result

    def test_empty_system_prompt(self):
        sample = {
            "system_prompt": "",
            "question": "Test",
            "response": "Response",
        }
        result = format_instruction_sample(sample)
        assert "### System:" not in result

    def test_instruction_field_fallback(self):
        sample = {
            "instruction": "Do something",
            "output": "Done",
        }
        result = format_instruction_sample(sample)
        assert "Do something" in result
        assert "Done" in result


class TestDistTrainDataConfig:
    """Tests for data configuration."""

    def test_defaults(self):
        config = DistTrainDataConfig()
        assert config.max_seq_length == 2048
        assert config.per_device_batch_size == 4
        assert config.max_samples == 50000

    def test_custom_values(self):
        config = DistTrainDataConfig(
            max_seq_length=1024,
            per_device_batch_size=2,
            max_samples=1000,
        )
        assert config.max_seq_length == 1024
        assert config.per_device_batch_size == 2


class TestDistTrainTokenizer:
    """Tests for tokenizer loading (requires HF access)."""

    @pytest.mark.skipif(
        not os.environ.get("HF_TOKEN"),
        reason="HF_TOKEN not set, skipping tokenizer test",
    )
    def test_load_tokenizer(self):
        tokenizer = load_disttrain_tokenizer("meta-llama/Llama-3.1-8B")
        assert tokenizer.pad_token is not None
        assert tokenizer.pad_token_id is not None
