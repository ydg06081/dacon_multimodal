from dacon_qwen35.runner import GenerationConfig, sampling_kwargs


def test_generation_config_defaults_to_non_thinking_sampling() -> None:
    config = GenerationConfig()

    assert config.do_sample is True
    assert config.temperature == 0.7
    assert config.top_p == 0.8
    assert config.enable_thinking is False


def test_sampling_kwargs_include_default_temperature_and_top_p() -> None:
    assert sampling_kwargs(GenerationConfig()) == {
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 0.8,
    }
