from core.hardware import detect_hardware


def test_hardware_detection_returns_information():
    result = detect_hardware()

    assert result.operating_system
    assert result.logical_processors >= 1
    assert isinstance(result.torch_available, bool)
    assert isinstance(result.cuda_available, bool)


def test_cpu_only_result_has_no_gpu_name():
    result = detect_hardware()

    if not result.cuda_available:
        assert result.gpu_name is None
        assert result.cuda_device_count == 0
