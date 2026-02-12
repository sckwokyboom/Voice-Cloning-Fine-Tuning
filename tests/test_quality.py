from vcft.audio import validate_segment_metrics


def test_segment_metrics_ok():
    ok, reasons = validate_segment_metrics(
        duration_sec=4.0,
        text="Пример текста",
        has_ru_letters=True,
        is_clipped=False,
        is_silent=False,
        min_segment_sec=2.0,
        max_segment_sec=14.0,
    )
    assert ok
    assert reasons == []


def test_segment_metrics_rejects_multiple_reasons():
    ok, reasons = validate_segment_metrics(
        duration_sec=20.0,
        text="",
        has_ru_letters=False,
        is_clipped=True,
        is_silent=True,
        min_segment_sec=2.0,
        max_segment_sec=14.0,
    )
    assert not ok
    assert "duration_out_of_bounds" in reasons
    assert "empty_text" in reasons
    assert "non_ru_text" in reasons
    assert "clipping" in reasons
    assert "too_silent" in reasons
