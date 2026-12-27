from src.model import evaluate_dispatch_queue, generate_atm_telemetry


def test_synthetic_telemetry_is_repeatable_and_time_ordered():
    first = generate_atm_telemetry(12, 35, random_state=5)
    second = generate_atm_telemetry(12, 35, random_state=5)
    assert first.equals(second)
    assert first["event_time"].is_monotonic_increasing
    assert set(first["incident_next_24h"].unique()) == {0, 1}


def test_dispatch_queue_uses_later_period_and_respects_slots():
    telemetry = generate_atm_telemetry(20, 45, random_state=42)
    queue, metrics = evaluate_dispatch_queue(telemetry, dispatch_slots=9)
    cutoff = telemetry.iloc[int(len(telemetry) * 0.70)]["event_time"]
    assert queue["event_time"].min() >= cutoff
    assert queue["selected_for_dispatch"].sum() == 9
    assert queue["dispatch_rank"].is_monotonic_increasing
    assert 0 <= metrics["dispatch_precision"] <= 1
    assert 0 <= metrics["dispatch_recall"] <= 1
