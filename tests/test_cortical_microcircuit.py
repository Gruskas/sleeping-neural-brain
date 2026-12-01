import torch

from brain.config import BrainConfig
from brain.cortical_microcircuit import CorticalMicrocircuit, inhibitory_neurons
from brain.fp8_synapse import QuantizedSynapseMatrix
from brain.living_brain import LivingBrainEngine
from brain.unified_cortical_engine import UnifiedCorticalEngine


def test_dale_projection_preserves_legacy_storage():
    weights = torch.tensor([[-1.0, 2.0, -3.0, 4.0, 5.0],
                            [6.0, -7.0, 8.0, -9.0, -10.0]])
    inhibitory = inhibitory_neurons(5, weights.device)
    expected = weights.abs() * torch.where(inhibitory, -1, 1)
    for mode in ("fp32", "int8"):
        matrix = QuantizedSynapseMatrix.from_tensor(weights, mode=mode)
        original = matrix.dequant_all().clone()
        columns = torch.stack([
            matrix.dale_matvec(source, inhibitory, block_rows=1)
            for source in torch.eye(5)
        ], dim=1)
        torch.testing.assert_close(columns, expected, atol=0.05, rtol=0)
        torch.testing.assert_close(matrix.dequant_all(), original)


def test_unified_cortical_checkpoint_keeps_legacy_keys():
    cfg = BrainConfig(num_neurons=32, sdr_k=2, num_columns=2, column_dim=8,
                      bio_synapse_dtype="bf16")
    engine = UnifiedCorticalEngine(cfg, torch.device("cpu"), 14.0)
    telemetry, association = engine.wake(torch.ones(2, 8), valence=0.3, pinned=False)
    assert telemetry is engine.clock.last_telemetry
    assert association.numel() == engine.clock.n_assoc
    checkpoint = engine.export_state()
    assert checkpoint.keys() == {"cortex", "living_brain"}
    saved_fatigue = checkpoint["living_brain"]["tensors"]["fatigue_l1"]
    engine.clock.fatigue_l1.fill_(2)
    assert (saved_fatigue < 2).all()
    ticks = engine.clock.tick_count
    engine.reset()
    assert engine.clock.tick_count == 0
    engine.import_state({"cortex": checkpoint["cortex"]})
    assert engine.clock.tick_count == 0
    engine.import_state(checkpoint)
    assert engine.clock.tick_count == ticks


def test_unified_adlif_uses_clock_state_without_second_recurrence():
    cfg = BrainConfig(
        num_neurons=16, sdr_k=3, num_columns=2, column_dim=8,
        living_use_adlif=True, bio_synapse_dtype="bf16",
    )
    engine = UnifiedCorticalEngine(cfg, torch.device("cpu"), 14.0)
    readout = engine.associative
    assert readout.W_rec is None
    readout.W_in = QuantizedSynapseMatrix.from_tensor(torch.eye(16), mode="bf16")
    sensory = torch.zeros(1, 2, 8)
    sdr = torch.zeros(1, 16)
    engine.clock.state_assoc[0] = 1
    first = readout.perceive_and_think(sensory, sdr)
    engine.clock.state_assoc.zero_()
    engine.clock.state_assoc[7] = 1
    second = readout.perceive_and_think(sensory, sdr)
    assert not torch.equal(first.z_star, second.z_star)
    assert not second.z_star.requires_grad
    assert readout.compute_2d_projection(max_nodes=4)["nodes"]
    assert engine.graph(max_edges=8, engram_bank=None)["edges"]
    assert readout.apply_synaptic_homeostasis()["pruned_synapses"] == 0

    checkpoint = engine.export_state()
    assert checkpoint["cortex"]["W_rec"] is None
    engine.reset()
    engine.import_state(checkpoint)
    assert engine.associative.W_rec is None
    torch.testing.assert_close(engine.associative.perceive_and_think(sensory, sdr).z_star, second.z_star)


def test_associative_feedback_reaches_pfc_tick_and_checkpoint():
    from unittest.mock import patch

    engine = LivingBrainEngine(target_device="ram", use_adlif=True, bio_synapse_dtype="bf16")
    columns = torch.arange(64, dtype=torch.float32, requires_grad=True).reshape(2, 32)
    engine.accept_associative_feedback(columns)
    before_tick = engine.pfc_feedback.clone()
    assert not before_tick.requires_grad and before_tick.count_nonzero() > 0
    with patch.object(engine, "_adlif_step", wraps=engine._adlif_step) as step:
        engine.cognitive_step(torch.ones(512), allow_growth=False)
    layer, _, apical, _ = step.call_args.args
    assert layer == "pfc" and apical.count_nonzero() > 0
    torch.testing.assert_close(engine.pfc_feedback, 0.98 * before_tick)
    state = engine.export_state()
    engine.reset()
    assert not engine.pfc_feedback.count_nonzero()
    engine.import_state(state)
    torch.testing.assert_close(engine.pfc_feedback, 0.98 * before_tick)


def test_adlif_population_preserves_neuron_types_and_state_when_resized():
    engine = LivingBrainEngine(
        target_device="ram", use_adlif=True, use_dale_projections=True, bio_synapse_dtype="bf16"
    )
    engine.cognitive_step(torch.ones(512), allow_growth=False)
    before = {layer: circuit.voltage.clone() for layer, circuit in engine._microcircuits.items()}
    assert engine.grow_structure(add_l1=9, add_l2=11, add_l3=13, add_assoc=0, add_m4=0) == 33
    masks = {layer: mask.clone() for layer, mask in engine._inhibitory.items()}
    for layer, circuit in engine._microcircuits.items():
        torch.testing.assert_close(circuit.voltage[:before[layer].numel()], before[layer])
        circuit.voltage.copy_(torch.arange(circuit.voltage.numel()))

    assert engine._compact_least_active_neurons() > 0
    for layer, circuit in engine._microcircuits.items():
        retained = circuit.voltage.long()
        inhibitory = masks[layer][retained]
        assert torch.equal(engine._inhibitory[layer], inhibitory)
        assert torch.equal(circuit.outgoing_weight < 0, inhibitory)
        assert int(inhibitory.sum()) == inhibitory.numel() - round(inhibitory.numel() * 0.8)

    mask = engine._inhibitory["l2"].clone()
    checkpoint = engine.export_state()
    engine.reset()
    engine.import_state(checkpoint)
    assert torch.equal(engine._inhibitory["l2"], mask)
    assert torch.equal(engine._microcircuits["l2"].outgoing_weight < 0, mask)


def test_adlif_recurrence_preserves_presynaptic_sign():
    circuit = CorticalMicrocircuit(10, torch.device("cpu"))
    assert (circuit.outgoing_weight > 0).count_nonzero() == 8
    circuit.release[0] = 1
    circuit.release[4] = 1
    basal = torch.zeros(10, requires_grad=True)
    release = circuit(basal, torch.zeros_like(basal))
    assert circuit.voltage[1] > 0
    assert circuit.voltage[5] < 0
    assert not release.requires_grad


def test_adlif_spike_resets_voltage_and_consumes_synaptic_resources():
    circuit = CorticalMicrocircuit(10, torch.device("cpu"))
    strong_drive = torch.full((10,), 10.0)
    apical = torch.zeros_like(strong_drive)
    first = circuit(strong_drive, apical)
    assert (first > 0).all()
    assert (circuit.voltage == 0).all()
    assert (circuit.resources < 1).all()
    assert (circuit.utilization > 0.25).all()
    assert circuit(strong_drive, apical).count_nonzero() == 0
    assert circuit(strong_drive, apical).count_nonzero() == 0
    assert (circuit(strong_drive, apical) > 0).all()


def test_adlif_stability_over_10000_ticks():
    generator = torch.Generator().manual_seed(71)
    circuit = CorticalMicrocircuit(512, torch.device("cpu"))
    counts = torch.empty(10_000)
    for tick in range(counts.numel()):
        basal = 0.2 + 0.1 * torch.randn(512, generator=generator)
        apical = 0.1 * torch.randn(512, generator=generator)
        counts[tick] = circuit(basal, apical).count_nonzero()

    rates = counts[1000:].reshape(-1, 100).mean(dim=1) / 512
    assert (rates >= 0.02).all() and (rates <= 0.05).all(), (
        float(rates.min()), float(rates.max())
    )
    assert all(torch.isfinite(buffer).all() for buffer in circuit.buffers())


def test_living_adlif_stability_over_10000_ticks():
    _assert_living_stability(use_dale_projections=False)


def test_living_adlif_dale_stability_over_10000_ticks():
    _assert_living_stability(use_dale_projections=True)


def _assert_living_stability(*, use_dale_projections: bool):
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(71)
            cfg = BrainConfig(
                num_neurons=32, sdr_k=3, num_columns=2, column_dim=8,
                living_use_adlif=True, living_use_dale_projections=use_dale_projections,
                bio_synapse_dtype="bf16",
            )
            cortex = UnifiedCorticalEngine(cfg, torch.device("cpu"), 14.0)
            engine = cortex.clock
            inputs = [
                torch.bincount(torch.tensor(list(text.encode("utf-8"))), minlength=512).float()
                for text in ("Ala ma kota.", "Łódź leży w Polsce.", "Co robi żółw?")
            ]
            rates = torch.empty(10_000, 3)
            for tick in range(rates.size(0)):
                idle = tick % 150 >= 100
                sensory = None if idle else inputs[(tick // 50) % len(inputs)]
                engine.cognitive_step(sensory, allow_growth=False, spontaneous=idle)
                if not idle and tick % 50 == 0:
                    columns = sensory.reshape(1, 2, 8, 32).sum(-1)
                    sensory_sdr = sensory.reshape(1, 32, 16).sum(-1)
                    thought = cortex.associative.perceive_and_think(columns, sensory_sdr)
                    cortex.accept_thought(thought)
                for index, layer in enumerate(("l1", "l2", "pfc")):
                    release = engine._microcircuits[layer].release
                    rates[tick, index] = release.count_nonzero() / release.numel()
    finally:
        torch.set_num_threads(previous_threads)

    assert all(
        torch.isfinite(buffer).all()
        for circuit in engine._microcircuits.values()
        for buffer in circuit.buffers()
    )
    assert (rates >= 0.005).all(), (rates < 0.005).sum(dim=0).tolist()
    assert (rates <= 0.15).all(), (rates > 0.15).sum(dim=0).tolist()
    mean_rate = rates.mean(dim=0)
    assert ((mean_rate >= 0.02) & (mean_rate <= 0.05)).all(), mean_rate.tolist()
