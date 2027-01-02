from __future__ import annotations

import numpy as np

from rfs2.tprq import (
    _pack_codes,
    _quantize_plane,
    _unpack_codes,
    encode_hel_state_dict,
    encode_tree_predictive,
)


def _make_hierarchical_levels(width: int = 128, leaf_rows: int = 64, seed: int = 7):
    rng = np.random.default_rng(seed)
    top_down = [rng.normal(0.0, 0.25, size=(1, width)).astype(np.float32)]
    while top_down[-1].shape[0] < leaf_rows:
        parent = top_down[-1]
        left_slope = rng.uniform(0.65, 1.05, size=(1, width)).astype(np.float32)
        right_slope = rng.uniform(-0.15, 0.45, size=(1, width)).astype(np.float32)
        left_bias = rng.normal(0.0, 0.03, size=(1, width)).astype(np.float32)
        right_bias = rng.normal(0.0, 0.03, size=(1, width)).astype(np.float32)
        left = parent * left_slope + left_bias + rng.normal(
            0.0, 0.001, size=parent.shape
        ).astype(np.float32)
        right = parent * right_slope + right_bias + rng.normal(
            0.0, 0.001, size=parent.shape
        ).astype(np.float32)
        children = np.empty((parent.shape[0] * 2, width), dtype=np.float32)
        children[0::2] = left
        children[1::2] = right
        top_down.append(children)
    return list(reversed(top_down))


def _make_hel_shaped_state(seed: int = 11):
    rng = np.random.default_rng(seed)
    state = {
        "bit_atoms": rng.normal(0.0, 0.2, size=(2, 128)).astype(np.float32),
        "composer.base_rule": rng.normal(0.0, 0.2, size=(4, 128)).astype(np.float32),
        "composer.level_residual": rng.normal(0.0, 0.03, size=(10, 4, 128)).astype(np.float32),
        "query_gain": np.ones(128, dtype=np.float32),
        "query_shift": np.full(128, 0.05, dtype=np.float32),
        "query_bias": np.zeros(128, dtype=np.float32),
        "logit_scale": np.asarray(2.0, dtype=np.float32),
    }
    for group, leaf_rows in (("context_node_residuals", 64), ("bit_node_residuals", 4)):
        levels = _make_hierarchical_levels(width=128, leaf_rows=leaf_rows, seed=seed + leaf_rows)
        for index, value in enumerate(levels):
            state[f"{group}.{index}"] = value
    return state


def test_packed_codes_round_trip_for_supported_bit_widths():
    rng = np.random.default_rng(1)
    for bits, low, high in ((2, -1, 1), (4, -7, 7), (8, -127, 127)):
        values = rng.integers(low, high + 1, size=101, dtype=np.int16)
        packed = _pack_codes(values, bits)
        restored = _unpack_codes(packed, values.size, bits)
        np.testing.assert_array_equal(restored, values)


def test_tprq_predictive_tree_beats_direct_quantization_on_structured_residuals():
    levels = _make_hierarchical_levels()
    encoded = encode_tree_predictive(levels, max_relative_rmse=0.02)
    decoded = encoded.decode()

    assert any(level.mode == "predictive" for level in encoded.levels)
    assert encoded.storage_bytes < encoded.direct_storage_bytes
    for original, restored in zip(levels, decoded):
        assert original.shape == restored.shape
        relative_error = np.linalg.norm(original - restored) / max(
            np.linalg.norm(original), 1e-12
        )
        assert relative_error <= 0.020001


def test_unstructured_levels_fall_back_when_prediction_is_not_economical():
    rng = np.random.default_rng(23)
    levels = [
        rng.normal(0.0, 0.2, size=(64, 64)).astype(np.float32),
        rng.normal(0.0, 0.2, size=(32, 64)).astype(np.float32),
        rng.normal(0.0, 0.2, size=(16, 64)).astype(np.float32),
        rng.normal(0.0, 0.2, size=(8, 64)).astype(np.float32),
        rng.normal(0.0, 0.2, size=(4, 64)).astype(np.float32),
        rng.normal(0.0, 0.2, size=(2, 64)).astype(np.float32),
        rng.normal(0.0, 0.2, size=(1, 64)).astype(np.float32),
    ]
    encoded = encode_tree_predictive(levels, max_relative_rmse=0.02)

    assert all(level.mode == "direct" for level in encoded.levels)
    assert encoded.storage_bytes == encoded.direct_storage_bytes


def test_outlier_escape_restores_escaped_values_exactly():
    rng = np.random.default_rng(31)
    values = rng.normal(0.0, 0.02, size=(128, 8)).astype(np.float32)
    values[3, 5] = 4.25
    plane = _quantize_plane(
        values,
        max_absolute_rmse=0.02,
        outlier_percentile=99.0,
        allowed_bits=(4,),
    )
    restored = plane.decode()

    assert plane.bits == 4
    assert plane.outlier_count >= 1
    assert restored[3, 5] == values[3, 5]


def test_zero_error_budget_uses_exact_f32_fallback_for_nontrivial_values():
    rng = np.random.default_rng(47)
    values = rng.normal(size=(17, 13)).astype(np.float32)
    plane = _quantize_plane(values, max_absolute_rmse=0.0)
    restored = plane.decode()

    assert plane.bits == 32
    np.testing.assert_array_equal(restored, values)


def test_hel_state_dict_only_quantizes_residual_trees_and_decodes_all_parameters():
    state = _make_hel_shaped_state()
    encoded = encode_hel_state_dict(state, max_relative_rmse=0.02)
    decoded = encoded.decode()

    assert set(decoded) == set(state)
    assert set(encoded.trees) == {"context_node_residuals"}
    assert encoded.exact_fallback_groups == {
        "bit_node_residuals": "tprq_payload_not_smaller_than_source_f32"
    }
    for name, original in state.items():
        assert decoded[name].shape == original.shape
        if not name.startswith("context_node_residuals."):
            np.testing.assert_array_equal(decoded[name], original)

    for name in encoded.trees:
        assert encoded.trees[name].storage_bytes <= encoded.trees[name].direct_storage_bytes
    assert encoded.estimated_payload_bytes < encoded.original_bytes
    assert encoded.compression_ratio > 1.0


def test_tree_relative_rmse_matches_global_reconstructed_signal_error():
    levels = _make_hierarchical_levels(width=64, leaf_rows=32, seed=101)
    encoded = encode_tree_predictive(levels, max_relative_rmse=0.05)
    decoded = encoded.decode()

    total_squared_error = sum(
        float(np.sum(
            (original.astype(np.float64) - restored.astype(np.float64)) ** 2
        ))
        for original, restored in zip(levels, decoded)
    )
    total_squared_signal = sum(
        float(np.sum(original.astype(np.float64) ** 2))
        for original in levels
    )
    expected = np.sqrt(total_squared_error / total_squared_signal)

    assert np.isclose(encoded.relative_rmse, expected, rtol=1e-12, atol=1e-15)
    assert encoded.relative_rmse <= 0.050001
