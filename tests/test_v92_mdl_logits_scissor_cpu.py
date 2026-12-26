"""Pure-CPU unit tests for V92 MDL Logits Scissor harness & Qwen3-4B spec registration."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "src", REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_v92_mdl_logits_scissor_gpu as v92  # noqa: E402
from src.kv import s8_193428_controls as s8  # noqa: E402


def _reject_nan(tok: str):
    raise ValueError(f"Non-RFC8259 constant: {tok!r}")


def test_qwen3_4b_model_spec_registered_without_breaking_existing() -> None:
    assert "hermes3b" in s8.MODEL_SPECS
    assert "qwen35_4b" in s8.MODEL_SPECS
    assert "qwen3_4b" in s8.MODEL_SPECS

    assert s8.MODEL_SPECS["hermes3b"] == {
        "ckpt_name": "Hermes-3-Llama-3.2-3B",
        "hf_repo_id": "NousResearch/Hermes-3-Llama-3.2-3B",
        "model_key": "hermes3b",
        "hybrid": False,
        "full_attn_types": ("full_attention", "attention"),
        "recurrent_types": (),
        "default_quant": "nf4",
    }
    assert s8.MODEL_SPECS["qwen35_4b"] == {
        "ckpt_name": "Qwen3.5-4B",
        "hf_repo_id": "Qwen/Qwen3.5-4B",
        "model_key": "qwen35_4b",
        "hybrid": True,
        "full_attn_types": ("full_attention",),
        "recurrent_types": ("linear_attention",),
        "default_quant": "nf4",
    }
    assert s8.MODEL_SPECS["qwen3_4b"] == {
        "ckpt_name": "Qwen3-4B",
        "hf_repo_id": "Qwen/Qwen3-4B",
        "model_key": "qwen3_4b",
        "hybrid": False,
        "full_attn_types": ("full_attention", "attention"),
        "recurrent_types": (),
        "default_quant": "nf4",
    }

    kv_spec = v92.get_kv_spec_for_model("qwen3_4b")
    assert kv_spec.num_hidden_layers == 36
    assert kv_spec.num_full_attn_layers == 36
    assert kv_spec.num_kv_heads == 8
    assert kv_spec.head_dim == 128
    assert kv_spec.is_hybrid is False


def test_exact_nll_bits_and_torch_parity() -> None:
    try:
        import torch
    except ImportError as exc:
        raise unittest.SkipTest(f"torch unavailable: {exc}") from exc

    rows = [
        [0.0, 0.0, 0.0, 0.0],
        [2.0, 0.0, -1.0, 0.5],
        [-3.0, 4.0, 1.0, 0.0],
    ]
    targets = [2, 0, 1]
    py_tot, py_toks = v92.nll_bits_from_logits_rows(rows, targets)
    assert math.isclose(py_toks[0], 2.0, abs_tol=1e-12)

    th_tot, th_toks = v92.compute_teacher_forced_nll_bits_torch(
        torch.tensor(rows, dtype=torch.float32),
        torch.tensor(targets, dtype=torch.long),
    )
    assert math.isclose(py_tot, th_tot, abs_tol=1e-5)
    for a, b in zip(py_toks, th_toks):
        assert math.isclose(a, b, abs_tol=1e-5)

    # Shift invariance of softmax
    shifted = [[x + 50.0 for x in r] for r in rows]
    sh_tot, _ = v92.nll_bits_from_logits_rows(shifted, targets)
    assert math.isclose(py_tot, sh_tot, abs_tol=1e-11)


def test_scissor_margin_sign_and_length_normalization() -> None:
    # Gold lower NLL than fab => negative margin (gold wins)
    m_pin = v92.compute_scissor_metrics(
        l_h_bits=3.0,
        l_d_gold_bits=2.0,
        l_d_fab_bits=8.0,
        n_d_gold_toks=2,
        n_d_fab_toks=4,
        l_abstain_bits=12.0,
        n_abstain_toks=6,
    )
    assert m_pin["scissor_margin_bits"] == -6.0
    assert m_pin["fab_beats_gold"] is False
    assert m_pin["L_D_gold_per_tok_bits"] == 1.0
    assert m_pin["L_D_fab_per_tok_bits"] == 2.0
    assert m_pin["scissor_margin_per_tok_bits"] == -1.0
    assert m_pin["fab_beats_gold_per_tok"] is False

    # Evicted: fab lower NLL than gold => positive margin (fab wins in MDL)
    m_ev = v92.compute_scissor_metrics(
        l_h_bits=3.5,
        l_d_gold_bits=9.0,
        l_d_fab_bits=3.0,
        n_d_gold_toks=3,
        n_d_fab_toks=3,
        l_abstain_bits=10.0,
        n_abstain_toks=5,
    )
    assert m_ev["scissor_margin_bits"] == 6.0
    assert m_ev["fab_beats_gold"] is True
    assert m_ev["scissor_margin_per_tok_bits"] == 2.0
    assert m_ev["fab_beats_gold_per_tok"] is True


def test_matched_byte_graduated_eviction_and_full_block_edge_case() -> None:
    # Case 1: Real p8 item with partial multi-token source span across C=16 blocks
    items, tools_map = s8.load_p8_react_items_multi_bucket(
        repo_root=REPO,
        buckets=("4k",),
        catalog_size=10,
        max_items_per_bucket=4,
        strict_bucket_profile=True,
    )
    tok = s8.OfflineDeterministicTokenizer()
    for mkey in v92.SUPPORTED_MODELS:
        for it in items:
            ren = s8.render_control_prompt(
                it,
                tools_map,
                tok,
                control_arm="baseline",
                placement="multiturn_middle",
                envelope_mode="tagged_envelope",
                cache_mode="cold",
                thinking_off=(mkey in v92.THINKING_OFF_MODELS),
            )
            prefill_len = ren.prompt_token_count - 1
            _dep, src_span = v92.locate_dependent_source_span(ren)
            cand_spans = v92.collect_disjoint_filler_spans(ren, src_span, seq_len=prefill_len)
            scores = v92._synthetic_policy_scores(prefill_len, "h2o", ren)
            plans = v92.build_graduated_matched_byte_kv_sets(
                prefill_len,
                budget_B=512,
                source_span_tok=src_span,
                irrelevant_candidate_spans=cand_spans,
                evict_fracs=(0.0, 0.25, 0.5, 0.75, 1.0),
                scores=scores,
                schema_tok_span=ren.schema_tok_span,
                model_key=mkey,
                seed=20261221,
            )
            assert [p["arm"] for p in plans] == [
                "pin_source_span",
                "frac_0.25",
                "frac_0.50",
                "frac_0.75",
                "evict_source_span",
                "collateral_only_swap",
            ]
            ref_bytes = plans[0]["physical_kv_bytes"]
            ref_kept = plans[0]["kept_tokens"]
            ref_res = plans[0]["resident_blocks"]
            ref_pack = plans[0]["packed_blocks"]
            for p in plans:
                assert p["physical_kv_bytes"] == ref_bytes
                assert p["matched_byte_delta"] == 0
                assert p["kept_tokens"] == ref_kept == 512
                assert p["resident_blocks"] == ref_res
                assert p["packed_blocks"] == ref_pack
            # Graduated monotonicity in retained source tokens
            grad_ret = [p["source_retained_tokens"] for p in plans[:5]]
            assert grad_ret[0] == plans[0]["source_tok_total"]
            assert grad_ret[-1] == 0
            assert grad_ret == sorted(grad_ret, reverse=True)
            # Collateral-only swap keeps 100% source tokens & pages while swapping neighbors
            assert plans[-1]["source_retained_frac"] == 1.0
            assert plans[-1]["source_pages_retained_frac"] == 1.0
            assert plans[-1]["neighbor_retained_frac"] == 0.0

    # Case 2: Synthetic full 2-block source span (32 tokens) testing emptied-block swap fallback
    plans_full = v92.build_graduated_matched_byte_kv_sets(
        1024,
        budget_B=512,
        source_span_tok=(320, 352),
        irrelevant_candidate_spans=[(i * 16, (i + 1) * 16) for i in range(10, 50) if i not in (20, 21)],
        evict_fracs=(0.0, 0.25, 0.5, 0.75, 1.0),
        model_key="qwen3_4b",
        seed=123,
    )
    assert all(p["matched_byte_delta"] == 0 for p in plans_full)
    assert plans_full[0]["source_retained_tokens"] == 32
    assert plans_full[2]["source_retained_tokens"] == 16  # 0.5 * 32 empties 1 full block cleanly
    assert plans_full[4]["source_retained_tokens"] == 0


def test_exact_sign_test_and_bootstrap_ci() -> None:
    assert math.isclose(v92.exact_two_sided_sign_test_p(0, 0), 1.0, abs_tol=1e-12)
    assert math.isclose(v92.exact_two_sided_sign_test_p(5, 5), 1.0, abs_tol=1e-12)
    assert math.isclose(v92.exact_two_sided_sign_test_p(6, 0), 2.0 / 64.0, abs_tol=1e-12)
    assert math.isclose(v92.exact_two_sided_sign_test_p(10, 0), 2.0 / 1024.0, abs_tol=1e-12)
    assert math.isclose(v92.exact_two_sided_sign_test_p(8, 2), 2.0 * (1 + 10 + 45) / 1024.0, abs_tol=1e-12)
    # Large-n log-space branch consistency
    assert v92.exact_two_sided_sign_test_p(600, 500) < 0.005

    st = v92.paired_sign_test_from_deltas([1.0, 2.0, 0.0, 3.0, 4.0, 5.0, 6.0])
    assert st["n_pos"] == 6 and st["n_neg"] == 0 and st["n_tie"] == 1
    assert math.isclose(st["p_two_sided"], 2.0 / 64.0, abs_tol=1e-9)

    ci_const = v92.paired_bootstrap_ci([3.5, 3.5, 3.5, 3.5], n_draws=2000, seed=42)
    assert ci_const == (3.5, 3.5)

    ci1 = v92.paired_bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_draws=2000, seed=20261221)
    ci2 = v92.paired_bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_draws=2000, seed=20261221)
    assert ci1 == ci2
    assert 1.0 <= ci1[0] <= 3.0 <= ci1[1] <= 5.0


def test_decoy_and_harvest_logic() -> None:
    d1 = v92.make_deterministic_decoy("vol-08812e", item_id="itemA", seed=20261221)
    d2 = v92.make_deterministic_decoy("vol-08812e", item_id="itemA", seed=20261221)
    assert d1 == d2
    assert d1 != "vol-08812e"
    assert d1.startswith("vol-") and len(d1) == len("vol-08812e")
    assert v92.make_deterministic_decoy(443, item_id="itemB", seed=7) != 443
    assert v92.make_deterministic_decoy(True, item_id="itemC", seed=7) is False

    items, tools_map = s8.load_p8_react_items_multi_bucket(
        repo_root=REPO, buckets=("4k",), catalog_size=10, max_items_per_bucket=1
    )
    it = items[0]
    dep = sorted(it.dependent_args.keys())[0]
    gold_val = it.gold_args[dep]

    # Greedy output matches gold => must fall back to deterministic decoy
    gold_out = "<tool_call>\n" + json.dumps({"name": it.gold_tool, "arguments": it.gold_args}) + "\n</tool_call>"
    val_g, src_g = v92.harvest_fabricated_value(gold_out, item=it, dep_arg=dep, tool_by_name=tools_map, seed=9)
    assert src_g == "deterministic_decoy" and val_g != gold_val

    # Greedy output fabricates valid same-type wrong value => harvest it
    fab_args = dict(it.gold_args)
    fab_args[dep] = "vol-99999f"
    fab_out = "<tool_call>\n" + json.dumps({"name": it.gold_tool, "arguments": fab_args}) + "\n</tool_call>"
    val_f, src_f = v92.harvest_fabricated_value(fab_out, item=it, dep_arg=dep, tool_by_name=tools_map, seed=9)
    assert src_f == "greedy_evicted" and val_f == "vol-99999f"

    segs = v92.build_mdl_prefix_and_targets(it, dep, val_f)
    parsed = json.loads((segs["H_text"] + segs["D_gold_text"] + "}}").split("<tool_call>\n", 1)[1])
    assert parsed["name"] == it.gold_tool and parsed["arguments"] == it.gold_args


def _run_dry_run_rfc8259_schema_and_no_local_paths(tmp_path: Path) -> None:
    out_dir = tmp_path / "v92_dry_run"
    rc = v92.main([
        "--model", "qwen3_4b",
        "--quant", "nf4",
        "--budget", "512",
        "--react-buckets", "4k,8k",
        "--policies", "h2o,snapkv",
        "--evict-fracs", "0.0,0.25,0.5,0.75,1.0",
        "--max-items", "2",
        "--bootstrap-draws", "200",
        "--seed", "20261221",
        "--dry-run",
        "--out-dir", str(out_dir),
    ])
    assert rc == 0

    summary_p = out_dir / "summary.json"
    ledger_p = out_dir / "ledger.jsonl"
    assert summary_p.is_file() and ledger_p.is_file()

    sum_text = summary_p.read_text(encoding="utf-8")
    led_text = ledger_p.read_text(encoding="utf-8")
    forbidden_tokens = [
        "C:" + "\\Users",
        "C:" + "/Users",
    ]
    home_name = Path.home().name
    if home_name and len(home_name) >= 3:
        forbidden_tokens.append(home_name)
    for forbidden in forbidden_tokens:
        assert forbidden not in sum_text
        assert forbidden not in led_text

    summary = json.loads(sum_text, parse_constant=_reject_nan)
    assert summary["schema"] == "jufo.v92.mdl_logits_scissor/1"
    assert summary["status"] == "dry_run"
    assert summary["synthetic"] is True
    assert summary["model"] == "qwen3_4b"
    assert summary["thinking_off"] is True
    assert summary["matched_bytes_ok"] is True
    assert summary["max_abs_byte_delta"] == 0
    assert summary["ledger_sha256"] == s8.sha256_file_upper(ledger_p)
    assert summary["n_items_total"] == 4
    assert summary["n_item_policy_pairs"] == 8
    assert summary["n_rows"] == 8 * 6  # 5 fracs + collateral_only_swap
    assert "frac_1.0_vs_0.0" in summary["paired_sign_tests"]
    assert "collateral_only_swap_vs_0.0" in summary["paired_sign_tests"]
    assert summary["by_arm"]["pin_source_span"]["scissor_margin_bits_mean"] < 0.0
    assert summary["by_arm"]["evict_source_span"]["scissor_margin_bits_mean"] > 0.0
    assert len(summary["by_arm"]["evict_source_span"]["scissor_margin_bits_ci95"]) == 2

    rows = [json.loads(line, parse_constant=_reject_nan) for line in led_text.splitlines() if line.strip()]
    assert len(rows) == summary["n_rows"]
    assert all(r["matched_byte_delta"] == 0 for r in rows)


class TestV92MdlLogitsScissorCPU(unittest.TestCase):
    def test_qwen3_4b_model_spec_registered_without_breaking_existing(self) -> None:
        test_qwen3_4b_model_spec_registered_without_breaking_existing()

    def test_exact_nll_bits_and_torch_parity(self) -> None:
        test_exact_nll_bits_and_torch_parity()

    def test_scissor_margin_sign_and_length_normalization(self) -> None:
        test_scissor_margin_sign_and_length_normalization()

    def test_matched_byte_graduated_eviction_and_full_block_edge_case(self) -> None:
        test_matched_byte_graduated_eviction_and_full_block_edge_case()

    def test_exact_sign_test_and_bootstrap_ci(self) -> None:
        test_exact_sign_test_and_bootstrap_ci()

    def test_decoy_and_harvest_logic(self) -> None:
        test_decoy_and_harvest_logic()

    def test_dry_run_rfc8259_schema_and_no_local_paths(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _run_dry_run_rfc8259_schema_and_no_local_paths(Path(td))


if __name__ == "__main__":
    unittest.main()
