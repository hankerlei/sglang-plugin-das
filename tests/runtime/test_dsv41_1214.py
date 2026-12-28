# SPDX-License-Identifier: Apache-2.0

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch


class DeepSeek1214Test(unittest.TestCase):
    def test_int4_column_shards_keep_packed_data_scales_and_shape(self):
        from sglang.srt.layers import engram
        from hcu_sglang.layers.engram_host import HcuEngramEmbedding

        if not hasattr(engram.EngramEmbedding, "_init_int4"):
            self.skipTest("requires the INT4 Engram loader")

        class HostTable:
            def __init__(self, layout, size, name, group):
                self.layout = layout
                self.bytes = torch.zeros(size, dtype=torch.uint8)
                self.device_ptr = self.bytes.data_ptr()

            def finish_load(self, label):
                pass

        bounds = (0, 11, 22, 35, 46, 57, 70, 83, 96)
        values = {
            "weight_packed": torch.arange(96 * 32, dtype=torch.int32).view(96, 32),
            "weight_scale": torch.arange(96 * 8).view(96, 8).to(torch.bfloat16),
            "weight_shape": torch.tensor([96, 256]),
        }
        config = {"quantization_config": {
            "engram_embed_quant": "int4", "engram_embed_block_size": 32,
            "engram_embed_scale_dtype": "bf16",
        }}
        with (
            tempfile.TemporaryDirectory() as model_path,
            patch.object(engram, "get_model", return_value=SimpleNamespace(model_path=model_path)),
            patch.object(engram, "is_hcu", return_value=True),
            patch.object(engram, "_HostTable", HostTable),
            patch.dict(os.environ, SGLANG_HCU_ENABLE_DSV41_ENGRAM_INT4="1",
                       SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE="1",
                       SGLANG_HCU_DSV41_ENGRAM_HOST_TABLE_LAYOUT="per_rank"),
        ):
            Path(model_path, "config.json").write_text(json.dumps(config), encoding="utf-8")
            for rank, (start, end) in enumerate(zip(bounds, bounds[1:])):
                parallel = SimpleNamespace(tp_rank=rank, tp_size=8, tp_group=None)
                with patch.object(engram, "get_parallel", return_value=parallel):
                    table = HcuEngramEmbedding(96, 256, 1, column_bounds=bounds)
                    self.assertTrue(table._int4)
                    self.assertEqual((table.row_start, table.rows), (start, end - start))
                    self.assertEqual(table.host_table.bytes.numel(), (end - start) * 144)
                    for name, src in values.items():
                        param = getattr(table, name)
                        param.weight_loader(param, src)
                        expected = src if name == "weight_shape" else src[start:end]
                        self.assertTrue(torch.equal(param, expected))
                    table.finish_load("test")

    def test_request_window_uses_live_rows_before_padding(self):
        from hcu_sglang.models.deepseek.current_v4.hcu_backend.backend import _hcu_live_window

        for live in range(328, 336):
            req = torch.full((336,), 3, dtype=torch.int64)
            pos = torch.zeros_like(req)
            pos[:live] = torch.arange(4224, 4224 + live)
            floor = torch.full((live,), 4224, dtype=torch.int64)
            for pad in (True, False):
                layout = _hcu_live_window(req, pos, live, 256, 1, None, False, floor, pad_workspace=pad)
                self.assertEqual(layout.pos.numel(), 336 if pad else live)
                self.assertFalse(layout.history_valid.any())
                self.assertEqual(layout.commit_mask.sum(), 256)
                self.assertFalse(layout.commit_mask[live:].any())
                self.assertFalse(layout.lengths[live:].any())
                self.assertTrue(torch.equal(layout.lengths[:live], torch.arange(1, live + 1).clamp(max=128)))
                prior = _hcu_live_window(req, pos, live, 256, 1, None, False, None, pad_workspace=pad)
                self.assertEqual(prior.history_valid.sum(), 128)
                self.assertEqual(prior.history_pos.tolist(), list(range(4096, 4224)))

    def test_two_request_encoder_replay(self):
        from hcu_sglang.models.deepseek.current_v4.hcu_backend.backend import _hcu_live_window

        req = torch.tensor([3, 3, 7, 7, 7, 7, 7, 7])
        pos = torch.tensor([800, 801, 1700, 1701, 1702, 0, 0, 0])
        result = _hcu_live_window(req, pos, 5, 256, 2, None, True, None, pad_workspace=True)
        self.assertEqual(result.lengths.tolist(), [1, 2, 1, 2, 3, 0, 0, 0])
        self.assertEqual(result.commit_mask.tolist(), [True] * 5 + [False] * 3)
        self.assertFalse(result.history_valid.any())

    def test_dspark_vp_receives_padding(self):
        from hcu_sglang.layers.quantization.channelwise_int8 import around_draft_lm_logits

        x = torch.ones(3, 16)
        model = SimpleNamespace(draft_lm_head_vp=Mock())
        for padding in (None, 16):
            original = Mock()
            result = around_draft_lm_logits(original, model, x, vp_padded_rows=padding)
            self.assertIs(result, original.return_value)
            original.assert_called_once_with(model, x, vp_padded_rows=padding)

    def test_single_capacity_reduction_and_draft_fallback(self):
        from hcu_sglang.mem_cache import hcu_v4_integration as integration

        parallel = SimpleNamespace(enable_cp_cache_layer_split=True, pp_size=1,
                                   attn_cp_group=SimpleNamespace(cpu_group=object()))
        config = SimpleNamespace(is_draft_worker=False)
        original = Mock(return_value=900)
        with (
            patch.object(integration, "cp_cache_layer_split_enabled", return_value=True),
            patch.object(integration, "get_parallel", return_value=parallel),
            patch.object(integration, "get_schedule", return_value=SimpleNamespace(max_total_tokens=700)),
            patch.object(torch.distributed, "all_reduce") as reduce,
        ):
            self.assertEqual(integration.around_apply_token_constraints(original, config, 1000), 700)
            original.assert_not_called()
            self.assertEqual(reduce.call_args.kwargs["op"], torch.distributed.ReduceOp.MIN)
            self.assertIs(reduce.call_args.kwargs["group"], parallel.attn_cp_group.cpu_group)
            config.is_draft_worker = True
            self.assertEqual(integration.around_apply_token_constraints(original, config, 1000), 900)
            original.assert_called_once_with(config, 1000)
            reduce.assert_called_once()
