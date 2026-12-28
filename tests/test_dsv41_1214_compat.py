# SPDX-License-Identifier: Apache-2.0

import importlib
import importlib.util
import os
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import hcu_sglang
from hcu_sglang.layers.quantization import registry
from hcu_sglang.mem_cache import mooncake_prefetch


class DeepSeek1214CompatibilityTest(unittest.TestCase):
    def test_cpu_worker_skips_accelerator_registration(self):
        with patch.dict(os.environ, SGLANG_CPU_TOKENIZER_WORKER="1"), patch.object(
            hcu_sglang, "hook_guard", Mock(), create=True
        ) as guard:
            hcu_sglang.register()
            guard.install.assert_not_called()

    def test_optional_model_config_registry(self):
        for legacy in (None, {}, {"w4a8_int8": object()}):
            model = SimpleNamespace()
            existing = legacy.get("w4a8_int8") if legacy is not None else None
            if legacy is not None:
                model.QUANTIZATION_METHODS = legacy
            quant = SimpleNamespace(BASE_QUANTIZATION_METHODS={}, QUANTIZATION_METHODS={})
            with patch.dict(sys.modules, {
                "sglang.srt.layers.quantization": quant,
                "sglang.srt.configs.model_config": model,
            }):
                self.assertTrue(registry.install_quantization_method())
                self.assertIn("w4a8_int8", quant.QUANTIZATION_METHODS)
                if legacy is not None:
                    self.assertIs(legacy["w4a8_int8"], existing or quant.QUANTIZATION_METHODS["w4a8_int8"])

    def test_public_prefetch_switch_respects_plugin_override_and_topology(self):
        args = SimpleNamespace(
            mooncake_enable_waiting_queue_dfs_prefetch=True,
            enable_unified_cache_external_linker=True,
            unified_cache_external_linker_backend="mooncake",
            schedule_policy="fcfs", disaggregation_mode="prefill",
        )
        self.assertTrue(mooncake_prefetch.prefetch_configured(args, 1))
        self.assertFalse(mooncake_prefetch.prefetch_configured(args, 2))
        args._hcu_mooncake_enable_waiting_queue_dfs_prefetch = False
        self.assertFalse(mooncake_prefetch.prefetch_configured(args, 1))

    def test_mhc_registration_and_first_use(self):
        from hcu_sglang.compat import defer_mhc

        name = defer_mhc._LEAF
        module = ModuleType(name)
        module.all_reduce_mhc_post = Mock(return_value="forwarded")
        spec = importlib.util.spec_from_loader(name, loader=None)
        with (
            patch.dict(sys.modules),
            patch.object(defer_mhc, "find_spec", return_value=spec),
            patch.object(defer_mhc, "version", return_value="0.5.22+g9d44cdce86"),
        ):
            sys.modules.pop(name, None)

            def load():
                return importlib.import_module(name).all_reduce_mhc_post

            fn = defer_mhc.register_deepseek_hooks(load, True, True)
            self.assertNotIn(name, sys.modules)
            sys.modules[name] = module
            self.assertEqual(fn(1, 2, 3, 4, 5), "forwarded")
            module.all_reduce_mhc_post.assert_called_once_with(1, 2, 3, 4, 5)
            self.assertIs(defer_mhc.register_deepseek_hooks(load, True, True), module.all_reduce_mhc_post)
            self.assertIs(sys.modules[name], module)

    def test_mhc_cleanup_and_gates(self):
        from hcu_sglang.compat import defer_mhc

        name = defer_mhc._LEAF
        spec = importlib.util.spec_from_loader(name, loader=None)
        with (
            patch.dict(sys.modules),
            patch.object(defer_mhc, "find_spec", return_value=spec),
            patch.object(defer_mhc, "version") as version,
        ):
            sys.modules.pop(name, None)

            def check():
                return name in sys.modules

            version.return_value = "0.5.22"
            self.assertFalse(defer_mhc.register_deepseek_hooks(check, True, True))
            version.return_value = "0.5.22+g9d44cdce86"
            self.assertFalse(defer_mhc.register_deepseek_hooks(check, False, True))
            self.assertFalse(defer_mhc.register_deepseek_hooks(check, True, False))
            with self.assertRaisesRegex(ValueError, "registration"):
                defer_mhc.register_deepseek_hooks(Mock(side_effect=ValueError("registration")), True, True)
            self.assertNotIn(name, sys.modules)
