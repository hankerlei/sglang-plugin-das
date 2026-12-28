# SPDX-License-Identifier: Apache-2.0

import sys
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec, module_from_spec

_LEAF = "sglang.kernels.ops.communication.all_reduce_mhc_hip"


def all_reduce_mhc_post(input, residual, post, comb, communicator):
    fn = import_module(_LEAF).all_reduce_mhc_post
    if fn is all_reduce_mhc_post:
        raise RuntimeError("Unexpected mHC call during plugin registration")
    return fn(input, residual, post, comb, communicator)


def register_deepseek_hooks(register, int4_engram, defer_mhc):
    if not int4_engram or not defer_mhc or _LEAF in sys.modules:
        return register()
    try:
        host_version = version("sglang")
    except PackageNotFoundError:
        return register()
    if host_version != "0.5.22+g9d44cdce86":
        return register()
    spec = find_spec(_LEAF)
    if spec is None:
        return register()
    deferred = module_from_spec(spec)
    deferred.all_reduce_mhc_post = all_reduce_mhc_post
    if sys.modules.setdefault(_LEAF, deferred) is not deferred:
        return register()
    try:
        return register()
    finally:
        if sys.modules.get(_LEAF) is deferred:
            del sys.modules[_LEAF]
