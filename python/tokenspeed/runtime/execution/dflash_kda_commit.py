# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Commit accepted Ascend KDA state on a side stream."""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import TYPE_CHECKING, Self

import torch

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.forward_step import ForwardStepRunner

_VALID_WINDOWS = ("body_only", "pre_head", "full")
_TOTAL_KDA_LAYERS = 42


def commit_window_from_env() -> str:
    flag = "TOKENSPEED_DFLASH_KDA_COMMIT_WINDOW"
    value = os.environ.get(flag, "body_only")
    if value not in _VALID_WINDOWS:
        raise ValueError(f"{flag} must be one of {_VALID_WINDOWS}, got {value!r}")
    return value


def commit_layers_from_env() -> int:
    enabled = DFlashKDACommit.enabled_from_env()
    flag = "TOKENSPEED_DFLASH_KDA_COMMIT_LAYERS"
    raw = os.environ.get(flag)
    if raw is None or raw == "":
        return _TOTAL_KDA_LAYERS if enabled else 0
    try:
        layers = int(raw)
    except ValueError as exc:
        raise ValueError(f"{flag} must be an integer in 0..{_TOTAL_KDA_LAYERS}") from exc
    if not (0 <= layers <= _TOTAL_KDA_LAYERS):
        raise ValueError(f"{flag} must be in 0..{_TOTAL_KDA_LAYERS}, got {layers}")
    return layers if enabled else 0


def max_blocks_from_env(flag: str) -> int | None:
    raw = os.environ.get(flag)
    if raw is None or raw == "":
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{flag} must be a positive integer") from exc
    if value <= 0:
        raise ValueError(f"{flag} must be a positive integer, got {value}")
    return value


@contextmanager
def _commit_max_blocks_env(max_blocks: int | None):
    if max_blocks is None:
        yield
        return
    key = "TOKENSPEED_KDA_COMMIT_MAX_BLOCKS"
    previous = os.environ.get(key)
    os.environ[key] = str(max_blocks)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


class DFlashKDACommit:
    """Own the auxiliary stream, page tables, and events for one decode graph."""

    def __init__(
        self,
        leaf,
        bs: int,
        device_module,
        *,
        layer_range: tuple[int, int] | None = None,
        window: str | None = None,
        max_blocks: int | None = None,
    ):
        self.leaf = leaf
        self.device_module = device_module
        self.stream = device_module.Stream()
        self.accepted_ready = device_module.Event()
        self.commit_done = device_module.Event()
        self._pending = False
        self.layer_range = layer_range
        resolved_window = commit_window_from_env() if window is None else window
        if resolved_window not in _VALID_WINDOWS:
            raise ValueError(
                f"window must be one of {_VALID_WINDOWS}, got {resolved_window!r}"
            )
        self.window = resolved_window
        self.max_blocks = max_blocks
        groups = leaf._state_groups()
        self.reads = tuple(leaf.state_in_by_group[group][bs - 1] for group in groups)
        live = tuple(leaf.state_out_by_group[group][bs - 1] for group in groups)
        self.page_columns = tuple(
            column for pair in zip(self.reads, live, strict=True) for column in pair
        )
        # Native Commit takes a [bs, 2] table per group with unit column
        # stride. It reads only column 1 and takes source pages separately.
        self.packed = self.reads[0].new_empty((bs, 2 * len(groups)))
        grouped = self.packed.view(bs, len(groups), 2)
        self.tables = grouped.unbind(1)
        self.destinations = grouped[:, :, 1]

    @staticmethod
    def enabled_from_env() -> bool:
        flag = "TOKENSPEED_DFLASH_KDA_COMMIT_OVERLAP"
        value = os.environ.get(flag, "0")
        if value not in ("0", "1"):
            raise ValueError(f"{flag} must be 0 or 1")
        return value == "1"

    @classmethod
    def _default_layer_range(cls) -> tuple[int, int] | None:
        layers = commit_layers_from_env()
        if layers <= 0:
            return (0, 0)
        if layers < _TOTAL_KDA_LAYERS:
            return (0, layers)
        return None

    @classmethod
    def _default_max_blocks(cls) -> int | None:
        return max_blocks_from_env("TOKENSPEED_DFLASH_KDA_COMMIT_MAX_BLOCKS")

    @classmethod
    def for_bucket(
        cls,
        runner: ForwardStepRunner,
        bs: int,
        *,
        layer_range: tuple[int, int] | None = None,
        window: str | None = None,
        max_blocks: int | None = None,
        **kwargs,
    ) -> Self | None:
        config = runner.config
        if (
            not cls.enabled_from_env()
            or runner.device != "npu"
            or config.spec_algo != "DFLASH"
            or not config.decode_only_attention
            or config.pp_size != 1
            or config.spec_draft_tree
            or config.spec_num_tokens != 8
            or bs < 1
        ):
            return None

        resolved_range = cls._default_layer_range() if layer_range is None else layer_range
        if resolved_range is not None and resolved_range[0] >= resolved_range[1]:
            return None

        from tokenspeed.runtime.layers.attention.backends.hybrid.linear import (
            HybridLinearAttnBackend,
        )

        if type(runner.attn_backend) is not HybridLinearAttnBackend:
            return None
        leaf = runner.attn_backend.linear_attn_backend
        # The leaf and its native replay workspace are provided by a plugin.
        workspace = getattr(leaf, "verify_workspace", None)
        target = getattr(runner.drafter, "target_model", None)
        if (
            type(leaf).__name__ != "NpuLiteKdaAttnBackend"
            or type(workspace).__name__ != "AscendKdaReplayWorkspace"
            or getattr(target, "kda_three_stage_verify", None) is None
            or len(workspace.layers) != _TOTAL_KDA_LAYERS
            or len(leaf._state_groups()) != 7
            or leaf.pad_slot_id != -1
        ):
            return None
        resolved_max_blocks = (
            cls._default_max_blocks() if max_blocks is None else max_blocks
        )
        init_kwargs = {
            "layer_range": resolved_range,
            "window": window,
            "max_blocks": resolved_max_blocks,
            **kwargs,
        }
        with runner.memory_saver_adapter.named_region("attention_state"):
            return cls(leaf, bs, runner.device_module, **init_kwargs)

    def _stage_commit_reads(self) -> tuple[torch.Tensor, ...]:
        torch.stack(self.page_columns, dim=1, out=self.packed)
        return self.reads

    def _invoke_workspace_commit(
        self,
        reads: tuple[torch.Tensor, ...],
        tables: tuple[torch.Tensor, ...],
        accepted: torch.Tensor,
    ) -> None:
        with _commit_max_blocks_env(self.max_blocks):
            if self.layer_range is None:
                self.leaf.verify_workspace.commit(reads, tables, accepted)
            else:
                self.leaf.verify_workspace.commit(
                    reads, tables, accepted, layer_range=self.layer_range
                )

    def launch(self, accepted: torch.Tensor) -> None:
        main = self.device_module.current_stream()
        self.accepted_ready.record(main)
        self.stream.wait_event(self.accepted_ready)
        with self.device_module.stream(self.stream):
            try:
                reads = self._stage_commit_reads()
                # Native Commit clamps counts to at least one for nonnegative
                # destinations. A stopped row with zero acceptance must not write.
                self.destinations.masked_fill_(accepted[:, None] <= 0, -1)
                self._invoke_workspace_commit(reads, self.tables, accepted)
            finally:
                self.commit_done.record(self.stream)
                self._pending = True

    def join(self, stream=None) -> None:
        # Page reuse and the next verify follow the graph's main stream.
        if self._pending:
            if stream is None:
                stream = self.device_module.current_stream()
            stream.wait_event(self.commit_done)
            self._pending = False

    def retire(self) -> None:
        """Clear the graph-external commit armed by the replay metadata refresh."""
        self.leaf._verify_commit_ctx = None


class PostMwcKdaCommit(DFlashKDACommit):
    """Snapshot metadata on the replay stream before forking the native commit."""

    def __init__(
        self,
        leaf,
        bs: int,
        device_module,
        *,
        layer_range: tuple[int, int] | None = None,
        window: str | None = "full",
        max_blocks: int | None = None,
        shared_commit: DFlashKDACommit | None = None,
    ):
        super().__init__(
            leaf,
            bs,
            device_module,
            layer_range=layer_range,
            window=window,
            max_blocks=max_blocks,
        )
        self.shared_commit = shared_commit
        # Keep the same contiguous source vectors used by the in-graph native
        # ABI. The stride of a packed source column is twice the group count.
        self._source_pages = self.packed.new_empty((len(self.reads), bs))
        self._source_views = self._source_pages.unbind(0)

    @staticmethod
    def enabled_from_env() -> bool:
        flag = "TOKENSPEED_KDA_POST_MWC_OVERLAP"
        value = os.environ.get(flag, "1")
        if value not in ("0", "1"):
            raise ValueError(f"{flag} must be 0 or 1")
        in_graph_layers = commit_layers_from_env()
        if 0 < in_graph_layers < _TOTAL_KDA_LAYERS and value == "0":
            raise ValueError(
                "Hybrid KDA commit (0 < TOKENSPEED_DFLASH_KDA_COMMIT_LAYERS < 42) "
                "requires TOKENSPEED_KDA_POST_MWC_OVERLAP=1"
            )
        return value == "1" and in_graph_layers < _TOTAL_KDA_LAYERS

    @classmethod
    def _default_layer_range(cls) -> tuple[int, int] | None:
        in_graph_layers = commit_layers_from_env()
        if 0 < in_graph_layers < _TOTAL_KDA_LAYERS:
            return (in_graph_layers, _TOTAL_KDA_LAYERS)
        if in_graph_layers >= _TOTAL_KDA_LAYERS:
            return (_TOTAL_KDA_LAYERS, _TOTAL_KDA_LAYERS)
        return None

    @classmethod
    def _default_max_blocks(cls) -> int | None:
        return max_blocks_from_env("TOKENSPEED_KDA_POST_MWC_MAX_BLOCKS")

    def _stage_commit_reads(self) -> tuple[torch.Tensor, ...]:
        source_packed = (
            self.shared_commit.packed if self.shared_commit is not None else self.packed
        )
        self._source_pages.copy_(source_packed[:, ::2].transpose(0, 1))
        return self._source_views

    def launch(self, accepted: torch.Tensor) -> None:
        if self.shared_commit is None:
            # Record both source and destination columns before the replay stream
            # can prepare another batch into the leaf's live metadata.
            torch.stack(self.page_columns, dim=1, out=self.packed)
            super().launch(accepted)
            return

        # Shared staging snapshot: in-graph DFlashKDACommit already stacked
        # page_columns and masked destinations before joining to main.
        main = self.device_module.current_stream()
        self.accepted_ready.record(main)
        self.stream.wait_event(self.accepted_ready)
        with self.device_module.stream(self.stream):
            try:
                reads = self._stage_commit_reads()
                self._invoke_workspace_commit(
                    reads, self.shared_commit.tables, accepted
                )
            finally:
                self.commit_done.record(self.stream)
                self._pending = True
