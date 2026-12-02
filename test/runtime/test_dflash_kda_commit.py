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

import os
from contextlib import contextmanager
from dataclasses import dataclass, field

import pytest
import torch

from tokenspeed.runtime.execution.dflash_kda_commit import (
    DFlashKDACommit,
    PostMwcKdaCommit,
    commit_layers_from_env,
    commit_window_from_env,
    max_blocks_from_env,
)

_FLAG = "TOKENSPEED_DFLASH_KDA_COMMIT_OVERLAP"
_POST_MWC_FLAG = "TOKENSPEED_KDA_POST_MWC_OVERLAP"
_WINDOW_FLAG = "TOKENSPEED_DFLASH_KDA_COMMIT_WINDOW"
_LAYERS_FLAG = "TOKENSPEED_DFLASH_KDA_COMMIT_LAYERS"
_MAX_BLOCKS_FLAG = "TOKENSPEED_DFLASH_KDA_COMMIT_MAX_BLOCKS"
_POST_MWC_MAX_BLOCKS_FLAG = "TOKENSPEED_KDA_POST_MWC_MAX_BLOCKS"
_KERNEL_MAX_BLOCKS_FLAG = "TOKENSPEED_KDA_COMMIT_MAX_BLOCKS"


class _Stream:
    def __init__(self, device, name):
        self.device = device
        self.name = name

    def wait_event(self, event):
        self.device.events.append((self.name, "wait", event))


class _Event:
    def record(self, stream):
        stream.device.events.append((stream.name, "record", self))


class _Device:
    Event = _Event

    def __init__(self):
        self.current = _Stream(self, "main")
        self.events = []

    def Stream(self):
        return _Stream(self, "commit")

    def current_stream(self):
        return self.current

    @contextmanager
    def stream(self, stream):
        previous, self.current = self.current, stream
        try:
            yield
        finally:
            self.current = previous


class AscendKdaReplayWorkspace:
    """Use real page tables at the boundary of the unavailable native kernel."""

    def __init__(self, device_module):
        self.device_module = device_module
        self.main_stream = device_module.current_stream()
        self.layers = tuple(range(42))
        self.result = None
        self.calls: list[dict] = []
        self.fail = False

    def commit(self, reads, tables, accepted, *, layer_range=None):
        assert self.device_module.current_stream() != self.main_stream
        assert all(
            read.shape == accepted.shape and read.stride(0) == 1 for read in reads
        )
        assert all(
            table.shape == (accepted.numel(), 2) and table.stride(1) == 1
            for table in tables
        )
        self.result = (
            torch.stack(reads),
            torch.stack([table[:, 1] for table in tables]),
            accepted.clone(),
        )
        self.calls.append(
            {
                "layer_range": layer_range,
                "kernel_max_blocks_env": os.environ.get(_KERNEL_MAX_BLOCKS_FLAG),
                "result": self.result,
            }
        )
        if self.fail:
            raise RuntimeError("commit failed")


class NpuLiteKdaAttnBackend:
    def __init__(self, bs, workspace, *, device="cpu"):
        self.verify_workspace = workspace
        self.pad_slot_id = -1
        self.groups = tuple(range(7))
        self.state_in_by_group = {
            group: [
                torch.arange(rows, dtype=torch.int32, device=device) + group * 32 + 1
                for rows in range(1, bs + 1)
            ]
            for group in self.groups
        }
        self.state_out_by_group = {
            group: [pages + 16 for pages in self.state_in_by_group[group]]
            for group in self.groups
        }
        self._verify_commit_ctx = object()

    def _state_groups(self):
        return self.groups


@dataclass
class _Config:
    spec_algo: str = "DFLASH"
    decode_only_attention: bool = True
    pp_size: int = 1
    spec_draft_tree: bool = False
    spec_num_tokens: int = 8


@dataclass
class _Target:
    kda_three_stage_verify: object | None = field(default_factory=object)


@dataclass
class _Drafter:
    target_model: _Target = field(default_factory=_Target)


@dataclass
class _Runner:
    device: str = "npu"
    config: _Config = field(default_factory=_Config)
    drafter: _Drafter = field(default_factory=_Drafter)
    device_module: object = field(default_factory=_Device)
    attn_backend: object | None = None
    memory_saver_adapter: object | None = None


def _with_leaf(bs, runner, *, tensor_device="cpu", enable_memory_saver=False):
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.importorskip("tokenspeed_triton")
    from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend
    from tokenspeed.runtime.layers.attention.backends.hybrid.linear import (
        HybridLinearAttnBackend,
    )
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    full = AttentionBackend.__new__(AttentionBackend)
    full.device = runner.device
    runner.memory_saver_adapter = TorchMemorySaverAdapter.create(
        enable=enable_memory_saver, device=tensor_device
    )
    with runner.memory_saver_adapter.named_region("attention_state"):
        leaf = NpuLiteKdaAttnBackend(
            bs, AscendKdaReplayWorkspace(runner.device_module), device=tensor_device
        )
    runner.attn_backend = HybridLinearAttnBackend(full, leaf, [])
    return leaf


@pytest.mark.parametrize("bs", [1, 4, 8])
def test_for_bucket_enables_supported_batch_sizes(monkeypatch, bs):
    monkeypatch.setenv(_FLAG, "1")
    monkeypatch.delenv(_LAYERS_FLAG, raising=False)
    monkeypatch.delenv(_WINDOW_FLAG, raising=False)
    runner = _Runner()
    leaf = _with_leaf(bs, runner)

    commit = DFlashKDACommit.for_bucket(runner, bs)

    assert commit is not None
    assert commit.window == "body_only"
    assert commit.layer_range is None
    assert all(
        source.data_ptr() == leaf.state_in_by_group[group][bs - 1].data_ptr()
        for group, source in enumerate(commit.reads)
    )


@pytest.mark.parametrize("reason", ["layers", "groups", "pad", "three_stage"])
def test_for_bucket_requires_audited_topology(monkeypatch, reason):
    monkeypatch.setenv(_FLAG, "1")
    monkeypatch.delenv(_LAYERS_FLAG, raising=False)
    runner = _Runner()
    leaf = _with_leaf(4, runner)
    if reason == "layers":
        leaf.verify_workspace.layers = tuple(range(41))
    elif reason == "groups":
        leaf.groups = leaf.groups[:-1]
    elif reason == "pad":
        leaf.pad_slot_id = 0
    else:
        runner.drafter.target_model.kda_three_stage_verify = None

    assert DFlashKDACommit.for_bucket(runner, 4) is None


@pytest.mark.parametrize("flag", [None, "0"])
def test_for_bucket_disabled_by_default(monkeypatch, flag):
    if flag is None:
        monkeypatch.delenv(_FLAG, raising=False)
    else:
        monkeypatch.setenv(_FLAG, flag)
    assert DFlashKDACommit.for_bucket(_Runner(), 4) is None


def test_for_bucket_rejects_invalid_flag(monkeypatch):
    monkeypatch.setenv(_FLAG, "true")
    with pytest.raises(ValueError, match=f"{_FLAG} must be 0 or 1"):
        DFlashKDACommit.for_bucket(_Runner(), 4)


@pytest.mark.parametrize("window", ["body_only", "pre_head", "full"])
def test_commit_window_from_env_valid_values(monkeypatch, window):
    monkeypatch.setenv(_WINDOW_FLAG, window)
    assert commit_window_from_env() == window


def test_commit_window_from_env_default_and_invalid(monkeypatch):
    monkeypatch.delenv(_WINDOW_FLAG, raising=False)
    assert commit_window_from_env() == "body_only"

    monkeypatch.setenv(_WINDOW_FLAG, "unknown")
    with pytest.raises(ValueError, match=_WINDOW_FLAG):
        commit_window_from_env()


@pytest.mark.parametrize(
    ("overlap", "layers_raw", "expected"),
    [("0", None, 0), ("0", "28", 0), ("1", None, 42), ("1", "28", 28), ("1", "0", 0)],
)
def test_commit_layers_from_env(monkeypatch, overlap, layers_raw, expected):
    monkeypatch.setenv(_FLAG, overlap)
    if layers_raw is None:
        monkeypatch.delenv(_LAYERS_FLAG, raising=False)
    else:
        monkeypatch.setenv(_LAYERS_FLAG, layers_raw)
    assert commit_layers_from_env() == expected


@pytest.mark.parametrize("bad_layers", ["-1", "43", "abc"])
def test_commit_layers_from_env_rejects_invalid(monkeypatch, bad_layers):
    monkeypatch.setenv(_FLAG, "1")
    monkeypatch.setenv(_LAYERS_FLAG, bad_layers)
    with pytest.raises(ValueError, match=_LAYERS_FLAG):
        commit_layers_from_env()


@pytest.mark.parametrize("bad_blocks", ["0", "-4", "abc", "32a"])
def test_max_blocks_from_env_rejects_invalid(monkeypatch, bad_blocks):
    monkeypatch.setenv(_MAX_BLOCKS_FLAG, bad_blocks)
    with pytest.raises(ValueError, match=_MAX_BLOCKS_FLAG):
        max_blocks_from_env(_MAX_BLOCKS_FLAG)


def test_default_max_blocks_env_flags(monkeypatch):
    monkeypatch.setenv(_MAX_BLOCKS_FLAG, "32")
    monkeypatch.setenv(_POST_MWC_MAX_BLOCKS_FLAG, "48")
    assert DFlashKDACommit._default_max_blocks() == 32
    assert PostMwcKdaCommit._default_max_blocks() == 48


@pytest.mark.parametrize(
    ("in_graph", "layers_raw", "post_mwc", "enabled"),
    [
        ("0", None, None, True),
        ("0", None, "1", True),
        ("0", None, "0", False),
        ("1", None, "1", False),
        ("1", "42", "1", False),
        ("1", "28", "1", True),
    ],
)
def test_post_mwc_overlap_defaults_and_precedence(
    monkeypatch, in_graph, layers_raw, post_mwc, enabled
):
    monkeypatch.setenv(_FLAG, in_graph)
    if layers_raw is None:
        monkeypatch.delenv(_LAYERS_FLAG, raising=False)
    else:
        monkeypatch.setenv(_LAYERS_FLAG, layers_raw)
    if post_mwc is None:
        monkeypatch.delenv(_POST_MWC_FLAG, raising=False)
    else:
        monkeypatch.setenv(_POST_MWC_FLAG, post_mwc)
    assert PostMwcKdaCommit.enabled_from_env() is enabled


def test_hybrid_layers_requires_post_mwc_overlap(monkeypatch):
    monkeypatch.setenv(_FLAG, "1")
    monkeypatch.setenv(_LAYERS_FLAG, "28")
    monkeypatch.setenv(_POST_MWC_FLAG, "0")
    with pytest.raises(ValueError, match="requires TOKENSPEED_KDA_POST_MWC_OVERLAP=1"):
        PostMwcKdaCommit.enabled_from_env()


def test_scoped_max_blocks_env_set_and_restored(monkeypatch):
    monkeypatch.setenv(_KERNEL_MAX_BLOCKS_FLAG, "48")
    device = _Device()
    workspace = AscendKdaReplayWorkspace(device)
    leaf = NpuLiteKdaAttnBackend(4, workspace)
    commit = DFlashKDACommit(leaf, 4, device, window="body_only", max_blocks=32)
    accepted = torch.tensor([8, 4, 1, 0], dtype=torch.int32)

    commit.launch(accepted)
    commit.join()

    assert workspace.calls[-1]["kernel_max_blocks_env"] == "32"
    assert os.environ.get(_KERNEL_MAX_BLOCKS_FLAG) == "48"

    # Also verify restoration on failure when previously unset.
    monkeypatch.delenv(_KERNEL_MAX_BLOCKS_FLAG, raising=False)
    workspace.fail = True
    with pytest.raises(RuntimeError, match="commit failed"):
        commit.launch(accepted)
    commit.join()
    assert _KERNEL_MAX_BLOCKS_FLAG not in os.environ


def test_hybrid_shared_staging_splits_layers_and_avoids_restack(monkeypatch):
    monkeypatch.delenv(_KERNEL_MAX_BLOCKS_FLAG, raising=False)
    bs = 4
    device = _Device()
    workspace = AscendKdaReplayWorkspace(device)
    leaf = NpuLiteKdaAttnBackend(bs, workspace)
    in_graph = DFlashKDACommit(
        leaf, bs, device, layer_range=(0, 28), window="body_only", max_blocks=32
    )
    post_mwc = PostMwcKdaCommit(
        leaf,
        bs,
        device,
        layer_range=(28, 42),
        max_blocks=48,
        shared_commit=in_graph,
    )
    accepted = torch.tensor([8, 0, 4, 1], dtype=torch.int32)
    expected_reads = torch.stack([leaf.state_in_by_group[g][-1] for g in leaf.groups])
    expected_dests = torch.stack(
        [leaf.state_out_by_group[g][-1] for g in leaf.groups]
    ).masked_fill(accepted == 0, -1)

    stack_calls = 0
    real_stack = torch.stack

    def counting_stack(*args, **kwargs):
        nonlocal stack_calls
        if "out" in kwargs:
            stack_calls += 1
        return real_stack(*args, **kwargs)

    monkeypatch.setattr(torch, "stack", counting_stack)
    in_graph.launch(accepted)
    in_graph.join()
    # Mutate live pages before Post-MWC runs to confirm shared snapshot isolation.
    for pages in in_graph.page_columns:
        pages.add_(1024)
    post_mwc.launch(accepted)
    post_mwc.join()

    assert stack_calls == 1
    assert len(workspace.calls) == 2
    assert workspace.calls[0]["layer_range"] == (0, 28)
    assert workspace.calls[0]["kernel_max_blocks_env"] == "32"
    assert workspace.calls[1]["layer_range"] == (28, 42)
    assert workspace.calls[1]["kernel_max_blocks_env"] == "48"
    for call in workspace.calls:
        torch.testing.assert_close(
            call["result"], (expected_reads, expected_dests, accepted)
        )


def test_post_mwc_snapshots_pages_and_waits_only_at_join(monkeypatch):
    bs = 4
    device = _Device()
    workspace = AscendKdaReplayWorkspace(device)
    leaf = NpuLiteKdaAttnBackend(bs, workspace)
    commit = PostMwcKdaCommit(leaf, bs, device)
    accepted = torch.tensor([8, 0, 2, 1], dtype=torch.int32)
    wait_event = commit.stream.wait_event

    def refresh_live_pages(event):
        wait_event(event)
        # A later metadata refresh can reuse both live page columns while
        # native commit is still queued on the auxiliary stream.
        for pages in commit.page_columns:
            pages.add_(1024)

    monkeypatch.setattr(commit.stream, "wait_event", refresh_live_pages)
    for _ in range(2):
        leaf._verify_commit_ctx = object()
        reads = torch.stack(commit.page_columns[::2])
        destinations = torch.stack(commit.page_columns[1::2]).masked_fill(
            accepted == 0, -1
        )
        device.events.clear()

        commit.launch(accepted)
        commit.retire()

        assert leaf._verify_commit_ctx is None
        torch.testing.assert_close(workspace.result, (reads, destinations, accepted))
        assert device.events == [
            ("main", "record", commit.accepted_ready),
            ("commit", "wait", commit.accepted_ready),
            ("commit", "record", commit.commit_done),
        ]

        commit.join()
        commit.join()
        assert device.events[3:] == [("main", "wait", commit.commit_done)]


@pytest.mark.parametrize("bs", [1, 4, 8])
def test_launch_join_and_retire_for_live_stopped_and_padded_rows(bs):
    device = _Device()
    workspace = AscendKdaReplayWorkspace(device)
    leaf = NpuLiteKdaAttnBackend(bs, workspace)
    commit = DFlashKDACommit(leaf, bs, device)
    pointers = [table.data_ptr() for table in commit.tables]
    for first_count in (8, 0):
        accepted = torch.arange(bs, dtype=torch.int32)
        accepted[0] = first_count
        if bs > 1:
            # Padding has no page even if the sampler returned a token for it.
            for group in leaf.groups:
                leaf.state_in_by_group[group][-1][-1] = -1
                leaf.state_out_by_group[group][-1][-1] = -1
        reads = torch.stack([leaf.state_in_by_group[g][-1] for g in leaf.groups])
        live = torch.stack([leaf.state_out_by_group[g][-1] for g in leaf.groups])
        expected = live.masked_fill(accepted == 0, -1)
        device.events.clear()

        commit.launch(accepted)
        commit.join()
        commit.join()

        actual_reads, actual_live, actual_accepted = workspace.result
        torch.testing.assert_close(actual_reads, reads)
        torch.testing.assert_close(actual_live, expected)
        torch.testing.assert_close(actual_accepted, accepted)
        assert [table.data_ptr() for table in commit.tables] == pointers
        assert device.events == [
            ("main", "record", commit.accepted_ready),
            ("commit", "wait", commit.accepted_ready),
            ("commit", "record", commit.commit_done),
            ("main", "wait", commit.commit_done),
        ]
        # Simulate the next round republishing the live destination pages.
        for group in leaf.groups:
            leaf.state_out_by_group[group][-1].add_(1)

    commit.retire()
    assert leaf._verify_commit_ctx is None


def test_commit_can_join_when_a_native_launch_fails():
    device = _Device()
    workspace = AscendKdaReplayWorkspace(device)
    workspace.fail = True
    commit = DFlashKDACommit(NpuLiteKdaAttnBackend(4, workspace), 4, device)

    with pytest.raises(RuntimeError, match="commit failed"):
        commit.launch(torch.ones(4, dtype=torch.int32))
    commit.join()

    assert device.current_stream().name == "main"
    assert device.events[-2:] == [
        ("commit", "record", commit.commit_done),
        ("main", "wait", commit.commit_done),
    ]


@pytest.mark.skipif(
    os.environ.get("RUN_NPU_MEMORY_SAVER_TESTS") != "1",
    reason="requires RUN_NPU_MEMORY_SAVER_TESTS=1 and an exclusively assigned NPU",
)
@pytest.mark.parametrize("bs", [4, 8])
@pytest.mark.parametrize("post_mwc", [False, True])
def test_graph_overlap_packed_pages_survive_weight_release(monkeypatch, bs, post_mwc):
    pytest.importorskip("torch_npu")
    pytest.importorskip("torch_npu_memory_saver")
    if not torch.npu.is_available():
        pytest.skip("requires an NPU")
    torch.npu.set_device(0)
    monkeypatch.setenv(_FLAG, "0" if post_mwc else "1")
    monkeypatch.setenv(_POST_MWC_FLAG, "1")
    runner = _Runner(device_module=torch.npu)
    leaf = _with_leaf(bs, runner, tensor_device="npu", enable_memory_saver=True)
    saver = runner.memory_saver_adapter
    commit_type = PostMwcKdaCommit if post_mwc else DFlashKDACommit
    commit = commit_type.for_bucket(runner, bs)
    lengths = torch.arange(bs, dtype=torch.int32)
    with saver.named_region("runtime_states"):
        input_lengths = lengths.to("npu")
        accepted = torch.empty_like(input_lengths)
        observed = torch.empty((len(leaf.groups), bs), device="npu", dtype=torch.int32)

    def run_commit():
        commit.launch(accepted)
        commit.join()
        observed.copy_(leaf.verify_workspace.result[1])

    def round_body():
        accepted.copy_(input_lengths)
        if not post_mwc:
            run_commit()

    def replay():
        graph.replay()
        if post_mwc:
            run_commit()
        torch.npu.synchronize()

    round_body()
    if post_mwc:
        run_commit()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    ptr = commit.packed.data_ptr()
    try:
        with saver.npu_graph(
            graph,
            pool=None,
            stream=torch.npu.Stream(),
            tag="acl_graph",
            policy="cpu_backup",
            pool_scope="decode",
            auto_dispatch_capture=True,
        ):
            round_body()
        torch.npu.synchronize()
        destination_pages = [leaf.state_out_by_group[g][bs - 1] for g in leaf.groups]
        for _ in range(2):
            replay()
            expected = torch.stack([pages.cpu() for pages in destination_pages])
            torch.testing.assert_close(
                observed.cpu(), expected.masked_fill(lengths == 0, -1)
            )
            saved = commit.packed.cpu()

            saver.pause("acl_graph")
            saver.pause("weights")
            (block,) = [
                block
                for block in saver.stats()["blocks"]
                if 0 <= ptr - int(block["ptr"], 16) < block["aligned_bytes"]
            ]
            assert block["tag"] == "weights" and block["backup_valid"]
            assert not block["mapped"] and not block["physical_live"]
            saver.resume("weights")
            saver.resume("acl_graph")

            assert commit.packed.data_ptr() == ptr
            torch.testing.assert_close(commit.packed.cpu(), saved)
            for pages in destination_pages:
                pages.add_(1)
        replay()
        final = torch.stack([pages.cpu() for pages in destination_pages])
        torch.testing.assert_close(observed.cpu(), final.masked_fill(lengths == 0, -1))
    finally:
        saver.resume()
        graph.reset()
        torch.npu.synchronize()
