# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Inference sockets bind to loopback unless the user opts in to a wider address."""

import asyncio
import multiprocessing
import os
import socket
import time
from types import SimpleNamespace

import pytest
import torch.distributed as dist

from megatron.core.inference import bind_address
from megatron.core.inference.bind_address import (
    DEFAULT_BIND_HOST,
    advertised_endpoint,
    advertised_host,
    exposed_bind_host_warning,
    is_loopback_host,
    resolve_bind_host,
)
from megatron.core.inference.config import InferenceConfig
from megatron.core.inference.data_parallel_inference_coordinator import (
    DataParallelInferenceCoordinator,
)
from megatron.core.inference.engines.async_zmq_communicator import AsyncZMQCommunicator
from megatron.core.inference.text_generation_server.dynamic_text_gen_server import (
    text_generation_server,
)

try:
    import zmq

    HAVE_ZMQ = True
except ImportError:
    HAVE_ZMQ = False


@pytest.fixture
def node_name(monkeypatch):
    """A hostname that is distinguishable from every address that could be bound."""
    monkeypatch.setattr(bind_address.socket, "gethostname", lambda: "node-a")
    return "node-a"


class TestHelpers:
    def test_default_is_loopback(self):
        assert DEFAULT_BIND_HOST == "127.0.0.1"
        assert resolve_bind_host(None) == "127.0.0.1"
        assert resolve_bind_host("10.1.2.3") == "10.1.2.3"

    def test_explicit_host_is_advertised_unchanged(self, node_name):
        assert advertised_host("10.1.2.3") == "10.1.2.3"
        assert advertised_host(None) == "127.0.0.1"
        assert advertised_endpoint("tcp://10.1.2.3:5555", "10.1.2.3") == "tcp://10.1.2.3:5555"

    @pytest.mark.parametrize("wildcard", ["0.0.0.0", "*"])
    def test_wildcard_is_advertised_as_the_hostname(self, wildcard, node_name):
        assert advertised_host(wildcard) == node_name
        assert advertised_endpoint("tcp://0.0.0.0:5555", wildcard) == "tcp://node-a:5555"


class TestExposedWarning:
    @pytest.mark.parametrize("host", [None, "127.0.0.1", "127.0.1.1", "localhost", "::1"])
    def test_loopback_does_not_warn(self, host):
        assert is_loopback_host(host)
        assert exposed_bind_host_warning(host) is None

    @pytest.mark.parametrize("host", ["0.0.0.0", "*", "10.1.2.3", "node-a"])
    def test_anything_wider_warns(self, host):
        assert not is_loopback_host(host)
        message = exposed_bind_host_warning(host)
        assert "not secure" in message and "isolated or secure network" in message
        assert repr(host) in message


class TestConfigDefaults:
    def test_inference_config_defaults_to_loopback(self):
        assert InferenceConfig().coordinator_host == "127.0.0.1"

    def test_cli_defaults_to_loopback_and_reaches_the_config(self):
        import argparse

        from megatron.training.arguments import _add_inference_args
        from megatron.training.config.inference_config import InferenceSetupConfig

        parser = _add_inference_args(argparse.ArgumentParser())
        assert parser.parse_args([]).coordinator_host is None
        assert parser.parse_args(["--coordinator-host", "0.0.0.0"]).coordinator_host == "0.0.0.0"
        assert InferenceSetupConfig().coordinator_host is None

    def test_http_and_engine_addresses_are_separate_flags(self):
        import argparse

        from megatron.training.arguments import _add_inference_args
        from megatron.training.config.inference_config import InferenceSetupConfig

        parser = _add_inference_args(argparse.ArgumentParser())
        args = parser.parse_args(["--host", "0.0.0.0"])
        # --host opens the HTTP frontend only; the engine sockets stay on their own address.
        assert args.host == "0.0.0.0" and args.coordinator_host is None
        assert not hasattr(InferenceSetupConfig(), "host")

    def test_serve_config_defaults_to_loopback(self):
        from megatron.core.inference.apis import ServeConfig

        assert ServeConfig().host == "127.0.0.1"


class TestHttpServer:
    def test_binds_loopback_by_default(self):
        sock = text_generation_server._bind_reuseport_socket(0, None)
        try:
            assert sock.getsockname()[0] == "127.0.0.1"
        finally:
            sock.close()

    def test_wildcard_is_opt_in(self):
        sock = text_generation_server._bind_reuseport_socket(0, "0.0.0.0")
        try:
            assert sock.getsockname()[0] == "0.0.0.0"
        finally:
            sock.close()

    def test_reserved_port_is_free_on_the_default_address(self):
        port = text_generation_server._reserve_port(None)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", port))


@pytest.mark.skipif(not HAVE_ZMQ, reason="requires pyzmq")
class TestZmqSockets:
    @staticmethod
    def _launch_coordinator(**kwargs):
        from tests.unit_tests.inference.test_data_parallel_inference_coordinator import (
            DummyTokenizer,
        )

        parent, child = multiprocessing.Pipe()
        coordinator = DataParallelInferenceCoordinator(
            child, data_parallel_size=0, tokenizer=DummyTokenizer(), max_requests=1, **kwargs
        )
        return coordinator, parent

    def test_coordinator_binds_loopback_by_default(self):
        coordinator, parent = self._launch_coordinator()
        try:
            address = parent.recv()
            assert address.startswith("tcp://127.0.0.1:")
            assert coordinator.router_socket.getsockopt_string(zmq.LAST_ENDPOINT) == address
        finally:
            coordinator.stop()
            parent.close()

    def test_coordinator_wildcard_binds_every_interface_and_advertises_the_hostname(
        self, node_name
    ):
        coordinator, parent = self._launch_coordinator(hostname="0.0.0.0")
        try:
            address = parent.recv()
            bound = coordinator.router_socket.getsockopt_string(zmq.LAST_ENDPOINT)
            assert bound.startswith("tcp://0.0.0.0:")
            port = bound.rsplit(":", 1)[1]
            assert address == f"tcp://node-a:{port}"
        finally:
            coordinator.stop()
            parent.close()

    @pytest.fixture
    def single_rank_group(self):
        """A process group containing only this rank.

        The test checks one rank's sockets, so it must not wait for peers. The unit-test job
        runs this on 8 ranks with the world group already initialized by earlier tests; the
        world group would make rank 0 wait for peers that connect to its other-rank sockets.
        """
        initialized_here = not dist.is_initialized()
        if initialized_here:
            dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
        # Collective: every rank gets its own one-rank group.
        group, _ = dist.new_subgroups(group_size=1, backend="gloo")
        yield group
        dist.destroy_process_group(group)
        if initialized_here:
            dist.destroy_process_group()

    @pytest.fixture
    def world_group(self):
        """The world group across every launched rank; skipped when not run under a launcher."""
        initialized_here = not dist.is_initialized()
        if initialized_here:
            if "WORLD_SIZE" not in os.environ:
                pytest.skip("requires a multi-rank launch (torchrun)")
            dist.init_process_group("gloo")
        yield dist.group.WORLD
        if initialized_here:
            dist.destroy_process_group()

    def test_wildcard_bind_is_reachable_by_every_rank(self, world_group):
        """Peers connect to the advertised hostname, not the wildcard, and all subscribe.

        Construction blocks until every rank has subscribed to the leader, and the reduction
        then sends a message through both sockets, so this fails if the advertised address
        cannot be reached by the other ranks.
        """
        context = zmq.Context()
        communicator = AsyncZMQCommunicator(context, process_group=world_group, hostname="0.0.0.0")
        try:
            world_size = dist.get_world_size(world_group)
            assert communicator.sync_all_reduce_max(dist.get_rank(world_group)) == world_size - 1
        finally:
            communicator.close()
            context.term()

    def test_announce_channel_connects_every_rank(self, world_group):
        """A round announced by the last rank reaches every other rank before it joins."""
        context = zmq.Context()
        communicator = AsyncZMQCommunicator(
            context, process_group=world_group, hostname="0.0.0.0", announce_channel=True
        )
        try:
            rank, world_size = dist.get_rank(world_group), dist.get_world_size(world_group)
            announcer = world_size - 1
            if rank != announcer:
                deadline = time.monotonic() + 30.0
                while not communicator._take_announcement():
                    assert time.monotonic() < deadline, "the announced round never arrived"
                    time.sleep(0.001)
            reduced = asyncio.run(
                communicator.all_reduce_max(rank, announce=(rank == announcer), async_op=False)
            )
            assert reduced == world_size - 1
        finally:
            communicator.close()
            context.term()

    @pytest.mark.parametrize(
        "hostname, expected_bind", [(None, "127.0.0.1"), ("0.0.0.0", "0.0.0.0")]
    )
    def test_rank_communicator_sockets(self, single_rank_group, hostname, expected_bind):
        """Test that the ZMQ sockets bind to the specified address."""
        context = zmq.Context()
        communicator = AsyncZMQCommunicator(
            context, process_group=single_rank_group, hostname=hostname
        )
        try:
            for sock in (communicator.gather_sock, communicator.bcast_sock):
                bound = sock.getsockopt_string(zmq.LAST_ENDPOINT)
                assert bound.startswith(f"tcp://{expected_bind}:")
        finally:
            communicator.close()
            context.term()
