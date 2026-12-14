"""Single v1 molecules on the sim lab (flows/library/molecules.py): the same command names
as qumus-lab's L4, each a small checked job; the command ends when the job ends."""

from __future__ import annotations

import time

import pytest

from qumus_simlab.flows.library.molecules import MOLECULES
from qumus_simlab.lab import build_lab_side
from qumus_simlab.simlab.modules import build_modules
from qumus_simlab.simlab.service import CommandRefused
from tests.conftest import quiet_bench

#: qumus-lab's L4 actions the sim lab offers too (qumus-lab modules/exfoliation.py, stacking.py)
EXPECTED = {
    "exfoliation": {"arm_home", "load_chip", "load_carrier", "unload_chip", "unload_carrier",
                    "massage", "exfoliate_on_stage", "prepare_mother_tape", "exfoliate_chip",
                    "clear_exfoliation_stage"},
    "stacking": {"arm_home", "place_chip_on_stage", "store_chip", "load_stamp", "remove_stamp",
                 "recycle_stamp", "set_initial_temp", "transfer_heat_off"},
}


@pytest.fixture
def lab():
    side = build_lab_side(":memory:", seed=1, testbench_config=quiet_bench())
    mods = build_modules(side)
    for m in mods.values():
        m.service.heartbeat("agent")
    yield side, mods
    for m in mods.values():
        m.service.close()
        for t in m._timers.values():
            t.cancel()
    side.jobs.shutdown(10)


def run(service, action: str, timeout_s: float = 120.0, **params) -> dict:
    service.heartbeat("agent")
    service.command("agent", {"action": action, **params})
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        service.heartbeat("agent")
        lc = service.last_command
        if lc and lc["action"] == action and lc["result"] != "running" and not service._motion_running():
            return lc
        time.sleep(0.02)
    raise AssertionError(f"{action} did not finish: {service.last_command}")


def test_molecules_are_described_like_qumus_lab_l4(lab):
    _, mods = lab
    assert {m: set(v) for m, v in MOLECULES.items()} == EXPECTED
    for module, names in EXPECTED.items():
        cmds = mods[module].service.describe()["commands"]
        for name in names:
            spec = cmds[name]
            assert spec["description"].startswith("L4"), name
            assert spec["motion"] and not spec.get("job") and not spec["local_only"], name
            props = spec["params"]["properties"]
            assert not {"resolved_id", "resolved_place", "resolved_store", "home"} & set(props), name
            assert spec["params"]["additionalProperties"] is False
    assert mods["stacking"].service.describe()["commands"]["load_stamp"]["params"][
        "properties"]["place"]["type"] == "string"


def test_chip_on_and_off_the_exfoliation_stage(lab):
    side, mods = lab
    s = mods["exfoliation"].service
    lc = run(s, "load_chip", place="left_chip_2")
    assert lc["result"] == "ok", lc
    assert side.store.get_sample("chip_002")["location"] == "exfoliation_stage"
    assert lc["data"]["flow"] == "molecule_exfoliation_load_chip"
    assert [st["name"] for st in lc["data"]["steps"]] == ["place_chip_on_exfoliation_stage"]
    assert side.store.get_run(lc["data"]["run_id"])["status"] == "succeeded"
    # the stage is taken now: a second load is refused and leaves no job behind
    lc = run(s, "load_chip", place="left_chip_3")
    assert lc["result"] == "failed" and "not empty" in lc["message"]
    lc = run(s, "unload_chip", place="left_chip_2")
    assert lc["result"] == "ok", lc
    assert side.store.get_sample("chip_002")["location"] == "left_chip_2"
    lc = run(s, "arm_home")
    assert lc["result"] == "ok", lc


def test_internal_params_are_refused(lab):
    _, mods = lab
    with pytest.raises(CommandRefused) as e:
        mods["exfoliation"].service.command("agent", {"action": "load_chip", "place": "left_chip_1",
                                                      "resolved_id": "chip_004"})
    assert e.value.status == 422 and "resolved_id" in e.value.message
    with pytest.raises(CommandRefused) as e:
        mods["stacking"].service.command("agent", {"action": "load_stamp", "slot": "x"})
    assert e.value.status == 422


def test_stamp_in_and_back_to_its_own_slot(lab):
    side, mods = lab
    s = mods["stacking"].service
    lc = run(s, "load_stamp", sample_id="stamp_02")
    assert lc["result"] == "ok", lc
    stamp = side.store.get_sample("stamp_02")
    assert stamp["location"] == "transfer_arm" and stamp["props"]["home_slot"] == "right_stamp_2"
    lc = run(s, "load_stamp", sample_id="stamp_01")
    assert lc["result"] == "failed" and "already has stamp_02" in lc["message"]
    lc = run(s, "remove_stamp")
    assert lc["result"] == "ok", lc
    lc = run(s, "recycle_stamp")
    assert lc["result"] == "ok", lc
    stamp = side.store.get_sample("stamp_02")
    assert stamp["location"] == "right_stamp_2" and stamp["status"] == "used"


def test_transfer_heater_off(lab):
    side, mods = lab
    lc = run(mods["stacking"].service, "transfer_heat_off")
    assert lc["result"] == "ok", lc
    assert side.lab.devices.get("stamp_heater").get_target() is None
