"""Single v1 molecules as small flows, offered one by one as module commands.

A whole job (exfoliate_chips, stack_device, ...) is a sequence of v1 molecules.
The real lab (qumus-lab) offers each molecule as its own command ("L4"); the
brain lists them and runs one when a person asks for a single step. The sim lab
offers the same commands under the same names, built from the same closed-loop
Steps the whole jobs use, so the brain sees one list on either bench.

Each molecule here is a Flow named `molecule_<module>_<action>` (registered apart from the
whole flows, flows/flow.py MOLECULE_FLOWS):
the module's command submits it as a job, waits until it ends and answers with
its result (simlab/modules.py `_molecule_action`), so a molecule gets the job
service's device locks, checkpoints, records and Stop handling. Its run shows in
the records like any job.

Offered now (qumus-lab names):
    exfoliation  arm_home, load_chip, unload_chip, load_carrier, unload_carrier,
                 massage, exfoliate_on_stage, prepare_mother_tape, exfoliate_chip,
                 clear_exfoliation_stage
    stacking     arm_home, place_chip_on_stage, store_chip, load_stamp, remove_stamp,
                 recycle_stamp, set_initial_temp, transfer_heat_off
Not yet: the stamp process (initialize_stamp, adjust_touching_point, pick_up,
drop_down, go_to_flake, go_to_target, check_pickup, record_device) and the
microscope search molecules (scan_chip, revisit_flake). Their sim Steps keep
the transfer state (references, contact, coverage) inside one stack_device run;
splitting them needs that state carried from one molecule run to the next.
"""

from __future__ import annotations

from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from qumus_simlab.core.errors import PreconditionFailed
from qumus_simlab.core.types import Pose
from qumus_simlab.flows.bench import reachable, slot_station, slots
from qumus_simlab.flows.context import FlowContext
from qumus_simlab.flows.flow import Flow, register_molecule_flow
from qumus_simlab.flows.library import exfoliation as ex
from qumus_simlab.flows.library import stacking as stk
from qumus_simlab.flows.library.place_chip import PlaceChipOnTransferStage
from qumus_simlab.flows.library.primitives import lift, move_arm
from qumus_simlab.flows.library.search import STAGE as TRANSFER_STAGE
from qumus_simlab.flows.library.search import STAGE_VACUUM as TRANSFER_VACUUM
from qumus_simlab.flows.library.search import ChipToMicroscope, MoveTransferStage
from qumus_simlab.flows.library.transfer import MoveObject
from qumus_simlab.flows.step import Correction, Observation, ProbeResult, Step, Verdict

#: module -> action -> molecule flow class
MOLECULES: dict[str, dict[str, type[MoleculeFlow]]] = {"exfoliation": {}, "stacking": {}}
#: describe text prefix the brain recognises a molecule by (qumus-agent stations/catalog.py)
L4 = "L4 (v1 molecule-level sequence). "
#: description of a Params field the flow fills in at submit (hidden from the command)
INTERNAL = "filled in at submit"
#: how close (mm) an arm must be to its home pose
HOME_TOLERANCE_MM = 0.5
#: v1 molecule_set_initial_temp (90 C)
V1_INITIAL_TEMP_C = 90.0


class MoleculeFlow(Flow):
    module: ClassVar[str]
    action: ClassVar[str]
    summary: ClassVar[str]

    @classmethod
    def internal(cls) -> set[str]:
        """Params the flow fills in at submit; a client never sends them."""
        return {n for n, f in cls.Params.model_fields.items() if f.description == INTERNAL}

    @classmethod
    def schema(cls) -> dict[str, Any]:
        """The command's parameters (closed, like qumus-lab's), without the internal ones."""
        schema = cls.Params.model_json_schema()
        schema.pop("title", None)
        hidden = cls.internal()
        props = {n: _plain(prop) for n, prop in schema.get("properties", {}).items()
                 if n not in hidden}
        schema["properties"] = props
        schema["additionalProperties"] = False
        return schema


def _plain(prop: dict[str, Any]) -> dict[str, Any]:
    """A property as qumus-lab writes it: no title, `X | None` as plain `type: X` (optional)."""
    out = {k: v for k, v in prop.items() if k != "title"}
    kinds = [o for o in out.get("anyOf", []) if o.get("type") != "null"]
    if len(kinds) == 1:
        out.pop("anyOf")
        out = {**kinds[0], **out}
    if out.get("default", 0) is None:
        out.pop("default")
    return out


def molecule(module: str, action: str, summary: str):
    def deco(cls: type[MoleculeFlow]) -> type[MoleculeFlow]:
        cls.module, cls.action, cls.summary = module, action, L4 + summary
        cls.name = f"molecule_{module}_{action}"
        cls.description = cls.summary
        register_molecule_flow(cls)
        MOLECULES[module][action] = cls
        return cls
    return deco


class NoParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ----- ledger helpers ---------------------------------------------------------

def _on(store: Any, place: str, kind: str) -> list[dict[str, Any]]:
    return [s for s in store.list_samples(kind=kind) if s["location"] == place]


def _pick(store: Any, bench: dict[str, Any], kind: str, *, sample_id: str | None,
          place: str | None, arm: str, where: str = "") -> dict[str, Any]:
    """The `kind` sample named by id, or lying at `place`; it must be where `arm` reaches."""
    if sample_id:
        s = store.get_sample(sample_id)
        if s is None or s["kind"] != kind:
            raise ValueError(f"{sample_id} is not a {kind} in the ledger")
        if place and s["location"] != place:
            raise ValueError(f"{sample_id} is at {s['location']!r}, not at {place!r}")
    elif place:
        found = _on(store, place, kind)
        if not found:
            raise ValueError(f"no {kind} at {place!r} in the ledger")
        s = found[0]
    else:
        raise ValueError(f"name the {kind}: sample_id or place")
    if where and s["location"] != where:
        raise ValueError(f"{s['id']} is at {s['location']!r}, not at {where!r}")
    if not where and s["location"] not in reachable(bench, arm):
        raise ValueError(f"{s['id']} is at {s['location']!r}, out of {arm}'s reach")
    return s


def _free(store: Any, bench: dict[str, Any], place: str | None, *, arm: str, holds: str,
          boards: tuple[str, ...]) -> str:
    """`place` if it is a free `holds` slot the arm reaches, else the first free one on `boards`."""
    used = store.occupied_slots()
    if place:
        if place not in slots(bench, holds=holds) or place not in reachable(bench, arm):
            raise ValueError(f"{place!r} is not a {holds} slot {arm} reaches")
        if place in used:
            raise ValueError(f"{place!r} is taken")
        return place
    for board in boards:
        free = [n for n in slots(bench, board, holds) if n not in used]
        if free:
            return free[0]
    raise ValueError(f"no free {holds} slot on {', '.join(boards)}")


# ----- small steps --------------------------------------------------------------

class ArmHome(Step):
    """Lift, then go to the arm's home pose (v1 home_to_exfoliation_stage / home_to_search_stage)."""

    def __init__(self, arm: str) -> None:
        self.arm, self.name, self.devices = arm, f"{arm}_home", (arm,)

    def _home(self, ctx: FlowContext) -> Pose:
        return Pose(**ctx.bench[self.arm]["home"])

    def preconditions(self, ctx: FlowContext) -> None:
        if ctx.gate.arm(self.arm).vacuum_on():
            raise PreconditionFailed(f"{self.arm} vacuum is on (holding something?)")

    def act(self, ctx: FlowContext, correction: Correction | None) -> None:
        lift(ctx, self.arm)
        move_arm(ctx, self.arm, self._home(ctx))

    def verify(self, ctx: FlowContext) -> Observation:
        home, p = self._home(ctx), ctx.gate.arm(self.arm).get_pose()
        err = ((p.x - home.x) ** 2 + (p.y - home.y) ** 2 + (p.z - home.z) ** 2) ** 0.5
        m, exp = {"error_mm": round(err, 3)}, {"pose": home.model_dump()}
        return Observation(Verdict.OK if err <= HOME_TOLERANCE_MM else Verdict.CORRECTABLE, m, exp)

    def correct(self, ctx: FlowContext, obs: Observation) -> Correction | None:
        return Correction("move again")

    def probe_state(self, ctx: FlowContext) -> ProbeResult:
        return ProbeResult.NOT_DONE


class HeaterOff(Step):
    """A heater off (v1 transfer heater off); the target reads back None."""

    def __init__(self, heater: str) -> None:
        self.heater, self.name, self.devices = heater, f"{heater}_off", (heater,)

    def act(self, ctx: FlowContext, correction: Correction | None) -> None:
        ctx.gate.heater(self.heater).off()

    def verify(self, ctx: FlowContext) -> Observation:
        h = ctx.gate.heater(self.heater)
        m = {"target": h.get_target(), "celsius": round(h.read_temperature(), 1)}
        return Observation(Verdict.OK if m["target"] is None else Verdict.CORRECTABLE, m,
                           {"target": None})

    def correct(self, ctx: FlowContext, obs: Observation) -> Correction | None:
        return Correction("off again")

    def probe_state(self, ctx: FlowContext) -> ProbeResult:
        return ProbeResult.NOT_DONE


class RememberHome(Step):
    """Write where a stamp came from into its ledger props (recycle_stamp brings it back there)."""

    name = "remember_stamp_slot"

    def __init__(self, stamp_id: str, slot: str) -> None:
        self.stamp_id, self.slot = stamp_id, slot

    def act(self, ctx: FlowContext, correction: Correction | None) -> None:
        ctx.store.upsert_sample(self.stamp_id, "stamp", props={"home_slot": self.slot})

    def verify(self, ctx: FlowContext) -> Observation:
        got = (ctx.store.get_sample(self.stamp_id) or {"props": {}})["props"].get("home_slot")
        return Observation(Verdict.OK if got == self.slot else Verdict.UNCLEAR,
                           {"home_slot": got}, {"home_slot": self.slot})

    def probe_state(self, ctx: FlowContext) -> ProbeResult:
        return ProbeResult.NOT_DONE


# ===================================================================== exfoliation

class _Exf(MoleculeFlow):
    devices = (ex.ARM, ex.CAMERA, ex.TAPE, ex.HEATER, ex.FAN, ex.VACUUM)


def _exf_chip_on_stage(store: Any) -> dict[str, Any]:
    chips = _on(store, ex.STAGE, "chip")
    if len(chips) != 1:
        raise ValueError(f"expected one chip on the exfoliation stage, the ledger has {len(chips)}")
    return chips[0]


def _exf_process(chip: str, p: Any) -> list[Step]:
    """Tape on, massage, heat cycle when above ambient, cool, peel (v1 chip_exfoliation_molecule)."""
    steps: list[Step] = [ex.PressTape(chip, p.rounds)]
    if p.target_c > ex.AMBIENT_SETPOINT:
        steps.append(ex.HeatAndReapplyTape(float(p.target_c), p.peel_speed))
    steps.append(ex.CoolAndPeel(chip, p.dwell_s, p.peel_speed))
    return steps


@molecule("exfoliation", "arm_home", "Left arm up, then to its home pose.")
class ExfArmHome(_Exf):
    Params = NoParams
    devices = (ex.ARM,)

    def build_steps(self, params: BaseModel) -> list[Step]:
        return [ArmHome(ex.ARM)]


class LoadParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    place: str | None = Field(None, description="Board place it lies at (or give sample_id)")
    sample_id: str | None = Field(None, description="Ledger id (or give place)")
    angle_deg: float | None = Field(None, description="Accepted for qumus-lab parity; the sim "
                                    "measures the angle by camera")
    resolved_id: str | None = Field(None, description=INTERNAL)


@molecule("exfoliation", "load_chip", "Chip from a board place onto the exfoliation stage.")
class LoadChip(_Exf):
    Params = LoadParams
    devices = (ex.ARM, ex.CAMERA, ex.VACUUM)

    def resolve_params(self, params: BaseModel, store: Any) -> BaseModel:
        p = params.model_copy()
        if _on(store, ex.STAGE, "chip") or _on(store, ex.STAGE, "carrier"):
            raise ValueError("the exfoliation stage is not empty")
        p.resolved_id = _pick(store, self.bench, "chip", sample_id=p.sample_id, place=p.place,
                              arm=ex.ARM)["id"]
        return p

    def build_steps(self, params: BaseModel) -> list[Step]:
        return [MoveObject(params.resolved_id, "chip", arm=ex.ARM, camera=ex.CAMERA, dest=ex.STAGE,
                           cfg_key="place_chip_on_exfoliation_stage",
                           name="place_chip_on_exfoliation_stage")]


@molecule("exfoliation", "load_carrier", "Crystal carrier (glass slide) onto the exfoliation stage.")
class LoadCarrier(LoadChip):
    def resolve_params(self, params: BaseModel, store: Any) -> BaseModel:
        p = params.model_copy()
        if _on(store, ex.STAGE, "chip") or _on(store, ex.STAGE, "carrier"):
            raise ValueError("the exfoliation stage is not empty")
        p.resolved_id = _pick(store, self.bench, "carrier", sample_id=p.sample_id, place=p.place,
                              arm=ex.ARM)["id"]
        return p

    def build_steps(self, params: BaseModel) -> list[Step]:
        return [MoveObject(params.resolved_id, "carrier", arm=ex.ARM, camera=ex.CAMERA,
                           dest=ex.STAGE, cfg_key="place_carrier",
                           name="place_carrier_on_exfoliation_stage")]


class UnloadParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    place: str | None = Field(None, description="Free board place to put it (empty = first free)")
    sample_id: str | None = Field(None, description="Ledger id of what lies on the stage")
    resolved_id: str | None = Field(None, description=INTERNAL)
    resolved_place: str | None = Field(None, description=INTERNAL)


@molecule("exfoliation", "unload_chip", "Chip from the exfoliation stage to a board place.")
class UnloadChip(_Exf):
    Params = UnloadParams
    devices = (ex.ARM, ex.CAMERA, ex.VACUUM)
    kind: ClassVar[str] = "chip"
    boards: ClassVar[tuple[str, ...]] = (ex.STORE_BOARD, ex.SOURCE_BOARD)

    def resolve_params(self, params: BaseModel, store: Any) -> BaseModel:
        p = params.model_copy()
        p.resolved_id = _pick(store, self.bench, self.kind, sample_id=p.sample_id, place=None
                              if p.sample_id else ex.STAGE, arm=ex.ARM, where=ex.STAGE)["id"]
        p.resolved_place = _free(store, self.bench, p.place, arm=ex.ARM, holds=self.kind,
                                 boards=self.boards)
        return p

    def reserve(self, params: BaseModel, store: Any, run_id: str) -> None:
        store.reserve("slot", params.resolved_place, run_id, self.name,
                      note=f"{params.resolved_id} goes here")

    def build_steps(self, params: BaseModel) -> list[Step]:
        cfg = "store_chip" if self.kind == "chip" else "place_carrier"
        return [MoveObject(params.resolved_id, self.kind, arm=ex.ARM, camera=ex.CAMERA,
                           dest=params.resolved_place, cfg_key=cfg, name=f"store_{self.kind}",
                           release_switch=ex.VACUUM,
                           fallback=(slot_station(self.bench, params.resolved_place) or "", self.kind),
                           param_path=["resolved_place"])]


@molecule("exfoliation", "unload_carrier", "Carrier from the stage back to a board place.")
class UnloadCarrier(UnloadChip):
    kind = "carrier"
    boards = (ex.SOURCE_BOARD,)


class MassageParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rounds: int = Field(1, ge=1, le=5, description="Massage rounds (v1 strokes)")
    chip_id: str | None = Field(None, description=INTERNAL)


@molecule("exfoliation", "massage", "Tape down on the chip on the stage and press it (v1 "
          "massage strokes); the tape stays down.")
class Massage(_Exf):
    Params = MassageParams

    def resolve_params(self, params: BaseModel, store: Any) -> BaseModel:
        p = params.model_copy()
        p.chip_id = _exf_chip_on_stage(store)["id"]
        return p

    def build_steps(self, params: BaseModel) -> list[Step]:
        return [ex.PressTape(params.chip_id, params.rounds)]


class ExfParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_c: float = Field(22.0, ge=20, le=90, description="Stage temperature; 22 = no heating")
    dwell_s: float = Field(10.0, ge=10, le=90)
    peel_speed: float = Field(500.0, ge=50, le=500, description="Peel feedrate (mm/min)")
    rounds: int = Field(1, ge=1, le=5)
    heat_timeout_s: float = Field(900.0, ge=60, le=1800, description="Accepted for qumus-lab "
                                  "parity; the sim uses verification.yaml heating timeout_s")


class OnStageParams(ExfParams):
    chip_id: str | None = Field(None, description=INTERNAL)


@molecule("exfoliation", "exfoliate_on_stage", "Tape on, massage, heat cycle if above 22 C, cool, peel.")
class ExfoliateOnStage(_Exf):
    Params = OnStageParams

    def resolve_params(self, params: BaseModel, store: Any) -> BaseModel:
        p = params.model_copy()
        p.chip_id = _exf_chip_on_stage(store)["id"]
        return p

    def build_steps(self, params: BaseModel) -> list[Step]:
        return _exf_process(params.chip_id, params)


class MotherParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    carrier_place: str | None = Field(None, description="Board place of the crystal carrier")
    carrier_id: str | None = Field(None, description="Or the carrier's ledger id")
    rounds: int = Field(1, ge=1, le=5)
    peel_speed: float = Field(500.0, ge=50, le=500)
    resolved_id: str | None = Field(None, description=INTERNAL)
    home: str | None = Field(None, description=INTERNAL)


@molecule("exfoliation", "prepare_mother_tape", "v1 mother-tape molecule: new tape, crystal "
          "carrier on the stage, crystal onto the tape, carrier back.")
class PrepareMotherTape(_Exf):
    Params = MotherParams

    def resolve_params(self, params: BaseModel, store: Any) -> BaseModel:
        p = params.model_copy()
        if _on(store, ex.STAGE, "chip") or _on(store, ex.STAGE, "carrier"):
            raise ValueError("the exfoliation stage is not empty")
        c = _pick(store, self.bench, "carrier", sample_id=p.carrier_id, place=p.carrier_place,
                  arm=ex.ARM)
        p.resolved_id, p.home = c["id"], c["location"]
        return p

    def reserve(self, params: BaseModel, store: Any, run_id: str) -> None:
        store.reserve("slot", params.home, run_id, self.name, note=f"{params.resolved_id} comes back here")

    def build_steps(self, params: BaseModel) -> list[Step]:
        cid = params.resolved_id
        return [ex.AdvanceTape(),
                MoveObject(cid, "carrier", arm=ex.ARM, camera=ex.CAMERA, dest=ex.STAGE,
                           cfg_key="place_carrier", name="place_carrier_on_exfoliation_stage"),
                ex.LoadMotherTape(cid, params.rounds, params.peel_speed),
                MoveObject(cid, "carrier", arm=ex.ARM, camera=ex.CAMERA, dest=params.home,
                           cfg_key="place_carrier", name="return_carrier", release_switch=ex.VACUUM)]


class ExfChipParams(ExfParams):
    chip_place: str | None = Field(None, description="Board place of the bare chip")
    chip_id: str | None = Field(None, description="Or the chip's ledger id")
    store_place: str | None = Field(None, description="Where it goes after (empty = first free "
                                    "middle-board slot)")
    angle_deg: float | None = Field(None, description="Accepted for qumus-lab parity")
    material: str | None = Field(None, description="Accepted for qumus-lab parity; the tape's "
                                 "material comes from the mother tape")
    tape_release_deg: float | None = Field(None, ge=1, le=3600, description="Accepted for "
                                           "qumus-lab parity")
    resolved_id: str | None = Field(None, description=INTERNAL)
    resolved_store: str | None = Field(None, description=INTERNAL)


@molecule("exfoliation", "exfoliate_chip", "v1 chip-exfoliation molecule: chip on the stage, "
          "exfoliate, store it.")
class ExfoliateChip(_Exf):
    Params = ExfChipParams

    def resolve_params(self, params: BaseModel, store: Any) -> BaseModel:
        p = params.model_copy()
        if _on(store, ex.STAGE, "chip") or _on(store, ex.STAGE, "carrier"):
            raise ValueError("the exfoliation stage is not empty")
        tape = store.get_sample(ex.TAPE_SAMPLE) or {"props": {}}
        if not tape["props"].get("material"):
            raise ValueError("the tape carries no crystal (prepare_mother_tape first)")
        p.resolved_id = _pick(store, self.bench, "chip", sample_id=p.chip_id, place=p.chip_place,
                              arm=ex.ARM)["id"]
        p.resolved_store = _free(store, self.bench, p.store_place, arm=ex.ARM, holds="chip",
                                 boards=(ex.STORE_BOARD,))
        return p

    def reserve(self, params: BaseModel, store: Any, run_id: str) -> None:
        store.reserve("slot", params.resolved_store, run_id, self.name,
                      note=f"{params.resolved_id} after exfoliation")

    def build_steps(self, params: BaseModel) -> list[Step]:
        chip = params.resolved_id
        return [MoveObject(chip, "chip", arm=ex.ARM, camera=ex.CAMERA, dest=ex.STAGE,
                           cfg_key="place_chip_on_exfoliation_stage",
                           name="place_chip_on_exfoliation_stage"),
                *_exf_process(chip, params),
                MoveObject(chip, "chip", arm=ex.ARM, camera=ex.CAMERA, dest=params.resolved_store,
                           cfg_key="store_chip", name="store_exfoliated_chip",
                           release_switch=ex.VACUUM, fallback=(ex.STORE_BOARD, "chip"),
                           param_path=["resolved_store"])]


@molecule("exfoliation", "clear_exfoliation_stage", "Move what lies on the stage to free "
          "places, then heater, fan, vacuum off and the arm home.")
class ClearStage(_Exf):
    Params = NoParams

    def build_steps(self, params: BaseModel) -> list[Step]:
        return [ex.ClearExfoliationStage(), ex.ResetExfoliation()]


# ===================================================================== stacking

class _Stk(MoleculeFlow):
    devices = (stk.ARM, stk.CAMERA, TRANSFER_STAGE, TRANSFER_VACUUM)


def _stamp_in_holder(store: Any) -> dict[str, Any] | None:
    held = _on(store, stk.MANIP, "stamp")
    return held[0] if held else None


@molecule("stacking", "arm_home", "Right arm up, then to its home pose.")
class StkArmHome(_Stk):
    Params = NoParams
    devices = (stk.ARM,)

    def build_steps(self, params: BaseModel) -> list[Step]:
        return [ArmHome(stk.ARM)]


@molecule("stacking", "place_chip_on_stage", "Chip from a board place onto the transfer stage, "
          "vacuum on, stage to the microscope.")
class PlaceChipOnStage(_Stk):
    Params = LoadParams
    devices = (stk.ARM, stk.CAMERA, TRANSFER_STAGE, TRANSFER_VACUUM, "microscope")

    def resolve_params(self, params: BaseModel, store: Any) -> BaseModel:
        p = params.model_copy()
        if _on(store, "transfer_stage", "chip"):
            raise ValueError("a chip is already on the transfer stage")
        p.resolved_id = _pick(store, self.bench, "chip", sample_id=p.sample_id, place=p.place,
                              arm=stk.ARM)["id"]
        return p

    def build_steps(self, params: BaseModel) -> list[Step]:
        chip = params.resolved_id
        return [MoveTransferStage("load", vacuum=False), PlaceChipOnTransferStage(chip),
                ChipToMicroscope(chip)]


@molecule("stacking", "store_chip", "Chip from the transfer stage back to a board place.")
class StoreChip(_Stk):
    Params = UnloadParams

    def resolve_params(self, params: BaseModel, store: Any) -> BaseModel:
        p = params.model_copy()
        p.resolved_id = _pick(store, self.bench, "chip", sample_id=p.sample_id,
                              place=None if p.sample_id else "transfer_stage", arm=stk.ARM,
                              where="transfer_stage")["id"]
        p.resolved_place = _free(store, self.bench, p.place, arm=stk.ARM, holds="chip",
                                 boards=("middle_storage", "right_storage"))
        return p

    def reserve(self, params: BaseModel, store: Any, run_id: str) -> None:
        store.reserve("slot", params.resolved_place, run_id, self.name,
                      note=f"{params.resolved_id} goes here")

    def build_steps(self, params: BaseModel) -> list[Step]:
        chip, slot = params.resolved_id, params.resolved_place
        return [MoveTransferStage("load", name="transfer_stage_to_load"),
                MoveObject(chip, "chip", arm=stk.ARM, camera=stk.CAMERA, dest=slot,
                           cfg_key="store_chip", name=f"store_{chip}", release_switch=TRANSFER_VACUUM,
                           fallback=(slot_station(self.bench, slot) or "", "chip"),
                           param_path=["resolved_place"])]


class StampParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    place: str | None = Field(None, description="Stamp slot on the right board (or sample_id)")
    sample_id: str | None = Field(None, description="Stamp ledger id (or place)")
    resolved_id: str | None = Field(None, description=INTERNAL)
    home: str | None = Field(None, description=INTERNAL)


@molecule("stacking", "load_stamp", "Stamp from the right board onto the stamp holder; the holder "
          "then waits at its rail corner.")
class LoadStamp(_Stk):
    Params = StampParams
    devices = (stk.ARM, stk.CAMERA, stk.MANIP, stk.MANIP_VACUUM)

    def resolve_params(self, params: BaseModel, store: Any) -> BaseModel:
        p = params.model_copy()
        if (held := _stamp_in_holder(store)) is not None:
            raise ValueError(f"the holder already has {held['id']}")
        s = _pick(store, self.bench, "stamp", sample_id=p.sample_id, place=p.place, arm=stk.ARM)
        p.resolved_id, p.home = s["id"], s["location"]
        return p

    def reserve(self, params: BaseModel, store: Any, run_id: str) -> None:
        store.reserve("slot", params.home, run_id, self.name, note=f"{params.resolved_id} comes back here")

    def build_steps(self, params: BaseModel) -> list[Step]:
        sid = params.resolved_id
        return [stk.ManipulatorTo("load"),
                RememberHome(sid, params.home),
                MoveObject(sid, "stamp", arm=stk.ARM, camera=stk.CAMERA, dest=stk.HANDOFF,
                           cfg_key="load_stamp", name="load_stamp"),
                stk.GripStamp(sid)]


@molecule("stacking", "remove_stamp", "Stamp holder up and away to its rail corner (park).")
class RemoveStamp(_Stk):
    Params = NoParams
    devices = (stk.MANIP,)

    def build_steps(self, params: BaseModel) -> list[Step]:
        return [stk.ManipulatorTo("park", name="remove_stamp")]


class RecycleParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    place: str | None = Field(None, description="Empty = the stamp's own slot (where load_stamp "
                              "took it), else the first free stamp slot")
    resolved_id: str | None = Field(None, description=INTERNAL)
    resolved_place: str | None = Field(None, description=INTERNAL)


@molecule("stacking", "recycle_stamp", "Used stamp from the holder back to its own slot, status "
          "used (it needs a new film before it counts again).")
class RecycleStamp(_Stk):
    Params = RecycleParams
    devices = (stk.ARM, stk.CAMERA, stk.MANIP, stk.MANIP_VACUUM)

    def resolve_params(self, params: BaseModel, store: Any) -> BaseModel:
        p = params.model_copy()
        held = _stamp_in_holder(store)
        if held is None:
            raise ValueError("no stamp in the holder")
        home = p.place or held["props"].get("home_slot")
        if home and home in store.occupied_slots() and not p.place:
            home = None  # its slot was filled since: first free one
        p.resolved_id = held["id"]
        p.resolved_place = _free(store, self.bench, home, arm=stk.ARM, holds="stamp",
                                 boards=("right_storage",))
        return p

    def reserve(self, params: BaseModel, store: Any, run_id: str) -> None:
        store.reserve("slot", params.resolved_place, run_id, self.name,
                      note=f"{params.resolved_id} comes back here")

    def build_steps(self, params: BaseModel) -> list[Step]:
        sid, slot = params.resolved_id, params.resolved_place
        return [stk.ManipulatorTo("load", name="manipulator_to_load_for_return"),
                MoveObject(sid, "stamp", arm=stk.ARM, camera=stk.CAMERA, dest=slot,
                           cfg_key="return_stamp", name="return_stamp", source=stk.HANDOFF,
                           release_switch=stk.MANIP_VACUUM, status="used",
                           fallback=(slot_station(self.bench, slot) or "", "stamp"),
                           param_path=["resolved_place"])]


class TempParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_c: float = Field(V1_INITIAL_TEMP_C, ge=20, le=90, description="v1: 90 C")
    timeout_s: float | None = Field(None, ge=60, le=3600, description="Accepted for qumus-lab "
                                    "parity; the sim uses verification.yaml heating timeout_s")


@molecule("stacking", "set_initial_temp", "Transfer stage to 90 C (v1 molecule_set_initial_temp).")
class SetInitialTemp(_Stk):
    Params = TempParams
    devices = (stk.HEATER,)

    def build_steps(self, params: BaseModel) -> list[Step]:
        return [stk.HeatTransferStage(params.target_c, name="set_initial_temp")]


@molecule("stacking", "transfer_heat_off", "Transfer stage heater off.")
class TransferHeatOff(_Stk):
    Params = NoParams
    devices = (stk.HEATER,)

    def build_steps(self, params: BaseModel) -> list[Step]:
        return [HeaterOff(stk.HEATER)]


__all__ = ["L4", "MOLECULES", "MoleculeFlow"]
