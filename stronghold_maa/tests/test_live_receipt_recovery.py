"""Reproduce adjacent turns sharing a buffer, an uncertain paid refresh and packet timeouts offline."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from agent.alphaark_live import AlphaArkTurn
from agent.alphaark_runtime import AlphaArkError
from agent.main import _BoardDeployment
from agent.packet_fast import PacketFastController, PacketEvent
from agent.vision import ShopSlotReading
from test_alphaark_receipts import demo, game, make_turn, refreshed


@pytest.mark.parametrize("second_direction", ["right", "left"])
def test_second_operator_can_turn_on_just_vacated_buffer(demo, monkeypatch, second_direction):
    o, brain, _, st, device = demo
    o.info_source = "vision"
    o._scan_bench_slots_safe = Mock(return_value=[6, 7, 9])
    st.round_num = 5
    actor = Mock(w=1280, h=720)
    device.image = np.ones((720, 1280, 3), dtype=np.uint8)
    dep = _BoardDeployment(o, object(), device, actor, brain, st, 1.0, set(), lambda _: True)
    o.vision.read_state = Mock(return_value=st)
    # After each new drag, two frames show the direction prompt. The first
    # frame after swiping can still show the fading overlay.
    dep._panel_state = Mock(side_effect=[
        (True, False, False), (True, True, False), (True, False, False), (False, False, True)
    ] * 3)
    clock = Mock()
    monkeypatch.setattr("agent.main.time", clock)
    for second, dest in [(100, (3, 2, "right")), (104, (4, 1, "left")), (107, (3, 2, second_direction))]:
        clock.monotonic.return_value = second
        assert dep.scan(last_deploy=dest) == (True, [6, 7, 9])
    assert actor.aim_on_tile.call_count == 3
    assert actor.aim_on_tile.call_args.kwargs["label"] == f"补滑(3,2)朝向{second_direction}"
    actor.dismiss_detail_safe.assert_not_called()


def _full_shop(st):
    result = deepcopy(st)
    result.level, result.shop_capacity, result.refresh_cost = 1, 4, 1
    result.shop_cards[4] = ShopSlotReading(4, "伊桑", "operator")
    return result


def _dispatch(demo, monkeypatch):
    owner, _, runner, st, _ = demo
    turn = make_turn(demo, monkeypatch)
    before = _full_shop(st)
    runner.rows = [dict(kind="refresh")]
    turn.step(turn.actor, before, None, set(), set(), "m10", turn.same_rest)
    turn.actor.refresh_shop.assert_called_once()
    owner.vision.read_state = Mock(side_effect=lambda *a, **kw: deepcopy(before))
    return turn, before


def test_stalled_refresh_after_manual_handoff_skips_only_refresh(demo, monkeypatch):
    owner, brain, runner, _, device = demo
    turn, before = _dispatch(demo, monkeypatch)
    img = device.image
    check = lambda: turn.verify_shop_action(turn.actor, deepcopy(before), img)
    with pytest.raises(AlphaArkError, match="扣款"):
        check()
    assert owner._alpha_pending_shop is not None
    # A normal retry/force-continue without handing control back is insufficient.
    with pytest.raises(AlphaArkError, match="扣款"):
        check()
    owner._pause_control(manual=True)
    owner._write_manual_control({**owner.read_manual_control(), "paused": False})
    retry = make_turn(demo, monkeypatch)
    current, _ = retry.verify_shop_action(turn.actor, deepcopy(before), img)
    assert current.money == before.money and owner._alpha_pending_shop is None
    assert owner.vision.read_state.call_count >= 9
    turn.actor.refresh_shop.assert_called_once()
    # The planner must see the same guard after reconstruction of AlphaArkTurn.
    runner.rows = [dict(kind="refresh"), dict(kind="freeze")]
    same = make_turn(demo, monkeypatch)
    same.step(same.actor, current, None, set(), set(), "m10", same.same_rest)
    same.actor.refresh_shop.assert_not_called()
    same.actor.toggle_freeze.assert_called_once()
    later = deepcopy(before)
    later.round_num += 1
    nxt = make_turn(demo, monkeypatch)
    nxt.step(nxt.actor, later, None, set(), set(), "m10", nxt.same_rest)
    nxt.actor.refresh_shop.assert_called_once()


def test_consistent_new_shelf_with_delayed_balance_cannot_repeat_refresh(demo, monkeypatch):
    owner, _, runner, _, device = demo
    turn, before = _dispatch(demo, monkeypatch)
    # Multiple trustworthy replacements on consecutive frames, still at old balance.
    updated = refreshed(before, money=before.money)
    updated.shop_cards[4] = ShopSlotReading(4, "霜叶", "operator")
    owner.vision.read_state = Mock(side_effect=lambda *a, **kw: deepcopy(updated))
    current, _ = turn.verify_shop_action(turn.actor, updated, device.image)
    assert current.money == before.money and not owner._alpha_pending_shop
    assert owner.vision.read_state.call_count >= 3
    runner.rows = [dict(kind="refresh"), dict(kind="freeze")]
    turn.step(turn.actor, current, None, set(), set(), "m10", turn.same_rest)
    turn.actor.refresh_shop.assert_called_once()
    turn.actor.toggle_freeze.assert_called_once()


@pytest.mark.parametrize("fault", [
    "occluded", "empty", "uncertain", "unstable", "one_card", "free", "battle",
    "promo", "unknown_round", "no_money", "increased", "missing_slot", "wrong_round",
])
def test_ambiguous_refresh_remains_guarded(demo, monkeypatch, fault):
    owner, _, _, _, device = demo
    turn, before = _dispatch(demo, monkeypatch)
    changed = refreshed(before, money=before.money)
    changed.shop_cards[4] = ShopSlotReading(4, "霜叶", "operator")
    if fault != "one_card":
        owner._pause_control(manual=True)
        owner._write_manual_control({**owner.read_manual_control(), "paused": False})
    frames = [deepcopy(changed) for _ in range(4)]
    if fault == "occluded":
        owner.vision.has_detail_panel = Mock(return_value=True)
    if fault == "free":
        turn._pending_refresh = (before.money, 1, turn._shop_sig(before))
        turn._remember_shop_action()
    for n, frame in enumerate(frames):
        if fault == "empty":
            frame.shop_cards.clear()
        if fault == "uncertain":
            frame.uncertain_shop_slots = [2]
        if fault == "unstable":
            frame.shop_cards[3].name = "拜松" if n % 2 else "角峰"
        if fault == "one_card":
            frame.shop_cards[4] = before.shop_cards[4]
        if fault == "free":
            frame.money -= 1
        if fault == "battle":
            frame.is_battle = True
        if fault == "promo":
            frame.in_promo_pick = True
        if fault == "unknown_round":
            frame.round_num = None
        if fault == "wrong_round" and n:
            frame.round_num += 1
        if fault == "no_money":
            frame.money = None
        if fault == "increased":
            frame.money += 1
        if fault == "missing_slot":
            del frame.shop_cards[2]
    owner.vision.read_state = Mock(side_effect=frames[1:])
    with pytest.raises(AlphaArkError):
        turn.verify_shop_action(turn.actor, frames[0], device.image)
    assert owner._alpha_pending_shop is not None
    turn.actor.refresh_shop.assert_called_once()


def test_verified_refresh_on_handoff_does_not_block_next_valid_refresh(demo, monkeypatch):
    owner, _, runner, _, device = demo
    turn, before = _dispatch(demo, monkeypatch)
    owner._pause_control(manual=True)
    owner._write_manual_control({**owner.read_manual_control(), "paused": False})
    fresh = refreshed(before)
    owner.vision.read_state = Mock(side_effect=[before, fresh])
    current, _ = turn.verify_shop_action(turn.actor, before, device.image)
    assert current is fresh and owner._alpha_pending_shop is None
    runner.rows = [dict(kind="refresh")]
    turn.step(turn.actor, current, None, set(), set(), "m10", turn.same_rest)
    assert turn.actor.refresh_shop.call_count == 2


def _event(seq, kind, **payload):
    return PacketEvent(seq=seq, ts=float(seq), kind=kind, payload=payload)


def _packets(*events):
    from agent.packet_capture import PacketIngestStatus
    batches = list(events)
    source = SimpleNamespace(
        open=lambda: None,
        poll_events=lambda timeout: batches.pop(0) if batches else [],
        is_eof=lambda: False,
        status=lambda: PacketIngestStatus(state="listening", source_kind="offline"),
    )
    ctrl = PacketFastController(source, mapper=object(), ack_timeout_sec=0.05, poll_interval_sec=0.01)
    ctrl._consume_events([_event(10, "round_sync", round_num=1, is_rest_phase=True, money=4, level=1,
        shop_cards=[{"slot": 5, "name": "摆渡人", "price": 2}], bench=[{"slot": 9, "name": "镜匠"}])])
    ctrl.project_to_controller = Mock(side_effect=lambda **kw: ctrl.state.to_live_screen_state())
    return ctrl


@pytest.mark.parametrize("event", [
    _event(11, "ban_sync", banned_add=["new"]),
    _event(11, "round_sync", round_num=1, hp=20),
    _event(10, "action_ack", action="layout", units=[]),
    _event(11, "action_ack", action="buy", money=2),
    _event(11, "action_ack", action="layout", units=[{"name": "镜匠", "col": 2, "row": 3}]),
    _event(11, "board_sync", units=[{"name": "镜匠", "col": 1, "row": 3, "facing": "left"}]),
    _event(11, "action_ack", action="layout", success=False),
    _event(11, "action_ack", action="receipt", money=4, bench=[{"slot": 9, "name": "镜匠"}]),
])
def test_deploy_requires_current_relevant_receipt(event):
    ctrl = _packets([event])
    ok, _ = ctrl._wait_ack_with_retry(10, "上场整备", None, retries=0,
          pause_on_timeout=False, on_status=None, facing_target=(1, 3, "down"))
    assert not ok
    if event.kind == "ban_sync":
        assert "new" in ctrl.state.banned_add


def test_delayed_actual_board_delta_wins_over_interleaved_messages():
    ctrl = _packets([_event(11, "ban_sync", banned_add=["new"])],
                    [_event(12, "action_ack", action="refresh", money=3)],
                    [_event(13, "board_sync", units=[{"name": "镜匠", "col": 1, "row": 3, "facing": "down"}])])
    retry = Mock()
    assert ctrl._wait_ack_with_retry(10, "上场整备", retry, retries=1, pause_on_timeout=True,
               on_status=None, facing_target=(1, 3, "down")) == (True, False)
    assert ctrl.state.last_seq == 13
    retry.assert_not_called()


def test_roster_hint_at_opening_never_claims_mid_round_connection():
    ctrl = _packets()
    ctrl.state.reset_for_new_match()
    notes = []
    ctrl._emit_first_packet_if_needed(notes.append, set(), [_event(11, "ban_sync")])
    assert any("名册" in n for n in notes)
    assert all("中途接入" not in n for n in notes)
    from agent.packet_fast import BackgroundPacketBridge
    bridge = BackgroundPacketBridge(ctrl.source)
    bridge.pf = ctrl
    ctrl.state.round_num = 1
    ready, reason = bridge.is_rest_turn_ready()
    assert not ready and "暂缺干员名册" in reason and "中途接入" not in reason


@pytest.mark.parametrize("kind,payload", [
    ("battle_start", {"round_num": 1}),
    ("round_sync", {"round_num": 2, "is_rest_phase": True}),
    ("round_sync", {"round_num": 1, "source_msg": 300}),
    ("round_sync", {"round_num": 1, "is_ready": True}),
])
def test_phase_change_during_ack_wait_stops_before_retry(kind, payload):
    ctrl = _packets([_event(11, kind, **payload)])
    ctrl.actor = Mock()
    retry = Mock()
    assert ctrl._wait_ack_with_retry(10, "上场整备", retry, retries=1, pause_on_timeout=False,
               on_status=None, facing_target=(1, 3, "down")) == (False, False)
    retry.assert_not_called()
    ctrl.actor.aim_on_tile.assert_not_called()
    ctrl.actor.dismiss_detail_safe.assert_not_called()


def test_generic_wait_does_not_treat_arbitrary_new_sequence_as_success():
    ctrl = _packets([_event(11, "ban_sync", banned_add=[])])
    assert not ctrl._wait_for_ack_or_delta(10)


def test_wrong_unit_at_destination_never_advances_or_repeats_drag():
    ctrl = _packets([], [_event(11, "board_sync", units=[{"name": "陨星", "col": 1, "row": 3, "facing": "down"}])])
    actor = Mock()
    ctrl.owner = SimpleNamespace(geo=None)
    ctrl.actor = actor
    ctrl._sync_live_shop_expanded = Mock()
    ctrl._dismiss_live_detail_if_open = Mock()
    seat = SimpleNamespace(identity=lambda uid: {"slot": 9, "name": "镜匠"})
    choice = SimpleNamespace(kind="field", raw={"uid": 109}, slot=9, placement={"cell": (1, 3), "dir": "down"}, label="镜匠")
    ctrl.brain = SimpleNamespace(is_alphaark=True, observe=Mock(return_value=seat), decide=Mock(return_value=choice),
                                 record=Mock())
    ctrl._reposition_alphaark_board_packet_fast = Mock(side_effect=AssertionError("not confirmed"))
    result = ctrl.execute_rest_turn_packet_fast({"max_actions_per_round": 1, "ack_timeout_retries": 1})
    assert result["degraded"] and not result["ready_clicked"]
    actor.deploy_from_bench.assert_called_once()
    actor.aim_on_tile.assert_not_called()
    ctrl.brain.record.assert_not_called()


def _wait_for(ctrl, kind, **kwargs):
    from agent.packet_receipts import PendingReceipt
    receipt = PendingReceipt(ctrl.state, kind, **kwargs)
    return ctrl._wait_for_ack_or_delta(10, receipt)


@pytest.mark.parametrize("kind, event, expected", [
    ("refresh", _event(11, "action_ack", action="buy", money=2), False),
    ("refresh", _event(11, "shop_sync", shop_cards=[]), False),
    ("refresh", _event(11, "action_ack", action="refresh"), True),
    ("freeze", _event(11, "action_ack", action="refresh"), False),
    ("freeze", _event(11, "shop_sync", frozen=True), True),
    ("upgrade", _event(11, "round_sync", level=1), False),
    ("upgrade", _event(11, "action_ack", action="receipt", level=2), True),
    ("ready", _event(11, "action_ack", action="layout"), False),
    ("ready", _event(11, "battle_start", round_num=1), True),
])
def test_effect_must_match_requested_action(kind, event, expected):
    ctrl = _packets([event])
    assert _wait_for(ctrl, kind) is expected


@pytest.mark.parametrize("event,ok", [
    (_event(11, "action_ack", action="buy", slot=3), False),
    (_event(11, "action_ack", action="buy", slot=5, success=False), False),
    (_event(9, "action_ack", action="buy", slot=5, money=0), False),
    (_event(11, "action_ack", action="receipt", money=4), False),
    (_event(11, "shop_sync", shop_cards=[{"slot": 5, "name": "", "bought": True}]), True),
    (_event(11, "action_ack", action="buy", slot=5, money=2), True),
])
def test_purchase_receipt_cannot_be_borrowed_from_other_slot(event, ok):
    ctrl = _packets([event])
    assert _wait_for(ctrl, "buy", slot=5) is ok
    if event.seq < 10:
        assert ctrl.state.money == 4


@pytest.mark.parametrize("kind", ["refresh", "freeze"])
def test_no_blind_retry_for_costly_or_toggle_action(kind):
    from agent.packet_receipts import PendingReceipt
    ctrl = _packets()
    retry = Mock()
    ok, paused = ctrl._wait_ack_with_retry(10, kind, retry, retries=1, pause_on_timeout=True,
        on_status=None, is_shop_action=True, receipt=PendingReceipt(ctrl.state, kind))
    assert paused and not ok
    retry.assert_not_called()


def test_packet_recovery_checks_late_receipt_before_touching_board():
    from agent.packet_receipts import PendingReceipt
    ctrl = _packets()
    ctrl.actor = Mock()
    ctrl.actor.geo = Mock()
    real_wait = ctrl._wait_for_ack_or_delta

    def first_timeout_then_reply(seq, receipt, **kwargs):
        ctrl._wait_for_ack_or_delta = real_wait
        ctrl.trace.degraded_reason = "ack_timeout"
        ctrl.source.poll_events = Mock(return_value=[_event(11, "board_sync", units=[
            {"name": "镜匠", "col": 1, "row": 3, "facing": "down"}])])
        return False

    ctrl._wait_for_ack_or_delta = first_timeout_then_reply
    retry = Mock()
    expected = PendingReceipt(ctrl.state, "layout", slot=9, name="镜匠", target=(1, 3), facing="down")
    assert ctrl._wait_ack_with_retry(10, "上场", retry, receipt=expected, retries=1,
        pause_on_timeout=True, on_status=None, facing_target=(1, 3, "down")) == (True, False)
    retry.assert_not_called()
    ctrl.actor.aim_on_tile.assert_not_called()
    ctrl.actor.dismiss_detail_safe.assert_not_called()
    assert not ctrl.trace.degraded_reason


def test_manual_takeover_during_wait_prevents_recovery_gestures():
    ctrl = _packets()
    ctrl.owner = SimpleNamespace(read_manual_control=lambda: {"paused": True})
    ctrl.actor = Mock()
    retry = Mock()
    assert ctrl._wait_ack_with_retry(10, "上场", retry, retries=1,
        pause_on_timeout=True, on_status=None, facing_target=(1, 3, "down")) == (False, False)
    assert ctrl.trace.degraded_reason == "manual_paused"
    retry.assert_not_called()
    ctrl.actor.aim_on_tile.assert_not_called()
    ctrl.actor.dismiss_detail_safe.assert_not_called()


def test_packet_buy_commits_once_only_after_retry_is_confirmed():
    ctrl = _packets([])
    ctrl.owner = SimpleNamespace(geo=None)
    ctrl.actor = Mock()
    ctrl._ensure_live_shop_open_if_needed = Mock(return_value=True)
    ctrl._reposition_alphaark_board_packet_fast = Mock(side_effect=lambda st, *a, **kw: (st, True, False))
    choice = SimpleNamespace(kind="buy", raw={"slot": 5}, slot=5, label="购买")
    ctrl.brain = SimpleNamespace(is_alphaark=True, observe=Mock(return_value=object()),
        decide=Mock(return_value=choice), apply_shadow_action=Mock())
    attempts = []

    def buy(slot, **kwargs):
        ctrl.brain.apply_shadow_action.assert_not_called()
        attempts.append(slot)
        if len(attempts) == 2:
            ctrl.source.poll_events = Mock(return_value=[_event(11, "action_ack", action="buy", slot=5, money=2)])

    ctrl.actor.buy_shop_card.side_effect = buy
    result = ctrl.execute_rest_turn_packet_fast({"max_actions_per_round": 1, "auto_ready": False,
                                                "ack_timeout_retries": 1})
    assert attempts == [5, 5] and result["ok"]
    ctrl.brain.apply_shadow_action.assert_called_once_with(5)


@pytest.mark.parametrize("valid_selection", [True, False])
def test_win32_packet_purchase_moves_once_only_after_selection(game, valid_selection):
    from agent.actions import NativeMaaActions

    owner, _, device = game
    actor = NativeMaaActions(device, owner.geo, 1280, 720)
    actor.win32_seize = True
    job = Mock(succeeded=valid_selection)
    job.wait.return_value = job
    device.post_click = Mock(return_value=job)
    device.post_touch_move = Mock(return_value=job)
    actor.buy_shop_card(5, shop_expanded=True, tap_point=(1000, 640), confirm_point=(1014, 670))
    assert [g.kind for g in actor.history] == (["click", "move", "click"] if valid_selection else ["click"])
    assert device.post_touch_move.call_count == int(valid_selection)


@pytest.mark.parametrize("obstruction", ["clear", "detail", "collapsed", "stale", "adb", "gray"])
def test_packet_grip_uses_only_a_current_unobstructed_win32_frame(game, obstruction):
    from agent.geometry import PixelPoint

    owner, _, _ = game
    ctrl = _packets()
    ctrl.owner = owner
    frame = np.ones((720, 1280) if obstruction == "gray" else (720, 1280, 3), np.uint8)
    snap = Mock(succeeded=True)
    snap.wait.return_value, snap.get.return_value = snap, frame
    ctrl.actor = Mock(win32_seize=obstruction != "adb", k=1.0, w=1280, h=720)
    ctrl.actor.ctrl.post_screencap.return_value = snap
    owner.vision.is_shop_expanded_fast = Mock(return_value=obstruction != "collapsed")
    owner.vision.has_detail_panel = Mock(return_value=obstruction == "detail")
    owner.vision.find_facing_cancel_button_fast = Mock(return_value=None)
    owner.vision.bench_grip_point = Mock(return_value=PixelPoint(923, 474))
    owner.vision.read_state = Mock(side_effect=AssertionError("no OCR in packet mode"))
    st = ctrl.state.to_live_screen_state()
    ctrl._sync_live_shop_expanded(st)
    if obstruction == "stale":
        ctrl._win32_bench_frame = (-1, frame)
    receipt = ctrl._deploy_packet_bench(9, 1, 3, "down", st, "镜匠")
    point = ctrl.actor.deploy_from_bench.call_args.kwargs.get("grip")
    if obstruction == "clear":
        assert point == PixelPoint(923, 474)
        text = receipt.describe(ctrl.state)
        assert "923, 474" in text and "镜匠/down" in text and "首次商店=展开" in text
        assert "整备=镜匠→镜匠" in text and "实际=空" in text
    else:
        assert point is None
        owner.vision.bench_grip_point.assert_not_called()
    assert ctrl._win32_bench_frame is None
    owner.vision.read_state.assert_not_called()


def test_clear_board_skips_unneeded_aim_before_retry():
    ctrl = _packets()
    ctrl.actor = Mock()
    ctrl._probe_live_frame_ui = Mock(return_value=(True, False))

    def retry():
        ctrl.source.poll_events = Mock(return_value=[_event(11, "action_ack", action="layout")])

    assert ctrl._wait_ack_with_retry(10, "换位", retry, retries=1, pause_on_timeout=True,
               on_status=None, facing_target=(1, 3, "down")) == (True, False)
    ctrl.actor.aim_on_tile.assert_not_called()
    ctrl.actor.dismiss_detail_safe.assert_not_called()


@pytest.mark.parametrize("kind", ["action_ack", "shop_sync", "round_sync"])
def test_blank_shelf_is_not_a_purchase_receipt(kind):
    ctrl = _packets([_event(11, kind, shop_cards=[], money=4, replace_shop=True)])
    assert not _wait_for(ctrl, "buy", slot=5)


def test_repeated_fresh_board_keeps_guard_when_unit_already_at_wrong_angle():
    from agent.packet_receipts import PendingReceipt
    ctrl = _packets([_event(11, "action_ack", action="layout", units=[
        {"name": "镜匠", "col": 1, "row": 3, "facing": "left"}], bench=[])])
    receipt = PendingReceipt(ctrl.state, "layout", slot=9, name="镜匠", target=(1, 3), facing="down")
    retry = Mock()
    assert ctrl._wait_ack_with_retry(10, "镜匠", retry, receipt=receipt, retries=1, pause_on_timeout=True,
               on_status=None, facing_target=(1, 3, "down")) == (False, True)
    retry.assert_not_called()


def test_timeout_never_drag_from_empty_source():
    from agent.packet_receipts import PendingReceipt
    ctrl = _packets()
    assert not PendingReceipt(ctrl.state, "layout", slot=8, name="镜匠", target=(1, 3)).can_retry(ctrl.state)
    assert not PendingReceipt(ctrl.state, "layout", origin=(4, 0), name="镜匠", target=(1, 3)).can_retry(ctrl.state)


def test_sell_equipment_accepts_typed_sale_and_bag_update():
    ctrl = _packets([_event(11, "action_ack", action="sell", equip_bag=[])])
    ctrl.state.equip_bag[4] = {"name": "盟约之币"}
    assert _wait_for(ctrl, "sell_equip", slot=4)


def test_layout_with_correct_cell_but_previous_deploy_name_still_present_is_not_a_move():
    ctrl = _packets([_event(11, "action_ack", action="layout", units=[
        {"name": "镜匠", "col": 1, "row": 3, "facing": "down"},
        {"name": "镜匠", "col": 4, "row": 0, "facing": "down"}])])
    ctrl.state.board_units[(4, 0)] = {"name": "镜匠", "facing": "down"}
    assert not _wait_for(ctrl, "layout", target=(1, 3), origin=(4, 0), name="镜匠", facing="down")


@pytest.mark.parametrize("reset", ["round", "match"])
def test_packet_resume_cannot_repeat_pending_refresh_but_next_round_can(reset):
    from agent.packet_fast import ACT_REFRESH

    ctrl = _packets()
    ctrl.actor = Mock()
    ctrl.owner = SimpleNamespace(geo=None)
    ctrl._ensure_live_shop_open_if_needed = Mock(return_value=True)
    ctrl._reposition_alphaark_board_packet_fast = Mock(side_effect=lambda st, *a, **kw: (st, True, False))
    seen = []

    def decide(*a, blocked, **kwargs):
        seen.append(set(blocked))
        action = "end" if ACT_REFRESH in blocked else "refresh"
        return SimpleNamespace(kind=action, raw={}, label=action)

    ctrl.brain = SimpleNamespace(is_alphaark=True, observe=Mock(return_value=object()), decide=decide, record=Mock())
    cfg = {"max_actions_per_round": 1, "auto_ready": False, "ack_timeout_retries": 1, "pause_on_ack_timeout": True}
    first = ctrl.execute_rest_turn_packet_fast(cfg)
    assert first["paused"]
    ctrl.trace.degraded_reason = ""  # BackgroundPacketBridge hands control back to the same controller.
    assert ctrl.execute_rest_turn_packet_fast(cfg)["ok"]
    ctrl.actor.refresh_shop.assert_called_once()
    assert ACT_REFRESH in seen[-1]
    if reset == "round":
        ctrl.state.round_num += 1
    else:
        ctrl.state.reset_for_new_match()
        ctrl.state.round_num, ctrl.state.is_rest_phase, ctrl.state.roster_known = 1, True, True
    ctrl.execute_rest_turn_packet_fast(cfg)
    assert ACT_REFRESH not in seen[-1]
    assert ctrl.actor.refresh_shop.call_count == 2
