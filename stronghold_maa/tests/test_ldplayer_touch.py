"""用模拟控制器和时钟验证雷电分段触控，不连接模拟器。"""
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, call

import numpy as np
import pytest
from maa.controller import MaaAdbInputMethodEnum as Input

from agent import actions
from agent.actions import LDPlayerTouchError, NativeMaaActions
from agent.geometry import PixelPoint
from agent.main import StrongholdAgentController


ORIGIN, TILE, AIM = PixelPoint(10, 20), PixelPoint(70, 80), PixelPoint(120, 80)


@pytest.fixture
def clock(monkeypatch):
    timer = SimpleNamespace(now=0.0, sleeps=[])

    def sleep(seconds):
        timer.sleeps.append(seconds)
        timer.now += seconds

    timer.sleep = sleep
    timer.monotonic = lambda: timer.now
    monkeypatch.setattr(actions, "time", timer)
    return timer


def controller(method=Input.Maatouch):
    ctrl = Mock()
    ctrl.info = {"type": "adb", "input_methods": int(method), "config": {"extras": {"ld": {"enable": True}}}}
    for post in (ctrl.post_touch_down, ctrl.post_touch_move, ctrl.post_touch_up, ctrl.post_click, ctrl.post_swipe):
        job = post.return_value
        job.wait.return_value = job
        job.succeeded = True
    return ctrl


@pytest.mark.parametrize("method", [Input.Maatouch, Input.MinitouchAndAdbKey])
def test_deploy_and_aim_preserve_all_steps_and_holds(clock, method):
    ctrl = controller(method)
    actor = NativeMaaActions(ctrl, Mock(), 1280, 720)
    # 第二步比预定的 60ms 更慢，下一步仍要留足时间。
    latencies = iter([0.01, 0.08] + [0.01] * 9)

    def wait_move():
        clock.now += next(latencies)
        return ctrl.post_touch_move.return_value

    ctrl.post_touch_move.return_value.wait.side_effect = wait_move
    actor.deploy_and_aim_on_tile(ORIGIN, TILE, AIM)
    assert ctrl.post_touch_down.call_args_list == [call(10, 20), call(70, 80)]
    assert ctrl.post_touch_move.call_args_list == (
        [call(x, x + 10) for x in range(20, 71, 10)] + [call(x, 80) for x in range(80, 121, 10)]
    )
    assert ctrl.post_touch_up.call_count == 2
    assert clock.sleeps == pytest.approx(
        [0.110] + [0.050] * 5 + [0.140, 0.300, 0.080] + [0.042] * 5 + [0.100]
    )
    ctrl.post_swipe.assert_not_called()


@pytest.mark.parametrize("stage,label,moves", [("down", "按下", 0), ("move", "移动", 1), ("up", "抬起", 6)])
@pytest.mark.parametrize("fault", ["failed", "post_error", "wait_error", "missing_job"])
def test_failed_drag_stops_before_aim_and_attempts_release(clock, stage, label, moves, fault):
    ctrl = controller()
    post = getattr(ctrl, f"post_touch_{stage}")
    if fault == "post_error":
        post.side_effect = OSError()
    elif fault == "wait_error":
        post.return_value.wait.side_effect = RuntimeError()
    elif fault == "missing_job":
        post.return_value = None
    else:
        post.return_value.succeeded = False
    actor = NativeMaaActions(ctrl, Mock(), 1280, 720)
    with pytest.raises(LDPlayerTouchError, match=f"雷电.*{label}失败.*通用 ADB"):
        actor.deploy_and_aim_on_tile(ORIGIN, TILE, AIM)
    ctrl.post_touch_down.assert_called_once_with(10, 20)
    assert ctrl.post_touch_move.call_count == moves
    ctrl.post_touch_up.assert_called_once_with()
    ctrl.post_swipe.assert_not_called()


@pytest.mark.parametrize("operation", ["click", "drag"])
@pytest.mark.parametrize("auto_recover", [False, True])
@pytest.mark.parametrize("force", [False, True])
def test_failed_ld_input_obeys_force_without_auto_ready(clock, tmp_path, operation, auto_recover, force):
    device = controller()
    device.post_click.return_value.wait.return_value.succeeded = False
    device.post_touch_move.return_value.succeeded = False
    actor = NativeMaaActions(device, Mock(), 1280, 720)
    core = StrongholdAgentController(preview_path=tmp_path / "debug" / "preview.png")
    core._write_manual_control({**core.read_manual_control(), "force_continue": force})
    core._finish_unattended = Mock()

    def rest(*args):
        if operation == "click":
            actor.click(ORIGIN)
        else:
            actor.drag_with_hold(ORIGIN, TILE)
        pytest.fail("雷电触控失败后仍在执行")

    core._run_rest_turn = rest
    result = core.execute_rest_turn(None, device, {"auto_recover": auto_recover, "auto_ready": True})
    assert "雷电分段触控" in result["reason"]
    assert core.read_manual_control()["paused"] is (not force)
    core._finish_unattended.assert_not_called()
    assert not core._unattended


@pytest.fixture
def manual_game(clock, tmp_path):
    device = controller(Input.MinitouchAndAdbKey)
    device.post_screencap.return_value.wait.return_value.get.return_value = np.zeros((720, 1280, 3), dtype=np.uint8)
    core = StrongholdAgentController(preview_path=tmp_path / "debug" / "preview.png")
    return core, device


@pytest.mark.parametrize("force", [False, True])
def test_manual_equip_release_failure_cancels_queued_ready(manual_game, force):
    core, device = manual_game
    core._write_manual_control({"force_continue": force, "pending_commands": [
        {"cmd": "manual_equip", "eq_slot": 3, "norm_x": 0.50, "norm_y": 0.40},
        {"cmd": "click_ready"},
    ]})
    device.post_touch_up.return_value.succeeded = False

    result = core.execute_manual_control(None, device, {"dry_run": False})

    origin = core.geo.equip_slot_point(3, 1280, 720, shop_expanded=True)
    device.post_touch_down.assert_called_once_with(origin.x, origin.y)
    assert device.post_touch_move.call_args == call(640, 288)
    device.post_touch_up.assert_called_once_with()
    device.post_click.assert_not_called()
    device.post_swipe.assert_not_called()
    assert result["paused"] is (not force) and not result["clicked_ready"] and "抬起失败" in result["error"]
    state = core.read_manual_control()
    assert state["paused"] is (not force) and not state["pending_commands"]


@pytest.mark.parametrize("force", [False, True])
def test_detail_dismiss_failure_stops_inspection_and_obeys_force(manual_game, force):
    core, device = manual_game
    core._write_manual_control({"force_continue": force, "pending_commands": [{"cmd": "inspect_equips"}, {"cmd": "click_ready"}]})
    core._scan_equip_slots_safe = Mock(return_value=[1, 2])
    core.vision.read_detail_panel = Mock(return_value=SimpleNamespace(
        name="测试装备", kind="equipment", equip_role="any", confidence=1.0,
    ))
    # 打开详情成功，点击空白关闭时失败。不得继续检查第二件装备或点击就绪。
    device.post_click.return_value.wait.side_effect = [SimpleNamespace(succeeded=True), SimpleNamespace(succeeded=False)]

    result = core.execute_manual_control(None, device, {"dry_run": False})

    core.vision.read_detail_panel.assert_called_once()
    assert device.post_click.call_count == 2
    assert result["paused"] is (not force) and not result["clicked_ready"] and "点击失败" in result["error"]
    assert core.read_manual_control()["paused"] is (not force)
    assert not core._inspected_equip_cache


def test_pause_survives_release_failure(clock):
    ctrl = controller()
    ctrl.post_touch_up.return_value.succeeded = False
    pause = RuntimeError("人工接管")
    actor = NativeMaaActions(ctrl, Mock(), 1280, 720, before_input=Mock(side_effect=[None, None, pause]))
    with pytest.raises(RuntimeError) as error:
        actor.deploy_and_aim_on_tile(ORIGIN, TILE, AIM)
    assert error.value is pause
    ctrl.post_touch_move.assert_called_once_with(20, 30)
    ctrl.post_touch_up.assert_called_once_with()
    ctrl.post_swipe.assert_not_called()


def test_no_probe_during_preview_or_when_interface_incomplete(clock):
    ctrl = controller()
    del ctrl.post_touch_up
    actor = NativeMaaActions(ctrl, Mock(), 1280, 720, dry_run=True)
    actor.deploy_and_aim_on_tile(ORIGIN, TILE, AIM)
    actor.dry_run = False
    with pytest.raises(RuntimeError, match="分段触控接口不可用"):
        actor.drag_with_hold(ORIGIN, TILE)
    assert not ctrl.method_calls
    assert not clock.sleeps


@pytest.mark.parametrize("mode", ["win32", "generic", "shell", "disabled", "missing", "error"])
def test_other_channels_keep_swipe_fallback_and_move_timing(clock, mode):
    ctrl = controller()
    if mode == "win32":
        ctrl.info["type"] = "win32"
    elif mode == "generic":
        ctrl.info["input_methods"] = Input.Maatouch | Input.MinitouchAndAdbKey | Input.AdbShell
    elif mode == "shell":
        ctrl.info["input_methods"] = Input.AdbShell
    elif mode == "disabled":
        ctrl.info["config"]["extras"]["ld"]["enable"] = False
    elif mode == "missing":
        ctrl.info = None
    elif mode == "error":
        type(ctrl).info = PropertyMock(side_effect=RuntimeError())
    actor = NativeMaaActions(ctrl, Mock(), 1280, 720)
    ctrl.post_touch_down.return_value.succeeded = False
    actor.drag_with_hold(ORIGIN, TILE)
    ctrl.post_swipe.assert_called_once_with(10, 20, 70, 80, 360)
    ctrl.post_touch_up.assert_not_called()

    ctrl.post_touch_down.return_value.succeeded = True
    clock.monotonic = Mock(side_effect=AssertionError("其他通道不补偿耗时"))
    actor.drag_with_hold(ORIGIN, TILE)
    if mode == "shell":
        # 纯 AdbShell 固定使用整段滑动，不能靠分段按下作业的返回值判断支持情况。
        assert ctrl.post_swipe.call_args_list == [call(10, 20, 70, 80, 360)] * 2
        ctrl.post_touch_down.assert_not_called()
        ctrl.post_touch_move.assert_not_called()
        ctrl.post_touch_up.assert_not_called()
        assert clock.sleeps == []
        return
    assert clock.sleeps == pytest.approx([0.110] + [0.060] * 6 + [0.130])
    ctrl.post_touch_up.assert_called_once_with()


@pytest.mark.parametrize("method,stage", [
    (Input.EmulatorExtras, "click"), (Input.EmulatorExtras, "touch_down"),
    (Input.EmulatorExtras, "touch_move"), (Input.EmulatorExtras, "touch_up"),
    (Input.AdbShell, "click"), (Input.AdbShell, "swipe"),
])
@pytest.mark.parametrize("raises", [True, False])
@pytest.mark.parametrize("force", [False, True])
def test_known_adb_channel_does_not_replay_failed_input_or_submit_ready(clock, tmp_path, method, stage, raises, force):
    ctrl = controller(method)
    ctrl.info["config"]["extras"] = {"mumu": {"enable": True}}
    actor = NativeMaaActions(ctrl, Mock(), 1280, 720)
    post = getattr(ctrl, "post_" + stage)
    if raises:
        post.side_effect = RuntimeError("offline")
    else:
        post.return_value.succeeded = False
    core = StrongholdAgentController(preview_path=tmp_path / "debug" / "preview.png")
    core._write_manual_control({**core.read_manual_control(), "force_continue": force})
    core._handle_force_continue_turn_error = Mock()
    core._submit_ready = Mock()

    def run(*_):
        if stage == "click":
            actor.click(ORIGIN)
        else:
            actor.drag_with_hold(ORIGIN, TILE)
        pytest.fail("失败的触控不应被当成成功")

    core._run_rest_turn = run
    result = core.execute_rest_turn(None, ctrl, {"model_path": "alphaark", "auto_ready": True})
    assert "失败" in result["reason"] and core.read_manual_control()["paused"] is (not force)
    core._handle_force_continue_turn_error.assert_not_called()
    core._submit_ready.assert_not_called()
    assert post.call_count == 1
    assert ctrl.post_touch_up.call_count == int(stage.startswith("touch_"))
    assert ctrl.post_swipe.call_count == int(stage == "swipe")


def test_mumu_enhanced_keeps_holds_and_releases_once(clock):
    ctrl = controller(Input.EmulatorExtras)
    ctrl.info["config"]["extras"] = {"mumu": {"enable": True}}
    actor = NativeMaaActions(ctrl, Mock(), 1280, 720)
    actor.drag_with_hold(ORIGIN, TILE)
    ctrl.post_touch_down.assert_called_once_with(10, 20)
    ctrl.post_touch_up.assert_called_once_with()
    assert ctrl.post_touch_move.call_count == 6
    assert clock.sleeps == pytest.approx([0.11] + [0.06] * 6 + [0.13])
    ctrl.post_swipe.assert_not_called()


@pytest.mark.parametrize("w,h", [(960, 540), (1280, 720), (1920, 1080)])
@pytest.mark.parametrize("col,expanded,mirrored", [(2, True, False), (6, False, True), (0, False, False)])
def test_native_short_board_drag_stays_in_both_tiles(clock, w, h, col, expanded, mirrored):
    from agent.geometry import StrongholdGeometry
    from agent.onnx_brain import resolve_data_dir
    geo = StrongholdGeometry(resolve_data_dir(), roi_config_path=None)
    geo._shifted_hand_frame = (w, h)
    geo.board_mirrored = Mock(return_value=mirrored)
    ctrl = controller(Input.AdbShell)
    actor = NativeMaaActions(ctrl, geo, w, h)
    row = 1 if expanded else 0
    source = geo.board_cell_point(col, row, w, h, shop_expanded=expanded, is_drag_start=True)
    dest = geo.deploy_drag_target(col, 0, w, h, shop_expanded=expanded)
    actor.move_board_unit(col, row, col, 0, shop_expanded=expanded)
    assert ctrl.post_swipe.call_count == 1
    x0, y0, x1, y1, duration = ctrl.post_swipe.call_args.args
    assert duration == 360 and y0 == source.y and y1 == dest.y
    assert abs(x1 - x0) >= 0.042 * h
    for pt, x, y, is_exp, start in [(source, x0, row, expanded, True), (dest, x1, 0, False, False)]:
        adjacent = geo.board_cell_point(col + (1 if col < 6 else -1), y, w, h,
                                        shop_expanded=is_exp, is_drag_start=start)
        assert abs(x - pt.x) <= round(abs(adjacent.x - pt.x) / 4)
    ctrl.post_click.assert_not_called()
    ctrl.post_touch_down.assert_not_called()
    ctrl.post_touch_up.assert_not_called()


def test_native_long_board_drag_keeps_both_centers(clock):
    from agent.geometry import StrongholdGeometry
    from agent.onnx_brain import resolve_data_dir
    geo = StrongholdGeometry(resolve_data_dir(), roi_config_path=None)
    ctrl = controller(Input.AdbShell)
    actor = NativeMaaActions(ctrl, geo, 1280, 720)
    source = geo.board_cell_point(0, 3, 1280, 720, shop_expanded=True, is_drag_start=True)
    dest = geo.deploy_drag_target(2, 1, 1280, 720, shop_expanded=True)
    actor.move_board_unit(0, 3, 2, 1, shop_expanded=True)
    ctrl.post_swipe.assert_called_once_with(source.x, source.y, dest.x, dest.y, 360)
