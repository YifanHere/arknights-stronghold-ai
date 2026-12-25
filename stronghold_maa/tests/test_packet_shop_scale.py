"""Regression tests for packet shop projection and the first gesture after calibration."""
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import numpy as np
import pytest

from agent.geometry import StrongholdGeometry, shop_upgrade_center
from agent.onnx_brain import resolve_data_dir
from agent.packet_fast import PacketFastController


@pytest.fixture
def shop():
    geo = StrongholdGeometry(resolve_data_dir(), roi_config_path=None)
    image = np.zeros((720, 1280, 3), np.uint8)
    job = Mock(succeeded=True)
    job.wait.return_value = job
    job.get.return_value = image
    ctrl = Mock()
    ctrl.post_screencap.return_value = job
    actor = Mock(ctrl=ctrl, geo=geo, k=1.0, w=1280, h=720, win32_seize=True)
    vis = Obj(is_shop_expanded_fast=lambda img, k: True, has_detail_panel=lambda img: False)
    pf = PacketFastController(Obj(), Obj(geo=geo, vision=vis), actor=actor, mapper=Obj())
    pf.state.shop_cards = {s: dict(name=f"card{s}", kind="operator", price=2) for s in range(6)}
    pf.state.round_num = 1
    return pf, image


def draw_edges(img, k):
    # Only the three cyan edges used for calibration. No game assets.
    import cv2
    p = np.zeros((300, 300, 3), np.uint8)
    cv2.rectangle(p, (55 if k == 0.9 else 29, 79), (291, 284), (150, 195, 34), 4)
    img[-200:, -200:] = cv2.resize(p, (200, 200))


@pytest.mark.parametrize("k", [0.9, 1.0])
@pytest.mark.parametrize("capacity", [4, 5, 6])
def test_pre_input_calibration_updates_all_targets_and_confirm(shop, k, capacity):
    pf, image = shop
    geo = pf.owner.geo
    pf.state.shop_capacity = capacity
    pf.actor.k = 1.0 if k == 0.9 else 0.9
    st = pf.state.to_live_screen_state(geo, ui_scale=pf.actor.k)
    draw_edges(image, k)
    pf._ensure_live_shop_open_if_needed(st)
    assert pf.actor.k == k
    assert st.upgrade_button_center == shop_upgrade_center(geo, capacity, 1280, 720, k=k)
    for center, fn in [(st.refresh_button_center, geo.refresh_btn), (st.freeze_button_center, geo.freeze_btn)]:
        pt = fn(1280, 720, k=k)
        assert center == (pt.x, pt.y)
    for slot in range(6 - capacity, 6):
        pf._buy_shop_card_safe(slot, st, geo)
        args = pf.actor.buy_shop_card.call_args.kwargs
        rect = geo.shop_card_rect(slot, 1280, 720, k)
        assert args["tap_point"] == (rect.center.x, round(rect.y + rect.h * 0.64))
        assert args["confirm_point"] == (rect.center.x, rect.y + round(rect.h * 0.86))
        assert st.shop_cards[slot].norm_rect == geo.shop_card_norm_rect(slot, 1280, 720, k)
    if k == 0.9:
        assert st.shop_cards[4].tap_point == (894, 651)
        assert st.shop_cards[2].tap_point == (602, 651)


def test_unrecognized_panel_keeps_configured_scale(shop):
    pf, _ = shop
    pf.actor.k = 0.9
    st = pf.state.to_live_screen_state(pf.owner.geo, ui_scale=0.9)
    pf._ensure_live_shop_open_if_needed(st)
    assert pf.actor.k == 0.9
    assert st.shop_cards[4].tap_point == (894, 651)


@pytest.mark.parametrize("promo, detail, theme", [(True, False, "terminal"), (False, True, "terminal"),
                                                  (False, False, "closure")])
def test_other_panel_never_changes_scale(shop, promo, detail, theme):
    pf, image = shop
    draw_edges(image, 0.9)
    pf.state.in_promo_pick, pf.state.theme = promo, theme
    pf.owner.vision.has_detail_panel = lambda image: detail
    pf._probe_live_frame_ui()
    assert pf.actor.k == 1.0


@pytest.fixture
def offer(shop, monkeypatch):
    from contextlib import nullcontext
    from agent.packet_capture import PacketIngestStatus
    monkeypatch.setattr("agent.packet_fast.time.sleep", lambda _: None)
    pf, image = shop
    pf._receipt_context = Obj()
    pf.source.poll_events = lambda timeout: []
    pf.source.status = lambda: PacketIngestStatus(state="active_plaintext", source_kind="live")
    pf.state.in_promo_pick = True
    pf.state.is_rest_phase = True
    pf.state.shop_cards = {i: dict(name=n, kind="operator", price=0) for i, n in
                           enumerate(["锡人", "折光", "铸铁"], 3)}
    draw_edges(image, 0.9)
    st = pf.state.to_live_screen_state(pf.owner.geo)
    vis = pf.owner.vision
    vis.has_ready_button_fast = lambda *a: True
    vis.has_facing_prompt = lambda *a, **kw: False
    vis.same_frame_ocr = lambda *args: nullcontext()
    vis._has_free_pick_prices = Mock(return_value=False)
    vis.shop_toggle_expanded = Mock(return_value=None)
    vis.read_state = Mock(return_value=Obj(in_promo_pick=False))
    return pf, st, vis


def test_second_free_pick_waits_out_grey_controls_without_closing_drawer(offer):
    pf, st, vis = offer
    vis._has_free_pick_prices.side_effect = [False, False, False, True, True]
    vis.shop_toggle_expanded.return_value = True
    assert pf._ensure_live_shop_open_if_needed(st) is False
    assert st.shop_cards[4].tap_point == (894, 651)
    pf.actor.ensure_shop_open.assert_not_called()


def test_closed_free_pick_opens_once_after_positive_label_and_rechecks(offer):
    pf, st, vis = offer
    vis._has_free_pick_prices.side_effect = [False] * 5 + [True, True]
    vis.shop_toggle_expanded.return_value = False
    st.shop_expanded = pf.state.shop_expanded = False
    assert pf._ensure_live_shop_open_if_needed(st) is True
    pf.actor.ensure_shop_open.assert_called_once_with(False)
    assert st.shop_expanded and pf.state.shop_expanded
    assert vis._has_free_pick_prices.call_count == 7


def test_fading_toggle_cannot_close_a_new_offer(offer):
    pf, st, vis = offer
    vis._has_free_pick_prices.side_effect = [False] * 4 + [True, True]
    vis.shop_toggle_expanded.side_effect = [False, None]
    assert pf._ensure_live_shop_open_if_needed(st) is False
    pf.actor.ensure_shop_open.assert_not_called()


@pytest.mark.parametrize("reason", ["phase", "round", "cards", "manual", "unknown"])
def test_changed_or_unknown_offer_never_opens_or_buys(offer, reason):
    pf, st, vis = offer

    def mutate(*args):
        if reason == "round":
            pf.state.round_num += 1
        elif reason == "cards":
            pf.state.shop_cards[4]["name"] = "承曦格雷伊"
        elif reason == "phase":
            pf.state.in_promo_pick = False
        elif reason == "manual":
            pf.owner.read_manual_control = lambda: {"paused": True}
        return reason != "unknown"

    vis._has_free_pick_prices.side_effect = mutate
    assert pf._ensure_live_shop_open_if_needed(st) is None
    pf.actor.ensure_shop_open.assert_not_called()
    pf.actor.buy_shop_card.assert_not_called()


@pytest.mark.parametrize("text,score,expected", [
    ("《展开", 0.89, False), ("收起×", 0.93, True), ("展开", 0.42, None), ("展开收起", 1.0, None),
])
def test_shop_label_requires_an_unambiguous_word(shop, text, score, expected):
    from agent.vision import StrongholdVision
    pf, image = shop
    fake = Obj(geo=pf.owner.geo, _run_ocr=lambda *a: [Obj(text=text, score=score)])
    assert StrongholdVision.shop_toggle_expanded(fake, Obj(), image) is expected


def test_after_opening_real_shop_waits_for_two_stable_samples(shop, monkeypatch):
    pf, _ = shop
    pf._receipt_context = object()
    pf._dismiss_live_detail_if_open = Mock()
    pf._open_live_shop = Mock()
    screen = pf.state.to_live_screen_state()
    monkeypatch.setattr("agent.packet_fast.time.sleep", lambda sec: None)
    pf._probe_live_shop_expanded = Mock(side_effect=[False, False, True, False, True, True])
    assert pf._ensure_live_shop_open_if_needed(screen) is True
    assert pf._probe_live_shop_expanded.call_count == 6
    pf._open_live_shop.assert_called_once()
    pf._probe_live_shop_expanded = Mock(return_value=False)
    assert pf._ensure_live_shop_open_if_needed(screen) is None
    assert pf._open_live_shop.call_count == 2
