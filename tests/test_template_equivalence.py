"""Template equivalence and k-sampling for homogeneous collections (PER-905).

Wikipedia run 15 created 26 article nodes and 24 Talk nodes, and tapped or
wrote off hundreds of topic pills, map pins and article hyperlinks. Detail
pages sharing the same navbar/toolbar chrome collapse into one template node
without accumulating body links across instances, and homogeneous collections
stop after EQUIVALENCE_SAMPLE_K=3 consecutive items land on the same known
screen.
"""

from __future__ import annotations

import pytest

from explorer.analyzer import is_same_template, is_variant
from explorer.engine import (
    BACK_PRIOR_WEIGHT,
    EQUIVALENCE_SAMPLE_K,
    LINK_PRIOR_WEIGHT,
    action_id_for,
    structural_priors,
)
from explorer.models import (
    ActionType,
    EQUIVALENT_NOTE,
    ElementKind,
    ElementSnapshot,
    ScreenNode,
)
from tests.test_engine import _PopupController, _popup_engine


def _btn(label: str, y: int, x: int = 200, h: int = 40, test_id: str | None = None) -> ElementSnapshot:
    return ElementSnapshot(
        kind=ElementKind.BUTTON,
        element_type="Button",
        label=label,
        test_id=test_id or label,
        frame={"x": x, "y": y, "width": 80, "height": h},
    )


def _link(label: str, y: int) -> ElementSnapshot:
    return ElementSnapshot(
        kind=ElementKind.LINK,
        element_type="Link",
        label=label,
        test_id=label,
        frame={"x": 40, "y": y, "width": 160, "height": 24},
    )


def _heading(label: str) -> ElementSnapshot:
    return ElementSnapshot(
        kind=ElementKind.LABEL,
        element_type="Heading",
        label=label,
        test_id=label,
        frame={"x": 120, "y": 72, "width": 160, "height": 24},
    )


def _article(screen_id: str, title: str, back_label: str, links: list[str], extra_chrome: str | None = None) -> ScreenNode:
    chrome = [
        _btn(back_label, y=62, x=20, test_id="BackButton"),
        _btn("Navigates to the search view.", y=66, x=250),
        _btn("Tabs", y=66, x=310),
        _btn("Profile", y=66, x=360),
        _btn("Table of contents", y=806, x=40),
        _btn("Change language", y=810, x=110),
        _btn("Save for later", y=811, x=180),
        _btn("Find in page", y=810, x=250),
        _btn("More", y=813, x=350),
    ]
    if extra_chrome:
        chrome.append(_btn(extra_chrome, y=811, x=300))
    body = [_link(lbl, y=240 + 36 * i) for i, lbl in enumerate(links)]
    interactive = chrome + body
    return ScreenNode(
        screen_id=screen_id,
        name=title,
        elements=[_heading(title), *interactive],
        interactive_elements=interactive,
        app_label="Wikipedia",
    )


def test_articles_with_same_chrome_and_different_titles_are_one_template():
    croc = _article("croc", "Crocodylia", "Home", ["Reptile", "Alligator", "Caiman", "Gharial"])
    gql = _article("gql", "GraphQL", "Search", ["API", "Facebook", "REST", "Schema", "Query"])

    assert is_same_template(croc, gql)
    assert is_variant(croc, gql)


def test_merging_another_template_instance_does_not_accumulate_body_links(tmp_path):
    engine = _popup_engine(tmp_path, _PopupController())
    croc = _article("croc", "Crocodylia", "Home", ["Reptile", "Alligator"])
    engine.graph.add_node(croc)

    gql = _article("gql", "GraphQL", "Search", ["API", "Facebook", "REST", "Schema"], extra_chrome="font size")
    merged = engine._merge_into_known_variant(gql)

    assert merged.screen_id == "croc"
    labels = {el.label for el in croc.interactive_elements}
    assert "font size" in labels
    assert not ({"API", "Facebook", "REST", "Schema"} & labels)


def test_search_overlay_with_input_does_not_merge_into_article_template():
    croc = _article("croc", "Crocodylia", "Home", ["Reptile"])
    search_field = ElementSnapshot(
        kind=ElementKind.TEXT_FIELD,
        element_type="TextField",
        label="Search Wikipedia",
        frame={"x": 20, "y": 116, "width": 360, "height": 36},
    )
    overlay = _article("search", "Search", "Back", [])
    overlay.interactive_elements.append(search_field)

    assert not is_same_template(croc, overlay)
    assert not is_variant(croc, overlay)


def test_same_named_talk_pages_with_identical_chrome_collapse_despite_threads():
    def talk(sid: str, users: list[str]) -> ScreenNode:
        chrome = [
            _btn("Back", y=62, x=20, test_id="BackButton"),
            _btn("More Talk Page Options", y=66, x=350),
            _btn("Revision history", y=803, x=80),
            _btn("Find in page", y=802, x=300),
        ]
        links = [_link(u, y=260 + 40 * i) for i, u in enumerate(users)]
        return ScreenNode(
            screen_id=sid,
            name="Talk",
            elements=[_heading("Talk"), *chrome, *links],
            interactive_elements=[*chrome, *links],
            app_label="Wikipedia",
        )

    a = talk("t1", ["Alice", "Bob", "Charlie", "Dave", "Eve"])
    b = talk("t2", ["Mallory", "Trent", "Peggy", "Victor"])

    assert is_same_template(a, b)
    assert is_variant(a, b)


def test_root_with_leftover_back_button_and_sliding_heading_is_the_same_root():
    # Testbed traps-6: home read mid-pop still had BackButton AND Heading 'Профиль'.
    names = ["Профиль", "Счета", "Курсы валют", "Настройки", "Панель", "Карусель", "Веб", "Поиск", "Вкладки"]
    btns = [_btn(n, y=200 + 48 * i) for i, n in enumerate(names)]
    home = ScreenNode(
        screen_id="home",
        name="Testbed",
        elements=[_heading("Testbed"), *btns],
        interactive_elements=list(btns),
        app_label="Testbed",
    )
    sliding_back = _btn("Testbed", y=62, x=20, test_id="BackButton")
    mid_pop = ScreenNode(
        screen_id="mid",
        name="Профиль",
        elements=[_heading("Профиль"), sliding_back, *btns],
        interactive_elements=[sliding_back, *btns],
        app_label="Testbed",
    )

    assert is_variant(home, mid_pop)


def test_priors_rank_toolbar_above_links_and_links_above_back():
    art = _article("croc", "Crocodylia", "Back", ["Reptile", "Alligator"])
    priors = structural_priors(art)

    toc = next(el for el in art.interactive_elements if el.label == "Table of contents")
    lnk = next(el for el in art.interactive_elements if el.label == "Reptile")
    bck = next(el for el in art.interactive_elements if el.label == "Back")
    assert priors[action_id_for(toc)] == 1.0
    assert priors[action_id_for(lnk)] == LINK_PRIOR_WEIGHT == 0.5
    assert priors[action_id_for(bck)] == BACK_PRIOR_WEIGHT == 0.1


def test_k_sampling_closes_remaining_links_after_three_known_landings(tmp_path):
    engine = _popup_engine(tmp_path, _PopupController())
    links = [f"Link {i}" for i in range(8)]
    art = _article("art", "Crocodylia", "Back", links)
    engine.graph.add_node(art)
    engine._register_screen_with_puct(art)

    link_els = [el for el in art.interactive_elements if el.element_type == "Link"]
    for el in link_els[:EQUIVALENCE_SAMPLE_K]:
        engine._record_self_loop(el, ActionType.TAP, screen_id="art")
        engine._note_collection_sample(el, "art", "art", is_new=False)

    assert engine.graph.equivalent_count == 8 - EQUIVALENCE_SAMPLE_K
    remaining = {el.label for el in engine.graph.get_unexplored_actions("art")}
    assert "Table of contents" in remaining
    assert "Back" in remaining
    assert not any(lbl.startswith("Link ") for lbl in remaining)


def test_k_sampling_leaves_small_screens_and_new_discoveries_alone(tmp_path):
    engine = _popup_engine(tmp_path, _PopupController())
    # Only 5 buttons (< MIN_COLLECTION_ITEMS=10): never pruned even on self-loops.
    small_btns = [_btn(f"Setting {i}", y=200 + 50 * i) for i in range(5)]
    small = ScreenNode(screen_id="settings", name="Settings", elements=small_btns, interactive_elements=small_btns)
    engine.graph.add_node(small)
    for el in small_btns[:3]:
        engine._record_self_loop(el, ActionType.TAP, screen_id="settings")
        engine._note_collection_sample(el, "settings", "settings", is_new=False)
    assert engine.graph.equivalent_count == 0
    assert len(engine.graph.get_unexplored_actions("settings")) == 2

    # 12 body buttons where each opens a NEW screen: streak resets, nothing pruned.
    big_btns = [_btn(f"Section {i}", y=200 + 40 * i) for i in range(12)]
    menu = ScreenNode(screen_id="menu", name="Menu", elements=big_btns, interactive_elements=big_btns)
    engine.graph.add_node(menu)
    for i, el in enumerate(big_btns[:4]):
        target = ScreenNode(screen_id=f"sec_{i}", name=f"Sec {i}")
        is_new = engine.graph.add_node(target)
        engine._record_self_loop(el, ActionType.TAP, screen_id="menu")
        engine._note_collection_sample(el, "menu", target.screen_id, is_new=is_new)
    assert engine.graph.equivalent_count == 0



def test_k_sampling_closes_list_rows_opening_same_detail_template_not_dead_banners(tmp_path):
    engine = _popup_engine(tmp_path, _PopupController())
    rows = [_btn(f"Product {i}", y=180 + 48 * i) for i in range(12)]
    catalog = ScreenNode(screen_id="catalog", name="Catalog", elements=rows, interactive_elements=rows)
    detail = ScreenNode(screen_id="product_detail", name="Product")
    engine.graph.add_node(catalog)
    engine.graph.add_node(detail)
    engine._register_screen_with_puct(catalog)

    # Dead/self-looping banners do NOT wipe out buttons below them (aweassist run 1).
    for el in rows[:3]:
        engine._record_self_loop(el, ActionType.TAP, screen_id="catalog")
        engine._note_collection_sample(el, "catalog", "catalog", is_new=False)
    assert engine.graph.equivalent_count == 0

    # Three rows opening the same already-known detail template close the rest.
    for el in rows[3 : 3 + EQUIVALENCE_SAMPLE_K]:
        engine._record_self_loop(el, ActionType.TAP, screen_id="catalog")
        engine._note_collection_sample(el, "catalog", "product_detail", is_new=False)
    assert engine.graph.equivalent_count == 12 - 3 - EQUIVALENCE_SAMPLE_K
    assert engine.graph.get_unexplored_actions("catalog") == []
