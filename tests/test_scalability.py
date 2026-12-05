"""Scalability for 10k–100k step runs: edge indices, signature cache, and
incremental JSONL checkpointing with crash recovery (PER-905).
"""

from __future__ import annotations

from explorer.analyzer import is_variant
from explorer.models import (
    ActionDetail,
    ActionType,
    AppGraph,
    ElementKind,
    ElementSnapshot,
    GraphEdge,
    ScreenNode,
    WRITTEN_OFF_NOTE,
)
from explorer.navigator import add_replay_edge


def _btn(label: str, y: int = 200) -> ElementSnapshot:
    return ElementSnapshot(
        kind=ElementKind.BUTTON,
        element_type="Button",
        label=label,
        test_id=label,
        frame={"x": 20, "y": y, "width": 120, "height": 44},
    )


def _edge(src: str, dst: str, label: str = "Go", y: int = 200, notes: str = "") -> GraphEdge:
    return GraphEdge(
        source_screen_id=src,
        target_screen_id=dst,
        action=ActionDetail(
            action_type=ActionType.TAP,
            target_label=label,
            target_test_id=label,
            target_frame={"x": 20, "y": y, "width": 120, "height": 44},
        ),
        notes=notes,
    )


def test_edge_indices_stay_consistent_across_add_and_list_replacement():
    g = AppGraph(app_bundle_id="com.example.app")
    a = ScreenNode(screen_id="a", name="A", interactive_elements=[_btn("Go"), _btn("Stay", 260)])
    b = ScreenNode(screen_id="b", name="B", interactive_elements=[_btn("Next")])
    c = ScreenNode(screen_id="c", name="C")
    for n in (a, b, c):
        g.add_node(n)

    g.add_edge(_edge("a", "b", "Go"))
    g.add_edge(_edge("a", "a", "Stay", y=260, notes=WRITTEN_OFF_NOTE))
    assert g.get_unexplored_actions("a") == []
    assert [e.target_screen_id for e in g.find_path("a", "b")] == ["b"]
    assert g.find_path("a", "c") is None

    # Direct replacement of g.edges (as in _undo_streak_write_offs) invalidates index.
    g.edges = [e for e in g.edges if e.notes != WRITTEN_OFF_NOTE]
    assert [el.label for el in g.get_unexplored_actions("a")] == ["Stay"]

    assert add_replay_edge(g, "b", _edge("b", "c", "Next").action, "c")
    assert [e.target_screen_id for e in g.find_path("a", "c")] == ["b", "c"]
    assert g.reachable_from({"a"}) == {"a", "b", "c"}


def test_node_signature_cache_tracks_mutations():
    btns = [_btn(lbl, 180 + 40 * i) for i, lbl in enumerate(("Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta"))]
    a = ScreenNode(screen_id="a", name="Feed", elements=list(btns), interactive_elements=list(btns), app_label="App")
    b = ScreenNode(screen_id="b", name="Other", elements=list(btns[:2]), interactive_elements=list(btns[:2]), app_label="App")

    assert not is_variant(a, b)
    # Mutating b's name and interactive_elements invalidates the cached signature.
    b.name = "Feed"
    b.interactive_elements.extend(btns[2:])
    assert is_variant(a, b)


def test_incremental_checkpoint_journal_recovers_after_crash(tmp_path):
    ckpt = tmp_path / "checkpoint.json"
    journal = tmp_path / "checkpoint.jsonl"

    g = AppGraph(app_bundle_id="com.example.app")
    n0 = ScreenNode(screen_id="s0", name="Home", interactive_elements=[_btn("Open")])
    g.add_node(n0)
    g.launch_screens.append("s0")
    g.checkpoint(ckpt, force_snapshot=True)

    assert ckpt.exists() and not journal.exists()
    snap_mtime = ckpt.stat().st_mtime_ns

    # 5 incremental steps write only to checkpoint.jsonl.
    for i in range(1, 6):
        ni = ScreenNode(screen_id=f"s{i}", name=f"Screen {i}", interactive_elements=[_btn(f"Btn {i}")])
        g.add_node(ni)
        n0.visit_count += 1
        g.add_edge(_edge(f"s{i-1}", f"s{i}", f"Btn {i}"))
        g.checkpoint(ckpt, snapshot_every=25)

    assert journal.exists()
    assert ckpt.stat().st_mtime_ns == snap_mtime  # snapshot was not rewritten

    # Simulate a truncated line left by SIGKILL mid-append.
    with journal.open("a", encoding="utf-8") as fh:
        fh.write('{"op":"edge","edge":{"broken')

    recovered = AppGraph.load(ckpt)
    assert set(recovered.nodes.keys()) == {f"s{i}" for i in range(6)}
    assert len(recovered.edges) == 5
    assert recovered.nodes["s0"].visit_count == 5
    assert [e.target_screen_id for e in recovered.find_path("s0", "s5")] == ["s1", "s2", "s3", "s4", "s5"]

    # Finalizing flushes a clean snapshot and removes the journal.
    g.checkpoint(ckpt, force_snapshot=True)
    assert not journal.exists()
    final = AppGraph.load(ckpt)
    assert len(final.nodes) == 6 and len(final.edges) == 5
