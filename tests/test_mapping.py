import numpy as np

import delphimeet as dm

STATEMENTS = {
    "A1": "Il piano d'azione scritto va consegnato alla scuola.",
    "A2": "Il piano va aggiornato a ogni visita di controllo.",
    "B1": "La scuola tiene un broncodilatatore di emergenza.",
}
CODES = list(STATEMENTS)


def seg(t, text, d=5):
    return {"start": float(t), "end": float(t + d), "text": text}


def test_explicit_reference_codes_and_ordinals():
    assert dm.explicit_reference("passiamo ad A2 adesso", CODES) == "A2"
    assert dm.explicit_reference("finito A1, ora B1", CODES) == "B1"
    assert dm.explicit_reference("il terzo statement è il più discusso", CODES) == "B1"
    assert dm.explicit_reference("now the second statement", CODES) == "A2"
    assert dm.explicit_reference("statement numero 1", CODES) == "A1"
    assert dm.explicit_reference("A12 non esiste e nemmeno il decimo statement", CODES) is None


def test_build_turns_splits_on_gap_length_and_reference():
    segs = [seg(0, "a"), seg(6, "b"), seg(60, "c"), seg(66, "ora A2"), seg(72, "d")]
    turns = dm.build_turns(segs, gap_s=30, codes=CODES)
    assert [t["text"] for t in turns] == ["a b", "c", "ora A2 d"]
    long = [seg(i * 10, "x") for i in range(20)]
    assert len(dm.build_turns(long, gap_s=30, max_s=60)) == 4


def test_anchor_propagation_and_unassigned_intro():
    turns = [
        seg(0, "buongiorno a tutti e benvenuti"),
        seg(100, "passiamo ad A2"),
        seg(200, "aggiornare il piano ogni volta non è realistico"),
        seg(300, "a proposito, il broncodilatatore di emergenza tenuto a scuola"),
    ]
    m = dm.map_discussion(turns, STATEMENTS)
    assert [t["how"] for t in m] == ["unassigned", "explicit", "anchor", "anchor"]
    assert [t["statement"] for t in m] == [None, "A2", "A2", "A2"]
    assert "statement" not in turns[0]  # input untouched

    m = dm.map_discussion(turns, STATEMENTS, override_margin=0.15)
    assert (m[3]["statement"], m[3]["how"]) == ("B1", "semantic-override")


def test_semantic_fallback_without_anchors():
    turns = [seg(0, "il broncodilatatore di emergenza a scuola"), seg(60, "buongiorno")]
    m = dm.map_discussion(turns, STATEMENTS, min_similarity=0.1)
    assert [(t["statement"], t["how"]) for t in m] == [("B1", "semantic"), (None, "unassigned")]


def test_custom_embedder_is_used():
    calls = []

    def embed(texts):
        calls.append(len(texts))
        return np.eye(len(texts), 3)

    dm.map_discussion([seg(0, "x")], STATEMENTS, embed=embed)
    assert calls == [1, 3]


def test_excerpts_budget_and_order():
    mapped = [
        {
            "source": "r",
            "start": 50,
            "end": 55,
            "text": "y" * 80,
            "statement": "A2",
            "how": "anchor",
            "similarity": 0.9,
        },
        {
            "source": "r",
            "start": 10,
            "end": 15,
            "text": "x" * 80,
            "statement": "A2",
            "how": "explicit",
            "similarity": 0.1,
        },
        {
            "source": "r",
            "start": 90,
            "end": 95,
            "text": "z",
            "statement": "B1",
            "how": "anchor",
            "similarity": 1,
        },
    ]
    ex = dm.excerpts_for(mapped, "A2", max_chars=100)
    assert [e["start"] for e in ex] == [10, 50]  # explicit kept first, output in time order
    assert sum(len(e["text"]) for e in ex) == 100
