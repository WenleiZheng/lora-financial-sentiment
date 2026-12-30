import torch

import check_overlap
import common
import evaluate_chat


class FakeTok:
    """Maps each label word to a distinct id; anything else to a shared id."""
    padding_side = "right"
    ids = {" bearish": [11, 1], " bullish": [12, 1], " neutral": [13, 1]}

    def encode(self, text, add_special_tokens=False):
        return self.ids[text]

    def __call__(self, prompts, **kw):
        n = len(prompts)
        return _Enc(torch.zeros(n, 3, dtype=torch.long))


class _Enc(dict):
    def __init__(self, ids):
        super().__init__(input_ids=ids)
        self.ids = ids

    def to(self, device):
        return self


class FakeModel(torch.nn.Module):
    """Always puts the largest logit on the class given by `winner`, per call order."""
    device = "cpu"

    def __init__(self, winners):
        super().__init__()
        self.winners = list(winners)
        self.p = torch.nn.Parameter(torch.zeros(1))

    def forward(self, input_ids, logits_to_keep=1):
        n = input_ids.shape[0]
        out = torch.zeros(n, 1, 20)
        for i in range(n):
            out[i, -1, [11, 12, 13][self.winners.pop(0)]] = 5.0
        return type("Out", (), {"logits": out})


def test_prompt_formats():
    p = common.prompt("Stocks fall")
    assert p.endswith("Tweet: Stocks fall\nSentiment:")
    assert common.INSTRUCTION in p
    shots = [{"text": "a", "label": 0}, {"text": "b", "label": 2}]
    fs = common.few_shot_prompt("q", shots)
    assert "Tweet: a\nSentiment: bearish" in fs and "Tweet: b\nSentiment: neutral" in fs
    assert fs.endswith("Tweet: q\nSentiment:")


def test_balanced_shots_has_k_per_class_and_is_deterministic():
    train = {"label": [0, 1, 2] * 20, "text": [f"t{i}" for i in range(60)]}

    class DS(dict):
        def __getitem__(self, k):
            return super().__getitem__(k) if isinstance(k, str) else {"text": train["text"][k], "label": train["label"][k]}

    ds = DS(train)
    a, b = common.balanced_shots(ds, 2, seed=1), common.balanced_shots(ds, 2, seed=1)
    assert a == b
    assert sorted(s["label"] for s in a) == [0, 0, 1, 1, 2, 2]


def test_label_token_ids_distinct():
    assert common.label_token_ids(FakeTok()) == [11, 12, 13]


def test_score_labels_picks_argmax_over_the_three_label_words():
    winners = [2, 0, 1, 1, 2]
    preds = common.score_labels(FakeModel(winners), FakeTok(), ["x"] * 5, batch_size=2)
    assert preds == [2, 0, 1, 1, 2]


def test_metrics_values():
    y = [0, 0, 1, 1, 2, 2]
    p = [0, 1, 1, 1, 2, 0]
    m = common.metrics(y, p)
    assert m["accuracy"] == round(4 / 6, 4)
    assert m["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert m["n"] == 6 and set(m["per_class_f1"]) == set(common.LABELS)


def test_overlap_ignores_links_case_and_spacing():
    assert check_overlap.overlap(["Stocks  fall https://t.co/a"], ["stocks fall https://t.co/b", "Stocks rise"]) == 1


def test_chat_messages_alternate_and_end_with_the_tweet():
    messages = evaluate_chat.chat_messages("q", [{"text": "a", "label": 0}])
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[1]["content"] == "bearish" and messages[-1]["content"].endswith("Tweet: q")
