"""Selected-arm labels must agree with the data passed to the figure builder."""
import pandas as pd
import pytest


@pytest.mark.parametrize("arm, legacy", [("sonnet46_nothink", True),
                                          ("sonnet_full37", False)])
def test_sonnet_instrument_label_follows_the_selected_arm(arm, legacy, monkeypatch):
    from floodllm.figures import cross_model_3way as figure
    expected = "Claude Sonnet 4.6" + ("\n(legacy 24-item arm)" if legacy else "")
    assert figure.comparison_legend(arm)[2].get_label() == expected
    titles = []
    monkeypatch.setattr(figure, "compute_structure_runs", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(figure, "_save",
                        lambda fig, *a, **k: titles.extend(ax.get_title() for ax in fig.axes))
    figure.fig_structure(sonnet=arm)
    assert titles[1] == expected
