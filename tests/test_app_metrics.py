"""Check how the dashboard displays observed and simulated effects."""

from streamlit.testing.v1 import AppTest


def _render_results():
    from app import show_results

    show_results(
        {
            "method": "arima",
            "effect": -10.0,
            "effect_pct": -10.0,
            "ci_lower": -12.0,
            "ci_upper": -8.0,
            "p_value": 0.01,
            "significant": True,
            "direction": "decrease",
            "n_pre": 2,
            "n_post": 2,
            "intervention_idx": 2,
            "dates": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
            "observed": [100.0, 100.0, 90.0, 90.0],
            "counterfactual": [100.0] * 4,
        },
        "cost",
    )


def test_effect_colors_follow_metric_preference():
    app = AppTest.from_function(_render_results, default_timeout=30).run()
    assert not app.exception

    def effects():
        return {
            card.label: (card.delta, card.proto.MetricColor.Name(card.color))
            for card in app.metric
            if card.label in ("Effect Size", "Adjusted Effect")
        }

    assert effects() == {"Effect Size": ("-10.0%", "GRAY"), "Adjusted Effect": ("-10.0%", "GRAY")}

    # Keep the actual decrease, but simulate an increase against a lower baseline.
    app.slider(key="whatif_level").set_value(-20)
    app.sidebar.selectbox(key="effect_direction_cost").select("Lower is better").run()
    assert not app.exception
    assert effects() == {"Effect Size": ("-10.0%", "GREEN"), "Adjusted Effect": ("+12.5%", "RED")}

    app.sidebar.selectbox(key="effect_direction_cost").select("Higher is better").run()
    assert not app.exception
    assert effects() == {"Effect Size": ("-10.0%", "RED"), "Adjusted Effect": ("+12.5%", "GREEN")}
