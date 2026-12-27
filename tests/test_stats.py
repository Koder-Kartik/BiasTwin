from biastwin.stats import bootstrap_mean_ci, mcnemar_exact


def test_mcnemar_one_sided_extreme_is_small():
    result = mcnemar_exact(8, 0)
    assert result["n_discordant"] == 8
    assert result["p_value"] < 0.01


def test_bootstrap_contains_a_constant():
    interval = bootstrap_mean_ci([1, 1, 1, 1], n_boot=100, seed=0)
    assert interval["estimate"] == 1
    assert interval["low"] == 1
    assert interval["high"] == 1
