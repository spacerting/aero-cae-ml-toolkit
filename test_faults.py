from cae_ml import fault_detection as fd


def test_detector_flags_faults_and_diagnoser_separates_classes():
    train = fd.make_dataset(80, seed=0)
    test = fd.make_dataset(30, seed=1)
    det = fd.FaultDetector("isolation_forest").fit(train[train.label == "healthy"].drop(columns="label"))
    res = fd.evaluate_detector(det, test)["alarm_rate"]
    assert res["bearing"] > 0.95 and res["looseness"] > 0.95 and res["imbalance"] > 0.8
    assert res["healthy (false alarms)"] < 0.25
    _, acc, cm = fd.train_diagnoser(train, test)
    assert acc > 0.95 and cm.shape == (4, 4)


def test_autoencoder_runs_and_scores_faults_higher():
    train = fd.make_dataset(60, seed=3)
    test = fd.make_dataset(20, seed=4)
    det = fd.FaultDetector("autoencoder").fit(train[train.label == "healthy"].drop(columns="label"))
    s = det.score(test.drop(columns="label"))
    assert s[test.label == "bearing"].mean() > 3 * s[test.label == "healthy"].mean()
