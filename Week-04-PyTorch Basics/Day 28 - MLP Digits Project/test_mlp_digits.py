import torch

from mlp_digits import MLP, evaluate, get_data, set_seed, train


def test_data_shapes_and_no_overlap():
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = get_data()
    assert X_tr.shape[1] == 64 and X_tr.dtype == torch.float32
    assert 0.0 <= X_tr.min() and X_tr.max() <= 1.0
    assert len(y_tr) + len(y_val) + len(y_te) == 1797
    assert set(y_tr.tolist()) == set(range(10))      # every digit is in training


def test_model_output_shape():
    model = MLP(dropout=0.3, batchnorm=True)
    model.eval()
    assert model(torch.rand(5, 64)).shape == (5, 10)


def test_training_beats_chance_quickly():
    set_seed(0)
    train_data, val_data, _ = get_data()
    model, hist = train(MLP(hidden=64), train_data, val_data, epochs=10)
    _, acc = evaluate(model, *val_data)
    assert acc > 0.8                                  # chance is 0.1
    assert hist["train_loss"][-1] < hist["train_loss"][0]


def test_early_stopping_stops_and_keeps_best():
    set_seed(0)
    train_data, val_data, _ = get_data()
    model, hist = train(MLP(hidden=64), train_data, val_data, epochs=500, patience=5)
    assert len(hist["val_loss"]) < 500
    best_loss, _ = evaluate(model, *val_data)
    assert abs(best_loss - min(hist["val_loss"])) < 1e-5
