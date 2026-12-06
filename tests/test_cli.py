from motorsound.cli import main


def test_cli_train_and_score(synth_root, tmp_path, capsys):
    normal = synth_root / "motor" / "id_00" / "normal"
    abnormal = synth_root / "motor" / "id_00" / "abnormal"
    model = tmp_path / "m.npz"
    main(["train", str(normal), "--out", str(model)])
    assert model.exists()
    main(["score", str(abnormal), "--model", str(model), "--csv", str(tmp_path / "out.csv")])
    out = capsys.readouterr().out
    assert "FAULT" in out
    assert (tmp_path / "out.csv").read_text().startswith("file,time_s")
