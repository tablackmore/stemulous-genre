from scripts.package_release import verify_release, REQUIRED, ATTRIBUTION, missing_attribution

def test_run_manifest_is_required(tmp_path):
    assert "run_manifest.json" in REQUIRED
    for name in REQUIRED:
        if name != "run_manifest.json":
            (tmp_path / name).write_text("x")
    ok, missing = verify_release(tmp_path)
    assert not ok and "run_manifest.json" in missing


def test_missing_attribution_needs_both_files(tmp_path):
    assert set(ATTRIBUTION) <= set(REQUIRED)
    assert missing_attribution(tmp_path) == ["NOTICE", "license_manifest.csv"]
    (tmp_path / "NOTICE").write_text("x")              # a NOTICE alone is not enough
    assert missing_attribution(tmp_path) == ["license_manifest.csv"]
    (tmp_path / "license_manifest.csv").write_text("x")
    assert missing_attribution(tmp_path) == []
