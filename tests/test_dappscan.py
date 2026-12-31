from pathlib import Path

from slatriage.retrain.dappscan import (
    alert_in_file,
    label_alert,
    oz_candidates,
    parse_swc_lines,
    pragma_allows_snap,
    remap_arg,
    swc_family,
)


def test_swc_family_map():
    assert swc_family("SWC-107-Reentrancy") == "R"
    assert swc_family("SWC-105-Unprotected Ether Withdrawal") == "A"
    assert swc_family("SWC-104-Unchecked Call Return Value") == "C"
    assert swc_family("SWC-101-Integer Overflow and Underflow") is None


def test_parse_swc_lines():
    assert parse_swc_lines("L42") == ([42], False)
    assert parse_swc_lines("L10 - L12") == ([10, 11, 12], False)
    assert parse_swc_lines("L5,all contract") == ([], True)
    assert parse_swc_lines("L1 - L200") == ([], True)


def test_label_keep_drop_unknown():
    findings = [{"family": "R", "lines": [40], "file_level": False}]
    assert label_alert({"lines": [38]}, findings, "R") == "keep"
    assert label_alert({"lines": [10]}, findings, "R") == "drop"
    assert label_alert({"lines": []}, findings, "R") == "unknown"
    wide = [{"family": "R", "lines": [], "file_level": True}]
    assert label_alert({"lines": [8]}, wide, "R") == "unknown"


def test_alert_in_file_skips_library(tmp_path):
    project = tmp_path / "proj"
    sol = project / "contracts" / "GoodGhosting.sol"
    sol.parent.mkdir(parents=True)
    sol.write_text("pragma solidity 0.6.11;\n", encoding="utf-8")
    assert alert_in_file({"source": "contracts/GoodGhosting.sol"}, sol, project)
    assert not alert_in_file({"source": "C:/dappscan_libs/oz-v3.4.2/contracts/utils/Pausable.sol"}, sol, project)


def test_exact_pragma_does_not_snap(tmp_path):
    exact = tmp_path / "Exact.sol"
    loose = tmp_path / "Loose.sol"
    exact.write_text("pragma solidity 0.6.11;\n", encoding="utf-8")
    loose.write_text("pragma solidity ^0.6.11;\n", encoding="utf-8")
    assert pragma_allows_snap(exact) is False
    assert pragma_allows_snap(loose) is True


def test_oz_remap_prefers_v3_for_06(tmp_path):
    root = tmp_path
    for name in ("oz-v2.5.1", "oz-v3.4.2", "oz-v4.9.6"):
        (root / name / "contracts").mkdir(parents=True)
    got = oz_candidates("0.6.11", root)
    assert got[0].name == "oz-v3.4.2"
    text = remap_arg(got[0])
    assert "@openzeppelin/contracts=" in text
    assert "oz-v3.4.2/contracts" in text.replace("\\", "/")
