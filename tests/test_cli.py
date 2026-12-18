import pytest

from dentab.cli import build_parser, main


def test_cli_lists_all_commands():
    commands = build_parser()._subparsers._group_actions[0].choices
    for name in (
        "tsr",
        "tqa",
        "oracle-tqa",
        "robustness",
        "router",
        "eval-tsr",
        "eval-tqa",
        "validate",
        "check-release",
    ):
        assert name in commands


def test_cli_validate(tmp_path, capsys):
    csv = tmp_path / "a.csv"
    csv.write_text(
        'filename,html\nt.png,"<table><thead><tr><td>A</td></tr></thead><tbody><tr><td>1</td></tr></tbody></table>"\n'
    )
    with pytest.raises(SystemExit) as exit_info:
        main(["validate", str(csv)])
    assert exit_info.value.code == 0
    assert "1/1 annotations valid" in capsys.readouterr().out
