import subprocess
import sys


def test_cli_help_is_available_without_provider_configuration():
    result = subprocess.run([sys.executable, '-m', 'xihevideo_causal_qa.app', '--help'],
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert '--config-file' in result.stdout
    assert 'serve' in result.stdout and 'check' in result.stdout


def test_cli_defaults_to_loopback_and_accepts_multiple_config_files():
    from xihevideo_causal_qa.app.__main__ import parser
    arguments = parser().parse_args(['serve', '--config-file', 'first.env', '--config-file', 'second.env'])
    assert arguments.host is None
    assert arguments.config_file == ['first.env', 'second.env']
