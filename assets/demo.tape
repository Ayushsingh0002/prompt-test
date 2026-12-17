# Charmbracelet VHS tape for prompt-test end-to-end demo
# Re-render with: vhs assets/demo.tape

Output assets/demo.gif

Set Shell "bash"
Set FontFamily "DejaVu Sans Mono"
Set FontSize 14
Set Width 1080
Set Height 680
Set Padding 24
Set Framerate 24
Set TypingSpeed 45ms
Set Theme "TokyoNight"

Hide
Type "export DEMO_DIR=$(mktemp -d) && cd \"$DEMO_DIR\""
Enter
Type "export PS1='$ '"
Enter
Type "clear"
Enter
Show

# 1. Scaffold a new prompt-test project
Type "prompt-test init"
Enter
Sleep 2s

Hide
Type "cat <<'EOF' > tests/conftest.py"
Enter
Type "import json, pytest"
Enter
Type "from prompt_test.providers.mock import MockProvider"
Enter
Type "@pytest.fixture(scope='session')"
Enter
Type "def prompt_provider():"
Enter
Type "    return MockProvider(responses={"
Enter
Type "        'Classify: I was charged twice.': json.dumps({'category': 'billing', 'confidence': 0.96}),"
Enter
Type "        'Classify: I was charged twice. (v2)': json.dumps({'category': 'general', 'confidence': 0.42}),"
Enter
Type "        'Summarize refund policy': 'Full refund within 30 days of purchase.',"
Enter
Type "    })"
Enter
Type "EOF"
Enter
Type "cat <<'EOF' > tests/test_prompts.py"
Enter
Type "from prompt_test import PromptRunner, assertions"
Enter
Type "def test_support_classifier(prompt_runner: PromptRunner) -> None:"
Enter
Type "    res = prompt_runner.run('Classify: I was charged twice.')"
Enter
Type "    res.assert_all([assertions.contains('billing'), assertions.json_schema({'type': 'object', 'required': ['category', 'confidence']})])"
Enter
Type "def test_refund_policy(prompt_runner: PromptRunner) -> None:"
Enter
Type "    res = prompt_runner.run('Summarize refund policy')"
Enter
Type "    res.assert_contains('30 days')"
Enter
Type "EOF"
Enter
Show

# 2. Run baseline prompt regression suite (all green)
Type "prompt-test run --report-json baseline.json -- -q -W ignore"
Enter
Sleep 3s

# 3. Introduce a prompt regression
Type "sed -i 's/charged twice\\./charged twice. (v2)/' tests/test_prompts.py"
Enter
Sleep 1s

# 4. Re-run suite — regression caught (unchanged prompt served from SQLite cache!)
Type "prompt-test run -- -q -W ignore"
Enter
Sleep 3s

# 5. Diff against baseline with CI regression gate
Type "prompt-test diff --baseline baseline.json --fail-on-regression"
Enter
Sleep 4s

Hide
Type "cd / && rm -rf \"$DEMO_DIR\""
Enter
Show
