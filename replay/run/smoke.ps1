# CPU-only smoke test against a local Ollama server (see replay/run/run.py for the options)
$env:PYTHONUTF8 = '1'
$tasks = @(
  '[mobile_data_issue]airplane_mode_on|user_abroad_roaming_enabled_off[PERSONA:None]',
  '[mobile_data_issue]data_mode_off|data_usage_exceeded[PERSONA:None]'
)
local\tau2-env\Scripts\python -m replay.run.run --base-url http://127.0.0.1:11555/v1 --model qwen2.5-cpu `
  --tasks $tasks --workers 2 --max-steps 30 --fork-arms null,plan --plan-role user --out replay\run\out\smoke
