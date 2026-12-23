# Application Configuration


Note: Any changes to default configuration should be done with appropriate care and pay attention to the instructions for those configurations.

Transcribe is customizable in many different ways. A number of configuration options are specified in `parameters.yaml` file.

We wish that it is very easy to
- Override default configuration
- Return to default settings


## Override Default Config
To alter any default configuration specified in `parameters.yaml` file make the same section, element in `override.yaml`.

`override.yaml` has your own settings and API keys. The program shows where it is when it starts:
- If you run the code: `%APPDATA%\viveku\Transcribe\override.yaml`. You can paste this path into the Windows Explorer. The file is created at the first start, and it is not part of the repository.
- If you use a Windows package: next to `transcribe.exe`.

### Update from version 1.0.0

This is only for people who run the code. Until version 1.0.0, it used `app\transcribe\override.yaml`. If you have settings in that file, `git pull` stops with the message that your local changes would be overwritten. Your settings are safe. Move them in PowerShell, in the folder of the repository, and then update:

```powershell
move app\transcribe\override.yaml $env:APPDATA\viveku\Transcribe\override.yaml
git checkout -- app
git pull
```

If `move` says that the file exists already, your settings are there, and you only need the other two commands.

E.g.

Default Log file name is `logs/Transcribe.log`. This is specified in `parameters.yaml` as 

```yaml
General:
  log_file: 'logs/Transcribe.log'
```

To change it to a different filename create a similar section in override.yaml file

```yaml
General:
  log_file: 'CustomLogFileName.log'
```

Details of specific elements are available in `parameters.yaml` file itself.

Realtime transcription has its own `OpenAIRealtime` section so response-LLM settings and streaming STT settings remain independent. It reuses only `OpenAI.api_key`:

```yaml
OpenAIRealtime:
  model: 'gpt-live-transcribe'
  delay: 'low'
  reconnect_attempts: 3
```

See [OpenAI Realtime transcription](./OpenAIRealtime.md) for all supported values and operational behavior.

## Revert to Default Config
Remove all contents of `override.yaml` file to revert the application to Default config.
