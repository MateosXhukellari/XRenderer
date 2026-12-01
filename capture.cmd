@echo off
rem Short way to start a capture session: .\capture [slug] [-Game ...] [-Note ...]
rem See scripts\capture.ps1 for the options.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\capture.ps1" %*
