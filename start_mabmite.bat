@echo off
chcp 65001 >nul
cd /d "%~dp0"
title mabmite_v32.1

set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)

if not defined PY (
    echo [Ошибка] Python не найден на этом компьютере.
    echo Установи Python 3 с официального сайта и отметь галочку "Add Python to PATH".
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Создаю отдельное окружение .venv для mabmite_v32.1...
    %PY% -m venv .venv
    if errorlevel 1 (
        echo Не удалось создать .venv, пробую запускать через системный Python...
        set "RUN_PY=%PY%"
    ) else (
        set "RUN_PY=.venv\Scripts\python.exe"
    )
) else (
    set "RUN_PY=.venv\Scripts\python.exe"
)

%RUN_PY% -c "import torch" >nul 2>nul
if errorlevel 1 (
    echo Устанавливаю PyTorch (нужен интернет только на первый запуск)...
    %RUN_PY% -m pip install --upgrade pip
    %RUN_PY% -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [Ошибка] Не удалось установить PyTorch. Проверь интернет и повтори запуск.
        pause
        exit /b 1
    )
)

%RUN_PY% mabmite_1b.py
pause