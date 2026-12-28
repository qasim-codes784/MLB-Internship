@echo off
setlocal
cd /d "%~dp0" || goto failed
if not exist "app.py" goto missing
if not exist "requirements.txt" goto missing
set "CONDAEXE=%USERPROFILE%\miniconda3\Scripts\conda.exe"
if not exist "%CONDAEXE%" (
  echo Miniconda was not found at "%CONDAEXE%". See README.md for manual setup.
  goto failed
)
set "ENVPATH=%USERPROFILE%\.conda\envs\day17-ocr-py312"
if not exist "%ENVPATH%\python.exe" (
  echo Creating the Day 17 Python environment...
  "%CONDAEXE%" create --prefix "%ENVPATH%" python=3.12 pip -y
  if errorlevel 1 goto failed
)
echo Checking project packages...
"%CONDAEXE%" run --no-capture-output --prefix "%ENVPATH%" python -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo Starting Document Reader. Keep this window open.
"%CONDAEXE%" run --no-capture-output --prefix "%ENVPATH%" python -m streamlit run app.py
if errorlevel 1 goto failed
exit /b 0
:missing
echo Extract the entire ZIP first. Keep this launcher beside app.py and requirements.txt.
:failed
echo Please check the message above.
pause
exit /b 1
