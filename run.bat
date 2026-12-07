@echo off
REM One-command launcher for Windows.
REM   run.bat                          webcam demo (downloads the model on first run)
REM   run.bat video <file.mp4> [out]   annotate a video, saves to output.mp4 by default
REM   run.bat images <img1> [img2...]  annotate images, saves to results\
setlocal
cd /d "%~dp0"

if not exist .venv (
  echo ^>^> Creating virtual environment in .venv
  python -m venv .venv || goto :error
)
call .venv\Scripts\activate.bat
if not exist .venv\.installed (
  echo ^>^> Installing requirements ^(first run only^)
  python -m pip install --upgrade pip
  pip install torch torchvision opencv-python numpy || goto :error
  type nul > .venv\.installed
)
python scripts\download_model.py || goto :error

if "%~1"=="" goto :webcam
if /i "%~1"=="webcam" goto :webcam
if /i "%~1"=="video"  goto :video
if /i "%~1"=="images" goto :images
echo Usage: run.bat [webcam ^| video ^<file.mp4^> [out.mp4] ^| images ^<img1^> [img2 ...]]
goto :eof

:webcam
python scripts\demo.py --video 0
goto :eof

:video
if "%~2"=="" ( echo Usage: run.bat video ^<file.mp4^> [out.mp4] & goto :eof )
set OUT=%~3
if "%OUT%"=="" set OUT=output.mp4
python scripts\demo.py --video "%~2" --save-video "%OUT%"
goto :eof

:images
shift
python scripts\demo.py --images %1 %2 %3 %4 %5 %6 %7 %8 %9 --output-dir results
goto :eof

:error
echo Something went wrong. See the messages above.
exit /b 1
