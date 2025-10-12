@echo off
echo Building DEIMv2.NET...
dotnet build --configuration Release

echo.
echo Running example with your model...
REM 优先使用环境变量 DEIM_MODEL_PATH / DEIM_IMAGE_PATH，否则使用默认相对路径
set MODEL_PATH=%DEIM_MODEL_PATH%
if "%MODEL_PATH%"=="" set MODEL_PATH=%~dp0models\best_stg2.onnx
set IMAGE_PATH=%DEIM_IMAGE_PATH%
if "%IMAGE_PATH%"=="" set IMAGE_PATH=%~dp0samples\sample.jpg

if not exist "%MODEL_PATH%" (
	echo [WARN] Model file not found: %MODEL_PATH%
	echo Please place your model at models\best_stg2.onnx or set DEIM_MODEL_PATH.
	goto :end
)
if not exist "%IMAGE_PATH%" (
	echo [WARN] Image file not found: %IMAGE_PATH%
	echo Please place sample image at samples\sample.jpg or set DEIM_IMAGE_PATH.
	goto :end
)

dotnet run --project DEIMv2.NET -- --onnx "%MODEL_PATH%" --input "%IMAGE_PATH%" --runs 5 --output "result_dotnet.jpg"

echo.
echo Done! Check result_dotnet.jpg for the output.
:end
pause