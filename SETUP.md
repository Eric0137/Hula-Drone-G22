# Setup Guide: Hula-Drone-G22

These steps are for **Windows** with **VS Code**. Run commands in the VS Code terminal (PowerShell).

## 1. Install the tools

| Tool | Get it from |
|---|---|
| Git | https://git-scm.com/downloads |
| VS Code | https://code.visualstudio.com |
| Python 3.12, 64-bit (tick **Add python.exe to PATH**) | https://www.python.org/downloads/ |
| MSYS2 (C++ compiler) | https://www.msys2.org |

In VS Code, press `Ctrl+Shift+X` and install the **Python** and **C/C++** extensions (both by Microsoft).

### C++ compiler

1. Open **MSYS2 UCRT64** from the Start menu.
2. Run `pacman -S mingw-w64-ucrt-x86_64-gcc` and press `Y`.
3. Search Windows for **Edit environment variables for your account**, open **Path**, click **New**, and add `C:\msys64\ucrt64\bin`.
4. Restart VS Code. Check with `g++ --version`.

## 2. Download the project

```powershell
git clone https://github.com/Eric0137/Hula-Drone-G22.git
cd Hula-Drone-G22
```

Then in VS Code use **File > Open Folder** and select `Hula-Drone-G22`.

## 3. Set up Python (once)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install "pyhulax[video]"
```

## 4. Run the Python programs

### Without a drone (laptop webcam)

```powershell
.venv\Scripts\python "computer vision\webcam_test.py"
```

Keys: `r` red, `g` green, `b` blue, `q` quit.

### With the drone

Turn on the drone and connect your laptop to its Wi-Fi. The code uses IP `192.168.100.1`.

```powershell
.venv\Scripts\python "computer vision\opencv_pyhulax.py"
```

Keys: `1` original, `2` grayscale, `3` blur, `4` edges, `q` quit.

```powershell
.venv\Scripts\python "computer vision\color_detection_tracking.py"
```

Keys: `r`, `g`, `b` colour, `q` quit.

These programs only read the camera. They do **not** fly the drone.

## 5. Run the C++ programs

### Mission controller

```powershell
g++ -std=c++17 "mission controller\controller_v4.cpp" -o controller_v4.exe
.\controller_v4.exe
```

Running it with no options starts the self-tests. Use `.\controller_v4.exe --bridge` for JSON bridge mode.

### Route planner

```powershell
g++ -std=c++17 "route planner\route_planner_member2.cpp" -o route_planner.exe
.\route_planner.exe practice_edges.csv B2 "E08,E11"
```

The CSV file is **not included in this repository**. Get it from your team and put it in the project folder. Its columns are: edge ID, start waypoint, end waypoint, distance. The arguments are the file, the destination (`B1`, `B2` or `B3`), and optionally the closed edges.

## 6. Common problems

| Problem | Fix |
|---|---|
| `python` or `g++` is not recognised | Check the PATH step, then restart VS Code. |
| `No module named 'cv2'` or `'pyhulax'` | Run the step 3 commands, and use `.venv\Scripts\python` to run. |
| `Cannot read the webcam` | Close other camera apps and check Windows camera permissions. |
| Cannot connect to drone | Check that you are on the drone's Wi-Fi. |
| `Cannot open graph CSV` | Put the CSV in the folder you are running from. |

## 7. Save your changes to GitHub

You need to be a collaborator on the repository.

```powershell
git add -A
git commit -m "Describe your change"
git pull
git push
```

Do not commit `.venv/` or `.exe` files. Add these two lines to `.gitignore`:

```
.venv/
*.exe
```
